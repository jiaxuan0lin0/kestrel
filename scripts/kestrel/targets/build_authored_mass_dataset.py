"""Write the authored-mass object USDs (dataset h22_grasp_rows_v3_mass): one USD per (object, scale) with the
printed solid's mass, centre of mass and inertia authored, from the v2 dataset (which stays unchanged).

Per object at unit scale the printed solid is the v2 watertight visual mesh (``geometry/<name>.npz`` ``visual_points``
/ ``visual_faces``: open cavities outside, sealed interiors solid); core/scene/object_mass_properties.py integrates its
volume V1, centre of mass c1 and inertia per unit density J1 (checked against the v2 registry's ``visual_volume_m3``).
Per (object, scale s) the nominal object is m = min(450 kg/m^3 V1 s^3, 0.5 kg), COM = s c1, inertia = m s^2 J1 / V1.

Each USD is the object's v2 USD with

* the rigid-body root unscaled (spawned at scale 1) and its UsdPhysics MassAPI ``mass``, ``centerOfMass``,
  ``diagonalInertia`` and ``principalAxes`` authored (``physics:density`` removed);
* the colliders the v2 convex pieces only (every ``/Object/collisions/fill_*`` filler box removed) and the visual mesh,
  each with ``xformOp:scale`` (s, s, s) - the same unit-scale points PhysX cooks, scaled like the v2 spawn scale did, so
  the exterior colliders are exactly the v2 pieces x s; the prim layout, the material and its friction unchanged.

Outputs under ``--output``: ``usd/s<scale>/<name>.usd``, ``manifest.json`` (per pair: the USD's path and sha256, the
authored mass properties, whether the cap applied, and the v2 rule's mass properties for comparison - the effective
density over the convex pieces and filler boxes, overlaps counted twice as PhysX does), ``mass_properties.npz`` (per
object: V1, c1, J1, the registry volume) and ``summary.json``. Plain Python with a standalone pxr (usd-core), e.g.

    python scripts/kestrel/targets/build_authored_mass_dataset.py \
        --v2 data/datasets/h22_grasp_rows_v2 \
        --output data/datasets/h22_grasp_rows_v3_mass --workers 24 [--target-set DIR ...]

``--target-set`` restricts the pairs to those TargetSets' v2 objects (the pilot first); without it every trainable
pair (v2 ``train_scale``, 30,020: also the 23 v2 dropped for want of a usable rest pose; the rest rule decides). Pairs
already in the manifest are skipped (their USD bytes stay); the manifest is rewritten from every USD under ``usd/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from manipulation.object_names import scale_text  # noqa: E402
from manipulation.tasks.kestrel.core.scene.object_mass_properties import (  # noqa: E402
    OBJECT_MASS_MAX_KG,
    PRINT_DENSITY_KG_M3,
    nominal_mass_properties,
    principal_axes,
    solid_mass_properties,
)

RULE = (f"m = min({PRINT_DENSITY_KG_M3:g} kg/m^3 x V1 x s^3, {OBJECT_MASS_MAX_KG:g} kg); COM = s c1; inertia about the "
        "COM = m s^2 J1 / V1; V1, c1, J1 of the unit-scale watertight visual mesh (v2 geometry visual_points / "
        "visual_faces) as a uniform solid")
LAYER_KEY = "h22_grasp_rows_v3_mass"


def scale_directory(scale: float) -> str:
    return f"s{scale_text(scale)}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hull_solid(points: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Volume, centre and inertia per unit density of the convex hull of ``points`` (outward-oriented triangles)."""
    from scipy.spatial import ConvexHull

    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    a, b, c = (points[faces[:, k]] for k in range(3))
    outward = np.einsum("ij,ij->i", np.cross(b - a, c - a), hull.equations[:, :3]) < 0.0
    faces[outward] = faces[outward][:, ::-1]
    return solid_mass_properties(points, faces)


def _v2_rule(stage, body) -> dict:
    """The v2 USD's mass rule at unit scale: its density over every convex collider (pieces and filler boxes) summed
    per shape, overlaps counted twice (PhysX's density mass), as volume, centre and inertia per unit density."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache()
    parts = []
    pieces = fillers = 0
    for prim in Usd.PrimRange(body):
        if not (prim.IsA(UsdGeom.Mesh) and "PhysicsCollisionAPI" in prim.GetAppliedSchemas()):
            continue
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
        matrix = np.asarray(cache.ComputeRelativeTransform(prim, body)[0], dtype=np.float64)
        parts.append(_hull_solid(points @ matrix[:3, :3] + matrix[3, :3]))
        fillers += prim.GetName().startswith("fill_")
        pieces += prim.GetName().startswith("piece_")
    volume = sum(v for v, _, _ in parts)
    centre = sum(v * c for v, c, _ in parts) / volume
    inertia = sum(j + v * (np.dot(c - centre, c - centre) * np.eye(3) - np.outer(c - centre, c - centre))
                  for v, c, j in parts)
    density = float(body.GetAttribute("physics:density").Get())
    return {"collider_volume_m3": volume, "center_of_mass_m": centre, "inertia_per_density_m5": inertia,
            "density_kg_m3": density, "pieces": pieces, "fillers": fillers}


def _write_usd(source: Path, destination: Path, name: str, scale: float, mass: float, centre: np.ndarray,
               inertia: np.ndarray) -> dict:
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    moments, axes = principal_axes(inertia)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name("." + destination.name + ".tmp.usd")
    shutil.copyfile(source, temporary)
    stage = Usd.Stage.Open(str(temporary))
    body = stage.GetDefaultPrim()
    if UsdGeom.Xformable(body).GetOrderedXformOps():
        raise ValueError(f"{source}: the rigid-body root carries transform ops.")
    body.RemoveProperty("physics:density")
    mass_api = UsdPhysics.MassAPI(body)
    mass_api.CreateMassAttr().Set(float(mass))
    mass_api.CreateCenterOfMassAttr().Set(Gf.Vec3f(*(float(v) for v in centre)))
    mass_api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*(float(v) for v in moments)))
    x, y, z, w = (float(v) for v in axes)
    mass_api.CreatePrincipalAxesAttr().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
    collisions = stage.GetPrimAtPath(body.GetPath().AppendChild("collisions"))
    removed = [child.GetPath() for child in collisions.GetChildren() if child.GetName().startswith("fill_")]
    for path in removed:
        stage.RemovePrim(path)
    scaled = [stage.GetPrimAtPath(body.GetPath().AppendChild("visual"))]
    scaled += [child for child in collisions.GetChildren() if child.GetName().startswith("piece_")]
    for prim in scaled:
        xformable = UsdGeom.Xformable(prim)
        if not prim.IsA(UsdGeom.Mesh) or xformable.GetOrderedXformOps():
            raise ValueError(f"{source}: {prim.GetPath()} is not an untransformed mesh.")
        xformable.AddScaleOp(UsdGeom.XformOp.PrecisionFloat).Set(Gf.Vec3f(scale, scale, scale))
    left = [child.GetName() for child in collisions.GetChildren() if not child.GetName().startswith("piece_")]
    if left or not scaled[1:]:
        raise ValueError(f"{source}: unexpected collider children {left}.")
    layer = stage.GetRootLayer()
    layer.customLayerData = {LAYER_KEY: {"object_name": name, "dataset_scale": float(scale), "mass_rule": RULE,
                                         "source_v2_usd_sha256": _sha256(source)}}
    layer.Save()
    del stage, layer
    temporary.replace(destination)
    return {"diagonal_inertia_kg_m2": moments.tolist(), "principal_axes_xyzw": axes.tolist(),
            "pieces": len(scaled) - 1, "removed_fillers": len(removed)}


def build_object(job: tuple) -> dict:
    """One object: its unit-scale solid, the v2 rule and every requested scale's USD."""
    from pxr import Usd

    name, scales, v2, output, registry_volume = job
    with np.load(v2 / "geometry" / f"{name}.npz", allow_pickle=False) as geometry:
        volume, centre, per_density = solid_mass_properties(geometry["visual_points"], geometry["visual_faces"])
    source = v2 / "usd" / f"{name}.usd"
    stage = Usd.Stage.Open(str(source))
    v2_rule = _v2_rule(stage, stage.GetDefaultPrim())
    del stage
    pairs = []
    for scale in scales:
        mass, com, inertia = nominal_mass_properties(volume, centre, per_density, scale)
        relative = Path("usd") / scale_directory(scale) / f"{name}.usd"
        written = _write_usd(source, output / relative, name, scale, mass, com, inertia)
        # The v2 rule at this scale: the effective density's mass (= 450 V1 s^3 within its fit) and its centre /
        # inertia per unit mass, for the comparison only.
        v2_com = scale * v2_rule["center_of_mass_m"]
        v2_per_mass = scale ** 2 * v2_rule["inertia_per_density_m5"] / v2_rule["collider_volume_m3"]
        per_mass = inertia / mass
        pairs.append({
            "object_name": name, "scale": scale, "usd": relative.as_posix(), "sha256": _sha256(output / relative),
            "mass_kg": mass, "center_of_mass_m": com.tolist(), "inertia_kg_m2": inertia.tolist(),
            **written, "capped": bool(PRINT_DENSITY_KG_M3 * volume * scale ** 3 > OBJECT_MASS_MAX_KG),
            "solid_mass_kg": PRINT_DENSITY_KG_M3 * volume * scale ** 3,
            "v2_rule": {"mass_kg": v2_rule["density_kg_m3"] * v2_rule["collider_volume_m3"] * scale ** 3,
                        "center_of_mass_m": v2_com.tolist(),
                        "center_of_mass_shift_m": float(np.linalg.norm(com - v2_com)),
                        "inertia_per_mass_relative_change": float(np.linalg.norm(per_mass - v2_per_mass)
                                                                  / np.linalg.norm(v2_per_mass))}})
    return {"object_name": name, "volume_m3": volume, "center_of_mass_m": centre, "inertia_per_density_m5": per_density,
            "registry_volume_m3": registry_volume, "pieces": v2_rule["pieces"], "fillers": v2_rule["fillers"],
            "pairs": pairs}


def _requested_pairs(v2: Path, target_sets: list[Path]) -> dict[str, list[float]]:
    with np.load(v2 / "objects.npz", allow_pickle=False) as objects:
        names = objects["object_name"].tolist()
        scales = [float(np.float32(s)) for s in objects["scales"].tolist()]
        # Every printable, liftable pair, also those v2 dropped for want of a rest pose (the rest rule decides).
        trainable = objects["train_scale"] & ~objects["excluded"][:, None]
    pairs = {(names[i], scales[k]) for i, k in zip(*np.nonzero(trainable))}
    if target_sets:
        wanted = set()
        for directory in target_sets:
            document = json.loads((directory / "target_set.json").read_text())
            for obj in document["payload"]["objects"]:
                name = obj["scene_profile"].get("source_object_name", Path(obj["usd"]["path"]).stem)
                key = (name, float(np.float32(obj["scale"])))
                if key in pairs:
                    wanted.add(key)
        pairs = wanted
    by_object: dict[str, list[float]] = {}
    for name, scale in sorted(pairs):
        by_object.setdefault(name, []).append(scale)
    return by_object


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-set", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    start = time.time()
    with np.load(args.v2 / "objects.npz", allow_pickle=False) as objects:
        registry = dict(zip(objects["object_name"].tolist(), objects["visual_volume_m3"].astype(np.float64).tolist()))
    requested = _requested_pairs(args.v2, args.target_set)
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists():
        # Pairs already written keep their USD bytes (TargetSets record their sha256).
        written = {(row["object_name"], row["scale"]) for row in json.loads(manifest_path.read_text())["pairs"]}
        requested = {name: [s for s in scales if (name, s) not in written] for name, scales in requested.items()}
        requested = {name: scales for name, scales in requested.items() if scales}
    jobs = [(name, scales, args.v2, args.output, registry[name]) for name, scales in requested.items()]
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"[v3] {sum(len(j[1]) for j in jobs)} pairs of {len(jobs)} objects, {args.workers} workers", flush=True)
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for count, result in enumerate(pool.map(build_object, jobs, chunksize=4), 1):
            results.append(result)
            if count % 250 == 0:
                print(f"[v3] {count}/{len(jobs)} objects, {time.time() - start:.0f} s", flush=True)
    # Merge with the outputs of earlier runs (other pairs), keyed by object.
    table_path = args.output / "mass_properties.npz"
    manifest_path = args.output / "manifest.json"
    objects = {}
    pairs = {}
    if manifest_path.exists():
        pairs = {(row["object_name"], row["scale"]): row for row in json.loads(manifest_path.read_text())["pairs"]}
        with np.load(table_path, allow_pickle=False) as table:
            for i, name in enumerate(table["object_name"].tolist()):
                objects[name] = {key: table[key][i] for key in table.files if key != "object_name"}
    for result in results:
        objects[result["object_name"]] = {key: np.asarray(result[key]) for key in
                                          ("volume_m3", "center_of_mass_m", "inertia_per_density_m5",
                                           "registry_volume_m3", "pieces", "fillers")}
        pairs.update({(row["object_name"], row["scale"]): row for row in result["pairs"]})
    names = sorted(objects)
    np.savez(table_path, object_name=np.asarray(names),
             **{key: np.stack([objects[name][key] for name in names]) for key in objects[names[0]]})
    rows = [pairs[key] for key in sorted(pairs)]
    on_disk = {p.relative_to(args.output).as_posix() for p in (args.output / "usd").rglob("*.usd")}
    if on_disk != {row["usd"] for row in rows}:
        raise RuntimeError("The manifest and the USDs on disk differ.")
    manifest = {"dataset": "h22_grasp_rows_v3_mass", "source": str(args.v2), "mass_rule": RULE,
                "print_density_kg_m3": PRINT_DENSITY_KG_M3, "max_mass_kg": OBJECT_MASS_MAX_KG,
                "usd": "rigid-body root unscaled (spawn scale 1); UsdPhysics mass / centerOfMass / diagonalInertia / "
                       "principalAxes authored, no density; colliders the v2 convex pieces only (fill_* removed); "
                       "visual and pieces carry xformOp:scale (s, s, s)",
                "pairs": rows}
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    ratio = np.array([objects[n]["volume_m3"] / objects[n]["registry_volume_m3"] for n in names])
    shells = np.array([objects[n]["fillers"] > 0 for n in names])
    shell_names = {n for n, s in zip(names, shells) if s}
    shift = np.array([row["v2_rule"]["center_of_mass_shift_m"] for row in rows]) * 1e3
    change = np.array([row["v2_rule"]["inertia_per_mass_relative_change"] for row in rows])
    shell_rows = np.array([row["object_name"] in shell_names for row in rows])
    size = sum((args.output / row["usd"]).stat().st_size for row in rows)

    def percentiles(values):
        return [round(float(v), 4) for v in np.percentile(values, (50, 95, 100))] if len(values) else []

    summary = {"objects": len(names), "pairs": len(rows), "shell_objects": int(shells.sum()),
               "capped_pairs": int(sum(row["capped"] for row in rows)),
               "volume_over_registry": {"min": float(ratio.min()), "max": float(ratio.max())},
               "com_shift_from_v2_rule_mm_p50_p95_max": {"all": percentiles(shift), "shells": percentiles(shift[shell_rows]),
                                                        "others": percentiles(shift[~shell_rows])},
               "inertia_per_mass_change_from_v2_rule_p50_p95_max": {
                   "all": percentiles(change), "shells": percentiles(change[shell_rows]),
                   "others": percentiles(change[~shell_rows])},
               "usd_bytes": size, "wall_s_this_run": round(time.time() - start, 1),
               "pairs_this_run": sum(len(result["pairs"]) for result in results)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()

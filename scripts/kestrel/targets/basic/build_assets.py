"""Assemble basic v2 from the original authored assets and the versioned mesh changes."""

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from manipulation.tasks.kestrel.core.scene.object_mass_properties import (
    nominal_mass_properties,
    principal_axes,
    solid_mass_properties,
)
from manipulation.tasks.kestrel.core.data_root import DATASETS
from manipulation.tasks.kestrel.shape.point_tokens import (
    array_sha256,
    build_trees,
)
from scripts.kestrel.build_point_token_table import check_mesh, unit_normals
from manipulation.object_names import object_key
from scripts.kestrel.targets.add_sizes import resize

DATA = DATASETS
PATCH = ROOT / "assets/objects/basic"
BASE_SIZES = PATCH / "base_sizes.json"  # objects whose base size is not the one of the source


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hull(points):
    # USD stores float32 coordinates. Re-hull in that precision before emitting triangle indices.
    p = np.unique(points.astype(np.float32), axis=0).astype(np.float64)
    p = p[ConvexHull(p).vertices]
    if not 4 <= len(p) <= 64:
        raise ValueError("Convex piece outside the Newton vertex budget")
    h = ConvexHull(p)
    faces = h.simplices.copy()
    a, b, c = p[faces].transpose(1, 0, 2)
    flip = (np.cross(b - a, c - a) * h.equations[:, :3]).sum(1) < 0
    faces[flip] = faces[flip, ::-1]
    return p, faces


def write_mesh(prim, vertices, faces):
    mesh = UsdGeom.Mesh(prim)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(vertices, np.float32)))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(faces.ravel(), np.int32)))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    if mesh.GetExtentAttr().HasAuthoredValueOpinion():
        bounds = np.array([vertices.min(0), vertices.max(0)], np.float32)
        mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(bounds))


def replace_visual(stage, row, geometry):
    vertices, faces = geometry["visual_points"], geometry["visual_faces"]
    write_mesh(stage.GetPrimAtPath("/Object/visual"), vertices, faces)
    volume, center, unit_inertia = solid_mass_properties(vertices, faces)
    scale = row["scale"]
    mass, com, inertia = nominal_mass_properties(volume, center, unit_inertia, scale)
    moments, axes = principal_axes(inertia)
    api = UsdPhysics.MassAPI(stage.GetDefaultPrim())
    api.CreateMassAttr().Set(mass)
    api.CreateCenterOfMassAttr().Set(Gf.Vec3f(*com.tolist()))
    api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*moments.tolist()))
    x, y, z, w = axes.tolist()
    api.CreatePrincipalAxesAttr().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
    solid = volume * scale**3 * 450
    row.update(
        mass_kg=mass,
        center_of_mass_m=com.tolist(),
        inertia_kg_m2=inertia.tolist(),
        diagonal_inertia_kg_m2=moments.tolist(),
        principal_axes_xyzw=axes.tolist(),
        solid_mass_kg=solid,
        capped=solid > 0.5,
    )
    row.pop("v2_rule", None)


def author(path, row, geometry, visual):
    stage = Usd.Stage.Open(str(path))
    layer = stage.GetRootLayer()
    if visual:
        replace_visual(stage, row, geometry)
    node = stage.GetPrimAtPath("/Object/collisions")
    old = [p.GetPath() for p in node.GetChildren()]
    pieces = np.split(geometry["piece_points"], np.cumsum(geometry["piece_sizes"])[:-1])
    # Clone the CollisionAPI, material binding, purpose and scale of the source.
    with Sdf.ChangeBlock():
        for j in range(len(old), len(pieces)):
            dst = Sdf.Path(f"/Object/collisions/piece_{j:03}")
            if not Sdf.CopySpec(layer, old[0], layer, dst):
                raise ValueError(f"Cannot create {dst}")
    for prim in old[len(pieces) :]:
        stage.RemovePrim(prim)
    for j, points in enumerate(pieces):
        write_mesh(stage.GetPrimAtPath(f"/Object/collisions/piece_{j:03}"), *hull(points))
    layer.customLayerData = {**dict(layer.customLayerData), "train200RepairParent": row["sha256"]}
    layer.Save()
    row.update(pieces=len(pieces), parent_sha256=row["sha256"], sha256=sha(path), source="basic_repair")


def update_tokens(table, index, unit, geometry):
    vertices = geometry["visual_points"]
    faces = geometry["visual_faces"].astype(np.int32)
    check_mesh(vertices, faces, table["names"][index])
    vertices = vertices.astype(np.float32)
    normal, face = unit_normals(unit, vertices, faces)
    order, lower, upper = build_trees(unit)
    digest = array_sha256(np.concatenate((vertices.ravel().view(np.uint8), faces.ravel().view(np.uint8))))
    table["mesh_sha256"][index] = digest
    for key, value in {
        "points": unit,
        "normals": normal,
        "face": face,
        "order": order,
        "lower": lower,
        "upper": upper,
    }.items():
        table[key][index] = value


def base_size(output, row, scale):
    """The manifest row of an object at its base size; its USD file replaces the one at the size of the source."""
    with tempfile.TemporaryDirectory(dir=output) as folder:
        made = resize((output, Path(folder), row, scale / row["scale"]))
        (output / row["usd"]).unlink()
        path = output / made["usd"]
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(Path(folder) / made["usd"], path)
    made.pop("size_factor")
    return made


def assemble(data, output):
    source = data / "object_library"
    base_tokens = data / "object_surface_points/point_token_table.npz"
    meta = json.loads((PATCH / "repairs.json").read_text())
    if (
        sha(source / "manifest.json") != meta["base_manifest_sha256"]
        or sha(PATCH / "repairs.npz") != meta["repairs_sha256"]
    ):
        raise ValueError("Wrong source manifest or mesh patch")
    if sha(base_tokens) != meta["base_token_sha256"]:
        raise ValueError("Wrong source point table")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Build in an empty directory: {output}")
    manifest = json.loads((source / "manifest.json").read_text())
    with np.load(base_tokens) as table:
        tokens = {k: table[k] for k in table.files}
    index = {name: j for j, name in enumerate(tokens["names"])}
    digest = hashlib.sha256()
    for path in sorted((source / "geometry").glob("*.npz")):
        digest.update(path.name.encode())
        digest.update(bytes.fromhex(sha(path)))
    if digest.hexdigest() != meta["base_geometries_sha256"]:
        raise ValueError("Wrong source geometries")
    changes = meta["objects"]
    with np.load(PATCH / "repairs.npz") as patch:
        (output / "geometry").mkdir(parents=True)
        for name, j in index.items():
            original = source / "geometry" / f"{name}.npz"
            target = output / "geometry" / original.name
            if name not in changes:
                shutil.copyfile(original, target)
                continue
            spec = changes[name]
            if sha(original) != spec["base_geometry_sha256"]:
                raise ValueError(f"Wrong source geometry for {name}")
            prefix = f"s{spec['slot']:03}_"
            with np.load(original) as g:
                geometry = {key: g[key] for key in g.files}
            for key in ("piece_points", "piece_sizes", "visual_points", "visual_faces"):
                if prefix + key in patch:
                    geometry[key] = patch[prefix + key]
            if spec["visual"]:
                update_tokens(tokens, j, patch[prefix + "points"], geometry)
            np.savez_compressed(target, **geometry)
    base = json.loads(BASE_SIZES.read_text())
    for k, row in enumerate(manifest["pairs"]):
        name = row["object_name"]
        path = output / row["usd"]
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / row["usd"], path)
        if sha(path) != row["sha256"]:
            raise ValueError(f"Wrong source USD for {name}")
        if name in changes:
            with np.load(output / "geometry" / f"{name}.npz") as geometry:
                author(path, row, geometry, changes[name]["visual"])
        if entry := base.pop(object_key(name, row["scale"]), None):
            manifest["pairs"][k] = base_size(output, row, entry["scale"])
    if base:
        raise ValueError(f"No such objects: {sorted(base)}")
    np.savez_compressed(output / "surface_clouds.npz", object_name=tokens["names"], points=tokens["points"])
    np.savez(output / "point_token_table.npz", **tokens)
    manifest.update(
        dataset="h22_basic_v2",
        repairs_sha256=meta["repairs_sha256"],
        parent_manifest_sha256=meta["base_manifest_sha256"],
        base_token_sha256=sha(base_tokens),
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=DATA / "h22_basic_v2")
    assemble(**vars(parser.parse_args()))

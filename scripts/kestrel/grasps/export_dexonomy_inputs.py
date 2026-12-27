"""Write what Dexonomy's refinement with the training physics reads, from this repository's own configuration.

    python scripts/kestrel/grasps/export_dexonomy_inputs.py --shard SOURCE/shard_000.npz --assets ASSETS \
        --output INPUT --training-physics DEXONOMY/assets/hand/h22_hifi/training_physics

INPUT/objects/<object>_s<scale>.npz   convex pieces as Newton sees them, at the object's scale, and its mass properties
INPUT/objects/index.json              the objects in use and the object of every grasp of the shard
INPUT/cells.json                      3 x 3 training conditions (object mass x hand-object friction) with probabilities
training_physics/config.json          friction, contact materials, solver settings, physics step
training_physics/torsion.json         the finger pads' torsional friction
training_physics/geometry.json, .npz  the hand's collision shapes, pad coverage maps, gains and effort limits
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
for path in (PROJECT_ROOT, PROJECT_ROOT / "scripts/kestrel/newton_producers"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import producer_scene as ps  # noqa: E402
from measure_grasp_squeeze import cell_ids  # noqa: E402

from manipulation.physics.newton.contact_materials import FINGERS, ContactMaterialCfg, SurfaceClass  # noqa: E402
from manipulation.physics.newton.pair_friction import PairFrictionCfg, _shape_vertices  # noqa: E402
from manipulation.physics.newton.solver_cfg import PHYSICS_DT, mjwarp_solver_kwargs  # noqa: E402
from manipulation.tasks.kestrel.core.mdp import start_bins as sb  # noqa: E402
from manipulation.tasks.kestrel.core.scene.friction import CLASS_SURFACE, TRAINING_FRICTION_RANGES  # noqa: E402
from manipulation.tasks.kestrel.core.scene.object_density import (  # noqa: E402
    TRAINING_DENSITY_RANGE_KG_M3,
    TRAINING_OBJECT_MASS_MAX_KG,
    TRAINING_OBJECT_MASS_RANGE_MIN_RATIO,
    object_mass_ranges,
)

FRICTION_SAMPLES = 4_000_000
SOLID_DENSITY_KG_M3 = 450.0  # the object library's solid masses are the volume times this


def commit() -> str:
    run = subprocess.run(["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                         text=True)
    return run.stdout.strip()


def source(*files: str) -> dict:
    return {"commit": commit(), "files": list(files)}


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=1))


def export_objects(shard: Path, assets: Path, output: Path) -> None:
    with np.load(shard) as z:
        data = {k: z[k] for k in ("object_name", "object_index", "obj_scale")}
    cells = cell_ids(data)
    used, local = np.unique(cells, return_inverse=True)
    first = np.unique(cells, return_index=True)[1][used]
    names = data["object_name"][data["object_index"][first]]
    scales = data["obj_scale"][first].astype(np.float64)
    keys = list(zip(names.tolist(), scales.tolist()))
    manifest = json.loads((assets / "manifest.json").read_text())
    pairs = {(p["object_name"], round(float(p["scale"]), 4)): p for p in manifest["pairs"]}
    library = ps.ObjectLibrary()
    output.mkdir(parents=True, exist_ok=True)
    index = []
    for cell, ((name, scale), spec) in enumerate(zip(keys, ps.manifest_specs(assets, keys))):
        pieces = library.get(spec).pieces
        volume = float(pairs[name, round(scale, 4)]["solid_mass_kg"]) / SOLID_DENSITY_KG_M3
        low, high = mass_range(volume)
        file = output / f"{spec.key}.npz"
        np.savez_compressed(
            file, piece_count=len(pieces),
            **{f"piece{i}_vertices": np.asarray(p.vertices, np.float64) for i, p in enumerate(pieces)},
            **{f"piece{i}_faces": np.asarray(p.indices, np.int64).reshape(-1, 3) for i, p in enumerate(pieces)},
            mass_nominal_kg=spec.mass, mass_max_kg=high, mass_dr_low_kg=low, solid_volume_m3=volume,
            com_m=np.asarray(spec.com), inertia_kg_m2=np.asarray(spec.inertia), object_name=name, scale=scale)
        index.append({"cell": cell, "key": spec.key, "file": file.name, "pieces": len(pieces),
                      "mass_nominal_kg": spec.mass, "mass_max_kg": high, "solid_volume_m3": volume})
    write_json(output / "index.json", {"rows": len(cells), "cell_of_row": local.tolist(), "objects": index})
    print(f"{len(index)} objects of {len(cells)} grasps: {output}")


def mass_range(volume: float) -> tuple[float, float]:
    """The lightest and the heaviest mass of the density range [kg] (``object_mass_ranges`` in double precision)."""
    heaviest = min(TRAINING_DENSITY_RANGE_KG_M3[1] * volume, TRAINING_OBJECT_MASS_MAX_KG)
    return min(TRAINING_DENSITY_RANGE_KG_M3[0] * volume, heaviest / TRAINING_OBJECT_MASS_RANGE_MIN_RATIO), heaviest


def export_cells(objects: Path, output: Path) -> None:
    """The start filter's bins (core/mdp/start_bins.py). Each cell stands for its middle: the median mass and the median
    friction of its bins. The friction bins' probabilities come from draws of the training's friction ranges."""
    class_mu = PairFrictionCfg().class_mu
    ranges = {"density_range_kg_m3": [float(v) for v in TRAINING_DENSITY_RANGE_KG_M3],
              "max_object_mass_kg": float(TRAINING_OBJECT_MASS_MAX_KG),
              "mass_range_min_ratio": float(TRAINING_OBJECT_MASS_RANGE_MIN_RATIO),
              "distribution": "uniform_mass_in_the_objects_range"}
    metadata = sb.start_bins_metadata(class_mu, ranges, TRAINING_FRICTION_RANGES, CLASS_SURFACE)
    spec = sb.start_bin_spec({"start_bins": metadata}, class_mu, ranges, TRAINING_FRICTION_RANGES, CLASS_SURFACE)

    generator = torch.Generator().manual_seed(0)
    low, high = (torch.tensor([r[i] for r in TRAINING_FRICTION_RANGES.values()], dtype=torch.float64) for i in (0, 1))
    factors = low + (high - low) * torch.rand(FRICTION_SAMPLES, len(low), generator=generator, dtype=torch.float64)
    g = sb.friction_scalar(factors, spec).numpy()
    edges = np.asarray(spec["friction_edges_g"])
    friction_bin = np.searchsorted(edges, g, side="right")
    p_friction = np.bincount(friction_bin, minlength=sb.FRICTION_BINS) / len(g)
    drawn = np.array([np.median(g[friction_bin == b]) for b in range(sb.FRICTION_BINS)])
    middle = np.asarray(sb.FRICTION_MEDIANS_G, np.float64)
    if np.abs(drawn - middle).max() > 1e-3:
        raise RuntimeError(f"start_bins.FRICTION_MEDIANS_G {middle} differs from the drawn medians {drawn}")
    u_middle = np.asarray(sb.MASS_MEDIANS_U, np.float64)
    p_mass = np.diff(np.concatenate([[0.0], spec["mass_edges_u"], [1.0]]))

    masses = {}
    for entry in json.loads((objects / "index.json").read_text())["objects"]:
        lightest, heaviest = (float(m) for m in object_mass_ranges(
            torch.tensor([entry["solid_volume_m3"]]), TRAINING_DENSITY_RANGE_KG_M3, TRAINING_OBJECT_MASS_MAX_KG,
            TRAINING_OBJECT_MASS_RANGE_MIN_RATIO))
        masses[entry["file"]] = {"m_lo": lightest, "m_hi": heaviest,
                                 "mass_mid_kg": [lightest + u * (heaviest - lightest) for u in u_middle]}
    cells = [{"cell": m * sb.FRICTION_BINS + f, "mass_bin": m, "friction_bin": f, "mass_u_mid": float(u_middle[m]),
              "g_mid": float(middle[f]), "probability": float(p_mass[m] * p_friction[f])}
             for m in range(sb.MASS_BINS) for f in range(sb.FRICTION_BINS)]
    write_json(output, {
        "rule": "cell middle: median mass in the mass bin (u mid), median g in the friction bin (training DR)",
        "start_bins": metadata, "friction_bin_probability": p_friction.tolist(), "g_mid": middle.tolist(),
        "g_mid_monte_carlo": drawn.tolist(), "g_bin_edges": edges.tolist(), "mass_bin_probability": p_mass.tolist(),
        "mass_u_mid": u_middle.tolist(), "monte_carlo_samples": FRICTION_SAMPLES, "cells": cells, "objects": masses,
        "source": source("manipulation/tasks/kestrel/core/mdp/start_bins.py",
                         "manipulation/tasks/kestrel/core/scene/friction.py",
                         "manipulation/tasks/kestrel/core/scene/object_density.py",
                         "manipulation/physics/newton/pair_friction.py")})
    print(f"training conditions: {output}")


def export_config(output: Path) -> None:
    friction, material = PairFrictionCfg(), ContactMaterialCfg()
    solver = {k: v for k, v in mjwarp_solver_kwargs("point").items() if isinstance(v, (int, float, str, bool))}
    write_json(output / "config.json", {
        "class_names": [c.name for c in SurfaceClass], "class_mu": [float(v) for v in friction.material_values()],
        "pair_mu": friction.table().tolist(), "torsion_radius_all_pairs": friction.torsion_radius,
        "cover_tolerance": friction.cover_tolerance, "cover_resolution": friction.cover_resolution,
        "pad_ke": material.pad_ke, "pad_kd": material.pad_kd, "rigid_solref": list(material.rigid_solref),
        "rigid_solimp": list(material.rigid_solimp), "gap": material.gap, "margin": material.margin,
        "physics_dt": PHYSICS_DT, "solver": solver,
        "source": source("manipulation/physics/newton/pair_friction.py",
                         "manipulation/physics/newton/contact_materials.py",
                         "manipulation/physics/newton/solver_cfg.py")})
    pad, table, obj = friction.pad_torsion, friction.torsion_table(), int(SurfaceClass.OBJECT)
    write_json(output / "torsion.json", {
        "rule": "pad contacts (pad hull or covered DP shell): r_t = clamp(gain_f * delta ** exponent, r_min, r_max),"
                " delta = the finger's pad patch depth = patch normal force / pad_ke; other pairs: no torsion",
        "gain": [float(g) for g in pad.gains()], "exponent": float(pad.exponent), "r_min": float(pad.r_min),
        "r_max": float(pad.r_max), "from": "PairFrictionCfg().pad_torsion",
        "hand_object_torsion_radius_by_class": {SurfaceClass(c).name: float(table[c, obj]) for c in range(3)},
        "source": source("manipulation/physics/newton/pair_friction.py (PadTorsionCfg)")})


def export_geometry(output: Path, device: str) -> None:
    template = ps.new_builder(0.0)
    ps.add_hand(template, floating=False)
    model = ps.replicate(template, 1, 0.0, device)
    hand_qd = ps.Layout(template, model).hand_qd_local
    friction = ps.Stepper(model, contact_forces=False).solver.pair_friction
    table, maps = friction.table, friction.maps
    shape_body = model.shape_body.numpy()
    bodies = [str(label).split("/")[-1] for label in model.body_label]
    shapes, vertices = [], {}
    for s in range(model.shape_count):
        if table.shape_class[s] < 0 or shape_body[s] < 0:
            continue
        v = _shape_vertices(model, s)
        vertices[f"shape_{s}"] = v.astype(np.float64)
        shapes.append({"shape": s, "body": bodies[shape_body[s]], "label": str(model.shape_label[s]),
                       "class": int(table.shape_class[s]), "cover_finger": int(table.cover_finger[s]),
                       "centroid": v.mean(0).tolist(), "n_vertices": len(v)})
    kp, kd = np.full(model.joint_dof_count, np.nan), np.full(model.joint_dof_count, np.nan)
    for actuator in model.actuators:
        dof = actuator.indices.numpy().reshape(-1)
        kp[dof] = actuator.control.kp.numpy().reshape(-1)
        kd[dof] = actuator.control.kd.numpy().reshape(-1)
    np.savez(output / "geometry.npz", cover_frame=maps.frame, cover_origin=maps.origin, cover_lower=maps.lower,
             cover_cell=maps.cell, cover_floor=maps.floor, **vertices)
    write_json(output / "geometry.json", {
        "fingers": list(FINGERS), "shapes": shapes, "joint_names": list(ps.H22_JOINT_NAMES),
        "kp": kp[hand_qd].tolist(), "kd": kd[hand_qd].tolist(),
        "effort_bound": ps.hand_effort_bound(model, hand_qd).tolist(),
        "noslip_iterations": int(model.mujoco.noslip_iterations.numpy()[0]),
        "source": source("scripts/kestrel/newton_producers/producer_scene.py",
                         "manipulation/physics/newton/pair_friction.py (coverage maps)")})
    print(f"training physics: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shard", type=Path, help="the grasps to refine")
    parser.add_argument("--assets", type=Path, help="object library (manifest.json)")
    parser.add_argument("--output", type=Path, help="writes objects/ and cells.json here")
    parser.add_argument("--training-physics", type=Path, help="writes the hand's training physics here")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.output:
        if not (args.shard and args.assets):
            parser.error("--output needs --shard and --assets")
        export_objects(args.shard, args.assets, args.output / "objects")
        export_cells(args.output / "objects", args.output / "cells.json")
    if args.training_physics:
        args.training_physics.mkdir(parents=True, exist_ok=True)
        export_config(args.training_physics)
        export_geometry(args.training_physics, args.device)


if __name__ == "__main__":
    main()

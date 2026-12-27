"""Check basic target, geometry, SDF, policy and optional rope inputs before running label jobs."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from manipulation.object_names import object_key
from manipulation.tasks.kestrel.core.data_root import shape_table_path
from manipulation.tasks.kestrel.core.targets.authored_mass import (
    AUTHORED_MASS_ROOT,
)
from manipulation.tasks.kestrel.core.targets.defaults import BASIC_ROOT
from manipulation.tasks.kestrel.core.targets.target_set import (
    load,
    sha256_file,
)
from manipulation.tasks.kestrel.shape.point_tokens import PointTokenTable
from manipulation.tasks.kestrel.shape.policy_table import PolicyShapeTable


def check(report, pack=None):
    result = json.loads(report.read_text())
    if pack is None and result.get("pack"):
        pack = Path(result["pack"])
    target_set = load(result["rest_set"])
    base = load(result["grasp_set"])
    plan = json.loads(Path(result["mass_plan"]).read_text())
    if target_set.digest != plan["target_set_digest"] or base.digest != target_set.metadata["parent_digest"]:
        raise ValueError("Mismatched TargetSets or mass plan")
    if "grasp_mass_plan" in result:
        grasp_plan = json.loads(Path(result["grasp_mass_plan"]).read_text())
        if grasp_plan != dict(plan, target_set_digest=base.digest):
            raise ValueError("Grasp and rest mass plans do not match")
    assets = Path(target_set.asset_roots[AUTHORED_MASS_ROOT])
    manifest = json.loads((assets / "manifest.json").read_text())
    if plan.get("repairs_sha256") != manifest["repairs_sha256"]:
        raise ValueError("Mass plan and mesh revision do not match")
    if target_set.metadata["objects"] != base.metadata["objects"]:
        raise ValueError("The grasp and rest sets have different assets")
    objects = [target_set.object(i) for i in range(len(target_set.metadata["objects"]))]
    if manifest.get("asset_variant") == "props.base_g":
        props = [plan["objects"][o.object_key]["props"] for o in objects]
        grams = np.array([p["base_g"] for p in props])
        np.testing.assert_allclose([o.mass_kg for o in objects], grams / 1000, rtol=1e-6)
        np.testing.assert_allclose([p["min_g"] for p in props], grams * 0.5, rtol=1e-6)
        np.testing.assert_allclose([p["max_g"] for p in props], np.minimum(grams * 2, 500), rtol=1e-6)
    # The grids, the mass plan and the rope pack use the numbers of the whole object library.
    library = sorted(object_key(p["object_name"], p["scale"]) for p in manifest["pairs"])
    slots = np.array([library.index(o.object_key) for o in objects])
    names = [Path(o.usd_path).stem for o in objects]
    scales = [o.scale for o in objects]
    tokens = PointTokenTable(assets / "point_token_table.npz", names, scales)
    shape = PolicyShapeTable(shape_table_path(assets), names, scales)
    points = tokens.metric_points()
    centroid = points.mean(axis=1, keepdims=True)
    radii = np.linalg.norm(points - centroid, axis=-1).max(axis=1)
    error = np.max(np.abs(radii / shape.radius_m.numpy() - 1))
    origin_error = np.max(np.linalg.norm(centroid[:, 0] - shape.centroid_m.numpy(), axis=-1) / radii)
    if not max(error, origin_error) <= 0.05:
        raise ValueError("The surface points and the shape table have other radii or centroids")
    np.testing.assert_allclose(torch.linalg.vector_norm(tokens.normals, dim=-1).numpy(), 1, atol=1e-5)
    with np.load(assets / "object_sdf_1p5mm.npz") as sdf:
        np.testing.assert_array_equal(sdf["object_slot"], np.arange(len(library)))
        digests = sdf["source_sha256"]
    for i, (slot, obj) in enumerate(zip(slots, objects, strict=True)):
        name = names[i]
        grid = assets / "sdf" / f"{obj.object_key}.npz"
        if sha256_file(grid) != digests[slot] or plan["objects"][obj.object_key]["slot"] != slot:
            raise ValueError(f"Incorrect SDF or mass slot for {obj.object_key}")
        with np.load(obj.geometry_path) as geometry:
            np.testing.assert_array_equal(geometry["surface_points_m"], points[i])
        if pack:
            if not (pack / f"out/sdf/obj{slot}_15.npz").samefile(grid):
                raise ValueError(f"Incorrect rope grid for {obj.object_key}")
            with np.load(assets / "geometry" / f"{name}.npz") as mesh, np.load(pack / f"cloud_{slot}.npz") as cloud:
                np.testing.assert_array_equal(
                    cloud["v"], mesh["visual_points"].astype(np.float32) * np.float32(scales[i])
                )
                np.testing.assert_array_equal(cloud["f"], mesh["visual_faces"])
    if pack:
        with np.load(pack / "targets.npz") as grasp:
            order = np.argsort(base.arrays["target_id"])
            np.testing.assert_array_equal(grasp["obj"], slots[base.arrays["object_slot"][order]])
            for key, field in (
                ("tid", "target_id"),
                ("palm_p", "palm_position_object_m"),
                ("palm_q", "palm_quaternion_object_xyzw"),
                ("q", "hand_q_rad"),
            ):
                np.testing.assert_array_equal(grasp[key], base.arrays[field][order])
    print(
        f"Checked {len(objects)} objects and {len(base.target_ids)} grasps. Max relative radius error {error:.6g}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, nargs="?", default=BASIC_ROOT / "result.json")
    parser.add_argument("--pack", type=Path)
    check(**vars(parser.parse_args()))

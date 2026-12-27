"""Build basic grasp and rest-mode TargetSets from revised grasps and the v2 object assets.

The shard supplies poses and grasp IDs. The authored assets supply the visual and
collision meshes, unit clouds, volume, inertia and USD. Keep the same object-frame
labels across builds: 900000000 + shard row + 1, then label * 32 + rest index + 1.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from manipulation.object_names import object_key
from manipulation.tasks.kestrel.core.data_root import stored
from manipulation.tasks.kestrel.core.scene.object_mass_properties import (
    solid_mass_properties,
)
from manipulation.tasks.kestrel.core.targets.authored_mass import (
    AUTHORED_MASS_ROOT,
    authored_object_fields,
    read_authored_pairs,
)
from manipulation.tasks.kestrel.core.targets.build_geometry import (
    derive_geometry,
)
from manipulation.tasks.kestrel.core.targets.defaults import BASIC_ROOT, BASIC_TARGET_SET
from manipulation.tasks.kestrel.core.targets.derived_inputs import (
    DerivedCache,
)
from manipulation.tasks.kestrel.core.targets.target_set import (
    SCHEMA,
    TARGET_SET_ROOT,
    TargetSet,
    sha256_file,
)

DATASET = BASIC_ROOT / "dataset"
ASSETS = BASIC_ROOT / "assets"
DERIVED = BASIC_ROOT / "derived_cache"
ID_BASE = 900_000_000
SHARD = "shard_000.npz"


def build_grasp_set(
    dataset: Path = DATASET, assets: Path = ASSETS, cache_root: Path = DERIVED, *, rest_table=None
) -> TargetSet:
    assets = assets.resolve()
    manifest = json.loads((assets / "manifest.json").read_text())
    patch = json.loads((ROOT / "assets/objects/basic/repairs.json").read_text())
    if manifest.get("dataset") != "h22_basic_v2" or manifest.get("repairs_sha256") != patch["repairs_sha256"]:
        raise ValueError("basic v2 assets with the expected mesh repairs are required")
    if manifest.get("asset_variant") != "props.base_g":
        raise ValueError(f"{assets} has no prop masses (basic/set_prop_masses.py)")
    rest_table = rest_table or assets / "rest_poses.npz"
    meta = json.loads((dataset / "meta.json").read_text())
    if meta.get("schema_version") != 2 or meta.get("training_target_field") != "hand_qpos_grasp_rad":
        raise ValueError("A package-format dataset (schema 2, target hand_qpos_grasp_rad) is required")
    if sorted(dataset.glob("shard_*.npz")) != [dataset / SHARD]:
        raise ValueError(f"Expected exactly one basic shard, {SHARD}")
    cache = DerivedCache(cache_root)
    authored = read_authored_pairs(assets)
    clouds_file = assets / "surface_clouds.npz"
    with np.load(clouds_file, allow_pickle=False) as data:
        clouds = dict(zip(data["object_name"], data["points"], strict=True))
    with np.load(rest_table, allow_pickle=False) as table:
        rest = {
            k: table[k]
            for k in (
                "object_name",
                "scales",
                "usable",
                "default_rest_index",
                "start_quat_xyzw",
                "start_height_m",
                "top_height_m",
            )
        }
    rest_name = {str(n): i for i, n in enumerate(rest["object_name"])}
    rest_scale = {round(float(s), 6): j for j, s in enumerate(rest["scales"])}  # as in an object's name
    with np.load(dataset / SHARD, allow_pickle=False) as data:
        arrays_in = {
            key: data[key]
            for key in (
                "joint_names",
                "object_name",
                "object_index",
                "obj_scale",
                "done",
                "palm_position_object_m",
                "palm_quaternion_object_xyzw",
                "hand_qpos_grasp_rad",
            )
        }
    if arrays_in["joint_names"].tolist() != meta["joint_names"]:
        raise ValueError("Joint order differs in the shard")
    names = [str(n) for n in arrays_in["object_name"]]
    rows = len(arrays_in["object_index"])
    entry_of = [
        (names[int(o)], float(np.float32(s))) for o, s in zip(arrays_in["object_index"], arrays_in["obj_scale"])
    ]
    keys = sorted({object_key(n, s): (n, s) for n, s in entry_of}.items())
    slot_of = {pair: slot for slot, (_, pair) in enumerate(keys)}
    if unknown := sorted(set(slot_of) - set(authored)):
        raise ValueError(f"The object library does not have these objects of the grasp shard: {unknown}")
    objects = []
    for slot, (key, (name, scale)) in enumerate(keys):
        n, j = rest_name[name], rest_scale[round(scale, 6)]
        usable = np.flatnonzero(rest["usable"][n, j]).tolist()
        selected = int(rest["default_rest_index"][n, j])
        if not usable or selected not in usable:
            raise ValueError(f"{key}: no usable default rest pose")
        quats = rest["start_quat_xyzw"][n, j, usable].astype(np.float64).tolist()  # as core/targets/build._eligible
        geometry_path = assets / "geometry" / f"{name}.npz"
        cloud = clouds[name]
        geometry_spec, _ = derive_geometry(geometry_path, scale, cloud, cache=cache)
        # Some repaired objects share names with the old registry, but their volumes changed.
        with np.load(geometry_path, allow_pickle=False) as g:
            unit_volume = solid_mass_properties(g["visual_points"], g["visual_faces"])[0]
        objects.append(
            {
                "slot": slot,
                "object_key": key,
                **authored_object_fields(assets, authored[(name, scale)]),
                "geometry": geometry_spec,
                "scale": scale,
                "volume_m3": unit_volume * scale**3,
                "spawn_clearance_m": 0.0,
                "scene_profile": {
                    "binding": "dataset_registry",
                    "source_object_name": name,
                    "usable_rest_indices": usable,
                    "usable_rest_quaternions_xyzw": quats,
                    "usable_rest_heights_m": rest["start_height_m"][n, j, usable].astype(np.float64).tolist(),
                    "selected_rest_index": selected,
                },
            }
        )
    columns = {
        k: []
        for k in (
            "target_id",
            "object_slot",
            "palm_position_object_m",
            "palm_quaternion_object_xyzw",
            "hand_q_rad",
            "rest_quaternion_xyzw",
            "rest_height_m",
            "top_height_m",
        )
    }
    selected_rows = []
    order = sorted(range(rows), key=lambda r: (keys[slot_of[entry_of[r]]][0], r))
    for r in order:
        if not bool(arrays_in["done"][r]):
            raise ValueError(f"Row {r} is not done")
        slot = slot_of[entry_of[r]]
        obj = objects[slot]
        name, scale = entry_of[r]
        n, j = rest_name[name], rest_scale[round(scale, 6)]
        mode = obj["scene_profile"]["selected_rest_index"]
        p, q, h = (
            np.asarray(arrays_in[k][r], np.float64)
            for k in ("palm_position_object_m", "palm_quaternion_object_xyzw", "hand_qpos_grasp_rad")
        )
        if not (np.isfinite(p).all() and np.isfinite(q).all() and np.isfinite(h).all()):
            raise ValueError(f"Non-finite pose in row {r}")
        label = ID_BASE + r + 1
        rest_q = rest["start_quat_xyzw"][n, j, mode].astype(np.float64)  # as _eligible (not renormalized)
        for key, value in (
            ("target_id", label),
            ("object_slot", slot),
            ("palm_position_object_m", p),
            ("palm_quaternion_object_xyzw", q),
            ("hand_q_rad", h),
            ("rest_quaternion_xyzw", rest_q),
            ("rest_height_m", float(rest["start_height_m"][n, j, mode])),
            ("top_height_m", float(rest["top_height_m"][n, j, mode])),
        ):
            columns[key].append(value)
        selected_rows.append({"target_id": label, "shard": SHARD, "row": r, "object_key": obj["object_key"]})
    arrays = {
        key: np.asarray(value, dtype=np.int64 if key in ("target_id", "object_slot") else np.float64)
        for key, value in columns.items()
    }
    arrays["target_slot"] = np.arange(rows, dtype=np.int64)
    filters = {
        "train200_asset_version": 2,
        "selection": "sharpa_train200_all_rows",
        "target_field": "hand_qpos_grasp_rad",
        "target_id": f"{ID_BASE}+row+1",
        "eligibility": "every_entry_has_a_usable_rest_mode_of_the_lenient_rule",
        "rest_pose": "the_rest_tables_default_rest_index",
    }
    metadata = {
        "schema": SCHEMA,
        "joint_names": meta["joint_names"],
        "objects": objects,
        "filters": filters,
        "seed": 0,
        "parent_digest": None,
    }
    provenance = [
        {
            "producer": "target_set build",
            "inputs": {
                "dataset": stored(dataset),
                "meta_sha256": sha256_file(dataset / "meta.json"),
                "surface_clouds_sha256": sha256_file(clouds_file),
                "rest_pose_registry_sha256": sha256_file(rest_table),
                "authored_mass_manifest_sha256": sha256_file(assets / "manifest.json"),
                "shards": [{"shard": SHARD, "sha256": sha256_file(dataset / SHARD)}],
                "selected_rows": selected_rows,
            },
            "parameters": filters,
        }
    ]
    return TargetSet.create(
        metadata,
        arrays,
        asset_roots={AUTHORED_MASS_ROOT: str(assets), "derived": str(cache.root)},
        provenance=provenance,
    )


def main():
    import build_rest_mode_targets as BR

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--rest-table", type=Path, help="Rest table validated for these assets")
    parser.add_argument("--cache-root", type=Path, default=DERIVED)
    parser.add_argument("--output-root", type=Path, default=TARGET_SET_ROOT)
    parser.add_argument("--name", default=BASIC_TARGET_SET)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    rest_table = args.rest_table or args.assets / "rest_poses.npz"
    base = build_grasp_set(args.dataset, args.assets, args.cache_root, rest_table=rest_table)
    base = base.write(args.output_root / f"{args.name}-{base.digest[:12]}")
    rest, report = BR.build(base, rest_table)
    rest = rest.write(args.output_root / f"{args.name}_restmodes-{rest.digest[:12]}")
    from scripts.kestrel.targets.basic.mass import write_plan

    report.update(
        grasps=len(base.target_ids), grasp_set=stored(base.path), rest_set=stored(rest.path),
        grasp_mass_plan=stored(write_plan(base, args.assets)), mass_plan=stored(write_plan(rest, args.assets)),
        dataset=stored(args.dataset.resolve()), assets=stored(args.assets.resolve()),
        rest_table=stored(rest_table.resolve()),
    )
    if args.report:
        args.report.write_text(json.dumps(report, indent=1) + "\n")
    print(
        json.dumps({k: v for k, v in report.items() if k not in ("modes_per_object", "targets_per_object")}, indent=1)
    )


if __name__ == "__main__":
    main()

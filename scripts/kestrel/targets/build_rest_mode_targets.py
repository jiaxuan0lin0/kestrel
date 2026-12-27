"""Build a TargetSet of a parent set's grasps on every admitted rest mode of their objects (user 11-25: the extra rest
modes are extra placement samples in training).

The set keeps the parent's objects (one catalog slot per object, so the per-environment object assignment stays the
parent's); each target carries its own rest pose (TargetSet schema 4), and an environment's resets draw among all its
object's targets, so the rest mode changes across its episodes. The modes are the usable ones of the authored-mass
dataset's rest table (lenient rest rule, finalize_rest_poses.py); a grasp on its object's selected rest index keeps the
parent target's rest pose exactly (the old targets stay a subset), on another mode it takes the table's stored settled
pose (start quaternion, height, top).

The targets are every grasp of the parent on every admitted mode of its object, without any feasibility filter (user
11-25: any on-table orientation fits a reference - the policy moves or turns the object to reach it; a grasp the arm
cannot reach from a placement simply has no near start and starts from the hover start). A target's label is
case_label(parent target, rest index) (build_table_collision_targets: source_target_id * 32 + rest_index + 1).

    python scripts/kestrel/targets/build_rest_mode_targets.py --parent newton_pilot100x10_v3mass \
        --name newton_pilot100x10_restmodes [--output-root DIR] --report report.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from manipulation.tasks.kestrel.core.targets.authored_mass import DEFAULT_AUTHORED_MASS_DATASET  # noqa: E402
from manipulation.tasks.kestrel.core.targets.target_set import TARGET_SET_ROOT, TargetSet, load  # noqa: E402

from build_table_collision_targets import REST_SLOTS, case_label  # noqa: E402


REST_COLUMNS = ("rest_quaternion_xyzw", "rest_height_m", "top_height_m")


def selected_rest_index(obj) -> int:
    profile = obj["scene_profile"]
    return int(profile.get("selected_rest_index", profile["usable_rest_indices"][0]))


def modes(parent: TargetSet, rest_table: Path):
    """Per parent object slot its admitted rest modes [(mode, rest pose or None)]: None for the object's selected rest
    index (its targets keep their own rest pose), else the table's stored settled pose (quaternion, height, top)."""
    with np.load(rest_table, allow_pickle=False) as data:
        table = {key: np.array(data[key]) for key in ("object_name", "scales", "usable", "start_quat_xyzw",
                                                     "start_height_m", "top_height_m")}
    names = {str(name): i for i, name in enumerate(table["object_name"])}
    scales = np.round(table["scales"].astype(np.float64), 6)  # as in an object's name
    result = {}
    for slot, obj in enumerate(parent.metadata["objects"]):
        name = obj["scene_profile"]["source_object_name"]
        columns = np.flatnonzero(scales == round(obj["scale"], 6))
        if name not in names or len(columns) != 1:
            raise ValueError(f"{obj['object_key']}: no rest-table row")
        n, j = names[name], int(columns[0])
        selected = selected_rest_index(obj)
        admitted = np.flatnonzero(table["usable"][n, j]).tolist()
        if selected not in admitted:
            raise ValueError(f"{obj['object_key']}: the selected rest index {selected} is not admitted")
        rows = np.flatnonzero(parent.arrays["object_slot"] == slot)
        for column in REST_COLUMNS:
            values = parent.arrays[column][rows]
            if not (values == values[:1]).all():
                raise ValueError(f"{obj['object_key']}: the parent's targets rest in more than one pose")
        result[slot] = []
        for mode in admitted:
            if mode == selected:
                result[slot].append((mode, None))
                continue
            q = table["start_quat_xyzw"][n, j, mode].astype(np.float64)
            if abs(np.linalg.norm(q) - 1.0) > 1e-4:
                raise ValueError(f"{obj['object_key']}: the rest table's mode {mode} quaternion is not unit length")
            result[slot].append((mode, ((q / np.linalg.norm(q)).tolist(), float(table["start_height_m"][n, j, mode]),
                                        float(table["top_height_m"][n, j, mode]))))
    return result


def cases(parent: TargetSet, rest_table: Path):
    """Every (parent target slot, rest mode, rest pose or None, label): each grasp on every admitted rest mode of its
    object, in the parent's target order and the modes' order."""
    modes_of = modes(parent, rest_table)
    return [(slot, mode, pose, case_label(int(label), mode)) for slot, label in enumerate(parent.target_ids)
            for mode, pose in modes_of[int(parent.arrays["object_slot"][slot])]]


def assemble(parent: TargetSet, rest_table: Path, chosen):
    """The TargetSet of the cases ``chosen`` (cases()) on the parent's objects."""
    rest_table_sha256 = hashlib.sha256(Path(rest_table).read_bytes()).hexdigest()
    builds = [event for event in parent.header.provenance if event.get("producer") == "target_set build"]
    if len(builds) != 1:
        raise ValueError("The parent needs one dataset build provenance event")
    source_rows = {row["target_id"]: row for row in builds[0]["inputs"]["selected_rows"]}
    columns = {key: [] for key in ("target_id", "object_slot", "palm_position_object_m", "palm_quaternion_object_xyzw",
                                   "hand_q_rad", *REST_COLUMNS)}
    rows, scene_cases = [], []
    for slot, mode, pose, label in chosen:
        columns["target_id"].append(label)
        columns["object_slot"].append(int(parent.arrays["object_slot"][slot]))
        for key in ("palm_position_object_m", "palm_quaternion_object_xyzw", "hand_q_rad"):
            columns[key].append(parent.arrays[key][slot])
        for key, value in zip(REST_COLUMNS, [parent.arrays[key][slot] for key in REST_COLUMNS] if pose is None
                              else pose):
            columns[key].append(value)
        original = int(parent.target_ids[slot])
        rows.append({**copy.deepcopy(source_rows[original]), "target_id": label})
        scene_cases.append({"target_id": label, "original_target_id": original,
                            "object_key": parent.metadata["objects"][columns["object_slot"][-1]]["object_key"],
                            "rest_index": int(mode)})
    arrays = {key: np.asarray(values, dtype=np.int64 if key in ("target_id", "object_slot") else np.float64)
              for key, values in columns.items()}
    arrays["target_slot"] = np.arange(len(chosen), dtype=np.int64)
    metadata = copy.deepcopy(parent.metadata)
    filters = {"selection": "parent_grasps_on_every_admitted_rest_mode", "source_target_set": parent.digest,
               "case_id": f"source_target_id*{REST_SLOTS}+rest_index+1", "rest_pose_table_sha256": rest_table_sha256}
    metadata.update(parent_digest=parent.digest, filters={**metadata["filters"], **filters})
    event = copy.deepcopy(builds[0])
    event["inputs"].update(parent_target_set=parent.digest, rest_pose_table_sha256=rest_table_sha256,
                           selected_rows=rows, scene_cases=scene_cases)
    event["parameters"] = metadata["filters"]
    return TargetSet.create(metadata, arrays, asset_roots=parent.asset_roots, provenance=[event])


def build(parent: TargetSet, rest_table: Path):
    """The rest-mode TargetSet (every grasp on every admitted mode of its object) and its report."""
    chosen = cases(parent, rest_table)
    target = assemble(parent, rest_table, chosen)
    objects = parent.metadata["objects"]
    original = {case_label(int(label), selected_rest_index(objects[int(parent.arrays["object_slot"][slot])]))
                for slot, label in enumerate(parent.target_ids)}
    labels = set(int(t) for t in target.target_ids)
    per_object = Counter(objects[int(parent.arrays["object_slot"][slot])]["object_key"] for slot, _, _, _ in chosen)
    modes_per_object = Counter()
    for slot, mode, _, _ in chosen:
        modes_per_object[int(parent.arrays["object_slot"][slot]), mode] = 1
    report = {"target_set": target.digest, "parent": parent.digest,
              "rest_pose_table_sha256": hashlib.sha256(Path(rest_table).read_bytes()).hexdigest(),
              "objects": len(target.metadata["objects"]), "targets": len(chosen),
              "original_combinations_included": len(original & labels),
              "modes_per_object": sorted(Counter(k for k, _ in modes_per_object).values()),
              "targets_per_object": sorted(per_object.values())}
    return target, report


def write_reference_inputs(target: TargetSet, parent: TargetSet) -> tuple[Path, Path]:
    """The set's reference-contact and hand-patch tables: a target's contacts are its parent grasp's (object frame, so
    independent of the rest pose) - the parent table's entries under the new labels; the patch table built from it
    (core/mdp/reference_patches.py build_for)."""
    from manipulation.tasks.kestrel.core.mdp import reference_patches
    from manipulation.tasks.kestrel.core.targets.reference_contacts import (
        read_reference_table, write_reference_table)

    payload, parent_digest = read_reference_table(parent.path)
    entries = {int(entry["target_id"]): entry for entry in payload["targets"]}
    origin = {row["target_id"]: row["original_target_id"]
              for row in [e for e in target.header.provenance if e.get("producer") == "target_set build"][0]
              ["inputs"]["scene_cases"]}
    targets = []
    for label in sorted(int(t) for t in target.target_ids):
        entry = copy.deepcopy(entries[origin[label]])
        entry["target_id"] = label
        targets.append(entry)
    payload = {**copy.deepcopy(payload), "target_set": target.digest, "targets": targets}
    table = write_reference_table(target, payload, provenance=[{
        "producer": "build_rest_mode_targets", "inputs": {"parent_target_set": parent.digest,
                                                         "parent_reference_table_digest": parent_digest},
        "parameters": {"contacts": "the parent grasp's entry under the rest-mode label"}}])
    patches = reference_patches.write_patch_table(
        str(target.path), reference_patches.patch_arrays(reference_patches.build_for(str(target.path))))
    return table, patches


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--rest-poses", type=Path, default=DEFAULT_AUTHORED_MASS_DATASET / "rest_poses.npz")
    parser.add_argument("--output-root", type=Path, default=TARGET_SET_ROOT)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    parent = load(args.parent)
    target, report = build(parent, args.rest_poses)
    target = target.write(args.output_root / f"{args.name}-{target.digest[:12]}")
    write_reference_inputs(target, parent)
    report["directory"] = str(target.path)
    args.report.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("modes_per_object", "targets_per_object")}, indent=1))


if __name__ == "__main__":
    main()

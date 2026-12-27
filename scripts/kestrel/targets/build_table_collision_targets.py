"""Build PoseSearch inputs for the colliding grasp/rest-pose cases only."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manipulation.h22_hand import H22_JOINT_NAMES
from manipulation.h22_joint_limits import h22_joint_limits_rad
from manipulation.tasks.kestrel.core.targets.authored_mass import DEFAULT_AUTHORED_MASS_DATASET
from manipulation.tasks.kestrel.core.targets.derived_inputs import write_assembled_header
from manipulation.tasks.kestrel.core.targets.target_set import (REST_SLOTS, TargetSet, case_label,  # noqa: F401
                                                                 load, sha256_file)


def build_cases(parent: TargetSet, report: dict, rest_table: Path, *, report_sha256: str):
    # The stored reports carry this name: a file-format identifier.
    if (report.get("schema") != "functional_grasping_table_collision_cases" or report.get("version") != 1
            or report.get("target_set") != parent.digest or report.get("clearance_threshold_m") != 0.0):
        raise ValueError("Table-collision report is not bound to the supplied TargetSet")
    parent_slots = {label: slot for slot, label in enumerate(parent.target_ids)}
    source_events = [event for event in parent.header.provenance if event.get("producer") == "target_set build"]
    if len(source_events) != 1:
        raise ValueError("Parent requires one dataset build provenance event")
    original_event = source_events[0]
    original_rows = {row["target_id"]: row for row in original_event["inputs"]["selected_rows"]}
    with np.load(rest_table, allow_pickle=False) as data:
        rest_names = {str(name): i for i, name in enumerate(data["object_name"])}
        rest_scales = np.asarray(data["scales"], dtype=np.float32)
        top_heights = np.array(data["top_height_m"], copy=True)
    objects, variants, columns, source_rows, identities = [], {}, {
        key: [] for key in ("target_id", "object_slot", "palm_position_object_m", "palm_quaternion_object_xyzw",
                            "hand_q_rad", "rest_quaternion_xyzw", "rest_height_m", "top_height_m")}, [], []
    seen = set()
    for row in report["cases"]:
        clearance = row["hand_table_clearance_m"]
        if not isinstance(clearance, (int, float)) or not np.isfinite(clearance):
            raise ValueError("Invalid table clearance")
        if row["table_collision"] is not (clearance < 0.0):
            raise ValueError("Table-collision flag does not match clearance")
        if clearance >= 0:
            continue
        original_id = row["target_id"]
        if original_id not in parent_slots or original_id not in original_rows:
            raise ValueError("Collision case has no parent target/dataset row")
        slot = parent_slots[original_id]
        object_slot = int(parent.arrays["object_slot"][slot])
        obj = parent.metadata["objects"][object_slot]
        if row["object_slot"] != object_slot or row["object_key"] != obj["object_key"]:
            raise ValueError("Collision case object differs from its parent target")
        profile, rest = obj["scene_profile"], row["rest_index"]
        if rest not in profile["usable_rest_indices"]:
            raise ValueError("Collision case is not a validated rest pose")
        ri = profile["usable_rest_indices"].index(rest)
        if (row["rest_quaternion_xyzw"] != profile["usable_rest_quaternions_xyzw"][ri]
                or row["rest_height_m"] != profile["usable_rest_heights_m"][ri]):
            raise ValueError("Collision case rest pose differs from the validated parent")
        label = case_label(original_id, rest)
        if label in seen:
            raise ValueError("Duplicate collision case")
        seen.add(label)
        source_name = profile["source_object_name"]
        scale_slots = np.flatnonzero(rest_scales == np.float32(obj["scale"]))
        if source_name not in rest_names or len(scale_slots) != 1:
            raise ValueError("Missing rest-pose height")
        variant = (object_slot, rest)
        if variant not in variants:
            new_obj = copy.deepcopy(obj)
            new_obj["slot"] = len(objects)
            new_obj["object_key"] = f"{obj['object_key']}__rest{rest:02d}"
            new_obj["scene_profile"]["selected_rest_index"] = rest
            new_obj["scene_profile"]["parent_object_key"] = obj["object_key"]
            variants[variant] = len(objects)
            objects.append(new_obj)
        case_slot = variants[variant]
        columns["target_id"].append(label); columns["object_slot"].append(case_slot)
        for name in ("palm_position_object_m", "palm_quaternion_object_xyzw", "hand_q_rad"):
            columns[name].append(parent.arrays[name][slot])
        # The case's rest pose (TargetSet schema 4: the target's own).
        columns["rest_quaternion_xyzw"].append(row["rest_quaternion_xyzw"])
        columns["rest_height_m"].append(row["rest_height_m"])
        columns["top_height_m"].append(float(top_heights[rest_names[source_name], int(scale_slots[0]), rest]))
        source_rows.append({**copy.deepcopy(original_rows[original_id]), "target_id": label,
                            "object_key": objects[case_slot]["object_key"]})
        identities.append({"target_id": label, "original_target_id": original_id,
                           "object_key": obj["object_key"], "rest_index": rest,
                           "hand_table_clearance_m": clearance})
    if not seen:
        raise ValueError("There are no table-colliding grasp/rest-pose cases")
    arrays = {key: np.asarray(values, dtype=np.int64 if key in ("target_id", "object_slot") else np.float64)
              for key, values in columns.items()}
    arrays["target_slot"] = np.arange(len(arrays["target_id"]), dtype=np.int64)
    metadata = copy.deepcopy(parent.metadata)
    metadata.update(objects=objects, parent_digest=parent.digest,
        filters={**metadata["filters"], "selection": "negative_hand_table_clearance_per_rest_pose",
                 "source_target_set": parent.digest, "case_id": f"source_target_id*{REST_SLOTS}+rest_index+1"})
    event = copy.deepcopy(original_event)
    event["inputs"].update(parent_target_set=parent.digest, collision_report_sha256=report_sha256,
                           selected_rows=source_rows, scene_cases=identities)
    event["parameters"] = metadata["filters"]
    return TargetSet.create(metadata, arrays, asset_roots=parent.asset_roots, provenance=[event])


def write_direct_starts(target: TargetSet):
    """Use measured grasp q as the reset state and its bounded position command.

    This is a direct dataset initialization, with no per-target preload search
    or claim that the target has been physically validated in the training scene.
    """
    soft = np.asarray(h22_joint_limits_rad(H22_JOINT_NAMES, kind="soft"), dtype=np.float32).astype(np.float64)
    rows, clipped = [], 0
    for target_id in target.target_ids:
        item = target.target(target.target_ids.index(target_id))
        q = np.asarray(item.hand_q_rad, dtype=np.float64)
        command = np.clip(q, soft[:, 0], soft[:, 1])
        clipped += int(np.any(command != q))
        rows.append({"target_id": target_id, "palm_position_object_m": list(item.palm_position_object_m),
                     "palm_quaternion_object_xyzw": list(item.palm_quaternion_object_xyzw),
                     "hand_q_rad": list(item.hand_q_rad), "hand_command_rad": command.tolist()})
    document = {"schema": "search_start_table", "version": 2, "target_set": target.digest,
                "kind": "measured_grasp_direct_initialization", "physically_calibrated": False,
                "command": "measured_grasp_joint_angles_clipped_to_soft_command_limits", "starts": rows}
    path = target.path / "derived" / "dataset_direct_starts.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    wire = json.dumps(document, separators=(",", ":"), allow_nan=False) + "\n"
    if path.exists() and path.read_text() != wire:
        raise FileExistsError(f"Refusing to replace a different start table: {path}")
    if not path.exists():
        path.write_text(wire)
        write_assembled_header(path, "derived_input/search_start_table", target_set=target.digest,
            provenance=[{"producer": "build_table_collision_targets", "inputs": {"target_set": target.digest},
                         "parameters": {"physically_calibrated": False, "command": document["command"]}}])
    return path, clipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-set", required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--rest-poses", type=Path, default=DEFAULT_AUTHORED_MASS_DATASET / "rest_poses.npz",
                        help="The rest-pose table (the authored-mass dataset's, lenient rule).")
    parser.add_argument("--output-root", type=Path, default=ROOT / "manipulation/tasks/kestrel/data/target_sets")
    args = parser.parse_args()
    parent = load(args.target_set)
    target = build_cases(parent, json.loads(args.cases.read_text()), args.rest_poses, report_sha256=sha256_file(args.cases))
    target = target.write(args.output_root / f"newton_table_collision-{target.digest[:12]}")
    start_path, clipped = write_direct_starts(target)
    print(json.dumps({"target_set": str(target.path), "digest": target.digest,
                      "collision_cases": len(target.target_ids), "object_rest_variants": len(target.metadata["objects"]),
                      "start_table": str(start_path), "clipped_commands": clipped}, indent=2))


if __name__ == "__main__":
    main()

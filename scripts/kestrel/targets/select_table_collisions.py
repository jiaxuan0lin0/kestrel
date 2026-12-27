"""Find target/rest-pose cases where the hand intersects the table.

Evaluate every v2-validated rest orientation for each selected object.  The
candidate grasp itself is unchanged; a target may be clear for one rest pose
and intersect the table for another.
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manipulation.robots.h22_hand_geometry import H22HandGeometry, quaternion_matrix
from manipulation.tasks.kestrel.core.targets.target_set import load

HAND_COLLISION_HULLS_PATH = (ROOT / "assets/robots/h22_wave/contact_surfaces"
                             / "hand_collision_hulls.json")
HAND_COLLISION_HULLS_SCHEMA = "sharpa_hand_collision_hulls"


@lru_cache(maxsize=2)
def load_hand_collision_hulls(path: str = str(HAND_COLLISION_HULLS_PATH)) -> dict[str, np.ndarray]:
    """The hand's collision hulls (assets/robots/h22_wave/contact_surfaces/hand_collision_hulls.json): body name -> vertices (K, 3) [m] in the
    body frame."""
    payload = json.loads(Path(path).read_text())
    if payload.get("schema") != HAND_COLLISION_HULLS_SCHEMA or payload.get("version") != 1:
        raise ValueError(f"{path} is not a version-1 hand collision hull table.")
    hulls = {}
    for name, vertices in payload["bodies"].items():
        array = np.asarray(vertices, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != 3 or len(array) < 4 or not np.isfinite(array).all():
            raise ValueError(f"{path}: body {name} needs at least four finite vertices.")
        hulls[name] = array
    return hulls


@lru_cache(maxsize=1)
def _reference_hand_geometry():
    """Load the immutable URDF and hand collision meshes once per process."""
    return H22HandGeometry()


def reference_rest_clearance(hand_q_rad, palm_position_object_m, palm_quaternion_object_xyzw, rest_quaternion_xyzw,
                             rest_height_m: float) -> float:
    """h_rest [m] of a grasp given by its joints and palm pose in the object frame (URDF kinematics, the hulls): the
    hand's lowest point above the table plane with the object at its rest pose (origin ``rest_height_m`` up)."""
    frames = _reference_hand_geometry().link_frames(np.asarray(hand_q_rad, dtype=np.float64))
    palm = quaternion_matrix(palm_quaternion_object_xyzw)
    position = np.asarray(palm_position_object_m, dtype=np.float64)
    up = quaternion_matrix(rest_quaternion_xyzw)[2, :]
    lowest = math.inf
    for name, vertices in load_hand_collision_hulls().items():
        rotation, translation = frames[name]
        lowest = min(lowest, float((((vertices @ rotation.T + translation) @ palm.T + position) @ up).min()))
    return float(rest_height_m) + lowest


def select_collisions(target_set, *, reference_checks=5):
    """Return all per-target/usable-rest clearances in native hand geometry."""
    geometry = H22HandGeometry()
    hulls = load_hand_collision_hulls()
    rows, checked = [], 0
    for slot, label in enumerate(target_set.target_ids):
        target = target_set.target(slot)
        object_slot = int(target_set.arrays["object_slot"][slot])
        obj = target_set.metadata["objects"][object_slot]
        profile = obj["scene_profile"]
        indices = profile["usable_rest_indices"]
        quaternions = profile["usable_rest_quaternions_xyzw"]
        heights = profile["usable_rest_heights_m"]
        if not indices or len(indices) != len(quaternions) or len(indices) != len(heights):
            raise ValueError(f"Missing validated v2 rest poses for {target.object_key}")
        frames = geometry.link_frames(np.asarray(target.hand_q_rad, dtype=np.float64))
        palm = quaternion_matrix(target.palm_quaternion_object_xyzw)
        position = np.asarray(target.palm_position_object_m, dtype=np.float64)
        points = np.concatenate([((vertices @ frames[name][0].T + frames[name][1]) @ palm.T + position)
                                 for name, vertices in hulls.items()])
        up = np.asarray([quaternion_matrix(q)[2, :] for q in quaternions], dtype=np.float64)
        clearances = np.asarray(heights, dtype=np.float64) + np.min(points @ up.T, axis=0)
        if not np.isfinite(clearances).all():
            raise ValueError(f"Nonfinite table clearance for target {label}")
        for index, quaternion, height, clearance in zip(indices, quaternions, heights, clearances, strict=True):
            if checked < reference_checks:
                expected = reference_rest_clearance(target.hand_q_rad, target.palm_position_object_m,
                    target.palm_quaternion_object_xyzw, quaternion, height)
                if not np.isclose(clearance, expected, rtol=0, atol=1e-10):
                    raise ValueError("Cached-geometry table clearance differs from the native reference")
                checked += 1
            rows.append({"target_id": label, "object_key": target.object_key, "object_slot": object_slot,
                         "rest_index": int(index), "rest_quaternion_xyzw": list(quaternion),
                         "rest_height_m": float(height), "hand_table_clearance_m": float(clearance),
                         "table_collision": bool(clearance < 0.0)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-set", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target = load(args.target_set)
    rows = select_collisions(target)
    collisions = [row for row in rows if row["table_collision"]]
    counts = Counter(row["object_key"] for row in collisions)
    # The stored reports carry this name: a file-format identifier.
    result = {"schema": "functional_grasping_table_collision_cases", "version": 1,
              "target_set": target.digest,
              "criterion": "hand_cooked_collision_hull_below_table_at_v2_usable_rest_pose",
              "clearance_threshold_m": 0.0, "targets": len(target.target_ids),
              "objects": len(target.metadata["objects"]), "rest_pose_cases": len(rows),
              "collision_cases": len(collisions),
              "collision_targets": len({row["target_id"] for row in collisions}),
              "collision_objects": len(counts), "collision_cases_by_object": dict(counts),
              "cases": rows}
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: result[key] for key in ("target_set", "targets", "objects", "rest_pose_cases",
                                                   "collision_cases", "collision_targets", "collision_objects")},
                     indent=2))


if __name__ == "__main__":
    main()

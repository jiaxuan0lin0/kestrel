"""Source grasps for the other sizes of an object, from its grasps at one size.

    python scripts/kestrel/grasps/resize_grasps.py GRASPS OUTPUT --factors 0.8 0.9 1 1.1 1.2

GRASPS and OUTPUT are folders with shard_000.npz and meta.json. The hand keeps its joint angles and its place relative to the
middle of its contacts, and the contacts move with the surface. The fingers then no longer fit exactly: Dexonomy's
refinement (step 4 of train/prepare.sh) closes the hand on the new size. All rows of the first factor come first.
"""

import argparse
import json
from pathlib import Path

import numpy as np

OBJECTS = ("object_name", "points", "rest_quat_xyzw", "rest_height", "joint_names")
SAME = ("object_index", "done", "hand_qpos_grasp_rad", "hand_qpos_pregrasp_rad", "palm_quaternion_object_xyzw",
        "squeeze_joint_torque_nm")


def resize(data: dict[str, np.ndarray], factors: list[float]) -> dict[str, np.ndarray]:
    n, times = len(data["object_index"]), len(factors)
    count = np.diff(data["contact_offset"].astype(np.int64))
    if not count.all():
        raise ValueError(f"Grasps without a contact: rows {np.flatnonzero(count == 0)[:20].tolist()}")
    contact = data["contact_point_object_m"].astype(np.float64)
    middle = np.add.reduceat(contact, data["contact_offset"][:-1].astype(np.int64)) / count[:, None]
    palm = data["palm_position_object_m"].astype(np.float64)
    out = {key: data[key] for key in OBJECTS} | {key: np.concatenate([data[key]] * times) for key in SAME}
    out["obj_scale"] = np.concatenate([(data["obj_scale"].astype(np.float64) * f).astype(np.float32) for f in factors])
    out["palm_position_object_m"] = np.concatenate([palm + (f - 1.0) * middle for f in factors]).astype(np.float32)
    out["contact_point_object_m"] = np.concatenate([contact * f for f in factors]).astype(np.float32)
    for key in ("contact_link", "contact_normal_object"):
        out[key] = np.concatenate([data[key]] * times)
    out["contact_offset"] = np.concatenate([[0], np.cumsum(np.tile(count, times))]).astype(np.int32)
    return out | {"parent_row": np.tile(np.arange(n), times)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("grasps", type=Path)
    parser.add_argument("output", type=Path, help="a new folder")
    parser.add_argument("--factors", type=float, nargs="+", required=True)
    args = parser.parse_args()
    with np.load(args.grasps / "shard_000.npz", allow_pickle=False) as shard:
        out = resize({key: shard[key] for key in shard.files}, args.factors)
    args.output.mkdir(parents=True)
    np.savez(args.output / "shard_000.npz", **out)
    meta = json.loads((args.grasps / "meta.json").read_text()) | {"grasps": len(out["object_index"])}
    (args.output / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(out['object_index'])} grasps at the factors {args.factors}: {args.output}")


if __name__ == "__main__":
    main()

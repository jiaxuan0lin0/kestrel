"""The contact labels of a grasp dataset (``functional_grasping.grasp_labels/v2``), the input of the reference-contact
table (core/targets/reference_contacts.py).

The dataset's ``contact_*`` were measured on the object's surface at the grasp itself (measure_contacts.py), so every
contact is valid. Per grasp: palm pose, hand joints and ``radius_m`` (object scale x the largest distance of its point
cloud from the origin). Per contact: link, part group, ``contact_point_unit`` (metres / radius_m), outward normal and
``contact_depth_mm`` (positive: inside the object).

    python scripts/kestrel/newton_producers/build_grasp_labels.py --dataset .../dataset --output .../labels
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SCHEMA = "functional_grasping.grasp_labels/v2"


def part_group(link: str) -> int:
    """The part group of a contact link: 0 thumb distal, 1 other distal, 2 middle, 3 proximal, 4 base, 5 palm."""
    if link == "right_thumb_DP":
        return 0
    if link.endswith("_DP"):
        return 1
    if link.endswith("_MP"):
        return 2
    if link.endswith("_PP"):
        return 3
    if link == "right_hand_C_MC":
        return 5
    return 4  # MCP_VL / CMC_VL / thumb MC / pinky MC


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Directory of grasp_labels_000.npz / .json.")
    args = parser.parse_args()
    with np.load(args.dataset / "shard_000.npz", allow_pickle=False) as shard:
        d = {key: np.array(shard[key]) for key in shard.files}
    links = json.loads((args.dataset / "meta.json").read_text())["contact_links"]
    if "contact_separation_m" not in d:
        raise ValueError("The dataset's contacts were not measured at its grasps (no contact_separation_m).")
    obj = d["object_index"].astype(np.int64)
    scale = d["obj_scale"].astype(np.float64)
    radius = (np.linalg.norm(d["points"].astype(np.float64), axis=-1).max(-1)[obj] * scale).astype(np.float32)
    offset = d["contact_offset"].astype(np.int64)
    owner = np.repeat(np.arange(len(obj)), np.diff(offset))
    link = d["contact_link"].astype(np.uint8)
    group = np.asarray([part_group(name) for name in links], np.int8)[link]
    arrays = {"schema": np.asarray(SCHEMA), "object_name": d["object_name"], "object_index": obj.astype(np.int32),
              "obj_scale": d["obj_scale"].astype(np.float32), "radius_m": radius,
              "has_mesh": np.ones(len(obj), bool), "rl_eligible": np.ones(len(obj), bool),
              "palm_position_object_m": d["palm_position_object_m"].astype(np.float32),
              "palm_quaternion_object_xyzw": d["palm_quaternion_object_xyzw"].astype(np.float32),
              "hand_qpos_grasp_rad": d["hand_qpos_grasp_rad"].astype(np.float32),
              "contact_offset": offset, "contact_link": link, "contact_group": group,
              "contact_point_unit": (d["contact_point_object_m"] / radius[owner, None]).astype(np.float32),
              "contact_normal": d["contact_normal_object"].astype(np.float16),
              "contact_valid": np.ones(len(link), bool),
              "contact_depth_mm": np.clip(-1000.0 * d["contact_separation_m"], -6.0e4, 6.0e4).astype(np.float16)}
    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output / "grasp_labels_000.npz"
    partial = args.output / "grasp_labels_000.partial.npz"
    np.savez(partial, **arrays)
    partial.replace(out)
    fingers = np.zeros((len(obj), 5), bool)
    finger_of_link = np.asarray([next((f for f, n in enumerate(("thumb", "index", "middle", "ring", "pinky"))
                                       if f"_{n}_" in name), -1) for name in links])
    f = finger_of_link[link]
    np.logical_or.at(fingers, (owner[f >= 0], f[f >= 0]), True)
    count = fingers.sum(1)
    summary = {"schema": SCHEMA, "dataset": str(args.dataset), "rows": int(len(obj)), "contacts": int(len(link)),
               "contacts_per_row_p0_p50_p100": np.percentile(np.diff(offset), (0, 50, 100)).tolist(),
               "fingers_touching_histogram": {int(k): int(v) for k, v in zip(*np.unique(count, return_counts=True))},
               "rows_under_2_fingers": int((count < 2).sum()), "contact_valid": "every contact (measured at the grasp)"}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

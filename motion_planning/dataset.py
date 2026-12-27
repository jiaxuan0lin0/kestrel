"""Default grasp dataset access for motion planning."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from manipulation.h22_hand import H22_JOINT_NAMES


DEFAULT_GRASP_DATASET_DIR = (
    Path(__file__).resolve().parents[1] / "datasets" / "h22_grasp_rows"
)
DEFAULT_HAND_TARGET_FIELD = "hand_qpos_grasp_rad"


@dataclass(frozen=True)
class GraspRow:
    """One dataset row with its paired pregrasp and grasp hand states."""

    shard_id: int
    row_index: int
    object_name: str
    obj_scale: float
    palm_position_object_m: np.ndarray
    palm_quaternion_object_xyzw: np.ndarray
    hand_qpos_pregrasp_rad: np.ndarray
    hand_qpos_grasp_rad: np.ndarray


def load_grasp_rows(
    shard_id: int,
    row_index: int,
    *,
    dataset_dir: str | Path = DEFAULT_GRASP_DATASET_DIR,
) -> GraspRow:
    """Load one grasp using the dataset's canonical joint order and row IDs."""

    if isinstance(shard_id, bool) or not isinstance(shard_id, int) or shard_id < 0:
        raise ValueError("shard_id must be a non-negative integer.")
    if isinstance(row_index, bool) or not isinstance(row_index, int) or row_index < 0:
        raise ValueError("row_index must be a non-negative integer.")
    root = Path(dataset_dir).expanduser().resolve()
    metadata = json.loads((root / "meta.json").read_text())
    if shard_id >= metadata["shards"]:
        raise ValueError(f"shard_id must be less than {metadata['shards']}.")
    if tuple(metadata["joint_names"]) != tuple(H22_JOINT_NAMES):
        raise ValueError("Dataset joint names do not match the H22 hand.")
    path = root / f"shard_{shard_id:03d}.npz"
    with np.load(path, allow_pickle=False) as shard:
        if tuple(shard["joint_names"].tolist()) != tuple(H22_JOINT_NAMES):
            raise ValueError(f"Joint names do not match the H22 hand in {path}.")
        count = len(shard[DEFAULT_HAND_TARGET_FIELD])
        if row_index >= count:
            raise IndexError(f"Row {row_index} is outside shard {shard_id} (size {count}).")
        if not bool(shard["done"][row_index]):
            raise ValueError(f"Grasp {shard_id}:{row_index} is incomplete.")
        object_index = int(shard["object_index"][row_index])
        return GraspRow(
            shard_id=shard_id,
            row_index=row_index,
            object_name=str(shard["object_name"][object_index]),
            obj_scale=float(shard["obj_scale"][row_index]),
            palm_position_object_m=shard["palm_position_object_m"][row_index].copy(),
            palm_quaternion_object_xyzw=shard["palm_quaternion_object_xyzw"][row_index].copy(),
            hand_qpos_pregrasp_rad=shard["hand_qpos_pregrasp_rad"][row_index].copy(),
            hand_qpos_grasp_rad=shard[DEFAULT_HAND_TARGET_FIELD][row_index].copy(),
        )

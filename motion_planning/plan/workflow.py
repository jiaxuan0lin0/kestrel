"""Worklist-driven generation of H22 finger trajectories."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

from .finger_motion import (
    FingerMotionPlannerCfg,
    NaturalFingerMotionPlanner,
    load_hand_qpos,
)


MOTION_PLANNING_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TARGET_POSE_DIR = MOTION_PLANNING_ROOT / "target_poses"
DEFAULT_TRAJECTORY_DIR = PROJECT_ROOT / "outputs" / "motion_planning" / "trajectories"
DEFAULT_WORKLIST_DIR = MOTION_PLANNING_ROOT / "worklists"
DEFAULT_PLANNING_WORKLIST = DEFAULT_WORKLIST_DIR / "trajectory_planning.json"
PLANNING_WORKLIST_SCHEMA = "h22_trajectory_planning_worklist"


@dataclass(frozen=True)
class PlannedTrajectory:
    """One trajectory written by :func:`plan_trajectories_from_worklist`."""

    target_pose_id: int
    target_pose_path: Path
    trajectory_path: Path
    frame_count: int
    dt_s: float
    duration_s: float


def plan_trajectories_from_worklist(
    worklist_path: str | Path = DEFAULT_PLANNING_WORKLIST,
    *,
    target_pose_dir: str | Path = DEFAULT_TARGET_POSE_DIR,
    trajectory_dir: str | Path = DEFAULT_TRAJECTORY_DIR,
) -> tuple[PlannedTrajectory, ...]:
    """Plan every numeric target ID listed in the planning worklist.

    All inputs are loaded before any output is written, so a missing or invalid
    target cannot leave behind a partially generated batch.
    """

    payload = _load_worklist(
        worklist_path,
        schema=PLANNING_WORKLIST_SCHEMA,
        required_keys={"target_pose_ids", "duration_s", "sample_dt_s"},
    )
    target_ids = _positive_unique_ids(payload["target_pose_ids"], "target_pose_ids")
    duration_s = _positive_float(payload["duration_s"], "duration_s")
    sample_dt_s = _positive_float(payload["sample_dt_s"], "sample_dt_s")

    source_dir = Path(target_pose_dir).expanduser().resolve()
    output_dir = Path(trajectory_dir).expanduser().resolve()
    target_paths = tuple(source_dir / f"{target_id}.json" for target_id in target_ids)
    targets = tuple(load_hand_qpos(path) for path in target_paths)

    planner = NaturalFingerMotionPlanner(
        FingerMotionPlannerCfg(
            duration_s=duration_s,
            sample_dt_s=sample_dt_s,
        )
    )
    trajectories = planner.plan_batch(np.stack(targets))

    results: list[PlannedTrajectory] = []
    for target_id, target_path, trajectory in zip(
        target_ids,
        target_paths,
        trajectories,
        strict=True,
    ):
        trajectory_path = trajectory.save_npz(output_dir / f"{target_id}.npz")
        results.append(
            PlannedTrajectory(
                target_pose_id=target_id,
                target_pose_path=target_path,
                trajectory_path=trajectory_path,
                frame_count=trajectory.q_rad.shape[0],
                dt_s=trajectory.dt_s,
                duration_s=trajectory.duration_s,
            )
        )
    return tuple(results)


def _load_worklist(
    path: str | Path,
    *,
    schema: str,
    required_keys: set[str],
) -> dict[str, Any]:
    input_path = Path(path).expanduser().resolve()
    payload = json.loads(input_path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Worklist must contain a JSON object: {input_path}")
    if payload.get("schema") != schema:
        raise ValueError(f"Unexpected worklist schema in {input_path}.")
    missing = required_keys - set(payload)
    if missing:
        raise ValueError(f"Worklist is missing fields: {sorted(missing)}.")
    return payload


def _positive_unique_ids(value: Any, name: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty JSON array.")
    result = tuple(_positive_int(item, name) for item in value)
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicate IDs.")
    return result


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} values must be positive integers.")
    return int(value)


def _positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite and positive.")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return result


__all__ = [
    "DEFAULT_PLANNING_WORKLIST",
    "DEFAULT_TARGET_POSE_DIR",
    "DEFAULT_TRAJECTORY_DIR",
    "DEFAULT_WORKLIST_DIR",
    "PLANNING_WORKLIST_SCHEMA",
    "PlannedTrajectory",
    "plan_trajectories_from_worklist",
]

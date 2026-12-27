"""Worklist-driven extraction of exact H22 trajectory frames."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

from ..plan.finger_motion import FingerTrajectory
from .trajectory_sampling import (
    normalized_hand_arc_length,
    select_hand_waypoint_indices_stratified,
)


MOTION_PLANNING_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAJECTORY_DIR = PROJECT_ROOT / "outputs" / "motion_planning" / "trajectories"
DEFAULT_SAMPLED_FRAME_DIR = (
    PROJECT_ROOT / "outputs" / "motion_planning" / "sampled_frames"
)
DEFAULT_WORKLIST_DIR = MOTION_PLANNING_ROOT / "worklists"
DEFAULT_SAMPLING_WORKLIST = DEFAULT_WORKLIST_DIR / "trajectory_sampling.json"
SAMPLING_WORKLIST_SCHEMA = "h22_trajectory_sampling_worklist"


@dataclass(frozen=True)
class SampledTrajectoryFrames:
    """One exact-frame archive written by :func:`sample_frames_from_worklist`."""

    trajectory_id: int
    trajectory_path: Path
    sampled_frame_path: Path
    source_indices: tuple[int, ...]


def sample_frames_from_worklist(
    worklist_path: str | Path = DEFAULT_SAMPLING_WORKLIST,
    *,
    trajectory_dir: str | Path = DEFAULT_TRAJECTORY_DIR,
    sampled_frame_dir: str | Path = DEFAULT_SAMPLED_FRAME_DIR,
) -> tuple[SampledTrajectoryFrames, ...]:
    """Extract exact source frames for every trajectory ID in the worklist.

    The output is not a uniformly timed trajectory. It records the selected
    source indices, their original timestamps, and their normalized joint-space
    arc progress alongside the selected 22-joint positions.
    """

    payload = _load_worklist(
        worklist_path,
        schema=SAMPLING_WORKLIST_SCHEMA,
        required_keys={
            "trajectory_ids",
            "sample_count",
            "progress_range",
            "include_progress_bounds",
        },
    )
    trajectory_ids = _positive_unique_ids(payload["trajectory_ids"], "trajectory_ids")
    sample_count = _positive_int(payload["sample_count"], "sample_count")
    progress_range = _progress_range(payload["progress_range"])
    include_progress_bounds = payload["include_progress_bounds"]
    if not isinstance(include_progress_bounds, bool):
        raise ValueError("include_progress_bounds must be a bool.")

    source_dir = Path(trajectory_dir).expanduser().resolve()
    output_dir = Path(sampled_frame_dir).expanduser().resolve()
    trajectory_paths = tuple(
        source_dir / f"{trajectory_id}.npz" for trajectory_id in trajectory_ids
    )

    # Preflight the complete batch before writing anything.
    sampled: list[tuple[FingerTrajectory, np.ndarray, np.ndarray]] = []
    for trajectory_path in trajectory_paths:
        trajectory = FingerTrajectory.load_npz(trajectory_path)
        progress = normalized_hand_arc_length(trajectory.q_rad)
        indices = np.asarray(
            select_hand_waypoint_indices_stratified(
                trajectory.q_rad,
                sample_count=sample_count,
                progress_range=progress_range,
                include_progress_bounds=include_progress_bounds,
            ),
            dtype=np.int64,
        )
        sampled.append((trajectory, progress, indices))

    results: list[SampledTrajectoryFrames] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for trajectory_id, trajectory_path, (trajectory, progress, indices) in zip(
        trajectory_ids,
        trajectory_paths,
        sampled,
        strict=True,
    ):
        output_path = (output_dir / f"{trajectory_id}.npz").resolve()
        with output_path.open("wb") as output_file:
            np.savez_compressed(
                output_file,
                q_rad=trajectory.q_rad[indices],
                source_indices=indices,
                path_progress=progress[indices],
                time_s=indices.astype(np.float64) * trajectory.dt_s,
                source_dt_s=trajectory.dt_s,
            )
        results.append(
            SampledTrajectoryFrames(
                trajectory_id=trajectory_id,
                trajectory_path=trajectory_path,
                sampled_frame_path=output_path,
                source_indices=tuple(int(index) for index in indices),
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


def _progress_range(value: Any) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("progress_range must contain exactly two numbers.")
    if any(isinstance(item, bool) for item in value):
        raise ValueError("progress_range must satisfy 0 <= low < high <= 1.")
    low, high = (float(item) for item in value)
    if not math.isfinite(low) or not math.isfinite(high) or not 0.0 <= low < high <= 1.0:
        raise ValueError("progress_range must satisfy 0 <= low < high <= 1.")
    return low, high


__all__ = [
    "DEFAULT_SAMPLED_FRAME_DIR",
    "DEFAULT_SAMPLING_WORKLIST",
    "DEFAULT_TRAJECTORY_DIR",
    "DEFAULT_WORKLIST_DIR",
    "SAMPLING_WORKLIST_SCHEMA",
    "SampledTrajectoryFrames",
    "sample_frames_from_worklist",
]

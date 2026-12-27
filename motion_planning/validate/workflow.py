"""Worklist and provenance checks for H22 PhysX reset validation."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

from ..plan.finger_motion import FingerTrajectory
from ..sample.trajectory_sampling import normalized_hand_arc_length


MOTION_PLANNING_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAJECTORY_DIR = PROJECT_ROOT / "outputs" / "motion_planning" / "trajectories"
DEFAULT_SAMPLED_FRAME_DIR = (
    PROJECT_ROOT / "outputs" / "motion_planning" / "sampled_frames"
)
DEFAULT_VALIDATION_REPORT_DIR = (
    PROJECT_ROOT / "outputs" / "motion_planning" / "validation_reports"
)
DEFAULT_VALIDATION_SHEET_DIR = (
    PROJECT_ROOT / "outputs" / "motion_planning" / "validation_sheets"
)
DEFAULT_WORKLIST_DIR = MOTION_PLANNING_ROOT / "worklists"
DEFAULT_VALIDATION_WORKLIST = DEFAULT_WORKLIST_DIR / "trajectory_validation.json"
VALIDATION_WORKLIST_SCHEMA = "h22_trajectory_validation_worklist"


@dataclass(frozen=True)
class TrajectoryValidationJob:
    """One sampled archive and its ID-derived PhysX validation outputs."""

    trajectory_id: int
    trajectory_path: Path
    sampled_frame_path: Path
    source_indices: tuple[int, ...]
    reset_pool_path: Path
    report_path: Path
    sheet_path: Path
    minimum_hand_rms_rad: float
    object_yaws_rad: tuple[float, ...]


def validation_jobs_from_worklist(
    worklist_path: str | Path = DEFAULT_VALIDATION_WORKLIST,
    *,
    trajectory_dir: str | Path = DEFAULT_TRAJECTORY_DIR,
    sampled_frame_dir: str | Path = DEFAULT_SAMPLED_FRAME_DIR,
    reset_pool_dir: str | Path | None = None,
    report_dir: str | Path = DEFAULT_VALIDATION_REPORT_DIR,
    sheet_dir: str | Path = DEFAULT_VALIDATION_SHEET_DIR,
) -> tuple[TrajectoryValidationJob, ...]:
    """Resolve and preflight every sampled archive listed for validation."""

    payload = _load_worklist(
        worklist_path,
        schema=VALIDATION_WORKLIST_SCHEMA,
        required_keys={
            "trajectory_ids",
            "minimum_hand_rms_rad",
            "object_yaws_rad",
        },
    )
    trajectory_ids = _positive_unique_ids(payload["trajectory_ids"], "trajectory_ids")
    minimum_hand_rms_rad = _nonnegative_float(
        payload["minimum_hand_rms_rad"],
        "minimum_hand_rms_rad",
    )
    object_yaws_rad = _finite_float_list(
        payload["object_yaws_rad"],
        "object_yaws_rad",
    )

    source_dir = Path(trajectory_dir).expanduser().resolve()
    sampled_dir = Path(sampled_frame_dir).expanduser().resolve()
    if reset_pool_dir is None:
        from .reset_pool import VALIDATED_RESET_POOL_DIR

        pool_dir = VALIDATED_RESET_POOL_DIR
    else:
        pool_dir = Path(reset_pool_dir).expanduser().resolve()
    resolved_report_dir = Path(report_dir).expanduser().resolve()
    resolved_sheet_dir = Path(sheet_dir).expanduser().resolve()

    trajectory_paths = tuple(
        source_dir / f"{trajectory_id}.npz" for trajectory_id in trajectory_ids
    )
    sampled_frame_paths = tuple(
        sampled_dir / f"{trajectory_id}.npz" for trajectory_id in trajectory_ids
    )
    missing = tuple(
        path
        for path in (*trajectory_paths, *sampled_frame_paths)
        if not path.is_file()
    )
    if missing:
        missing_paths = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"Validation inputs do not exist: {missing_paths}"
        )

    jobs: list[TrajectoryValidationJob] = []
    for trajectory_id, trajectory_path, sampled_frame_path in zip(
        trajectory_ids,
        trajectory_paths,
        sampled_frame_paths,
        strict=True,
    ):
        source_indices = validate_sampled_frame_archive(
            sampled_frame_path,
            trajectory_path,
        )
        jobs.append(
            TrajectoryValidationJob(
                trajectory_id=trajectory_id,
                trajectory_path=trajectory_path,
                sampled_frame_path=sampled_frame_path,
                source_indices=source_indices,
                reset_pool_path=(pool_dir / f"{trajectory_id}.json").resolve(),
                report_path=(resolved_report_dir / f"{trajectory_id}.json").resolve(),
                sheet_path=(resolved_sheet_dir / f"{trajectory_id}.png").resolve(),
                minimum_hand_rms_rad=minimum_hand_rms_rad,
                object_yaws_rad=object_yaws_rad,
            )
        )
    return tuple(jobs)


def validate_sampled_frame_archive(
    sampled_frame_path: str | Path,
    trajectory_path: str | Path,
) -> tuple[int, ...]:
    """Exactly cross-check one sampled-frame archive against its trajectory."""

    sampled_path = Path(sampled_frame_path).expanduser().resolve()
    trajectory = FingerTrajectory.load_npz(trajectory_path)
    with np.load(sampled_path, allow_pickle=False) as payload:
        expected_fields = {
            "path_progress",
            "q_rad",
            "source_dt_s",
            "source_indices",
            "time_s",
        }
        if set(payload.files) != expected_fields:
            raise ValueError(
                f"Sampled-frame fields do not match the schema: {sampled_path}"
            )
        sampled_q = np.asarray(payload["q_rad"], dtype=np.float64)
        source_indices = np.asarray(payload["source_indices"])
        sampled_progress = np.asarray(payload["path_progress"], dtype=np.float64)
        sampled_time = np.asarray(payload["time_s"], dtype=np.float64)
        source_dt = np.asarray(payload["source_dt_s"], dtype=np.float64)

    if (
        source_indices.ndim != 1
        or source_indices.size == 0
        or not np.issubdtype(source_indices.dtype, np.integer)
    ):
        raise ValueError(
            f"source_indices must be a non-empty integer vector: {sampled_path}"
        )
    indices = source_indices.astype(np.int64, copy=False)
    if (
        np.any(indices < 0)
        or np.any(indices >= trajectory.q_rad.shape[0])
        or np.any(np.diff(indices) <= 0)
    ):
        raise ValueError(
            "source_indices must be unique, increasing, and in bounds: "
            f"{sampled_path}"
        )
    sample_count = indices.size
    if sampled_q.shape != (sample_count, trajectory.q_rad.shape[1]):
        raise ValueError(f"Sampled q_rad has an invalid shape: {sampled_path}")
    if sampled_progress.shape != (sample_count,) or sampled_time.shape != (sample_count,):
        raise ValueError(
            f"Sampled progress/time arrays have invalid shapes: {sampled_path}"
        )
    if source_dt.shape != () or float(source_dt) != trajectory.dt_s:
        raise ValueError(
            f"Sampled source_dt_s does not match its trajectory: {sampled_path}"
        )
    source_progress = normalized_hand_arc_length(trajectory.q_rad)
    if (
        not np.array_equal(sampled_q, trajectory.q_rad[indices])
        or not np.array_equal(sampled_progress, source_progress[indices])
        or not np.array_equal(
            sampled_time,
            indices.astype(np.float64) * trajectory.dt_s,
        )
    ):
        raise ValueError(
            f"Sampled frames do not exactly match their source trajectory: "
            f"{sampled_path}"
        )
    return tuple(int(index) for index in indices)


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


def _nonnegative_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite and non-negative.")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return result


def _finite_float_list(value: Any, name: str) -> tuple[float, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty JSON array.")
    if any(isinstance(item, bool) for item in value):
        raise ValueError(f"{name} values must be finite numbers.")
    result = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{name} values must be finite numbers.")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicate values.")
    return result


__all__ = [
    "DEFAULT_SAMPLED_FRAME_DIR",
    "DEFAULT_TRAJECTORY_DIR",
    "DEFAULT_VALIDATION_REPORT_DIR",
    "DEFAULT_VALIDATION_SHEET_DIR",
    "DEFAULT_VALIDATION_WORKLIST",
    "DEFAULT_WORKLIST_DIR",
    "TrajectoryValidationJob",
    "VALIDATION_WORKLIST_SCHEMA",
    "validate_sampled_frame_archive",
    "validation_jobs_from_worklist",
]

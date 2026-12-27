"""Planner-independent sampling for 22-DoF hand trajectories.

The functions in this module parameterize a trajectory by cumulative joint-
space arc length.  Sampling therefore depends on the geometric path rather
than its frame rate, timestamps, or a planner-specific notion of closure.

This module is deliberately kinematic.  Its samples still need the existing
Isaac/PhysX reset-pose audit before they are admitted to a training pool.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral
from typing import Sequence

import numpy as np

from ..plan.finger_motion import HAND_DOF


_ZERO_SEGMENT_LENGTH = 1.0e-12


@dataclass(frozen=True)
class HandTrajectorySamples:
    """Interpolated poses and their exact source-segment provenance."""

    q_rad: np.ndarray
    path_progress: np.ndarray
    segment_start_indices: np.ndarray
    segment_end_indices: np.ndarray
    interpolation_alpha: np.ndarray
    time_s: np.ndarray | None = None


def normalized_hand_arc_length(
    q_rad: Sequence[Sequence[float]] | np.ndarray,
    *,
    joint_scales_rad: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Return cumulative normalized arc progress for every source frame.

    Segment length is the RMS joint displacement after division by the
    optional per-joint scales.  Adjacent duplicate frames contribute zero
    length.  A trajectory whose complete geometric path has zero length is
    rejected because it cannot provide distinct reset states.
    """

    q = _finite_hand_trajectory(q_rad)
    scales = _positive_joint_scales(joint_scales_rad)
    segment_lengths = _segment_lengths(q, scales)
    total_length = float(segment_lengths.sum())
    if total_length <= _ZERO_SEGMENT_LENGTH:
        raise ValueError("hand trajectory has zero joint-space arc length.")
    cumulative = np.concatenate(
        (np.zeros(1, dtype=np.float64), np.cumsum(segment_lengths))
    )
    progress = cumulative / total_length
    progress[-1] = 1.0
    return _read_only(progress)


def sample_hand_trajectory_at_progress(
    q_rad: Sequence[Sequence[float]] | np.ndarray,
    path_progress: Sequence[float] | np.ndarray,
    *,
    time_s: Sequence[float] | np.ndarray | None = None,
    joint_scales_rad: Sequence[float] | np.ndarray | None = None,
) -> HandTrajectorySamples:
    """Interpolate a hand trajectory at requested normalized arc positions."""

    q = _finite_hand_trajectory(q_rad)
    requested = np.asarray(path_progress, dtype=np.float64)
    if requested.ndim != 1 or requested.size == 0:
        raise ValueError("path_progress must be a non-empty one-dimensional array.")
    if not np.isfinite(requested).all() or np.any(requested < 0.0) or np.any(
        requested > 1.0
    ):
        raise ValueError("path_progress values must be finite and lie in [0, 1].")
    if np.any(np.diff(requested) < 0.0):
        raise ValueError("path_progress values must be non-decreasing.")

    source_time = _strictly_increasing_time(time_s, q.shape[0])
    scales = _positive_joint_scales(joint_scales_rad)
    segment_lengths = _segment_lengths(q, scales)
    moving_segments = np.flatnonzero(segment_lengths > _ZERO_SEGMENT_LENGTH)
    if moving_segments.size == 0:
        raise ValueError("hand trajectory has zero joint-space arc length.")

    cumulative = np.concatenate(
        (np.zeros(1, dtype=np.float64), np.cumsum(segment_lengths))
    )
    source_progress = cumulative / cumulative[-1]
    source_progress[-1] = 1.0
    moving_segment_ends = source_progress[moving_segments + 1]
    moving_positions = np.searchsorted(
        moving_segment_ends,
        requested,
        side="left",
    )
    moving_positions = np.clip(moving_positions, 0, moving_segments.size - 1)
    start_indices = moving_segments[moving_positions]
    end_indices = start_indices + 1
    start_progress = source_progress[start_indices]
    end_progress = source_progress[end_indices]
    alpha = np.clip(
        (requested - start_progress) / (end_progress - start_progress),
        0.0,
        1.0,
    )
    samples = q[start_indices] + alpha[:, None] * (
        q[end_indices] - q[start_indices]
    )
    initial_mask = requested == 0.0
    terminal_mask = requested == 1.0
    samples[initial_mask] = q[0]
    samples[terminal_mask] = q[-1]
    start_indices[initial_mask] = 0
    end_indices[initial_mask] = 0
    alpha[initial_mask] = 0.0
    start_indices[terminal_mask] = q.shape[0] - 1
    end_indices[terminal_mask] = q.shape[0] - 1
    alpha[terminal_mask] = 0.0

    sampled_time: np.ndarray | None = None
    if source_time is not None:
        sampled_time = source_time[start_indices] + alpha * (
            source_time[end_indices] - source_time[start_indices]
        )
        sampled_time[initial_mask] = source_time[0]
        sampled_time[terminal_mask] = source_time[-1]
        sampled_time = _read_only(sampled_time)

    return HandTrajectorySamples(
        q_rad=_read_only(samples),
        path_progress=_read_only(requested.copy()),
        segment_start_indices=_read_only(start_indices.astype(np.int64, copy=False)),
        segment_end_indices=_read_only(end_indices.astype(np.int64, copy=False)),
        interpolation_alpha=_read_only(alpha),
        time_s=sampled_time,
    )


def sample_hand_trajectory_stratified(
    q_rad: Sequence[Sequence[float]] | np.ndarray,
    *,
    sample_count: int,
    progress_range: tuple[float, float] = (0.0, 1.0),
    include_progress_bounds: bool = False,
    time_s: Sequence[float] | np.ndarray | None = None,
    joint_scales_rad: Sequence[float] | np.ndarray | None = None,
) -> HandTrajectorySamples:
    """Sample deterministic equal-arc strata from a hand trajectory.

    The default uses bin centers, so neither the initial nor terminal pose is
    returned.  ``include_progress_bounds=True`` is intended for an offline
    physics sweep that needs explicit endpoint diagnostics.
    """

    count = _positive_sample_count(sample_count)
    low, high = _progress_range(progress_range)
    if not isinstance(include_progress_bounds, bool):
        raise TypeError("include_progress_bounds must be a bool.")
    if include_progress_bounds:
        if count < 2:
            raise ValueError(
                "sample_count must be at least two when including progress bounds."
            )
        requested = np.linspace(low, high, count, dtype=np.float64)
    else:
        requested = low + (
            (np.arange(count, dtype=np.float64) + 0.5) / count
        ) * (high - low)
    return sample_hand_trajectory_at_progress(
        q_rad,
        requested,
        time_s=time_s,
        joint_scales_rad=joint_scales_rad,
    )


def select_hand_waypoint_indices_stratified(
    q_rad: Sequence[Sequence[float]] | np.ndarray,
    *,
    sample_count: int,
    progress_range: tuple[float, float] = (0.0, 1.0),
    include_progress_bounds: bool = True,
    joint_scales_rad: Sequence[float] | np.ndarray | None = None,
) -> tuple[int, ...]:
    """Select distinct source frames nearest an equal-arc progress grid.

    Unlike :func:`sample_hand_trajectory_stratified`, this function never
    synthesizes a new pose. The sampling workflow uses it so downstream PhysX
    validation receives exact source waypoints.
    """

    q = _finite_hand_trajectory(q_rad)
    count = _positive_sample_count(sample_count)
    low, high = _progress_range(progress_range)
    if not isinstance(include_progress_bounds, bool):
        raise TypeError("include_progress_bounds must be a bool.")
    if include_progress_bounds and count < 2:
        raise ValueError(
            "sample_count must be at least two when including progress bounds."
        )
    progress = normalized_hand_arc_length(
        q,
        joint_scales_rad=joint_scales_rad,
    )
    scales = _positive_joint_scales(joint_scales_rad)
    moving_segments = np.flatnonzero(
        _segment_lengths(q, scales) > _ZERO_SEGMENT_LENGTH
    )
    representative_indices = np.concatenate(
        (np.zeros(1, dtype=np.int64), moving_segments + 1)
    )
    # A trailing hold represents the same terminal pose.  Keep the real final
    # frame as endpoint provenance rather than the first frame of that hold.
    if representative_indices[-1] != q.shape[0] - 1:
        representative_indices[-1] = q.shape[0] - 1
    representative_indices = representative_indices[
        (progress[representative_indices] >= low)
        & (progress[representative_indices] <= high)
    ]
    if representative_indices.size < count:
        raise ValueError(
            f"sample_count={count} exceeds the {representative_indices.size} "
            "distinct source waypoints in progress_range."
        )

    if include_progress_bounds:
        requested = np.linspace(low, high, count, dtype=np.float64)
    else:
        requested = low + (
            (np.arange(count, dtype=np.float64) + 0.5) / count
        ) * (high - low)

    unused = set(int(index) for index in representative_indices)
    selected: list[int] = []
    for desired in requested:
        index = min(
            unused,
            key=lambda candidate: (
                abs(float(progress[candidate]) - float(desired)),
                candidate,
            ),
        )
        selected.append(index)
        unused.remove(index)
    return tuple(sorted(selected))


def _finite_hand_trajectory(
    value: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    q = np.asarray(value, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] < 2 or q.shape[1] != HAND_DOF:
        raise ValueError(
            f"q_rad must have shape (T, {HAND_DOF}) with T >= 2; got {q.shape}."
        )
    if not np.isfinite(q).all():
        raise ValueError("q_rad contains a non-finite value.")
    return q


def _positive_joint_scales(
    value: Sequence[float] | np.ndarray | None,
) -> np.ndarray:
    if value is None:
        return np.ones(HAND_DOF, dtype=np.float64)
    scales = np.asarray(value, dtype=np.float64)
    if scales.shape != (HAND_DOF,):
        raise ValueError(f"joint_scales_rad must have shape ({HAND_DOF},).")
    if not np.isfinite(scales).all() or np.any(scales <= 0.0):
        raise ValueError("joint_scales_rad values must be finite and positive.")
    return scales


def _segment_lengths(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    normalized_delta = np.diff(q, axis=0) / scales[None, :]
    return np.sqrt(np.mean(np.square(normalized_delta), axis=1))


def _strictly_increasing_time(
    value: Sequence[float] | np.ndarray | None,
    frame_count: int,
) -> np.ndarray | None:
    if value is None:
        return None
    time = np.asarray(value, dtype=np.float64)
    if time.shape != (frame_count,):
        raise ValueError(f"time_s must have shape ({frame_count},); got {time.shape}.")
    if not np.isfinite(time).all() or time[0] < 0.0 or np.any(np.diff(time) <= 0.0):
        raise ValueError("time_s must be finite, non-negative, and strictly increasing.")
    return time


def _positive_sample_count(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError("sample_count must be a positive integer.")
    return int(value)


def _progress_range(value: tuple[float, float]) -> tuple[float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError("progress_range must contain exactly two values.")
    if any(isinstance(item, bool) for item in value):
        raise ValueError("progress_range values must be finite and lie in [0, 1].")
    low, high = (float(item) for item in value)
    if not math.isfinite(low) or not math.isfinite(high) or not 0.0 <= low < high <= 1.0:
        raise ValueError("progress_range must satisfy 0 <= low < high <= 1.")
    return low, high


def _read_only(value: np.ndarray) -> np.ndarray:
    result = np.ascontiguousarray(value)
    result.setflags(write=False)
    return result


__all__ = [
    "HandTrajectorySamples",
    "normalized_hand_arc_length",
    "sample_hand_trajectory_at_progress",
    "sample_hand_trajectory_stratified",
    "select_hand_waypoint_indices_stratified",
]

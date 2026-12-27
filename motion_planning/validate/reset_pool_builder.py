"""Shared offline construction helpers for validated trajectory-reset pools.

This module deliberately depends only on NumPy and the strict v1 pool schema.
It can therefore be imported by unit tests and data-preparation tools without
starting Isaac Sim.  It does not validate the physics.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Collection, Sequence

import numpy as np

from ..sample.trajectory_sampling import normalized_hand_arc_length

from .reset_pool import (
    TRAJECTORY_RESET_POOL_SCHEMA,
    TRAJECTORY_RESET_POOL_VERSION,
    TrajectoryResetCandidate,
    TrajectoryResetPool,
)


@dataclass(frozen=True)
class SourceTrajectory:
    """Canonical planner arrays and their immutable file provenance."""

    path: Path
    sha256: str
    time_s: np.ndarray
    full_q: np.ndarray


def load_source_trajectory(
    path: str | Path,
    expected_joint_names: Sequence[str],
    *,
    hand_joint_start_index: int = 6,
    fixed_base_q_rad: Sequence[float] | np.ndarray | None = None,
) -> SourceTrajectory:
    """Load the top-level hand-only ``q_rad``/``dt_s`` trajectory format.

    ``fixed_base_q_rad`` supplies the wrist/base state that is intentionally
    absent from motion planning but required by the physics reset validator.
    """

    joint_names = _validate_joint_contract(
        expected_joint_names,
        hand_joint_start_index=hand_joint_start_index,
    )
    plan_path = Path(path).expanduser().resolve()
    if not plan_path.is_file():
        raise FileNotFoundError(f"Source trajectory does not exist: {plan_path}")
    digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    with np.load(plan_path, allow_pickle=False) as source:
        fields = set(source.files)
        hand_only_fields = {"q_rad", "dt_s"}
        if fields != hand_only_fields:
            raise ValueError(
                "Source trajectory must contain exactly the hand-only fields "
                f"{sorted(hand_only_fields)}; got {sorted(fields)}."
            )
        hand_q = np.asarray(source["q_rad"], dtype=np.float64)
        dt_value = np.asarray(source["dt_s"], dtype=np.float64)
    frame_count = hand_q.shape[0] if hand_q.ndim >= 1 else 0
    expected_hand_shape = (
        frame_count,
        len(joint_names) - hand_joint_start_index,
    )
    if (
        hand_q.ndim != 2
        or hand_q.shape[0] < 2
        or hand_q.shape != expected_hand_shape
    ):
        raise ValueError(
            "Hand-only source q_rad must have shape "
            f"(N, {len(joint_names) - hand_joint_start_index}) with N >= 2; "
            f"got {hand_q.shape}."
        )
    if dt_value.shape != ():
        raise ValueError(
            f"Hand-only source dt_s must be scalar; got {dt_value.shape}."
        )
    dt_s = float(dt_value)
    if not math.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError("Hand-only source dt_s must be finite and positive.")
    base_q = _fixed_base_vector(
        fixed_base_q_rad,
        width=hand_joint_start_index,
    )
    time_s = np.arange(hand_q.shape[0], dtype=np.float64) * dt_s
    full_q = np.concatenate(
        (
            np.repeat(base_q[None, :], hand_q.shape[0], axis=0),
            hand_q,
        ),
        axis=1,
    )

    expected_shape = (time_s.shape[0], len(joint_names))
    if time_s.ndim != 1 or time_s.size < 2 or full_q.shape != expected_shape:
        raise ValueError(
            f"Source time/full_q shapes must be (N,) and {expected_shape}; "
            f"got {time_s.shape} and {full_q.shape}."
        )
    if not np.isfinite(time_s).all() or not np.isfinite(full_q).all():
        raise ValueError("Source trajectory time/full_q values must be finite.")
    if time_s[0] < 0.0 or not np.all(np.diff(time_s) > 0.0):
        raise ValueError(
            "Source trajectory time_s must be non-negative and increasing."
        )
    time_s.setflags(write=False)
    full_q.setflags(write=False)
    return SourceTrajectory(
        path=plan_path,
        sha256=digest,
        time_s=time_s,
        full_q=full_q,
    )


def build_trajectory_reset_pool_from_source(
    path: str | Path,
    source_indices: Sequence[int],
    expected_joint_names: Sequence[str],
    *,
    hand_joint_start_index: int = 6,
    fixed_base_q_rad: Sequence[float] | np.ndarray | None = None,
) -> tuple[TrajectoryResetPool, dict[int, float], Path]:
    """Construct explicit unverified waypoints using 22-D arc progress."""

    indices = tuple(source_indices)
    _validate_source_indices(indices)
    source = load_source_trajectory(
        path,
        expected_joint_names,
        hand_joint_start_index=hand_joint_start_index,
        fixed_base_q_rad=fixed_base_q_rad,
    )
    path_progress = normalized_hand_arc_length(
        source.full_q[:, hand_joint_start_index:],
    )
    return _build_pool_from_loaded_source(
        source,
        indices,
        expected_joint_names,
        hand_joint_start_index=hand_joint_start_index,
        path_progress=path_progress,
    )


def _build_pool_from_loaded_source(
    source: SourceTrajectory,
    indices: Sequence[int],
    expected_joint_names: Sequence[str],
    *,
    hand_joint_start_index: int,
    path_progress: np.ndarray,
) -> tuple[TrajectoryResetPool, dict[int, float], Path]:
    """Materialize exact source waypoints using normalized hand arc progress."""

    if indices[-1] >= source.time_s.size:
        raise ValueError(
            f"Source index {indices[-1]} is outside a "
            f"{source.time_s.size}-frame plan."
        )

    reference_q = source.full_q[-1]
    reference_hand = reference_q[hand_joint_start_index:]
    progress = np.asarray(path_progress, dtype=np.float64)
    if progress.shape != source.time_s.shape or not np.isfinite(progress).all():
        raise ValueError("path_progress must be finite with one value per frame.")

    candidates: list[TrajectoryResetCandidate] = []
    exact_hand_rms: dict[int, float] = {}
    for candidate_index, source_index in enumerate(indices):
        q = source.full_q[source_index]
        closure_progress = float(progress[source_index])
        if not 0.0 <= closure_progress <= 1.0 + 1.0e-9:
            raise ValueError(
                f"Source frame {source_index} has invalid closure "
                f"{closure_progress}."
            )
        candidates.append(
            TrajectoryResetCandidate(
                candidate_index=candidate_index,
                source_trajectory_index=source_index,
                time_s=float(source.time_s[source_index]),
                reference_distance_m=float(np.linalg.norm(q[:3] - reference_q[:3])),
                closure_progress=min(closure_progress, 1.0),
                joint_position_rad=tuple(float(value) for value in q),
            )
        )
        exact_hand_rms[candidate_index] = float(
            np.sqrt(np.mean(np.square(q[hand_joint_start_index:] - reference_hand)))
        )

    return (
        TrajectoryResetPool(
            source_filename=source.path.name,
            source_sha256=source.sha256,
            joint_names=tuple(expected_joint_names),
            candidates=tuple(candidates),
        ),
        exact_hand_rms,
        source.path,
    )


def cross_check_trajectory_reset_pool_source(
    pool: TrajectoryResetPool,
    source_path: str | Path,
    expected_joint_names: Sequence[str],
    *,
    hand_joint_start_index: int = 6,
    fixed_base_q_rad: Sequence[float] | np.ndarray | None = None,
) -> tuple[dict[int, float], Path]:
    """Verify that every stored pose exactly matches its source NPZ frame."""

    source = load_source_trajectory(
        source_path,
        expected_joint_names,
        hand_joint_start_index=hand_joint_start_index,
        fixed_base_q_rad=fixed_base_q_rad,
    )
    if source.path.name != pool.source_filename or source.sha256 != pool.source_sha256:
        raise ValueError("Reset-pool source filename/SHA-256 does not match the NPZ.")

    reference_hand = source.full_q[-1, hand_joint_start_index:]
    exact_hand_rms: dict[int, float] = {}
    for candidate in pool.candidates:
        source_index = candidate.source_trajectory_index
        if source_index >= source.time_s.size:
            raise ValueError(f"Pool source index {source_index} is out of bounds.")
        source_q = source.full_q[source_index]
        if candidate.time_s != float(source.time_s[source_index]) or not np.array_equal(
            np.asarray(candidate.joint_position_rad), source_q
        ):
            raise ValueError(
                f"Pool candidate {candidate.candidate_index} does not exactly match "
                f"source frame {source_index}."
            )
        exact_hand_rms[candidate.candidate_index] = float(
            np.sqrt(
                np.mean(
                    np.square(
                        source_q[hand_joint_start_index:] - reference_hand
                    )
                )
            )
        )
    return exact_hand_rms, source.path


def select_passed_diverse_candidates(
    pool: TrajectoryResetPool,
    passed_candidate_indices: Collection[int],
    *,
    minimum_hand_rms_rad: float,
    hand_joint_start_index: int = 6,
) -> TrajectoryResetPool:
    """Filter a source sweep into safe, non-terminal, diverse reset poses.

    Selection is chronological and deterministic. A candidate is retained only
    when it passed physics validation, has closure strictly below one, and is at
    least ``minimum_hand_rms_rad`` away from every previously retained hand pose.
    """

    if (
        isinstance(minimum_hand_rms_rad, bool)
        or not isinstance(minimum_hand_rms_rad, (int, float))
        or not math.isfinite(float(minimum_hand_rms_rad))
        or minimum_hand_rms_rad < 0.0
    ):
        raise ValueError("minimum_hand_rms_rad must be finite and non-negative.")
    if not 0 <= hand_joint_start_index < len(pool.joint_names):
        raise ValueError("hand_joint_start_index is outside the joint contract.")

    passed = set(passed_candidate_indices)
    known = {candidate.candidate_index for candidate in pool.candidates}
    unknown = passed - known
    if unknown:
        raise ValueError(f"Passed candidate indices are unknown: {sorted(unknown)}.")

    selected: list[TrajectoryResetCandidate] = []
    selected_hands: list[np.ndarray] = []
    threshold = float(minimum_hand_rms_rad)
    for candidate in pool.candidates:
        if candidate.candidate_index not in passed or candidate.closure_progress >= 1.0:
            continue
        hand_q = np.asarray(
            candidate.joint_position_rad[hand_joint_start_index:],
            dtype=np.float64,
        )
        duplicate = any(
            float(np.sqrt(np.mean(np.square(hand_q - existing)))) < threshold
            for existing in selected_hands
        )
        if duplicate:
            continue
        selected.append(replace(candidate, candidate_index=len(selected)))
        selected_hands.append(hand_q)

    if not selected:
        raise ValueError(
            "No passed, non-terminal trajectory-reset candidates remain after "
            "hand-pose deduplication."
        )
    return replace(pool, candidates=tuple(selected))


def save_trajectory_reset_pool(
    pool: TrajectoryResetPool,
    path: str | Path,
) -> Path:
    """Atomically persist a pool using the existing strict v1 JSON schema."""

    output_path = Path(path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": TRAJECTORY_RESET_POOL_SCHEMA,
        "version": TRAJECTORY_RESET_POOL_VERSION,
        "source": {
            "filename": pool.source_filename,
            "sha256": pool.source_sha256,
        },
        "joint_names": list(pool.joint_names),
        "candidates": [
            {
                "candidate_index": candidate.candidate_index,
                "source_trajectory_index": candidate.source_trajectory_index,
                "time_s": candidate.time_s,
                "reference_distance_m": candidate.reference_distance_m,
                "closure_progress": candidate.closure_progress,
                "joint_position_rad": list(candidate.joint_position_rad),
            }
            for candidate in pool.candidates
        ],
    }
    encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    temporary_path.write_text(encoded)
    os.replace(temporary_path, output_path)
    return output_path


def _validate_source_indices(indices: Sequence[int]) -> None:
    if not indices:
        raise ValueError("A source sweep requires at least one source index.")
    if any(isinstance(index, bool) or not isinstance(index, int) for index in indices):
        raise ValueError("Source indices must be integers.")
    if any(index < 0 for index in indices):
        raise ValueError("Source indices cannot contain negative values.")
    if tuple(sorted(set(indices))) != tuple(indices):
        raise ValueError("Source indices must be unique and strictly increasing.")


def _validate_joint_contract(
    expected_joint_names: Sequence[str],
    *,
    hand_joint_start_index: int,
) -> tuple[str, ...]:
    joint_names = tuple(expected_joint_names)
    if not joint_names or len(set(joint_names)) != len(joint_names):
        raise ValueError("expected_joint_names must be non-empty and unique.")
    if not all(isinstance(name, str) and name for name in joint_names):
        raise ValueError("expected_joint_names must contain non-empty strings.")
    if not 0 <= hand_joint_start_index < len(joint_names):
        raise ValueError("hand_joint_start_index is outside the joint contract.")
    return joint_names


def _fixed_base_vector(
    value: Sequence[float] | np.ndarray | None,
    *,
    width: int,
) -> np.ndarray:
    if width == 0 and value is None:
        return np.empty(0, dtype=np.float64)
    if value is None:
        raise ValueError(
            "fixed_base_q_rad is required for a hand-only source trajectory."
        )
    base_q = np.asarray(value, dtype=np.float64)
    if base_q.shape != (width,) or not np.isfinite(base_q).all():
        raise ValueError(
            f"fixed_base_q_rad must be a finite vector with shape ({width},)."
        )
    return base_q


__all__ = [
    "SourceTrajectory",
    "build_trajectory_reset_pool_from_source",
    "cross_check_trajectory_reset_pool_source",
    "load_source_trajectory",
    "save_trajectory_reset_pool",
    "select_passed_diverse_candidates",
]

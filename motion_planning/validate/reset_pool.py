"""Shared schema, paths, and loader for validated H22 reset pools."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


TRAJECTORY_RESET_POOL_SCHEMA = "h22_floating_trajectory_reset_pool"
TRAJECTORY_RESET_POOL_VERSION = 1
PROJECT_ROOT = Path(__file__).resolve().parents[2]
VALIDATED_RESET_POOL_DIR = (
    PROJECT_ROOT / "outputs" / "motion_planning" / "validated_reset_pools"
)


def validated_reset_pool_path(identifier: str | int) -> Path:
    """Return the shared JSON output path for one validated trajectory."""

    name = str(identifier)
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("Reset-pool identifier must be a non-empty basename.")
    if name.endswith(".json"):
        name = name[:-5]
    if not name:
        raise ValueError("Reset-pool identifier must not be only '.json'.")
    return VALIDATED_RESET_POOL_DIR / f"{name}.json"


DEFAULT_TRAJECTORY_RESET_POOL_PATH = validated_reset_pool_path(
    "legacy_initial_to_reference"
)
DEFAULT_CONTACT_RESET_POOL_PATH = validated_reset_pool_path(1)


@dataclass(frozen=True)
class TrajectoryResetCandidate:
    """One canonical 28-DoF trajectory pose and its immutable provenance."""

    candidate_index: int
    source_trajectory_index: int
    time_s: float
    reference_distance_m: float
    closure_progress: float
    joint_position_rad: tuple[float, ...]


@dataclass(frozen=True)
class TrajectoryResetPool:
    """Strictly validated reset-pose data ready to upload to a device tensor."""

    source_filename: str
    source_sha256: str
    joint_names: tuple[str, ...]
    candidates: tuple[TrajectoryResetCandidate, ...]

    @property
    def joint_positions_rad(self) -> tuple[tuple[float, ...], ...]:
        return tuple(candidate.joint_position_rad for candidate in self.candidates)


def _require_exact_keys(
    value: Mapping[str, Any],
    expected: set[str],
    *,
    context: str,
) -> None:
    actual = set(value)
    if actual != expected:
        raise ValueError(
            f"{context} keys do not match the schema; "
            f"missing={sorted(expected - actual)}, unknown={sorted(actual - expected)}."
        )


def _require_mapping(value: Any, *, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be a JSON object.")
    return value


def _require_integer(value: Any, *, context: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{context} must be an integer >= {minimum}.")
    return value


def _require_finite_float(
    value: Any,
    *,
    context: str,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context} must be a finite number.")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{context} must be a finite number.") from error
    if not math.isfinite(result):
        raise ValueError(f"{context} must be a finite number.")
    if minimum is not None and result < minimum:
        raise ValueError(f"{context} must be >= {minimum}.")
    if maximum is not None and result > maximum:
        raise ValueError(f"{context} must be <= {maximum}.")
    return result


def load_trajectory_reset_pool(
    path: str | Path,
    expected_joint_names: Sequence[str],
) -> TrajectoryResetPool:
    """Load a validated pool without consulting its source trajectory."""

    input_path = Path(path).expanduser().resolve()
    try:
        payload = json.loads(input_path.read_text())
    except FileNotFoundError:
        raise FileNotFoundError(f"Trajectory reset pool does not exist: {input_path}")
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Trajectory reset pool is not valid JSON: {input_path}: {error}"
        ) from error

    root = _require_mapping(payload, context="trajectory reset pool")
    _require_exact_keys(
        root,
        {"schema", "version", "source", "joint_names", "candidates"},
        context="trajectory reset pool",
    )
    if root["schema"] != TRAJECTORY_RESET_POOL_SCHEMA:
        raise ValueError(
            f"Unsupported trajectory reset pool schema: {root['schema']!r}."
        )
    version = _require_integer(root["version"], context="version", minimum=1)
    if version != TRAJECTORY_RESET_POOL_VERSION:
        raise ValueError(
            f"Unsupported trajectory reset pool version: {version!r}."
        )

    source = _require_mapping(root["source"], context="source")
    _require_exact_keys(source, {"filename", "sha256"}, context="source")
    source_filename = source["filename"]
    if (
        not isinstance(source_filename, str)
        or not source_filename
        or Path(source_filename).name != source_filename
    ):
        raise ValueError("source.filename must be a non-empty basename.")
    source_sha256 = source["sha256"]
    if (
        not isinstance(source_sha256, str)
        or len(source_sha256) != 64
        or any(character not in "0123456789abcdef" for character in source_sha256)
    ):
        raise ValueError("source.sha256 must be a lowercase SHA-256 digest.")

    expected_names = tuple(expected_joint_names)
    if not expected_names or len(set(expected_names)) != len(expected_names):
        raise ValueError("expected_joint_names must be non-empty and unique.")
    joint_names = root["joint_names"]
    if not isinstance(joint_names, list) or not all(
        isinstance(name, str) and name for name in joint_names
    ):
        raise ValueError("joint_names must be a list of non-empty strings.")
    if tuple(joint_names) != expected_names:
        raise ValueError(
            "Trajectory reset pool joint order does not match the canonical order."
        )

    candidate_payloads = root["candidates"]
    if not isinstance(candidate_payloads, list) or not candidate_payloads:
        raise ValueError("candidates must be a non-empty JSON list.")
    candidate_keys = {
        "candidate_index",
        "source_trajectory_index",
        "time_s",
        "reference_distance_m",
        "closure_progress",
        "joint_position_rad",
    }
    candidates: list[TrajectoryResetCandidate] = []
    previous_source_index = -1
    previous_time_s = -math.inf
    for list_index, raw_candidate in enumerate(candidate_payloads):
        candidate = _require_mapping(
            raw_candidate,
            context=f"candidates[{list_index}]",
        )
        _require_exact_keys(
            candidate,
            candidate_keys,
            context=f"candidates[{list_index}]",
        )
        candidate_index = _require_integer(
            candidate["candidate_index"],
            context=f"candidates[{list_index}].candidate_index",
        )
        if candidate_index != list_index:
            raise ValueError(
                "candidate_index must be contiguous and equal to its list position."
            )
        source_index = _require_integer(
            candidate["source_trajectory_index"],
            context=f"candidates[{list_index}].source_trajectory_index",
        )
        if source_index <= previous_source_index:
            raise ValueError("source_trajectory_index values must be strictly increasing.")
        time_s = _require_finite_float(
            candidate["time_s"],
            context=f"candidates[{list_index}].time_s",
            minimum=0.0,
        )
        if time_s <= previous_time_s:
            raise ValueError("Candidate time_s values must be strictly increasing.")
        reference_distance_m = _require_finite_float(
            candidate["reference_distance_m"],
            context=f"candidates[{list_index}].reference_distance_m",
            minimum=0.0,
        )
        closure_progress = _require_finite_float(
            candidate["closure_progress"],
            context=f"candidates[{list_index}].closure_progress",
            minimum=0.0,
            maximum=1.0,
        )
        if closure_progress >= 1.0:
            raise ValueError(
                f"candidates[{list_index}].closure_progress must be below 1.0; "
                "an exact closed-reference reset is not a pregrasp candidate."
            )
        raw_joint_position = candidate["joint_position_rad"]
        if not isinstance(raw_joint_position, list) or len(raw_joint_position) != len(
            expected_names
        ):
            raise ValueError(
                f"candidates[{list_index}].joint_position_rad must contain exactly "
                f"{len(expected_names)} values."
            )
        joint_position = tuple(
            _require_finite_float(
                value,
                context=(
                    f"candidates[{list_index}].joint_position_rad[{joint_index}]"
                ),
            )
            for joint_index, value in enumerate(raw_joint_position)
        )
        candidates.append(
            TrajectoryResetCandidate(
                candidate_index=candidate_index,
                source_trajectory_index=source_index,
                time_s=time_s,
                reference_distance_m=reference_distance_m,
                closure_progress=closure_progress,
                joint_position_rad=joint_position,
            )
        )
        previous_source_index = source_index
        previous_time_s = time_s

    return TrajectoryResetPool(
        source_filename=source_filename,
        source_sha256=source_sha256,
        joint_names=tuple(joint_names),
        candidates=tuple(candidates),
    )


__all__ = [
    "DEFAULT_CONTACT_RESET_POOL_PATH",
    "DEFAULT_TRAJECTORY_RESET_POOL_PATH",
    "TRAJECTORY_RESET_POOL_SCHEMA",
    "TRAJECTORY_RESET_POOL_VERSION",
    "VALIDATED_RESET_POOL_DIR",
    "TrajectoryResetCandidate",
    "TrajectoryResetPool",
    "load_trajectory_reset_pool",
    "validated_reset_pool_path",
]

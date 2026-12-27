"""Pure offline tests for trajectory-reset pool construction and export."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from manipulation.h22_hand import H22_JOINT_NAMES
from motion_planning.validate.reset_pool import (
    TRAJECTORY_RESET_POOL_SCHEMA,
    TRAJECTORY_RESET_POOL_VERSION,
    VALIDATED_RESET_POOL_DIR,
    load_trajectory_reset_pool,
    validated_reset_pool_path,
)
from motion_planning.validate.reset_pool_builder import (
    build_trajectory_reset_pool_from_source,
    cross_check_trajectory_reset_pool_source,
    load_source_trajectory,
    save_trajectory_reset_pool,
    select_passed_diverse_candidates,
)


JOINT_NAMES = tuple(
    [f"base_joint_{index}" for index in range(6)]
    + list(H22_JOINT_NAMES)
)
HAND_START = 6
BASE_Q = np.linspace(-0.03, 0.03, HAND_START, dtype=np.float64)
PROGRESS = np.asarray((0.0, 0.20, 0.21, 0.60, 1.0), dtype=np.float64)


def test_validated_pool_paths_share_the_motion_planning_output_directory() -> None:
    assert validated_reset_pool_path(7) == VALIDATED_RESET_POOL_DIR / "7.json"
    assert validated_reset_pool_path("grasp_a.json") == (
        VALIDATED_RESET_POOL_DIR / "grasp_a.json"
    )
    with pytest.raises(ValueError, match="basename"):
        validated_reset_pool_path("task/data/pool")


def _write_source_plan(
    path: Path,
) -> Path:
    hand_q = np.repeat(PROGRESS[:, None], len(H22_JOINT_NAMES), axis=1)
    with path.open("wb") as output_file:
        np.savez_compressed(
            output_file,
            q_rad=hand_q,
            dt_s=np.array(0.01, dtype=np.float64),
        )
    return path


def _build_pool(tmp_path: Path):
    source_path = _write_source_plan(tmp_path / "source_plan.npz")
    pool, exact_hand_rms, resolved_path = build_trajectory_reset_pool_from_source(
        source_path,
        range(PROGRESS.size),
        JOINT_NAMES,
        hand_joint_start_index=HAND_START,
        fixed_base_q_rad=BASE_Q,
    )
    return source_path, pool, exact_hand_rms, resolved_path


def test_source_plan_builds_terminal_diagnostic_candidate(tmp_path: Path) -> None:
    source_path, pool, exact_hand_rms, resolved_path = _build_pool(tmp_path)

    assert resolved_path == source_path.resolve()
    assert pool.source_filename == source_path.name
    assert pool.joint_names == JOINT_NAMES
    assert tuple(candidate.candidate_index for candidate in pool.candidates) == tuple(
        range(PROGRESS.size)
    )
    assert tuple(
        candidate.closure_progress for candidate in pool.candidates
    ) == pytest.approx(PROGRESS)
    assert pool.candidates[-1].closure_progress == 1.0
    assert exact_hand_rms == pytest.approx(
        {index: 1.0 - progress for index, progress in enumerate(PROGRESS)}
    )


def test_passed_export_filters_terminal_deduplicates_and_reindexes(
    tmp_path: Path,
) -> None:
    _, pool, _, _ = _build_pool(tmp_path)

    selected = select_passed_diverse_candidates(
        pool,
        set(range(PROGRESS.size)),
        minimum_hand_rms_rad=0.05,
        hand_joint_start_index=HAND_START,
    )

    assert tuple(
        candidate.source_trajectory_index for candidate in selected.candidates
    ) == (0, 1, 3)
    assert tuple(candidate.candidate_index for candidate in selected.candidates) == (
        0,
        1,
        2,
    )
    assert all(candidate.closure_progress < 1.0 for candidate in selected.candidates)


def test_passed_export_uses_only_reported_passes(tmp_path: Path) -> None:
    _, pool, _, _ = _build_pool(tmp_path)

    selected = select_passed_diverse_candidates(
        pool,
        {2, 4},
        minimum_hand_rms_rad=0.0,
        hand_joint_start_index=HAND_START,
    )

    assert [
        candidate.source_trajectory_index for candidate in selected.candidates
    ] == [2]


def test_passed_export_rejects_unknown_empty_and_invalid_selection(
    tmp_path: Path,
) -> None:
    _, pool, _, _ = _build_pool(tmp_path)

    with pytest.raises(ValueError, match="unknown"):
        select_passed_diverse_candidates(
            pool,
            {99},
            minimum_hand_rms_rad=0.0,
            hand_joint_start_index=HAND_START,
        )
    with pytest.raises(ValueError, match="No passed, non-terminal"):
        select_passed_diverse_candidates(
            pool,
            {4},
            minimum_hand_rms_rad=0.0,
            hand_joint_start_index=HAND_START,
        )
    with pytest.raises(ValueError, match="finite and non-negative"):
        select_passed_diverse_candidates(
            pool,
            {0},
            minimum_hand_rms_rad=float("nan"),
            hand_joint_start_index=HAND_START,
        )


def test_export_round_trips_through_unchanged_v1_loader(tmp_path: Path) -> None:
    _, pool, _, _ = _build_pool(tmp_path)
    selected = select_passed_diverse_candidates(
        pool,
        {0, 1, 2, 3, 4},
        minimum_hand_rms_rad=0.05,
        hand_joint_start_index=HAND_START,
    )
    output_path = save_trajectory_reset_pool(
        selected,
        tmp_path / "nested" / "pool.json",
    )

    payload = json.loads(output_path.read_text())
    assert payload["schema"] == TRAJECTORY_RESET_POOL_SCHEMA
    assert payload["version"] == TRAJECTORY_RESET_POOL_VERSION
    assert not output_path.with_name(output_path.name + ".tmp").exists()
    assert load_trajectory_reset_pool(output_path, JOINT_NAMES) == selected


def test_source_cross_check_detects_provenance_mismatch(tmp_path: Path) -> None:
    source_path, pool, expected_rms, _ = _build_pool(tmp_path)

    actual_rms, resolved_path = cross_check_trajectory_reset_pool_source(
        pool,
        source_path,
        JOINT_NAMES,
        hand_joint_start_index=HAND_START,
        fixed_base_q_rad=BASE_Q,
    )
    assert resolved_path == source_path.resolve()
    assert actual_rms == expected_rms

    forged = replace(pool, source_sha256="0" * 64)
    with pytest.raises(ValueError, match="does not match"):
        cross_check_trajectory_reset_pool_source(
            forged,
            source_path,
            JOINT_NAMES,
            hand_joint_start_index=HAND_START,
            fixed_base_q_rad=BASE_Q,
        )


def test_source_loader_rejects_old_format_and_missing_fixed_base(tmp_path: Path) -> None:
    source_path = _write_source_plan(tmp_path / "source_plan.npz")

    with pytest.raises(ValueError, match="fixed_base_q_rad is required"):
        load_source_trajectory(
            source_path,
            JOINT_NAMES,
            hand_joint_start_index=HAND_START,
        )

    legacy_path = tmp_path / "legacy_plan.npz"
    with legacy_path.open("wb") as output_file:
        np.savez_compressed(
            output_file,
            time_s=np.arange(PROGRESS.size, dtype=np.float64) * 0.01,
            full_q=np.zeros((PROGRESS.size, len(JOINT_NAMES))),
            metadata_json=np.array(json.dumps({"joint_names": []})),
        )

    with pytest.raises(ValueError, match="exactly the hand-only fields"):
        load_source_trajectory(
            legacy_path,
            JOINT_NAMES,
            hand_joint_start_index=HAND_START,
            fixed_base_q_rad=BASE_Q,
        )


def test_source_builder_rejects_out_of_bounds_index(tmp_path: Path) -> None:
    source_path = _write_source_plan(tmp_path / "source_plan.npz")

    with pytest.raises(ValueError, match="outside a 5-frame plan"):
        build_trajectory_reset_pool_from_source(
            source_path,
            (0, 5),
            JOINT_NAMES,
            hand_joint_start_index=HAND_START,
            fixed_base_q_rad=BASE_Q,
        )

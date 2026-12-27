"""Tests for the numeric-ID, worklist-driven motion-planning workflows."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from manipulation.h22_hand import H22_JOINT_NAMES
from motion_planning import FingerTrajectory, HAND_DOF, load_hand_qpos
from motion_planning.plan.workflow import (
    DEFAULT_PLANNING_WORKLIST,
    DEFAULT_TARGET_POSE_DIR,
    PLANNING_WORKLIST_SCHEMA,
    plan_trajectories_from_worklist,
)
from motion_planning.sample.workflow import (
    DEFAULT_SAMPLING_WORKLIST,
    SAMPLING_WORKLIST_SCHEMA,
    sample_frames_from_worklist,
)
from motion_planning.validate.workflow import (
    DEFAULT_VALIDATION_WORKLIST,
    VALIDATION_WORKLIST_SCHEMA,
    validation_jobs_from_worklist,
)


def _write_target(path: Path, target: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "units": "radians",
                "hand_qpos_rad": dict(
                    zip(H22_JOINT_NAMES, target.tolist(), strict=True)
                ),
            }
        )
    )


def _write_planning_worklist(path: Path, target_ids: list[int]) -> None:
    path.write_text(
        json.dumps(
            {
                "schema": PLANNING_WORKLIST_SCHEMA,
                "target_pose_ids": target_ids,
                "duration_s": 0.25,
                "sample_dt_s": 0.01,
            }
        )
    )


def _write_sampling_worklist(
    path: Path,
    trajectory_ids: list[int],
    *,
    sample_count: int = 7,
) -> None:
    path.write_text(
        json.dumps(
            {
                "schema": SAMPLING_WORKLIST_SCHEMA,
                "trajectory_ids": trajectory_ids,
                "sample_count": sample_count,
                "progress_range": [0.0, 1.0],
                "include_progress_bounds": True,
            }
        )
    )


def _write_validation_worklist(
    path: Path,
    trajectory_ids: list[int],
    *,
    minimum_hand_rms_rad: float = 0.008,
    object_yaws_rad: list[float] | None = None,
) -> None:
    path.write_text(
        json.dumps(
            {
                "schema": VALIDATION_WORKLIST_SCHEMA,
                "trajectory_ids": trajectory_ids,
                "minimum_hand_rms_rad": minimum_hand_rms_rad,
                "object_yaws_rad": (
                    [0.0] if object_yaws_rad is None else object_yaws_rad
                ),
            }
        )
    )


def _write_validation_inputs(
    root: Path,
    trajectory_ids: list[int],
) -> tuple[Path, Path]:
    trajectory_dir = root / "trajectories"
    sampled_dir = root / "sampled"
    for trajectory_id in trajectory_ids:
        target = np.linspace(0.05, 0.5, HAND_DOF) * trajectory_id
        q_rad = np.linspace(0.0, 1.0, 9)[:, None] * target[None, :]
        FingerTrajectory(q_rad=q_rad, dt_s=0.01).save_npz(
            trajectory_dir / f"{trajectory_id}.npz"
        )
    sampling_worklist = root / "sampling.json"
    _write_sampling_worklist(sampling_worklist, trajectory_ids, sample_count=3)
    sample_frames_from_worklist(
        sampling_worklist,
        trajectory_dir=trajectory_dir,
        sampled_frame_dir=sampled_dir,
    )
    return trajectory_dir, sampled_dir


def test_repository_worklists_and_target_examples_are_valid() -> None:
    planning = json.loads(DEFAULT_PLANNING_WORKLIST.read_text())
    sampling = json.loads(DEFAULT_SAMPLING_WORKLIST.read_text())
    validation = json.loads(DEFAULT_VALIDATION_WORKLIST.read_text())

    assert planning["schema"] == PLANNING_WORKLIST_SCHEMA
    assert sampling["schema"] == SAMPLING_WORKLIST_SCHEMA
    assert validation["schema"] == VALIDATION_WORKLIST_SCHEMA
    assert load_hand_qpos(DEFAULT_TARGET_POSE_DIR / "example.json").shape == (HAND_DOF,)
    assert load_hand_qpos(DEFAULT_TARGET_POSE_DIR / "1.json").shape == (HAND_DOF,)


def test_planning_worklist_generates_numeric_outputs_in_list_order(tmp_path) -> None:
    target_dir = tmp_path / "targets"
    trajectory_dir = tmp_path / "trajectories"
    first_target = np.linspace(-0.2, 0.8, HAND_DOF)
    second_target = np.linspace(0.1, 1.0, HAND_DOF)
    _write_target(target_dir / "1.json", first_target)
    _write_target(target_dir / "2.json", second_target)
    worklist = tmp_path / "planning.json"
    _write_planning_worklist(worklist, [2, 1])

    results = plan_trajectories_from_worklist(
        worklist,
        target_pose_dir=target_dir,
        trajectory_dir=trajectory_dir,
    )

    assert [result.target_pose_id for result in results] == [2, 1]
    assert [result.trajectory_path.name for result in results] == ["2.npz", "1.npz"]
    np.testing.assert_array_equal(
        FingerTrajectory.load_npz(trajectory_dir / "1.npz").q_rad[-1],
        first_target,
    )
    np.testing.assert_array_equal(
        FingerTrajectory.load_npz(trajectory_dir / "2.npz").q_rad[-1],
        second_target,
    )


def test_planning_preflights_every_target_before_writing(tmp_path) -> None:
    target_dir = tmp_path / "targets"
    trajectory_dir = tmp_path / "trajectories"
    _write_target(target_dir / "1.json", np.linspace(0.0, 1.0, HAND_DOF))
    worklist = tmp_path / "planning.json"
    _write_planning_worklist(worklist, [1, 2])

    with pytest.raises(FileNotFoundError):
        plan_trajectories_from_worklist(
            worklist,
            target_pose_dir=target_dir,
            trajectory_dir=trajectory_dir,
        )

    assert not trajectory_dir.exists()


def test_sampling_worklist_extracts_exact_source_frames(tmp_path) -> None:
    target_dir = tmp_path / "targets"
    trajectory_dir = tmp_path / "trajectories"
    sampled_dir = tmp_path / "sampled"
    _write_target(target_dir / "1.json", np.linspace(-0.1, 1.0, HAND_DOF))
    planning_worklist = tmp_path / "planning.json"
    _write_planning_worklist(planning_worklist, [1])
    plan_trajectories_from_worklist(
        planning_worklist,
        target_pose_dir=target_dir,
        trajectory_dir=trajectory_dir,
    )
    sampling_worklist = tmp_path / "sampling.json"
    _write_sampling_worklist(sampling_worklist, [1])

    (result,) = sample_frames_from_worklist(
        sampling_worklist,
        trajectory_dir=trajectory_dir,
        sampled_frame_dir=sampled_dir,
    )

    source = FingerTrajectory.load_npz(trajectory_dir / "1.npz")
    with np.load(result.sampled_frame_path, allow_pickle=False) as payload:
        assert set(payload.files) == {
            "path_progress",
            "q_rad",
            "source_dt_s",
            "source_indices",
            "time_s",
        }
        indices = payload["source_indices"]
        assert indices.shape == (7,)
        np.testing.assert_array_equal(payload["q_rad"], source.q_rad[indices])
        np.testing.assert_array_equal(
            payload["time_s"],
            indices.astype(np.float64) * source.dt_s,
        )
        assert indices[0] == 0
        assert indices[-1] == source.q_rad.shape[0] - 1


def test_validation_worklist_resolves_id_derived_jobs_in_order(tmp_path) -> None:
    trajectory_dir, sampled_dir = _write_validation_inputs(tmp_path, [1, 2])
    worklist = tmp_path / "validation.json"
    _write_validation_worklist(worklist, [2, 1], object_yaws_rad=[0.0, 0.5])

    jobs = validation_jobs_from_worklist(
        worklist,
        trajectory_dir=trajectory_dir,
        sampled_frame_dir=sampled_dir,
        reset_pool_dir=tmp_path / "pools",
        report_dir=tmp_path / "reports",
        sheet_dir=tmp_path / "sheets",
    )

    assert [job.trajectory_id for job in jobs] == [2, 1]
    assert [job.trajectory_path.name for job in jobs] == ["2.npz", "1.npz"]
    assert [job.sampled_frame_path.name for job in jobs] == ["2.npz", "1.npz"]
    assert all(job.source_indices == (0, 4, 8) for job in jobs)
    assert [job.reset_pool_path.name for job in jobs] == ["2.json", "1.json"]
    assert [job.report_path.name for job in jobs] == ["2.json", "1.json"]
    assert [job.sheet_path.name for job in jobs] == ["2.png", "1.png"]
    assert all(job.minimum_hand_rms_rad == pytest.approx(0.008) for job in jobs)
    assert all(job.object_yaws_rad == (0.0, 0.5) for job in jobs)


def test_validation_worklist_preflights_every_source(tmp_path) -> None:
    trajectory_dir, sampled_dir = _write_validation_inputs(tmp_path, [1])
    worklist = tmp_path / "validation.json"
    _write_validation_worklist(worklist, [1, 2])

    with pytest.raises(FileNotFoundError, match="2.npz"):
        validation_jobs_from_worklist(
            worklist,
            trajectory_dir=trajectory_dir,
            sampled_frame_dir=sampled_dir,
        )


@pytest.mark.parametrize(
    ("minimum_hand_rms_rad", "object_yaws_rad", "match"),
    (
        (-0.001, [0.0], "non-negative"),
        (0.008, [], "non-empty"),
        (0.008, [0.0, 0.0], "duplicate"),
    ),
)
def test_validation_worklist_rejects_invalid_validation_settings(
    tmp_path,
    minimum_hand_rms_rad: float,
    object_yaws_rad: list[float],
    match: str,
) -> None:
    worklist = tmp_path / "validation.json"
    _write_validation_worklist(
        worklist,
        [1],
        minimum_hand_rms_rad=minimum_hand_rms_rad,
        object_yaws_rad=object_yaws_rad,
    )

    with pytest.raises(ValueError, match=match):
        validation_jobs_from_worklist(worklist, trajectory_dir=tmp_path)


def test_validation_worklist_rejects_stale_sampled_frames(tmp_path) -> None:
    trajectory_dir, sampled_dir = _write_validation_inputs(tmp_path, [1])
    sampled_path = sampled_dir / "1.npz"
    with np.load(sampled_path, allow_pickle=False) as payload:
        fields = {name: payload[name] for name in payload.files}
    fields["q_rad"] = fields["q_rad"].copy()
    fields["q_rad"][1, 0] += 0.01
    with sampled_path.open("wb") as output_file:
        np.savez_compressed(output_file, **fields)
    worklist = tmp_path / "validation.json"
    _write_validation_worklist(worklist, [1])

    with pytest.raises(ValueError, match="exactly match"):
        validation_jobs_from_worklist(
            worklist,
            trajectory_dir=trajectory_dir,
            sampled_frame_dir=sampled_dir,
        )


@pytest.mark.parametrize(
    ("ids", "match"),
    (([], "non-empty"), ([1, 1], "duplicate"), ([0], "positive integers")),
)
def test_worklist_rejects_invalid_numeric_ids(
    tmp_path,
    ids: list[int],
    match: str,
) -> None:
    worklist = tmp_path / "planning.json"
    _write_planning_worklist(worklist, ids)

    with pytest.raises(ValueError, match=match):
        plan_trajectories_from_worklist(worklist, target_pose_dir=tmp_path)

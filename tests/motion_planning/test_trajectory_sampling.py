"""Pure NumPy contracts for planner-independent trajectory sampling."""

from __future__ import annotations

import numpy as np
import pytest

from motion_planning import (
    HAND_DOF,
    NaturalFingerMotionPlanner,
    normalized_hand_arc_length,
    sample_hand_trajectory_at_progress,
    sample_hand_trajectory_stratified,
    select_hand_waypoint_indices_stratified,
)


def _pose(first: float = 0.0, second: float = 0.0) -> np.ndarray:
    value = np.zeros(HAND_DOF, dtype=np.float64)
    value[:2] = (first, second)
    return value


def test_interpolation_uses_joint_space_arc_length_not_frame_or_time() -> None:
    trajectory = np.stack((_pose(), _pose(2.0), _pose(2.0, 1.0)))

    samples = sample_hand_trajectory_at_progress(
        trajectory,
        (0.25, 0.50, 0.75),
        time_s=(0.0, 10.0, 11.0),
    )

    np.testing.assert_allclose(
        samples.q_rad[:, :2],
        ((0.75, 0.0), (1.50, 0.0), (2.0, 0.25)),
    )
    np.testing.assert_array_equal(samples.segment_start_indices, (0, 0, 1))
    np.testing.assert_array_equal(samples.segment_end_indices, (1, 1, 2))
    np.testing.assert_allclose(samples.interpolation_alpha, (0.375, 0.75, 0.25))
    np.testing.assert_allclose(samples.time_s, (3.75, 7.5, 10.25))


def test_sampling_is_invariant_to_density_and_duplicate_hold_frames() -> None:
    sparse = np.stack((_pose(), _pose(1.0), _pose(2.0)))
    dense_with_holds = np.stack(
        (
            _pose(),
            _pose(),
            _pose(0.25),
            _pose(0.75),
            _pose(1.0),
            _pose(1.0),
            _pose(1.5),
            _pose(2.0),
            _pose(2.0),
        )
    )

    sparse_samples = sample_hand_trajectory_stratified(
        sparse,
        sample_count=8,
    )
    dense_samples = sample_hand_trajectory_stratified(
        dense_with_holds,
        sample_count=8,
    )

    np.testing.assert_allclose(sparse_samples.q_rad, dense_samples.q_rad)
    assert np.all(np.diff(sparse_samples.path_progress) > 0.0)
    assert sparse_samples.path_progress[0] > 0.0
    assert sparse_samples.path_progress[-1] < 1.0


def test_nonmonotonic_path_accumulates_forward_path_distance() -> None:
    trajectory = np.stack((_pose(), _pose(1.0), _pose(), _pose(2.0)))

    progress = normalized_hand_arc_length(trajectory)
    samples = sample_hand_trajectory_at_progress(trajectory, (0.25, 0.50, 0.75))

    np.testing.assert_allclose(progress, (0.0, 0.25, 0.50, 1.0))
    np.testing.assert_allclose(samples.q_rad[:, 0], (1.0, 0.0, 1.0))
    np.testing.assert_array_equal(samples.segment_start_indices, (0, 1, 2))


def test_joint_scales_change_the_path_metric_without_using_path_displacement() -> None:
    trajectory = np.stack((_pose(), _pose(2.0), _pose(2.0, 1.0)))
    scales = np.ones(HAND_DOF)
    scales[0] = 4.0

    raw = normalized_hand_arc_length(trajectory)
    scaled = normalized_hand_arc_length(
        trajectory,
        joint_scales_rad=scales,
    )

    assert raw[1] == pytest.approx(2.0 / 3.0)
    assert scaled[1] == pytest.approx(1.0 / 3.0)


def test_waypoint_selection_is_distinct_ordered_and_keeps_real_endpoints() -> None:
    trajectory = np.stack(
        (
            _pose(),
            _pose(),
            _pose(0.3),
            _pose(0.9),
            _pose(1.4),
            _pose(2.0),
            _pose(2.0),
        )
    )

    indices = select_hand_waypoint_indices_stratified(
        trajectory,
        sample_count=4,
        include_progress_bounds=True,
    )

    assert indices[0] == 0
    assert indices[-1] == len(trajectory) - 1
    assert tuple(sorted(set(indices))) == indices


def test_interpolated_endpoint_provenance_names_the_real_endpoint_frames() -> None:
    trajectory = np.stack((_pose(), _pose(), _pose(1.0), _pose(1.0)))

    samples = sample_hand_trajectory_at_progress(
        trajectory,
        (0.0, 1.0),
        time_s=(0.0, 1.0, 2.0, 3.0),
    )

    np.testing.assert_array_equal(samples.segment_start_indices, (0, 3))
    np.testing.assert_array_equal(samples.segment_end_indices, (0, 3))
    np.testing.assert_array_equal(samples.interpolation_alpha, (0.0, 0.0))
    np.testing.assert_array_equal(samples.time_s, (0.0, 3.0))


def test_real_planner_trajectory_needs_no_closure_or_phase_metadata() -> None:
    target = np.linspace(-0.2, 1.0, HAND_DOF)
    trajectory = NaturalFingerMotionPlanner().plan_grasp(target)

    samples = sample_hand_trajectory_stratified(
        trajectory.q_rad,
        time_s=np.arange(trajectory.q_rad.shape[0]) * trajectory.dt_s,
        sample_count=9,
    )

    assert samples.q_rad.shape == (9, HAND_DOF)
    assert samples.time_s is not None
    assert np.isfinite(samples.q_rad).all()


@pytest.mark.parametrize(
    "trajectory",
    (
        np.zeros(HAND_DOF),
        np.zeros((1, HAND_DOF)),
        np.zeros((2, HAND_DOF - 1)),
        np.full((2, HAND_DOF), np.nan),
        np.zeros((3, HAND_DOF)),
    ),
)
def test_sampling_rejects_invalid_or_zero_length_trajectory(trajectory) -> None:
    with pytest.raises(ValueError):
        sample_hand_trajectory_stratified(trajectory, sample_count=2)


@pytest.mark.parametrize("sample_count", (True, 0, -1, 1.5))
def test_sampling_rejects_invalid_sample_count(sample_count) -> None:
    with pytest.raises(ValueError, match="sample_count"):
        sample_hand_trajectory_stratified(
            np.stack((_pose(), _pose(1.0))),
            sample_count=sample_count,
        )


def test_sampling_rejects_bad_progress_time_and_scales() -> None:
    trajectory = np.stack((_pose(), _pose(1.0)))

    with pytest.raises(ValueError, match="progress_range"):
        sample_hand_trajectory_stratified(
            trajectory,
            sample_count=2,
            progress_range=(0.8, 0.2),
        )
    with pytest.raises(ValueError, match="time_s"):
        sample_hand_trajectory_at_progress(
            trajectory,
            (0.5,),
            time_s=(0.0, 0.0),
        )
    with pytest.raises(ValueError, match="joint_scales_rad"):
        sample_hand_trajectory_at_progress(
            trajectory,
            (0.5,),
            joint_scales_rad=np.zeros(HAND_DOF),
        )


def test_sample_arrays_do_not_alias_mutable_inputs() -> None:
    trajectory = np.stack((_pose(), _pose(1.0)))
    samples = sample_hand_trajectory_at_progress(trajectory, (0.25, 0.75))

    trajectory[:] = 99.0

    np.testing.assert_allclose(samples.q_rad[:, 0], (0.25, 0.75))
    assert not samples.q_rad.flags.writeable
    assert not samples.path_progress.flags.writeable

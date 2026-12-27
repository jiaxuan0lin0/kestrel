"""Pure NumPy contracts for the hand-only H22 motion planner."""

from __future__ import annotations

import json

import numpy as np
import pytest

from motion_planning import (
    FingerMotionPlannerCfg,
    FingerTrajectory,
    HAND_DOF,
    NaturalFingerMotionPlanner,
    load_hand_qpos,
)


REFERENCE_GRASP_Q = np.asarray(
    (
        1.204,
        -0.31415,
        0.547,
        -0.31415,
        1.220,
        0.870,
        -0.071,
        1.020,
        1.020,
        0.760,
        -0.019,
        1.020,
        1.020,
        0.750,
        0.062,
        1.020,
        1.020,
        0.001,
        0.870,
        0.058,
        1.020,
        1.020,
    ),
    dtype=np.float64,
)


def _reference() -> np.ndarray:
    return REFERENCE_GRASP_Q.copy()


def _finite_difference_derivatives(
    trajectory: FingerTrajectory,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edge_order = 2 if trajectory.q_rad.shape[0] >= 3 else 1
    velocity = np.gradient(
        trajectory.q_rad,
        trajectory.dt_s,
        axis=0,
        edge_order=edge_order,
    )
    acceleration = np.gradient(
        velocity,
        trajectory.dt_s,
        axis=0,
        edge_order=edge_order,
    )
    jerk = np.gradient(
        acceleration,
        trajectory.dt_s,
        axis=0,
        edge_order=edge_order,
    )
    return velocity, acceleration, jerk


def test_loader_reorders_named_joints_and_ignores_root_fields(tmp_path) -> None:
    planner = NaturalFingerMotionPlanner()
    reference = _reference()
    path = tmp_path / "reference.json"
    path.write_text(
        json.dumps(
            {
                "reference_grasp_pose": {
                    "root_position_m": [9.0, 8.0, 7.0],
                    "root_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                    "hand_qpos_rad": {
                        name: float(reference[planner.joint_names.index(name)])
                        for name in reversed(planner.joint_names)
                    },
                }
            }
        )
    )

    loaded = load_hand_qpos(path)

    np.testing.assert_array_equal(loaded, reference)


def test_loader_rejects_missing_or_unknown_joint(tmp_path) -> None:
    joint_names = NaturalFingerMotionPlanner().joint_names
    mapping = dict(zip(joint_names, _reference().tolist(), strict=True))
    mapping.pop(joint_names[-1])
    mapping["unknown_joint"] = 0.0
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"hand_qpos_rad": mapping}))

    with pytest.raises(ValueError, match="missing=.*unknown"):
        load_hand_qpos(path)


def test_plan_grasp_has_fixed_home_and_exact_unclipped_target_endpoints() -> None:
    planner = NaturalFingerMotionPlanner()
    target = _reference()

    trajectory = planner.plan_grasp(target)

    assert trajectory.q_rad.ndim == 2
    assert trajectory.q_rad.shape[1] == HAND_DOF == 22
    assert trajectory.q_rad.shape[0] >= 2
    assert np.isfinite(trajectory.q_rad).all()
    assert trajectory.dt_s > 0.0
    assert trajectory.duration_s == pytest.approx(
        (trajectory.q_rad.shape[0] - 1) * trajectory.dt_s
    )
    np.testing.assert_array_equal(trajectory.q_rad[0], np.zeros(HAND_DOF))
    np.testing.assert_array_equal(trajectory.q_rad[-1], target)

    delta = target - trajectory.q_rad[0]
    for joint_index, joint_delta in enumerate(delta):
        signed_steps = np.diff(trajectory.q_rad[:, joint_index]) * np.sign(joint_delta)
        assert np.all(signed_steps >= -1.0e-12)


def test_plan_grasp_preserves_natural_anatomical_stagger() -> None:
    planner = NaturalFingerMotionPlanner()
    target = _reference()
    trajectory = planner.plan_grasp(target)
    index = int(round(0.36 * (trajectory.q_rad.shape[0] - 1)))
    progress = trajectory.q_rad[index] / target

    joint_index = {name: planner.joint_names.index(name) for name in planner.joint_names}
    index_aa = joint_index["right_index_MCP_AA"]
    thumb_cmc_fe = joint_index["right_thumb_CMC_FE"]
    thumb_cmc_aa = joint_index["right_thumb_CMC_AA"]
    thumb_mcp_fe = joint_index["right_thumb_MCP_FE"]
    thumb_mcp_aa = joint_index["right_thumb_MCP_AA"]
    index_mcp = joint_index["right_index_MCP_FE"]
    pinky_mcp = joint_index["right_pinky_MCP_FE"]
    index_pip = joint_index["right_index_PIP"]
    index_dip = joint_index["right_index_DIP"]
    thumb_ip = joint_index["right_thumb_IP"]

    assert progress[index_aa] > progress[index_mcp]
    assert progress[pinky_mcp] > progress[index_mcp]
    assert progress[index_mcp] > progress[index_pip]
    assert progress[index_pip] > progress[index_dip]
    assert progress[thumb_ip] < progress[index_pip]
    assert progress[thumb_cmc_aa] == pytest.approx(progress[thumb_cmc_fe])
    assert progress[thumb_mcp_aa] == pytest.approx(progress[thumb_mcp_fe])
    assert progress[index_aa] > progress[thumb_cmc_aa]


def test_plan_grasp_respects_every_joint_derivative_limit() -> None:
    velocity_limits = tuple(np.linspace(0.80, 1.40, HAND_DOF))
    acceleration_limits = tuple(np.linspace(2.0, 4.2, HAND_DOF))
    jerk_limits = tuple(np.linspace(15.0, 36.0, HAND_DOF))
    cfg = FingerMotionPlannerCfg(
        duration_s=0.05,
        max_joint_velocity_rad_s=velocity_limits,
        max_joint_acceleration_rad_s2=acceleration_limits,
        max_joint_jerk_rad_s3=jerk_limits,
    )
    trajectory = NaturalFingerMotionPlanner(cfg).plan_grasp(_reference())

    velocity, acceleration, jerk = _finite_difference_derivatives(trajectory)

    tolerance = 1.001
    assert np.all(
        np.max(np.abs(velocity), axis=0)
        <= tolerance * np.asarray(cfg.max_joint_velocity_rad_s)
    )
    assert np.all(
        np.max(np.abs(acceleration), axis=0)
        <= tolerance * np.asarray(cfg.max_joint_acceleration_rad_s2)
    )
    assert np.all(
        np.max(np.abs(jerk), axis=0)
        <= tolerance * np.asarray(cfg.max_joint_jerk_rad_s3)
    )


@pytest.mark.parametrize(
    "requested_value",
    (
        np.deg2rad(105.0) + 1.0e-6,
        6.0,
    ),
    ids=("slightly-outside-usd-limit", "far-outside-usd-limit"),
)
def test_plan_grasp_does_not_reject_or_clip_out_of_limit_targets(
    requested_value: float,
) -> None:
    target = _reference()
    target[0] = requested_value

    trajectory = NaturalFingerMotionPlanner().plan_grasp(target)

    assert trajectory.q_rad[-1, 0] == requested_value
    np.testing.assert_array_equal(trajectory.q_rad[-1], target)


def test_plan_batch_matches_independent_plans_exactly() -> None:
    planner = NaturalFingerMotionPlanner()
    targets = np.stack(
        (
            _reference(),
            -0.25 * _reference(),
            np.linspace(-0.4, 0.7, HAND_DOF),
        )
    )

    batch = planner.plan_batch(targets)
    independent = tuple(planner.plan_grasp(target) for target in targets)

    assert len(batch) == len(independent) == targets.shape[0]
    for batched, single in zip(batch, independent, strict=True):
        assert batched.dt_s == single.dt_s
        np.testing.assert_array_equal(batched.q_rad, single.q_rad)


def test_trajectory_minimal_npz_round_trip(tmp_path) -> None:
    expected = NaturalFingerMotionPlanner().plan_grasp(_reference())

    path = expected.save_npz(tmp_path / "nested" / "finger_trajectory.npz")

    with np.load(path, allow_pickle=False) as payload:
        assert set(payload.files) == {"q_rad", "dt_s"}
        assert payload["q_rad"].shape == expected.q_rad.shape
        assert payload["dt_s"].shape == ()
    actual = FingerTrajectory.load_npz(path)
    np.testing.assert_array_equal(actual.q_rad, expected.q_rad)
    assert actual.dt_s == expected.dt_s


@pytest.mark.parametrize(
    "target",
    (
        np.zeros(HAND_DOF - 1),
        np.zeros(HAND_DOF + 1),
        np.zeros((1, HAND_DOF)),
        np.full(HAND_DOF, np.nan),
        np.full(HAND_DOF, np.inf),
    ),
)
def test_plan_grasp_rejects_invalid_shape_or_nonfinite_target(target: np.ndarray) -> None:
    with pytest.raises(ValueError):
        NaturalFingerMotionPlanner().plan_grasp(target)


@pytest.mark.parametrize(
    "targets",
    (
        np.zeros(HAND_DOF),
        np.zeros((2, HAND_DOF - 1)),
        np.full((2, HAND_DOF), np.nan),
        np.full((2, HAND_DOF), np.inf),
    ),
)
def test_plan_batch_rejects_invalid_shape_or_nonfinite_targets(
    targets: np.ndarray,
) -> None:
    with pytest.raises(ValueError):
        NaturalFingerMotionPlanner().plan_batch(targets)


@pytest.mark.parametrize(
    ("q_rad", "dt_s"),
    (
        (np.zeros(HAND_DOF), 0.01),
        (np.zeros((1, HAND_DOF)), 0.01),
        (np.zeros((2, HAND_DOF - 1)), 0.01),
        (np.full((2, HAND_DOF), np.nan), 0.01),
        (np.zeros((2, HAND_DOF)), 0.0),
        (np.zeros((2, HAND_DOF)), np.inf),
    ),
)
def test_finger_trajectory_rejects_invalid_q_or_dt(q_rad, dt_s) -> None:
    with pytest.raises(ValueError):
        FingerTrajectory(q_rad=q_rad, dt_s=dt_s)

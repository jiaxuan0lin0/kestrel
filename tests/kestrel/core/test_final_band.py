from __future__ import annotations
import math
import pytest
import torch
from manipulation.tasks.kestrel.core.task_state.final_band import (
    FinalBandReference,
)

TEN_DEGREES = math.radians(10.0)


def _reference(n):
    return FinalBandReference(
        n,
        "cpu",
        position_epsilon_m=0.01,
        rotation_epsilon_rad=TEN_DEGREES,
        hand_rms_epsilon_rad=0.1,
        hand_joint_epsilon_rad=(0.2,) * 22,
        dtype=torch.float64,
    )


def _errors(position, rotation, hand_rms, hand_joint):
    values = [
        torch.tensor(value, dtype=torch.float64)
        for value in (position, rotation, hand_rms)
    ]
    return (*values, torch.as_tensor(hand_joint, dtype=torch.float64))


def test_reset_errors_are_recorded_once_per_episode_and_columns_are_live_for_every_target():
    reference = _reference(3)
    joints = torch.full((3, 22), 0.6, dtype=torch.float64)
    at_reset = _errors([0.11, 0.21, 0.31], [1.0, 2.0, 3.0], [0.3, 0.4, 0.5], joints)
    assert reference.observe(*at_reset).all(), (
        "live from the episode's first observation"
    )
    torch.testing.assert_close(reference.reset_position_error_m, at_reset[0])
    assert not reference.pending.any()
    later = _errors([0.02, 0.03, 0.04], [0.1, 0.2, 0.3], [0.1, 0.1, 0.1], joints / 3)
    assert reference.observe(*later).all()
    torch.testing.assert_close(reference.reset_position_error_m, at_reset[0])
    torch.testing.assert_close(reference.reset_hand_joint_error_rad, joints)
    reference.reset(torch.tensor([1]))
    assert reference.pending.tolist() == [False, True, False]
    assert reference.observe(*later).all()
    torch.testing.assert_close(
        reference.reset_position_error_m,
        torch.tensor([0.11, 0.03, 0.31], dtype=torch.float64),
    )
    reference.reset()
    broken = _errors([float("nan"), 0.5, 0.5], [1.0, 1.0, 1.0], [0.2, 0.2, 0.2], joints)
    assert reference.observe(*broken).tolist() == [False, True, True]
    assert reference.pending.tolist() == [True, False, False]
    assert reference.reset_position_error_m[0] == pytest.approx(0.11)

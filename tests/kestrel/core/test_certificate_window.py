"""The shared window records uninterrupted candidate holds and their target errors."""

import math
import pytest
import torch
from manipulation.tasks.kestrel.core.task_state.certificate_window import (
    CertificateWindow,
)
from manipulation.tasks.kestrel.core.task_state.certificate_window import (
    certificate_errors,
    target_pose_cost_of,
)
from manipulation.tasks.kestrel.core.sensing.pose_metrics import (
    normalized_target_pose_cost,
)
from manipulation.tasks.kestrel.core.constants import (
    TARGET_POSE_COST_HAND_SCALE_RAD,
)
from types import SimpleNamespace


def _window(n=2):
    return CertificateWindow(n, "cpu", torch.float32, window_s=0.15, physics_dt=0.05)


def _poses(n):
    pose = torch.zeros(n, 7)
    pose[:, 6] = 1.0
    return (pose, pose.clone())


def test_the_certificate_takes_any_grasp_after_the_window_and_records_its_target_errors():
    window = _window()
    obj, palm = _poses(2)
    palm[:, 0] = 0.05
    hand = torch.zeros(2, 22)
    hand[:, 5] = 0.3
    tracker = SimpleNamespace(
        _final_target_palm_position_object=torch.zeros(2, 3),
        _final_target_palm_quaternion_object=obj[:, 3:7],
        _final_target_hand_q=torch.zeros_like(hand),
        cfg=SimpleNamespace(
            certificate=SimpleNamespace(
                target_pose_cost_position_scale_m=0.02,
                target_pose_cost_rotation_scale_rad=math.radians(20.0),
            )
        ),
        certificate=window,
    )
    errors, _ = certificate_errors(tracker, palm[:, :3], palm[:, 3:7], hand)
    cost = target_pose_cost_of(tracker, palm[:, :3], palm[:, 3:7], hand)
    for tick in range(3):
        certified = window.advance(
            torch.ones(2, dtype=torch.bool),
            object_pose_w=obj,
            palm_pose_w=palm,
            target_pose_cost=cost,
        )
        window.finish(
            certified,
            errors=errors,
            elapsed_s=torch.full((2,), 0.35),
            latch_each_tick=False,
            record_hold=False,
        )
        assert window.latched.tolist() == [tick == 2, tick == 2]
        if tick == 1:
            assert window.window_ticks.tolist() == [2, 2]
    assert window.window_ticks.tolist() == [3, 3]
    assert window.time_s.tolist() == pytest.approx([0.35, 0.35])
    torch.testing.assert_close(window.certified_errors, errors)
    torch.testing.assert_close(window.best_target_pose_cost, cost)
    torch.testing.assert_close(
        window.certified_errors[0],
        torch.tensor([0.05, 0.0, math.sqrt(0.09 / 22)]),
        atol=1e-6,
        rtol=0,
    )
    expected = normalized_target_pose_cost(
        torch.tensor([[0.05, 0.0, 0.0]]),
        torch.zeros(1, 3),
        torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
        torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
        hand[:1],
        torch.zeros(1, 22),
        0.02,
        math.radians(20.0),
        torch.tensor(TARGET_POSE_COST_HAND_SCALE_RAD),
    )
    assert window.best_target_pose_cost[0].item() == pytest.approx(expected.item())
    certified = window.advance(
        ~window.latched, object_pose_w=obj, palm_pose_w=palm, target_pose_cost=cost
    )
    window.finish(
        certified,
        errors=errors,
        elapsed_s=torch.ones(2),
        latch_each_tick=False,
        record_hold=False,
    )
    assert window.window_ticks.tolist() == [0, 0]
    assert window.latched.all()


def test_object_drift_in_the_palm_is_recorded_without_restarting_the_window():
    window = _window(1)
    obj, palm = _poses(1)
    candidate = torch.ones(1, dtype=torch.bool)
    for _ in range(2):
        window.advance(
            candidate,
            object_pose_w=obj,
            palm_pose_w=palm,
            target_pose_cost=torch.ones(1),
        )
    obj[0, 1] = 0.015
    certified = window.advance(
        candidate, object_pose_w=obj, palm_pose_w=palm, target_pose_cost=torch.ones(1)
    )
    window.finish(
        certified,
        errors=torch.zeros(1, 3),
        elapsed_s=torch.ones(1),
        latch_each_tick=False,
        record_hold=False,
    )
    assert window.latched[0] and window.max_drift_m.item() == pytest.approx(0.015)


def test_each_tick_latch_releases_and_hold_record_never_decreases():
    window = _window(1)
    obj, palm = _poses(1)
    for touching in (True, True, True, False, True):
        certified = window.advance(
            torch.tensor([touching]),
            object_pose_w=obj,
            palm_pose_w=palm,
            target_pose_cost=torch.tensor([0.2]),
        )
        window.finish(
            certified,
            errors=torch.zeros(1, 3),
            elapsed_s=torch.ones(1),
            latch_each_tick=True,
            record_hold=True,
        )
        assert torch.equal(window.latched, certified)
    assert not window.latched.item()
    assert window.hold_record.item() == 1.0
    window.reset(torch.tensor([0]))
    assert window.start_pending.item()
    assert window.hold_record.item() == 0.0
    assert torch.isinf(window.best_target_pose_cost).all()


def test_start_cost_is_recorded_once_per_reset_and_partial_reset_keeps_other_rows():
    window = _window()
    window.record_start_cost(torch.tensor([0.2, 0.3]))
    window.record_start_cost(torch.tensor([0.8, 0.9]))
    torch.testing.assert_close(window.start_target_pose_cost, torch.tensor([0.2, 0.3]))
    window.reset(torch.tensor([1]))
    window.record_start_cost(torch.tensor([0.6, 0.7]))
    torch.testing.assert_close(window.start_target_pose_cost, torch.tensor([0.2, 0.7]))

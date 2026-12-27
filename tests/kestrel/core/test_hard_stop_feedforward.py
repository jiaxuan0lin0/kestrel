"""The hand's held feed-forward on a hard stop.

H22MITAction's held feed-forward is the previous one plus this step's increment clamped to +-E, for every joint and
state: on a hard stop, free or loaded, a further push into the stop is accepted up to the clamp, and the over-limit cost
charges only the parts the two clamps discard (c, d) besides its tick parts.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import torch

from tests.kestrel.fakes import LiveSensing, attach_target_command

from manipulation.controllers import H22MITController, H22MITControllerCfg
from manipulation.tasks.kestrel.core.control.actions import H22MITAction
from manipulation.tasks.kestrel.core.rl.model.action_mapping import clip_command
from manipulation.tasks.kestrel.core.sensing.hand_command_over_limit import (
    HandOverLimitMeter,
    over_limit_cost,
)

SCALE = 0.0625
STIFFNESS = 4.0
EFFORT = 2.0          # E = 8 full feed-forward increments Kp s = 0.25 N m


def _hand(n, joints):
    """A H22MITAction on its real methods with simulator doubles: hard stops +-0.5 rad, command range +-0.4 rad."""
    hand = H22MITAction.__new__(H22MITAction)
    hand._sensors = LiveSensing()
    controller = H22MITController(H22MITControllerCfg(action_scale_rad=(SCALE,) * joints), num_envs=n,
                                     num_joints=joints, device='cpu')
    controller.record_discarded_requests()
    hard = torch.tensor([-0.5, 0.5]).repeat(n, joints, 1)
    asset = attach_target_command(SimpleNamespace(data=SimpleNamespace(
        joint_pos=SimpleNamespace(torch=torch.zeros(n, joints)), joint_pos_limits=SimpleNamespace(torch=hard))))
    hand.__dict__.update(
        _asset=asset, _joint_ids=torch.arange(joints), _controller=controller,
        _command_joint_limits=torch.tensor([-0.4, 0.4]).repeat(n, joints, 1), _fixed_coupled_limits=None,
        _fixed_feedforward_scale=torch.full((n, joints), EFFORT),
        _fixed_feedforward_increment=torch.full((n, joints), STIFFNESS) * controller.action_scale_rad,
        _feedforward_discard=SimpleNamespace(value=torch.zeros(n, joints)), _raw_actions=torch.zeros(n, 2 * joints),
        _reset_command=torch.zeros(n, joints), _reset_feedforward=torch.zeros(n, joints),
        _reset_command_pending=torch.zeros(n, dtype=torch.bool))
    controller.reset(torch.zeros(n, joints))
    return hand


def test_a_joint_on_its_hard_stop_accepts_further_feedforward_up_to_the_clamp():
    n, joints = 3, 2
    hand = _hand(n, joints)
    # Row 0 rests on the upper hard stop, row 1 on the lower one (both pushed by the policy into the stop), row 2 inside.
    q = torch.tensor([[0.5, 0.5], [-0.5, -0.5], [0.0, 0.1]])
    hand._asset.data.joint_pos.torch = q
    hand._controller._joint_pos_target.copy_(torch.tensor([[0.4, 0.4], [-0.4, -0.4], [0.0, 0.1]]))
    side = torch.tensor([[1.0], [-1.0], [1.0]])
    actions = torch.cat((side * torch.full((n, joints), 3.0), side * torch.tensor([[2.0, 0.7]])), -1)
    held = torch.zeros(n, joints)
    for _ in range(12):
        H22MITAction.process_actions(hand, actions)
        requested = held + hand._fixed_feedforward_increment * clip_command(actions[:, joints:])
        expected = torch.minimum(torch.maximum(requested, -hand._fixed_feedforward_scale), hand._fixed_feedforward_scale)
        # The held torque is exactly the +-E-clamped request on and off the stops; the clamp's excess is the discard d.
        assert torch.equal(hand._controller.feedforward_effort, expected)
        assert torch.equal(hand.feedforward_discard_increments,
                           (requested - expected).abs() / hand._fixed_feedforward_increment)
        held = expected
    # Twelve pushes into the stop: the first joint reached the clamp E on both stops, the second keeps building drive.
    torch.testing.assert_close(held[:, 0], torch.tensor([EFFORT, -EFFORT, EFFORT]))
    assert bool((held[:2, 1].abs() > 0.5 * EFFORT).all())
    assert not hasattr(hand, '_stop_rejection') and not hasattr(H22MITAction, 'stop_rejection_increments')


def test_a_zero_feedforward_action_keeps_the_held_drive_on_the_stop():
    hand = _hand(1, 1)
    hand._asset.data.joint_pos.torch = torch.tensor([[0.5]])
    hand._controller._joint_pos_target.copy_(torch.tensor([[0.4]]))
    hand._controller.set_feedforward_effort(torch.tensor([[1.5]]))
    H22MITAction.process_actions(hand, torch.zeros(1, 2))
    assert torch.equal(hand._controller.feedforward_effort, torch.tensor([[1.5]]))


def test_the_over_limit_cost_of_a_step_meters_the_two_clamp_discards_without_charging_them():
    assert list(inspect.signature(HandOverLimitMeter.begin_control_step).parameters) == [
        'self', 'range_increments', 'feedforward_increments']
    meter = HandOverLimitMeter(2, 3, 0.05 / 12, 0.05, 'cpu', joint_finger=torch.tensor([0, 1, 2]))
    c = torch.tensor([[0.0, 0.5, 0.0], [1.0, 0.0, 0.0]])
    d = torch.tensor([[0.0, 0.0, 0.25], [0.0, 0.0, 0.0]])
    meter.begin_control_step(c, d)
    # 12-11: metered only (the PPO bounds loss prices the discards); no other record enters the cost.
    torch.testing.assert_close(meter.range_step_cost, over_limit_cost(c).sum(-1))
    torch.testing.assert_close(meter.ff_range_step_cost, over_limit_cost(d).sum(-1))
    assert not meter.step_cost.any()



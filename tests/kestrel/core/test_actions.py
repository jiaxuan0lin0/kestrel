from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tests.kestrel.fakes import LiveSensing, attach_target_command
from tensordict import TensorDict

from manipulation.controllers.arm_delta_pose import (
    ArmDeltaPoseController,
    ArmDeltaPoseControllerCfg,
)
from manipulation.controllers.h22_mit import (
    H22MITController,
    H22MITControllerCfg,
)
from manipulation.h22_coupled_limits import CoupledSoftLimits
from manipulation.h22_hand import H22_JOINT_NAMES
from manipulation.tasks.kestrel.core.checkpoint.shared_contract import (
    ACTION_DISTRIBUTION_CLASS,
)
from manipulation.tasks.kestrel.core.control.actions import (
    BaseDeltaPoseAction,
    H22MITAction,
)
from manipulation.tasks.kestrel.core.mdp.observations import (
    POLICY_OBSERVATION_DIM,
)
from manipulation.tasks.kestrel.core.rl.model.action_mapping import (
    transform_actions,
)
from manipulation.tasks.kestrel.core.rl.model.model import (
    GoalConditionedPointNetModel,
)


def _action_terms(num_envs, coupled=False):
    """Keep real action methods/controllers; replace only simulator measurements. ``coupled`` turns on the coupled
    side soft limits (H22MITActionCfg.coupled_side_soft_limits)."""
    base = BaseDeltaPoseAction.__new__(BaseDeltaPoseAction)
    base._sensors = LiveSensing()
    base._controller = ArmDeltaPoseController(ArmDeltaPoseControllerCfg(control_dt=0.04), num_envs=num_envs, device='cpu')
    base._command_ready = torch.zeros(num_envs, dtype=torch.bool)
    base._raw_actions = torch.zeros(num_envs, 6)
    base._cached_palm_jacobian = None
    pos = torch.zeros(num_envs, 3)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(num_envs, 1)
    base._compute_palm_pose_b = lambda: (pos, quat)
    base._joint_ids = list(range(6))
    base._asset = SimpleNamespace(data=SimpleNamespace(joint_pos=SimpleNamespace(torch=torch.zeros(num_envs, 6))))
    hand = H22MITAction.__new__(H22MITAction)
    hand._sensors = LiveSensing()
    hand._controller = H22MITController(H22MITControllerCfg(), num_envs=num_envs, num_joints=22, device='cpu')
    hand._raw_actions = torch.zeros(num_envs, 44)
    hand._joint_ids = list(range(22))
    hand._fixed_feedforward_increment = torch.linspace(0.05, 1.7, 22).repeat(num_envs, 1)
    hand._fixed_feedforward_scale = torch.linspace(0.19, 3.3, 22).repeat(num_envs, 1)
    hand._reset_command = torch.zeros(num_envs, 22)
    hand._reset_feedforward = torch.zeros(num_envs, 22)
    hand._reset_command_pending = torch.zeros(num_envs, dtype=torch.bool)
    hand._feedforward_discard = SimpleNamespace(value=torch.zeros(num_envs, 22))
    hand._asset = SimpleNamespace(data=SimpleNamespace(joint_pos=SimpleNamespace(torch=torch.zeros(num_envs, 22)), joint_pos_limits=SimpleNamespace(torch=torch.tensor([-1.0, 1.0]).repeat(num_envs, 22, 1))))
    hand._command_joint_limits = hand._asset.data.joint_pos_limits.torch
    hand._fixed_coupled_limits = CoupledSoftLimits(H22_JOINT_NAMES, hand._command_joint_limits[0]) if coupled else None
    for term in (base, hand):
        attach_target_command(term._asset)
    return (base, hand)

def _normalized_processed(base, hand):
    """Executed commands over their full steps; the feed-forward torque starts from zero after a reset, so one step's
    held torque over one full increment is that step's bounded command."""
    return torch.cat((base.processed_actions[:, :3] / base.controller.max_translation_step_m, base.processed_actions[:, 3:] / base.controller.max_rotation_step_rad, hand.processed_actions / hand.controller._action_scale_rad, hand.feedforward_torque / hand.feedforward_increment), dim=-1)

def test_action_terms_apply_the_action_map_once_without_losing_direction():
    """The palm's two 3-D groups keep the sqrt ball map; every hand channel is clipped to one full increment
    (clip_command, f0fd7c256 on main)."""
    base, hand = _action_terms(3)
    latent = torch.zeros(3, 50)
    latent[0, :6] = torch.tensor([3.0, 0.0, 0.0, 3.0, 0.0, 0.0])
    latent[1, :6] = torch.tensor([5.0, 0.0, 0.0, 5.0, 0.0, 0.0])
    latent[2, :6] = torch.tensor([3.0, -4.0, 0.0, -4.0, 3.0, 0.0])
    latent[:, 6:] = torch.tensor([3.0, 5.0, -4.0]).unsqueeze(-1)
    base.process_actions(latent[:, :6])
    hand.process_actions(latent[:, 6:])
    normalized = _normalized_processed(base, hand)
    torch.testing.assert_close(normalized, transform_actions(latent))
    assert normalized[0, 3] < normalized[1, 3] < 1.0
    for column in (6, 28):
        assert normalized[:, column].tolist() == [1.0, 1.0, -1.0]
    assert normalized[2, 3] / normalized[2, 4] == pytest.approx(-4.0 / 3.0)
    assert torch.linalg.vector_norm(normalized[:, :3], dim=-1).max() < 1.0
    assert torch.linalg.vector_norm(normalized[:, 3:6], dim=-1).max() < 1.0
    assert base.command_ready.all()
    torch.testing.assert_close(base.raw_actions, latent[:, :6], rtol=0, atol=0)
    torch.testing.assert_close(hand.raw_actions, latent[:, 6:], rtol=0, atol=0)

def test_native_deterministic_actor_reaches_controllers_with_exactly_one_mapping(monkeypatch):
    observations = TensorDict({'policy': torch.zeros(2, POLICY_OBSERVATION_DIM)}, batch_size=[2])
    actor = GoalConditionedPointNetModel(observations, {'actor': ['policy']}, 'actor', output_dim=50, hidden_dims=[8], distribution_cfg={'class_name': ACTION_DISTRIBUTION_CLASS, 'init_std': 0.35})
    mean = torch.linspace(-5.0, 5.0, 50)
    with torch.no_grad():
        for parameter in actor.mlp.parameters():
            parameter.zero_()
        actor.mlp[-1].bias.copy_(mean)
        latent = actor(observations)
    torch.testing.assert_close(latent, mean.expand(2, -1), rtol=0, atol=0)
    base, hand = _action_terms(2)
    base.process_actions(latent[:, :6])
    hand.process_actions(latent[:, 6:])
    normalized = _normalized_processed(base, hand)
    torch.testing.assert_close(normalized, transform_actions(latent))
    assert not torch.allclose(normalized, transform_actions(transform_actions(latent)))

def test_a_pending_reset_command_becomes_the_held_target_and_feedforward_of_its_environment_only():
    _, hand = _action_terms(3)
    hand._asset.data.joint_pos.torch[:] = 0.1
    command = torch.full((1, 22), 0.3)
    feedforward = torch.linspace(-0.15, 0.15, 22).unsqueeze(0)
    with pytest.raises(ValueError, match='feed-forward bound'):
        hand.set_reset_command(torch.tensor([1]), command, 1.1 * hand._fixed_feedforward_scale[:1])
    hand.set_reset_command(torch.tensor([1]), command, feedforward)
    with pytest.raises(ValueError):
        hand.set_reset_command(torch.tensor([0]), torch.full((1, 22), 2.0))
    hand.reset([1, 2])
    torch.testing.assert_close(hand.controller.joint_pos_target[1], command[0])
    torch.testing.assert_close(hand.feedforward_torque[1], feedforward[0])
    torch.testing.assert_close(hand.controller.joint_pos_target[2], torch.full((22,), 0.1))
    assert not hand.feedforward_torque[2].any()
    hand.reset([1])
    torch.testing.assert_close(hand.controller.joint_pos_target[1], torch.full((22,), 0.1))
    assert not hand.feedforward_torque[1].any()

def test_partial_action_reset_clears_only_selected_latent_commands():
    base, hand = _action_terms(3)
    latent = torch.linspace(-5.0, 5.0, 150).reshape(3, 50)
    base.process_actions(latent[:, :6])
    hand.process_actions(latent[:, 6:])
    held = hand.feedforward_torque.clone()
    base.reset([1])
    hand.reset([1])
    expected = latent.clone()
    expected[1].zero_()
    torch.testing.assert_close(base.raw_actions, expected[:, :6], rtol=0, atol=0)
    torch.testing.assert_close(hand.raw_actions, expected[:, 6:], rtol=0, atol=0)
    assert base.command_ready.tolist() == [True, False, True]
    assert not hand.feedforward_torque[1].any()
    torch.testing.assert_close(hand.feedforward_torque[[0, 2]], held[[0, 2]], rtol=0, atol=0)

from __future__ import annotations

import re

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from manipulation.controllers.h22_mit import (
    H22_MIT_DOF_LIMIT_SCALE,
    H22_OFFICIAL_ACTION_SCALE_RAD,
    H22MITController,
    H22MITControllerCfg,
)


def make_controller(*, num_envs: int=2, num_joints: int=3, device: str='cpu') -> H22MITController:
    cfg = H22MITControllerCfg()
    return H22MITController(cfg, num_envs=num_envs, num_joints=num_joints, device=device)

def symmetric_limits(num_joints: int, num_envs: int=2) -> torch.Tensor:
    """(num_envs, num_joints, 2) limits, the layout the hand action passes (its command range per environment)."""
    return torch.tensor([[-1.0, 1.0]]).repeat(num_envs, num_joints, 1)

@pytest.fixture(params=['cpu', 'cuda'])
def controller_device(request: pytest.FixtureRequest) -> str:
    if request.param == 'cuda' and (not torch.cuda.is_available()):
        pytest.skip('CUDA is unavailable.')
    return request.param

class _RejectScalarReadback(TorchDispatchMode):
    """Catch tensor-to-host scalar reads that synchronize the CUDA step loop."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten._local_scalar_dense.default:
            raise AssertionError('Held MIT commands must not read device scalars.')
        return func(*args, **kwargs or {})

def assert_missing_commands(controller: H22MITController, missing: list[int]) -> None:
    message = f'H22 MIT command is uninitialized for environments {missing}; call reset() or set_bounded_command() before compute().'
    with pytest.raises(RuntimeError, match=f'^{re.escape(message)}$'):
        controller.compute()

def test_mit_defaults_use_active_usd_limits() -> None:
    cfg = H22MITControllerCfg()
    assert not hasattr(cfg, 'target_reference'), 'increments always accumulate on the held target'
    assert not hasattr(cfg, 'action_clip'), "the policy's commands arrive bounded; nothing clips them"
    assert cfg.action_scale_rad == pytest.approx(1.0 / 24.0)
    assert cfg.joint_limit_scale == pytest.approx(H22_MIT_DOF_LIMIT_SCALE)
    assert cfg.joint_limit_scale == pytest.approx(1.0)

def test_bounded_commands_scale_and_accumulate() -> None:
    controller = make_controller()
    joint_pos = torch.zeros(2, 3)
    actions = torch.tensor([[1.0, -1.0, 0.5], [0.0, 1.0, -1.0]])
    controller.set_bounded_command(actions, joint_pos, symmetric_limits(3))
    expected_increment = actions * H22_OFFICIAL_ACTION_SCALE_RAD
    torch.testing.assert_close(controller.processed_actions, expected_increment)
    torch.testing.assert_close(controller.joint_pos_target, expected_increment)
    controller.set_bounded_command(torch.ones_like(actions), joint_pos, symmetric_limits(3))
    torch.testing.assert_close(controller.joint_pos_target, expected_increment + H22_OFFICIAL_ACTION_SCALE_RAD)

def test_per_joint_action_scales() -> None:
    cfg = H22MITControllerCfg(action_scale_rad=(0.1, 0.15, 0.2))
    controller = H22MITController(cfg, num_envs=1, num_joints=3, device='cpu')
    controller.set_bounded_command(torch.ones(1, 3), torch.zeros(1, 3), symmetric_limits(3, num_envs=1))
    torch.testing.assert_close(controller.processed_actions, torch.tensor([[0.1, 0.15, 0.2]]))

def test_zero_action_holds_previous_command() -> None:
    controller = make_controller()
    joint_pos = torch.full((2, 3), 0.2)
    controller.set_bounded_command(torch.ones(2, 3), joint_pos, symmetric_limits(3))
    previous_target = controller.joint_pos_target.clone()
    measured_after_motion = torch.full((2, 3), -0.1)
    controller.set_bounded_command(torch.zeros(2, 3), measured_after_motion, symmetric_limits(3))
    torch.testing.assert_close(controller.joint_pos_target, previous_target)

def test_first_command_composes_on_the_measured_position() -> None:
    controller = make_controller()
    actions = torch.ones(2, 3)
    joint_pos = torch.tensor([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]])
    controller.set_bounded_command(actions, joint_pos, symmetric_limits(3))
    torch.testing.assert_close(controller.joint_pos_target, joint_pos + H22_OFFICIAL_ACTION_SCALE_RAD)

def test_joint_targets_use_active_runtime_limits_without_extra_margin() -> None:
    controller = make_controller(num_envs=1, num_joints=2)
    limits = torch.tensor([[[-1.0, 1.0], [-0.5, 2.0]]])
    joint_pos = torch.tensor([[0.99, 1.99]])
    controller.set_bounded_command(torch.ones(1, 2), joint_pos, limits)
    expected_upper = limits[0, :, 1]
    torch.testing.assert_close(controller.joint_pos_target[0], expected_upper)
    torch.testing.assert_close(controller.safe_joint_pos_limits[0, :, 0], limits[0, :, 0])
    torch.testing.assert_close(controller.safe_joint_pos_limits[0, :, 1], expected_upper)

def test_compute_returns_zero_velocity_and_feedforward_effort() -> None:
    controller = make_controller()
    joint_pos = torch.zeros(2, 3)
    controller.reset(joint_pos)
    position, velocity, feedforward = controller.compute()
    torch.testing.assert_close(position, joint_pos)
    torch.testing.assert_close(velocity, torch.zeros_like(joint_pos))
    torch.testing.assert_close(feedforward, torch.zeros_like(joint_pos))

def test_compute_rejects_uninitialized_command() -> None:
    controller = make_controller()
    with pytest.raises(RuntimeError, match='uninitialized'):
        controller.compute()

def test_reset_updates_only_selected_environments() -> None:
    controller = make_controller()
    initial_pos = torch.zeros(2, 3)
    controller.set_bounded_command(torch.ones(2, 3), initial_pos, symmetric_limits(3))
    old_second_target = controller.joint_pos_target[1].clone()
    reset_pos = torch.tensor([[0.2, 0.3, 0.4], [0.5, 0.6, 0.7]])
    controller.reset(reset_pos, env_ids=[0])
    torch.testing.assert_close(controller.joint_pos_target[0], reset_pos[0])
    torch.testing.assert_close(controller.joint_pos_target[1], old_second_target)

def test_limit_scaling_rejects_range_that_does_not_contain_zero() -> None:
    controller = make_controller(num_envs=1, num_joints=1)
    with pytest.raises(ValueError, match='contains zero'):
        controller.set_bounded_command(torch.zeros(1, 1), torch.zeros(1, 1), torch.tensor([[[0.1, 1.0]]]))

@pytest.mark.parametrize('initialization', ['reset_all', 'reset_slice', 'reset_tensor', 'partial', 'command'])
def test_initialized_compute_avoids_host_scalar_reads(controller_device: str, initialization: str) -> None:
    controller = make_controller(device=controller_device)
    joint_pos = torch.full((2, 3), 0.2, device=controller_device)
    if initialization == 'reset_all':
        controller.reset(joint_pos)
    elif initialization == 'reset_slice':
        controller.reset(joint_pos, slice(None))
    elif initialization == 'reset_tensor':
        controller.reset(joint_pos, torch.arange(2, device=controller_device))
    elif initialization == 'partial':
        controller.reset(joint_pos, [0])
        controller.reset(joint_pos, [1])
    else:
        controller.set_bounded_command(torch.zeros_like(joint_pos), joint_pos, symmetric_limits(3).to(controller_device))
    with _RejectScalarReadback():
        for _ in range(12):
            position, velocity, effort = controller.compute()
    torch.testing.assert_close(position, joint_pos)
    torch.testing.assert_close(velocity, torch.zeros_like(joint_pos))
    torch.testing.assert_close(effort, torch.zeros_like(joint_pos))

def test_partial_and_empty_resets_preserve_initialization(controller_device: str) -> None:
    controller = make_controller(num_envs=3, device=controller_device)
    joint_pos = torch.arange(9, device=controller_device, dtype=torch.float32).reshape(3, 3) / 10
    empty_ids = torch.empty(0, dtype=torch.long, device=controller_device)
    for ids in ([], slice(0, 0), empty_ids):
        controller.reset(joint_pos, ids)
        assert_missing_commands(controller, [0, 1, 2])
    controller.reset(joint_pos, [1, 1])
    assert_missing_commands(controller, [0, 2])
    controller.reset(joint_pos, slice(0, 1))
    assert_missing_commands(controller, [2])
    controller.reset(joint_pos, torch.tensor([2], device=controller_device))
    torch.testing.assert_close(controller.compute()[0], joint_pos)
    controller.reset(torch.zeros_like(joint_pos), empty_ids)
    torch.testing.assert_close(controller.compute()[0], joint_pos)
    controller.reset(torch.zeros_like(joint_pos), [1])
    expected = joint_pos.clone()
    expected[1] = 0.0
    with _RejectScalarReadback():
        position, _, _ = controller.compute()
    torch.testing.assert_close(position, expected)

def test_command_after_partial_reset_uses_per_environment_reference(controller_device: str) -> None:
    controller = make_controller(device=controller_device)
    reset_pos = torch.full((2, 3), 0.2, device=controller_device)
    controller.reset(reset_pos, [0])
    measured_pos = torch.full_like(reset_pos, -0.3)
    controller.set_bounded_command(torch.ones_like(reset_pos), measured_pos, symmetric_limits(3).to(controller_device))
    expected = measured_pos.clone()
    expected[0] = reset_pos[0]
    expected += H22_OFFICIAL_ACTION_SCALE_RAD
    with _RejectScalarReadback():
        position, _, _ = controller.compute()
    torch.testing.assert_close(position, expected)

@pytest.mark.parametrize('invalid_input', ['reset', 'actions', 'limits'])
def test_invalid_inputs_do_not_initialize_commands(controller_device: str, invalid_input: str) -> None:
    if controller_device == 'cuda':
        pytest.skip('on CUDA the input checks are device assertions (manipulation/tensor_checks.require)')
    controller = make_controller(device=controller_device)
    joint_pos = torch.full((2, 3), 0.2, device=controller_device)
    controller.reset(joint_pos, [0])
    if invalid_input == 'reset':
        with pytest.raises(ValueError, match='joint_pos contains a non-finite value'):
            controller.reset(torch.full_like(joint_pos, torch.nan))
    elif invalid_input == 'actions':
        with pytest.raises(ValueError, match='actions contains a non-finite value'):
            controller.set_bounded_command(torch.full_like(joint_pos, torch.inf), joint_pos, symmetric_limits(3).to(controller_device))
    else:
        with pytest.raises(ValueError, match='lower limit must be smaller'):
            controller.set_bounded_command(torch.zeros_like(joint_pos), joint_pos, torch.zeros((2, 3, 2), device=controller_device))
    assert_missing_commands(controller, [1])
    torch.testing.assert_close(controller.joint_pos_target[0], joint_pos[0])

def test_bounded_hand_commands_skip_action_clipping_but_keep_physical_limits():
    controller = H22MITController(H22MITControllerCfg(), num_envs=1, num_joints=3, device='cpu')
    command = torch.tensor([[0.8, -0.8, 0.5]])
    joint_pos = torch.tensor([[0.99, -0.99, 0.0]])
    controller.set_bounded_command(command, joint_pos, symmetric_limits(3, num_envs=1))
    expected_increment = command * H22_OFFICIAL_ACTION_SCALE_RAD
    torch.testing.assert_close(controller.processed_actions, expected_increment, rtol=0, atol=0)
    torch.testing.assert_close(controller.joint_pos_target, (joint_pos + expected_increment).clamp(-1, 1))
    assert controller.joint_pos_target[0, 0] == 1
    assert controller.joint_pos_target[0, 1] == -1

@pytest.mark.parametrize('invalid', ['upper', 'lower', 'nonfinite'])
def test_invalid_bounded_hand_commands_preserve_previous_targets(controller_device, invalid):
    if controller_device == 'cuda':
        pytest.skip('on CUDA the command checks are device assertions (manipulation/tensor_checks.require)')
    controller = make_controller(device=controller_device)
    limits = symmetric_limits(3).to(controller_device)
    joint_pos = torch.zeros(2, 3, device=controller_device)
    controller.set_bounded_command(torch.full_like(joint_pos, 0.3), joint_pos, limits)
    previous = tuple(value.clone() for value in (controller.processed_actions, controller.joint_pos_target, controller.safe_joint_pos_limits))
    command = torch.zeros_like(joint_pos)
    command[0, 0] = {'upper': 1.01, 'lower': -1.01, 'nonfinite': float('inf')}[invalid]
    with pytest.raises(ValueError, match='Bounded hand commands|non-finite'):
        controller.set_bounded_command(command, joint_pos, limits)
    for actual, expected in zip((controller.processed_actions, controller.joint_pos_target, controller.safe_joint_pos_limits), previous, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

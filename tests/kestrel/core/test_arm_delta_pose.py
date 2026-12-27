from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def _assert_cuda_device_error(scenario, **payload):
    """Validate the production asynchronous device assertion in a disposable CUDA context."""
    child = "\nimport json, runpy, sys, torch\nnamespace = runpy.run_path(sys.argv[1])\nscenario, payload = sys.argv[2], json.loads(sys.argv[3])\ncontroller, inputs = namespace['make_case']('cuda')\nif scenario == 'dynamic':\n    controller.compute(**inputs)\n    inputs[payload['name']].flatten()[0] = payload['value']\n    controller.compute(**inputs)\nelif scenario == 'zero_quaternion':\n    inputs['ee_quat_b'][0] = torch.tensor([0., 0., 0., payload['norm']], device='cuda')\n    controller.compute(**inputs)\nelif scenario == 'limits':\n    limits = namespace['per_env_limits']('cuda', 6, -.5, .7)\n    if payload['invalid'] == 'nonfinite':\n        limits[0, 0, 0] = float('nan')\n    else:\n        limits[0, 0] = torch.tensor([.5, .1 if payload['invalid'] == 'inverted' else .51], device='cuda')\n    controller.cfg.joint_limit_margin_rad = .02\n    inputs['joint_pos_limits'] = limits\n    controller.compute(**inputs)\nelif scenario == 'ik_output':\n    controller._ik.compute = lambda *args: torch.full((4, 6), float('nan'), device='cuda')\n    inputs['joint_pos_limits'] = torch.full((4, 6, 2), float('nan'), device='cuda')\n    controller.compute(**inputs)\nelif scenario == 'command_norm':\n    command = torch.zeros(4, 6, device='cuda')\n    columns = slice(0, 2) if payload['name'] == 'translation_norm' else slice(3, 5)\n    command[0, columns] = 0.8\n    controller.set_bounded_command(command, inputs['ee_pos_b'], inputs['ee_quat_b'])\nelif scenario == 'command':\n    command = dict(actions=torch.zeros(4, 6, device='cuda'), ee_pos_b=inputs['ee_pos_b'], ee_quat_b=inputs['ee_quat_b'])\n    command[payload['name']].flatten()[0] = float('nan')\n    controller.set_bounded_command(**command)\nelse:\n    raise AssertionError(scenario)\ntorch.cuda.synchronize()\nraise SystemExit('ERROR: invalid values were accepted')\n"
    child_process = subprocess.Popen([sys.executable, '-c', child, str(Path(__file__).resolve()), scenario, json.dumps(payload)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    ledger = os.environ.get('FG_GPU_CHILD_LEDGER')
    if ledger:
        try:
            fields = Path(f'/proc/{child_process.pid}/stat').read_text().rsplit(')', 1)[1].split()
            record = {'pid': child_process.pid, 'parent': os.getpid(), 'starttime': int(fields[19])}
        except (OSError, ValueError, IndexError):
            record = None
        if record is not None:
            with Path(ledger).open('a') as stream:
                stream.write(json.dumps(record) + '\n')
    try:
        output, _ = child_process.communicate(timeout=90)
    except subprocess.TimeoutExpired:
        child_process.kill()
        child_process.communicate()
        raise
    result = subprocess.CompletedProcess(child_process.args, child_process.returncode, stdout=output)
    assert result.returncode != 0, result.stdout
    assert 'device-side assert' in result.stdout.lower(), result.stdout
    controller, inputs = make_case('cuda')
    assert torch.isfinite(controller.compute(**inputs)).all()
    torch.cuda.synchronize()
import pytest
import torch
from isaaclab.utils.math import apply_delta_pose, compute_pose_error

from manipulation.controllers.arm_delta_pose import (
    ArmDeltaPoseController,
    ArmDeltaPoseControllerCfg,
)


@pytest.fixture(params=['cpu', 'cuda'])
def device(request):
    if request.param == 'cuda' and (not torch.cuda.is_available()):
        pytest.skip('CUDA is unavailable')
    return request.param

def per_env_limits(device, num_joints=6, lower=-1000.0, upper=1000.0):
    """(4, num_joints, 2) joint limits, the layout the virtual base passes (soft limits per environment)."""
    return torch.tensor([[lower, upper]], device=device).repeat(4, num_joints, 1)

def make_case(device, *, num_joints=6, **config):
    controller = ArmDeltaPoseController(ArmDeltaPoseControllerCfg(control_dt=0.05, ik_params={'lambda_val': 0.05}, **config), num_envs=4, device=device)
    generator = torch.Generator().manual_seed(1234)
    position = torch.randn(4, 3, generator=generator).to(device)
    quaternion = torch.randn(4, 4, generator=generator).to(device)
    joint_position = torch.randn(4, num_joints, generator=generator).to(device)
    jacobian = torch.randn(4, 6, num_joints, generator=generator).to(device)
    jacobian[0, -1] = 0.0
    latent = torch.randn(4, 2, 3, generator=generator)
    actions = (latent / (1.0 + torch.linalg.vector_norm(latent, dim=-1, keepdim=True))).view(4, 6).to(device)
    controller.set_bounded_command(actions, position, quaternion)
    return (controller, dict(ee_pos_b=position, ee_quat_b=quaternion, jacobian_b=jacobian, arm_joint_pos=joint_position, joint_pos_limits=per_env_limits(device, num_joints)))

@pytest.mark.parametrize('num_joints', [6, 7])
@pytest.mark.parametrize('clamped', [False, True])
def test_compute_matches_original_dls_equation(device, num_joints, clamped):
    controller, inputs = make_case(device, num_joints=num_joints, joint_limit_margin_rad=0.02)
    quaternion = inputs['ee_quat_b']
    quaternion = quaternion / torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True)
    position_error, rotation_error = compute_pose_error(inputs['ee_pos_b'], quaternion, controller.desired_ee_pos_b, controller.desired_ee_quat_b, rot_error_type='axis_angle')
    jacobian = inputs['jacobian_b']
    transpose = jacobian.transpose(1, 2)
    error = torch.cat((position_error, rotation_error), dim=1)
    expected = inputs['arm_joint_pos'] + (transpose @ torch.inverse(jacobian @ transpose + 0.05 ** 2 * torch.eye(6, device=device)) @ error.unsqueeze(-1)).squeeze(-1)
    if clamped:
        limits = per_env_limits(device, num_joints, -0.5, 0.7)
        limits[1, :, 1] = 0.3
        inputs['joint_pos_limits'] = limits
        expected = torch.clamp(expected, min=limits[..., 0] + 0.02, max=limits[..., 1] - 0.02)
    actual = controller.compute(**inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

def test_command_scaling_and_accumulated_reference_are_preserved(device):
    """Base-frame increments compose on the measured pose after a reset, then on the held command: a zero action at a
    moved pose keeps the previous target."""
    controller, inputs = make_case(device)
    controller.reset()
    position, quaternion = (inputs['ee_pos_b'], inputs['ee_quat_b'])
    normalized = quaternion / torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True)
    actions = torch.tensor([[0.6, -0.4, 0.1, -0.6, 0.06, 0.4]], device=device).repeat(4, 1)
    translation = actions[:, :3] * controller.max_translation_step_m
    rotation = actions[:, 3:] * controller.max_rotation_step_rad
    expected_position, expected_quaternion = apply_delta_pose(position, normalized, torch.cat((translation, rotation), dim=-1))
    controller.set_bounded_command(actions, position, quaternion)
    torch.testing.assert_close(controller.desired_ee_pos_b, expected_position)
    torch.testing.assert_close(controller.desired_ee_quat_b, expected_quaternion)
    torch.testing.assert_close(controller.processed_actions, torch.cat((translation, rotation), dim=-1))
    moved_position = position + 0.2
    controller.set_bounded_command(torch.zeros_like(actions), moved_position, quaternion)
    torch.testing.assert_close(controller.desired_ee_pos_b, expected_position)
    torch.testing.assert_close(controller.desired_ee_quat_b, expected_quaternion)

def test_partial_reset_reinitializes_only_selected_command_references(device):
    controller, inputs = make_case(device)
    previous = controller.desired_ee_pos_b.clone()
    controller.reset([1, 3])
    moved_position = inputs['ee_pos_b'] + 0.2
    controller.set_bounded_command(torch.zeros(4, 6, device=device), moved_position, inputs['ee_quat_b'])
    previous[[1, 3]] = moved_position[[1, 3]]
    torch.testing.assert_close(controller.desired_ee_pos_b, previous)

def test_sync_desired_pose_rebuilds_a_restored_command_without_moving_others(device):
    """A state restore writes the command buffers; the desired pose follows them only for the restored rows."""
    controller, inputs = make_case(device)
    torch.testing.assert_close(controller.desired_ee_pos_b, controller._command_pos_b, rtol=0, atol=0)
    previous_pos, previous_quat = (controller.desired_ee_pos_b.clone(), controller.desired_ee_quat_b.clone())
    other, _ = make_case(device)
    other.set_bounded_command(torch.full((4, 6), 0.5, device=device), inputs['ee_pos_b'] + 0.3, inputs['ee_quat_b'])
    controller._command_pos_b[[0, 2]] = other._command_pos_b[[0, 2]]
    controller._command_quat_b[[0, 2]] = other._command_quat_b[[0, 2]]
    controller.sync_desired_pose(torch.tensor([0, 2], device=device))
    previous_pos[[0, 2]], previous_quat[[0, 2]] = (other.desired_ee_pos_b[[0, 2]], other.desired_ee_quat_b[[0, 2]])
    torch.testing.assert_close(controller.desired_ee_pos_b, previous_pos, rtol=0, atol=0)
    torch.testing.assert_close(controller.desired_ee_quat_b, previous_quat, rtol=0, atol=0)

@pytest.mark.parametrize('name', ['ee_pos_b', 'ee_quat_b', 'arm_joint_pos', 'jacobian_b'])
@pytest.mark.parametrize('invalid', [float('nan'), float('inf'), -float('inf')])
def test_compute_checks_each_dynamic_input_on_every_call(device, name, invalid):
    if device == 'cuda':
        _assert_cuda_device_error('dynamic', name=name, value=invalid)
        return
    controller, inputs = make_case(device)
    controller.compute(**inputs)
    saved = inputs[name].clone()
    inputs[name].flatten()[0] = invalid
    with pytest.raises(ValueError, match=f'^{name} contains a non-finite value\\.$'):
        controller.compute(**inputs)
    inputs[name].copy_(saved)
    assert torch.isfinite(controller.compute(**inputs)).all()

@pytest.mark.parametrize('norm', [0.0, 5e-09])
def test_zero_norm_quaternion_is_rejected_before_ik(device, norm, monkeypatch):
    if device == 'cuda':
        _assert_cuda_device_error('zero_quaternion', norm=norm)
        return
    controller, inputs = make_case(device)
    inputs['ee_quat_b'][0] = torch.tensor([0.0, 0.0, 0.0, norm], device=device)
    monkeypatch.setattr(controller._ik, 'compute', lambda *args: pytest.fail('IK ran before input validation'))
    with pytest.raises(ValueError, match='ee_quat_b contains a zero-norm quaternion'):
        controller.compute(**inputs)

def test_compute_preserves_error_order_with_multiple_invalid_inputs(device):
    controller, inputs = make_case(device)
    inputs['ee_pos_b'][0, 0] = float('nan')
    inputs['jacobian_b'] = inputs['jacobian_b'][:, :5]
    with pytest.raises(ValueError, match='ee_pos_b contains a non-finite value'):
        controller.compute(**inputs)
    inputs['ee_pos_b'][0, 0] = 0.0
    inputs['ee_quat_b'].zero_()
    with pytest.raises(ValueError, match='jacobian_b must have shape'):
        controller.compute(**inputs)

@pytest.mark.parametrize('name', ['ee_pos_b', 'ee_quat_b', 'arm_joint_pos', 'jacobian_b'])
@pytest.mark.parametrize('invalid_type', ['shape', 'dtype', 'integer', 'device'])
def test_compute_rejects_invalid_tensor_metadata(device, name, invalid_type):
    controller, inputs = make_case(device)
    value = inputs[name]
    if invalid_type == 'shape':
        inputs[name] = value[:2]
        error, message = (ValueError, f'{name} must have shape')
    elif invalid_type == 'dtype':
        inputs[name] = value.double()
        error, message = (TypeError, f'{name} must have dtype')
    elif invalid_type == 'integer':
        inputs[name] = value.long()
        error, message = (TypeError, f'{name} must have a floating-point dtype')
    else:
        inputs[name] = torch.empty_like(value, device='meta')
        error, message = (ValueError, f'{name} must be on')
    with pytest.raises(error, match=message):
        controller.compute(**inputs)

@pytest.mark.parametrize('bad_limits', ['nonfinite', 'inverted', 'margin', 'shape', 'dtype', 'device'])
def test_runtime_limits_remain_validated_after_success(device, bad_limits):
    if device == 'cuda' and bad_limits in ('nonfinite', 'inverted', 'margin'):
        _assert_cuda_device_error('limits', invalid=bad_limits)
        return
    controller, inputs = make_case(device, joint_limit_margin_rad=0.02)
    limits = per_env_limits(device, 6, -0.5, 0.7)
    inputs['joint_pos_limits'] = limits
    controller.compute(**inputs)
    if bad_limits == 'nonfinite':
        limits[0, 0, 0] = float('nan')
        error, message = (ValueError, 'joint_pos_limits contains a non-finite value')
    elif bad_limits in ('inverted', 'margin'):
        limits[0, 0] = torch.tensor([0.5, 0.1 if bad_limits == 'inverted' else 0.51], device=device)
        error, message = (ValueError, 'joint_limit_margin_rad leaves an empty valid interval')
    elif bad_limits == 'shape':
        limits = limits[:, :5]
        error, message = (ValueError, 'joint_pos_limits must have shape')
    elif bad_limits == 'dtype':
        limits = limits.double()
        error, message = (TypeError, 'joint_pos_limits must have dtype')
    else:
        limits = torch.empty_like(limits, device='meta')
        error, message = (ValueError, 'joint_pos_limits must be on')
    inputs['joint_pos_limits'] = limits
    with pytest.raises(error, match=message):
        controller.compute(**inputs)

@pytest.mark.parametrize('malformed_limits', [False, True])
def test_nonfinite_ik_output_is_rejected_before_limit_errors(device, malformed_limits, monkeypatch):
    if device == 'cuda' and (not malformed_limits):
        _assert_cuda_device_error('ik_output')
        return
    controller, inputs = make_case(device)
    monkeypatch.setattr(controller._ik, 'compute', lambda *args: torch.full((4, 6), float('nan'), device=device))
    inputs['joint_pos_limits'] = torch.zeros(1, device=device) if malformed_limits else torch.full((4, 6, 2), float('nan'), device=device)
    with pytest.raises(RuntimeError, match='Differential IK produced a non-finite joint-position target'):
        controller.compute(**inputs)

@pytest.mark.parametrize('name', ['actions', 'ee_pos_b', 'ee_quat_b'])
def test_invalid_commands_leave_previous_command_unchanged(device, name):
    if device == 'cuda':
        _assert_cuda_device_error('command', name=name)
        return
    controller, inputs = make_case(device)
    position, quaternion = (controller.desired_ee_pos_b.clone(), controller.desired_ee_quat_b.clone())
    command = dict(actions=torch.zeros(4, 6, device=device), ee_pos_b=inputs['ee_pos_b'], ee_quat_b=inputs['ee_quat_b'])
    command[name].flatten()[0] = float('nan')
    with pytest.raises(ValueError, match=f'{name} contains a non-finite value'):
        controller.set_bounded_command(**command)
    torch.testing.assert_close(controller.desired_ee_pos_b, position, rtol=0, atol=0)
    torch.testing.assert_close(controller.desired_ee_quat_b, quaternion, rtol=0, atol=0)

def test_validation_uses_two_host_scalar_reads_per_compute(device, monkeypatch):
    controller, inputs = make_case(device)
    monkeypatch.setattr(controller._ik, 'compute', lambda *args: inputs['arm_joint_pos'])
    inputs['joint_pos_limits'] = per_env_limits(device, 6, -1.0, 1.0)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        controller.compute(**inputs)
    scalar_reads = sum(event.count for event in profile.key_averages() if event.key == 'aten::_local_scalar_dense')
    assert scalar_reads == (0 if device == 'cuda' else 2)

def test_bounded_pose_command_preserves_vector_without_old_action_clip(device):
    controller, inputs = make_case(device)
    bounded = torch.tensor([[0.3, -0.4, 0.0, 0.0, 0.6, -0.2]], device=device).repeat(4, 1)
    controller.set_bounded_command(bounded, inputs['ee_pos_b'], inputs['ee_quat_b'])
    expected = bounded.clone()
    expected[:, :3] *= controller.max_translation_step_m
    expected[:, 3:] *= controller.max_rotation_step_rad
    torch.testing.assert_close(controller.processed_actions, expected, rtol=0, atol=0)

@pytest.mark.parametrize('invalid', ['translation_norm', 'rotation_norm', 'nonfinite'])
def test_invalid_bounded_pose_command_leaves_previous_state_unchanged(device, invalid):
    if device == 'cuda':
        # On CUDA every invalid command stops the process with a device assertion (no host read).
        _assert_cuda_device_error('command' if invalid == 'nonfinite' else 'command_norm',
                                  name='actions' if invalid == 'nonfinite' else invalid)
        return
    controller, inputs = make_case(device)
    previous = tuple(value.clone() for value in (controller.processed_actions, controller.desired_ee_pos_b, controller.desired_ee_quat_b))
    command = torch.zeros(4, 6, device=device)
    if invalid == 'translation_norm':
        command[0, :2] = 0.8
    elif invalid == 'rotation_norm':
        command[0, 3:5] = 0.8
    else:
        command[0, 0] = float('nan')
    with pytest.raises(ValueError, match='unit balls|non-finite'):
        controller.set_bounded_command(command, inputs['ee_pos_b'], inputs['ee_quat_b'])
    for actual, expected in zip((controller.processed_actions, controller.desired_ee_pos_b, controller.desired_ee_quat_b), previous, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

from __future__ import annotations

import math

import pytest
import torch

from manipulation.tasks.kestrel.core.sensing.pose_metrics import (
    normalized_target_pose_cost,
    normalized_target_pose_cost_components,
    normalized_target_pose_quality,
)


def _inputs(batch_size=1, *, dtype=torch.float64):
    quaternion = torch.zeros(batch_size, 4, dtype=dtype)
    quaternion[:, 3] = 1.0
    return {'palm_position_m': torch.zeros(batch_size, 3, dtype=dtype), 'target_palm_position_m': torch.zeros(3, dtype=dtype), 'palm_quaternion_xyzw': quaternion, 'target_palm_quaternion_xyzw': torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=dtype), 'hand_q_rad': torch.zeros(batch_size, 22, dtype=dtype), 'target_hand_q_rad': torch.zeros(22, dtype=dtype), 'position_scale_m': 0.04, 'rotation_scale_rad': math.radians(20.0), 'hand_joint_scale_rad': torch.full((22,), 0.2, dtype=dtype)}

@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_se3_quality_and_rotation_sensitivity_survive_large_hand_deviations(dtype):
    inputs = _inputs(3, dtype=dtype)
    inputs['palm_position_m'][:, 0] = 0.02
    angle = torch.full((3,), math.radians(40.0), dtype=dtype, requires_grad=True)
    inputs['palm_quaternion_xyzw'] = torch.stack((torch.sin(angle / 2.0), torch.zeros_like(angle), torch.zeros_like(angle), torch.cos(angle / 2.0)), dim=-1)
    inputs['hand_q_rad'][1, 0] = 0.4
    inputs['hand_q_rad'][2] = 0.8
    se3_cost, hand_cost = normalized_target_pose_cost_components(**inputs)
    se3_quality = 1.0 / (1.0 + se3_cost)
    rotation_gradient = torch.autograd.grad(se3_quality.sum(), angle)[0]
    torch.testing.assert_close(se3_cost, se3_cost[0].expand(3))
    torch.testing.assert_close(se3_quality, se3_quality[0].expand(3))
    torch.testing.assert_close(rotation_gradient, rotation_gradient[0].expand(3))
    assert torch.all(rotation_gradient < 0.0)
    assert hand_cost[0] == 0.0
    assert torch.all(hand_cost[1:] > hand_cost[:-1])

@pytest.mark.parametrize('hand_max_weight', [0.0, 0.25, 1.0])
def test_hand_max_weight_changes_single_finger_pressure_without_changing_se3(hand_max_weight):
    inputs = _inputs()
    inputs['palm_position_m'][0, 0] = 0.04
    inputs['hand_q_rad'][0, 7] = 0.4
    se3_cost, hand_cost = normalized_target_pose_cost_components(**inputs, hand_max_weight=hand_max_weight)
    assert se3_cost.item() == pytest.approx(math.sqrt(2.0) - 1.0)
    assert hand_cost.item() == pytest.approx((math.sqrt(5.0) - 1.0) * (1.0 / 22.0 + hand_max_weight))

def test_default_components_preserve_original_aggregate_formula_and_quality():
    inputs = _inputs(2)
    inputs['palm_position_m'][:, 0] = 0.04
    inputs['palm_quaternion_xyzw'][:] = torch.tensor([0.0, math.sin(math.radians(10.0)), 0.0, math.cos(math.radians(10.0))], dtype=torch.float64)
    inputs['hand_q_rad'][0, 3] = 0.2
    inputs['hand_q_rad'][1, :] = 0.2
    se3_cost, hand_cost = normalized_target_pose_cost_components(**inputs)
    aggregate = normalized_target_pose_cost(**inputs)
    expected = (math.sqrt(2.0) - 1.0) * torch.tensor([2.0 + 1.0 / 22.0 + 1.0, 4.0], dtype=torch.float64)
    torch.testing.assert_close(aggregate, expected)
    torch.testing.assert_close(se3_cost + hand_cost, expected)
    torch.testing.assert_close(normalized_target_pose_quality(**inputs), 1.0 / (1.0 + expected))

def test_components_accept_batched_targets_and_quaternion_sign_equivalence():
    inputs = _inputs(2)
    inputs['palm_position_m'][:, 1] = torch.tensor([0.01, -0.02])
    inputs['hand_q_rad'][:, 5] = torch.tensor([0.2, 0.4])
    expected = normalized_target_pose_cost_components(**inputs, hand_max_weight=0.25)
    for name in ('target_palm_position_m', 'target_palm_quaternion_xyzw', 'target_hand_q_rad'):
        inputs[name] = inputs[name].unsqueeze(0).expand(2, -1)
    inputs['target_palm_quaternion_xyzw'] = -inputs['target_palm_quaternion_xyzw']
    actual = normalized_target_pose_cost_components(**inputs, hand_max_weight=0.25)
    for observed, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed, reference)

@pytest.mark.parametrize('invalid_weight', [-0.1, float('nan'), float('inf'), True, '0.25'])
def test_components_reject_invalid_hand_max_weight(invalid_weight):
    with pytest.raises(ValueError, match='hand_max_weight'):
        normalized_target_pose_cost_components(**_inputs(), hand_max_weight=invalid_weight)

@pytest.mark.parametrize('metric', [normalized_target_pose_cost, normalized_target_pose_cost_components])
def test_component_refactor_preserves_quaternion_validation_controls(metric):
    inputs = _inputs()
    inputs['palm_quaternion_xyzw'][0, 3] = 1.001
    with pytest.raises(ValueError, match='unit'):
        metric(**inputs)
    relaxed = metric(**inputs, quaternion_norm_tolerance=0.002)
    unchecked = metric(**inputs, validate_quaternion_values=False)
    if isinstance(relaxed, tuple):
        for observed, reference in zip(relaxed, unchecked, strict=True):
            torch.testing.assert_close(observed, reference)
    else:
        torch.testing.assert_close(relaxed, unchecked)

@pytest.mark.parametrize('metric', [normalized_target_pose_cost, normalized_target_pose_cost_components])
def test_component_refactor_preserves_finite_hand_and_positive_scale_validation(metric):
    inputs = _inputs()
    inputs['hand_q_rad'][0, 0] = float('nan')
    with pytest.raises(ValueError, match='finite'):
        metric(**inputs)
    inputs = _inputs()
    inputs['hand_joint_scale_rad'][0] = 0.0
    with pytest.raises(ValueError, match='strictly positive'):
        metric(**inputs)

def test_episode_scales_normalize_actual_pose_errors_without_changing_hand_cost():
    inputs = _inputs(3)
    inputs['palm_position_m'][:, 0] = 0.04
    inputs['palm_quaternion_xyzw'][:, 1] = math.sin(math.radians(20.0))
    inputs['palm_quaternion_xyzw'][:, 3] = math.cos(math.radians(20.0))
    inputs['hand_q_rad'][:, 0] = 0.2
    inputs['position_scale_m'] = torch.tensor([0.04, 0.08, 0.16], dtype=torch.float64)
    inputs['rotation_scale_rad'] = torch.deg2rad(torch.tensor([20.0, 40.0, 80.0], dtype=torch.float64))
    se3_cost, hand_cost = normalized_target_pose_cost_components(**inputs)
    expected_pose_cost = torch.tensor([math.sqrt(2.0) - 1.0 + math.sqrt(5.0) - 1.0, math.sqrt(1.25) - 1.0 + math.sqrt(2.0) - 1.0, math.sqrt(1.0625) - 1.0 + math.sqrt(1.25) - 1.0], dtype=torch.float64)
    torch.testing.assert_close(se3_cost, expected_pose_cost)
    torch.testing.assert_close(hand_cost, hand_cost[0].expand(3))
    torch.testing.assert_close(normalized_target_pose_cost(**inputs), expected_pose_cost + hand_cost)
    torch.testing.assert_close(normalized_target_pose_quality(**inputs), 1.0 / (1.0 + expected_pose_cost + hand_cost))

def test_curriculum_normalization_is_continuous_and_has_no_acceptance_dead_zone():
    inputs = _inputs(5)
    fraction = torch.tensor([1.0001, 1.0, 0.9999, 0.5, 0.0], dtype=torch.float64)
    position_epsilon = torch.full((5,), 0.08, dtype=torch.float64)
    rotation_epsilon = torch.full((5,), math.radians(70.0), dtype=torch.float64)
    inputs['position_scale_m'] = position_epsilon
    inputs['rotation_scale_rad'] = rotation_epsilon
    inputs['palm_position_m'][:, 0] = fraction * position_epsilon
    angle = fraction * rotation_epsilon
    inputs['palm_quaternion_xyzw'][:, 0] = torch.sin(angle / 2.0)
    inputs['palm_quaternion_xyzw'][:, 3] = torch.cos(angle / 2.0)
    cost = normalized_target_pose_cost(**inputs)
    quality = normalized_target_pose_quality(**inputs)
    assert torch.all(cost[:-1] > 0.0)
    assert cost[-1] == 0.0
    assert torch.all(quality[1:] > quality[:-1])
    assert quality[-1] == 1.0
    assert quality[2] - quality[0] < 0.001
    assert cost[3].item() == pytest.approx(2.0 * (math.sqrt(1.25) - 1.0))

@pytest.mark.parametrize('metric', [normalized_target_pose_cost, normalized_target_pose_cost_components, normalized_target_pose_quality])
@pytest.mark.parametrize('scalar_tensor', [False, True])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_scalar_and_tensor_pose_scales_are_equivalent(metric, scalar_tensor, dtype):
    inputs = _inputs(2, dtype=dtype)
    inputs['palm_position_m'][:, 0] = 0.03
    inputs['palm_quaternion_xyzw'][:, 2] = math.sin(math.radians(15.0))
    inputs['palm_quaternion_xyzw'][:, 3] = math.cos(math.radians(15.0))
    expected = metric(**inputs)
    for key in ('position_scale_m', 'rotation_scale_rad'):
        value = torch.tensor(inputs[key], dtype=torch.float64)
        inputs[key] = value if scalar_tensor else value.expand(2)
    observed = metric(**inputs)
    if isinstance(expected, tuple):
        for actual, reference in zip(observed, expected, strict=True):
            assert actual.dtype == dtype
            torch.testing.assert_close(actual, reference)
    else:
        assert observed.dtype == dtype
        torch.testing.assert_close(observed, expected)

@pytest.mark.parametrize('scale_name', ['position_scale_m', 'rotation_scale_rad'])
@pytest.mark.parametrize('invalid', [0.0, -1.0, float('nan'), float('inf')])
def test_tensor_pose_scales_reject_nonpositive_or_nonfinite_values(scale_name, invalid):
    inputs = _inputs(2)
    inputs[scale_name] = torch.tensor([0.1, invalid], dtype=torch.float64)
    with pytest.raises(ValueError, match=scale_name):
        normalized_target_pose_cost_components(**inputs)

@pytest.mark.parametrize('scale_name', ['position_scale_m', 'rotation_scale_rad'])
@pytest.mark.parametrize('invalid', [torch.ones(1), torch.ones(3), torch.ones(2, 1), torch.tensor(1), torch.ones(2, dtype=torch.int64), torch.tensor(True)])
def test_tensor_pose_scales_always_validate_shape_and_dtype(scale_name, invalid):
    inputs = _inputs(2)
    inputs[scale_name] = invalid
    with pytest.raises(ValueError, match=scale_name):
        normalized_target_pose_cost_components(**inputs, validate_input_values=False)

@pytest.mark.parametrize('invalid', [1e-100, 1e+100])
def test_tensor_pose_scales_validate_values_after_live_dtype_conversion(invalid):
    inputs = _inputs(dtype=torch.float32)
    inputs['position_scale_m'] = torch.tensor(invalid, dtype=torch.float64)
    with pytest.raises(ValueError, match='position_scale_m'):
        normalized_target_pose_cost_components(**inputs)

def test_trusted_episode_scale_path_does_not_read_tensor_values_on_host(monkeypatch):
    inputs = _inputs(2)
    inputs['palm_position_m'][:, 0] = 0.03
    inputs['position_scale_m'] = torch.tensor([0.04, 0.08], dtype=torch.float64)
    inputs['rotation_scale_rad'] = torch.tensor([0.2, 0.4], dtype=torch.float64)
    expected = normalized_target_pose_cost_components(**inputs)

    def unexpected_scalar_read(*args, **kwargs):
        raise AssertionError('Trusted physics metrics must not synchronize tensor values.')
    with monkeypatch.context() as context:
        context.setattr(torch.Tensor, 'item', unexpected_scalar_read)
        context.setattr(torch.Tensor, '__bool__', unexpected_scalar_read)
        actual = normalized_target_pose_cost_components(**inputs, validate_input_values=False, validate_quaternion_values=False)
    for observed, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed, reference)

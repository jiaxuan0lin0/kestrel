"""The six-point palm metric (palm_points.py; plan C section 6, Euclidean this batch): m6 = max_i |R p_i + t - (R* p_i +
t*)| over the wrist origin and the five palm-fixed finger joint origins, against a float64 evaluation of the formula -
the identity pose, a pure translation (every point moves with the wrist), a rotation about the wrist (the index MCP's
lever arm), random poses, NaN propagation, the buffers it writes. The Warp kernel runs on the CPU device here (on CUDA the
same kernel through the cached launch)."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from manipulation.tasks.kestrel.task.course.palm_points import (
    PALM_POINT_NAMES, PALM_POINTS_M, PALM_POINTS_VALUES, PalmPointError, validated_palm_points)

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(),
                                                                reason="The cached launch needs a GPU."))]


def _matrix(q):
    """Rotation matrices (..., 3, 3) of xyzw quaternions (float64, normalized)."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack((np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)), -1),
                     np.stack((2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)), -1),
                     np.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1)), -2)


def _reference(position, quaternion, target_position, target_quaternion):
    """m6 in float64: the wrist origin and the five points placed by each pose."""
    points = np.concatenate((np.zeros((1, 3)), np.asarray(PALM_POINTS_M, dtype=np.float64)))
    placed = np.einsum("nij,kj->nki", _matrix(quaternion), points) + position[:, None]
    target = np.einsum("nij,kj->nki", _matrix(target_quaternion), points) + target_position[:, None]
    return np.linalg.norm(placed - target, axis=-1).max(-1)


def _call(metric, position, quaternion, target_position, target_quaternion, device):
    values = (torch.as_tensor(value, dtype=torch.float32, device=device)
              for value in (position, quaternion, target_position, target_quaternion))
    return metric(*values).cpu().double().numpy()


def test_the_points_are_the_urdf_joint_origins_and_the_values_are_validated():
    assert PALM_POINT_NAMES == ("wrist", "thumb_cmc", "index_mcp", "middle_mcp", "ring_mcp", "pinky_cmc")
    # logs/analysis/fr3_ladder_20261125/plan_c/palm6_points.txt [mm]: the index MCP is the farthest, 100.58 mm.
    assert np.allclose(np.asarray(PALM_POINTS_M) * 1000.0, [[10.0, 26.0, 21.4], [1.0, 30.3, 95.9], [0.0, 10.0, 98.9],
                                                            [1.5, -10.3, 92.9], [11.36, -26.3, 86.9]])
    assert np.linalg.norm(PALM_POINTS_M, axis=1).argmax() == 1
    assert np.linalg.norm(PALM_POINTS_M[1]) * 1000.0 == pytest.approx(100.58, abs=0.01)
    assert PALM_POINTS_VALUES == ("wrist", "six") and validated_palm_points("six") == "six"
    with pytest.raises(ValueError, match="palm_points"):
        validated_palm_points("five")


@pytest.mark.parametrize("device", DEVICES)
def test_identity_translation_and_rotation_about_the_wrist(device):
    metric = PalmPointError(device)
    n = 5
    identity = np.tile([0.0, 0.0, 0.0, 1.0], (n, 1))
    rng = np.random.default_rng(0)
    target_position = rng.uniform(-0.1, 0.1, (n, 3))
    target_quaternion = rng.normal(size=(n, 4))
    target_quaternion /= np.linalg.norm(target_quaternion, axis=1, keepdims=True)
    # The identity pose (the palm at its reference): 0.
    assert _call(metric, target_position, target_quaternion, target_position, target_quaternion, device).max() == 0.0
    # A pure translation moves every point by it: m6 = the wrist's distance.
    shift = rng.uniform(-0.05, 0.05, (n, 3))
    got = _call(metric, target_position + shift, target_quaternion, target_position, target_quaternion, device)
    np.testing.assert_allclose(got, np.linalg.norm(shift, axis=1), rtol=0, atol=2e-7)
    # A rotation about the wrist by theta about the palm's x axis: the point farthest from that axis moves most - the
    # index MCP, |p_yz| = 100.57 mm - by 2 |p_yz| sin(theta / 2).
    theta = np.array([0.01, 0.1, 0.5, 1.0, math.pi])
    turn = np.stack((np.sin(theta / 2), np.zeros(n), np.zeros(n), np.cos(theta / 2)), -1)
    got = _call(metric, np.zeros((n, 3)), turn, np.zeros((n, 3)), identity, device)
    lever = np.linalg.norm(np.asarray(PALM_POINTS_M)[:, 1:], axis=1)
    assert lever.argmax() == 1
    np.testing.assert_allclose(got, 2 * lever.max() * np.sin(theta / 2), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("device", DEVICES)
def test_random_poses_match_the_float64_formula_and_m6_bounds_the_wrist(device):
    metric = PalmPointError(device)
    n = 4099
    rng = np.random.default_rng(1)
    position, target_position = rng.uniform(-0.2, 0.2, (n, 3)), rng.uniform(-0.2, 0.2, (n, 3))
    quaternion, target_quaternion = rng.normal(size=(n, 4)), rng.normal(size=(n, 4))
    near = rng.random(n) < 0.5                                  # half of them a few mm / degrees off their target
    position[near] = target_position[near] + rng.normal(0.0, 0.005, (int(near.sum()), 3))
    quaternion[near] = target_quaternion[near] + rng.normal(0.0, 0.02, (int(near.sum()), 4))
    quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True)
    target_quaternion /= np.linalg.norm(target_quaternion, axis=1, keepdims=True)
    # The float32 inputs the kernel reads, in float64 for the reference.
    inputs = [value.astype(np.float32).astype(np.float64)
              for value in (position, quaternion, target_position, target_quaternion)]
    got = _call(metric, *inputs, device)
    expected = _reference(*inputs)
    np.testing.assert_allclose(got, expected, rtol=2e-6, atol=2e-7)
    wrist = np.linalg.norm(inputs[0] - inputs[2], axis=1)
    assert (got >= wrist * (1 - 1e-6)).all() and (got > wrist + 1e-4).mean() > 0.7


@pytest.mark.parametrize("device", DEVICES)
def test_nan_propagates_and_the_buffers(device):
    metric = PalmPointError(device)
    position = np.zeros((3, 3))
    position[1, 0] = math.nan
    quaternion = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
    quaternion[2, 3] = math.nan
    got = _call(metric, position, quaternion, np.zeros((3, 3)), np.tile([0.0, 0.0, 0.0, 1.0], (3, 1)), device)
    assert got[0] == 0.0 and np.isnan(got[1]) and np.isnan(got[2])
    # An empty batch, a float32 output buffer written in place and a float64 one (the task state's dtype) by copy.
    empty = torch.zeros(0, 3, device=device)
    assert metric(empty, torch.zeros(0, 4, device=device), empty, torch.zeros(0, 4, device=device)).shape == (0,)
    args = [torch.as_tensor(value, dtype=torch.float32, device=device)
            for value in (np.full((2, 3), 0.01), np.tile([0.0, 0.0, 0.0, 1.0], (2, 1)), np.zeros((2, 3)),
                          np.tile([0.0, 0.0, 0.0, 1.0], (2, 1)))]
    out32 = torch.empty(2, dtype=torch.float32, device=device)
    assert metric(*args, out=out32) is out32
    out64 = torch.empty(2, dtype=torch.float64, device=device)
    assert metric(*args, out=out64) is out64
    np.testing.assert_allclose(out64.cpu().numpy(), math.sqrt(3) * 0.01, rtol=1e-6)
    assert torch.equal(out64.float(), out32)

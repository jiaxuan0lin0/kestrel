"""The fused reference pose metrics (core/sensing/reference_pose_kernel.py) against the tracker's torch steps
(TaskStateTracker._reference_pose_metrics): random object and palm poses around the final target across the proximity
blend's range, hand joints inside and beyond their tolerance band (a few non-finite), and the pose gate."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.core.constants import (
    HAND_REFERENCE_ACTIVATION_FULL_M,
    HAND_REFERENCE_ACTIVATION_START_M,
    HAND_REFERENCE_TOLERANCE_RAD,
    POSITION_APPROACH_STD_M,
)
from manipulation.tasks.kestrel.core.task_state.tracker import TaskStateTracker
from tests.kestrel.fakes import TensorProperty

N, J, ARTICULATION, BODIES, PALM = 512, 22, 29, 4, 2
EXACT = ("lift_pose_quality", "pose_reference_cost", "pose_within_tolerance")
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _unit(generator, n, device):
    return torch.nn.functional.normalize(torch.randn(n, 4, generator=generator, device=device), dim=-1)


def _tracker(device, generator, fused):
    t = object.__new__(TaskStateTracker)
    t.cfg = SimpleNamespace(hand_activation_start_m=HAND_REFERENCE_ACTIVATION_START_M,
                            hand_activation_full_m=HAND_REFERENCE_ACTIVATION_FULL_M,
                            position_approach_std_m=POSITION_APPROACH_STD_M)
    t._hand_joint_ids = list(range(ARTICULATION - J, ARTICULATION))
    t._goal_palm_body_id = PALM
    t._hand_reference_tolerance = torch.tensor(HAND_REFERENCE_TOLERANCE_RAD, dtype=torch.float32, device=device)
    t._target_hand_q = torch.zeros(N, J, device=device)
    t._final_target_palm_position_object = torch.zeros(N, 3, device=device)
    t._final_target_palm_quaternion_object = torch.zeros(N, 4, device=device)
    t._asset = SimpleNamespace(data=SimpleNamespace(root_link_pose_w=TensorProperty(torch.zeros(N, 7, device=device))))
    t._robot = SimpleNamespace(data=SimpleNamespace(
        body_link_pose_w=TensorProperty(torch.zeros(N, BODIES, 7, device=device)),
        joint_pos=TensorProperty(torch.zeros(N, ARTICULATION, device=device))))
    t.lifecycle = SimpleNamespace(pose_gate_latched=torch.zeros(N, dtype=torch.bool, device=device))
    if not fused:
        t._fixed_reference_pose_kernel = SimpleNamespace(applies=lambda: False)
    return t


def _draw(trackers, device, generator):
    """One tick's poses and joints, written into every tracker."""
    object_pose = torch.cat((torch.randn(N, 3, generator=generator, device=device) * 0.3,
                             _unit(generator, N, device)), dim=-1)
    target_position = torch.randn(N, 3, generator=generator, device=device) * 0.1
    target_quaternion = _unit(generator, N, device)
    # The palm in the object frame: the target displaced by 0..0.3 m (the blend's range and beyond), any orientation.
    offset = torch.nn.functional.normalize(torch.randn(N, 3, generator=generator, device=device), dim=-1)
    offset = offset * 0.3 * torch.rand(N, 1, generator=generator, device=device)
    palm_object = target_position + offset
    from isaaclab.utils.math import combine_frame_transforms

    palm_world, palm_quaternion = combine_frame_transforms(object_pose[:, :3], object_pose[:, 3:], palm_object,
                                                           _unit(generator, N, device))
    body_pose = torch.randn(N, BODIES, 7, generator=generator, device=device)
    body_pose[:, PALM] = torch.cat((palm_world, palm_quaternion), dim=-1)
    target_hand_q = torch.rand(N, J, generator=generator, device=device)
    tolerance = torch.tensor(HAND_REFERENCE_TOLERANCE_RAD, dtype=torch.float32, device=device)
    scale = torch.tensor([0.0, 0.5, 1.5, 4.0], device=device)[torch.randint(0, 4, (N, 1), generator=generator,
                                                                            device=device)]
    hand_q = target_hand_q + scale * tolerance * (2.0 * torch.rand(N, J, generator=generator, device=device) - 1.0)
    hand_q[torch.rand(N, J, generator=generator, device=device) < 0.002] = math.nan
    joint_pos = torch.randn(N, ARTICULATION, generator=generator, device=device)
    joint_pos[:, ARTICULATION - J:] = hand_q
    gate = torch.rand(N, generator=generator, device=device) < 0.3
    for t in trackers:
        t._asset.data.root_link_pose_w.torch.copy_(object_pose)
        t._robot.data.body_link_pose_w.torch.copy_(body_pose)
        t._robot.data.joint_pos.torch.copy_(joint_pos)
        t._final_target_palm_position_object.copy_(target_position)
        t._final_target_palm_quaternion_object.copy_(target_quaternion)
        t._target_hand_q.copy_(target_hand_q)
        t.lifecycle.pose_gate_latched.copy_(gate)


@pytest.mark.parametrize("device", DEVICES)
def test_the_fused_reference_pose_metrics_equal_the_torch_steps(device):
    generator = torch.Generator(device=device).manual_seed(3)
    reference, fused = _tracker(device, generator, False), _tracker(device, generator, True)
    # Isaac Lab's quaternion helpers are TorchScript functions: warm their profiling executor up first.
    for _ in range(3):
        _draw((reference,), device, generator)
        TaskStateTracker._reference_pose_metrics(reference)
    for tick in range(4):
        _draw((reference, fused), device, generator)
        expected = TaskStateTracker._reference_pose_metrics(reference)
        actual = TaskStateTracker._reference_pose_metrics(fused)
        assert fused._fixed_reference_pose_kernel.applies()
        for name, a, b in zip(expected._fields, actual, expected, strict=True):
            if b.dtype == torch.bool or (name in EXACT and device == "cuda"):
                # Bit for bit (the reductions follow ATen's CUDA lane order; the CPU reductions have their own).
                bits = (a.view(torch.int32), b.view(torch.int32)) if b.is_floating_point() else (a, b)
                assert torch.equal(*bits), (tick, name)
            else:
                # Within float32 rounding: the palm-in-object pose behind them comes from Isaac Lab's TorchScript
                # quaternion helpers, which the executor fuses with its own rounding once warm (the kernel: plain
                # float32 operations); on the CPU also the reductions (their own order).
                torch.testing.assert_close(a, b, rtol=1.0e-5, atol=1.0e-6, equal_nan=True,
                                           msg=lambda m: f"tick {tick} {name}: {m}")
        # Every branch is reached: inside and beyond the blend, inside and beyond the band, the gate.
        blend_part = expected.contact_pose_quality / expected.lift_pose_quality.clamp(0.0, 1.0)
        finite = torch.isfinite(blend_part)
        assert bool((blend_part[finite] > 0.999).any()) and bool((blend_part[finite] < 0.001).any())
        assert bool(expected.pose_within_tolerance.any()) and not bool(expected.pose_within_tolerance.all())

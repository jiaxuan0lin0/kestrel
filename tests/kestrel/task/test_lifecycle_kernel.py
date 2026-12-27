"""The fused Kestrel lifecycle update equals its Python steps bit for bit."""
from __future__ import annotations

import math

import pytest
import torch

from manipulation.tasks.kestrel.core.kernels.warp_math import reciprocal_f32

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="The fused kernels run on CUDA.")


def _lifecycle(num_envs, device):
    from manipulation.tasks.kestrel.task.state.lifecycle import KestrelLifecycle

    return KestrelLifecycle(
        num_envs=num_envs, device=device, grasp_confirm_steps=3, touch_ready_steps=2, grasp_stable_steps=4,
        drop_grace_steps=2, pose_gate_release_steps=2, physics_dt=1.0 / 240.0, success_hold_steps=5,
        prelift_hold_steps=3, target_contact_cost_rate=0.03, target_pose_cost_rate=0.1, hand_band_cost_rate=0.05,
        post_lift_clearance_cost_rate=1.0,
    )


def _bits(tensor):
    if tensor.dtype == torch.bool:
        return tensor
    return tensor.view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[tensor.element_size()])


def _state(lifecycle):
    return {name: value for name, value in vars(lifecycle).items() if isinstance(value, torch.Tensor)}


def _special(values, generator):
    """Plant NaN, infinities, signed zeros and the interval ends in a quality / cost / error tensor."""
    count = values.shape[0]
    rows = torch.randint(0, count, (6, max(1, count // 64)), generator=generator, device=values.device)
    for row, special in zip(rows, (math.nan, math.inf, -math.inf, -0.0, 0.0, 1.0)):
        values[row] = special
    return values


@cuda
def test_the_reciprocals_of_the_step_counts_follow_pytorch():
    x = torch.arange(0, 4096, device="cuda").float()
    for steps in (2, 3, 4, 5, 6, 12, 24, 36, 48, 72, 120, 240):
        assert torch.equal(x / float(steps), x * reciprocal_f32(float(steps)))


@cuda
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_fused_kestrel_update_is_bit_exact(seed):
    from manipulation.tasks.kestrel.task.state.lifecycle_kernel import (
        KESTREL_LIFECYCLE_STATE,
    )

    device, n = "cuda", 4096
    generator = torch.Generator(device=device).manual_seed(seed)
    uniform = lambda *shape: torch.rand(*shape, generator=generator, device=device)
    reference, fused = _lifecycle(n, device), _lifecycle(n, device)
    assert fused.enable_kernel() and reference._kernel is None
    grip_rate = uniform(n)
    seen = {name: False for name in ("grasp_established", "grasp_stable_latched",
                                     "physical_grasp_stable_latched", "contact_ready_latched")}
    for tick in range(90):
        if tick % 30 == 0:
            # A new per-environment threshold tensor: 5 or 8 ticks.
            threshold = torch.where(uniform(n) < 0.5, 8, 5).to(torch.long)
            reference.success_hold_steps_by_env = threshold
            fused.success_hold_steps_by_env = threshold.clone()
        possession = uniform(n) < grip_rate
        floats = [_special(1.4 * uniform(n) - 0.2, generator) for _ in range(13)]
        fingers = uniform(n, 5) < grip_rate[:, None]
        thumb, other = fingers[:, 0], fingers[:, 1:].any(dim=1)
        assert not thumb.is_contiguous()
        flags = [uniform(n) < rate for rate in (0.6, 0.5, 0.995, 0.7, 0.8, 0.5, 0.3, 0.6)]
        far, within, rare, pose_eligible, height_ready, contact_required, success_possession, prelift = flags
        halted = ~rare
        if tick in (40, 75):
            reset = torch.arange(tick % 5, n, 9, device=device)
            reference.reset(reset)
            fused.reset(reset.to(torch.int32))
        for lifecycle in (reference, fused):
            lifecycle.update(
                establishing_grasp=possession, retaining_object=possession, pose_within_tolerance=within,
                halted=halted, thumb_touching=thumb, other_finger_touching=other, far_from_reference=far,
                contact_pose_quality=floats[0], lift_pose_quality=floats[1], terminal_pose_quality=floats[1],
                lift_progress_quality=floats[2], position_approach_quality=floats[3],
                pose_approach_quality=floats[4], pose_reference_cost=floats[5], target_quality=floats[6],
                target_cost=floats[7], hand_quality=floats[8], hand_cost=1.0 - floats[8],
                post_lift_clearance_cost=floats[9], target_pose_eligible=pose_eligible,
                target_height_ready=height_ready, prelift_ready=prelift, object_table_cost_rate=floats[10],
                contact_required=contact_required, success_possession=success_possession,
            )
        a, b = _state(reference), _state(fused)
        assert a.keys() == b.keys()
        for name in a:
            assert a[name].dtype == b[name].dtype and torch.equal(_bits(a[name]), _bits(b[name])), (tick, name)
        for name in seen:
            seen[name] |= bool(getattr(reference, name).any())
    assert all(seen.values()), seen
    assert set(KESTREL_LIFECYCLE_STATE) <= set(_state(fused))


@cuda
def test_inputs_the_kernel_does_not_read_take_the_python_steps():
    fused = _lifecycle(8, "cuda")
    assert fused.enable_kernel()
    applies = fused._kernel.applies
    b = lambda value: torch.full((8,), value, device="cuda")
    inputs = dict(
        establishing_grasp=b(True), pose_within_tolerance=b(True), halted=b(False), thumb_touching=b(True),
        other_finger_touching=b(False), far_from_reference=b(False), contact_pose_quality=b(0.5),
        lift_pose_quality=b(0.5), terminal_pose_quality=None, lift_progress_quality=b(0.5),
        position_approach_quality=b(0.5), pose_approach_quality=b(0.5), pose_reference_cost=b(0.5),
        target_quality=b(0.5), target_cost=b(0.5), hand_quality=b(0.5), hand_cost=b(0.5),
        post_lift_clearance_cost=b(0.5), target_pose_eligible=b(True), target_height_ready=b(True), prelift_ready=None,
        object_table_cost_rate=b(0.0), contact_required=b(False), success_possession=b(True))
    inputs["retaining_object"] = inputs["establishing_grasp"]
    assert not applies(inputs)  # no per-environment threshold before the first reset binds it
    fused.success_hold_steps_by_env = torch.full((8,), 5, dtype=torch.long, device="cuda")
    assert applies(inputs)
    for name, value in (("retaining_object", b(True)), ("success_possession", None),
                        ("contact_pose_quality", b(0.5).double()), ("target_height_ready", torch.zeros(7, dtype=torch.bool, device="cuda")),
                        ("prelift_ready", b(0.5))):
        assert not applies({**inputs, name: value}), name

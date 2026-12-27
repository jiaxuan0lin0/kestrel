from __future__ import annotations
import math
import pytest
import torch
from manipulation.tasks.kestrel.core.kernels.warp_math import f32
from manipulation.tasks.kestrel.core.kernels.warp_math import reciprocal_f32

cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="The fused kernels run on CUDA."
)


def test_scalar_conversions_follow_pytorch():
    assert f32(0.1) == float(torch.tensor(0.1, dtype=torch.float32))
    if torch.cuda.is_available():
        x = torch.tensor([0.3, 1.7, -2.5, 0.001], device="cuda")
        assert torch.equal(x / 0.03, x * reciprocal_f32(0.03))


def _contact_progress(num_envs, device):
    from manipulation.tasks.kestrel.core.task_state.lifecycle import (
        TouchLifecycle,
    )

    return TouchLifecycle(
        num_envs=num_envs,
        device=device,
        grasp_confirm_steps=3,
        touch_ready_steps=2,
        grasp_stable_steps=4,
        pose_gate_release_steps=2,
        physics_dt=1.0 / 240.0,
    )


@cuda
@pytest.mark.parametrize("seed", [0, 1])
def test_the_fused_contact_progress_update_is_bit_exact(seed):
    from manipulation.tasks.kestrel.core.task_state.lifecycle_kernel import (
        TOUCH_LIFECYCLE_STATE,
    )

    device, n = ("cuda", 2048)
    generator = torch.Generator(device=device).manual_seed(seed)
    uniform = lambda *shape: torch.rand(*shape, generator=generator, device=device)
    reference, fused = (_contact_progress(n, device), _contact_progress(n, device))
    assert fused.enable_kernel() and getattr(reference, "_kernel", None) is None
    grip_rate = uniform(n)
    for tick in range(60):
        possession = uniform(n) < grip_rate
        qualities = [1.4 * uniform(n) - 0.2 for _ in range(7)]
        for quality in qualities:
            quality[:3] = torch.tensor([math.nan, math.inf, -math.inf], device=device)
        fingers = uniform(n, 5) < grip_rate[:, None]
        thumb, other = (fingers[:, 0], fingers[:, 1:].any(dim=1))
        assert not thumb.is_contiguous()
        far, within = (uniform(n) > 0.6, uniform(n) > 0.5)
        halted = uniform(n) > 0.995
        if tick == 30:
            reset = torch.arange(0, n, 7, device=device)
            reference.reset(reset)
            fused.reset(reset)
        for progress in (reference, fused):
            progress.update(
                establishing_grasp=possession,
                retaining_object=possession,
                pose_within_tolerance=within,
                halted=halted,
                thumb_touching=thumb,
                other_finger_touching=other,
                far_from_reference=far,
                contact_pose_quality=qualities[0],
                lift_pose_quality=qualities[1],
                terminal_pose_quality=qualities[2],
                lift_progress_quality=qualities[3],
                position_approach_quality=qualities[4],
                pose_approach_quality=qualities[5],
                pose_reference_cost=qualities[6],
            )
        for name in TOUCH_LIFECYCLE_STATE:
            a, b = (getattr(reference, name), getattr(fused, name))
            assert torch.equal(a, b), (tick, name)
    assert (
        reference.grasp_established.any()
        and reference.physical_grasp_stable_latched.any()
    )
    assert reference.grasp_stable_latched.any() and (reference.phase == 2).any()

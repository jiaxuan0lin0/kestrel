"""The lift's PLAN_D / lift-v2 parts (task/course/lift.py) on the torch path, CPU and CUDA: the object's height
target (the base + H from the start; the rise T - z_obj recorded at B10's confirmation from the true height, C's until
12-02) and its error, the critic's nine lift columns, the reset's fills, and no host synchronization on the per-tick
and per-step paths (the fused tick and the ladder's lift count and payment on CUDA). Until 11-28 also the load record after C and the actor's command anchored
on its noisy height."""
from __future__ import annotations

import math

import pytest
import torch

from manipulation.tasks.kestrel.task.course.ladder import LadderState, ladder_layout
from manipulation.tasks.kestrel.task.course.lift import CRITIC_COLUMNS, LiftState
from manipulation.tasks.kestrel.task.state.task_state import (KestrelTaskStateCfg,
                                                               course_tolerance_bounds)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
DT, HOLD, CARRY, CONTROL = 1.0 / 240.0, 48, 12, 4


def _state(device, n=1, active=True):
    state = LiftState(n, device, DT, hold_steps=HOLD, carry_ticks=CARRY, control_ticks=CONTROL)
    state.active.fill_(active)
    state.step_rise.fill_(0.05)
    return state


@pytest.mark.parametrize("device", DEVICES)
def test_the_height_target_is_the_base_plus_h_and_b10s_confirmation_records_its_rise_from_the_true_height(device):
    """The user 11-30: T = the episode's robot base height + H from the start, fixed for the episode; B10's
    confirmation (start_lift; the first C until 12-02) records only the rise T - z_obj there (the height record's
    normaliser) from the true height, kept for the episode; the reset clears it."""
    n = 4
    state = _state(device, n, active=False)
    ids = torch.tensor([0, 1, 2, 3], device=device)
    state.step_rise.copy_(torch.tensor([0.22, 0.25, 0.28, 0.31], device=device))
    base = torch.tensor([0.60, 0.61, 0.59, 0.60], device=device)
    state.bind_targets(ids, base)
    expected = base + state.step_rise
    assert torch.equal(state.height_target, expected) and not state.c_rise.any()
    flags = torch.ones(n, dtype=torch.bool, device=device)
    quat = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device).expand(n, 4)

    def boundary(height):
        state.update(final_grasp_held=flags, window_grasp_held=flags,
                     window_height_band=torch.full((n,), 0.05, device=device), hand_off_table=flags,
                     possession=flags, running=flags, base_height=torch.full((n,), 0.1, device=device),
                     object_height=height, base_quat=quat,
                     object_table_contact=~flags, table_force_n=torch.zeros(n, device=device),
                     weight_n=torch.ones(n, device=device), hand_object_force_n=torch.ones(n, device=device),
                     arm_object_force_n=torch.zeros(n, device=device))

    # B10 confirmed for environments 0, 1, 3 with the object where the hand has it now; 2 stays below the lift rows.
    height = torch.tensor([0.85, 0.80, 0.90, 0.95], device=device)
    boundary(height)
    started = torch.tensor([True, True, False, True], device=device)
    state.active.copy_(started)
    state.start_lift(started, height, quat)
    assert torch.equal(state.height_target, expected)
    rise = torch.where(started, expected - height, torch.zeros_like(height))
    assert torch.equal(state.c_rise, rise)
    assert torch.equal(state.height_error, (expected - height).abs())
    # Later ticks move nothing of the start.
    boundary(height - 0.04)
    assert torch.equal(state.height_target, expected) and torch.equal(state.c_rise, rise)
    # The reset keeps the start's tensors (start_ladder wrote them before it) and drops the rise.
    state.reset(ids[:2])
    assert torch.equal(state.height_target, expected)
    assert state.c_rise.tolist()[:2] == [0.0, 0.0] and state.c_rise[3].item() == pytest.approx(rise[3].item())


@pytest.mark.parametrize("device", DEVICES)
def test_the_critic_reads_nine_finite_lift_columns(device):
    """The user 12-11: the current ordinary lift row's count and row 12's over 12 in their own columns (0 elsewhere),
    the slip over 3 cm and the remaining height over 30 cm, neither cut (user 12-25); every column finite."""
    n = 257
    generator = torch.Generator(device=device).manual_seed(3)
    state = _state(device, n)
    for name, value in vars(state).items():
        if isinstance(value, torch.Tensor):
            if value.dtype == torch.bool:
                value.copy_(torch.rand(value.shape, generator=generator, device=device) < 0.5)
            elif value.dtype == torch.int64:
                value.copy_(torch.randint(0, 60, value.shape, generator=generator, device=device))
            else:
                value.copy_(torch.rand(value.shape, generator=generator, device=device) * 0.3)
    height = torch.rand(n, generator=generator, device=device) * 3.0 - 1.0
    height[:6] = torch.tensor([math.nan, math.inf, -math.inf, 0.0, -0.0, 50.0])
    slip = torch.rand(n, generator=generator, device=device) * 0.1
    slip[:2] = torch.tensor([math.nan, math.inf])
    count = torch.randint(0, 13, (n,), generator=generator, device=device)
    observation = state.observation(height, slip, count)
    assert observation.shape == (n, len(CRITIC_COLUMNS)) == (n, 8) and bool(observation.isfinite().all())
    assert CRITIC_COLUMNS == ("episode_rise_over_full", "object_remaining_over_full", "carried_weight_share",
                              "object_off_table", "lift_row_count_fraction", "strict_row_count_fraction",
                              "slip_over_scale", "lifted")
    fraction = count.float() / 12.0
    ordinary = observation[:, CRITIC_COLUMNS.index("lift_row_count_fraction")]
    strict = observation[:, CRITIC_COLUMNS.index("strict_row_count_fraction")]
    assert torch.equal(ordinary, torch.where(state.active & ~state.strict, fraction, torch.zeros_like(fraction)))
    assert torch.equal(strict, torch.where(state.strict, fraction, torch.zeros_like(fraction)))
    remaining = observation[:, CRITIC_COLUMNS.index("object_remaining_over_full")]
    assert remaining[:3].tolist() == [0.0, 0.0, 0.0]
    torch.testing.assert_close(remaining[3:], (state.height_target - height)[3:] / 0.30, rtol=1e-6, atol=1e-6)
    assert remaining[5].item() < -100.0 and bool((remaining > 2.0).any())
    slip_column = observation[:, CRITIC_COLUMNS.index("slip_over_scale")]
    assert slip_column[:2].tolist() == [0.0, 0.0] and bool((slip_column > 2.0).any())
    assert torch.equal(slip_column[2:], slip[2:] / 0.03)


@cuda
def test_the_fused_tick_and_the_control_step_work_never_synchronize_the_host():
    """The fused lift tick (two launches and the torch reductions), the slip, the critic's context with the ladder's
    lift count, the ladder's hold payment and the command's launch run without a host synchronization (AGENTS.md)."""
    from manipulation.tasks.kestrel.task.course.lift_kernel import LiftCommandKernel
    from tests.kestrel.task import test_lift_tick_kernel as fused

    device, n = "cuda", 512
    generator = torch.Generator(device=device).manual_seed(7)
    t = fused._tracker(n, device, True, torch.Generator(device=device).manual_seed(8))
    steady = torch.full((n,), 0.004, device=device)
    anchor = torch.rand(n, 3, generator=generator, device=device)
    inputs = [fused._inputs(n, device, generator, tick, anchor, steady) for tick in range(8)]
    fused._apply(t, inputs[0])
    t._update_lift(inputs[0]["possession"].clone())         # the first launch packs its arguments
    assert t._fixed_lift_tick_kernel is not None
    lift = t.lift
    command = LiftCommandKernel(device, n)
    measured = torch.rand(n, generator=generator, device=device)
    palm = torch.rand(n, 3, generator=generator, device=device)
    failed = torch.rand(n, generator=generator, device=device) < 0.1
    layout = ladder_layout("T", course_tolerance_bounds(KestrelTaskStateCfg()))
    state = LadderState(n, device, 12, layout)
    state.h.copy_(torch.randint(layout.lift_row - 1, layout.K + 1, (n,), generator=generator, device=device))
    command(lift.height_target, measured)
    t.lift_object_height_m
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        for step, x in enumerate(inputs[1:]):
            fused._apply(t, x)
            t._update_lift(x["possession"])
            if x["boundary"]:
                state.pay_holds(failed)
                lift.observation(t.lift_object_height_m, lift.slip(palm), state.lift_count())
                command(lift.height_target, measured)
    finally:
        torch.cuda.set_sync_debug_mode(previous)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The host-sync check needs CUDA.")
def test_an_episode_start_writes_the_lift_state_without_a_host_sync():
    """The reset path's lift writes (draw_rise, bind_targets) on an index tensor take no host sync (the
    8192-env profile of 11-26 found a scalar index assignment there, one sync per reset step)."""
    state = LiftState(8, "cuda", 1.0 / 240.0, hold_steps=48, carry_ticks=12, control_ticks=4)
    ids = torch.tensor([1, 3, 6], device="cuda")
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        state.draw_rise(ids)
        state.bind_targets(ids, torch.full((3,), 0.8, device="cuda"))
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    assert bool(((state.step_rise[ids] >= 0.20) & (state.step_rise[ids] <= 0.35)).all())

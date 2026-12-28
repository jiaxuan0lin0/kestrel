"""The lift's PLAN_D / lift-v2 parts (task/course/lift.py) on the torch path, CPU and CUDA: the object's errors from its
goal recorded at B10's confirmation, a second start of the goal's records, the critic's lift columns, the reset's fills, and no
host synchronization on the per-tick, per-step and start paths (the fused tick, the ladder's lift count and payment, the goal's
launches on CUDA)."""
from __future__ import annotations

import math

import pytest
import torch

from manipulation.tasks.kestrel.task.course.ladder import LadderState, ladder_layout
from manipulation.tasks.kestrel.task.course.lift import CRITIC_COLUMNS, LiftState
from manipulation.tasks.kestrel.task.state.task_state import (KestrelTaskStateCfg,
                                                               course_tolerance_bounds)
from tests.kestrel.task.ladder_helpers import goal_band

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
DT, HOLD, CARRY, CONTROL = 1.0 / 240.0, 48, 12, 4


def _state(device, n=1, active=True):
    state = LiftState(n, device, DT, hold_steps=HOLD, carry_ticks=CARRY, control_ticks=CONTROL)
    state.active.fill_(active)
    return state


@pytest.mark.parametrize("device", DEVICES)
def test_b10s_confirmation_records_the_errors_from_the_goal_and_a_later_start_only_the_goals(device):
    """start_goal: the position and rotation errors where B10 is confirmed (the critic's), kept until the records start
    again; start_lift: the palm orientation and the time, once per episode - a second start of the goal's records within the
    episode replaces the errors, restarts the runs of the interval's verdicts and leaves the lift's own references. The reset
    clears all and keeps the start's tensors (start_ladder wrote them before it)."""
    n = 4
    state = _state(device, n, active=False)
    ids = torch.arange(n, device=device)
    state.goal_pose_w.copy_(torch.rand(n, 7, device=device))
    goal = state.goal_pose_w.clone()
    flags = torch.ones(n, dtype=torch.bool, device=device)
    quat = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device).expand(n, 4)

    def boundary(error):
        state.update(final_grasp_held=flags, window_grasp_held=flags,
                     window_goal_band=goal_band(0.5, 1.0, n).to(device), hand_off_table=flags,
                     possession=flags, running=flags, base_height=torch.full((n,), 0.1, device=device),
                     goal_error=error, base_quat=quat,
                     object_table_contact=~flags, table_force_n=torch.zeros(n, device=device),
                     weight_n=torch.ones(n, device=device), hand_object_force_n=torch.ones(n, device=device),
                     arm_object_force_n=torch.zeros(n, device=device))

    # B10 confirmed for environments 0, 1, 3 with the object where the hand has it now; 2 stays below the lift rows.
    error = torch.tensor([[0.25, 0.1], [0.20, 0.2], [0.30, 0.3], [0.35, 0.4]], device=device)
    boundary(error)
    assert torch.equal(state.goal_error, error)
    started = torch.tensor([True, True, False, True], device=device)
    state.active.copy_(started)
    state.start_lift(started, quat)
    state.start_goal(started, error)
    first = torch.where(started[:, None], error, torch.zeros_like(error))
    assert torch.equal(state.goal_start_error, first) and torch.equal(state.goal_started, started)
    time_s, reference = state.start_time_s.clone(), state.reference_quat.clone()
    assert time_s.tolist() == pytest.approx([DT, DT, 0.0, DT]) and torch.equal(reference[started], quat[started])
    # Later ticks move nothing of the start.
    for _ in range(CONTROL):
        boundary(error - 0.04)
    assert torch.equal(state.goal_start_error, first) and state.interval_hold.tolist() == started.tolist()
    # The goal's records again, in environment 1 alone.
    again = torch.tensor([False, True, False, False], device=device)
    state.start_goal(again, error - 0.04)
    assert torch.equal(state.goal_started, again)
    assert torch.equal(state.goal_start_error, torch.where(again[:, None], error - 0.04, first))
    assert state.interval_hold.tolist() == [True, False, False, True]
    assert state.interval_goal.tolist() == [[True, True], [False, False], [False, False], [True, True]]
    assert state.hold_ticks.tolist() == [CONTROL, 0, 0, CONTROL]
    assert state.goal_ticks.tolist() == [[CONTROL] * 2, [0, 0], [0, 0], [CONTROL] * 2]
    assert torch.equal(state.start_time_s, time_s) and torch.equal(state.reference_quat, reference)
    state.reset(ids[:2])
    assert torch.equal(state.goal_pose_w, goal)
    assert not state.goal_start_error[:3].any() and torch.equal(state.goal_start_error[3], first[3])


@pytest.mark.parametrize("device", DEVICES)
def test_the_critic_reads_eleven_finite_lift_columns(device):
    """The user 12-11: the current ordinary lift row's count and row 12's over 12 in their own columns (0 elsewhere),
    the slip over 3 cm, the position errors from the goal over 20 cm and the rotation errors in rad, none cut (user 12-25),
    the share of the goals to come; every column finite."""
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
    error = torch.rand(n, 2, generator=generator, device=device) * 3.0
    error[:5, 0] = torch.tensor([math.nan, math.inf, 0.0, -0.0, 50.0])
    error[:2, 1] = torch.tensor([math.inf, math.nan])
    slip = torch.rand(n, generator=generator, device=device) * 0.1
    slip[:2] = torch.tensor([math.nan, math.inf])
    count = torch.randint(0, 13, (n,), generator=generator, device=device)
    to_come = torch.randint(0, 11, (n,), generator=generator, device=device) / 10
    observation = state.observation(error, slip, count, to_come)
    assert observation.shape == (n, len(CRITIC_COLUMNS)) == (n, 11) and bool(observation.isfinite().all())
    assert CRITIC_COLUMNS == ("goal_position_at_start_over_unit", "goal_position_over_unit", "goal_rotation_at_start",
                              "goal_rotation", "carried_weight_share", "object_off_table", "lift_row_count_fraction",
                              "strict_row_count_fraction", "slip_over_scale", "lifted", "goals_to_come_fraction")
    fraction = count.float() / 12.0
    ordinary = observation[:, CRITIC_COLUMNS.index("lift_row_count_fraction")]
    strict = observation[:, CRITIC_COLUMNS.index("strict_row_count_fraction")]
    assert torch.equal(ordinary, torch.where(state.active & ~state.strict, fraction, torch.zeros_like(fraction)))
    assert torch.equal(strict, torch.where(state.strict, fraction, torch.zeros_like(fraction)))
    assert torch.equal(observation[:, 0], state.goal_start_error[:, 0] / 0.20)
    assert torch.equal(observation[:, 2], state.goal_start_error[:, 1])
    for column, values in ((1, error[:, 0] / 0.20), (3, error[:, 1])):
        assert observation[:2, column].tolist() == [0.0, 0.0] and torch.equal(observation[2:, column], values[2:])
    slip_column = observation[:, CRITIC_COLUMNS.index("slip_over_scale")]
    assert slip_column[:2].tolist() == [0.0, 0.0] and bool((slip_column > 2.0).any())
    assert torch.equal(slip_column[2:], slip[2:] / 0.03) and torch.equal(observation[:, -1], to_come)


@cuda
def test_the_fused_tick_and_the_control_step_work_never_synchronize_the_host():
    """The fused lift tick (two launches and the torch reductions), the slip, the critic's context with the ladder's
    lift count and the ladder's hold payment run without a host synchronization (AGENTS.md)."""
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
    palm = torch.rand(n, 3, generator=generator, device=device)
    failed = torch.rand(n, generator=generator, device=device) < 0.1
    layout = ladder_layout("T", course_tolerance_bounds(KestrelTaskStateCfg()))
    state = LadderState(n, device, 12, layout)
    state.h.copy_(torch.randint(layout.lift_row - 1, layout.K + 1, (n,), generator=generator, device=device))
    t.object_goal_error
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        for step, x in enumerate(inputs[1:]):
            fused._apply(t, x)
            t._update_lift(x["possession"])
            if x["boundary"]:
                state.pay_holds(failed)
                lift.observation(t.object_goal_error, lift.slip(palm), state.lift_count(), state.goals_to_come())
    finally:
        torch.cuda.set_sync_debug_mode(previous)

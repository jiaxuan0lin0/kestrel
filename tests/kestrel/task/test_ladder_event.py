"""The ladder's control-boundary event in the task state (task_state.ladder_step; PLAN_D 2.3, T1): the fused event
kernel (ladder_kernel.py, the same Warp kernels on the CPU) against the torch steps bit for bit on both layouts - the
counts of every row, the deepest row, A0's, the switch's and the final hold's anchors, the payment units, the critic's d / c_d, the
masks, the attempts, payment sizes, the funnel, the snapshot, the row binding, the clocks and the memory coupling log -,
the switch's binding and coupling log on the new row, the physics tick's interval, the milestone's payment (15 u) and the
success termination."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.task.course import ladder
from manipulation.tasks.kestrel.task.state.goal_distance import GoalErrors
from manipulation.tasks.kestrel.task.state.table_support import SUPPORT_X_M, SUPPORT_Y_M
from manipulation.tasks.kestrel.task.guidance.contact_memory import ContactMemory
from manipulation.tasks.kestrel.task.course.lift import LiftState
from manipulation.tasks.kestrel.task.mdp.rewards import LADDER_MILESTONE_WEIGHT, ladder_milestone
from manipulation.tasks.kestrel.task.state.task_state import (
    KestrelTaskState, KestrelTaskStateCfg, course_tolerance_bounds)
from manipulation.tasks.kestrel.task.mdp.terminations import success

TERMS = ("time_out", "hand_table_overload", "hand_object_overload", "object_out_of_bounds", "success")
LAYOUTS = ("T",)


class _Terminations:
    """The termination manager's view the event reads (failure_terminations, get_term)."""

    def __init__(self, n, device):
        self.active_terms = list(TERMS)
        self.values = {name: torch.zeros(n, dtype=torch.bool, device=device) for name in TERMS}
        self.dones = torch.zeros(n, dtype=torch.bool, device=device)

    def get_term(self, name):
        return self.values[name]

    def get_term_cfg(self, name):
        return SimpleNamespace(time_out=name == "time_out")


def _newton_rows(value: torch.Tensor) -> torch.Tensor:
    """``value`` (n, ..., 7) as Newton lays out body poses: strided rows of a larger per-world body array."""
    rows = value.reshape(value.shape[0], -1, value.shape[-1])
    buffer = torch.full((rows.shape[0], rows.shape[1] + 2, rows.shape[2]), float("nan"), dtype=value.dtype,
                        device=value.device)
    buffer[:, 1:-1] = rows
    return buffer[:, 1:-1].reshape(value.shape)


def _move(t, device):
    """Every tensor the event reads or writes to ``device`` (the fixture builds on the CPU), the aliases kept."""
    owners = (t, t.ladder, t.lift, t.safety, t.lifecycle, t._env, t._env.termination_manager, t.contact_memory)
    for owner in owners:
        for name, value in list(vars(owner).items()):
            if isinstance(value, torch.Tensor):
                setattr(owner, name, value.to(device))
            elif isinstance(value, dict) and value and all(isinstance(v, torch.Tensor) for v in value.values()):
                setattr(owner, name, {key: v.to(device) for key, v in value.items()})
    t._ladder_table = t.ladder.layout.table(device)
    vars(t).pop("_start_kernel_launches", None)             # the row binding's launches of the CPU
    for view in (t._asset.data.root_link_pose_w, t._robot.data.body_link_pose_w):
        view.torch = _newton_rows(view.torch.to(device))
    t.lifecycle.success_hold_threshold = t.lifecycle.success_hold_steps_by_env
    t._tick_reference_possession = t.boundary_reference_possession
    return t


def _tracker(n, *, fused, layout="T", seed=0, device="cpu"):
    """A task state with what the event reads and writes, random within the ranges that exercise every rule (built on
    the CPU, then moved to ``device``)."""
    target, device = device, "cpu"
    g = torch.Generator().manual_seed(seed)
    t = object.__new__(KestrelTaskState)
    t._fused_tick_kernels = fused
    t._fixed_ladder_kernel = None
    t.sync_latest = lambda: None
    rows = ladder.ladder_layout(layout, course_tolerance_bounds(KestrelTaskStateCfg()))
    t._ladder_table = rows.table(device)
    K = rows.K
    t.ladder = ladder.LadderState(n, device, 12, rows)
    flags = lambda p: torch.rand(n, generator=g) < p  # noqa: E731
    # Every row, the segment starts and the window rows often (the start row g = h0, as both start kinds set it).
    h = torch.randint(0, K + 1, (n,), generator=g)
    for row in (1, rows.lift_row - 1, rows.lift_row, rows.strict_row - 1, *(s[0] - 1 for s in rows.segments)):
        h = torch.where(flags(0.06), torch.full_like(h, row), h)
    h = torch.where(flags(0.1), torch.zeros_like(h), h)
    t.ladder.start(torch.arange(n), h.clone(), torch.randint(0, 3, (n,), generator=g))
    t.ladder.h0.copy_(torch.minimum(h, torch.randint(0, 5, (n,), generator=g)))
    t.ladder.paid_mask.copy_(torch.randint(0, 1 << 10, (n,), generator=g) & t.ladder.confirmed_mask)
    t.ladder.paid_mask.copy_(torch.where(flags(0.4), torch.zeros_like(t.ladder.paid_mask), t.ladder.paid_mask))
    t.ladder.paid_count.copy_(ladder.popcount(t.ladder.paid_mask))
    # Counts only in the counting set (A0's at h = 0), many close
    # to the hold (several rows completing together); the windows themselves drawn last.
    counting = ladder.counting_set(t.ladder.h, t._ladder_table)
    counts = torch.where(torch.rand(n, K, generator=g) < 0.6, torch.randint(9, 12, (n, K), generator=g),
                         torch.randint(0, 12, (n, K), generator=g))
    t.ladder.c.copy_(torch.where(counting, counts, torch.zeros_like(counts)))
    # The lift rows' episode counts (the user 12-11): the passed lift rows 12, the current one's (often near 12), the
    # later ones 0; its consecutive streak at most its count.
    rows_k = torch.arange(1, K + 1)[None]
    current = (t.ladder.h + 1).clamp_max(K)[:, None]
    lift = (rows_k >= rows.lift_row) & (t.ladder.h >= rows.lift_row - 1)[:, None]
    lift_counts = torch.where(rows_k <= t.ladder.h[:, None], torch.full_like(counts, 12),
                              torch.where(rows_k == current, counts, torch.zeros_like(counts)))
    t.ladder.c.copy_(torch.where(lift, lift_counts, t.ladder.c))
    q = t.ladder.c.gather(1, current - 1)[:, 0]
    t.ladder.lift_streak.copy_(torch.where(t.ladder.h >= rows.lift_row - 1,
                                           (torch.rand(n, generator=g) * (q + 1)).long(), torch.zeros_like(q)))
    t.ladder.contact_run.copy_(torch.randint(0, 30, (n,), generator=g))
    t.ladder.contact_run_max.copy_(t.ladder.contact_run + torch.randint(0, 5, (n,), generator=g))
    limits = t._ladder_table.limits
    # Errors at a random row's limits exactly, the next float above or below them, or NaN.
    row = torch.randint(0, K, (n,), generator=g)
    errors = limits[row].clone()
    nudge = torch.randint(-1, 2, (n, 4), generator=g)
    errors = torch.where(nudge > 0, torch.nextafter(errors, torch.full_like(errors, math.inf)), errors)
    errors = torch.where(nudge < 0, torch.nextafter(errors, torch.full_like(errors, -math.inf)), errors)
    errors[flags(0.05), torch.randint(0, 4, (1,), generator=g).item()] = math.nan
    # The effective reference depth D* (the depth rows', the switch's and the B rows' column): 0 (reachable) often, a
    # few mm, or NaN (inside the depth bands: drawn last).
    depth = torch.where(flags(0.6), 0.0, torch.rand(n, generator=g) * 0.02)
    depth[flags(0.03)] = math.nan
    errors = torch.cat((errors, depth[:, None]), -1)
    t.ladder.interval_max.copy_(errors)
    # The boundary tick's values: near the interval maxima (inside or a little outside the next row's band) or NaN.
    edge = errors[:, :4] * (0.5 + torch.rand(n, 4, generator=g))
    edge[flags(0.03), torch.randint(0, 4, (1,), generator=g).item()] = math.nan
    (t.target_position_error_m, t.target_rotation_error_rad, t.target_node_way_max_m,
     t.target_node_angle_max_rad) = (edge[:, j].contiguous() for j in range(4))
    t.ladder.interval_clear.copy_(~flags(0.05))
    t.ladder.interval_contact.copy_(flags(0.6))
    t.ladder.interval_loaded_any.copy_(t.ladder.interval_contact | flags(0.3))
    t.safety = SimpleNamespace(current_table_contacting=flags(0.1), severe_table_collision_latched=flags(0.05),
                               excessive_object_contact_latched=flags(0.05))
    t.lifecycle = SimpleNamespace(
        grasp_stable_latched=flags(0.7), terminal_pose_eligible=flags(0.8), drop_latched=flags(0.02),
        target_pose_eligible=flags(0.8), success_hold_steps_count=torch.randint(40, 56, (n,), generator=g),
        success_hold_steps_by_env=torch.full((n,), 48, dtype=torch.long))
    t.lifecycle.success_hold_threshold = t.lifecycle.success_hold_steps_by_env
    t.boundary_reference_possession = flags(0.6)
    t._final_hold_steps = 48
    t.final_hold_steps_count = torch.randint(40, 56, (n,), generator=g)
    t.final_pose_eligible = flags(0.7)
    t.ended_fixed_final = torch.zeros(n, dtype=torch.bool)
    # The dual criterion's fixed final at the other palm metric.
    t.final_hold_steps_count_alt = torch.randint(40, 56, (n,), generator=g)
    t.final_pose_eligible_alt = flags(0.7)
    t.ended_fixed_final_alt = torch.zeros(n, dtype=torch.bool)
    t._tick_reference_possession = t.boundary_reference_possession
    lift = LiftState(n, device, 1.0 / 240.0, hold_steps=48, carry_ticks=12, control_ticks=4)
    # The interval's qualification of the current lift row; the slip reference (no boundary touches it since 12-11).
    lift.interval_hold.copy_(flags(0.6))
    lift.slip_referenced.copy_(flags(0.5))
    # The lift's start at B10's confirmation (start_lift, start_goal): the goal, the clock, the object's and the palm's poses
    # it reads, and the previous start's values it keeps elsewhere.
    lift.goal_pose_w[:, 2] = 0.8 + 0.3 * torch.rand(n, generator=g)
    lift.time_s.copy_(5.0 * torch.rand(n, generator=g))
    lift.goal_start_error.copy_(torch.where(flags(0.5)[:, None], 0.2 * torch.rand(n, 2, generator=g), 0.0))
    lift.start_time_s.copy_(torch.rand(n, generator=g))
    lift.reference_quat.copy_(torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=-1))
    t._grasp_palm_body_id = 2
    object_pose = torch.cat((torch.rand(n, 3, generator=g), torch.nn.functional.normalize(
        torch.randn(n, 4, generator=g), dim=-1)), -1)
    body_pose = torch.cat((torch.rand(n, 4, 3, generator=g), torch.nn.functional.normalize(
        torch.randn(n, 4, 4, generator=g), dim=-1)), -1)
    t._asset = SimpleNamespace(data=SimpleNamespace(root_link_pose_w=SimpleNamespace(torch=_newton_rows(object_pose))))
    t._robot = SimpleNamespace(data=SimpleNamespace(body_link_pose_w=SimpleNamespace(torch=_newton_rows(body_pose))))
    t.lift = lift
    t.contact_memory = ContactMemory(n, device, 1.0 / 240.0)
    t.contact_memory.qualified.copy_(flags(0.5))
    t.contact_memory.ever_qualified.copy_(t.contact_memory.qualified | flags(0.3))
    t.contact_memory.s2_run.copy_(torch.randint(0, t.contact_memory.hold_ticks + 1, (n,), generator=g))
    t.current_possession = flags(0.6)
    t.memory_q_previous = flags(0.5)
    # The current row's tensors as the binding left them.
    t.episode_course_lambda = torch.zeros(n)
    t.episode_course_level = torch.zeros(n, dtype=torch.long)
    for name in ("episode_position_tolerance_m", "episode_rotation_tolerance_rad", "episode_node_position_tolerance_m",
                 "episode_node_rotation_tolerance_rad", "episode_recall_length_m"):
        setattr(t, name, torch.zeros(n))
    for name in ("episode_palm_gate", "episode_pad_gate", "episode_contact_gate", "episode_shape", "episode_coupled",
                 "episode_recall", "episode_kept", "episode_contact_required", "episode_completion_contact"):
        setattr(t, name, torch.zeros(n, dtype=torch.bool))
    t.bind_row(torch.arange(n))
    t.episode_goal_index = torch.randint(1, 10**9, (n,), generator=g)
    terminations = _Terminations(n, device)
    terminations.values["time_out"].copy_(flags(0.1))
    terminations.values["hand_table_overload"].copy_(t.safety.severe_table_collision_latched)
    terminations.values["object_out_of_bounds"].copy_(flags(0.03))
    t._env = SimpleNamespace(common_step_counter=7, episode_length_buf=torch.randint(1, 900, (n,), generator=g),
                             termination_manager=terminations, step_dt=1.0 / 60.0)
    # The hand's load (the load-gated rows, the switch's anchor; the user 11-29), drawn last (the earlier draws keep
    # their sequence).
    t.ladder.interval_loaded.copy_(flags(0.75))
    t.ladder.interval_loaded_any |= t.ladder.interval_loaded
    t.object_table_contacting = flags(0.8)
    # The object's support (layout R, the user 11-29): supported mostly (drawn last).
    t.ladder.interval_supported.copy_(flags(0.9))
    # Layout T (drawn last): A0's start window open or closed (the event closes it where h > 0), and D* inside the
    # depth bands on a third of the lanes.
    t.ladder.contact_window.copy_(flags(0.6))
    deep = flags(0.33)
    t.ladder.interval_max[:, 4] = torch.where(deep, torch.rand(n, generator=g) * 0.16, t.ladder.interval_max[:, 4])
    # A0's thumb-pad pair at every tick (the user 11-30) and B0's start window, drawn last.
    t.ladder.interval_pads.copy_(flags(0.6))
    # The centre not below the top at every tick (the out-of-bounds fall rule; drawn last).
    t.ladder.interval_above.copy_(flags(0.9))
    # Surface centroids up to 3 cm off the recorded origins, and the goals: half of them anywhere on the table at any
    # orientation, half near the object at any scale of the lift's ruler (drawn last).
    centroid = 0.06 * torch.rand(5, 3, generator=g) - 0.03
    lift.goal_pose_w[:, :2] = torch.rand(n, 2, generator=g)
    lift.goal_pose_w[:, 3:] = torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=-1)
    scale = 10.0 ** (-2.0 * torch.rand(n, 1, generator=g))
    near = torch.cat((object_pose[:, :3] + 0.4 * scale * (torch.rand(n, 3, generator=g) - 0.5),
                      torch.nn.functional.normalize(object_pose[:, 3:] + scale * torch.randn(n, 4, generator=g), dim=-1)), -1)
    lift.goal_pose_w.copy_(torch.where(flags(0.5)[:, None], near, lift.goal_pose_w))
    # The interval's runs and verdicts of the two goal errors (the counting log; cleared where the lift starts).
    lift.interval_goal.copy_(torch.rand(n, 2, generator=g) < 0.6)
    lift.goal_ticks.copy_(torch.randint(0, 9, (n, 2), generator=g))
    lift.hold_ticks.copy_(torch.randint(0, 9, (n,), generator=g))
    # The goals reached so far: half of the episodes are on the way to their first one.
    t.ladder.goals_reached.copy_(torch.where(flags(0.5), 0, torch.randint(1, t.ladder.goals, (n,), generator=g)))
    t = _move(t, target) if target != "cpu" else t
    t._fixed_goal_errors = GoalErrors((torch.arange(n) % 5).int().to(target), centroid.to(target))
    return t


LIFT_FIELDS = ("active", "strict", "slip_referenced", "interval_hold", "interval_goal", "hold_ticks", "goal_ticks", "goal_started",
               "goal_start_error", "reference_quat", "start_time_s")
STATE_FIELDS = ("h", "h_max", "lift_streak", "lift_holds", "step_final_contiguous", "ended_final_contiguous", "c", "d", "c_d", "step_payment", "step_deepest", "h0", "confirmed_mask", "paid_mask", "paid_count", "interval_max",
                "interval_clear", "interval_loaded", "interval_loaded_any", "interval_contact", "interval_pads",
                "start_source",
                "step_delta_paid", "step_final", "step_failed", "step_timeout", "reach_step",
                "loaded_seen", "contact_run", "contact_run_max", "geometry_ready", "ended_target", "ended_h",
                "ended_h0", "ended_paid", "ended_confirmed_mask", "ended_paid_mask", "ended_final",
                "ended_failed", "ended_timeout", "ended_source", "ended_reach_step", "ended_loaded_seen",
                "ended_contact_run_max", "ended_geometry_ready", "first_paid_finger", "first_paid_s2",
                "ended_first_paid_finger", "ended_first_paid_s2", "ended_last_s2", "ended_last_s2_full", "attempts",
                "delta_counts", "coupling", "interval_supported", "interval_above",
                "step_supported", "step_new_high", "contact_window", "a0_run", "step_fresh_paid",
                "step_h_delta", "goals_reached", "switch_due", "ended_goals", "ended_given")
TRACKER_FIELDS = ("episode_course_lambda", "episode_course_level", "episode_position_tolerance_m",
                  "episode_rotation_tolerance_rad", "episode_node_position_tolerance_m",
                  "episode_node_rotation_tolerance_rad", "episode_recall_length_m", "episode_palm_gate",
                  "episode_pad_gate",
                  "episode_contact_gate", "episode_shape", "episode_coupled", "episode_recall", "episode_kept",
                  "episode_contact_required", "episode_completion_contact", "memory_q_previous", "ended_fixed_final",
                  "ended_fixed_final_alt")


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="The cached CUDA launch needs a GPU."))])
def test_event_kernel_matches_the_torch_steps(device, layout):
    torch_tracker = _tracker(8192, fused=False, layout=layout, device=device)
    fused_tracker = _tracker(8192, fused=True, layout=layout, device=device)
    anchored = torch.zeros(8192, dtype=torch.bool, device=device)
    switch_anchored = torch.zeros(8192, dtype=torch.bool, device=device)
    started = torch.zeros(8192, dtype=torch.bool, device=device)
    stages = torch.zeros(10, dtype=torch.long, device=device)
    for step in range(3):
        h_before = torch_tracker.ladder.h.clone()
        active_before = torch_tracker.lift.active.clone()
        final = torch_tracker.ladder_step()
        fused_final = fused_tracker.ladder_step()
        # A0 confirmed with a depth-row anchor, the switch with a B-row anchor beyond B0 (T5's anchors, the user 12-07).
        state = torch_tracker.ladder
        anchored |= (h_before == 0) & (state.step_deepest == state.layout.a0_row) & (state.h > state.layout.a0_row)
        switch_anchored |= ((h_before < state.layout.reach_row) & (state.step_deepest == state.layout.reach_row)
                            & (state.h > state.layout.b0_row))
        # B10 confirmed (a lift row bound from below, whatever stages its pose passes with it): the records of the way to
        # the goal start at the object's errors from it.
        newly = torch_tracker.lift.active & ~active_before
        started |= newly
        confirmed = ~state.step_failed & (state.step_deepest == state.layout.final_hold_row)
        assert torch.equal(newly, confirmed) and torch.equal(torch_tracker.lift.goal_started, newly)
        assert torch.equal(torch_tracker.lift.goal_start_error[newly], torch_tracker.object_goal_error[newly])
        stages += torch.bincount(state.h[newly] - state.layout.final_hold_row, minlength=10)
        kernel = fused_tracker._fixed_ladder_kernel
        assert kernel is not None and torch_tracker._fixed_ladder_kernel is None
        assert (kernel._step is not None) == (device == "cuda")
        # The fused tracker took the launches (applies), not the torch fallback.
        from manipulation.tasks.kestrel.core.mdp.potential import failure_terminations

        timeout = fused_tracker._env.termination_manager.get_term("time_out")
        assert kernel.applies(failure_terminations(fused_tracker._env).to(torch.bool), timeout)
        assert not fused_tracker._robot.data.body_link_pose_w.torch.is_contiguous()
        assert not fused_tracker._asset.data.root_link_pose_w.torch.is_contiguous()
        assert torch.equal(final, fused_final)
        for name in STATE_FIELDS:
            assert torch.equal(getattr(torch_tracker.ladder, name), getattr(fused_tracker.ladder, name)), (step, name)
        for name in TRACKER_FIELDS:
            assert torch.equal(getattr(torch_tracker, name), getattr(fused_tracker, name)), (step, name)
        for name in LIFT_FIELDS:
            assert torch.equal(getattr(torch_tracker.lift, name), getattr(fused_tracker.lift, name)), name
        assert torch.equal(torch_tracker.lifecycle.success_hold_steps_count,
                           fused_tracker.lifecycle.success_hold_steps_count)
        # The next boundary: a fresh random interval on the advanced state (a normal step after the switch step).
        for t in (torch_tracker, fused_tracker):
            t._env.common_step_counter += 1
            gen = torch.Generator().manual_seed(100 + step)
            n = t.ladder.h.shape[0]
            limits = t._ladder_table.limits[torch.randint(0, t.ladder.K, (n,), generator=gen).to(
                t._ladder_table.limits.device)]
            depth = torch.where(torch.rand(n, generator=gen) < 0.7, 0.0,
                                torch.rand(n, generator=gen) * 0.1).to(limits.device)
            t.ladder.interval_max.copy_(torch.cat((limits, depth[:, None]), -1))
            t.ladder.interval_supported.copy_((torch.rand(n, generator=gen) < 0.9).to(limits.device))
            t.lift.interval_hold.copy_((torch.rand(n, generator=gen) < 0.6).to(t.lift.interval_hold.device))
            t.lift.interval_goal.copy_((torch.rand(n, 2, generator=gen) < 0.6).to(t.lift.interval_goal.device))
            t.ladder.interval_contact.copy_((torch.rand(n, generator=gen) < 0.7).to(t.ladder.interval_contact.device))
            t.ladder.interval_loaded.copy_((torch.rand(n, generator=gen) < 0.8).to(t.ladder.interval_loaded.device))
            t.ladder.interval_pads.copy_((torch.rand(n, generator=gen) < 0.6).to(t.ladder.interval_pads.device))
    # The scenario reaches every rule: several rows at once, P / 11 / 12, d above the counts,
    # failures, time-outs, attempts of every kind, both coupling directions.
    ladder_state = torch_tracker.ladder
    assert ladder_state.delta_counts[0] > 0 and ladder_state.delta_counts[2:].sum() > 0
    assert ladder_state.first_paid_finger.any() and ladder_state.first_paid_s2.any()
    assert (ladder_state.first_paid_finger & ~ladder_state.first_paid_s2).any()
    assert ((ladder_state.step_payment > 0) & (ladder_state.step_payment != ladder_state.step_payment.round())).any()
    assert (ladder_state.c_d > 0).any() and (ladder_state.d > ladder_state.h + 1).any()
    attempts = ladder_state.attempts[list(k - 1 for k in torch_tracker.ladder.layout.hold_rows)]
    assert (attempts.sum(0) > 0).all()
    assert (ladder_state.coupling[:, 0] > 0).any() and (ladder_state.coupling[:, 1] > 0).any()
    # The lift rows: passes, some with a break, a contiguous success, a success after a break.
    assert (ladder_state.lift_holds[:, 2] > 0).all() and (ladder_state.lift_holds[:, 3] > 0).any()
    assert ladder_state.lift_holds[:, 1].sum() < ladder_state.lift_holds[:, 0].sum()
    assert (ladder_state.lift_holds[:, 4:] > 0).all() and (ladder_state.lift_holds[:, 4:] < ladder_state.lift_holds[:, :1]).any()
    # The lift started with none, some and all of its nine stages passed.
    assert anchored.any() and switch_anchored.any() and started.any()
    assert stages[0] > 0 and stages[1:9].sum() > 0 and stages[9] > 0, stages.tolist()
    # The support (layout R): an unsupported interval somewhere and a new episode high.
    assert (~ladder_state.step_supported).any() and ladder_state.step_new_high.any()


@pytest.mark.parametrize("fused", (False, True))
def test_a_switch_binds_the_new_rows_finger_part_and_logs_the_coupling_on_it(fused):
    """A2: where the row advanced the new row's finger-part weights are bound; elsewhere they stay. The coupling log
    (Codex PLAN_D code review 1, item 4) counts a switched environment's q gain or loss with the NEW row's coupled flag
    and the rows paid at that boundary."""
    t = _tracker(512, fused=fused, seed=2)
    coupling_before, previous = t.ladder.coupling.clone(), t.memory_q_previous.clone()
    coupled_before = t.episode_coupled.clone()
    t.ladder_step()
    switched = t.ladder.step_delta_paid > 0
    assert switched.any() and (~switched).any()
    # Ladder A (A0 .. the switch) has no finger part, B0 .. B9 have it (the shape flag).
    layout = t.ladder.layout
    table_rows = t.ladder.band <= layout.reach_row
    finger_rows = (t.ladder.band > layout.reach_row) & (t.ladder.band < layout.final_hold_row)
    assert table_rows.any() and finger_rows.any()
    assert not t.episode_shape[table_rows].any() and t.episode_shape[finger_rows].all()
    q = t.contact_memory.qualified
    coupled = t.episode_coupled
    assert (switched & (coupled != coupled_before)).any()
    gained, lost = coupled & q & ~previous, coupled & ~q & previous
    delta = t.ladder.coupling - coupling_before
    paid = t.ladder.step_fresh_paid.double()            # the rows paid for the first time (Codex round 5)
    for event, (count_column, paid_column) in ((gained, (0, 2)), (lost, (1, 3))):
        assert (switched & event).any()
        assert delta[event, count_column].tolist() == [1.0] * int(event.sum())
        assert torch.equal(delta[event, paid_column], paid[event])
    assert (delta[~(gained | lost)] == 0).all()
    assert torch.equal(t.memory_q_previous, q)


@pytest.mark.parametrize("fused", (False, True))
def test_entering_row_11_starts_the_lift_and_leaves_the_success_hold_clock(fused):
    """Part 3 (the user 12-02): B10's confirmation (entering row 11, here with the final hold completing its segment)
    starts the lift - the object's errors from its goal stored there -, and no clock restarts (until 12-02 D10 restarted the
    success-hold clock there for C0's 0.2 s); a later lift row or A0 starts nothing."""
    t = _tracker(4, fused=fused, seed=5)
    rows = t.ladder.layout
    for value in (t.safety.current_table_contacting, t.safety.severe_table_collision_latched,
                  t.safety.excessive_object_contact_latched, t.lifecycle.drop_latched):
        value.fill_(False)
    for name in t._env.termination_manager.values:
        t._env.termination_manager.values[name].fill_(False)
    t.ladder.start(torch.arange(4), torch.tensor([rows.final_hold_row - 2, rows.b0_row, rows.lift_row, 0]),
                   ladder.START_SOURCE_POOL)
    t.bind_row(torch.arange(4))
    # Env 0 counts the last geometric row and the final hold at 11; env 1 the whole phase-B segment; env 2 sits on
    # 11.1's 12th qualifying interval; env 3 holds A0 (its object deeper than every depth band: no anchor). Every goal is
    # beyond the ruler (no stage met at the start).
    t.lift.goal_pose_w[:, 0] = 5.0
    t.ladder.c.zero_()
    t.ladder.c[0, rows.final_hold_row - 2:rows.final_hold_row] = 11
    t.ladder.c[1, rows.b0_row:rows.final_hold_row] = 11
    t.ladder.c[3, 0] = 11
    t.ladder.c[2, rows.lift_row] = 11
    t.ladder.interval_max.fill_(0.0)
    t.ladder.interval_max[3, 4] = 0.5
    t.ladder.interval_clear.fill_(True)
    t.ladder.interval_contact.fill_(True)
    t.ladder.interval_loaded.fill_(True)
    t.ladder.interval_supported.fill_(True)
    t.lift.interval_hold.fill_(True)
    t.lifecycle.success_hold_steps_count.fill_(50)
    t.lift.goal_start_error.fill_(-1.0)
    t.ladder_step()
    assert t.ladder.h.tolist() == [rows.final_hold_row, rows.final_hold_row, rows.lift_row + 1, rows.a0_row]
    assert t.ladder.step_delta_paid.tolist() == [2, 10, 1, 1]
    assert t.lifecycle.success_hold_steps_count.tolist() == [50, 50, 50, 50]
    at_lift = t.lift.goal_start_error
    assert torch.equal(at_lift[:2], t.object_goal_error[:2]) and bool((at_lift[2:] == -1.0).all())
    assert t.lift.active.tolist() == [True, True, True, False] and t.lift.goal_started.tolist() == [True, True, False, False]


def _goal_at(t, env, position, rotation):
    """The goal of environment ``env`` ``position`` [m] above its object's centroid and turned ``rotation`` [rad] about the
    vertical through it."""
    pose = t._asset.data.root_link_pose_w.torch[env].double()
    half = 0.5 * rotation
    spin = torch.tensor([0.0, 0.0, math.sin(half), math.cos(half)], dtype=torch.float64)

    def turn(q, v):
        return v + 2.0 * torch.linalg.cross(q[:3], torch.linalg.cross(q[:3], v) + q[3] * v)

    q = pose[3:]
    centre = t.goal_errors.centroid_m[t.goal_errors.slot[env].long()].double()
    goal_q = torch.cat((spin[3] * q[:3] + q[3] * spin[:3] + torch.linalg.cross(spin[:3], q[:3]),
                        (spin[3] * q[3] - spin[:3] @ q[:3])[None]))
    place = pose[:3] + turn(q, centre) + torch.tensor([0.0, 0.0, position], dtype=torch.float64)
    t.lift.goal_pose_w[env] = torch.cat((place - turn(goal_q, centre), goal_q)).float()


@pytest.mark.parametrize("fused", (False, True))
def test_the_lift_starts_whatever_stages_are_met_at_b10(fused):
    """The user 12-27: with 0, 3 and all 9 stages met where B10 is confirmed, h jumps over the final-hold row, and the lift
    starts all the same - its goal errors, the tilt reference, the time, the interval's fresh runs, the row bound -; the
    stages pay nothing, now or at the next boundary (pay_holds), and row 12 has to be held."""
    t = _tracker(4, fused=fused, seed=5)
    rows = t.ladder.layout
    for value in (t.safety.current_table_contacting, t.safety.severe_table_collision_latched,
                  t.safety.excessive_object_contact_latched, t.lifecycle.drop_latched):
        value.fill_(False)
    for name in t._env.termination_manager.values:
        t._env.termination_manager.values[name].fill_(False)
    t.ladder.start(torch.arange(4), torch.full((4,), rows.final_hold_row - 1), ladder.START_SOURCE_POOL)
    t.bind_row(torch.arange(4))
    t.ladder.c.zero_()
    t.ladder.c[:, rows.final_hold_row - 1] = 11
    t.ladder.interval_max.fill_(0.0)
    for name in ("clear", "contact", "loaded", "supported"):
        getattr(t.ladder, f"interval_{name}").fill_(True)
    third = ladder.goal_band(3)
    errors = [(0.5, 0.0), (0.98 * third[0], 0.98 * third[1]), (0.0, 0.0), (0.01, math.radians(5.0))]
    for env, error in enumerate(errors):
        _goal_at(t, env, *error)
    # Values of the ticks before the lift, which its start must clear.
    t.lift.hold_ticks.fill_(7)
    t.lift.goal_ticks.fill_(7)
    t.lift.interval_hold.fill_(True)
    t.lift.interval_goal.fill_(True)
    t.lift.goal_start_error.fill_(-1.0)
    t.lift.start_time_s.fill_(-1.0)
    t.lift.reference_quat.zero_()
    t.ladder_step()
    B10 = rows.final_hold_row
    assert t.ladder.h.tolist() == [B10, B10 + 3, B10 + 9, B10 + 9] and not t.ladder.step_final.any()
    assert t.lift.active.all() and t.lift.strict.tolist() == [False, False, True, True]
    assert t.lift.goal_started.all() and torch.equal(t.lift.goal_start_error, t.object_goal_error)
    torch.testing.assert_close(t.lift.goal_start_error, torch.tensor(errors), atol=1e-5, rtol=0.0)
    palm = t._robot.data.body_link_pose_w.torch[:, t._grasp_palm_body_id, 3:7]
    assert torch.equal(t.lift.reference_quat, palm) and torch.equal(t.lift.start_time_s, t.lift.time_s)
    assert not t.lift.hold_ticks.any() and not t.lift.goal_ticks.any()
    assert not t.lift.interval_hold.any() and not t.lift.interval_goal.any()
    assert t.episode_course_level.tolist() == [B10 + 1, B10 + 4, rows.K, rows.K]
    # The step pays what is left of B10's own hold; the stages nothing, then or later.
    assert t.ladder.step_payment.tolist() == pytest.approx([ladder.FINAL_HOLD_UNITS] * 4)
    kept = t.lift.goal_start_error.clone()
    t._env.common_step_counter += 1
    t.ladder.interval_max.fill_(0.0)
    t.lift.interval_hold.fill_(True)
    t.ladder_step()
    # One counted interval each: a twelfth of row 11, 11.3 and 12.
    assert t.ladder.step_payment.tolist() == pytest.approx([1 / 12, 1 / 12, 100 / 15 / 12, 100 / 15 / 12])
    assert t.ladder.h.tolist() == [B10, B10 + 3, B10 + 9, B10 + 9]
    assert not t.lift.goal_started.any() and torch.equal(t.lift.goal_start_error, kept)


@pytest.mark.parametrize("fused", (False, True))
def test_a_failure_at_b10s_last_interval_starts_no_lift(fused):
    t = _tracker(2, fused=fused, seed=5)
    rows = t.ladder.layout
    t.lifecycle.drop_latched.fill_(False)
    for name in t._env.termination_manager.values:
        t._env.termination_manager.values[name].fill_(name == "object_out_of_bounds")
    t.ladder.start(torch.arange(2), torch.full((2,), rows.final_hold_row - 1), ladder.START_SOURCE_POOL)
    t.bind_row(torch.arange(2))
    t.ladder.c[:, rows.final_hold_row - 1] = 11
    t.ladder.interval_max.fill_(0.0)
    for name in ("clear", "contact", "loaded", "supported"):
        getattr(t.ladder, f"interval_{name}").fill_(True)
    for env in range(2):
        _goal_at(t, env, 0.0, 0.0)
    before = t.lift.goal_start_error.clone()
    t.ladder_step()
    assert t.ladder.h.tolist() == [rows.final_hold_row - 1] * 2 and not t.lift.active.any()
    assert not t.lift.goal_started.any() and torch.equal(t.lift.goal_start_error, before)


def test_the_tick_interval_ignores_the_hand_on_the_table_and_takes_the_hand_load_and_the_reference_possession():
    """The physics tick's part of the interval (task_state._accumulate_interval): two 3 N hand-side table contacts sum
    past the 5 N gate and spoil nothing (the user 11-26: no row judges the hand side's table contact; the interval
    keeps no table flag), one invalid tick spoils the interval, one tick without reference S2 spoils its contact, one
    tick whose largest hand body object force is below the possession threshold spoils its load (the user 11-29; one
    body at the threshold is enough) - not its support, which is geometric on the centre (the user 11-30): a tick with
    the centre more than 5 mm below the top spoils the support and the drop test; the maxima are over the ticks, D*
    (the depth rows' and the switch's column) included."""
    from manipulation.tasks.kestrel.core.sensing.safety import ContactSafetyState

    t = object.__new__(KestrelTaskState)
    layout = ladder.ladder_layout("T", course_tolerance_bounds(KestrelTaskStateCfg()))
    t.ladder = ladder.LadderState(3, "cpu", 12, layout)
    t.safety = ContactSafetyState(3, "cpu", physics_dt=1.0 / 240.0, hand_table_allowance_n=5.0,
                                  hand_table_duration_cost_rate=0.1, hand_table_excess_force_cost_rate=0.05,
                                  hand_table_max_cost_rate=3.0, hand_table_sustained_limit_n=25.0,
                                  sustained_limit_window_steps=5, hand_table_instant_limit_n=45.0,
                                  hand_object_instant_limit_n=45.0)
    t.target_effective_depth_m = torch.zeros(3)
    from manipulation.tasks.kestrel.core.kernels.warp_math import f32

    t.effective_depth_constants = (*(f32(v) for v in ladder.holding_palm_band(
        course_tolerance_bounds(KestrelTaskStateCfg()))), f32(ladder.RESTING_ALLOWANCE_M))
    t.support_rule = True
    t.cfg = SimpleNamespace(possession_finger_force_n=0.1, object_table_contact_force_n=0.5, table_surface_height_m=0.0)
    # The object's support (table_support.object_supported): env 0 resting on the table top's centre with 3 N, envs 1
    # and 2 carried (no table force) - env 1 off the table, env 2 at the top until its pose turns invalid at tick 3.
    centre = [0.5 * (SUPPORT_X_M[0] + SUPPORT_X_M[1]), 0.5 * (SUPPORT_Y_M[0] + SUPPORT_Y_M[1])]
    pose = torch.tensor([[*centre, 0.0, 0.0, 0.0, 0.0, 1.0]] * 3)
    t._asset = SimpleNamespace(data=SimpleNamespace(root_link_pose_w=SimpleNamespace(torch=pose)))
    t._env = SimpleNamespace(scene=SimpleNamespace(env_origins=torch.zeros(3, 3)))
    # The object-table sensor's force matrix (N, 1, 1, 3): 3 N pressing env 0's object down onto the table (|F_z|).
    force = torch.zeros(3, 1, 1, 3)
    force[0, 0, 0, 2] = -3.0
    t._object_table_force = lambda: force
    errors = torch.tensor([[0.01, 0.1, 0.02, 0.3]] * 3)
    for tick in range(4):
        forces = torch.zeros(3, 2)
        if tick == 2:
            forces[0] = torch.tensor([3.0, 3.0])
            forces[1] = torch.tensor([3.0, 1.0])
        t.safety.update(forces, torch.zeros(3, 2))
        t.target_position_error_m, t.target_rotation_error_rad = errors[:, 0] * (1 + tick), errors[:, 1].clone()
        t.target_node_way_max_m, t.target_node_angle_max_rad = errors[:, 2].clone(), errors[:, 3].clone()
        t.target_metrics_valid = torch.tensor([True, True, tick != 1])
        # The depths' inputs (the tick's clearance and the reference hand's signed height h): the seated D_s = (0.002
        # tick, 0.03, 0 then NaN at an invalid pose) and the live D = max(0, -h) = (0.002 tick, 0 - env 1's object held
        # up 5 cm with the reference hand 2 cm above the top -, 0 then NaN).
        t.object_clearance_m = torch.tensor([0.0, 0.05, -math.inf if tick == 3 else 0.0])
        t.target_reference_height_m = torch.tensor([-0.002 * tick, 0.02, math.nan if tick == 3 else 0.0])
        # The centres' heights above the top: env 2's falls 2 cm below it at tick 3.
        t._asset.data.root_link_pose_w.torch[:, 2] = torch.tensor([0.03, 0.08, -0.02 if tick == 3 else 0.03])
        t._tick_identity_possession = torch.tensor([True, tick != 3, True])
        # The largest hand body object force (object_safety.py): env 0 at the threshold, env 1 below it at tick 1, env 2
        # never loaded.
        t.safety.hand_object_peak_n = torch.tensor([0.1, 0.09 if tick == 1 else 3.0, 0.0])
        # A0's thumb-pad pair: env 0 at every tick, env 1 missing at tick 2, env 2 never.
        t.current_pad_pair = torch.tensor([True, tick != 2, False])
        t._accumulate_interval()
        if tick == 2:
            assert t.safety.current_table_contacting.tolist() == [True, False, False]
    assert not hasattr(t.ladder, "interval_table")
    assert t.ladder.interval_clear.tolist() == [True, True, False]
    assert t.ladder.interval_contact.tolist() == [True, False, True]
    assert t.ladder.interval_loaded.tolist() == [True, False, False]
    assert t.ladder.interval_loaded_any.tolist() == [True, True, False]
    assert t.ladder.interval_pads.tolist() == [True, False, False]
    # Over the table (env 0; env 1 held up 5 cm: supported); env 2 below the top at tick 3.
    assert t.ladder.interval_supported.tolist() == [True, True, False]
    assert t.ladder.interval_above.tolist() == [True, True, False]
    assert t.ladder.interval_max.shape == (3, 5) and torch.equal(t.ladder.interval_max[:, 0], errors[:, 0] * 4)
    # The interval's column is the effective depth D* (layout T): the live D while the palm is within the holding band
    # 8 (3.17 cm: ticks 0 .. 2 at 1, 2, 3 cm - the user's case B, the object held up at the reference reads 0), else
    # max(D, D_s - 1 mm) (tick 3 at 4 cm: env 1's carried object reads 3 cm - 1 mm, a lift buys nothing).
    effective = t.target_effective_depth_m
    assert effective[0] == pytest.approx(0.006) and effective[1] == pytest.approx(0.029) and torch.isnan(effective[2])
    assert float(t.ladder.interval_max[0, 4]) == pytest.approx(0.006)
    assert float(t.ladder.interval_max[1, 4]) == pytest.approx(0.029)
    assert math.isnan(float(t.ladder.interval_max[2, 4]))


def _with_tracker(module, t):
    """Patch ``module.get_task_state`` to return ``t``; returns the restore callable."""
    original = module.get_task_state
    module.get_task_state = lambda environment: t
    return lambda: setattr(module, "get_task_state", original)


def test_milestone_pays_fifteen_per_payment_unit_through_the_reward_manager():
    import manipulation.tasks.kestrel.task.mdp.rewards as rewards

    t = _tracker(4, fused=False, seed=3)
    t.ladder.step_payment.copy_(torch.tensor([0.0, 0.5, 4.75, 1.0]))
    t.ladder.last_step = t._env.common_step_counter
    env = SimpleNamespace(common_step_counter=7, step_dt=1.0 / 60.0)
    restore = _with_tracker(rewards, t)
    try:
        paid = ladder_milestone(env) * LADDER_MILESTONE_WEIGHT * env.step_dt
        assert torch.allclose(paid, torch.tensor([0.0, 7.5, 71.25, 15.0]))
        env.common_step_counter = 8
        with pytest.raises(RuntimeError):
            ladder_milestone(env)
    finally:
        restore()


def test_success_termination_forms_the_event_whatever_the_rewards():
    import manipulation.tasks.kestrel.task.mdp.terminations as terminations

    t = _tracker(64, fused=False, seed=4)
    before = t.ladder.h.clone()
    restore = _with_tracker(terminations, t)
    try:
        # No solver fault term: the fault mask is the manager's dones shape, all False.
        final = success(SimpleNamespace(termination_manager=SimpleNamespace(
            active_terms=(), dones=torch.zeros(64, dtype=torch.bool))))
    finally:
        restore()
    assert torch.equal(final, t.ladder.step_final)
    assert (t.ladder.h != before).any() and t.ladder.last_step == 7


@pytest.mark.parametrize("fused", (False, True))
def test_the_strict_row_counts_its_own_intervals_after_the_lift_row(fused):
    """U12 (the user 11-25, sequential; one row per interval, the user 12-11): the interval that passes the last lift
    row (11.8) credits it alone - row 12's count stays 0, no success -; the next qualifying interval is row 12's first."""
    t = _tracker(2, fused=fused, seed=6)
    rows = t.ladder.layout
    for value in (t.safety.current_table_contacting, t.safety.severe_table_collision_latched,
                  t.safety.excessive_object_contact_latched, t.lifecycle.drop_latched):
        value.fill_(False)
    for name in t._env.termination_manager.values:
        t._env.termination_manager.values[name].fill_(False)
    t.ladder.start(torch.arange(2), torch.full((2,), rows.strict_row - 2), ladder.START_SOURCE_POOL)
    t.bind_row(torch.arange(2))
    t.ladder.c[:, rows.strict_row - 2] = torch.tensor([11, 10])
    t.lift.interval_hold.fill_(True)
    t.ladder_step()
    assert t.ladder.h.tolist() == [rows.strict_row - 1, rows.strict_row - 2] and not t.ladder.step_final.any()
    assert t.ladder.c[:, rows.strict_row - 2].tolist() == [12, 11] and t.ladder.c[:, rows.strict_row - 1].tolist() == [0, 0]
    assert t.lift.strict.tolist() == [True, False] and t.ladder.lift_count().tolist() == [0, 11]
    t._env.common_step_counter += 1
    t.ladder_step()
    assert t.ladder.c[:, rows.strict_row - 1].tolist() == [1, 0] and t.ladder.lift_count().tolist() == [1, 0]
    assert t.ladder.h.tolist() == [rows.strict_row - 1] * 2

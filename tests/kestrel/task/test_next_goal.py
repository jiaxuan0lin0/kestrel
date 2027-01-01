"""The goals after an episode's first one (task/course/next_goal.py), on the torch and the fused steps, CPU and CUDA: every
arrival pays 100 and the rows below it once; the exchange changes the goal and everything measured from it, pays nothing, sets
the clock, and touches the environments that are due alone, whatever is reset in the same step; the episode's statistics stay
those of its first goal, however it ends."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from isaaclab.utils.math import combine_frame_transforms

from manipulation.tasks.kestrel.task.course import ladder
from manipulation.tasks.kestrel.task.course.lift import CRITIC_COLUMNS
from manipulation.tasks.kestrel.task.course.next_goal import NextGoals
from manipulation.tasks.kestrel.task.guidance import best_progress as bp
from manipulation.tasks.kestrel.task.mdp import commands
from manipulation.tasks.kestrel.task.mdp.observations import LiftContext
from manipulation.tasks.kestrel.task.state.goal_distance import GoalErrors
from manipulation.tensor_rows import fill_rows
from tests.kestrel.task import test_best_progress as progress
from tests.kestrel.task import test_ladder_event as event
from tests.kestrel.task.test_goal_pose import N, _sampler, world  # noqa: F401 - the fixture

GOALS, CLOCK, LATER, HOLD = 3, 900, 180, 12
LEDGER = ("best", "shadow", "gap", "goal_origin", "goal_armed", "goal_funded", "critic", "goal_paid", "slack", "repaid")
fused = pytest.mark.parametrize("fused", (False, True))


class Episodes:
    """N episodes at B10's confirmation, on the way to their first goal, through what the environment calls in a control step:
    the ladder's event in the terminations, then the exchange after the resets. What the physics decides is given."""

    def __init__(self, world, fused):  # noqa: F811
        device = world.device
        t = self.t = event._tracker(N, fused=fused, seed=5, device=device)
        self.everyone, env = torch.arange(N, device=device), t._env
        self.ends = env.termination_manager.values
        for flag in (t.safety.severe_table_collision_latched, t.safety.excessive_object_contact_latched, t.lifecycle.drop_latched,
                     *self.ends.values()):
            flag.fill_(False)
        t._asset.data.root_link_pose_w.torch = world.object_w
        t._robot.data.joint_pos, t._robot.data.root_link_pose_w = (SimpleNamespace(torch=v) for v in (world.joints, world.base))
        t._final_target_palm_position_object = world.target[:, :3].contiguous()
        t._final_target_palm_quaternion_object = world.target[:, 3:].contiguous()
        t._fixed_goal_errors = GoalErrors(world.slot, world.centroid)
        # The ledger's tensors, as a step's arguments (test_best_progress), of a lift that runs and is held.
        args = self.args = progress._run(progress._state(N, torch.Generator().manual_seed(2)), kernel=False, device="cpu")
        rows = {"level": t.ladder.K, "confirmed": t.ladder.K - 1, "delta_h": 0, "drop": False, "failed": False, "valid": True,
                "lift_started": True, "goal_started": False, "held": True, "supported": True, "new_high": False}
        for name, value in rows.items():
            args[progress.I[name]].fill_(value)
        args[:] = [value.to(device) if isinstance(value, torch.Tensor) else value for value in args]
        for name, value in (("object_pose", world.object_w), ("object_slot", world.slot), ("object_centroid", world.centroid),
                            ("goal_pose", t.lift.goal_pose_w)):
            args[progress.I[name]] = value
        ledger = {name: args[progress.I[name]] for name in LEDGER}
        t.best_progress = SimpleNamespace(reset_slack=ledger.pop("slack"), reset_repaid=ledger.pop("repaid"), **ledger)
        t.current_possession = args[progress.I["held"]]
        self.kept = []
        t._fixed_episode_metrics_kernel = SimpleNamespace(keep=lambda: self.kept.append(env.episode_length_buf.clone()))
        t.next_goals, self.sampler = NextGoals(N, device), _sampler(world)
        env.max_episode_length = CLOCK
        env.episode_length_buf.zero_()
        self.steps = torch.zeros(N, dtype=torch.long, device=device)
        t.ladder.goals = GOALS
        self.start(self.everyone, t.ladder.layout.final_hold_row)

    def start(self, ids, row):
        t = self.t
        t.ladder.start(ids, torch.full((len(ids),), row, device=ids.device), ladder.START_SOURCE_POOL)
        t.bind_row(ids)

    def boundary(self, held):
        """The step's boundary with the lift row's interval ``held``; returns (the success termination, the reward paid)."""
        t, env = self.t, self.t._env
        env.common_step_counter += 1
        env.episode_length_buf += 1
        self.steps += 1
        t.lift.interval_hold.copy_(held)
        self.ends["time_out"].copy_(env.episode_length_buf >= CLOCK)
        return t.ladder_step().clone(), t.ladder.step_payment * ladder.ROW_PAYMENT

    def exchange(self):
        self.t.exchange_goals(self.sampler)

    def state(self):
        """A copy of every tensor the exchange may write, by name."""
        t = self.t
        owners = {"ladder": t.ladder, "lift": t.lift, "ledger": t.best_progress, "goals": t.next_goals}
        state = {f"{owner}.{name}": value.clone() for owner, holder in owners.items() for name, value in vars(holder).items()
                 if isinstance(value, torch.Tensor) and value.shape[:1] == (N,)}
        return {**state, "clock": t._env.episode_length_buf.clone()}


def _held(generator, device, share=0.85):
    return (torch.rand(N, generator=generator) < share).to(device)


@fused
def test_every_goal_pays_100_and_the_rows_below_it_only_once(world, fused):  # noqa: F811
    """From B10 on: rows 11 .. 11.8, then row 12 for each of three goals, every one by its own 12 qualifying intervals. What was
    paid is a function of the qualifying intervals alone, the exchange pays nothing, and only the last arrival is a success."""
    e, generator = Episodes(world, fused), torch.Generator().manual_seed(1)
    t, device = e.t, world.device
    stages = t.ladder.K - t.ladder.layout.final_hold_row - 1
    first, last = HOLD * (stages + 1), HOLD * (stages + GOALS)
    count, paid = torch.zeros(N, device=device), torch.zeros(N, device=device)
    arrivals = torch.zeros(N, dtype=torch.long, device=device)
    clock = torch.zeros(N, dtype=torch.long, device=device)
    while bool((count < last).any()):
        held = _held(generator, device)
        success, step = e.boundary(held)
        count += held & (count < last)
        paid += step
        clock += 1
        expected = (count.clamp_max(HOLD * stages) * ladder.LIFT_ROW_UNITS * ladder.ROW_PAYMENT / HOLD
                    + (count - HOLD * stages).clamp_min(0) * ladder.STRICT_ROW_TOTAL / HOLD)
        torch.testing.assert_close(paid, expected, atol=2e-3, rtol=0)
        reached = ((count - first) / HOLD).floor().add(1).clamp(0, GOALS).long()
        arrived, arrivals = reached > arrivals, reached
        assert torch.equal(success, arrived & (reached == GOALS)) and torch.equal(t.ladder.switch_due, arrived & ~success)
        before = e.state()
        e.exchange()
        # The metrics' first rows are kept before the exchange changes what they read.
        assert len(e.kept) == int(e.steps[0]) and torch.equal(e.kept[-1], before["clock"])
        due = arrived & ~success
        clock[due] = CLOCK - LATER
        # The clock and the steps lived; the goals still to come, as the critic reads them.
        assert torch.equal(t._env.episode_length_buf, clock)
        assert torch.equal(clock + t.next_goals.clock_offset, e.steps)
        torch.testing.assert_close(t.ladder.goals_to_come(), (GOALS - 1 - reached).clamp_min(0) / (GOALS - 1))
        # Nothing of the other environments is touched.
        for name, value in e.state().items():
            assert torch.equal(value[~due].nan_to_num(7.0), before[name][~due].nan_to_num(7.0)), name
        if bool(due.any()):
            _check_exchanged(e, world, due, before)
    assert bool((paid - (15.0 * stages + 100.0 * GOALS)).abs().max() < 2e-3)


def _check_exchanged(e, world, due, before):  # noqa: F811
    """The state of the environments ``due`` right after the exchange."""
    t = e.t
    state, lift, ledger = t.ladder, t.lift, t.best_progress
    # A new goal near the object, the same in both frames.
    base, goal = world.base, lift.goal_pose
    pose = torch.cat(combine_frame_transforms(base[:, :3], base[:, 3:], goal[:, :3], goal[:, 3:]), -1)
    torch.testing.assert_close(lift.goal_pose_w[due], pose[due], atol=1e-5, rtol=0)
    assert bool((lift.goal_pose != before["lift.goal_pose"]).any(-1)[due].all())
    error = t.object_goal_error.clone()
    near = due & (e.sampler.kept > 0)
    assert bool((error[near, 0] <= 0.20 + 1e-5).all()) and bool((error[near, 1] <= 0.5 * math.pi + 1e-4).all())
    # Row 12 alone taken back: the rows below it stay confirmed, every payment is kept, the bound row is still row 12.
    K = state.K
    assert bool((state.h[due] == K - 1).all()) and bool((state.confirmed_mask[due] == (1 << (K - 1)) - 1).all())
    assert not state.c[due, K - 1].any() and not state.hold_best[due, K - 1].any() and not state.lift_count()[due].any()
    for name in ("ladder.paid_mask", "ladder.paid_count", "ladder.h_max", "ladder.reach_step", "lift.start_time_s",
                 "lift.reference_quat", "lift.goal_tilt_rad", "lift.start_distance"):
        assert torch.equal(getattr(state if name[:6] == "ladder" else lift, name.split(".")[1]), before[name]), name
    assert torch.equal(state.c[:, :K - 1], before["ladder.c"][:, :K - 1])
    assert bool(lift.strict[due].all()) and bool((t.episode_course_level[due] == K).all())
    # The interval starts anew.
    for value in (lift.interval_hold, lift.interval_goal, lift.hold_ticks, lift.goal_ticks):
        assert not value[due].any()
    # The critic's lift columns: the new errors, now and at the start; no count; the goals to come.
    context = LiftContext.__new__(LiftContext)
    context._tracker = SimpleNamespace(sync_latest=lambda: None, lift=lift, ladder=state, goal_errors=t.goal_errors,
                                       _asset=t._asset, _robot=t._robot, _grasp_palm_body_id=t._grasp_palm_body_id)
    columns = dict(zip(CRITIC_COLUMNS, context(None)[due].unbind(-1)))
    for start, now, value in (("goal_position_at_start_over_unit", "goal_position_over_unit", error[due, 0] / 0.20),
                              ("goal_rotation_at_start", "goal_rotation", error[due, 1])):
        torch.testing.assert_close(columns[start], value, atol=1e-6, rtol=0)
        torch.testing.assert_close(columns[now], value, atol=1e-6, rtol=0)
    assert not columns["strict_row_count_fraction"].any()
    # The progress: a step in which nothing moves pays nothing for the goal and leaves its records and columns as they are.
    names = [f"{kind}_{name}" for name in ("object_goal_position", "object_goal_rotation")
             for kind in ("gap", "best", "set", "claw_origin", "claw_armed", "claw_funded")]
    chosen = [bp.CRITIC_COLUMNS.index(name) for name in names]
    zero, one = torch.zeros_like(error[:, 0]), torch.ones_like(error[:, 0])
    shown = torch.stack([column for value in error.unbind(-1) for column in (zero, value, one, value, zero, zero)], -1)
    torch.testing.assert_close(ledger.critic[due][:, chosen], shown[due], atol=0, rtol=0)
    term = bp.TERMS.index(bp.QUANTITIES[bp.GOAL_QUANTITY].term)
    for kernel in (True, False):
        after = progress._run(e.args, kernel=kernel, device=world.device)
        assert not after[progress.I["rate"]][due, term].any()
        assert torch.equal(after[progress.I["critic"]][due][:, chosen], ledger.critic[due][:, chosen])
        for name in ("best", "shadow"):
            assert torch.equal(after[progress.I[name]][due][:, bp.GOAL_QUANTITIES], error[due])


@fused
def test_the_statistics_stay_those_of_the_first_goal_however_the_episode_ends(world, fused):  # noqa: F811
    """After the first arrival a quarter of the episodes each reaches the next goal, drops the object and fails, fails, and does
    nothing until the 3 s are up: the snapshot, the steps lived and the kept values."""
    e = Episodes(world, fused)
    t, device = e.t, world.device
    e.start(e.everyone, t.ladder.K - 1)
    held, none = torch.ones(N, dtype=torch.bool, device=device), torch.zeros(N, dtype=torch.bool, device=device)
    names = [name for name in vars(t.ladder) if name.startswith("ended_") and name not in ("ended_goals", "ended_given")]
    values = {"events": t.lift.events, "goal_error": t.lift.goal_error, "goal_paid": t.best_progress.goal_paid,
              "slack": t.best_progress.reset_slack, "repaid": t.best_progress.reset_repaid}
    for value in values.values():
        value.copy_(torch.rand_like(value))
    for _ in range(HOLD - 1):
        e.boundary(held)
        e.exchange()
    e.boundary(held)
    assert bool(t.ladder.switch_due.all())
    snapshot = {name: getattr(t.ladder, name).clone() for name in names}
    arrival = {name: value.clone() for name, value in values.items()}
    certificate = t.ended_fixed_final.clone()
    drops = t.lift.events[:, 2:].sum(-1)
    e.exchange()
    assert bool(t.ladder.ended_final.all()) and bool((t.ladder.ended_h == t.ladder.K).all())
    torch.testing.assert_close(t.next_goals.drops, drops)
    kind = e.everyone % 4
    for step in range(1, LATER + 1):
        t.lift.events[:, 3] += (step == 3) & (kind == 1)
        t.lift.goal_error.copy_(torch.rand_like(t.lift.goal_error))
        t.best_progress.goal_paid += 0.5
        t.best_progress.reset_slack += 0.5
        t.final_pose_eligible.logical_not_()
        self_ended = (step == 5) & ((kind == 1) | (kind == 2))
        e.ends["object_out_of_bounds"].copy_(self_ended if isinstance(self_ended, torch.Tensor) else none)
        e.boundary(held & (kind == 0) & (step <= HOLD))
        for name in names:
            assert torch.equal(getattr(t.ladder, name), snapshot[name]), (name, step)
        assert torch.equal(t.ended_fixed_final, certificate)
        reached = 1 + ((kind == 0) & (step >= HOLD)).long()
        assert torch.equal(t.ladder.ended_goals, reached)
        assert torch.equal(t.ladder.ended_given, 1 + ((kind == 0) & (step > HOLD)).long())
        failed = e.ends["object_out_of_bounds"]
        assert torch.equal(t.ladder.step_failed, failed) and bool((failed == (kind % 3 > 0)).all()) == (step == 5)
        e.exchange()
    # The clock ran out for the last kind after 3 s; the first kind's went on with its next goal.
    assert torch.equal(e.ends["time_out"], kind != 0) and bool((t.next_goals.first_arrival == HOLD).all())
    assert torch.equal(t.next_goals.latest_arrival, torch.where(kind == 0, 2 * HOLD, HOLD))
    ended = e.everyone[kind != 0]
    now = {name: value.clone() for name, value in values.items()}
    t.next_goals.give_back(ended, t)
    for name, value in values.items():
        assert torch.equal(value[ended], arrival[name][ended]) and torch.equal(value[kind == 0], now[name][kind == 0]), name
        assert not torch.equal(now[name][ended], arrival[name][ended]) or name == "repaid"


@fused
def test_a_reset_in_the_step_of_an_exchange(world, fused):  # noqa: F811
    """Between the boundary and the exchange the environment resets and restores: an environment that started anew - some of
    them reached their goal at this very boundary, with the time up - keeps its start, the others get their next goal."""
    e = Episodes(world, fused)
    t, device = e.t, world.device
    e.start(e.everyone, t.ladder.K - 1)
    held = torch.ones(N, dtype=torch.bool, device=device)
    for _ in range(HOLD - 1):
        e.boundary(held)
        e.exchange()
    out_of_time = e.everyone % 8 == 0
    t._env.episode_length_buf[out_of_time] = CLOCK - 1
    e.boundary(held & (e.everyone % 4 != 3))
    arrived = e.everyone % 4 != 3
    assert torch.equal(t.ladder.ended_final, arrived) and torch.equal(t.ladder.switch_due, arrived & ~out_of_time)
    again = out_of_time | (e.everyone % 5 == 0)                      # the ended ones, and any others
    ids = again.nonzero().flatten()
    for buffer, value in (*t.lift.reset_rows(), *t.next_goals.reset_rows(), (t._env.episode_length_buf, 0)):
        fill_rows(buffer, ids, value)
    e.start(ids[ids % 2 == 0], 0)
    e.start(ids[ids % 2 == 1], t.ladder.layout.final_hold_row - 1)
    before = e.state()
    e.exchange()
    due = arrived & ~again
    for name, value in e.state().items():
        assert torch.equal(value[~due].nan_to_num(7.0), before[name][~due].nan_to_num(7.0)), name
    _check_exchanged(e, world, due, before)
    assert torch.equal(t._env.episode_length_buf == CLOCK - LATER, due) and not t.next_goals.clock_offset[~due].any()


def test_an_error_that_is_not_finite_leaves_its_record_pending(world):  # noqa: F811
    e = Episodes(world, True)
    t = e.t
    t.ladder.switch_due.fill_(True)
    t.ladder.goals_reached.fill_(1)
    lost = e.everyone % 2 == 0
    t._asset.data.root_link_pose_w.torch = torch.where(lost[:, None], math.nan, world.object_w)
    e.exchange()
    goal = bp.GOAL_QUANTITIES
    for record in (t.best_progress.best[:, goal], t.best_progress.shadow[:, goal], t.best_progress.goal_origin):
        assert torch.equal(record.isnan().all(-1), lost)
    columns = [bp.CRITIC_COLUMNS.index(f"{kind}_object_goal_position") for kind in ("gap", "best", "set", "claw_origin")]
    assert not t.best_progress.critic[lost][:, columns].any() and bool(t.best_progress.critic.isfinite().all())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_the_exchange_never_synchronizes_the_host(world):  # noqa: F811
    if world.device == "cpu":
        pytest.skip("CUDA's queue")
    e = Episodes(world, True)
    e.t.ladder.switch_due.copy_(e.everyone % 3 == 0)
    e.exchange()                                                  # the first launches load the kernels and pack their arguments
    ids = e.everyone[::5]
    e.t.next_goals.give_back(ids, e.t)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        e.exchange()
        e.t.next_goals.give_back(ids, e.t)
    finally:
        torch.cuda.set_sync_debug_mode("default")


def test_the_command_gives_the_next_goals_once_a_step_and_none_at_a_reset(monkeypatch):
    calls = []
    tracker = SimpleNamespace(lift=SimpleNamespace(goal_pose=torch.rand(4, 7)), exchange_goals=calls.append)
    monkeypatch.setattr(commands, "get_task_state", lambda env: tracker)
    terms = {"reset_scene": SimpleNamespace(func=SimpleNamespace(goals="the first goal's sampler"))}
    env = SimpleNamespace(num_envs=4, device="cpu", event_manager=SimpleNamespace(get_term_cfg=terms.__getitem__))
    term = commands.ObjectGoal(commands.KestrelCommandsCfg().object_goal, env)
    assert term.reset(torch.arange(2)) == {} and calls == []
    for step in range(1, 4):
        term.compute(1.0 / 60.0)
        assert calls == ["the first goal's sampler"] * step
    assert term.command is tracker.lift.goal_pose

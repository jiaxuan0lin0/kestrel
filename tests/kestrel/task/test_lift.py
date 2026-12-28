"""The lift of Kestrel (task/course/lift.py): the start's tensors, the carry and the object's errors from its goal at every
row (the best-so-far shaping's quantities; here the object only moves up and down, test_goal_distance.py has the poses),
no drop ending, the lift rows' per-tick qualification from B10's confirmation on (no C, P or contact condition since
12-02; the user 12-11: every tick of a control interval, the object root's 49-tick ring within 1 cm of its oldest
sample; that evening the ring anchored at the run's first tick, the old windows' anchor) with table support, the
set-down edge."""
import math
from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.core.mdp.potential import failure_term_names
from manipulation.tasks.kestrel.task.course.ladder import (
    FINAL_STAGE_TICK, FINAL_STRICT_TICK, TICKS_PER_LEVEL)
from manipulation.tasks.kestrel.task.course.tolerances import GOAL_UNIT_M, final_stage_mask
from manipulation.tasks.kestrel.task.env_cfg import KestrelEnvCfg
from manipulation.tasks.kestrel.core.constants import DECIMATION
from manipulation.tasks.kestrel.core.task_state.tracker import duration_to_physics_steps
from manipulation.tasks.kestrel.task.course.lift import (
    CRITIC_COLUMNS, LIFT_CARRY_WINDOW_S, SET_DOWN_HAND_FORCE_N, START_DISTANCE_SPLIT_M,
    SET_DOWN_WINDOW_S, GoalLog, LiftState)
from tests.kestrel.task.test_contract import tracker
from tests.kestrel.task.ladder_helpers import bind_row, goal_band, lift_band, shifted

# The carry window in physics ticks (0.05 s at 240 Hz), whatever the control rate.
HOLD, STEP, DT = 48, 12, 1 / 240
# The object's centre height at rest on the table [m] (world z; its start height): the ticks' object moves with link8
# from there (link8's default 10 cm is the grasp on the table).
REST = 0.05
STAGE10_TICK = TICKS_PER_LEVEL


def test_the_carry_window_is_a_duration_not_a_control_step():
    assert LIFT_CARRY_WINDOW_S == 0.05 and duration_to_physics_steps(LIFT_CARRY_WINDOW_S, DT) == STEP
    assert DECIMATION == 4 < STEP, "at 60 Hz a control step is 4 ticks; the carry window stays 12"
    assert tracker(1).lift.carry_ticks == STEP


def make(rise=0.01, n=1, active=True, grasp=0.10, strict=False):
    """A state whose objects have their goal ``rise`` above their rest at REST, not turned, and link8's grasp height
    ``grasp`` (the ticks' default end-effector height 10 cm is the grasp on the table);
    ``active``: a lift row (B10 confirmed: the qualification and the set-down edge), else a row below them; ``strict``:
    row 12. A 20 Hz control step (STEP ticks; test_lift_rate.py has 60 Hz): an interval qualifies where its 12 ticks do;
    the object ring spans HOLD + 1 ticks (full after 5 steps)."""
    state = LiftState(n, "cpu", DT, hold_steps=HOLD, carry_ticks=STEP, control_ticks=STEP)
    lift_band(state, slice(None), torch.full((n,), active), torch.full((n,), strict))
    state.goal_pose_w[:, 2] = REST + rise
    state.grasp_height[:] = grasp
    return state


def confirm_b10(state, ids=None, height=0.10, object_height=None, quat=(0.0, 0.0, 0.0, 1.0)):
    """The control boundary that confirms B10 (the ladder event, test_ladder.py): the lift row 11 bound (``active``),
    start_lift's record - the palm orientation, the time - and start_goal's - the errors from the goal there - for the
    episodes ``ids`` (default all); the object's world z ``object_height`` (default: moving with link8 at ``height``). The
    qualification runs from the next tick."""
    n = state.active.numel()
    started = torch.ones(n, dtype=torch.bool) if ids is None else torch.as_tensor(ids, dtype=torch.bool)
    if object_height is None:
        object_height = torch.as_tensor(height, dtype=torch.float32) - state.grasp_height + REST
    state.active |= started
    object_height = torch.as_tensor(object_height, dtype=torch.float32).expand(n)
    state.start_lift(started, torch.tensor(quat).expand(n, 4))
    state.start_goal(started, shifted(state.goal_pose_w[:, 2] - object_height))


def steps(state, count, **kwargs):
    """``count`` whole control steps (STEP ticks); returns whether the last one's interval qualified (interval_hold at
    its boundary, what the ladder reads)."""
    for _ in range(count):
        for _ in range(STEP):
            tick(state, **kwargs)
    return bool(state.interval_hold.all())


# Control steps that fill the object ring (HOLD + 1 ticks) of a still object and judge one more interval.
SETTLE = HOLD // STEP + 1


def tick(state, *, held=True, possession=True, off_table=False, height=0.10, table_force=1.0,
         weight=1.0, running=True, quat=(0.0, 0.0, 0.0, 1.0),
         final=None, object_height=None, window_band=None, hand_off=True, hand_force=1.0, arm_force=0.0):
    """One physics tick; link8 at ``height``, ``final``: the grasp also at the
    canonical final bands (row 12's; default: whenever held); ``object_height``: the object's world z (default: moving
    with link8, REST at the grasp height); ``window_band``: the row's tolerance on the object's position error [m] (default
    row 12's 2 cm, 5 cm at another row)."""
    n = state.active.numel()

    def b(value):
        return torch.as_tensor(value, dtype=torch.bool).expand(n)

    def f(value):
        return torch.as_tensor(value, dtype=torch.float32).expand(n)

    if object_height is None:
        object_height = f(height) - state.grasp_height + REST
    band = goal_band(1.0, n=n).clone()
    band[:, 0] = torch.where(state.strict, 0.02, 0.05) if window_band is None else window_band
    state.update(final_grasp_held=b(held if final is None else final),
                 window_grasp_held=b(held if final is None else final), window_goal_band=band,
                 hand_off_table=b(hand_off), possession=b(possession), running=b(running), base_height=f(height),
                 goal_error=shifted(state.goal_pose_w[:, 2] - f(object_height)),
                 base_quat=torch.tensor(quat).expand(n, 4),
                 object_table_contact=b(not off_table), table_force_n=f(table_force),
                 weight_n=f(weight), hand_object_force_n=f(hand_force), arm_object_force_n=f(arm_force))


def test_the_final_stage_mask_is_bands_11_and_12():
    ticks = (0, 8 * 1024, STAGE10_TICK, FINAL_STAGE_TICK, FINAL_STRICT_TICK)
    levels = torch.tensor([t / TICKS_PER_LEVEL for t in ticks])
    assert final_stage_mask(levels).tolist() == [False, False, False, True, True]
    assert not final_stage_mask(torch.tensor([math.nan])).item()


def test_a_partial_binding_touches_only_its_environments_and_a_reset_keeps_the_starts_tensors():
    n = 40
    state = LiftState(n, "cpu", DT, hold_steps=HOLD, carry_ticks=STEP, control_ticks=STEP)
    lift_band(state, slice(None), torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool))
    start = [getattr(state, name) for name in ("grasp_height", "goal_pose", "goal_pose_w", "goal_tilt_rad", "start_distance")]
    for value in start:
        value.copy_(torch.rand(value.shape))
    kept = [value.clone() for value in start]
    state.reset()
    assert state.active.all() and all(map(torch.equal, start, kept))
    ids = torch.tensor([5, 20, n - 1])
    lift_band(state, ids, torch.tensor([False, True, True]), torch.tensor([False, False, True]))
    assert state.active[ids].tolist() == [False, True, True] and int(state.active.sum()) == n - 1
    assert state.strict.nonzero().flatten().tolist() == [n - 1]


def test_the_goal_log_counts_the_success_by_goal_and_what_is_left_at_the_end_of_the_lifts():
    """Metrics/goal/: the success by the goal's tilt (a class includes its upper limit) and by the start's distance over every
    counted episode; the way and the turn left at the end and what the progress of either has paid over those that confirmed
    B10, whatever stages that passed; a lost state has none; a weight 0 (the solver fault) counts nowhere."""
    n, final = 7, 22
    lift = LiftState(n, "cpu", DT, hold_steps=HOLD, carry_ticks=STEP, control_ticks=STEP)
    lift.episode_goal_tilt_rad.copy_(torch.deg2rad(torch.tensor([10.0, 29.0, 31.0, 59.0, 80.0, 110.0, 5.0])))
    lift.episode_start_distance.copy_(torch.tensor([0.1, START_DISTANCE_SPLIT_M, 0.5, 0.6, 0.2, 0.7, 0.1]))
    lift.goal_error[:, 0] = torch.tensor([0.01, 0.02, 0.5, math.nan, 0.0, 0.03, 0.0])
    lift.goal_error[:, 1] = torch.deg2rad(torch.tensor([0.0, 20.0, 0.0, 0.0, 40.0, 90.0, 0.0]))
    ladder = SimpleNamespace(ended_final=torch.tensor([True, False, False, False, True, False, True]),
                             ended_h=torch.tensor([32, final, 5, final, 32, final + 9, 32]),
                             layout=SimpleNamespace(final_hold_row=final))
    paid = torch.tensor([[10.0, 2.0], [0.0, 4.0], [7.0, 7.0], [7.0, 7.0], [20.0, 0.0], [6.0, 2.0], [7.0, 7.0]])
    log = GoalLog(lift, ladder, SimpleNamespace(goal_paid=paid))
    log.add(torch.arange(n), torch.tensor([1.0] * 6 + [0.0], dtype=torch.float64))
    expected = {"success_tilt_0_30deg": [1, 2], "success_tilt_30_60deg": [0, 2], "success_tilt_60_90deg": [1, 2],
                "success_start_near": [2, 3], "success_start_far": [0, 3], "position_at_end_cm": [6, 4],
                "rotation_at_end_deg": [150, 4], "position_paid": [36, 4], "rotation_paid": [8, 4]}
    drained = log.drain()
    assert tuple(drained) == log.TAGS == tuple(f"Metrics/goal/{name}" for name in expected)
    for name, pair in expected.items():
        assert drained[f"Metrics/goal/{name}"] == pytest.approx(pair, abs=2e-3), name
    assert all(pair == [0.0, 0.0] for pair in log.drain().values())


def test_the_tracker_binds_the_lift_row_after_the_final_hold():
    t = tracker(3)
    # Layout T: B0 (k 12), the final hold "B10" (k 22), the lift rows "11" (k 23) and "11.1" (k 24).
    bind_row(t, slice(None), torch.tensor([12, 22, 23]))
    assert [t.ladder.layout.rows[k - 1].name for k in (12, 22, 23, 24)] == ["B0", "B10", "11", "11.1"]
    # Only the lift rows (11 ... 11.8, 12) run the hold windows.
    assert t.lift.active.tolist() == [False, False, True]
    assert t.episode_contact_required.tolist() == [False, False, True]
    assert t.episode_course_level.tolist() == [12, 22, 23]
    bind_row(t, slice(None), torch.tensor([24, 24, 24]))
    assert t.lift.active.all() and not t.lift.strict.any()


def test_row_12_needs_the_object_within_the_band_of_its_goal_and_row_11_its_wider_tolerance():
    """Row 12's qualification needs the object within its tolerance (2 cm) of the goal on every tick, the goal fixed from the
    start; row 11's within its own (5 cm here). link8's height is no criterion."""
    for offset, inside in ((0.019, True), (-0.019, True), (0.021, False), (-0.021, False)):
        for strict in (True, False):
            state = make(rise=0.05, grasp=0.10, strict=strict)   # the goal at REST + 5 cm
            confirm_b10(state, height=0.10)                      # B10 confirmed with the object at rest
            assert steps(state, SETTLE, height=0.15 + offset, off_table=True) == (inside or not strict), (offset, strict)
            assert state.goal_error[0].tolist() == pytest.approx([abs(offset), 0.0], abs=1e-6)
    # B10 confirmed with the object 2 cm up (lifted before): the way from there is 3 cm.
    state = make(rise=0.05, strict=True)
    confirm_b10(state, height=0.12)
    assert state.goal_start_error[0].tolist() == pytest.approx([0.03, 0.0], abs=1e-6)
    assert not steps(state, SETTLE, height=0.18, off_table=True)
    assert steps(state, SETTLE, height=0.15, off_table=True)
    # The object slipped 3 cm down in the hand: link8 at its old height, the object out of the band.
    state = make(rise=0.05, strict=True)
    confirm_b10(state, height=0.10)
    assert not steps(state, SETTLE, height=0.15, off_table=True, object_height=REST + 0.02)
    state.reset()
    assert not state.lifted_off.item() and state.rise.item() == 0.0 and not state.interval_hold.item()
    assert state.hold_ticks.item() == 0 and not state.goal_start_error.any()


def test_the_qualification_runs_from_b10s_confirmation_at_the_final_bands_without_s2_or_p():
    """SPEC_final_split 1 with the user's 11-28 table support (LIFT_SUPPORT.md 0.4), the 12-02 removals (no C, no P,
    no contact condition - part 4: S2 is no condition) and the 12-11 qualification: every tick of a control interval
    after B10's confirmation, the canonical final grasp, the hand off the table, and the height; the
    object may rest on the table with its other end and the hand may hold it with fewer than two loaded fingers. One
    tick outside the bands fails only its own interval."""
    state = make(rise=0.01, active=False)
    assert not steps(state, SETTLE, height=0.11, off_table=True)   # before B10's confirmation nothing qualifies
    assert state.hold_ticks.item() == 0
    confirm_b10(state, height=0.10)
    assert steps(state, 1, height=0.11, off_table=False)            # the object's other end on the table: it qualifies
    assert steps(state, 1, height=0.11, off_table=True, possession=False)   # no S2: it qualifies all the same
    assert not steps(state, 1, height=0.11, off_table=True, hand_off=False)   # the hand side on the table
    tick(state, height=0.11, off_table=True, final=False)            # one tick outside the final bands
    for _ in range(STEP - 1):
        tick(state, height=0.11, off_table=True)
    assert not state.interval_hold.item()
    assert steps(state, 1, height=0.11, off_table=True)              # the next interval qualifies again


def test_a_moving_object_within_the_tolerances_qualifies():
    """The user 12-11 night (no steadiness condition: within the tolerances is the hold): a rise of 1 cm per control
    step through a 5 cm band counts every interval in the band, and so does an object jittering by 8 mm per tick."""
    state = make(rise=0.05)
    confirm_b10(state, height=0.10)
    held = []
    for k in range(3):
        for t in range(STEP):
            tick(state, height=0.10 + 0.01 * (k + (t + 1) / STEP), off_table=True)
        held.append(state.interval_hold.item())
    assert held == [True, True, True]
    state = make()
    confirm_b10(state, height=0.10)
    for i in range(SETTLE * STEP):
        tick(state, height=0.11 + (0.0, 0.004, -0.004)[i % 3], off_table=True)
    assert state.interval_hold.item() and state.hold_ticks.item() == SETTLE * STEP
    state = make()
    confirm_b10(state)
    half = math.radians(15.0)
    tick(state, quat=(math.sin(half), 0.0, 0.0, math.cos(half)))
    assert state.max_tilt_rad.item() == pytest.approx(math.radians(30.0), abs=1e-4)


def test_reset_clears_the_episode_but_keeps_the_course_columns():
    state = make(rise=0.04, n=2)
    confirm_b10(state, height=0.10)
    for _ in range(STEP):
        tick(state, height=0.13, off_table=True)
    state.reset(torch.tensor([0]))
    assert state.lifted_off.tolist() == [False, True] and state.hold_ticks.tolist() == [0, STEP]
    # The start's tensors stay (start_ladder writes them before the reset); the errors at B10 do not.
    assert state.active.all() and state.goal_pose_w[:, 2].tolist() == pytest.approx([REST + 0.04] * 2)
    assert state.goal_start_error.flatten().tolist() == pytest.approx([0.0, 0.0, 0.04, 0.0], abs=1e-6)
    observation = state.observation(torch.tensor([[0.60, 3.0], [0.01, 0.2]]), torch.tensor([0.0, 0.3]),
                                    torch.tensor([1, 4]), torch.tensor([1.0, 0.0]))
    assert observation.shape == (2, len(CRITIC_COLUMNS)) == (2, 11)
    column = CRITIC_COLUMNS.index("goal_position_at_start_over_unit")
    assert GOAL_UNIT_M == 0.20 and observation[:, column].tolist() == pytest.approx([0.0, 0.2], abs=1e-6)
    # Never cut (the user 12-25).
    column = CRITIC_COLUMNS.index("goal_position_over_unit")
    assert observation[:, column].tolist() == pytest.approx([3.0, 0.05], abs=1e-6)
    assert observation[:, CRITIC_COLUMNS.index("goal_rotation")].tolist() == pytest.approx([3.0, 0.2], abs=1e-6)
    assert observation[:, CRITIC_COLUMNS.index("slip_over_scale")].tolist() == pytest.approx([0.0, 10.0])
    # The counts over the hold's control intervals (4 at this 20 Hz step, 12 at 60 Hz).
    assert observation[:, CRITIC_COLUMNS.index("lift_row_count_fraction")].tolist() == [0.25, 1.0]
    assert observation[:, CRITIC_COLUMNS.index("strict_row_count_fraction")].tolist() == [0.0, 0.0]


def test_no_drop_ending_in_the_recipe_the_return_drop_charge_is_its_own_term():
    names = ("time_out", "hand_table_overload", "hand_object_overload", "object_out_of_bounds", "success")
    manager = SimpleNamespace(active_terms=names,
                              get_term_cfg=lambda name: SimpleNamespace(time_out=name == "time_out"))
    assert failure_term_names(manager) == ("hand_table_overload", "hand_object_overload", "object_out_of_bounds")
    cfg = KestrelEnvCfg()
    # No drop ending since 11-28 (LIFT_SUPPORT.md 0.5): out of bounds, the overloads and the time-out only.
    assert not hasattr(cfg.terminations, "lift_drop") and not hasattr(cfg.terminations, "object_dropped")
    assert not hasattr(cfg.rewards, "object_dropped")
    assert not hasattr(cfg.rewards, "lift_drop") and not hasattr(cfg.rewards, "lift_table_return_cost")
    # The return / drop charge (lift.py, the user 12-07): 1 money per event, its own term.
    assert cfg.rewards.lift_return_drop_cost.weight == -1.0
    assert not hasattr(cfg.rewards, "carried_weight_record") and not hasattr(cfg.rewards, "lift_height_progress")
    assert not hasattr(cfg.rewards, "lift_height_potential") and not hasattr(cfg.rewards, "lift_load_record")
    assert not hasattr(cfg.rewards, "table_unloading_progress") and not hasattr(cfg.rewards, "lift_certificate")
    # The goal's shaping (the user 11-30, 12-27): the best-so-far position and rotation errors (best_progress.py), one term,
    # a counted term of the fall claw-back; no per-step level, no success bonus.
    from manipulation.tasks.kestrel.task.mdp.rewards import FALL_CLAWBACK_UNCOUNTED

    goal = cfg.rewards.object_goal_progress
    assert goal.weight == 1.0 and goal.params == {"term": "object_goal_progress"}
    assert "object_goal_progress" not in FALL_CLAWBACK_UNCOUNTED
    assert not hasattr(cfg.rewards, "lift_height_level") and not hasattr(cfg.rewards, "lift_success_bonus")


def test_the_set_down_edge_releases_the_slip_once_per_rest_and_changes_no_row_and_charges_nothing():
    """The user 12-11 (the put-back's detector, its return to row 11 removed): after B10's confirmation (a lift row),
    the object's table reaction above 0.1 N with every hand body's object force at most SET_DOWN_HAND_FORCE_N on every
    tick of SET_DOWN_WINDOW_S (12 ticks) releases the slip's reference once - the run saturates, an uninterrupted rest
    releases nothing more, the next observation takes the reference again; a hand force above it restarts the run, and
    a new rest releases again. Below the lift rows, in the air or with the hand on the object nothing happens. The
    rows and the errors at B10 stay; nothing is charged."""
    assert (SET_DOWN_HAND_FORCE_N, SET_DOWN_WINDOW_S) == (0.1, 0.05)
    state = make(rise=0.10, active=False)
    assert state.set_down_window == STEP
    here = torch.tensor([[0.05, 0.0, 0.10]])
    for _ in range(3 * STEP):                         # before B10's confirmation: no run
        tick(state, off_table=False, hand_force=0.0)
    assert state.rest_ticks.item() == 0
    confirm_b10(state, height=0.10)
    state.slip(here)                                  # the first observation of the lift takes the reference
    assert state.slip_referenced.item()
    for _ in range(STEP - 1):
        tick(state, off_table=False, hand_force=0.0)
    tick(state, off_table=False, hand_force=0.2)      # one hand body above 0.1 N: the run restarts
    for _ in range(STEP - 1):
        tick(state, off_table=False, hand_force=0.0)
    assert state.slip_referenced.item() and state.rest_ticks.item() == STEP - 1
    tick(state, off_table=False, hand_force=0.1)      # at the limit: the run's 12th tick, the edge
    assert not state.slip_referenced.item() and state.rest_ticks.item() == STEP
    assert state.active.item() and not state.strict.item() and state.step_charge.item() == 0.0
    assert state.goal_start_error[0].tolist() == pytest.approx([0.10, 0.0], abs=1e-6)
    state.slip(here)                                  # retaken at the next observation
    for _ in range(3 * STEP):                         # still resting: no second release
        tick(state, off_table=False, hand_force=0.0)
        assert state.slip_referenced.item() and state.rest_ticks.item() == STEP
    tick(state, off_table=True, hand_force=1.0)       # picked up, set down again: a new rest releases again
    for _ in range(STEP):
        tick(state, off_table=False, hand_force=0.0)
    assert not state.slip_referenced.item() and state.events.sum().item() == 0.0
    for off_table, hand_force, active in ((True, 0.0, True), (False, 1.0, True), (False, 0.0, False)):
        state = make(active=active)
        state.slip_referenced.fill_(True)
        for _ in range(3 * STEP):
            tick(state, off_table=off_table, hand_force=hand_force)
        assert state.slip_referenced.item() and state.rest_ticks.item() == 0, (off_table, hand_force, active)


def test_the_slip_is_the_palm_frame_displacement_since_the_first_observation_of_the_lift():
    """The critic's slip (the drop rule (b)'s quantity, a termination until 11-28): 0 below the lift rows; the first
    call after B10's confirmation takes the reference, later ones measure the distance from it; a set-down edge
    releases it, the next call takes a new one."""
    state = make(active=False)
    here, moved = torch.tensor([[0.05, 0.0, 0.10]]), torch.tensor([[0.05, 0.03, 0.10]])
    assert state.slip(moved).item() == 0.0
    confirm_b10(state, height=0.10)
    assert state.slip(here).item() == 0.0
    assert state.slip(moved).item() == pytest.approx(0.03, abs=1e-6)
    for _ in range(STEP):
        tick(state, off_table=False, hand_force=0.0)
    assert not state.slip_referenced.item()
    assert state.slip(moved).item() == 0.0 and state.slip(here).item() == pytest.approx(0.03, abs=1e-6)

"""The lift of Kestrel (task/course/lift.py): the drawn rise, the object's exact height target and the
actor's command, the carry and the object's height error at every row (two-sided, the best-so-far shaping's quantity),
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
    FINAL_STAGE_TICK, FINAL_STRICT_TICK, LIFT_TARGET_HEIGHT_RANGE_M, TICKS_PER_LEVEL)
from manipulation.tasks.kestrel.task.course.tolerances import LIFT_FULL_RISE_M, final_stage_mask
from manipulation.tasks.kestrel.task.env_cfg import KestrelEnvCfg
from manipulation.tasks.kestrel.core.constants import DECIMATION
from manipulation.tasks.kestrel.core.task_state.tracker import duration_to_physics_steps
from manipulation.tasks.kestrel.task.course.lift import (
    CRITIC_COLUMNS, LIFT_CARRY_WINDOW_S, LIFT_HEIGHT_BAND_M, SET_DOWN_HAND_FORCE_N,
    SET_DOWN_WINDOW_S, LiftState)
from tests.kestrel.task.test_contract import tracker
from tests.kestrel.task.ladder_helpers import bind_level, bind_row, lift_band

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
    """A state whose episodes have the lift command ``rise`` (chosen in place of the draw), link8's grasp height
    ``grasp`` (the ticks' default end-effector height 10 cm is the grasp on the table) and the robot base at REST, its
    target and command REST + rise (T = the base + H; the object rests at REST, so a full lift rises ``rise``);
    ``active``: a lift row (B10 confirmed: the qualification and the set-down edge), else a row below them; ``strict``:
    row 12. A 20 Hz control step (STEP ticks; test_lift_rate.py has 60 Hz): an interval qualifies where its 12 ticks do;
    the object ring spans HOLD + 1 ticks (full after 5 steps)."""
    state = LiftState(n, "cpu", DT, hold_steps=HOLD, carry_ticks=STEP, control_ticks=STEP)
    lift_band(state, slice(None), torch.full((n,), active), torch.full((n,), strict))
    state.step_rise[:] = rise
    state.grasp_height[:] = grasp
    state.bind_targets(torch.arange(n), torch.full((n,), REST))
    return state


def confirm_b10(state, ids=None, height=0.10, object_height=None, quat=(0.0, 0.0, 0.0, 1.0)):
    """The control boundary that confirms B10 (the ladder event, test_ladder.py): the lift row 11 bound (``active``)
    and start_lift's record - the rise T - z_obj there, the palm orientation, the time - for the episodes ``ids``
    (default all); the object's world z ``object_height`` (default: moving with link8 at ``height``). The qualification
    runs from the next tick."""
    n = state.active.numel()
    started = torch.ones(n, dtype=torch.bool) if ids is None else torch.as_tensor(ids, dtype=torch.bool)
    if object_height is None:
        object_height = torch.as_tensor(height, dtype=torch.float32) - state.grasp_height + REST
    state.active |= started
    state.start_lift(started, torch.as_tensor(object_height, dtype=torch.float32).expand(n),
                     torch.tensor(quat).expand(n, 4))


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
         final=None, object_height=None, window_band=0.05, hand_off=True, hand_force=1.0, arm_force=0.0):
    """One physics tick; link8 at ``height``, ``final``: the grasp also at the
    canonical final bands (row 12's; default: whenever held); ``object_height``: the object's world z (default: moving
    with link8, REST at the grasp height)."""
    n = state.active.numel()

    def b(value):
        return torch.as_tensor(value, dtype=torch.bool).expand(n)

    def f(value):
        return torch.as_tensor(value, dtype=torch.float32).expand(n)

    if object_height is None:
        object_height = f(height) - state.grasp_height + REST
    state.update(final_grasp_held=b(held if final is None else final),
                 window_grasp_held=b(held if final is None else final), window_height_band=f(window_band),
                 hand_off_table=b(hand_off), possession=b(possession), running=b(running), base_height=f(height), object_height=f(object_height),
                 base_quat=torch.tensor(quat).expand(n, 4),
                 object_table_contact=b(not off_table), table_force_n=f(table_force),
                 weight_n=f(weight), hand_object_force_n=f(hand_force), arm_object_force_n=f(arm_force))


def test_the_final_stage_mask_is_bands_11_and_12():
    ticks = (0, 8 * 1024, STAGE10_TICK, FINAL_STAGE_TICK, FINAL_STRICT_TICK)
    levels = torch.tensor([t / TICKS_PER_LEVEL for t in ticks])
    assert final_stage_mask(levels).tolist() == [False, False, False, True, True]
    assert not final_stage_mask(torch.tensor([math.nan])).item()


def test_every_episode_of_every_stage_draws_its_height():
    n = 4000
    state = LiftState(n, "cpu", DT, hold_steps=HOLD, carry_ticks=STEP, control_ticks=STEP)
    torch.manual_seed(0)
    lift_band(state, slice(None), torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool))
    first = state.step_rise.clone()
    assert first.min().item() >= 0.25 and first.max().item() <= 0.35
    # Uniform over 25-35 cm above the base (the user 11-30: T above the highest valid near start): mean 30 cm, a third
    # of the episodes in each third.
    assert LIFT_TARGET_HEIGHT_RANGE_M == (0.25, 0.35)
    assert first.mean().item() == pytest.approx(0.30, abs=0.004)
    thirds = torch.histc(first, bins=3, min=0.25, max=0.35) / first.numel()
    assert (thirds - 1 / 3).abs().max().item() < 0.03
    lift_band(state, slice(None), torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool))
    second = state.step_rise.clone()
    assert (first != second).float().mean().item() > 0.99      # every lane's next episode draws again
    # A reset keeps the course columns; a partial binding touches only its envs.
    state.reset()
    assert torch.equal(state.step_rise, second) and state.active.all()
    ids = torch.tensor([5, 20, n - 1])
    lift_band(state, ids, torch.tensor([False, True, True]), torch.tensor([False, False, True]))
    assert state.active[ids].tolist() == [False, True, True]
    untouched = torch.ones(n, dtype=torch.bool)
    untouched[ids] = False
    assert torch.equal(state.step_rise[untouched], second[untouched])


def test_the_tracker_binds_the_lift_row_after_the_final_hold():
    t = tracker(3)
    # Layout T: B0 (k 12), the final hold "B10" (k 22), the lift rows "11" (k 23) and "11.2" (k 24).
    bind_row(t, slice(None), torch.tensor([12, 22, 23]))
    assert [t.ladder.layout.rows[k - 1].name for k in (12, 22, 23, 24)] == ["B0", "B10", "11", "11.2"]
    # Only the lift rows (11 ... 11.8, 12) run the hold windows; every episode draws a height (the actor's command).
    assert t.lift.active.tolist() == [False, False, True]
    assert ((t.lift.step_rise >= 0.20) & (t.lift.step_rise <= 0.35)).all()
    assert t.episode_contact_required.tolist() == [False, False, True]
    assert t.episode_course_level.tolist() == [12, 22, 23]
    bind_row(t, slice(None), torch.tensor([24, 24, 24]))
    assert t.lift.active.all() and not t.lift.strict.any()


def _lift_command(state, measured_z, true_z):
    """observations.LiftCommand over ``state`` with the height ``measured_z`` of the object pose the actor reads and the simulated one
    ``true_z`` (N,) (callables: read at every call)."""
    from manipulation.tasks.kestrel.task.mdp.observations import LiftCommand

    def pose():
        value = torch.zeros(len(state.step_rise), 7)
        value[:, 2] = measured_z()
        value[:, 6] = 1.0
        return value

    command = LiftCommand.__new__(LiftCommand)

    class Tracker:
        lift = state
        lift_object_height_m = property(lambda self: true_z())

    command._tracker = Tracker()
    command._kernel = None
    command._sensors = SimpleNamespace(object_frame_pose_w=lambda measured=True: pose())
    return command


def test_the_lift_command_is_the_base_relative_target_minus_the_measured_height():
    """The actor's one lift column (observations.LiftCommand; the user 11-28, LIFT_SUPPORT.md 0.1 / 0.2): (T - its own
    noisy object height) / LIFT_FULL_RISE_M (30 cm); T = the episode's robot base height + H (the
    user 11-30: "用基座高度这样相对固定", "为什么不 T = 基座 + U(20, 35) cm"), bound at the start and fixed for the episode - the
    actor's noisy reading never anchors it; B10's confirmation only records the rise T - z_obj there from the TRUE
    height (the height record's normaliser; C's until 12-02); the critic's true copy reads the simulated height against
    the same T. Later ticks keep the rise; a new episode's start binds T again."""
    assert LIFT_FULL_RISE_M == 0.30
    state = make(rise=0.04, n=2, active=False)
    state.step_rise[:] = torch.tensor([0.12, 0.25])
    state.bind_targets(torch.arange(2), torch.tensor([0.80, 0.70]))
    true_z = torch.tensor([0.80, 0.70])
    noisy = torch.tensor([0.005, -0.004])
    command = _lift_command(state, lambda: true_z + noisy, lambda: true_z)

    def column(measured=True):
        return command(None, measured=measured)[:, 0]

    target = torch.tensor([0.80, 0.70]) + state.step_rise
    assert column().tolist() == pytest.approx(((target - true_z - noisy) / 0.30).tolist(), abs=1e-6)
    assert column(False).tolist() == pytest.approx(((target - true_z) / 0.30).tolist(), abs=1e-6)
    for _ in range(STEP):                                       # on the table, before B10's confirmation
        tick(state, object_height=true_z)
    true_z = torch.tensor([0.83, 0.70])
    confirm_b10(state, ids=[True, False], object_height=true_z)  # B10 confirmed (environment 0), the object 3 cm up
    assert state.active.tolist() == [True, False]
    assert state.height_target.tolist() == pytest.approx([0.80 + 0.12, 0.70 + 0.25])     # T unchanged
    assert state.c_rise.tolist() == pytest.approx([0.80 + 0.12 - 0.83, 0.0], abs=1e-6)  # the rise from B10
    assert column().tolist() == pytest.approx([(0.09 - 0.005) / 0.30, (0.25 + 0.004) / 0.30], abs=1e-6)
    assert column(False).tolist() == pytest.approx([0.09 / 0.30, 0.25 / 0.30], abs=1e-6)
    # Lifted 10 cm: T and the rise stay.
    true_z = torch.tensor([0.93, 0.70])
    steps(state, 1, object_height=true_z, off_table=True)
    assert state.height_target.tolist() == pytest.approx([0.80 + 0.12, 0.70 + 0.25])
    assert state.c_rise.tolist() == pytest.approx([0.09, 0.0], abs=1e-6)                 # kept
    # Never cut (user 12-25): 60 cm above T reads -2, 1 m below it 3.33.
    true_z = torch.tensor([0.80 + 0.12 + 0.60, 0.70 + 0.25 - 1.0])
    noisy = torch.zeros(2)
    assert column(False).tolist() == pytest.approx([-2.0, 1.0 / 0.30])
    # A new episode: the start binds T again on its own base (here 1 cm lower: the table-height draw), the rise cleared.
    state.reset(torch.tensor([0]))
    state.bind_targets(torch.tensor([0]), torch.tensor([0.79]))
    assert state.height_target[0].item() == pytest.approx(0.79 + 0.12) and state.c_rise[0].item() == 0.0


def test_row_12_needs_the_object_within_the_band_of_its_target_and_row_11_its_wider_tolerance():
    """Row 12's qualification needs |z_obj - target| <= LIFT_HEIGHT_BAND_M (1.5 cm since 11-28) on every tick, the
    target the base + H fixed from the start (the user 11-30; until then z_obj(C) + dH); row 11's within its own
    tolerance (5 cm here). link8's height is no criterion."""
    assert LIFT_HEIGHT_BAND_M == 0.015
    for offset, inside in ((0.014, True), (-0.014, True), (0.016, False), (-0.016, False)):
        for strict in (True, False):
            state = make(rise=0.05, grasp=0.10, strict=strict)   # target REST + 5 cm
            confirm_b10(state, height=0.10)                      # B10 confirmed with the object at rest
            assert state.height_target.item() == pytest.approx(REST + 0.05, abs=1e-6)
            assert steps(state, SETTLE, height=0.15 + offset, off_table=True) == (inside or not strict), (offset, strict)
            assert state.height_error.item() == pytest.approx(abs(offset), abs=1e-6)
    # B10 confirmed with the object 2 cm up (lifted before): the target stays, the rise from there is 3 cm.
    state = make(rise=0.05, strict=True)
    confirm_b10(state, height=0.12)
    assert state.height_target.item() == pytest.approx(REST + 0.05, abs=1e-6)
    assert state.c_rise.item() == pytest.approx(0.03, abs=1e-6)
    assert not steps(state, SETTLE, height=0.17, off_table=True)
    assert steps(state, SETTLE, height=0.15, off_table=True)
    # The object slipped 2 cm down in the hand: link8 at its old height, the object out of the band.
    state = make(rise=0.05, strict=True)
    confirm_b10(state, height=0.10)
    assert not steps(state, SETTLE, height=0.15, off_table=True, object_height=REST + 0.03)
    state.reset()
    assert not state.lifted_off.item() and state.rise.item() == 0.0 and not state.interval_hold.item()
    assert state.hold_ticks.item() == 0
    assert state.height_target.item() == pytest.approx(REST + 0.05, abs=1e-6)   # the start's, kept by the reset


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
    assert state.active.all() and state.step_rise.tolist() == pytest.approx([0.04, 0.04])
    # The start's tensors stay (start_ladder writes them before the reset); the rise from B10 does not.
    assert state.height_target.tolist() == pytest.approx([REST + 0.04] * 2)
    assert state.c_rise.tolist() == pytest.approx([0.0, 0.04], abs=1e-6)
    observation = state.observation(torch.tensor([REST, REST + 0.03]), torch.tensor([0.0, 0.3]), torch.tensor([1, 4]))
    assert observation.shape == (2, len(CRITIC_COLUMNS)) == (2, 8)
    column = CRITIC_COLUMNS.index("episode_rise_over_full")
    assert observation[:, column].tolist() == pytest.approx([0.04 / 0.30] * 2)
    column = CRITIC_COLUMNS.index("object_remaining_over_full")
    assert observation[:, column].tolist() == pytest.approx([0.04 / 0.30, 0.01 / 0.30], abs=1e-6)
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
    # The height's shaping (the user 11-30): experiment 2's best-so-far |z - T| (best_progress.py), its own term, a
    # counted term of the fall claw-back; no per-step level, no success bonus.
    from manipulation.tasks.kestrel.task.mdp.rewards import FALL_CLAWBACK_UNCOUNTED

    height = cfg.rewards.height_progress
    assert height.weight == 1.0 and height.params == {"term": "height_progress"}
    assert "height_progress" not in FALL_CLAWBACK_UNCOUNTED
    assert not hasattr(cfg.rewards, "lift_height_level") and not hasattr(cfg.rewards, "lift_success_bonus")


def test_the_set_down_edge_releases_the_slip_once_per_rest_and_changes_no_row_and_charges_nothing():
    """The user 12-11 (the put-back's detector, its return to row 11 removed): after B10's confirmation (a lift row),
    the object's table reaction above 0.1 N with every hand body's object force at most SET_DOWN_HAND_FORCE_N on every
    tick of SET_DOWN_WINDOW_S (12 ticks) releases the slip's reference once - the run saturates, an uninterrupted rest
    releases nothing more, the next observation takes the reference again; a hand force above it restarts the run, and
    a new rest releases again. Below the lift rows, in the air or with the hand on the object nothing happens. The
    rows, T and the rise stay; nothing is charged."""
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
    assert state.height_target.item() == pytest.approx(REST + 0.10, abs=1e-6)
    assert state.c_rise.item() == pytest.approx(0.10, abs=1e-6)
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

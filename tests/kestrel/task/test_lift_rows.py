"""The lift phase of the prepared BSF clamp version (the user 11-27): no lift-off row P; B3's airborne lift rows 11, 11.1 ..
11.8 (the palm band and, since 12-02, the pad band final + (1 - alpha) (loose - final), alpha 0 ... 8 / 9, the object's
position and rotation errors from its goal within one ruler's stages 1 .. 9 since 12-27, the hand off the table - the object
may rest on it -, no contact condition since 12-02, strictly sequential, 15 each) before row 12 (the ruler's last stage, 2 cm
and 10 deg, the final band, 100), each over 12 qualifying control intervals counted over the episode (the user 12-11) - the
layouts, the bands against B3's formula, the ruler, the qualification's grasp and goal rules, the sequential passes and the
payments."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.task.course import ladder
from manipulation.tasks.kestrel.task.course.lift import LiftState
from manipulation.tasks.kestrel.task.state.task_state import (KestrelTaskState,
                                                               KestrelTaskStateCfg,
                                                               course_tolerance_bounds)
from tests.kestrel.task.ladder_helpers import goal_band, shifted
from tests.kestrel.task.test_ladder import _inputs, _state, _step
from tests.kestrel.task.test_ladder_event import _tracker

BOUNDS = course_tolerance_bounds(KestrelTaskStateCfg())
LIFT_NAMES = ["11", "11.1", "11.2", "11.3", "11.4", "11.5", "11.6", "11.7", "11.8"]


def _b3_band(alpha, final, loose):
    """B3's airborne_hold_bands (2a03b80b course/tolerances.py): final + keep (loose - final), keep = 1 - alpha in
    float32 (there 1 - level / levels of a float32 tensor)."""
    keep = 1.0 - torch.tensor(alpha, dtype=torch.float32)
    return float(final + keep * (loose - final))


@pytest.mark.parametrize("name,K", (("T", 32),))
def test_the_layouts_run_the_final_hold_then_the_nine_lift_rows_and_12(name, K):
    layout = ladder.ladder_layout(name, BOUNDS)
    # The user's 12-02 bands (part 5) in nine even steps: the palm 5 cm / 30 deg and the pads' worst way 3 cm / angle 50 deg
    # to row 12's final 2 cm / 10 deg and 2 cm / 25 deg.
    assert (BOUNDS.final_position_m, BOUNDS.final_node_position_m) == (0.02, 0.02)
    assert (math.degrees(BOUNDS.final_rotation_rad), math.degrees(BOUNDS.final_node_rotation_rad)) == pytest.approx(
        (10.0, 25.0))
    lift = layout.rows[layout.final_hold_row:]
    assert len(lift) == 10
    left = [1.0 - k / 9.0 for k in range(10)]
    assert [row.window_position_m for row in lift] == pytest.approx([0.02 + 0.03 * x for x in left], abs=1e-8)
    assert [math.degrees(row.window_rotation_rad) for row in lift] == pytest.approx([10 + 20 * x for x in left], abs=1e-5)
    assert [row.window_pad_way_m for row in lift] == pytest.approx([0.02 + 0.01 * x for x in left], abs=1e-8)
    assert [math.degrees(row.window_pad_angle_rad) for row in lift] == pytest.approx([25 + 25 * x for x in left], abs=1e-5)
    names = [row.name for row in layout.rows]
    assert layout.K == K and "P" not in names and "lift_off" not in ladder.ROW_KINDS
    final = layout.final_hold_row
    assert names[final:] == LIFT_NAMES + ["12"] and layout.lift_rows == tuple(range(final + 1, final + 10))
    assert layout.lift_row == final + 1 and layout.strict_row == K and layout.strict_from_h == K - 1
    # Bands per row: B3's formula at alpha 0 ... 8 / 9.
    for alpha, row in zip(ladder.LIFT_ROW_ALPHAS, layout.rows[final:final + 9], strict=True):
        assert row.kind == "lift" and row.lift_active and not row.lift_strict and row.kept
        assert row.window_position_m == _b3_band(alpha, BOUNDS.final_position_m, 0.05)
        assert row.window_rotation_rad == _b3_band(alpha, BOUNDS.final_rotation_rad, math.radians(30.0))
        # The pads from row 12's final pad band (float32-rounded, as the layout's own final band).
        final_pads = layout.rows[-1].window_pad_way_m, layout.rows[-1].window_pad_angle_rad
        assert row.window_pad_way_m == _b3_band(alpha, final_pads[0], 0.03)
        assert row.window_pad_angle_rad == _b3_band(alpha, final_pads[1], math.radians(50.0))
    strict = layout.rows[-1]
    assert strict.window_position_m == strict.palm_position_m == float(torch.tensor(BOUNDS.final_position_m))
    assert strict.window_pad_way_m == float(torch.tensor(BOUNDS.final_node_position_m))


def test_the_ruler_of_the_goal_errors_and_what_its_ten_stages_pay():
    """The user 12-27: one ruler for every episode, from 40 cm and 180 deg geometrically to 2 cm and 10 deg - the tolerances
    of rows 11, 11.1 .. 11.8 and 12 on the object's position and rotation errors from its goal; every stage pays 15, 12 its
    100. Below the lift rows no goal is judged (their columns carry the last stage's)."""
    layout = ladder.ladder_layout("T", BOUNDS)
    lift = layout.rows[layout.final_hold_row:]
    position = [29.6, 22.0, 16.3, 12.1, 8.9, 6.6, 4.9, 3.6, 2.7, 2.0]
    rotation = [134.8, 101.0, 75.6, 56.6, 42.4, 31.8, 23.8, 17.8, 13.4, 10.0]
    assert [round(100 * row.window_goal_position_m, 1) for row in lift] == position
    assert [round(math.degrees(row.window_goal_rotation_rad), 1) for row in lift] == rotation
    for k, row in enumerate(lift, start=1):
        assert row.window_goal_position_m == pytest.approx(0.02 * 20.0 ** (1.0 - k / 10.0), rel=1e-6)
        assert row.window_goal_rotation_rad == pytest.approx(math.radians(10.0) * 18.0 ** (1.0 - k / 10.0), rel=1e-6)
    table = layout.table("cpu")
    assert torch.equal(table.window_goal_position_m, torch.tensor([row.window_goal_position_m for row in layout.rows]))
    assert torch.equal(table.window_goal_rotation_rad, torch.tensor([row.window_goal_rotation_rad for row in layout.rows]))
    assert all((row.window_goal_position_m, row.window_goal_rotation_rad) == ladder.goal_band(10)
               for row in layout.rows[:layout.final_hold_row])
    pays = [row.units * ladder.ROW_PAYMENT for row in lift]
    assert pays == [15.0] * 9 + [0.0] and ladder.STRICT_ROW_TOTAL == 100.0
    assert layout.record()["goal_ruler"] == [list(ladder.goal_band(k)) for k in range(1, 11)]


def test_the_band_function_at_alpha_0_half_and_1_is_b3s():
    for alpha in (0.0, 0.5, 1.0):
        position, rotation = ladder.airborne_band(alpha, BOUNDS.final_position_m, BOUNDS.final_rotation_rad)
        assert position == _b3_band(alpha, BOUNDS.final_position_m, ladder.AIRBORNE_LOOSE_POSITION_M)
        assert rotation == _b3_band(alpha, BOUNDS.final_rotation_rad, ladder.AIRBORNE_LOOSE_ROTATION_RAD)
    assert ladder.airborne_band(0.0, 0.02, 0.1)[0] == pytest.approx(0.05)
    assert ladder.airborne_band(0.5, 0.02, 0.1)[0] == pytest.approx(0.035)
    assert ladder.airborne_band(1.0, 0.02, 0.1)[0] == pytest.approx(0.02)
    assert ladder.airborne_pad_band(0.0, 0.02, math.radians(25.0)) == pytest.approx((0.03, math.radians(50.0)))
    assert ladder.airborne_pad_band(1.0, 0.02, math.radians(25.0)) == pytest.approx((0.02, math.radians(25.0)))
    with pytest.raises(ValueError, match="loose pad band"):
        ladder.airborne_pad_band(0.0, 0.04, math.radians(25.0))

def test_the_lift_rows_pass_in_order_on_12_qualifying_intervals_each_15_then_12_pays_100():
    """From the final hold (h = k_final) every qualifying interval counts the current row: 11, 11.1, ..., 11.8 pass after
    12 each (15 each through pay_holds), then 12 (100) - the success at the 120th; an interval at a row below 11 or with
    the lift inactive counts nothing."""
    layout = ladder.ladder_layout("T", BOUNDS)
    table = layout.table("cpu")
    state, _ = _state(n=1, h0=layout.final_hold_row, source=ladder.START_SOURCE_POOL)
    rows, paid, finals = [], 0.0, []
    for _ in range(10 * 12):
        inputs = _inputs(1, active=True, hold=True)
        _step(state, table, inputs)
        state.pay_holds(inputs.failed)
        rows.append(int(state.h[0]))
        finals.append(bool(state.step_final[0]))
        paid += float(state.step_payment[0]) * ladder.ROW_PAYMENT
    final = layout.final_hold_row
    assert rows[11::12] == [*range(final + 1, final + 10), layout.K]
    assert rows[10::12] == [*range(final, final + 10)]
    assert finals == [False] * 119 + [True]
    assert paid == pytest.approx(15.0 * 9 + 100.0, abs=1e-3)
    # Nothing below row 11 (a final-hold row still counting) or without the lift active.
    state, _ = _state(n=1, h0=final - 1, source=ladder.START_SOURCE_POOL)
    _step(state, table, _inputs(1, active=True, hold=True))
    assert int(state.h[0]) == final - 1 and float(state.step_payment[0]) == 0.0 and not state.c[0, final:].any()
    state, _ = _state(n=1, h0=final + 2, source=ladder.START_SOURCE_POOL)
    _step(state, table, _inputs(1, active=False, hold=True))
    assert int(state.h[0]) == final + 2 and not state.c[0, final:].any()


@pytest.mark.parametrize("fused", (False, True))
def test_every_lift_row_counts_its_own_intervals(fused):
    """A pass moves the count to the next row, which starts at 0 (its streak too); the passed row keeps 12 (the
    critic's count columns read the new row's); until 12-11 a pass restarted the windows' runs."""
    t = _tracker(3, fused=fused, seed=9)
    rows = t.ladder.layout
    for value in (t.safety.current_table_contacting, t.safety.severe_table_collision_latched,
                  t.safety.excessive_object_contact_latched, t.lifecycle.drop_latched):
        value.fill_(False)
    for name in t._env.termination_manager.values:
        t._env.termination_manager.values[name].fill_(False)
    # h at 11 (11.1 current), at 11.1 (11.2 current, one interval short) and at 11.8 (12 current, one short).
    h = torch.tensor([rows.lift_row, rows.lift_row + 1, rows.strict_row - 1])
    t.ladder.start(torch.arange(3), h, ladder.START_SOURCE_POOL)
    t.bind_row(torch.arange(3))
    t.ladder.c[0, rows.lift_row] = 11
    t.ladder.c[1, rows.lift_row + 1] = 10
    t.ladder.c[2, rows.strict_row - 1] = 10
    t.ladder.hold_best.copy_(t.ladder.c)
    t.ladder.lift_streak.copy_(torch.tensor([11, 10, 3]))
    t.lift.interval_hold.fill_(True)
    t.ladder_step()
    assert t.ladder.h.tolist() == [rows.lift_row + 1, rows.lift_row + 1, rows.strict_row - 1]
    assert t.ladder.lift_count().tolist() == [0, 11, 11] and t.ladder.lift_streak.tolist() == [0, 11, 4]
    assert t.ladder.c[0, rows.lift_row].item() == 12 and float(t.ladder.step_payment[0]) == pytest.approx(1 / 12)
    assert not t.ladder.step_final.any()


def _grasp_tracker(level, position, rotation, way=0.01, angle=0.1):
    t = object.__new__(KestrelTaskState)
    layout = ladder.ladder_layout("T", BOUNDS)
    t._ladder_table, t._course_tolerance_bounds = layout.table("cpu"), BOUNDS
    t.episode_course_level = torch.tensor([level])
    t.target_metrics_valid = torch.tensor([True])
    t.target_position_error_m, t.target_rotation_error_rad = torch.tensor([position]), torch.tensor([rotation])
    t.target_node_way_max_m, t.target_node_angle_max_rad = torch.tensor([way]), torch.tensor([angle])
    return t, layout


def test_the_window_grasp_reads_the_rows_airborne_palm_and_pad_bands_and_no_contact():
    layout = ladder.ladder_layout("T", BOUNDS)
    row11, row118, row12 = layout.lift_row, layout.strict_row - 1, layout.strict_row
    # The palm 3 cm / 15 deg off: inside row 11's loose band (5 cm / 30 deg), outside 11.8's (2.3 cm / 12 deg) and 12's.
    for level, inside in ((row11, True), (row118, False), (row12, False)):
        t, _ = _grasp_tracker(level, 0.03, math.radians(15.0))
        assert bool(t.lift_window_grasp_now[0]) is inside
    # The pads at the row's own band (12-02): 2.5 cm / 45 deg inside row 11's (3.0 cm / 50 deg), outside 11.8's
    # (2.1 cm / 28 deg); 3.1 cm outside row 11's.
    for level, way, angle, inside in ((row11, 0.025, 45.0, True), (row118, 0.025, 10.0, False),
                                      (row118, 0.01, 35.0, False), (row11, 0.031, 10.0, False)):
        t, _ = _grasp_tracker(level, 0.0, 0.0, way=way, angle=math.radians(angle))
        assert bool(t.lift_window_grasp_now[0]) is inside, (level, way, angle)
    # An invalid state never holds.
    t, _ = _grasp_tracker(row11, 0.0, 0.0)
    t.target_metrics_valid = torch.tensor([False])
    assert not bool(t.lift_window_grasp_now[0])


def test_the_window_grasps_hold_with_one_loaded_finger_pushing_against_its_reference_rows():
    """Parts 3 and 4 (the user 12-02: no C0, no direction condition, no S2 in the windows): a grasp inside the bands
    holds the lift rows' and row 12's window grasp with a single loaded finger whose push disagrees with its reference
    rows (direction score -0.9) and without physical S2 - the windows read the palm and pad bands only."""
    layout = ladder.ladder_layout("T", BOUNDS)
    for level in (layout.lift_row, layout.strict_row):
        t, _ = _grasp_tracker(level, 0.005, math.radians(2.0))
        t.current_contact_signature = torch.tensor([[False, True, False, False, False]])
        t.current_side_realized = torch.zeros(1, 5, dtype=torch.bool)
        t.current_direction_score = torch.tensor([[0.0, -0.9, 0.0, 0.0, 0.0]])
        t.current_direction_valid = t.current_contact_signature.clone()
        t.current_possession = torch.tensor([False])
        t.final_pose_eligible, t._reference_valid = torch.tensor([True]), torch.tensor([True])
        assert bool(t.lift_window_grasp_now[0]) and bool(t.final_grasp_now[0]), level


def _lift(n=1):
    """A lift row."""
    lift = LiftState(n, "cpu", 1.0 / 240.0, hold_steps=48, carry_ticks=12, control_ticks=4)
    lift.active.fill_(True)
    return lift


def _tick(lift, distance, *, window_band, turn=0.0, hand_off=True, window_grasp=True, final_grasp=True, on_table=False,
          possession=True):
    n = lift.active.shape[0]
    ones, zeros = torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
    lift.update(final_grasp_held=ones if final_grasp else zeros,
                window_grasp_held=ones if window_grasp else zeros, window_goal_band=goal_band(*window_band, n=n),
                hand_off_table=ones if hand_off else zeros, possession=ones if possession else zeros, running=ones,
                base_height=torch.zeros(n), goal_error=shifted(torch.full((n,), distance), turn), base_quat=torch.tensor(
                    [[0.0, 0.0, 0.0, 1.0]] * n),
                object_table_contact=ones if on_table else zeros,
                table_force_n=torch.zeros(n), weight_n=torch.ones(n), hand_object_force_n=torch.ones(n),
                arm_object_force_n=torch.zeros(n))


def _row_band(name):
    """The goal tolerances (p [m], r [rad]) of the lift row ``name``."""
    row = next(row for row in ladder.ladder_layout("T", BOUNDS).rows if row.name == name)
    return row.window_goal_position_m, row.window_goal_rotation_rad


@pytest.mark.parametrize("name", ("11", "11.4", "12"))
def test_a_tick_qualifies_only_with_both_goal_errors_the_hand_off_the_table_and_the_rows_grasp(name):
    """The user 12-27: the position error AND the rotation error within the row's tolerances, at row 12 2 cm and 10 deg -
    one of them alone does not qualify, but counts in its own run (the log); the hand on the table qualifies none, the object
    resting on it all (11-28); an interval qualifies where all 4 of its ticks do (interval_hold), whatever came before."""
    band = position, rotation = _row_band(name)
    strict = name == "12"
    lift = _lift()
    lift.strict.fill_(strict)
    for p, r, both in ((0.99, 0.99, True), (1.01, 0.5, False), (0.5, 1.01, False), (0.0, 0.0, True), (math.nan, 0.0, False),
                       (0.0, math.nan, False)):
        for value in (lift.hold_ticks, lift.goal_ticks):
            value.zero_()
        _tick(lift, p * position, turn=r * rotation, window_band=band)
        assert int(lift.hold_ticks[0]) == int(both), (p, r)
        assert lift.goal_ticks[0].tolist() == [int(p <= 1.0), int(r <= 1.0)], (p, r)
    _tick(lift, 0.0, window_band=band, hand_off=False)
    assert int(lift.hold_ticks[0]) == 0
    lift.goal_ticks.zero_()
    for k in range(4):
        # The object's other end on the table half the time (table support, the user 11-28); its turn inside at the last two
        # ticks only: no interval within.
        _tick(lift, 0.9 * position, turn=(1.1 if k < 2 else 0.9) * rotation, window_band=band, on_table=k % 2 == 0)
        assert lift.goal_ticks[0].tolist() == [k + 1, max(k - 1, 0)]
    assert not bool(lift.interval_hold[0]) and lift.interval_goal[0].tolist() == [True, False]
    lift.hold_ticks.zero_()
    for k in range(4):
        _tick(lift, 0.9 * position, turn=0.9 * rotation, window_band=band)
        assert bool(lift.interval_hold[0]) == (k == 3)
    assert lift.interval_goal[0].tolist() == [True, True]
    # Below the lift rows nothing counts.
    lift.active.fill_(False)
    _tick(lift, 0.0, window_band=band)
    assert int(lift.hold_ticks[0]) == 0 and lift.goal_ticks[0].tolist() == [0, 0]


def test_the_window_grasp_and_the_final_grasp_belong_to_their_rows():
    """The window grasp at the row's band (window_grasp) and row 12's at the final band (final_grasp) apart."""
    for strict, window_grasp, final_grasp, qualified in ((False, True, False, True), (False, False, True, False),
                                                         (True, False, True, True), (True, True, False, False)):
        lift = _lift()
        lift.strict.fill_(strict)
        _tick(lift, 0.0, window_band=_row_band("12"), window_grasp=window_grasp, final_grasp=final_grasp)
        assert int(lift.hold_ticks[0]) == int(qualified), (strict, window_grasp, final_grasp)


def test_a_lift_interval_qualifies_without_physical_s2():
    """Part 4 (the user 12-02): physical S2 is no condition - 4 ticks inside the row's bands and tolerances with the hand
    off the table qualify the interval with possession off (the carry still reads it: no lift-off)."""
    lift = _lift()
    for _ in range(4):
        _tick(lift, 0.0, window_band=_row_band("11"), possession=False)
    assert bool(lift.interval_hold[0]) and not bool(lift.lifted_off[0])

"""The row ladder's rules on layout T, the two ladders (ladder.py; the user 11-30, ladder A restored 12-07; the torch
steps, the kernel's reference): the rows, segments and numbers, the depth segment's parallel count and payment at once,
the start scan (start_top: reachable the highest B row met or the switch, otherwise A0, unpaid), A0's start window (the
start state's contact passes unpaid), the anchors (A0 the depth rows, the switch B0 and the B rows of the current pose, B10 the
lift rows its errors from the goal meet, unpaid), the phase-B rows without the reachability re-check, the final grasp F into
the switch, failure and time-out steps, the lift rows' cumulative counts (12-11), the hold attempts and the episode log, the
critic's progress widths. The user's thin-plate cases on the real geometry: test_reference_depth.py."""
from __future__ import annotations

import json
import math

import pytest
import torch

from manipulation.tasks.kestrel.task.course import ladder
from manipulation.tasks.kestrel.task.course.tolerances import band_size
from manipulation.tasks.kestrel.task.mdp.observations import ladder_context_columns
from manipulation.tasks.kestrel.task.state.task_state import (
    KestrelTaskStateCfg, course_tolerance_bounds)

BOUNDS = course_tolerance_bounds(KestrelTaskStateCfg())
HOLD = 12
LAYOUT = ladder.ladder_layout("T", BOUNDS)
A_UNIT, B_UNIT = ladder.A_ROW_UNITS, ladder.B_ROW_UNITS
FAR = (1.0, 4.0, 1.0, 4.0)


def _band(final, reference, s):
    return float(band_size(final, reference, torch.tensor(1.0 - s / 10.0, dtype=torch.float32)))


def _k(name):
    """The row id k of the row named ``name``."""
    return [row.name for row in LAYOUT.rows].index(name) + 1


A0, REACH, B0, FINAL = _k("A0"), LAYOUT.reach_row, LAYOUT.b0_row, LAYOUT.final_hold_row


def test_the_rows_flags_segments_and_numbers():
    layout = LAYOUT
    assert (layout.K, A0, REACH, B0, FINAL) == (32, 1, 11, 12, 22) and _k("A10") == REACH and _k("B10") == FINAL
    kinds = [row.kind for row in layout.rows]
    assert kinds == (["contact_hold"] + ["depth_hold"] * 9 + ["reach_hold"] + ["contact_hold"] + ["geometric_hold"] * 9
                     + ["final_hold"] + ["lift"] * 9 + ["strict"])
    assert layout.segments == (tuple(range(2, 12)), tuple(range(12, 23))) and layout.contact_rows == (1, 12)
    assert (layout.lift_row, layout.lift_rows, layout.strict_row) == (23, tuple(range(23, 32)), 32)
    assert layout.labels()[:2] == ("01_A0", "02_A1") and layout.labels()[10:13] == ("11_A10", "12_B0", "13_B1")
    # The depth bands: band(j) of 5 mm from the 0.20 m reference, the switch the 5 mm margin; nothing else on D*.
    for j in range(1, 10):
        row = layout.rows[_k(f"A{j}") - 1]
        assert row.depth_gate and row.depth_m == _band(0.005, 0.2, j)
        assert not (row.palm_gate or row.pad_gate or row.loaded or row.reachable or row.contact or row.node)
    switch = layout.rows[REACH - 1]
    assert switch.depth_gate and switch.reachable and switch.depth_m == ladder.REFERENCE_REACH_MARGIN_M == 0.005
    assert [row.depth_gate for row in layout.rows] == [False] + [True] * 10 + [False] * 21
    # The contact conditions (the user 11-30): A0 the thumb pad and another pad, B0 and the final hold reference S2,
    # B1 .. B9 the hand's load; the certificate: the switch alone (no re-check on the B rows, the user 11-30).
    assert [row.thumb_pads for row in layout.rows] == [True] + [False] * 31
    assert [row.loaded for row in layout.rows] == [False] * 12 + [True] * 9 + [False] * 11
    assert [row.reachable for row in layout.rows] == [False] * 10 + [True] + [False] * 21
    assert [row.contact for row in layout.rows] == [False] * 11 + [True] + [False] * 9 + [True] + [False] * 10
    assert layout.table("cpu").contact_gate.tolist() == [True] + [False] * 10 + [True] * 11 + [False] * 10
    # B1 .. B9: the palm and the pads at band j (experiment 2's layout B), the finger part, coupled, the recall; B0 the
    # finger part and the recall (ladder B's full guidance forms the contact; Codex round 5: a recall gained unpaid at B0
    # could not be paid at B1), uncoupled.
    for j in range(1, 10):
        row = layout.rows[_k(f"B{j}") - 1]
        assert row.palm_position_m == _band(0.02, 0.2, j) and row.palm_rotation_rad == _band(math.radians(10), math.pi, j)
        assert row.pad_way_m == _band(0.02, 0.2, j) and row.pad_angle_rad == _band(math.radians(25), math.pi, j)
        assert row.palm_gate and row.pad_gate and row.node and row.shape and row.coupled and row.recall
    b0 = layout.rows[B0 - 1]
    assert b0.node and b0.shape and b0.recall and not (b0.coupled or b0.palm_gate or b0.pad_gate)
    final = layout.rows[FINAL - 1]
    assert final.kind == "final_hold" and final.contact and final.coupled and final.recall and not final.kept
    # The payments (the user 12-21): 7.5 per A row (A0 .. A10), 15 per B row (B0 .. B9), the final hold 100, the lift
    # rows 15, 12 its spread.
    assert [row.units for row in layout.rows] == ([A_UNIT] * 11 + [B_UNIT] * 10 + [ladder.FINAL_HOLD_UNITS]
                                                  + [ladder.LIFT_ROW_UNITS] * 9 + [0.0])
    record = json.loads(json.dumps(layout.record(), allow_nan=False))
    assert record["K"] == layout.K and record["reach_row"] == REACH and record["b0_row"] == B0
    assert record["counting"] == ladder.COUNTING_POLICY and record["segments"] == [list(s) for s in layout.segments]
    assert len(ladder_context_columns(layout)) == 14
    table = layout.table("cpu")
    assert table.segment.tolist() == [-1] + [0] * 10 + [1] * 11 + [-1] * 10
    assert table.sequential.tolist() == [True] + [False] * 31
    assert table.hold.tolist() == [True] * 22 + [False] * 10 and (table.lift_index + 1).tolist() == [*range(23, 32)]
    assert ladder.holding_palm_band(BOUNDS) == (_band(0.02, 0.2, 8), _band(math.radians(10), math.pi, 8))


def _inputs(n, *, contact=False, loaded=False, pads=False, errors=FAR, depth=0.3, clear=True, supported=True,
            failed=False, timeout=False, hold=False, active=False, qualified=False, s2_full=False,
            possession=False, goal=(9.0, 9.0), within=(False, False)):
    """One boundary's inputs: ``errors`` the four pose maxima and ``depth`` the interval's D*; ``contact`` reference S2
    at every tick, ``loaded`` the hand's load at every and some tick, ``pads`` the thumb pad and another pad at every
    tick (A0's condition), ``supported`` the object's support at every tick, ``hold`` every tick of the interval
    qualified the current lift row (lift.LiftState.interval_hold), ``goal`` the object's errors (p [m], r [rad]) from its goal
    at the boundary, ``within`` whether each was inside the row's tolerance at every tick."""
    def flag(value):
        return torch.as_tensor(value, dtype=torch.bool).expand(n).clone()

    interval = torch.tensor((*errors, depth), dtype=torch.float32).expand(n, 5).clone()
    return ladder.LadderStepInputs(
        interval_max=interval, interval_clear=flag(clear), interval_loaded=flag(loaded),
        interval_loaded_any=flag(loaded), interval_supported=flag(supported), interval_contact=flag(contact),
        interval_pads=flag(pads), interval_hold=flag(hold),
        interval_goal=torch.as_tensor(within, dtype=torch.bool).expand(n, 2).clone(),
        goal_error=torch.as_tensor(goal, dtype=torch.float32).expand(n, 2).clone(), lift_active=flag(active),
        failed=flag(failed),
        timeout=flag(timeout), s2_qualified_seen=flag(qualified), s2_full=flag(s2_full), possession=flag(possession))


def _state(n=1, h0=0, source=ladder.START_SOURCE_POOL, table=None):
    """A ladder at ``h0`` with one goal (the later ones: test_next_goal.py); a restore by default (A0's start window closed),
    a native start with it open."""
    state = ladder.LadderState(n, "cpu", HOLD, LAYOUT, goals=1)
    state.start(torch.arange(n), torch.full((n,), h0), source)
    return state, LAYOUT.table("cpu") if table is None else table


def _step(state, table, inputs, step=0):
    """One boundary of the state (task_state._ladder_inputs); checks the payment: the units of the rows h + 1 .. k*
    (flat) - A0 with its start window still open nothing."""
    h, contact_window = state.h.clone(), state.contact_window.clone()
    event = ladder.advance_reference(state.h, state.c, state.confirmed_mask, state.paid_mask, inputs, table, HOLD,
                                     state.contact_window, state.lift_streak)
    state.record(event, inputs, table, torch.zeros_like(state.h), torch.full_like(state.h, step))
    held = (event.deepest > 0) & ~inputs.failed
    units = table.units.double()
    cum = torch.cat((torch.zeros(1, dtype=torch.float64), units.cumsum(0)))
    r = (event.deepest - 1).clamp_min(0)
    expected = torch.where(held, cum[r] - cum[h] + units[r], 0.0)
    expected = torch.where(held & (h < B0) & (event.deepest > B0), expected - units[B0 - 1], expected)
    expected = torch.where(held & (event.deepest == A0) & contact_window & event.contact_window, 0.0, expected)
    assert torch.allclose(event.payment.double()[held], expected[held], rtol=0, atol=1e-6)
    return event


def _climb(state, rows, steps, **kwargs):
    """``steps`` boundaries of the same interval; returns [(step, h, delta, payment)] where the rows advanced."""
    trace = []
    for step in range(steps):
        _step(state, rows, _inputs(len(state.h), **kwargs), step)
        if state.step_delta_paid[0] > 0:
            trace.append((step, int(state.h[0]), int(state.step_delta_paid[0]), float(state.step_payment[0])))
    return trace


def _limits(name, inside=0.999):
    """Errors just inside row ``name``'s palm and pad limits (a scale of them)."""
    return tuple(float(v) * inside for v in LAYOUT.table("cpu").limits[_k(name) - 1])


def _depth(name, inside=0.999):
    return float(LAYOUT.table("cpu").depth_m[_k(name) - 1]) * inside


def _bits(*names):
    return sum(1 << (_k(name) - 1) for name in names)


def test_a_full_episode_pays_the_doubled_table_b_phase():
    """The user 12-21 (the table B phase doubled): a hover start that confirms every row, its goal beyond the ruler, is paid
    A0 .. A10 82.5, B0 .. B9 150, B10 100, the nine lift rows 135 and row 12 100 (567.5); a near start at B5 (B0 .. B5 met
    unpaid) B6 .. B9 60, B10 100 and the lift 235."""
    pay = [row.units * ladder.ROW_PAYMENT for row in LAYOUT.rows]
    assert sum(pay[:REACH]) == pytest.approx(82.5) and sum(pay[B0 - 1:FINAL - 1]) == pytest.approx(150.0)
    assert pay[FINAL - 1] == pytest.approx(100.0) and pay[FINAL:] == [15.0] * 9 + [0.0]
    assert ladder.STRICT_ROW_TOTAL == 100.0
    assert sum(pay) + ladder.STRICT_ROW_TOTAL == pytest.approx(567.5)
    near = pay[_k("B5"):]
    assert sum(near[:FINAL - 1 - _k("B5")]) == pytest.approx(60.0) and near[FINAL - 1 - _k("B5")] == pytest.approx(100.0)
    assert sum(near) + ladder.STRICT_ROW_TOTAL == pytest.approx(60.0 + 100.0 + 235.0)


def test_a_depth_segment_counts_in_parallel_and_pays_the_rows_at_once():
    """After A0, every interval meets A1 .. A4, from the 4th on also A5; after 12 intervals A1 .. A4 pay at once (k* = A4:
    4 x 7.5), A5 keeps its 9 and completes 3 intervals later on its own (7.5). No load needed."""
    state, table = _state(h0=A0)
    for step in range(3):
        _step(state, table, _inputs(1, depth=_depth("A4")), step)
    assert state.c[0].tolist()[1:5] == [3] * 4 and int(state.c[0, _k("A5") - 1]) == 0
    for step in range(3, 11):
        _step(state, table, _inputs(1, depth=_depth("A5")), step)
    assert int(state.h[0]) == A0 and int(state.d[0]) == _k("A5") and int(state.c_d[0]) == 8
    event = _step(state, table, _inputs(1, depth=_depth("A5")), 11)
    assert int(state.h[0]) == _k("A4") and int(event.deepest[0]) == _k("A4")
    assert float(state.step_payment[0]) == pytest.approx(4 * A_UNIT) and int(state.step_delta_paid[0]) == 4
    assert int(state.c[0, _k("A5") - 1]) == 9
    assert _climb(state, table, 3, depth=_depth("A5")) == [(2, _k("A5"), 1, pytest.approx(A_UNIT))]


def _scan(rows, *, valid=True, supported=True):
    """start_top of start values ``rows`` [(palm position, palm rotation, pad way, pad angle, D*)]."""
    errors = torch.tensor(rows, dtype=torch.float32)
    n = len(rows)
    return ladder.start_top(errors, torch.full((n,), valid), torch.full((n,), supported), LAYOUT.table("cpu")).tolist()


def test_the_start_scan_anchors_ladder_b_at_the_highest_b_row_or_the_switch_and_ladder_a_at_a0():
    """The user 11-30 ("要是我直接满足B6了你去B0干嘛呢 / B0是給没有做过A0的", "什么鬼开局不是悬空吗"): a native start's pose (no
    contact, no hold): reachable (D* <= 5 mm) at the highest B row its palm and pad bands meet - the switch, B0 and the A
    rows passed -, at the switch where it meets none; otherwise at A0 whatever its depth (a hover start has no contact:
    its depth rows are anchored at A0's confirmation); invalid or unsupported: A0."""
    b5 = _limits("B5")
    assert _scan([(*b5, 0.004), (*b5, 0.0051), (*FAR, 0.0), (*_limits("B10"), 0.0), (*FAR, 0.03), (*FAR, 0.3),
                  (*b5, float("nan"))]) == [_k("B5"), 0, REACH, _k("B9"), 0, 0, 0]
    # The pads beyond B5's band with the palm inside B6's: the consecutive prefix stops at B5's predecessor rows.
    mixed = (*_limits("B6")[:2], *_limits("B4")[2:])
    assert _scan([(*mixed, 0.0)]) == [_k("B4")]
    assert _scan([(*b5, 0.0), (*FAR, 0.03)], valid=False) == [0, 0]
    assert _scan([(*b5, 0.0), (*FAR, 0.03)], supported=False) == [0, 0]


def test_a_scanned_start_counts_on_from_its_row_and_pays_only_the_rows_it_earns():
    """A start scanned at the switch holds B0 (reference S2, 7.5), one at B5 counts B6 .. B10 (the hand loaded) and pays
    only the rows above B5; at A0 the switch never counts (reachable but without the contact nothing counts)."""
    state, table = _state(h0=REACH, source=ladder.START_SOURCE_NATIVE_NEAR)
    assert _climb(state, table, HOLD, contact=True) == [(HOLD - 1, B0, 1, pytest.approx(B_UNIT))]
    state, table = _state(h0=_k("B5"), source=ladder.START_SOURCE_NATIVE_NEAR)
    assert _climb(state, table, HOLD, depth=0.0, errors=_limits("B7")) == []                 # not loaded
    trace = _climb(state, table, HOLD, depth=0.0, loaded=True, errors=_limits("B7"))
    assert trace == [(HOLD - 1, _k("B7"), 2, pytest.approx(2 * B_UNIT))]
    assert int(state.paid_mask[0]) == _bits("B6", "B7")
    state, table = _state(source=ladder.START_SOURCE_NATIVE_HOVER)
    assert _climb(state, table, 3 * HOLD, depth=0.0, loaded=True, contact=True, errors=_limits("B5")) == []
    assert int(state.c[0, REACH - 1]) == 0


def test_a0_held_from_the_start_passes_unpaid_and_anchors_the_depth_rows():
    """A0 (the thumb's pad and another finger's pad loaded at every tick, the user 11-30; the hand's load or reference S2
    alone is not A0) held from the first interval on is the start state's contact (unpaid); A0 confirmed later pays
    7.5. A0's confirmation passes the depth rows its interval meets, unpaid (the object's depth at the contact is no
    progress)."""
    state, table = _state(source=ladder.START_SOURCE_NATIVE_HOVER)
    assert _climb(state, table, 3 * HOLD, depth=0.0, loaded=True, contact=True) == []    # no thumb pad pair: nothing
    # The pads from the first interval, the object 3 cm deep: A0 and A1 .. A5 (3.16 cm) passed unpaid.
    state, table = _state(source=ladder.START_SOURCE_NATIVE_NEAR)
    trace = _climb(state, table, HOLD, depth=0.03, pads=True)
    assert trace == [(HOLD - 1, _k("A5"), _k("A5"), 0.0)] and int(state.paid_mask[0]) == 0
    # The contact after the start: A0 pays its 7.5 alone, A1 .. A5 passed unpaid.
    state, table = _state(source=ladder.START_SOURCE_NATIVE_HOVER)
    _climb(state, table, 3, depth=0.03)
    assert not bool(state.contact_window[0])
    trace = _climb(state, table, HOLD, depth=0.03, pads=True)
    assert trace == [(HOLD - 1, _k("A5"), _k("A5"), pytest.approx(A_UNIT))] and int(state.paid_mask[0]) == _bits("A0")


def test_a_hover_start_at_a6s_depth_forms_a0_and_its_confirmation_passes_a1_to_a6():
    """The user 11-30 ("什么鬼开局不是悬空吗"): a hover start whose object already sits at A6's depth begins at A0 (the scan
    credits no depth row); the contact formed after the start confirms A0 for its 7.5 and passes A1 .. A6 unpaid; A7
    then pays on its own."""
    assert _scan([(*FAR, _depth("A6"))]) == [0]
    state, table = _state(source=ladder.START_SOURCE_NATIVE_HOVER)
    _climb(state, table, 2, depth=_depth("A6"))                                       # no contact yet
    trace = _climb(state, table, HOLD, depth=_depth("A6"), pads=True)
    assert trace == [(HOLD - 1, _k("A6"), _k("A6"), pytest.approx(A_UNIT))] and int(state.paid_mask[0]) == _bits("A0")
    trace = _climb(state, table, HOLD, depth=_depth("A7"), pads=True)
    assert trace == [(HOLD - 1, _k("A7"), 1, pytest.approx(A_UNIT))]


def test_the_switch_from_ladder_a_pays_the_rows_it_passes_and_anchors_ladder_b_at_the_current_pose():
    """At A3 the object turns reachable (4 mm) with the hand at B2: the switch confirms A4 .. A10 (7 x 7.5, the route
    neutral prefix) and passes B0 (contact formed in A0) and B1, B2 (the current pose), unpaid; re-approaching the
    reference from there is ladder B's paid work (B3, B4 at the next 0.2 s)."""
    state, table = _state(h0=_k("A3"))
    trace = _climb(state, table, HOLD, depth=0.004, loaded=True, errors=_limits("B2"))
    assert trace == [(HOLD - 1, _k("B2"), _k("B2") - _k("A3"), pytest.approx(7 * A_UNIT))]
    assert int(state.paid_mask[0]) == _bits(*(f"A{j}" for j in range(4, 11)))
    trace = _climb(state, table, HOLD, depth=0.0, loaded=True, errors=_limits("B4"))
    assert trace == [(HOLD - 1, _k("B4"), 2, pytest.approx(2 * B_UNIT))]
    # The hand far at the switch: B0 passed (ladder A's contact), the B rows paid on the way in; B0 itself is never
    # required twice.
    state, table = _state(h0=_k("A9"))
    assert _climb(state, table, HOLD, depth=0.0) == [(HOLD - 1, B0, 2, pytest.approx(A_UNIT))]


def test_ladder_bs_contact_row_counts_with_the_b_rows_and_a_b_row_implies_it():
    """Ladder B at the switch (a start scanned there): B0 counts reference S2 alone (7.5 where it completes first; the
    hand's load or the thumb pads do not) in parallel with B1 .. B10; a B row confirmed first implies B0, unpaid (the
    user 11-30: "要是我直接满足B6了你去B0干嘛呢"), also where B0 completes with it."""
    state, table = _state(h0=REACH)
    assert _climb(state, table, HOLD, loaded=True, pads=True) == []
    assert _climb(state, table, HOLD, contact=True) == [(HOLD - 1, B0, 1, pytest.approx(B_UNIT))]
    trace = _climb(state, table, HOLD, depth=0.0, loaded=True, errors=_limits("B3"))
    assert trace == [(HOLD - 1, _k("B3"), 3, pytest.approx(3 * B_UNIT))]
    for contact in (False, True):
        state, table = _state(h0=REACH)
        trace = _climb(state, table, HOLD, depth=0.0, loaded=True, contact=contact, errors=_limits("B3"))
        assert trace == [(HOLD - 1, _k("B3"), 4, pytest.approx(3 * B_UNIT))], contact
        assert int(state.paid_mask[0]) == _bits("B1", "B2", "B3")
    # B0 first, B3 three intervals later: B0's 7.5, then B1 .. B3 with their own counts kept.
    state, table = _state(h0=REACH)
    _climb(state, table, 3, contact=True)
    trace = _climb(state, table, HOLD, depth=0.0, loaded=True, contact=True, errors=_limits("B3"))
    assert trace == [(HOLD - 4, B0, 1, pytest.approx(B_UNIT)), (HOLD - 1, _k("B3"), 3, pytest.approx(3 * B_UNIT))]


def test_the_b_rows_count_without_the_reachability_certificate_and_f_confirms_the_switch():
    """The user 11-30 ("两阶梯过了参考可达的门槛后不要再在每个晋级挡设置参考可达的门槛了，反正有引导"): after the switch B1 .. B9 judge
    their palm and pad bands with the hand loaded alone (D* 8 mm counts); B10 is F. The final grasp F still certifies the
    switch itself."""
    state, table = _state(h0=B0)
    assert _climb(state, table, HOLD, depth=0.008, loaded=True, errors=_limits("B9")) == [
        (HOLD - 1, _k("B9"), 9, pytest.approx(9 * B_UNIT))]
    state, table = _state(h0=B0)
    trace = _climb(state, table, HOLD, depth=0.008, loaded=True, contact=True, errors=_limits("B10"))
    assert trace == [(HOLD - 1, FINAL, 10, pytest.approx(9 * B_UNIT + ladder.FINAL_HOLD_UNITS))]
    # F into the switch: at A8 (D* 8 mm, A9's 7.2 mm unmet) the formed grasp confirms the switch, paying A9 and the
    # switch, then B0 .. B9 passed by the pose (unpaid); B10 needs F held again.
    state, table = _state(h0=_k("A8"))
    trace = _climb(state, table, HOLD, depth=0.008, loaded=True, contact=True, errors=_limits("B10"))
    assert trace == [(HOLD - 1, _k("B9"), _k("B9") - _k("A8"), pytest.approx(2 * A_UNIT))]
    trace = _climb(state, table, HOLD, depth=0.008, loaded=True, contact=True, errors=_limits("B10"))
    assert trace == [(HOLD - 1, FINAL, 1, pytest.approx(ladder.FINAL_HOLD_UNITS))]
    # Without F and with D* 8 mm the switch does not confirm.
    state, table = _state(h0=_k("A8"))
    assert _climb(state, table, 2 * HOLD, depth=0.008, loaded=True, errors=_limits("B9")) == []


STAGES = [ladder.goal_band(k) for k in range(1, 11)]


@pytest.mark.parametrize("goal,passed", (
    ((0.45, 3.0), 0),                                   # beyond the ruler
    ((0.10, 3.0), 0), ((0.45, 0.1), 0),                 # one error alone
    ((0.99 * STAGES[2][0], 0.99 * STAGES[5][1]), 3),    # p meets three stages, r six
    ((0.99 * STAGES[8][0], 0.99 * STAGES[8][1]), 9),
    ((0.0, 0.0), 9),                                    # at the goal: never row 12
    ((math.nan, 0.0), 0)))
def test_b10s_confirmation_passes_the_lift_rows_its_goal_errors_meet_unpaid_and_never_12(goal, passed):
    """The user 12-27: the lift starts at the stage the object's pose already meets - the consecutive prefix of rows 11 ..
    11.8 whose tolerances both its errors from the goal are within at the boundary that confirms B10. They pay nothing, then
    or later, and their counts stay 0; the row after them counts from 0, row 12 always has to be held."""
    state, table = _state(h0=FINAL - 1)
    trace = _climb(state, table, HOLD, depth=0.0, loaded=True, contact=True, errors=_limits("B10"), goal=goal)
    assert trace == [(HOLD - 1, FINAL + passed, 1 + passed, pytest.approx(ladder.FINAL_HOLD_UNITS))]
    assert int(state.paid_mask[0]) == _bits("B10") and int(state.confirmed_mask[0]) == (1 << (FINAL + passed)) - 1
    assert not state.c[0].any() and not bool(state.step_final[0]) and int(state.paid_count[0]) == 1
    assert int(state.h_max[0]) == FINAL + passed and int(state.d[0]) == FINAL + passed and int(state.c_d[0]) == 0
    # What is left to earn: the stages above them, then row 12 over its own 12 intervals.
    state.pay_holds(torch.zeros(1, dtype=torch.bool))
    paid, steps = 0.0, 0
    while not bool(state.step_final[0]):
        paid += _lift_step(state, table, True) * ladder.ROW_PAYMENT
        steps += 1
    assert steps == HOLD * (10 - passed) and paid == pytest.approx(15.0 * (9 - passed) + 100.0, abs=1e-3)
    anchored = _bits(*(row.name for row in LAYOUT.rows[FINAL:FINAL + passed]))
    assert int(state.paid_mask[0]) & anchored == 0 and not state.c[0, FINAL:FINAL + passed].any()


def test_only_b10s_own_confirmation_anchors_the_lift_rows():
    """A shallower row confirmed, a failure step and a lift row's own pass move over no stage, however near the goal."""
    state, table = _state(h0=_k("B8"))
    trace = _climb(state, table, HOLD, depth=0.0, loaded=True, errors=_limits("B9"), goal=(0.0, 0.0))
    assert trace == [(HOLD - 1, _k("B9"), 1, pytest.approx(B_UNIT))]
    state, table = _state(h0=FINAL - 1)
    state.c[0, FINAL - 1] = HOLD - 1
    held = dict(depth=0.0, loaded=True, contact=True, errors=_limits("B10"), goal=(0.0, 0.0))
    _step(state, table, _inputs(1, failed=True, **held))
    assert int(state.h[0]) == FINAL - 1
    state, table = _state(h0=FINAL)
    state.c[0, FINAL] = HOLD - 1
    _step(state, table, _inputs(1, active=True, hold=True, goal=(0.0, 0.0)))
    assert int(state.h[0]) == FINAL + 1


def test_failure_freezes_and_a_time_out_step_pays_and_censors():
    rows = slice(1, 4)
    state, table = _state(h0=A0)
    _climb(state, table, 11, depth=_depth("A3"))
    before = state.c.clone()
    _step(state, table, _inputs(1, depth=_depth("A3"), failed=True), step=5)
    assert torch.equal(state.c, before) and int(state.h[0]) == A0 and float(state.step_payment[0]) == 0.0
    assert bool(state.ended_failed[0]) and state.attempts[rows, 6].tolist() == [1.0] * 3
    # A failure keeps A0's start window.
    state, table = _state(source=ladder.START_SOURCE_NATIVE_HOVER)
    _step(state, table, _inputs(1, depth=0.3, failed=True))
    assert bool(state.contact_window[0])
    # A time-out step that completes pays and censors nothing that completed.
    state, table = _state(h0=A0)
    _climb(state, table, 11, depth=_depth("A3"))
    _step(state, table, _inputs(1, depth=_depth("A3"), timeout=True))
    assert int(state.h[0]) == _k("A3") and int(state.step_delta_paid[0]) == 3
    assert state.attempts[rows, 1].tolist() == [1.0] * 3 and state.attempts[:, 5].sum() == 0
    state, table = _state(h0=A0)
    _climb(state, table, 5, depth=_depth("A3"))
    _step(state, table, _inputs(1, depth=_depth("A3"), timeout=True))
    assert state.attempts[rows, 5].tolist() == [1.0] * 3


def test_the_lift_rows_and_twelve_count_their_qualifying_intervals_one_row_per_interval():
    """The lift rows 11 ... 11.8 and 12 (the user 12-11): a qualifying interval adds one to the current row's count only
    (one row per interval), the 12th passes it - 11 ... 11.8 with one unit in the event, 12 with none (LadderState
    .pay_holds pays every lift row's total over its count) -, supported or not (the lift phase carries no support rule,
    the user 11-30: lane 5 unsupported counts); nothing where the lift is not active."""
    table = LAYOUT.table("cpu")
    lift, K = LAYOUT.lift_row, LAYOUT.K
    state, _ = _state(n=6, h0=lift - 1)
    state.h.copy_(torch.tensor([lift - 1, lift - 1, lift + 1, K - 1, K - 1, lift - 1]))
    state.c[:, lift - 1:].fill_(HOLD - 1)
    inputs = _inputs(6, active=True)
    inputs.interval_hold.copy_(torch.tensor([True, False, True, False, True, True]))
    inputs.interval_supported.copy_(torch.tensor([True, True, True, True, True, False]))
    _step(state, table, inputs)
    assert state.h.tolist() == [lift, lift - 1, lift + 2, K - 1, K, lift]
    assert state.step_payment.tolist() == [1.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    assert state.step_final.tolist() == [False, False, False, False, True, False]
    # Only the current row's count moved; a passed row keeps HOLD.
    assert state.c[:, lift - 1].tolist() == [HOLD, HOLD - 1, HOLD - 1, HOLD - 1, HOLD - 1, HOLD]
    assert state.c[:, lift].tolist() == [HOLD - 1] * 6
    assert state.c[:, lift + 1].tolist() == [HOLD - 1, HOLD - 1, HOLD, HOLD - 1, HOLD - 1, HOLD - 1]
    assert state.c[:, K - 1].tolist() == [HOLD - 1] * 4 + [HOLD, HOLD - 1]
    state, _ = _state(n=1, h0=lift - 1)
    _step(state, table, _inputs(1, hold=True, active=False))
    assert int(state.h[0]) == lift - 1 and int(state.c[0, lift - 1]) == 0


def _lift_step(state, table, hold, failed=False):
    """One lift boundary and its pay_holds (task_state.ladder_step): the step's payment in units. The object's position is
    inside the row's tolerance at every tick, its rotation where the interval qualifies (``hold``)."""
    inputs = _inputs(state.h.shape[0], active=True, hold=hold, failed=failed, within=(True, hold))
    _step(state, table, inputs)
    state.pay_holds(inputs.failed)
    return float(state.step_payment[0])


def test_a_lift_row_passes_on_12_qualifying_intervals_a_break_keeps_the_count_and_pays_exactly_its_total():
    """6 qualifying intervals, 1 not, 6 more: row 11 passes at the 13th boundary (a pass with a break), each qualifying
    interval paying its total / 12 and the break nothing - the row's total exactly; the critic's counts (lift_count,
    c_d) follow; the next interval counts row 11.1."""
    table = LAYOUT.table("cpu")
    lift = LAYOUT.lift_row
    state, _ = _state(n=1, h0=lift - 1)
    spread = float(state.hold_spread[lift - 1])
    assert spread == pytest.approx(1.0 / HOLD)
    paid = []
    for k, hold in enumerate([True] * 6 + [False] + [True] * 6):
        paid.append(_lift_step(state, table, hold))
        count = min(k + 1, 6) + max(k - 6, 0)
        if k < 12:
            assert int(state.h[0]) == lift - 1 and int(state.c[0, lift - 1]) == count, k
            assert int(state.lift_count()[0]) == count and int(state.c_d[0]) == count
    assert paid[6] == 0.0 and all(value == spread for k, value in enumerate(paid) if k != 6)
    assert sum(paid) == pytest.approx(ladder.LIFT_ROW_UNITS, abs=1e-6)
    assert int(state.h[0]) == lift and int(state.c[0, lift - 1]) == HOLD and int(state.hold_best[0, lift - 1]) == HOLD
    assert int(state.lift_count()[0]) == 0 and int(state.c_d[0]) == 0 and int(state.lift_streak[0]) == 0
    assert state.lift_holds[0].tolist() == [13.0, 12.0, 1.0, 1.0, 13.0, 12.0]
    assert _lift_step(state, table, True) == pytest.approx(1.0 / HOLD)
    assert int(state.c[0, lift]) == 1 and int(state.c[0, lift - 1]) == HOLD and int(state.lift_count()[0]) == 1


def test_a_lift_count_caps_at_12_one_row_per_interval_and_a_failure_step_pays_nothing():
    """A passed row's count stays 12 (the next intervals count the next row: one row per interval, no carry-over); a
    failure step credits nothing, pays nothing and keeps the count; the next qualifying interval pays only its own."""
    table = LAYOUT.table("cpu")
    lift = LAYOUT.lift_row
    state, _ = _state(n=1, h0=lift - 1)
    for _ in range(HOLD + 3):
        _lift_step(state, table, True)
    assert int(state.h[0]) == lift and state.c[0, lift - 1:lift + 1].tolist() == [HOLD, 3]
    assert _lift_step(state, table, True, failed=True) == 0.0
    assert int(state.c[0, lift]) == 3 and int(state.hold_best[0, lift]) == 3 and int(state.lift_streak[0]) == 3
    assert _lift_step(state, table, True) == pytest.approx(1.0 / HOLD) and int(state.c[0, lift]) == 4
    assert state.lift_holds[1].tolist() == [4.0, 4.0, 0.0, 0.0, 4.0, 4.0]


def test_row_12_succeeds_at_its_12th_qualifying_interval_and_the_contiguous_judge_is_a_diagnostic():
    """Row 12 (strict) counts like the lift rows: 11 qualifying intervals no success, the 12th the success (h = K, its
    100 paid exactly over the 12); consecutive, the old contiguous judge agrees; with a break it does not (a success
    all the same)."""
    table = LAYOUT.table("cpu")
    K = LAYOUT.K
    for pattern, contiguous in (([True] * 12, True), ([True] * 5 + [False] * 2 + [True] * 7, False)):
        state, _ = _state(n=1, h0=K - 1)
        paid = 0.0
        for k, hold in enumerate(pattern):
            paid += _lift_step(state, table, hold)
            assert bool(state.step_final[0]) == (k == len(pattern) - 1), k
        assert int(state.h[0]) == K and int(state.c[0, K - 1]) == HOLD
        assert paid == pytest.approx(ladder.STRICT_ROW_TOTAL / ladder.ROW_PAYMENT, abs=1e-5)
        assert bool(state.step_final_contiguous[0]) is contiguous and bool(state.ended_final_contiguous[0]) is contiguous
        assert state.lift_holds[-1].tolist() == [float(len(pattern)), 12.0, 1.0, float(not contiguous),
                                                 float(len(pattern)), 12.0]
        # The ended episode's LadderLift / LadderMemory pairs in the episode log, each on its own tag.
        state.coupling[0] = torch.tensor([5.0, 6.0, 7.0, 8.0], dtype=torch.float64)
        log = ladder.LadderEpisodeLog(state, 1.0 / 60.0)
        log.add(torch.arange(1))
        out = log.drain()
        row = f"LadderLift/row_{LAYOUT.labels()[K - 1]}"
        assert out["LadderLift/final_cumulative_rate"] == [1.0, 1.0]
        assert out["LadderLift/final_contiguous_rate"] == [float(contiguous), 1.0]
        assert out[f"{row}/qualified_share"] == [12.0, float(len(pattern))]
        assert out[f"{row}/passes_per_episode"] == [1.0, 1.0]
        assert out[f"{row}/break_pass_share"] == [float(not contiguous), 1.0]
        assert out[f"{row}/position_within_share"] == [float(len(pattern)), float(len(pattern))]
        assert out[f"{row}/rotation_within_share"] == [12.0, float(len(pattern))]
        assert out[f"LadderLift/row_{LAYOUT.labels()[LAYOUT.lift_row - 1]}/qualified_share"] == [0.0, 0.0]
        assert [out[f"LadderMemory/{name}"] for name in ("gains_per_episode", "losses_per_episode", "gain_paid_rows",
                                                          "loss_paid_rows")] == [[5.0, 1.0], [6.0, 1.0], [7.0, 5.0],
                                                                                 [8.0, 6.0]]
        # h = K counts nothing more.
        assert _lift_step(state, table, True) == 0.0 and int(state.c[0, K - 1]) == HOLD


def test_the_geometric_support_rule():
    """table_support.object_supported_reference (the user 11-30: purely geometric on the object's centre - "直接看桌面高度和
    物体高度不就行了？", "现在应该也是物体中心吧"): the centre over the table top's footprint minus the 1 cm edge band and not
    more than 5 mm below the top, no force test - a centre held up in the air over the table is supported, one over the
    edge band or sunk more than 5 mm is not."""
    from manipulation.tasks.kestrel.task.state import table_support

    middle = [sum(table_support.SUPPORT_X_M) / 2, sum(table_support.SUPPORT_Y_M) / 2]
    centre = torch.tensor([middle, middle, middle, [table_support.SUPPORT_X_M[1] + 0.005, middle[1]], middle])
    height = torch.tensor([0.0, 0.08, -0.0049, 0.0, -0.0051])
    assert table_support.object_supported_reference(centre, height).tolist() == [True, True, True, False, False]




def test_hold_attempts_and_the_episode_log():
    rows = slice(1, 3)
    state, table = _state(n=3, h0=A0)
    depth = _depth("A2")
    _step(state, table, _inputs(3, depth=depth))
    assert state.attempts[rows, 0].tolist() == [3.0, 3.0]                # A1, A2 started together
    _step(state, table, _inputs(3, depth=depth, clear=False))           # an invalid / overloaded tick
    assert state.attempts[rows, 2].tolist() == [3.0, 3.0]
    _step(state, table, _inputs(3, depth=depth))
    _step(state, table, _inputs(3, depth=depth, supported=False))       # an unsupported tick: the same class
    assert state.attempts[rows, 2].tolist() == [6.0, 6.0]
    log = ladder.LadderEpisodeLog(state, 1.0 / 60.0)
    _climb(state, table, 12, depth=depth)
    assert state.attempts[rows, 1].tolist() == [3.0, 3.0]                # both completed (A1 passed, A2 deepest)
    assert state.delta_counts.tolist()[1] == 3.0 and state.delta_counts.shape == (LAYOUT.K,)
    log.add(torch.arange(3))
    out = log.drain()
    assert out["LadderHold/paid_2_rows_share"] == [3.0, 3.0] and tuple(out) == log.tags
    assert out["Ladder/milestone/lift_rate"] == [0.0, 3.0] and out["Ladder/milestone/reach_rate"] == [0.0, 3.0]
    assert sum(tag.startswith("LadderHold/paid_") for tag in log.tags) == LAYOUT.K
    assert all(len(value) == 2 for value in out.values())


def test_the_episode_log_counts_only_the_weighted_episodes():
    """An episode the solver fault ended (weight 0) is no statistic: ids weighted (1, 0, 1) log what the counted ids
    alone log, weights 1 what no weight logs, and weights 0 add nothing."""
    state, _ = _state(n=3, h0=A0)
    for name, values in (("ended_h", [3, _k("A2"), LAYOUT.K]), ("ended_h0", [0, 2, 5]), ("ended_paid", [1, 4, 9]),
                         ("ended_paid_mask", [1, 7, 255]), ("ended_source", [0, 1, 2]), ("ended_final", [0, 0, 1]),
                         ("ended_timeout", [0, 1, 0]), ("ended_failed", [1, 0, 0])):
        getattr(state, name).copy_(torch.tensor(values))
    state.ended_reach_step.fill_(30)

    def logged(*args):
        log = ladder.LadderEpisodeLog(state, 1.0 / 60.0)
        log.add(*args)
        return log.sums.clone(), log.counts.clone()

    ids = torch.arange(3)
    one = torch.ones(3, dtype=torch.float64)
    for a, b in ((logged(ids, torch.tensor([1.0, 0.0, 1.0], dtype=torch.float64)), logged(torch.tensor([0, 2]))),
                 (logged(ids, one), logged(ids))):
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    sums, counts = logged(ids, torch.zeros(3, dtype=torch.float64))
    assert not bool(sums.any()) and not bool(counts.any())


def test_the_logs_count_every_lane_and_keep_a_zero_count_ranks_sums():
    """The attempts and payment sizes count every lane (all of them training lanes); a rank whose attempts fall in an
    update without an ended episode still drains the pair (sum > 0, count 0)."""
    rows = slice(1, 3)
    state, table = _state(n=3, h0=A0)
    _climb(state, table, 12, depth=_depth("A2"))
    assert int(state.h[2]) == int(state.h[0]) == _k("A2")
    assert state.attempts[rows, 0].tolist() == [3.0, 3.0] and state.attempts[rows, 1].tolist() == [3.0, 3.0]
    assert state.delta_counts.tolist()[1] == 3.0
    log = ladder.LadderEpisodeLog(state, 1.0 / 60.0)
    pairs = log.drain()
    tag = f"LadderHold/row_{LAYOUT.labels()[_k('A1') - 1]}/attempts_per_episode"
    assert pairs["LadderHold/row_11_A10/attempts_per_episode"] == [0.0, 0.0] and pairs[tag] == [3.0, 0.0]


def test_a_restore_and_a_native_start_count_from_zero():
    state, table = _state(h0=B0)
    state.c.fill_(5)
    state.start(torch.arange(1), torch.tensor([B0]), ladder.START_SOURCE_POOL)
    assert state.c.sum() == 0 and int(state.d[0]) == B0 and int(state.c_d[0]) == 0
    assert not bool(state.contact_window[0])
    assert int(state.confirmed_mask[0]) == (1 << B0) - 1 and int(state.paid_mask[0]) == 0
    trace = _climb(state, table, 12, depth=0.0, loaded=True, errors=_limits("B1"))
    assert trace[0][:3] == (11, B0 + 1, 1) and int(state.paid_count[0]) == 1 and int(state.paid_mask[0]) == 1 << B0
    state.start(torch.arange(1), torch.tensor([0]), ladder.START_SOURCE_NATIVE_HOVER)
    assert bool(state.contact_window[0])


def test_the_critics_progress_widths():
    """The previous row's limit minus this row's (the first row and the unjudged phase-A palm / pad limits: width 0; B1
    against the switch's unjudged s = 0 limit: the s = 0 to band 1 step); the rows after the final hold width 0. The D*
    widths: the previous depth row's limit minus its own (A1 from the 0.20 m reference), 0 where no D* is judged."""
    table = LAYOUT.table("cpu")
    widths, limits = ladder.progress_widths(LAYOUT, "cpu"), table.limits
    assert torch.equal(table.progress_limits, limits) and torch.equal(table.progress_width, widths)
    assert torch.equal(table.progress_pad_gate, table.pad_gate) and torch.equal(widths[0], torch.zeros(4))
    for k in range(1, LAYOUT.K):
        assert torch.equal(widths[k], limits[k - 1] - limits[k]), LAYOUT.rows[k].name
    assert torch.equal(widths[_k("B1") - 1], limits[REACH - 1] - limits[_k("B1") - 1])
    for k in (*LAYOUT.lift_rows, LAYOUT.strict_row):
        assert torch.equal(widths[k - 1], torch.zeros(4))
    depth = table.depth_m
    expected = torch.zeros(LAYOUT.K)
    expected[1:REACH] = depth[0:REACH - 1] - depth[1:REACH]              # A1 against A0's unjudged 0.20 m
    assert torch.equal(table.depth_width, expected)

"""The spread payments (LadderState.pay_holds): row 12's (ladder.STRICT_ROW_TOTAL, the user 11-27) 100 in all over its
12 qualifying intervals - its cumulative count since 12-11 - through the ladder's control boundary (task_state
.ladder_step, the torch steps and the fused kernel); since 12-07 every paid row's total over its hold steps (the user:
"每个门槛处都可以这样做") - B10's partial hold, break, re-entry and completion, and on random climbs every row's per-episode
total unchanged and no row passed unpaid paid (A0 held from the start, B0 implied, the anchors)."""
from __future__ import annotations

import pytest
import torch

from manipulation.tasks.kestrel.task.course import ladder
from manipulation.tasks.kestrel.task.state.task_state import (KestrelTaskStateCfg,
                                                               course_tolerance_bounds)
from tests.kestrel.task.test_ladder import (A0, B0, FINAL, FAR, LAYOUT, REACH, _depth, _inputs, _k,
                                             _limits, _state, _step)
from tests.kestrel.task.test_ladder_event import _tracker

HOLD = 12
TOTAL = ladder.STRICT_ROW_TOTAL
UNIT = TOTAL / ladder.ROW_PAYMENT / HOLD


def _paid(sequence) -> list[float]:
    """The reward (15 x payment units) of each boundary for a sequence of row 12's cumulative counts q (its c)."""
    layout = ladder.ladder_layout("T", course_tolerance_bounds(KestrelTaskStateCfg()))
    state = ladder.LadderState(1, "cpu", HOLD, layout)
    state.h.fill_(layout.strict_row - 1)                                  # at row 12 (its count the current row's)
    paid = []
    for q in sequence:
        state.c[0, layout.strict_row - 1] = q
        if q == HOLD:                                                     # the pass: row 12 paid
            state.paid_mask |= 1 << (layout.strict_row - 1)
        state.pay_holds(torch.tensor([False]))
        paid.append(float(state.step_payment[0]) * ladder.ROW_PAYMENT)
    return paid


def test_the_completed_hold_has_paid_the_total():
    paid = _paid(list(range(1, HOLD + 1)))
    assert all(abs(value - TOTAL / HOLD) < 1e-5 for value in paid)
    assert abs(sum(paid) - TOTAL) < 1e-4


def test_each_new_count_pays_once_and_never_more_than_the_total():
    """The cumulative count (the user 12-11): an interval that does not qualify keeps q (pays nothing), each new count
    pays TOTAL / 12; random sequences of qualifying and non-qualifying intervals pay q x TOTAL / 12, the pass the
    total."""
    paid = _paid([1, 2, 3, 3, 3, 4, 5, 5, 6, 7, 8, 9, 10, 11, 11, HOLD])
    assert [value == 0.0 for value in paid] == [False, False, False, True, True] + [False] * 2 + [True] + [False] * 6 + [
        True, False]
    assert abs(sum(paid) - TOTAL) < 1e-4
    g = torch.Generator().manual_seed(0)
    for _ in range(200):
        counts = (torch.rand(40, generator=g) < 0.4).long().cumsum(0).clamp_max(HOLD - 1).tolist()
        paid = _paid(counts)
        assert min(paid) >= 0.0 and abs(sum(paid) - counts[-1] * TOTAL / HOLD) < 1e-4
        assert abs(sum(_paid(counts + [HOLD])) - TOTAL) < 1e-4


@pytest.mark.parametrize("fused", (False, True))
def test_the_ladder_pays_row_twelve_over_its_qualifying_intervals_and_the_total_at_the_success(fused):
    """Through the ladder's boundary (torch and fused): env 0 qualifies 5 intervals, breaks, qualifies 7 - the success
    at its 12th qualifying interval, 100 in all, a pass with a break -; env 1 one interval fewer: 11 / 12 of it."""
    t = _tracker(2, fused=fused, seed=6)
    t.ladder.goals = 1
    rows = t.ladder.layout
    for value in (t.safety.current_table_contacting, t.safety.severe_table_collision_latched,
                  t.safety.excessive_object_contact_latched, t.lifecycle.drop_latched):
        value.fill_(False)
    for name in t._env.termination_manager.values:
        t._env.termination_manager.values[name].fill_(False)
    t.ladder.start(torch.arange(2), torch.full((2,), rows.strict_row - 1), ladder.START_SOURCE_POOL)
    t.bind_row(torch.arange(2))
    total = torch.zeros(2)
    pattern = [(True, True)] * 5 + [(False, False)] + [(True, True)] * 6 + [(True, False)]
    for step, hold in enumerate(pattern):
        t._env.common_step_counter = 8 + step
        t.lift.interval_hold.copy_(torch.tensor(hold))
        t.ladder_step()
        total += t.ladder.step_payment * ladder.ROW_PAYMENT
        expected = torch.tensor(hold, dtype=torch.float32) * UNIT
        assert torch.allclose(t.ladder.step_payment, expected), step
        assert t.ladder.step_final.tolist() == [step == len(pattern) - 1, False]
    assert t.ladder.h.tolist() == [rows.K, rows.strict_row - 1] and t.ladder.c[:, -1].tolist() == [HOLD, HOLD - 1]
    assert t.ladder.step_final_contiguous.tolist() == [False, False]
    assert torch.allclose(total, torch.tensor([TOTAL, TOTAL * 11 / 12]), atol=1e-4)


def _pay(state, table, inputs):
    """One boundary on the torch steps (test_ladder._step: the record's confirmation payment checked) and its spread
    payment (pay_holds); returns (the record's, the spread's) reward."""
    event = _step(state, table, inputs)
    state.pay_holds(inputs.failed)
    return event.payment * ladder.ROW_PAYMENT, state.step_payment * ladder.ROW_PAYMENT


def test_b10_pays_its_total_over_its_hold_steps_once():
    """The user 12-07: B10's total (100 since 12-21) over its 12 hold steps - each new episode best of its count pays
    1 / 12 of it, a break keeps what was paid, a re-entry pays only beyond the earlier best, the completion pays the
    rest and confirms B10 (h moves only then); the episode's total is the row's, as the confirmation paid before."""
    total = ladder.FINAL_HOLD_UNITS * ladder.ROW_PAYMENT
    assert total == pytest.approx(100.0)
    state, table = _state(h0=FINAL - 1)
    held = dict(contact=True, loaded=True, errors=_limits("B10"))
    paid = [float(_pay(state, table, _inputs(1, **held))[1][0]) for _ in range(5)]
    assert paid == pytest.approx([total / HOLD] * 5) and int(state.h[0]) == FINAL - 1
    assert float(_pay(state, table, _inputs(1, errors=FAR))[1][0]) == 0.0              # a break: nothing back
    paid = [float(_pay(state, table, _inputs(1, **held))[1][0]) for _ in range(5)]
    assert paid == [0.0] * 5                                                             # 1 .. 5 again: nothing
    paid = [float(_pay(state, table, _inputs(1, **held))[1][0]) for _ in range(6)]
    assert paid == pytest.approx([total / HOLD] * 6) and int(state.h[0]) == FINAL - 1   # 6 .. 11
    record, spread = _pay(state, table, _inputs(1, **held))                              # 12: B10 confirmed
    assert int(state.h[0]) == FINAL and float(record[0]) == pytest.approx(total)
    assert float(spread[0]) == pytest.approx(total / HOLD)
    assert int(state.hold_best[0, FINAL - 1]) == HOLD
    # Paid: nothing more from it.
    assert float(_pay(state, table, _inputs(1, **held))[1][0]) == 0.0


def test_a0_held_from_the_start_and_an_implied_b0_pay_nothing_per_step():
    """Rows the confirmation passes unpaid pay no hold step either: A0 held from the start (its start window open) and
    B0 implied by a deeper B row (B0 .. B3 counting together; B1 .. B3 pay 15 / 12 per step and the rest at B3's
    confirmation, 15 each as before, B0 nothing)."""
    unit = ladder.B_ROW_UNITS * ladder.ROW_PAYMENT
    state, table = _state(source=ladder.START_SOURCE_NATIVE_HOVER)
    paid = [float(_pay(state, table, _inputs(1, pads=True, loaded=True))[1][0]) for _ in range(HOLD)]
    assert int(state.h[0]) == A0 and paid == [0.0] * HOLD and int(state.paid_mask[0]) == 0
    state, table = _state(h0=REACH, source=ladder.START_SOURCE_NATIVE_NEAR)
    climb = dict(contact=True, loaded=True, errors=_limits("B3"))
    paid = [float(_pay(state, table, _inputs(1, **climb))[1][0]) for _ in range(HOLD)]
    assert int(state.h[0]) == _k("B3") and not (int(state.paid_mask[0]) >> (B0 - 1)) & 1
    assert paid[:-1] == pytest.approx([3 * unit / HOLD] * (HOLD - 1)) and sum(paid) == pytest.approx(3 * unit)
    assert int(state.hold_best[0, B0 - 1]) == 0


def test_random_climbs_keep_every_rows_total_and_pay_no_unpaid_row():
    """Invariants of the per-step payment on random climbs (the torch steps; persistent random intervals, the lift rows'
    qualifying intervals, failures, native and restored starts): (1) every paid row's best is its hold steps - its
    per-episode total unchanged; the spread minus the confirmation payments is exactly the partial holds (a lift row's
    partial count) of rows not (yet) paid; (2) a row confirmed unpaid (start scan, anchors, A0 held from the start, B0
    implied) has paid nothing; (3) no count beyond the hold."""
    n, steps = 512, 240
    g = torch.Generator().manual_seed(11)
    table = LAYOUT.table("cpu")
    native = torch.rand(n, generator=g) < 0.5
    h0 = torch.tensor([0, 0, REACH, _k("B4"), FINAL - 1, FINAL])[torch.randint(0, 6, (n,), generator=g)]
    state = ladder.LadderState(n, "cpu", HOLD, LAYOUT)
    state.start(torch.arange(n), torch.where(native & (h0 == FINAL), FINAL - 1, h0),
                torch.where(native, ladder.START_SOURCE_NATIVE_HOVER, ladder.START_SOURCE_POOL))
    names = ["A0", "A3", "A7", "A10", "B0", "B3", "B6", "B9", "B10"]
    limits = torch.stack([table.limits[_k(name) - 1] for name in names]) * 0.999
    depths = torch.tensor([0.3, _depth("A3"), _depth("A7"), 0.004, 0.0, 0.0, 0.0, 0.0, 0.0])
    regime = torch.randint(0, len(names), (n,), generator=g)
    record_total = torch.zeros(n, dtype=torch.float64)
    spread_total = torch.zeros(n, dtype=torch.float64)
    implied = torch.zeros(n, dtype=torch.bool)
    from_start = torch.zeros(n, dtype=torch.bool)
    for _ in range(steps):
        change = torch.rand(n, generator=g) < 0.06
        regime = torch.where(change, torch.randint(0, len(names), (n,), generator=g), regime)
        flags = lambda p: torch.rand(n, generator=g) < p                                  # noqa: E731
        inputs = _inputs(n, active=True)
        inputs.interval_max.copy_(torch.cat((limits[regime], depths[regime, None]), -1))
        for name, p in (("interval_contact", 0.9), ("interval_loaded", 0.9), ("interval_pads", 0.9),
                        ("interval_clear", 0.98), ("interval_supported", 0.98), ("interval_hold", 0.6)):
            getattr(inputs, name).copy_(flags(p))
        inputs.lift_active.copy_(state.h >= FINAL)
        inputs.failed.copy_(flags(0.01))
        h, window = state.h.clone(), state.contact_window.clone()
        record, spread = _pay(state, table, inputs)
        implied |= (h < B0) & (state.step_deepest > B0) & ~inputs.failed
        from_start |= (h == 0) & (state.h > 0) & window & ~inputs.failed & (state.paid_mask & 1 == 0)
        record_total += record.double()
        spread_total += spread.double()
    rows = torch.arange(LAYOUT.K)
    paid = ((state.paid_mask[:, None] >> rows) & 1).bool()
    confirmed = ((state.confirmed_mask[:, None] >> rows) & 1).bool()
    spread = state.hold_spread.double() * ladder.ROW_PAYMENT
    best = state.hold_best.double()
    # (1) paid rows full, the totals: the spread = the record's (row 12's 100 never in it) + the partial holds of the
    # rows not paid.
    assert torch.equal(state.hold_best[paid], state.hold_length.expand(n, -1)[paid])
    assert torch.allclose(spread_total, (best * spread).sum(-1), atol=1e-3)
    strict = paid[:, -1].double() * ladder.STRICT_ROW_TOTAL
    assert torch.allclose(spread_total - record_total - strict, (best * spread * ~paid).sum(-1), atol=1e-3)
    # (2) confirmed unpaid rows paid nothing (start scan, anchors, A0 held from the start, B0 implied).
    assert (state.hold_best[confirmed & ~paid] == 0).all()
    assert (state.hold_best[~paid & ~confirmed] < state.hold_length.expand(n, -1)[~paid & ~confirmed]).all()
    # (3) and the scenario reaches the cases: partial holds (lift rows' too), B0 implied, A0 held from the start, lift
    # rows and 12 paid.
    assert (state.c <= HOLD).all() and (state.c[:, FINAL:] == HOLD).any()
    assert ((best * ~paid).sum(-1) > 0).any() and implied.any() and from_start.any()
    assert ((best[:, FINAL:] * ~paid[:, FINAL:]).sum(-1) > 0).any() and paid[:, FINAL].any() and paid[:, -1].any()

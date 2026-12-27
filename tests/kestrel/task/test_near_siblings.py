"""The near-start filter's sibling retest (review 12-01, item 2): the would-be hover-only targets and their sibling cells
(task/tools/near_hold_check.py sibling_cells) and the fold's per-cell keep
(scripts/kestrel/task/fold_arm_start_rejects.py --keep)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from manipulation.tasks.kestrel.task.tools.near_hold_check import (hover_only_targets,
                                                                    sibling_cells)

YAW, X, Y = 16, 5, 7
PER = YAW * X * Y


def _cell(yaw, x, y):
    return (yaw * X + x) * Y + y


def _rows(*rows):
    keys = ("target_id", "orientation", "level", "cell")
    return {key: np.array([row[k] for row in rows], dtype=np.int64) for k, key in enumerate(keys[:len(rows[0])])}


def _fold():
    path = Path(__file__).resolve().parents[3] / "scripts/kestrel/task/fold_arm_start_rejects.py"
    spec = importlib.util.spec_from_file_location("fold_arm_start_rejects", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _columns(near, **columns):
    """A table's columns (arm_starts.table_columns) with these near cells, {target: (O, L, C) bool}, targets in order."""
    return {"target_ids": np.array(list(near)), "near_mask": np.packbits(np.concatenate(list(near.values())), axis=-1),
            "orientation_first": np.cumsum([0, *map(len, near.values())]), **columns}


def _near():
    """Target 1: two pairs, (0, 2) of five cells and (1, 0) of two; target 2: (0, 0) of four cells and (0, 1) of one."""
    near = {1: np.zeros((2, 3, PER), bool), 2: np.zeros((1, 3, PER), bool)}
    near[1][0, 2, [_cell(0, 0, 0), _cell(0, 0, 1), _cell(8, 2, 3), _cell(4, 4, 6), _cell(15, 0, 0)]] = True
    near[1][1, 0, [_cell(3, 1, 1), _cell(3, 1, 2)]] = True
    near[2][0, 0, [_cell(0, 0, 0), _cell(1, 0, 0), _cell(2, 0, 0), _cell(3, 0, 0)]] = True
    near[2][0, 1, _cell(5, 2, 2)] = True
    return near


def test_siblings_only_for_targets_that_would_end_hover_only_spread_from_the_representative():
    near = _near()
    # Every pair of target 1 drops (physics / force: whole pairs); target 2 drops one pair, its other pair keeps its
    # only cell - not hover-only, no siblings. An IK reject names target 1's cell (0, 0, 1) by itself.
    whole = _rows((1, 0, 2), (1, 1, 0), (2, 0, 0))
    cells = _rows((1, 0, 2, _cell(0, 0, 1)))
    assert hover_only_targets(near, whole, cells) == [1]
    representatives = {**_rows((1, 0, 2, _cell(0, 0, 0)), (1, 1, 0, _cell(3, 1, 1)), (2, 0, 0, _cell(0, 0, 0)),
                               (2, 0, 1, _cell(5, 2, 2))),
                       "closeness": np.array([100.4, 1.3, 2.0, 0.5])}
    out = sibling_cells(near, representatives, whole, cells, (YAW, X, Y), per_group=2, exhaustive_groups=0)
    assert set(out["target_id"].tolist()) == {1}
    # The groups closest to passing first: (1, 0) (closeness 1.3) then (0, 2) (100.4).
    assert out["orientation"].tolist() == [1, 0, 0] and out["level"].tolist() == [0, 2, 2]
    # (1, 0): its only other cell. (0, 2): not the representative, not the IK-rejected cell; the farthest from the
    # representative (0, 0, 0) first - (8, 2, 3), 8 yaw bins away (circular: (15, 0, 0) is 1 away) - then the farthest
    # from both: (4, 4, 6).
    assert out["cell"].tolist() == [_cell(3, 1, 2), _cell(8, 2, 3), _cell(4, 4, 6)]
    assert out["representative"].tolist() == [_cell(3, 1, 1), _cell(0, 0, 0), _cell(0, 0, 0)]
    # Up to per_group per pair: 4 takes every free cell of (0, 2) (three: not the representative, not the IK reject).
    wide = sibling_cells(near, representatives, whole, cells, (YAW, X, Y), per_group=4, exhaustive_groups=0)
    assert int(((wide["orientation"] == 0) & (wide["level"] == 2)).sum()) == 3
    # The closest exhaustive_groups groups of a target: every free sibling (review 12-01 round 2); here the closest one,
    # (1, 0), takes its one free cell and (0, 2) stays within per_group = 1.
    one = sibling_cells(near, representatives, whole, cells, (YAW, X, Y), per_group=1, exhaustive_groups=1)
    assert one["cell"].tolist() == [_cell(3, 1, 2), _cell(8, 2, 3)]
    every = sibling_cells(near, representatives, whole, cells, (YAW, X, Y), per_group=1, exhaustive_groups=2)
    assert int(((every["orientation"] == 0) & (every["level"] == 2)).sum()) == 3


def test_the_fold_keeps_exactly_the_named_cells_of_a_dropped_pair():
    fold = _fold()
    columns = _columns(_near())
    physics = ("physics", "physics.npz", _rows((1, 0, 2, -1), (1, 1, 0, -1), (2, 0, 0, -1)))
    ik = ("ik", "ik.npz", _rows((1, 0, 2, _cell(0, 0, 1))))
    keep = ("siblings", "keep.npz", _rows((1, 0, 2, _cell(8, 2, 3)), (1, 0, 2, _cell(4, 4, 6))))
    before, _, _ = fold.fold_near(columns, PER, [physics, ik])
    after, entries, keeps = fold.fold_near(columns, PER, [physics, ik], [keep])
    expected = np.unpackbits(before, axis=-1)
    assert not expected[:2].any() and np.flatnonzero(expected[2, 1]).tolist() == [_cell(5, 2, 2)]
    expected[0, 2, [_cell(8, 2, 3), _cell(4, 4, 6)]] = 1
    assert np.array_equal(np.unpackbits(after, axis=-1), expected)
    assert keeps["siblings"]["kept_cells"] == 2 and entries["physics"]["whole_pairs"] == 3


@pytest.mark.parametrize("cell", [
    (1, 0, 2, _cell(0, 0, 1)),     # the IK reject's own cell
    (2, 0, 1, _cell(5, 2, 2)),     # a pair no whole-pair reject drops
    (1, 0, 2, _cell(1, 1, 1)),     # not a near cell
    (1, 0, 2, -1)])                # a whole pair, not a cell
def test_a_keep_that_answers_no_whole_pair_reject_changes_nothing(cell):
    fold = _fold()
    physics = ("physics", "physics.npz", _rows((1, 0, 2, -1), (1, 1, 0, -1), (2, 0, 0, -1)))
    ik = ("ik", "ik.npz", _rows((1, 0, 2, _cell(0, 0, 1))))
    before, _, _ = fold.fold_near(_columns(_near()), PER, [physics, ik])
    after, _, keeps = fold.fold_near(_columns(_near()), PER, [physics, ik], [("siblings", "keep.npz", _rows(cell))])
    assert np.array_equal(after, before) and keeps["siblings"]["kept_cells"] == 0


def _rung_list(path, rows, ladder=None):
    """A rung list (near_start_filter.merge's feedforward_rungs.npz) of ``rows`` (target, orientation, level, rungs)."""
    from manipulation.tasks.kestrel.core.mdp.arm_starts import feedforward_metadata
    from manipulation.tasks.kestrel.core.scene.object_density import target_set_mass_contract

    ff = feedforward_metadata(target_set_mass_contract(False), ladder)
    np.savez(path, **_rows(*[row[:3] for row in rows]), rung=np.array([row[3] for row in rows], np.uint8),
             ladder=np.asarray(ff["feedforward_ladder"], np.float32), start_bins=np.array(json.dumps(ff["start_bins"])))
    return path


def test_the_fold_sets_the_named_held_up_pairs_feedforward_rungs_and_refuses_one_on_the_table(tmp_path):
    """--feedforward (table v8, user 12-18): a rung list sets the named (orientation, level) pairs' rungs per physics
    cell and leaves the others; a rung other than 0 on a pair resting on the table (lift 0), a pair without any rung,
    a rung outside the ladder and an index outside the table are refused."""
    from manipulation.tasks.kestrel.core.mdp.start_bins import NO_RUNG, START_BINS

    fold = _fold()

    def tables():
        lift = np.zeros((2, 3), np.float32)
        lift[1, 0] = lift[0, 2] = 0.02
        rung = np.where(lift[..., None] > 0, NO_RUNG, 0).astype(np.uint8).repeat(START_BINS, -1)
        return _columns({1: np.zeros((2, 3, 8), bool)}, lift_m=lift, feedforward_rung=rung)

    def apply(folded, path):
        return fold.fold_feedforward(folded, path, fold.read_feedforward(path))

    held = [2, NO_RUNG, 14, 0, 5, 5, NO_RUNG, 1, 3]
    folded = tables()
    entry = apply(folded, _rung_list(tmp_path / "ok.npz", [(1, 1, 0, held), (1, 0, 2, [0] * START_BINS)]))
    expected = tables()["feedforward_rung"]
    expected[1, 0], expected[0, 2] = held, 0
    assert np.array_equal(folded["feedforward_rung"], expected)
    assert (entry["pairs"], entry["held_up_pairs"], entry["usable_entries"]) == (2, 2, 7 + START_BINS)
    for name, row, message in (("table", (1, 0, 0, [1] + [0] * 8), "on the table"),
                               ("none", (1, 1, 0, [NO_RUNG] * START_BINS), "at least one of them"),
                               ("past", (1, 1, 0, [15] * START_BINS), "into the list's ladder"),
                               ("outside", (1, 2, 0, held), "outside"), ("target", (3, 0, 0, held), "not in the table")):
        with pytest.raises(ValueError, match=message):
            apply(tables(), _rung_list(tmp_path / f"{name}.npz", [row]))


@pytest.mark.parametrize("fault", ["duplicate_in_list", "duplicate_across_lists", "missing", "stale"])
def test_the_fold_refuses_rung_lists_that_do_not_give_every_surviving_pair_one_row(tmp_path, fault):
    """Codex p3b2 High 2 / 4: the lists of one call together name every (orientation, level) pair that keeps a near
    cell exactly once and no other pair (a sibling rescue's rungs lost, a stale list, a duplicate)."""
    fold = _fold()
    near = np.zeros((2, 3, 4), bool)
    near[0, 1, 2] = near[1, 0, 0] = True  # surviving pairs (0, 1) and (1, 0)
    zero, held = [0] * 9, [1] * 9

    def rungs(name, *rows):
        path = _rung_list(tmp_path / f"{name}.npz", rows)
        return path, fold.read_feedforward(path)

    good = [rungs("main", (1, 0, 1, zero)), rungs("siblings", (1, 1, 0, held))]
    fold.check_rung_coverage(good, _columns({1: near}))
    bad = {"duplicate_in_list": [rungs("main", (1, 0, 1, zero), (1, 0, 1, held)), good[1]],
           "duplicate_across_lists": [good[0], rungs("siblings", (1, 1, 0, held), (1, 0, 1, held))],
           "missing": [good[0]],
           "stale": [*good, rungs("old", (1, 1, 2, held))]}[fault]
    with pytest.raises(ValueError, match="more than one|no feed-forward rung row|left without near cells"):
        fold.check_rung_coverage(bad, _columns({1: near}))

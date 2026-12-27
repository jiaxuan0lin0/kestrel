"""The top-row cap of the native near starts (user 12-21, 0.20 of each (physics bin, grasp) group's near weight;
core/mdp/arm_starts.py ArmStartTable.cap_top_share, the draw kernel's class share, read_near_start_rows)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from manipulation.tasks.kestrel.core.mdp import arm_starts as starts
from tests.kestrel.task.test_arm_start_table import DIGEST, _synthetic_table

LEVELS = len(starts.START_LEVELS)
CAP = 0.20  # cap_top_share's argument (the reset passes NEAR_TOP_ROW_SHARE_CAP)


def _more_levels(entries):
    """Target 7's self-stable orientation gets near pairs at levels 8, 9 and 10 beside its level-11 one (its tilt keeps
    the level-4 pair): five pairs; target 9 keeps its two (levels 4 and 11)."""
    near = np.unpackbits(entries[7]["near_mask"], axis=-1)
    near[0, [8, 9, 10], 5] = 1
    entries[7]["near_mask"] = np.packbits(near, axis=-1)


def _table(tmp_path, top_levels_7=(8, 9, 10, 11), top_levels_9=(11,)):
    # The orientation rows in slot order: target 7's self-stable (levels 8 .. 11) and its tilt (level 4), target 9's one.
    near_top = np.zeros((3, LEVELS), bool)
    near_top[0, list(top_levels_7)] = True
    near_top[2, list(top_levels_9)] = True
    return starts.ArmStartTable(_synthetic_table(tmp_path / "t.npz", _more_levels), [7, 9], "cpu", target_set=DIGEST,
                                rest_quaternion_xyzw=np.tile([0, 0, 0, 1.0], (2, 1)), near_top=near_top)


def _group_top_mass(table, grasp_of, b=0):
    """The top-row mass of each grasp group in bin b under the row draw (slots by near_weight) and the pair draw."""
    w, q = table.near_weight[b].double(), table.top_share[b].double()
    groups = int(grasp_of.max()) + 1
    total = torch.zeros(groups, dtype=torch.float64).index_add(0, grasp_of, w)
    return torch.zeros(groups, dtype=torch.float64).index_add(0, grasp_of, w * q) / total


def test_the_cap_holds_the_top_row_mass_of_each_group_at_the_cap(tmp_path):
    table = _table(tmp_path)
    assert table.slot_pair_count.tolist() == [5, 2]
    # Before the cap the pairs alike: the slots' top-row shares 4 / 5 and 1 / 2.
    torch.testing.assert_close(table.top_share[0], torch.tensor([0.8, 0.5], dtype=torch.float64))
    # Each slot its own grasp: both groups capped to exactly CAP, the slot weights unchanged (one slot per group).
    grasp_of = torch.tensor([0, 1])
    table.cap_top_share(grasp_of, 2, CAP)
    torch.testing.assert_close(table.top_share, torch.full((table.bins, 2), CAP, dtype=torch.float64))
    torch.testing.assert_close(_group_top_mass(table, grasp_of), torch.full((2,), CAP, dtype=torch.float64))


def test_one_group_of_two_slots_is_capped_as_a_whole_and_the_other_pairs_keep_their_proportions(tmp_path):
    table = _table(tmp_path)
    grasp_of = torch.tensor([0, 0])
    table.cap_top_share(grasp_of, 1, CAP)
    torch.testing.assert_close(_group_top_mass(table, grasp_of), torch.tensor([CAP], dtype=torch.float64))
    # Per pair probability = (slot weight / group weight) x class share / class size: every top-row pair scaled by
    # cap / m, every other pair by (1 - cap) / (1 - m), m = (0.8 + 0.5) / 2 (alike before: 1/2 x 1/5 and 1/2 x 1/2).
    w, q = table.near_weight[0], table.top_share[0]
    p = w / w.sum()
    top_pair = p * q / torch.tensor([4.0, 1.0], dtype=torch.float64)
    other_pair = p * (1 - q) / torch.tensor([1.0, 1.0], dtype=torch.float64)
    m = (0.8 + 0.5) / 2
    torch.testing.assert_close(top_pair / torch.tensor([0.1, 0.25], dtype=torch.float64),
                               torch.full((2,), CAP / m, dtype=torch.float64))
    torch.testing.assert_close(other_pair / torch.tensor([0.1, 0.25], dtype=torch.float64),
                               torch.full((2,), (1 - CAP) / (1 - m), dtype=torch.float64))


def test_a_group_with_top_row_pairs_only_or_already_under_the_cap_keeps_its_weights(tmp_path):
    # Target 9 with both pairs on the top row (only top), target 7 with one top pair of five (m = 0.2, not above).
    table = _table(tmp_path, top_levels_7=(11,), top_levels_9=(4, 11))
    table.cap_top_share(torch.tensor([0, 1]), 2, CAP)
    torch.testing.assert_close(table.near_weight, torch.ones(table.bins, 2, dtype=torch.float64))
    torch.testing.assert_close(table.top_share[0], torch.tensor([0.2, 1.0], dtype=torch.float64))
    with pytest.raises(ValueError):
        table.cap_top_share(torch.tensor([0, 1]), 2, 1.0)


def test_the_draw_takes_the_top_row_class_at_its_share_and_its_pairs_alike(tmp_path):
    table = _table(tmp_path)
    levels = torch.tensor(starts.START_LEVELS, dtype=torch.float32)
    count = 40000
    slots = torch.zeros(count, dtype=torch.long)

    def drawn_levels():
        stored = table.draw(slots, torch.ones(count, dtype=torch.bool), torch.zeros(count, dtype=torch.long))
        level = table.cells(stored, slots)[7]
        return torch.stack([(level == levels[j]).double().mean() for j in (4, 8, 9, 10, 11)])

    torch.manual_seed(11)
    # Uncapped: the five pairs alike.
    torch.testing.assert_close(drawn_levels(), torch.full((5,), 0.2, dtype=torch.float64), atol=0.012, rtol=0)
    table.cap_top_share(torch.tensor([0, 1]), 2, CAP)
    # Capped: the other pair (level 4) 1 - CAP, the four top-row pairs CAP / 4 each.
    torch.testing.assert_close(drawn_levels(), torch.tensor([1 - CAP] + [CAP / 4] * 4, dtype=torch.float64),
                               atol=0.012, rtol=0)


def test_the_row_table_reader_selects_the_runs_targets_and_refuses_another_set(tmp_path):
    path = tmp_path / "rows.npz"
    # Targets 3, 7 (two orientation rows) and 9 (one): rows 0 | 1, 2 | 3.
    h0 = np.full((4, LEVELS), 11, np.int8)
    h0[2, 8:] = 21
    h0[3, 0] = -1
    h0[3, 11] = 21
    np.savez(path, schema=np.str_(starts.NEAR_START_ROWS_SCHEMA), target_set=np.str_(DIGEST),
             target_ids=np.array([3, 7, 9]), orientation_count=np.array([1, 2, 1]), h0=h0, top_row=np.int64(21),
             levels=np.asarray(starts.START_LEVELS, np.float32))
    top = starts.read_near_start_rows(path, [9, 7], target_set=DIGEST)
    assert top.shape == (3, LEVELS)
    assert top[0].tolist() == [False] * 11 + [True] and not top[1].any()
    assert top[2].tolist() == [False] * 8 + [True] * 4
    with pytest.raises(ValueError):
        starts.read_near_start_rows(path, [7, 8], target_set=DIGEST)
    with pytest.raises(ValueError):
        starts.read_near_start_rows(path, [7], target_set="0" * 64)

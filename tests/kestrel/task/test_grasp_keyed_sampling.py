"""The ladder sampler keyed by the parent grasp and the reset draw per (object, grasp) (user 11-26: "失败率还是按照不同的
物体和target对，不按照他们的摆放位置"): (a) a grasp's rows pool their statistics (counts, reach, mastery) and the per-row
columns broadcast them; (b) rule 甲's draw (user 11-27) picks the grasp by its probability among all of the rank's
grasps (the environment then takes its object: the reset's object swap), then a fair near / hover coin independent of
it, and the placement uniformly: near over the grasp's
near-capable rows, then over the row's (orientation, level) pairs, then over the pair's cells, hover over its rows,
then over the row's hover cells (core/mdp/reset.py, the v6 arm start table's draw); (c) a rank-local sampler over a subset of the objects holds
those objects' grasp state bit for bit and its own rule-Q probabilities. CPU."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from manipulation.tasks.kestrel.core.rl.episode_metrics import expand_tables

from manipulation.tasks.kestrel.core.mdp import arm_starts as starts
from manipulation.tasks.kestrel.core.scene.object_density import target_set_mass_contract  # noqa: E402
from manipulation.tasks.kestrel.core.mdp.reset import LadderTargetSampling, ResetScene
from manipulation.tasks.kestrel.core.mdp.start_bins import START_BINS
from manipulation.tasks.kestrel.core.targets.derived_inputs import write_assembled_header
from manipulation.tasks.kestrel.core.targets.target_sampling import LadderTargetSampler
from tests.kestrel.task.pool_fakes import LAYOUTS

ROWS = LAYOUTS["T"].labels()
K = len(ROWS)
# Object 0: grasp 10 in three rest modes (rows 101-103), grasp 20 (row 104), grasp 40 (row 105, no near cell);
# object 1: grasp 30 (row 201).
TARGETS = (101, 102, 103, 104, 105, 201)
GRASPS = (10, 10, 10, 20, 40, 30)
OBJECTS = torch.tensor([0, 0, 0, 0, 0, 1])
# Per row its near cells ((orientation, level index, cell): one per (orientation, level) pair, two in row 101's
# level-7 pair) and hover cells (orientation 0).
NEAR = {101: [(0, 3, 7), (0, 7, 7), (0, 7, 8), (0, 11, 9)], 102: [(0, 11, 20)], 103: [],
        104: [(0, 5, 40), (0, 11, 41)], 105: [], 201: [(0, 11, 3)]}
HOVER = {101: [1, 2], 102: [5], 103: [6, 8, 10], 104: [11], 105: [12], 201: [13]}
DIGEST = "ab" * 32


def _hover(events):
    """Event rows (step, rank, env, slot, h) as native hover endings (the start type column 0)."""
    rows = torch.tensor(events, dtype=torch.long).reshape(-1, 5)
    return torch.cat((rows, torch.zeros_like(rows[:, :1])), 1)


def _events(slots, rows):
    n = len(slots)
    return torch.stack((torch.arange(n), torch.zeros(n, dtype=torch.long), torch.arange(n), torch.tensor(slots),
                        torch.tensor(rows), torch.zeros(n, dtype=torch.long)), 1)


def _sampler():
    return LadderTargetSampler(TARGETS, OBJECTS, 2, "cpu", near_share=0.5, row_labels=ROWS, grasp_of_target=GRASPS)


def test_a_grasps_rows_pool_their_statistics_and_the_rows_broadcast_them():
    sampler = _sampler()
    # The state rows: the grasps in ascending id.
    assert sampler.grasp_ids == (10, 20, 30, 40) and sampler.grasp_rows.tolist() == [3, 1, 1, 1]
    # Two episodes of grasp 10 on different rows, one of grasp 20: grasp 10's state is one target's two samples.
    sampler.apply(_events([0, 3, 2], [K, K // 2, 0]))
    reference = LadderTargetSampler((1,), torch.tensor([0]), 1, "cpu",
                                    near_share=0.5, row_labels=ROWS, grasp_of_target=(1,))
    reference.apply(_events([0, 0], [K, 0]))
    assert sampler.outcomes.tolist() == [2, 1, 0, 0]
    assert torch.equal(sampler.row_reach[0], reference.row_reach[0])
    # A row's share is its grasp's probability over the grasp's rows; the rows of the sampler sum to one.
    torch.testing.assert_close(sampler.probability[:3], sampler.grasp_probability[0].expand(3) / 3)
    torch.testing.assert_close(sampler.probability.sum(), torch.tensor(1.0, dtype=torch.float64))
    metrics = expand_tables(sampler.metrics())
    for target in (101, 102, 103):
        assert metrics[f"Curriculum/target_sampling/{target}/samples"] == 2.0
        assert metrics[f"Curriculum/target_sampling/{target}/probability"] == pytest.approx(
            float(sampler.grasp_probability[0]))
    assert metrics["Curriculum/grasp_sampling/grasp_10/rows"] == 3.0
    assert metrics["Curriculum/grasp_sampling/grasp_10/samples"] == 2.0
    assert metrics["Curriculum/ladder_sampler/samples"] == 3.0 and metrics["Curriculum/ladder_sampler/grasps/count"] == 4
    # Mastery from the grasp's own counts: 16 final-reach episodes over its three rows (none has 16 itself).
    sampler.apply(_events([0, 1, 2] * 6, [K] * 18))
    assert bool(sampler.mastered[0]) and not bool(sampler.mastered[1])
    # The state round trip keeps the slots' grasps; another grasping is refused.
    state = sampler.state_dict()
    assert state["version"] == 4 and state["grasp_of_target"] == list(GRASPS)
    other = LadderTargetSampler(TARGETS, OBJECTS, 2, "cpu", near_share=0.5, row_labels=ROWS, grasp_of_target=TARGETS)
    with pytest.raises(ValueError, match="configuration"):
        other.load_state_dict(state)


class _Draw(LadderTargetSampling, ResetScene):
    """Rule 甲's draw (ResetScene._draw_grasp_rows, _near_rows) on stubs."""


def _table(tmp_path):
    grid = starts.generation_parameters()
    per = starts.cells_per_orientation(grid)
    levels = len(starts.START_LEVELS)
    entries = {}
    for target in TARGETS:
        near, hover = np.zeros((1, levels, per), np.uint8), np.zeros((1, per), np.uint8)
        for orientation, level, cell in NEAR[target]:
            near[orientation, level, cell] = 1
        hover[0, HOVER[target]] = 1
        entries[target] = {"bank_index": np.full(1, -1), "orientation_xyzw": np.array([[0, 0, 0, 1.0]], np.float32),
                           "rest_height_m": np.full(1, 0.02, np.float32),
                           "orientation_kind": np.full(1, starts.KIND_SELF_STABLE), "tilt_from": np.full(1, -1),
                           "tilt_feature": np.full(1, -1), "tilt_deg": np.zeros(1),
                           "lift_m": np.zeros((1, levels), np.float32), "touching": np.ones((1, levels)),
                           "near_mask": np.packbits(near, axis=-1), "hover_mask": np.packbits(hover, axis=-1),
                           "feedforward_rung": np.zeros((1, levels, START_BINS), np.uint8),
                           "feedforward_direction_nm": np.zeros(22, np.float32),
                           "level_penetration_m": np.zeros(levels), "counts": np.zeros(3)}
    path = tmp_path / "arm_starts.npz"
    placement = starts.placement()
    starts.write_arm_start_table(path, entries, {
        **starts.feedforward_metadata(target_set_mass_contract(False)),
        "target_set": DIGEST, "controls": {"robot": {"base_position_m": placement["base_position_m"]},
                                           "table": {"x_bounds_m": placement["x_bounds_m"],
                                                     "y_bounds_m": placement["y_bounds_m"]}}})
    write_assembled_header(path, starts.ARM_START_COLUMNS_KIND, target_set=DIGEST)
    return starts.ArmStartTable(path, list(TARGETS), "cpu", target_set=DIGEST,
                                rest_quaternion_xyzw=np.tile([0, 0, 0, 1.0], (len(TARGETS), 1)),
                                near_top=np.zeros((starts.stored_orientation_rows(path, list(TARGETS)), len(starts.START_LEVELS)), bool))


def test_rule_jia_draws_the_grasp_by_its_probability_then_a_fair_coin_per_grasp(tmp_path):
    """Rule 甲 (user 11-27: "每个物体的每个grasp都有百分之50") over every grasp of the rank (user 12-18, "按照成功率切换物体
    练习": the environment takes the drawn grasp's object): the grasp by its share of the rank's published probabilities,
    whatever the environment's object before, independent of the coin; every near-capable grasp near with the wrap
    share (grasps 10, 20, 30), a grasp without a near-capable row (40) never; within a grasp the near draws uniform over
    its near-capable rows, the hover draws over all its rows; then (the arm start table's draw) a near row's pairs alike
    and a pair's cells alike, a hover row's cells alike."""
    from manipulation.tasks.kestrel.core.mdp.settled_wrap import WRAP_START_SHARE

    torch.manual_seed(11)
    sampler = _sampler()
    # Distinct grasp probabilities on object 0 (grasp 20 progressed, grasp 10 and 40 not).
    sampler.apply(_events([3] * 4, [K] * 4))
    probability = {g: float(sampler.grasp_probability[sampler.grasp_ids.index(g)]) for g in sampler.grasp_ids}
    assert len({round(probability[g], 6) for g in (10, 20, 40)}) == 2 and probability[10] > probability[20]
    total = sum(probability.values())
    table = _table(tmp_path)
    count = 400_000
    # Every environment holding object 1 before the draw: the draw does not depend on it.
    held = torch.ones(count, dtype=torch.long)
    term = _Draw.__new__(_Draw)
    term.__dict__.update(_device="cpu", _env=SimpleNamespace(), _target_sampler=sampler, _update_statistics=True,
                         _object_catalog=SimpleNamespace(env_object_index=held, count=2),
                         _target_slot_object=OBJECTS, _selected_target_ids=TARGETS)
    hover, coin = term._draw_grasp_rows(count, WRAP_START_SHARE)
    objects = OBJECTS[hover]
    # Every environment in one physics bin at its new object (only on-table pairs here: usable in every bin).
    bins = torch.full((count,), 4)
    slots = term._near_rows(hover, coin, table.near_weight, bins)
    # The arm reset's near draw (core/mdp/arm_reset.py): the coin on a row near-capable in the bin.
    near = coin & (table.near_weight[bins, slots] > 0)
    grasp = torch.tensor(GRASPS)[slots]
    # The near row is one of the hover row's grasp's rows: the same object.
    assert torch.equal(OBJECTS[slots], objects) and torch.equal(torch.tensor(GRASPS)[hover], grasp)

    def close(hits, total, expected):
        hits, total = hits.double(), total.double()
        expected = torch.as_tensor(expected, dtype=torch.float64)
        sigma = (expected * (1.0 - expected) / total).sqrt()
        assert bool(((hits / total - expected).abs() <= 5.0 * sigma + 1e-12).all()), (hits / total, expected)

    every = torch.ones(count, dtype=torch.bool)
    grasps = (10, 20, 30, 40)
    expected = [probability[g] / total for g in grasps]
    # The grasp marginal over the rank follows the published probabilities, the same after a near coin and after a
    # hover coin; the object marginal is its grasps' sum.
    for given in (every, coin, ~coin):
        close(torch.stack([(given & (grasp == g)).sum() for g in grasps]), given.sum(), expected)
    close(torch.stack([(objects == k).sum() for k in (0, 1)]), torch.tensor(count),
          [1.0 - probability[30] / total, probability[30] / total])
    for g in (10, 20, 30, 40):
        own = grasp == g
        # The coin is fair on every grasp; a near-capable grasp starts near at the wrap share, grasp 40 never.
        close((own & coin).sum(), own.sum(), WRAP_START_SHARE)
        if g == 40:
            assert not bool((own & near).any())
        else:
            close((own & near).sum(), own.sum(), WRAP_START_SHARE)
            assert torch.equal(own & near, own & coin)
    # Within grasp 10 (rows 101-103; 103 without a near cell): near over 101 and 102 alike whatever their pair counts
    # (3 and 1), hover over all three alike.
    own_near, own_hover = (grasp == 10) & near, (grasp == 10) & ~coin
    close(torch.stack([(own_near & (slots == s)).sum() for s in range(3)]), own_near.sum(), [0.5, 0.5, 0.0])
    close(torch.stack([(own_hover & (slots == s)).sum() for s in range(3)]), own_hover.sum(), [1 / 3] * 3)
    # The arm start table's near draw: within row 101 its three pairs alike, within the level-7 pair its two cells.
    stored = table.draw(slots, near, bins)
    _, _, _, yaw_bin, x_bin, y_bin, _, level, _, _ = table.cells(stored, slots)
    nx, ny = starts.grid_bins(table.grid)
    cell = (yaw_bin * nx + x_bin) * ny + y_bin
    level_index = (level[:, None] - torch.tensor(starts.START_LEVELS)).abs().argmin(1)
    row = near & (slots == 0)
    close(torch.stack([(row & (level_index == lv) & (cell == c)).sum() for _, lv, c in NEAR[101]]), row.sum(),
          [1 / 3, 1 / 6, 1 / 6, 1 / 3])
    # The hover draw: row 103's three hover cells alike.
    row = ~near & (slots == 2)
    close(torch.stack([(row & (cell == c)).sum() for c in HOVER[103]]), row.sum(), [1 / 3] * 3)


def test_a_rank_local_sampler_holds_its_objects_grasps_bit_for_bit():
    """Rank-local (task/course/rank_local.py): a sampler over object 0's rows alone, applied the stream's events
    of its rows (slots renumbered), holds the one sampler's state of object 0's grasps bit for bit; its probabilities
    are rule Q over its own grasps (normalized over the rank: user 12-18), and the parts merge to the one sampler's
    metrics except the probabilities."""
    import random

    rng = random.Random(5)
    events = [(step, 0, env, rng.randrange(len(TARGETS)), rng.randint(0, K)) for step in range(40) for env in range(3)]
    whole = _sampler()
    whole.apply(_hover(events))
    parts = []
    for slots in ((0, 1, 2, 3, 4), (5,)):
        ids = tuple(TARGETS[s] for s in slots)
        local = LadderTargetSampler(ids, torch.zeros(len(slots), dtype=torch.long), 1, "cpu",
                                    near_share=0.5, row_labels=ROWS,
                                    grasp_of_target=tuple(GRASPS[s] for s in slots), reports=False)
        local.apply(_hover([(step, rank, env, slots.index(slot), h) for step, rank, env, slot, h in events
                                  if slot in slots]))
        grasps = [whole.grasp_ids.index(g) for g in local.grasp_ids]
        for name in ("row_reach", "outcomes"):
            assert torch.equal(getattr(local, name), getattr(whole, name)[grasps]), name
        failure = (1.0 - local.final_reach) ** 2
        mean = failure.mean()
        expected = (1.0 + (failure - mean) / torch.maximum(mean / 0.45, (1.0 - mean) / 4.0)) / len(local.grasp_ids)
        torch.testing.assert_close(local.grasp_probability, expected, rtol=0, atol=1e-15)
        parts.append(local.metric_part(padded=5, padded_grasps=3))

    def shared(metrics):
        return {key: value for key, value in expand_tables(metrics).items()
                if not key.endswith(("/probability", "/w_hover", "/w_near"))}

    for order in (parts, parts[::-1]):
        assert shared(LadderTargetSampler.merge_metric_parts(order, ROWS)) == shared(whole.metrics())

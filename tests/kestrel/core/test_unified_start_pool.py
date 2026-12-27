"""The unified start pool (core/targets/target_sampling.LadderTargetSampler version 4, user 12-21): rule Q over the
(grasp, start type) items with the near items' own floor, their final-reach EMA from native near endings only, the
warm-up, the two-step draw (the grasp, then the near coin) and the version 3 load of the start_pool amendment."""

from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.core.rl.episode_metrics import expand_tables
from manipulation.tasks.kestrel.core.targets import target_sampling
from manipulation.tasks.kestrel.core.targets.target_sampling import (
    LADDER_NEAR_WARMUP_SAMPLES,
    LadderTargetSampler,
)
from tests.kestrel.task.pool_fakes import LAYOUTS
from tests.kestrel.core.test_ladder_reset import _ladder_term

ROWS = LAYOUTS["T"].labels()
K = len(ROWS)
# Grasps 1 .. 4; grasp 2 has two rest modes (slots 1, 2).
TARGETS = (11, 21, 22, 31, 41)
GRASPS = (1, 2, 2, 3, 4)
# Near-capable slots: grasp 2 through its second rest mode only, grasp 4 none.
CAPABLE = torch.tensor([True, False, True, True, False])
NEAR_ITEM = [True, True, True, False]


def _sampler(capable=CAPABLE):
    sampler = LadderTargetSampler(TARGETS, torch.zeros(len(TARGETS), dtype=torch.long), 1, "cpu", near_share=0.5,
                                  row_labels=ROWS, grasp_of_target=GRASPS)
    sampler.set_near_items(capable)
    return sampler


def _state(sampler, hover_final, near_final, near_samples):
    sampler.row_reach[:, -1] = torch.tensor(hover_final, dtype=torch.float64)
    sampler.outcomes[:] = 20
    sampler.near_reach[:, 0] = torch.tensor(near_final, dtype=torch.float64)
    sampler.near_outcomes[:] = torch.tensor(near_samples)
    sampler._publish()


def _weights(hover_final, near_final, near_samples, near_item, near_floor=0.2, remap=True):
    """The specification in plain floats: x = (1 - s)^2 per item (a near item before its warm-up its grasp's hover x),
    the centred map over the items (floor 0.55, cap 5), a warm near item remapped to its own floor, the weights over
    their sum."""
    hover_x = [(1.0 - s) ** 2 for s in hover_final]
    warm = [n and c >= LADDER_NEAR_WARMUP_SAMPLES for n, c in zip(near_item, near_samples)]
    near_x = [(1.0 - s) ** 2 if w else x for s, w, x in zip(near_final, warm, hover_x)]
    items = hover_x + [x for x, n in zip(near_x, near_item) if n]
    mean = sum(items) / len(items)
    scale = max(mean / (1.0 - 0.55), (1.0 - mean) / (5.0 - 1.0))
    low, high = 1.0 - mean / scale, 1.0 + (1.0 - mean) / scale
    hover = [1.0 + (x - mean) / scale for x in hover_x]
    near = []
    for x, n, w in zip(near_x, near_item, warm):
        shared = 1.0 + (x - mean) / scale
        near.append(0.0 if not n else near_floor + (shared - low) * (high - near_floor) / (high - low)
                    if w and remap else shared)
    total = sum(hover) + sum(near)
    return torch.tensor(hover, dtype=torch.float64) / total, torch.tensor(near, dtype=torch.float64) / total


def _close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-15)


def test_the_items_weights_are_rule_q_over_the_items_with_the_near_floor():
    sampler = _sampler()
    assert sampler.near_item.tolist() == NEAR_ITEM
    # Grasp 1 warm, grasp 2 warm and nearly solved near, grasp 3 cold (3 near endings), grasp 4 without a near item.
    state = ([0.9, 0.3, 0.0, 0.6], [0.1, 0.95, 0.5, 0.0], [20, 40, 3, 0])
    _state(sampler, *state)
    hover, near = _weights(*state, NEAR_ITEM)
    _close(sampler.hover_probability, hover)
    _close(sampler.near_probability, near)
    _close(sampler.grasp_probability, hover + near)
    assert sampler.near_probability[3] == 0.0
    # Grasp 3's cold near item has its grasp's hover weight.
    assert sampler.near_probability[2] == sampler.hover_probability[2]
    # The rows: the grasp's share over its rows; the near coin: the near item's share of its grasp's items.
    grasp = torch.tensor(GRASPS) - 1
    _close(sampler.probability, (hover + near)[grasp] / torch.tensor([1.0, 2.0, 2.0, 1.0, 1.0], dtype=torch.float64))
    _close(sampler.near_coin, (near / (hover + near))[grasp])
    _close(sampler.probability.sum(), torch.tensor(1.0, dtype=torch.float64))


def test_the_near_floor_at_the_shared_floor_is_the_plain_map_and_unsolved_items_are_even(monkeypatch):
    # Mostly unsolved items: the shared floor binds (mean / 0.45 > (1 - mean) / 4), so its weight of x = 0 is 0.55.
    state = ([0.2, 0.1, 0.0, 0.3], [0.9, 0.0, 0.4, 0.0], [30, 30, 30, 0])
    monkeypatch.setattr(target_sampling, "LADDER_NEAR_PRIORITY_FLOOR", 0.55)
    sampler = _sampler()
    _state(sampler, *state)
    hover, near = _weights(*state, NEAR_ITEM, remap=False)
    _close(sampler.hover_probability, hover)
    _close(sampler.near_probability, near)
    # Every item unsolved: every weight 1, the near coin 1/2 whatever the near floor.
    for floor in (0.2, 0.55, 0.9):
        monkeypatch.setattr(target_sampling, "LADDER_NEAR_PRIORITY_FLOOR", floor)
        _state(sampler, [0.0] * 4, [0.0] * 4, [30] * 4)
        _close(sampler.near_coin, torch.tensor([0.5, 0.5, 0.5, 0.5, 0.0], dtype=torch.float64))
        _close(sampler.grasp_probability, torch.tensor([2, 2, 2, 1], dtype=torch.float64) / 7)


def _event_rows(rows):
    return torch.tensor(rows, dtype=torch.long).reshape(-1, 6)


def _recursion(events, rows):
    """The ordered recursion per slot in plain floats over (step, rank, env, slot, reached rows) in the canonical
    order (test_ladder_target_sampling._reference)."""
    reach, counts = {}, {}
    for step, rank, env, slot, h in sorted(events, key=lambda row: row[:3]):
        counts[slot] = counts.get(slot, 0) + 1
        weight = max(1.0 / 16.0, 1.0 / counts[slot])
        values = reach.setdefault(slot, [0.0] * rows)
        for k in range(rows):
            values[k] = min(1.0, max(0.0, values[k] + weight * ((1.0 if h >= k + 1 else 0.0) - values[k])))
    return reach, counts


def test_a_near_items_reach_counts_only_native_near_endings_of_the_final_row():
    import random

    rng = random.Random(7)
    keys = rng.sample([(step, rank, env) for step in range(30) for rank in range(2) for env in range(6)], 120)
    # Slots 0 (grasp 1) and 3 (grasp 3): hover and near endings mixed; their slots are their grasps' only rows.
    events = [(*key, rng.choice((0, 3)), rng.choice((K, K, K - 1, 0, 5)), rng.randint(0, 1)) for key in keys]
    sampler = _sampler()
    # One uncounted near ending (slot -1) changes nothing.
    sampler.apply(_event_rows(events + [(31, 0, 0, -1, K, 1)]))
    hover, hover_counts = _recursion([event[:5] for event in events if event[5] == 0], K)
    near, near_counts = _recursion([(*event[:4], 1 if event[4] >= K else 0) for event in events if event[5] == 1], 1)
    for slot, grasp in ((0, 0), (3, 2)):
        assert sampler.row_reach[grasp].tolist() == hover[slot] and sampler.outcomes[grasp] == hover_counts[slot]
        assert sampler.near_reach[grasp].tolist() == near[slot] and sampler.near_outcomes[grasp] == near_counts[slot]
    assert sampler.applied_events == sum(hover_counts.values())
    assert sampler.applied_near_events == sum(near_counts.values())


def test_a_near_item_takes_its_own_weight_after_its_warm_up():
    sampler = _sampler()
    # Grasp 1's near item: solved near endings, all of the final row; hover unsolved everywhere.
    for n in range(1, LADDER_NEAR_WARMUP_SAMPLES + 1):
        sampler.apply(_event_rows([(n, 0, 0, 0, K, 1)]))
        assert sampler.near_outcomes[0] == n and sampler.near_reach[0, 0] == 1.0
        hover, near = _weights([0.0] * 4, [1.0, 0.0, 0.0, 0.0], [n, 0, 0, 0], NEAR_ITEM)
        _close(sampler.near_probability, near)
        if n < LADDER_NEAR_WARMUP_SAMPLES:
            # Before the warm-up: the grasp's hover weight (all items unsolved: even).
            assert sampler.near_coin[0] == 0.5
    # Warm: a solved near item at the near floor (0.2) over the hover item's weight.
    assert sampler.near_coin[0] < 0.5
    _close(sampler.near_probability[0] / sampler.hover_probability[0], near[0] / hover[0])


def test_the_start_counts_give_the_fallback_and_the_realized_near_share():
    sampler = _sampler()
    sampler.record_starts(torch.tensor([True, True, False, True]), torch.tensor([True, False, False, True]))
    sampler.record_starts(torch.tensor([True, False]), torch.tensor([True, False]))
    sampler.apply(_event_rows([(0, 0, 0, 0, K, 1), (0, 0, 1, 3, 2, 0), (0, 0, 2, 1, 0, 0), (1, 0, 0, 4, K, 0)]))
    assert sampler.last_start_counts.tolist() == [4, 3] and not sampler.start_counts.any()
    metrics = expand_tables(sampler.metrics())
    pool = "Curriculum/ladder_sampler/start_pool/"
    assert metrics[pool + "fallback_rate"] == 0.25
    assert metrics[pool + "realized_near_share"] == 0.25
    assert metrics[pool + "near_items"] == 3.0 and metrics[pool + "near_items_warm"] == 0.0
    assert metrics[pool + "planned_near_share"] == pytest.approx(float(sampler.near_probability.sum()), abs=1e-12)
    assert metrics["Curriculum/grasp_sampling/grasp_1/near_samples"] == 1.0
    assert metrics["Curriculum/grasp_sampling/grasp_1/s_near"] == 1.0
    assert metrics["Curriculum/grasp_sampling/grasp_4/w_near"] == 0.0
    # The next update without start draws: no fallback rate.
    sampler.apply(_event_rows([]))
    assert "Curriculum/ladder_sampler/start_pool/fallback_rate" not in expand_tables(sampler.metrics())


def test_a_version_3_state_loads_only_through_the_amendment_with_empty_near_statistics():
    sampler = _sampler()
    sampler.apply(_event_rows([(n, 0, 0, n % 4 if n % 4 != 2 else 1, n % (K + 1), n % 2) for n in range(40)]))
    state = sampler.state_dict()
    assert state["version"] == 4 and any(state["near_outcomes"])
    legacy = {key: value for key, value in state.items() if key not in ("near_reach", "near_outcomes")}
    legacy.update(version=3, configuration=sampler._configuration_version_3())
    other = _sampler()
    with pytest.raises(ValueError):
        other.load_state_dict(legacy)
    with pytest.raises(ValueError):
        other.load_state_dict(state, from_version_3=True)
    other.load_state_dict(legacy, from_version_3=True)
    assert torch.equal(other.row_reach, sampler.row_reach) and torch.equal(other.outcomes, sampler.outcomes)
    assert not other.near_outcomes.any() and not other.near_reach.any()
    # Every near item cold: rule 甲's even coin.
    assert other.near_coin.tolist() == [0.5, 0.5, 0.5, 0.5, 0.0]
    other.load_state_dict(state)
    assert torch.equal(other.near_reach, sampler.near_reach) and torch.equal(other.probability, sampler.probability)


def test_cold_near_items_draw_bit_for_bit_as_rule_jia(monkeypatch, tmp_path):
    """Every grasp with a near item, none warm (the start_pool resume's first updates): the grasp probabilities are
    rule Q's over the grasps and the draw's hover rows and coins rule 甲's, bit for bit."""
    from manipulation.tasks.kestrel.core.mdp.settled_wrap import WRAP_START_SHARE

    n = 4000
    env, term, _, _ = _ladder_term(monkeypatch, tmp_path, [0, 1] * (n // 2))
    sampler = term._target_sampler
    assert sampler.near_item.all()
    sampler.apply(_event_rows([(1, 0, 0, 0, K, 0), (1, 0, 1, 1, 0, 1), (1, 0, 2, 2, K // 2, 0), (1, 0, 3, 3, 1, 1)]))
    reference = LadderTargetSampler((111, 112, 211, 212), term._target_slot_object, 2, "cpu", near_share=0.5,
                                    row_labels=ROWS, grasp_of_target=(111, 112, 211, 212))
    reference.apply(_event_rows([(1, 0, 0, 0, K, 0), (1, 0, 2, 2, K // 2, 0)]))
    assert torch.equal(sampler.probability, reference.probability)
    assert sampler.near_coin.tolist() == [0.5] * 4
    with torch.inference_mode():
        torch.manual_seed(3)
        jia = term._draw_grasp_rows(n, WRAP_START_SHARE)
        torch.manual_seed(3)
        unified = term._draw_grasp_rows(n, term._near_coin_shares(WRAP_START_SHARE))
    assert torch.equal(jia[0], unified[0]) and torch.equal(jia[1], unified[1])


def test_the_two_step_draw_is_the_item_draw(monkeypatch, tmp_path):
    """The grasp by its items' share, then the near coin its near item's share: each (grasp, start type) item drawn at
    its probability; a grasp without a near item never draws a near coin."""
    from manipulation.tasks.kestrel.core.mdp.settled_wrap import WRAP_START_SHARE

    n = 200000
    env, term, _, _ = _ladder_term(monkeypatch, tmp_path, [0, 1] * (n // 2))
    sampler = term._target_sampler
    sampler.set_near_items(torch.tensor([True, True, True, False]))
    _state(sampler, [0.9, 0.3, 0.0, 0.6], [0.1, 0.95, 0.5, 0.0], [20, 40, 30, 0])
    torch.manual_seed(17)
    with torch.inference_mode():
        hover, coin = term._draw_grasp_rows(n, term._near_coin_shares(WRAP_START_SHARE))
    for slot in range(4):
        drawn = hover == slot
        assert (drawn & ~coin).double().mean().item() == pytest.approx(sampler.hover_probability[slot].item(), abs=4e-3)
        assert (drawn & coin).double().mean().item() == pytest.approx(sampler.near_probability[slot].item(), abs=4e-3)
    assert not bool((coin & (hover == 3)).any())
    # Without statistics (playback) the coin is rule 甲's share.
    term._update_statistics = False
    assert term._near_coin_shares(WRAP_START_SHARE) == WRAP_START_SHARE


def test_the_start_pool_amendment_skips_the_start_rule_and_the_pool_share_only():
    from manipulation.tasks.kestrel.core.checkpoint.shared_contract import contract_diff
    from manipulation.tasks.kestrel.task import runner as stage_runner

    amend = stage_runner.KestrelRunner.RESUME_AMENDMENTS["start_pool"]
    assert amend("unified") == "unified"
    with pytest.raises(ValueError):
        amend("rule_jia")
    pool = {"original_reset_share": 0.7, "states_per_target": 256}
    saved = {"stage": {"start": {"start_type": "rule_jia", "near_share": 0.5}}, "training": {"continuation_pool": pool}}
    live = {"stage": {"start": {"start_type": "unified", "near_share": 0.5, "start_pool": {"near_priority_floor": 0.2}}},
            "training": {"continuation_pool": dict(pool, original_reset_share=0.8)}}
    stage_runner._require_start_pool_change(saved, live)
    for wrong in ((live, live), (saved, saved)):
        with pytest.raises(ValueError):
            stage_runner._require_start_pool_change(*wrong)
    skip = stage_runner.KestrelRunner.resume_contract_skip(SimpleNamespace(_amendments={"start_pool": "unified"}))
    assert contract_diff(saved, live, {}, skip=skip) == []
    # Anything else of the pool still differs.
    other = {**live, "training": {"continuation_pool": dict(pool, original_reset_share=0.8, states_per_target=128)}}
    assert contract_diff(saved, other, {}, skip=skip) == [
        "contract.training.continuation_pool.states_per_target: saved 256, live 128"]
    assert len(contract_diff(saved, live, {}, skip=stage_runner.KestrelRunner.resume_contract_skip(
        SimpleNamespace(_amendments={})))) == 3

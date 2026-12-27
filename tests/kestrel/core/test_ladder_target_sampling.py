"""The in-episode ladder's target sampler (core/targets/target_sampling.py LadderTargetSampler; plan B A8, K-generic
since plan C: the K rows of the task's ladder layout, B 13 and A 22)."""

import random

import pytest
import torch

from manipulation.tasks.kestrel.core.rl.episode_metrics import expand_tables
from manipulation.tasks.kestrel.core.targets import target_sampling
from manipulation.tasks.kestrel.core.targets.target_sampling import LadderTargetSampler
from tests.kestrel.task.pool_fakes import LAYOUTS

# Two objects: targets 11, 12, 13 on object 0; 21, 22 on object 1.
TARGETS = (11, 12, 13, 21, 22)
OBJECTS = torch.tensor([0, 0, 0, 1, 1])
LABELS = {name: layout.labels() for name, layout in LAYOUTS.items()}
# Layout T's rows (the port's only layout, ladder.LADDER_LAYOUT_NAMES).
ROWS = LABELS["T"]
K = len(ROWS)


def _sampler(rows=ROWS, **kwargs):
    # Every target its own grasp here (test_grasp_keyed_sampling.py: grasps of several rows).
    return LadderTargetSampler(TARGETS, OBJECTS, 2, "cpu",
                               near_share=0.5, row_labels=rows, grasp_of_target=TARGETS, **kwargs)


def _reference(events, slots=len(TARGETS), reach=None, counts=None, rows=K):
    """The specification: the recursion applied one event at a time in the canonical (step, rank, env) order, in
    plain Python floats (IEEE double, the kernel's operations in the kernel's order)."""
    reach = [[0.0] * rows for _ in range(slots)] if reach is None else [list(row) for row in reach]
    counts = [0] * slots if counts is None else list(counts)
    for step, rank, env, slot, h in sorted(events, key=lambda row: (row[0], row[1], row[2])):
        counts[slot] += 1
        weight = max(1.0 / 16.0, 1.0 / counts[slot])
        for k in range(rows):
            reached = 1.0 if h >= k + 1 else 0.0
            value = reach[slot][k]
            reach[slot][k] = min(1.0, max(0.0, value + weight * (reached - value)))
    return reach, counts


def _events(count, seed, slots=(0, 1, 2, 3, 4), rows=K):
    rng = random.Random(seed)
    # Unique (step, rank, env) keys: one row per environment and step.
    keys = rng.sample([(step, rank, env) for step in range(40) for rank in range(2) for env in range(8)], count)
    return [(step, rank, env, rng.choice(slots), rng.randint(0, rows)) for step, rank, env in keys]


def _tensor(events):
    # The start type column: native hover endings (the near items: test_unified_start_pool.py).
    rows = torch.tensor(events, dtype=torch.long).reshape(-1, 5)
    return torch.cat((rows, torch.zeros_like(rows[:, :1])), 1)


@pytest.mark.parametrize("arm", ["T"])
def test_ordered_update_with_duplicate_slots_is_the_sequential_recursion_bit_for_bit(arm):
    # Slot 0 receives most events: it crosses its 16th sample, where the weight turns from 1/n into 1/16 and the
    # order of its events starts to matter.
    rows = len(LABELS[arm])
    events = _events(90, seed=3, slots=(0, 0, 0, 0, 1, 2, 3), rows=rows)
    sampler = _sampler(LABELS[arm])
    assert sampler.rows == rows and sampler.row_reach.shape == (len(TARGETS), rows)
    shuffled = list(events)
    random.Random(7).shuffle(shuffled)
    sampler.apply(_tensor(shuffled))
    reach, counts = _reference(events, rows=rows)
    assert sampler.outcomes.tolist() == counts and counts[0] > 16
    assert sampler.row_reach.tolist() == reach
    if arm == "A":
        return
    # The order is the canonical one: the same events with slot 0's bands in another order end elsewhere.
    reordered = sorted(events, key=lambda row: (row[0], row[1], row[2]))
    zeros = [index for index, row in enumerate(reordered) if row[3] == 0]
    bands = [reordered[index][4] for index in zeros][::-1]
    for index, band in zip(zeros, bands):
        reordered[index] = (*reordered[index][:4], band)
    assert _reference(reordered)[0][0] != reach[0]


def test_the_first_sample_replaces_the_prior_and_the_first_sixteen_are_a_running_mean():
    sampler = _sampler()
    confirmed = [K, 0, 5, 10] * 4
    sampler.apply(_tensor([(step, 0, 0, 3, h) for step, h in enumerate(confirmed[:1])]))
    assert sampler.row_reach[3].tolist() == [1.0] * K
    sampler.apply(_tensor([(step + 1, 0, 0, 3, h) for step, h in enumerate(confirmed[1:])]))
    mean = torch.tensor([[float(h >= k) for k in range(1, K + 1)] for h in confirmed], dtype=torch.float64).mean(0)
    torch.testing.assert_close(sampler.row_reach[3], mean, rtol=0, atol=1e-15)
    assert sampler.outcomes.tolist() == [0, 0, 0, 16, 0]
    torch.testing.assert_close(sampler.final_reach[3], torch.tensor(0.25, dtype=torch.float64))
    torch.testing.assert_close(sampler.progress[3], mean.mean())


def test_updates_split_at_any_boundary_equal_one_update_and_an_empty_update_changes_nothing():
    events = sorted(_events(120, seed=11), key=lambda row: (row[0], row[1], row[2]))
    whole = _sampler()
    whole.apply(_tensor(events))
    split = _sampler()
    for part in (events[:17], events[17:18], [], events[18:70], events[70:]):
        before = (split.row_reach.clone(), split.outcomes.clone(), split.probability.clone())
        split.apply(_tensor(part))
        if not part:
            assert all(torch.equal(a, b) for a, b in zip(before, (split.row_reach, split.outcomes,
                                                                   split.probability)))
    assert torch.equal(split.row_reach, whole.row_reach) and torch.equal(split.outcomes, whole.outcomes)
    assert torch.equal(split.probability, whole.probability)


def _set(sampler, slot, reach, samples=20):
    sampler.row_reach[slot] = torch.tensor(reach, dtype=torch.float64)
    sampler.outcomes[slot] = samples
    sampler._publish()


def _q(final):
    """Rule Q (user 12-18) in plain Python floats, the specification: x = (1 - s)^2, its mean mu over the sampler's
    grasps, G P = 1 + (x - mu) / max(mu / (1 - 0.55), (1 - mu) / (5 - 1))."""
    x = [(1.0 - s) ** 2 for s in final]
    mu = sum(x) / len(x)
    scale = max(mu / 0.45, (1.0 - mu) / 4.0)
    return [(1.0 + (value - mu) / scale) / len(x) for value in x]


def _rank(final, objects=20):
    """A rank-sized sampler (every grasp one target, objects round robin) whose grasps have the final reaches
    ``final`` (every row alike) and 20 counted episodes each."""
    count = len(final)
    ids = tuple(range(1, count + 1))
    sampler = LadderTargetSampler(ids, torch.arange(count) % objects, objects, "cpu", near_share=0.5, row_labels=ROWS,
                                  grasp_of_target=ids)
    sampler.row_reach.copy_(torch.tensor(final, dtype=torch.float64)[:, None].expand(-1, K))
    sampler.outcomes.fill_(20)
    sampler._publish()
    return sampler


def test_rule_q_is_the_uniform_draw_over_the_grasps_when_every_final_reach_is_equal():
    # Cold start (every s = 0, all unseen), and equal reaches: every grasp of the sampler alike, whatever its object
    # (object 0 holds three of the five grasps, so three fifths of the draw).
    sampler = _sampler()
    uniform = torch.full((5,), 0.2, dtype=torch.float64)
    torch.testing.assert_close(sampler.probability, uniform, rtol=0, atol=1e-15)
    torch.testing.assert_close(sampler.uniform_probability, uniform, rtol=0, atol=0)
    for final in (0.7, 1.0):
        for slot in range(5):
            _set(sampler, slot, [final] * K)
        torch.testing.assert_close(sampler.probability, uniform, rtol=0, atol=1e-15)


def test_rule_q_matches_its_formula_and_bounds_on_synthetic_statistics():
    """500 grasps (a rank at 8 x 25 objects x 20 grasps): random final reaches, a 10 % failing tail (s = 0) and a
    solved band (s = 1); the probabilities are the formula's, sum to one, stay within [0.55, 5] x uniform and fall as
    the final reach rises. No progress term: the other rows' reaches do not matter."""
    generator = torch.Generator().manual_seed(7)
    final = torch.rand(500, generator=generator, dtype=torch.float64)
    final[:50], final[50:120] = 0.0, 1.0
    sampler = _rank(final.tolist())
    expected = torch.tensor(_q(final.tolist()), dtype=torch.float64)
    torch.testing.assert_close(sampler.grasp_probability, expected, rtol=1e-12, atol=0)
    torch.testing.assert_close(sampler.probability.sum(), torch.tensor(1.0, dtype=torch.float64), rtol=0, atol=1e-12)
    ratio = sampler.grasp_probability * 500
    assert float(ratio.min()) >= 0.55 * (1 - 1e-12) and float(ratio.max()) <= 5.0 * (1 + 1e-12)
    order = torch.argsort(final, stable=True)
    assert bool((sampler.grasp_probability[order].diff() <= 1e-18).all())
    # The progress rows are not read: other reaches below the final row leave the probabilities as they are.
    before = sampler.grasp_probability.clone()
    sampler.row_reach[:, :-1] = torch.rand(500, K - 1, generator=generator, dtype=torch.float64)
    sampler._publish()
    assert torch.equal(sampler.grasp_probability, before)


def test_rule_q_extreme_cases():
    """The late-training cases of DESIGN.md 3.4 at G = 500: 50 failing among 450 solved take half the draw (each at the
    5 x cap); one failing among 499 solved takes 1 % (the cap); one solved grasp with one recent failure (s = 15/16)
    among solved ones gets 1.016 x uniform (a fixed-epsilon mixture gave it 75 %); one solved grasp among failing ones
    keeps the 0.55 x floor."""
    sampler = _rank([0.0] * 50 + [1.0] * 450)
    shares = sampler.grasp_probability
    torch.testing.assert_close(shares[:50].sum(), torch.tensor(0.5, dtype=torch.float64), rtol=0, atol=1e-12)
    torch.testing.assert_close(shares[:50] * 500, torch.full((50,), 5.0, dtype=torch.float64), rtol=0, atol=1e-12)
    sampler = _rank([0.0] + [1.0] * 499)
    torch.testing.assert_close(sampler.grasp_probability[0], torch.tensor(0.01, dtype=torch.float64), rtol=0,
                               atol=1e-15)
    sampler = _rank([15 / 16] + [1.0] * 499)
    assert float(sampler.grasp_probability[0] * 500) == pytest.approx(1.0156, abs=1e-4)
    sampler = _rank([1.0] + [0.0] * 499)
    torch.testing.assert_close(sampler.grasp_probability[0] * 500, torch.tensor(0.55, dtype=torch.float64), rtol=0,
                               atol=1e-12)


def test_the_object_partition_does_not_change_the_probabilities():
    """Normalized over the sampler's grasps, not per object (user 12-18): the same grasps and statistics with another
    object partition give the same probabilities bit for bit; an object's share is the sum of its grasps'."""
    generator = torch.Generator().manual_seed(3)
    final = torch.rand(60, generator=generator, dtype=torch.float64).tolist()
    one, other = _rank(final, objects=3), _rank(final, objects=12)
    assert torch.equal(one.probability, other.probability)
    shares = torch.zeros(3, dtype=torch.float64).index_add_(0, one.target_object, one.probability)
    torch.testing.assert_close(shares.sum(), torch.tensor(1.0, dtype=torch.float64), rtol=0, atol=1e-12)


def _splitmix(grasp_id, seed=20261218):
    """The easy cohort's key in Python integers (the specification of the sampler's uint64 arithmetic)."""
    mask = 2 ** 64 - 1
    z = (grasp_id + seed * 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return z ^ (z >> 31)


def test_the_easy_cohort_takes_the_first_mastered_grasps_and_keeps_them(monkeypatch):
    """The forgetting watch (user 12-18): mastery (s >= 0.9 with 16 samples) lets a grasp join until the cohort is full
    (two members here); grasps mastered at the same publication join in the order of the seeded hash of their id; a
    member that regresses stays, and the metrics show it. Mastery has no other effect on the probabilities."""
    monkeypatch.setattr(target_sampling, "LADDER_EASY_COHORT_GRASPS", 2)
    sampler = _sampler()
    # One lucky episode (s = 1 at n = 1): not mastered, not a member; its priority is its final reach's alone.
    sampler.apply(_tensor([(0, 0, 0, 3, K)]))
    assert not bool(sampler.mastered[3]) and not bool(sampler.easy_cohort.any())
    torch.testing.assert_close(sampler.grasp_probability,
                               torch.tensor(_q(sampler.final_reach.tolist()), dtype=torch.float64), rtol=1e-12, atol=0)
    _set(sampler, 3, [1.0] * K, samples=15)
    assert not bool(sampler.easy_cohort.any())
    _set(sampler, 3, [0.95] * K, samples=16)
    assert sampler.easy_cohort.tolist() == [False, False, False, True, False]
    # Three grasps mastered at once with one place left: the first of them in the hash order joins.
    for slot in (0, 1, 4):
        sampler.row_reach[slot] = 0.92
        sampler.outcomes[slot] = 30
    sampler._publish()
    first = min((0, 1, 4), key=lambda slot: _splitmix(TARGETS[slot]))
    assert sampler.easy_cohort.tolist() == [slot in (3, first) for slot in range(5)]
    # Full: a later mastery joins nobody; the member that regresses stays.
    _set(sampler, 2, [0.99] * K, samples=40)
    _set(sampler, 3, [0.3] * K, samples=40)
    assert sampler.easy_cohort.tolist() == [slot in (3, first) for slot in range(5)]
    metrics = sampler.metrics()
    assert metrics["Curriculum/ladder_sampler/easy_cohort/grasps"] == 2.0
    assert metrics["Curriculum/ladder_sampler/easy_cohort/mastered"] == 1.0
    assert metrics["Curriculum/ladder_sampler/easy_cohort/below_half"] == 1.0
    assert metrics["Curriculum/ladder_sampler/easy_cohort/mean_final_reach"] == pytest.approx((0.3 + 0.92) / 2)
    # The update's counted episodes of the members (before its joins): two of three confirmed the final row; the
    # non-members' and the uncounted endings are not theirs.
    other = next(slot for slot in (0, 1, 4) if slot != first)
    sampler.apply(_tensor([(50, 0, 0, 3, K), (50, 0, 1, first, K), (50, 0, 2, first, 4), (50, 0, 3, other, K),
                           (50, 0, 4, -1, K)]))
    metrics = sampler.metrics()
    assert metrics["Curriculum/ladder_sampler/easy_cohort/episodes"] == 3.0
    assert metrics["Curriculum/ladder_sampler/easy_cohort/success_rate"] == pytest.approx(2 / 3)
    sampler.apply(_tensor([]))
    metrics = sampler.metrics()
    assert metrics["Curriculum/ladder_sampler/easy_cohort/episodes"] == 0.0
    assert "Curriculum/ladder_sampler/easy_cohort/success_rate" not in metrics


def test_the_easy_cohort_order_is_a_seeded_hash_of_the_global_grasp_id():
    """The join order is the same for a grasp on whichever rank holds it: two samplers over different grasp sets order
    their common grasps alike, by the hash of the seed and the id."""
    ids = (5, 17, 23, 42, 77, 101, 230)
    for held in (ids, ids[1::2] + (999,)):
        sampler = LadderTargetSampler(held, torch.zeros(len(held), dtype=torch.long), 1, "cpu",
                                      near_share=0.5, row_labels=ROWS,
                                      grasp_of_target=held)
        order = [sampler.grasp_ids[k] for k in sampler._cohort_order.tolist()]
        assert order == sorted(held, key=_splitmix)


def test_checkpoint_round_trip_and_invalid_states_are_rejected_without_mutation(monkeypatch):
    monkeypatch.setattr(target_sampling, "LADDER_EASY_COHORT_GRASPS", 2)
    sampler = _sampler()
    sampler.apply(_tensor(_events(60, seed=5)))
    _set(sampler, 1, [0.95] * K, samples=20)
    state = sampler.state_dict()
    assert state["version"] == 4 and state["easy_cohort"] == [False, True, False, False, False]
    other = _sampler()
    other.load_state_dict(state)
    assert torch.equal(other.row_reach, sampler.row_reach) and torch.equal(other.outcomes, sampler.outcomes)
    assert torch.equal(other.probability, sampler.probability)
    assert torch.equal(other.easy_cohort, sampler.easy_cohort)
    fresh = _sampler()
    before = fresh.state_dict()
    seen = next(slot for slot, count in enumerate(state["outcomes"]) if count)
    for change in (dict(kind="success_ema"), dict(target_ids=list(TARGETS[::-1])), dict(version=2),
                   dict(row_reach=state["row_reach"][:-1]),
                   dict(row_reach=[[1.5] * K] + state["row_reach"][1:]),
                   dict(row_reach=[row[:-1] for row in state["row_reach"]]),
                   dict(outcomes=[0 if slot == seen else count for slot, count in enumerate(state["outcomes"])]),
                   # The easy cohort: its length, plain bools, at most its size, every member with mastery's samples.
                   dict(easy_cohort=state["easy_cohort"][:-1]), dict(easy_cohort=[0, 1, 0, 0, 0]),
                   dict(easy_cohort=[True] * 5),
                   dict(easy_cohort=[slot == 0 for slot in range(5)], outcomes=[15] + state["outcomes"][1:])):
        with pytest.raises(ValueError):
            fresh.load_state_dict({**state, **change})
        assert fresh.state_dict() == before
    # A sampler of other rows refuses this one's state, and the reverse.
    other_arm = _sampler(ROWS[:-1])
    with pytest.raises(ValueError):
        other_arm.load_state_dict(state)
    with pytest.raises(ValueError):
        fresh.load_state_dict(other_arm.state_dict())
    for rows in ((), ("01_0", "01_0"), ("01_0", "")):
        with pytest.raises(ValueError):
            _sampler(rows)


def test_metrics_report_per_target_tables_and_constant_size_summaries():
    sampler = _sampler()
    sampler.apply(_tensor([(0, 0, 0, 1, K), (0, 0, 1, 1, 3), (1, 0, 0, 3, 9)]))
    metrics = expand_tables(sampler.metrics())
    # The tags name the layout's rows (its labels: row k is ROWS[k - 1]).
    assert metrics[f"Curriculum/target_sampling/12/row_reach_{ROWS[2]}"] == 1.0
    assert metrics[f"Curriculum/target_sampling/12/row_reach_{ROWS[3]}"] == 0.5
    assert metrics["Curriculum/target_sampling/12/samples"] == 2.0
    assert metrics["Curriculum/target_sampling/12/final_reach"] == 0.5
    assert metrics["Curriculum/target_sampling/21/progress"] == pytest.approx(9 / K)
    assert metrics[f"Curriculum/ladder_sampler/row_{ROWS[8]}/targets_reach_ge_0.5"] == 2.0
    assert metrics[f"Curriculum/ladder_sampler/row_{ROWS[3]}/targets_reach_ge_0.9"] == 1.0
    assert metrics["Curriculum/ladder_sampler/targets_unseen"] == 3.0
    assert metrics["Curriculum/ladder_sampler/events"] == 3.0
    # The grasp-level columns (every target its own grasp here) and their five summaries are additive.
    grasps = [key for key in metrics if key.startswith(("Curriculum/grasp_sampling/", "Curriculum/ladder_sampler/grasps/"))]
    assert len(grasps) == len(TARGETS) * (K + 9) + 5
    assert metrics["Curriculum/grasp_sampling/grasp_12/samples"] == 2.0
    summaries = [key for key in metrics if not key.startswith("Curriculum/target_sampling/") and key not in grasps]
    # 2 K row counts, the six target and grasp summaries, the easy cohort's four counts (no member and no episode:
    # its mean final reach and success rate dropped) and the start pool's five (no start draw: no fallback rate).
    assert len(summaries) == 2 * K + 15
    assert metrics["Curriculum/ladder_sampler/start_pool/realized_near_share"] == 0.0
    assert metrics["Curriculum/ladder_sampler/easy_cohort/grasps"] == 0.0
    assert "Curriculum/ladder_sampler/easy_cohort/mean_final_reach" not in metrics
    assert len(metrics) == len(summaries) + len(grasps) + len(TARGETS) * (K + 4)
    assert _sampler(reports=False).metrics() == {}


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


@CUDA
def test_the_cuda_kernel_equals_the_cpu_kernel_bit_for_bit():
    events = _tensor(_events(200, seed=17, slots=(0, 0, 1, 2, 3, 4)))
    cpu = _sampler()
    cpu.apply(events)
    cuda = LadderTargetSampler(TARGETS, OBJECTS, 2, "cuda", near_share=0.5, row_labels=ROWS, grasp_of_target=TARGETS)
    cuda.apply(events.cuda())
    assert torch.equal(cuda.row_reach.cpu(), cpu.row_reach) and torch.equal(cuda.outcomes.cpu(), cpu.outcomes)
    torch.testing.assert_close(cuda.probability.cpu(), cpu.probability, rtol=0, atol=1e-15)


@CUDA
def test_the_update_boundary_takes_no_host_synchronization_on_cuda():
    """The update boundary's apply and publication (rule Q, the easy cohort's joins and episode counts) and the metrics'
    device part run without a host synchronization (torch's sync debug mode raises on one), at a rank's 500 grasps
    with joins on the way; the result equals the CPU sampler's."""
    final = torch.rand(500, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    ids = tuple(range(1, 501))
    events = torch.stack((torch.arange(4000), torch.zeros(4000, dtype=torch.long), torch.arange(4000) % 64,
                          torch.randint(0, 500, (4000,), generator=torch.Generator().manual_seed(6)),
                          torch.full((4000,), K)), 1)
    samplers = []
    for device in ("cpu", "cuda"):
        sampler = LadderTargetSampler(ids, torch.arange(500, device=device) % 20, 20, device,
                                      near_share=0.5, row_labels=ROWS,
                                      grasp_of_target=ids)
        sampler.row_reach.copy_(final.to(device)[:, None].expand(-1, K))
        sampler.outcomes.fill_(15)
        sampler.apply(events[:10].to(device))
        samplers.append(sampler)
    cpu, cuda = samplers
    cpu.apply(events[10:])
    rest = events[10:].cuda()
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        cuda.apply(rest)
        values, finish = cuda.metric_device_part()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert int(cuda.easy_cohort.sum()) == 32 and torch.equal(cuda.easy_cohort.cpu(), cpu.easy_cohort)
    torch.testing.assert_close(cuda.probability.cpu(), cpu.probability, rtol=0, atol=1e-15)
    assert finish(values.cpu().numpy())["easy_cohort"] == cpu.metric_part()["easy_cohort"]



def test_rank_local_samplers_of_disjoint_objects_merge_to_the_one_process_metrics():
    """Rank-local (task/course/rank_local.py): two samplers over the two objects' targets, each applying the
    stream's events of its own targets (slots renumbered, the same canonical order), hold the one sampler's rows and
    counts bit for bit and rule Q's probabilities over their own grasps (normalized over the rank), and their parts -
    padded to the larger local count - merge to the one sampler's metrics exactly except the probabilities, whichever
    part comes first."""
    events = _events(150, seed=23)
    whole = _sampler()
    whole.apply(_tensor(events))
    locals_ = []
    for slots in ((0, 1, 2), (3, 4)):
        ids = tuple(TARGETS[slot] for slot in slots)
        local = LadderTargetSampler(ids, torch.zeros(len(slots), dtype=torch.long), 1, "cpu",
                                    near_share=0.5, row_labels=ROWS,
                                    grasp_of_target=ids, reports=False)
        local.apply(_tensor([(step, rank, env, slots.index(slot), h) for step, rank, env, slot, h in events
                             if slot in slots]))
        for k, slot in enumerate(slots):
            assert torch.equal(local.row_reach[k], whole.row_reach[slot])
            assert torch.equal(local.outcomes[k], whole.outcomes[slot])
        torch.testing.assert_close(local.probability, torch.tensor(_q(local.final_reach.tolist()),
                                                                   dtype=torch.float64), rtol=1e-12, atol=0)
        locals_.append(local)
    assert locals_[1].metrics() == {}
    parts = [local.metric_part(padded=3, padded_grasps=3) for local in locals_]
    assert all(part["table"].shape == parts[0]["table"].shape for part in parts)

    def shared(metrics):
        return {key: value for key, value in expand_tables(metrics).items()
                if not key.endswith(("/probability", "/w_hover", "/w_near"))}

    for order in (parts, parts[::-1]):
        assert shared(LadderTargetSampler.merge_metric_parts(order, ROWS)) == shared(whole.metrics())


def test_uncounted_rows_change_nothing_and_need_no_host_selection():
    """The reset's packet keeps an uncounted ending with target slot -1 (no host selection at the boundary): the
    sampler skips it - the same table as the counted rows alone - and counts only the counted events."""
    events = _events(80, seed=31)
    rng = random.Random(3)
    uncounted = [(step, rank, env, -1, rng.randint(-5, 99)) for step, rank, env, _, _ in _events(40, seed=32)]
    mixed = events + uncounted
    rng.shuffle(mixed)
    counted, both = _sampler(), _sampler()
    counted.apply(_tensor(events))
    both.apply(_tensor(mixed))
    for name in ("row_reach", "outcomes", "probability"):
        assert torch.equal(getattr(both, name), getattr(counted, name)), name
    assert int(both.applied_events) == len(events)
    with pytest.raises(ValueError):
        _sampler().apply(_tensor([(0, 0, 0, -2, 1)]))


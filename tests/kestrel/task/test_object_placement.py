"""env.object_placement "replicated": every rank holds every target and the ranks share one target sampler
(task/course/rank_local.py, core/targets/target_sampling.py), on gloo ranks without the simulator:

- the sampler's state and probabilities do not depend on which rank saw an ending nor on the number of ranks, and are
  equal on every rank bit for bit; one update's step is the ordered recursion averaged over the endings' orders;
- a PPO boundary is one all_reduce of the summed counts, one of the start monitors and one of the failure word, also
  when a rank fails;
- the log over the ranks equals one process's over the same stream (counts summed, per-target tables from rank 0);
- the continuation pool splits a target's floor over the ranks and counts the restores without a stored row;
- a checkpoint of three ranks resumes on three exactly and on two or one with the sampler alone;
- ranks with other targets or another order are refused at the setup."""
from __future__ import annotations

import itertools
import math
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from manipulation.tasks.kestrel.core.rl.episode_metrics import expand_tables, pool_episode_totals, totals_means
from manipulation.tasks.kestrel.core.targets.target_sampling import LADDER_REACH_EPISODES, LadderTargetSampler
from tests.kestrel.task import test_rank_local as ranks
from tests.kestrel.task.test_rank_local import GRASP_OF, K, OBJECT_OF, ROWS, TARGETS, Counter, _init, _same

LAYOUT = {"object_placement": "replicated", "max_local_targets": len(TARGETS),
          "max_local_grasps": len(set(GRASP_OF.values()))}
CATALOG = ((0, 1, 2),)


def _sampler(shared=True):
    return ranks._Reset(TARGETS, reports=True, shared=shared)._target_sampler


def _endings(generator, count):
    """(count, 6) int64 rows of LADDER_OUTCOME_COLUMNS: some uncounted (slot -1), hover and near starts."""
    def draw(low, high):
        return torch.randint(low, high, (count,), generator=generator)

    return torch.stack((draw(0, 16), draw(0, 3), draw(0, 64), draw(-1, len(TARGETS)), draw(0, K + 1), draw(0, 2)), 1)


def _published(sampler):
    return {name: getattr(sampler, name) for name in
            ("row_reach", "outcomes", "near_reach", "near_outcomes", "probability", "grasp_probability", "easy_cohort",
             "easy_cohort_events", "easy_cohort_successes", "last_start_counts", "applied_events",
             "applied_near_events")}


# -- the sampler -------------------------------------------------------------------------------------------------------


def test_the_shared_sampler_depends_neither_on_the_split_of_the_endings_nor_on_the_number_of_ranks():
    """The same endings of ten updates split at random over one, two and three ranks (one of three without any) and in
    another order: the same state and probabilities, bit for bit; an update without endings changes nothing."""
    generator = torch.Generator().manual_seed(3)
    runs = {count: [_sampler() for _ in range(count)] for count in (1, 2, 3)}
    for update in range(10):
        events = _endings(generator, 0 if update == 4 else 5 + 40 * update)
        before = {name: value.clone() for name, value in _published(runs[1][0]).items()}
        for count, samplers in runs.items():
            shuffled = events[torch.randperm(len(events), generator=generator)]
            owner = torch.randint(0, 2 if count == 3 else count, (len(events),), generator=generator)
            total = sum(sampler.statistics(shuffled[owner == rank]) for rank, sampler in enumerate(samplers))
            for sampler in samplers:
                sampler.apply_statistics(total.clone())
                assert _same(_published(sampler), _published(runs[1][0])), (update, count)
        if update == 4:
            after = _published(runs[1][0])
            assert all(torch.equal(before[name], after[name]) for name in ("row_reach", "near_reach", "probability"))
    assert runs[1][0].outcomes.sum() > 0 and runs[1][0].near_outcomes.sum() > 0
    # One process feeds its packet to apply(): the same step.
    single, events = _sampler(), _endings(generator, 50)
    single.apply(events)
    reference = _sampler()
    reference.apply_statistics(sum(_sampler().statistics(part) for part in events.split(20)))
    assert _same(_published(single), _published(reference))


def _rows_of_one_grasp(confirmed):
    """Hover endings of target 111 (alone on its grasp) with the confirmed rows ``confirmed``, in order."""
    return torch.tensor([[step, 0, 0, TARGETS.index(111), h, 0] for step, h in enumerate(confirmed)])


def _after(shared, earlier, confirmed):
    sampler = _sampler(shared)
    for h in earlier:
        sampler.apply(_rows_of_one_grasp([h]))
    sampler.apply(_rows_of_one_grasp(confirmed))
    return sampler.row_reach[sampler.grasp_ids.index(GRASP_OF[111])].clone()


def test_one_shared_step_is_the_ordered_update_averaged_over_the_orders_of_its_endings():
    earlier = [K if index % 3 else 1 for index in range(20)]
    confirmed = [0, K, 2, K - 1]
    every_order = torch.stack([_after(False, earlier, order) for order in itertools.permutations(confirmed)])
    step = _after(True, earlier, confirmed)
    torch.testing.assert_close(step, every_order.mean(0), rtol=0, atol=1e-15)
    # The orders themselves differ by at most the spread of the update's weights.
    weights = torch.tensor([(1 / 16) * (15 / 16) ** (len(confirmed) - 1 - j) for j in range(len(confirmed))],
                           dtype=torch.float64)
    bound = (weights - weights.mean()).clamp_min(0).sum()
    assert 0 < (every_order - step).abs().max() <= bound + 1e-15
    # One ending, endings that agree, and a running mean (n + m <= 16): the ordered update itself.
    for before, now in ((earlier, [3]), (earlier, [5] * 40), (earlier[:6], confirmed), ([], confirmed * 4)):
        assert len(set(now)) == 1 or len(before) + len(now) <= LADDER_REACH_EPISODES
        torch.testing.assert_close(_after(True, before, now), _after(False, before, now), rtol=0, atol=1e-14)


def test_one_shared_step_stays_close_to_the_ordered_update_on_random_endings():
    """Synthetic endings with a success rate of one half after 100 earlier ones: the difference has no bias, and its rms
    is about 0.01 for 8 endings of a grasp in one update (0.045 for 32); a run with thousands of grasps has
    well below one."""
    generator = torch.Generator().manual_seed(1)
    w = 1 / LADDER_REACH_EPISODES
    for m, rms in ((2, 0.002), (8, 0.012), (32, 0.05)):
        outcomes = (torch.rand(20000, m, generator=generator) < 0.5).double()
        weights = w * (1 - w) ** torch.arange(m - 1, -1, -1, dtype=torch.float64)
        difference = outcomes @ (weights - (1 - (1 - w) ** m) / m)
        assert difference.pow(2).mean().sqrt() < rms and difference.mean().abs() < 4 * rms / math.sqrt(20000)


# -- the continuation pool ---------------------------------------------------------------------------------------------


def test_the_ranks_share_a_targets_floor_and_the_restores_without_a_stored_row_are_counted():
    from manipulation.tasks.kestrel.task.pool.core import ContinuationPoolConfig

    cfg = ContinuationPoolConfig()
    assert [cfg.rank_floor(count) for count in (1, 2, 3, 8, 16, 100)] == [16, 8, 6, 2, 1, 1]
    runner = ranks._runner(0, 1, "/unused", layout=LAYOUT, shards=CATALOG, placement="replicated")
    _update(runner, 0, 1, 0)
    pool = runner._continuation_pool
    pool.after_update()
    pool._restore_requests.zero_()
    stored = pool.pool.count[pool._target_index.slots(torch.tensor(TARGETS))] > 0
    assert 0 < int(stored.sum())
    lanes = torch.arange(16)
    targets = torch.tensor(TARGETS)[lanes % len(TARGETS)]
    missing = torch.isin(targets, torch.tensor(TARGETS)[~stored])
    # The first lanes always start natively, the others continue from the pool.
    continues = pool._lane_hash(lanes) >= pool.cfg.original_reset_share
    pool.plan_reset(lanes, targets)
    assert pool._restore_requests.tolist() == [float(continues.sum()), float((continues & ~missing).sum())]
    metrics = pool.after_update()
    assert metrics["continuation_pool_restore/requests"] == float(continues.sum())
    assert metrics["continuation_pool_restore/no_stored_state_share"] == pytest.approx(
        float((continues & missing).sum()) / float(continues.sum()))
    assert pool._restore_requests.tolist() == [0.0, 0.0]


# -- ranks -------------------------------------------------------------------------------------------------------------


def _runner(rank, world_size, path):
    runner = ranks._runner(rank, world_size, path, layout=LAYOUT, shards=CATALOG, placement="replicated")
    if world_size > 1:
        # The runner's own agreement: the statistics' vector is reserved with it.
        assert runner._distributed_state._statistics is not None
    return runner


def _split(count, update, world_size):
    """The rank of each of ``count`` items of an update: uneven, and the last rank has none in update 1."""
    generator = torch.Generator().manual_seed(17 * update + count)
    owner = (torch.rand(count, generator=generator) ** 2 * world_size).long()
    return owner.clamp_max(max(world_size - 2, 0)) if update == 1 else owner


def _monitors(update, world_size):
    """Every rank's start monitor of an update, (world_size, 2, 2, T): multiples of 1/1024, whose sums are exact and do
    not depend on the number of ranks."""
    generator = torch.Generator().manual_seed(100 + update)
    episodes = torch.randint(0, 4096, (2, 1, len(TARGETS)), generator=generator)
    successes = (episodes * torch.rand(episodes.shape, generator=generator)).long()
    # A target without episodes of either kind.
    whole = torch.cat((episodes, successes), 1) * (torch.arange(len(TARGETS)) != 1)
    parts = [torch.div(whole * part, world_size, rounding_mode="floor") for part in range(world_size + 1)]
    return torch.stack([after - before for before, after in itertools.pairwise(parts)]).double() / 1024


def _monitor_log(monitor, shared):
    """SettledWrapReset's log entries of a rank with that start monitor and, if any, the ranks' sum."""
    from types import SimpleNamespace

    from manipulation.tasks.kestrel.core.mdp.settled_wrap import SettledWrapReset

    reset = object.__new__(SettledWrapReset)
    reset._update_statistics = reset._failure_weighted_target_sampling = True
    reset._selected_target_ids = TARGETS
    reset._start_monitor, reset._shared_start_monitor = monitor, None
    reset._target_sampler = SimpleNamespace(metrics=dict)
    reset._env = SimpleNamespace(cfg=SimpleNamespace(RANK_LOCAL_TARGETS=True))
    if shared is not None:
        reset.install_shared_start_monitor(shared)
    return reset.sampling_metric_totals()


def _update(runner, update, world_size, rank, counter=None, label=0):
    """One update of the stream shared by every number of ranks (its endings, pool candidates and finished episodes),
    this rank's items of it only. ``label``: the frames' uid rank (0: the same uids on any number of ranks)."""
    pool = runner._continuation_pool
    endings = _endings(torch.Generator().manual_seed(update), 60)
    # A packet names slots; the queue is the reset's own.
    runner._reset_sampler._target_outcome_queue.append(
        torch.cat((endings, torch.ones(60, 1, dtype=torch.long)), 1)[_split(60, update, world_size) == rank])
    frames = ranks._frames(pool.state_codec, update, lambda target: label)
    # Every frame its own state (equal frames of one target are one row on a rank, but not across ranks).
    frames["fingerprint"] = torch.stack((frames["uid"], frames["uid"]), 1)
    owner = _split(len(frames["target"]), update, world_size)
    pool.candidates.append({name: value[owner == rank] for name, value in frames.items()})
    episodes = ranks._episodes(update)
    owner = _split(len(episodes["targets"]), update, world_size)
    pool.episode_groups.add(**{name: value[owner == rank] for name, value in episodes.items()})
    runner._reset_sampler.start_monitor.copy_(_monitors(update, world_size)[rank])
    if world_size > 1:
        runner._distributed_state.synchronize()
        if counter is not None:
            assert counter.take() == {"all_reduce": 3}, "the summed counts, the start monitors, the failure word"
    else:
        runner._reset_sampler.synchronize_target_outcomes()
    pool.before_update()


def _stream_worker(rank, path, world_size):
    _init(rank, path, world_size)
    os.environ["RANK"] = str(rank)
    try:
        counter = Counter()
        runner = _runner(rank, world_size, path)
        assert counter.take() == {"all_gather": 1}, "a setup is one all_gather"
        one = _runner(0, 1, path)
        one._reset_sampler._target_sampler.reports = True
        for update in range(4):
            _update(runner, update, world_size, rank, counter)
            _update(one, update, 1, 0)
            sampler, reference = runner._reset_sampler._target_sampler, one._reset_sampler._target_sampler
            assert _same(_published(sampler), _published(reference)), update
            pool, whole = runner._continuation_pool, one._continuation_pool
            assert pool.min_rows == pool.cfg.rank_floor(world_size) and whole.min_rows == pool.cfg.min_states_per_target
            assert pool.after_update() == {}
            expected = whole.after_update()
            part = runner._rank_part()
            # Every rank keeps the rows it recorded; together they are the one process's.
            gathered = [None] * world_size
            dist.all_gather_object(gathered, (part, pool.pool.uid.tolist(), _published(sampler)))
            assert sorted(uid for _, uids, _ in gathered for uid in uids) == sorted(whole.pool.uid.tolist())
            assert all(_same(state, gathered[0][2]) for _, _, state in gathered)
            assert all((part["sampler"] is None, len(part["pool"]["table"])) == ((False, len(TARGETS)) if r == 0 else
                                                                                 (True, 0))
                       for r, (part, _, _) in enumerate(gathered))
            # The start monitor: rank 0 logs the ranks' sum, the others no table.
            reset, whole_monitor = runner._reset_sampler, one._reset_sampler.start_monitor
            assert torch.equal(reset.start_monitor, _monitors(update, world_size)[rank])
            entries = _monitor_log(reset.start_monitor, reset.shared_start_monitor)
            assert (entries == {}) == (rank != 0)
            if rank == 0:
                pooled = pool_episode_totals([entries] + [{}] * (world_size - 1))
                assert expand_tables(pooled) == expand_tables(totals_means(_monitor_log(whole_monitor, None))) != {}
            counter.take()
            if rank == 0:
                metrics, pool_metrics = runner._merge_rank_parts([part for part, _, _ in gathered])
                assert expand_tables(metrics) == expand_tables(reference.metrics()), update
                assert ranks._without_timings(pool_metrics) == ranks._without_timings(expected), update
                assert any(key.startswith("ContinuationPool/") and key.endswith("/episodes")
                           for key in ranks._without_timings(expected))
        # A rank that fails before the sum still enters it; every rank raises at the failure word.
        runner._reset_sampler.fail_next = rank == world_size - 1
        match = "an injected boundary failure" if rank == world_size - 1 else f"failed on rank {world_size - 1}"
        with pytest.raises(RuntimeError, match=match):
            runner._distributed_state.synchronize()
        assert counter.take() == {"all_reduce": 3}
        # Ranks with the grasps in another order are refused once, at the setup.
        from manipulation.tasks.kestrel.task.course.rank_local import LocalLadderTaskState

        class _OtherOrder(LocalLadderTaskState):
            def plan(self, rank):
                return (world_size, 11, 12, 13, len(TARGETS), 21 + (rank == 1), 14, 15, 16, 17, 18, 19, 20)

        state = _OtherOrder(runner, "cpu")
        state.initialize()
        with pytest.raises(RuntimeError, match="must hold the same targets and grasps in the same order"):
            state.agree_setup(None)
        assert counter.take() == {"all_gather": 1}
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", (2, 3))
def test_every_rank_holds_one_process_s_sampler_and_the_log_is_the_sum_over_the_ranks(tmp_path, world_size):
    mp.spawn(_stream_worker, args=(str(tmp_path), world_size), nprocs=world_size, join=True)


def test_the_setup_plan_covers_the_whole_selection_and_the_order_of_the_shared_rows():
    from types import SimpleNamespace

    from manipulation.tasks.kestrel.task.course.rank_local import LocalLadderTaskState

    def plan(rank, targets=TARGETS, near=None):
        runner = ranks._plan_runner(rank, spawn=CATALOG[0], targets=targets)
        cfg = runner.task_env.cfg
        cfg.object_placement, cfg.object_shards = "replicated", CATALOG
        runner.rank_layout = dict(LAYOUT)
        grasps = tuple(sorted({GRASP_OF[t] for t in targets}))
        sampler = runner._reset_sampler._target_sampler
        runner._reset_sampler._target_sampler = SimpleNamespace(
            **vars(sampler), target_ids=tuple(targets), grasp_ids=grasps,
            near_item=torch.ones(len(grasps), dtype=torch.bool) if near is None else near)
        state = LocalLadderTaskState(runner, "cpu")
        state.world_size = 2
        return state.plan(rank)

    fields = LocalLadderTaskState.PLAN_FIELDS
    assert plan(0) == plan(1)
    other = plan(1, near=torch.tensor([True, True, True, True, False]))
    assert [name for name, a, b in zip(fields, plan(0), other) if a != b] == ["grasps"]
    with pytest.raises(ValueError, match="not its objects' targets"):
        plan(1, targets=TARGETS[:-1])
    with pytest.raises(ValueError, match="not its objects' targets"):
        plan(1, targets=TARGETS[::-1])


def _save_worker(rank, path):
    _init(rank, path, 3)
    try:
        counter = Counter()
        torch.manual_seed(100 + rank)
        runner = _runner(rank, 3, path)
        counter.take()
        for update in range(3):
            _update(runner, update, 3, rank, label=rank)
            runner._continuation_pool.after_update()
        counter.take()
        ranks._save(runner, 2, counter)
        saved = ranks._state(runner)
        assert saved["pool"]["rows"]["count"] > 0
        torch.save(saved["sampler"], f"{path}/sampler_{rank}.pt")
        # Another three ranks: every rank's rows, counters and generator states, exactly.
        resumed = _runner(rank, 3, path)
        torch.manual_seed(5)
        resumed.load(f"{path}/model_2.pt")
        got = ranks._state(resumed)
        for name in ("sampler", "pool", "rows", "rng"):
            assert _same(got[name], saved[name]), name
    finally:
        dist.destroy_process_group()


def _resume_two_worker(rank, path, model):
    _init(rank, path, 2)
    try:
        import contextlib
        import io

        runner = _runner(rank, 2, path)
        counter, text = Counter(), io.StringIO()
        with contextlib.redirect_stdout(text):
            runner.load(model)
        assert counter.take() == {"all_gather": 1}, "a resume is one status all_gather"
        saved = torch.load(model.replace("model_2.pt", "sampler_0.pt"), weights_only=True)
        gathered = [None, None]
        dist.all_gather_object(gathered, (_published(runner._reset_sampler._target_sampler), torch.get_rng_state()))
        assert _same(gathered[0][0], gathered[1][0]) and not torch.equal(gathered[0][1], gathered[1][1])
        assert _same(runner._reset_sampler.state_dict(), saved)
        assert len(runner._continuation_pool.pool.uid) == 0 and runner.current_learning_iteration == 2
        line = text.getvalue()
        if rank == 0:
            assert "Resume on 2 rank(s) of a checkpoint of 3 rank(s)" in line and "32 environments in total" in line
            assert f"{_saved_rows(model)} continuation-pool rows are dropped" in line
        else:
            assert "Resume on" not in line
        # It trains and saves; its own checkpoint then resumes on one process.
        _update(runner, 3, 2, rank, label=rank)
        runner._continuation_pool.after_update()
        ranks._save(runner, 4)
    finally:
        dist.destroy_process_group()


def _saved_rows(model):
    from manipulation.tasks.kestrel.core.checkpoint.schema import INFOS_KEY

    section = torch.load(model, weights_only=True)["infos"][INFOS_KEY]["state"]["target_sampler"]
    assert len(section["shards"]) == section["world_size"]
    return sum(entry["rows"] for entry in section["shards"])


def test_a_checkpoint_of_three_ranks_resumes_on_three_exactly_and_on_two_or_one_with_the_shared_sampler(tmp_path,
                                                                                                        capsys):
    three, two = tmp_path / "three", tmp_path / "two"
    three.mkdir()
    two.mkdir()
    mp.spawn(_save_worker, args=(str(three),), nprocs=3, join=True)
    model = str(three / "model_2.pt")
    assert _saved_rows(model) > 0
    mp.spawn(_resume_two_worker, args=(str(two), model), nprocs=2, join=True)
    single = _runner(0, 1, tmp_path)
    single.load(str(two / "model_4.pt"))
    assert "Resume on 1 rank(s) of a checkpoint of 2 rank(s)" in capsys.readouterr().out
    assert int(single._reset_sampler._target_sampler.outcomes.sum()) > 0
    # The other placement is another run: its checkpoint does not load as this one's.
    sharded = ranks._runner(0, 1, tmp_path, layout=ranks.ONE)
    with pytest.raises(ValueError, match="rank shards"):
        sharded.load(str(two / "model_4.pt"))
    # The rank_layout amendment continues its networks with a new sampler and pool, in either direction.
    switched = ranks._runner(0, 1, two, layout=ranks.ONE)
    switched._amendments = {"rank_layout": "fresh"}
    switched.load(str(two / "model_4.pt"))
    assert switched.current_learning_iteration == 4 and len(switched._continuation_pool.pool.uid) == 0
    assert int(switched._reset_sampler._target_sampler.outcomes.sum()) == 0
    assert set(switched._amendment_details["rank_layout"]["to"]) == {"training.rank_local.world_size",
                                                                     "training.rank_local.object_placement"}
    switched.current_learning_iteration = 5
    switched.save(str(two / "model_5.pt"))
    back = _runner(0, 1, tmp_path)
    back._amendments = {"rank_layout": "fresh"}
    back.load(str(two / "model_5.pt"))
    assert back.current_learning_iteration == 5 and int(back._reset_sampler._target_sampler.outcomes.sum()) == 0



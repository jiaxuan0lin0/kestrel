"""Kestrel's rank-local runs (task/course/rank_local.py; exp/fr3-b2-merge-20261126 stage 2) on two gloo
ranks, without the simulator, through the real StageRunner save and load, the real advantage scale and the real
continuation pool around a fake codec:

- one process and two ranks fed the SAME synthetic episode stream (every rank its own objects' targets; the candidate
  frames labelled with the same uids in both - the pool's own uids are rank-specific) hold the same ladder sampler
  state per parent grasp (a grasp of two rows beside another grasp on one object), rule Q's row probabilities over
  each one's own grasps (normalized over the rank, user 12-18) and the same pool rows, and the merged log equals the one
  process's sampler and pool metrics exactly (per target, the summaries, the episode groups) except the probabilities;
- counted on the process group (an object collective as the operations it runs): every PPO boundary is ONE all_reduce,
  every log ONE gather_object (all_gather + gather), every save point ONE all_gather and ONE broadcast, every resume
  ONE all_gather of the load status, every setup ONE all_gather - the same on every rank, also when a rank fails;
- save -> resume restores each rank's sampler, pool rows and counters and generator states exactly: the resumed run
  continues bit for bit; an older checkpoint (its rows files removed after a later model file was published) resumes
  with an EMPTY pool on every rank; a missing rows file of the latest checkpoint, a checkpoint of another world size,
  padding or object sharding, a shard whose digest is not the model's, a model whose iteration is not its shards' and a
  mix of restored and emptied ranks are refused on every rank together, and the runner then refuses to save or train;
  a failed save point (a shard or the model file) keeps the latest published checkpoint whole; Isaac Lab's --resume
  resolves the latest model file, never a shard or rows file;
- a failure on one rank at the setup, a boundary (the sampler, the pool merge, the rollout's NaN flags, the pool's
  exact-capture flags), a save point or a log (a part that fails to build or to pickle) raises on every rank
  together."""
from __future__ import annotations

import copy
import glob
import os
import random
import shutil
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.distributed.distributed_c10d as c10d
import torch.multiprocessing as mp

from manipulation.tasks.kestrel.core.rl.episode_metrics import expand_tables
from tests.kestrel.task.pool_fakes import ERRORS, LAYOUTS, PoolCodec, bare, batch

ROWS = LAYOUTS["T"].labels()
K = len(ROWS)
# Target -> object: object 0 on rank 0 (2 targets), objects 1 and 2 on rank 1 (4 targets): padding 4. Target -> parent
# grasp (the ladder sampler's state rows): object 1 holds grasp 13 in two rows (113, 114) beside grasp 15; rank 0 has
# 2 grasps, rank 1 has 3: grasp padding 3.
OBJECT_OF = {111: 0, 112: 0, 113: 1, 114: 1, 115: 1, 211: 2}
GRASP_OF = {111: 11, 112: 12, 113: 13, 114: 13, 115: 15, 211: 21}
SHARDS = ((0,), (1, 2))
TARGETS = tuple(sorted(OBJECT_OF))
OWNER = {target: next(rank for rank, shard in enumerate(SHARDS) if OBJECT_OF[target] in shard) for target in TARGETS}
LAYOUT = {"world_size": 2, "local_target_counts": [2, 4], "max_local_targets": 4, "local_grasp_counts": [2, 3],
          "max_local_grasps": 3}
ONE = {"world_size": 1, "local_target_counts": [6], "max_local_targets": 6, "local_grasp_counts": [5],
       "max_local_grasps": 5}
# The process group's operations (what goes on the wire; gather_object = all_gather of the lengths + gather of the
# bytes). The tests' own barriers are not counted.
OPERATIONS = ("all_reduce", "all_gather", "gather", "broadcast", "reduce", "scatter", "all_to_all",
              "all_gather_into_tensor", "reduce_scatter_tensor", "all_to_all_single", "send", "recv")
# The fake runners' contract (StageRunner.load compares it).
CONTRACT = {"shared": {"targets": {"ids": list(TARGETS)}}, "stage": {}, "training": {}}


def own(rank, world_size=2):
    return TARGETS if world_size == 1 else tuple(t for t in TARGETS if OWNER[t] == rank)


class Counter:
    """Counts the process group's operations (OPERATIONS) of this process: the functions are wrapped where callers find
    them - torch.distributed's and distributed_c10d's module names (the object collectives call the latter) - once per
    process."""

    calls: dict = {}
    _patched = False

    def __init__(self):
        if not Counter._patched:
            for module in (c10d, dist):
                for name in OPERATIONS:
                    if hasattr(module, name):
                        setattr(module, name, self._wrap(name, getattr(c10d, f"_counted_original_{name}", None)
                                                         or getattr(module, name)))
            Counter._patched = True
        Counter.calls = {}

    @staticmethod
    def _wrap(name, function):
        setattr(c10d, f"_counted_original_{name}", function)

        def counted(*args, **kwargs):
            Counter.calls[name] = Counter.calls.get(name, 0) + 1
            return function(*args, **kwargs)
        return counted

    def take(self):
        calls, Counter.calls = Counter.calls, {}
        return calls


class _Reset:
    """The reset term's sampler side over ``targets``: LadderTargetSampling's queue, packet and boundary, and its state
    methods (no simulator)."""

    def __init__(self, targets, reports=False, shared=False):
        from manipulation.tasks.kestrel.core.mdp.reset import LadderTargetSampling
        from manipulation.tasks.kestrel.core.targets.target_sampling import LadderTargetSampler

        self._mixin = LadderTargetSampling
        objects = sorted({OBJECT_OF[t] for t in targets})
        self._device = torch.device("cpu")
        self._selected_target_ids = tuple(targets)
        self._target_sampler = LadderTargetSampler(
            tuple(targets), torch.tensor([objects.index(OBJECT_OF[t]) for t in targets]), len(objects), "cpu",
            near_share=0.5, row_labels=ROWS, grasp_of_target=tuple(GRASP_OF[t] for t in targets), reports=reports,
            shared=shared)
        self._target_outcome_queue = []
        # The start monitor a shared boundary sums over the ranks (SettledWrapReset's two members).
        self.start_monitor = torch.zeros(2, 2, len(targets), dtype=torch.float64)
        self.fail_next = False

    def queue(self, events):
        """Events (step, rank, env, target id, h) of this sampler's targets as one valid reset block."""
        slots = {target: slot for slot, target in enumerate(self._selected_target_ids)}
        rows = [(step, rank, env, slots[target], h, 0, 1) for step, rank, env, target, h in events if target in slots]
        if rows:
            self._target_outcome_queue.append(torch.tensor(rows, dtype=torch.long))

    def target_outcome_packet(self):
        return self._mixin.target_outcome_packet(self)

    def target_outcome_statistics(self):
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("an injected boundary failure")
        return self._mixin.target_outcome_statistics(self)

    def install_shared_start_monitor(self, total):
        self.shared_start_monitor = total

    def synchronize_target_outcomes(self):
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("an injected boundary failure")
        self._mixin.synchronize_target_outcomes(self)

    def discard_target_outcomes(self):
        self._target_outcome_queue.clear()

    def state_dict(self):
        return self._target_sampler.state_dict()

    def validate_state_dict(self, state, *, sampler_from_version_3=False):
        self._target_sampler.validate_state_dict(state, from_version_3=sampler_from_version_3)

    def load_state_dict(self, state, *, sampler_from_version_3=False):
        self._target_sampler.load_state_dict(state, from_version_3=sampler_from_version_3)
        self.discard_target_outcomes()


def _events(update):
    """The synthetic episode stream of one update: (step, owner rank, env, target, confirmed rows h)."""
    rng = random.Random(update)
    return [(16 * update + step, OWNER[target], env, target, rng.randint(0, K))
            for step in range(0, 16, 2) for env in range(4) for target in [rng.choice(TARGETS)]]


def _frames(codec, update, label):
    """The update's candidate frames over every target, each uid made for rank ``label(target)`` (unique per update):
    the same uids for the same frames in every run that labels them alike."""
    from manipulation.tasks.kestrel.task.pool.core import make_uid

    rng = random.Random(100 + update)
    targets = [rng.choice(TARGETS) for _ in range(14)]
    errors = torch.zeros(len(targets), ERRORS)
    errors[1::4, 0] = 0.5
    errors[2::5, 2] = 3.0
    frames = batch(codec.rows([k % 3 != 0 for k in range(len(targets))]), errors, targets,
                   recorded=update, donor_h=[rng.randint(0, K - 1) for _ in targets])
    serial = torch.arange(1 + 1000 * update, 1 + 1000 * update + len(targets))
    frames["uid"] = make_uid(serial, torch.tensor([label(target) for target in targets]))
    return frames


def _episodes(update):
    generator = torch.Generator().manual_seed(update)
    count = 40
    pick = torch.randint(0, len(TARGETS), (count,), generator=generator)
    return dict(targets=torch.tensor(TARGETS)[pick], start=torch.randint(0, K, (count,), generator=generator),
                sources=torch.randint(0, 2, (count,), generator=generator),
                errors=torch.rand(count, ERRORS, generator=generator),
                limits=torch.rand(count, 4, generator=generator),
                successes=torch.rand(count, generator=generator) < 0.6,
                finals=torch.rand(count, generator=generator) < 0.3,
                lengths=torch.randint(1, 300, (count,), generator=generator),
                highest=torch.randint(0, K + 1, (count,), generator=generator),
                paid=torch.randint(0, K + 1, (count,), generator=generator),
                mask=torch.rand(count, generator=generator) < 0.9)


def _mine(rows, targets):
    keep = torch.isin(rows["targets"] if "targets" in rows else rows["target"], torch.tensor(targets))
    return {name: value[keep] for name, value in rows.items()}


def _counters(update, rank, world_size):
    """The update's source steps / outcomes and restore / candidate audits of a rank (one process: the sum)."""
    def of(r):
        g = torch.Generator().manual_seed(1000 * update + r)
        return (torch.randint(0, 50, (2,), generator=g).double(), torch.randint(0, 9, (2, 2), generator=g).double(),
                torch.randint(0, 5, (K, 2), generator=g).double(), torch.randint(0, 5, (K, 3), generator=g).double())
    parts = [of(r) for r in ((0, 1) if world_size == 1 else (rank,))]
    return [sum(values) for values in zip(*parts)]


def _set_counters(runtime, update, rank, world_size):
    steps, outcomes, restores, candidates = _counters(update, rank, world_size)
    runtime.source_steps.copy_(steps)
    runtime.source_outcomes.copy_(outcomes)
    runtime._restore_audit.copy_(restores)
    runtime._candidate_audit.copy_(candidates)


def _without_timings(metrics):
    from manipulation.tasks.kestrel.core.rl.episode_metrics import expand_tables

    return {key: value for key, value in expand_tables(metrics).items() if not key.startswith("continuation_pool_time")}


def _without_probabilities(metrics):
    """The merged sampler metrics without the probabilities: rule Q normalizes over each sampler's own items (the
    grasps' shares and their hover and near items')."""
    return {key: value for key, value in metrics.items() if not key.endswith(("/probability", "/w_hover", "/w_near"))}


def _runner(rank, world_size, log_dir, *, layout=LAYOUT, shards=SHARDS, setup_failure=None, scale=True,
            placement="sharded"):
    """A KestrelRunner around the fakes: the rank's sampler and pool over its own targets, the real advantage
    scale (a four-feature critic), the real NaN check, a fake algorithm and a fixed contract; StageRunner's own save and
    load. Several ranks: the rank-local task state with a fixed setup plan, agreed (``setup_failure``: this rank's).
    ``placement`` "replicated": every rank has every target and the shared sampler."""
    from manipulation.tasks.kestrel.core.checkpoint import provenance
    from manipulation.tasks.kestrel.core.rl.ppo import RolloutNanCheck
    from manipulation.tasks.kestrel.task.advantage_scale import (
        NO_ADVANTAGE_SCALE_CONTRACT, AdvantageScale, AdvantageScaleConfig)
    from manipulation.tasks.kestrel.task.course.rank_local import (
        PUBLISH_STATUS_WORDS, SHARD_STATUS_WORDS, LocalLadderTaskState)
    from manipulation.tasks.kestrel.task.runner import KestrelRunner

    runner = KestrelRunner.__new__(KestrelRunner)
    runner._rank_layout = dict(layout)
    runner._task_env = SimpleNamespace(cfg=SimpleNamespace(object_shards=shards, seed=42 + rank,
                                                           object_placement=placement), num_envs=16)
    shared = placement == "replicated"
    targets = TARGETS if shared else own(rank, world_size)
    runner._reset_sampler = _Reset(targets, shared=shared)
    pool = runner._continuation_pool = bare(targets, PoolCodec(), rank=rank, world_size=world_size, shared=shared)
    pool.max_local_targets = layout["max_local_targets"]
    pool.boundary_merge = world_size > 1
    runner._advantage_scale = (AdvantageScale(SimpleNamespace(is_recurrent=False, hidden_output_dim=lambda: 4),
                                              AdvantageScaleConfig(), "cpu", distributed=world_size > 1)
                               if scale else None)
    check = RolloutNanCheck()
    check.deferred = world_size > 1
    runner.alg = SimpleNamespace(split_teacher=None, actor=SimpleNamespace(), rollout_nan_check=check,
                                 save=lambda: {"actor_state_dict": {}, "critic_state_dict": {},
                                               "optimizer_state_dict": {}},
                                 load=lambda loaded, load_cfg, strict: True)
    runner._sapg = None
    runner.device = "cpu"
    runner.cfg = {"save_interval": 2}
    runner.is_distributed = world_size > 1
    runner.gpu_global_rank, runner.gpu_world_size = rank, world_size
    runner.logger = SimpleNamespace(log_dir=str(log_dir), save_model=lambda path, iteration: None)
    runner.current_learning_iteration = 0
    runner._shard_host_word = torch.zeros(SHARD_STATUS_WORDS, dtype=torch.long)
    runner._publish_host_word = torch.zeros(PUBLISH_STATUS_WORDS, dtype=torch.long)
    runner._amendments, runner._amendment_details = {}, {}
    contract = copy.deepcopy(CONTRACT)
    contract["training"]["advantage_scale"] = (runner._advantage_scale.contract() if scale
                                                else dict(NO_ADVANTAGE_SCALE_CONTRACT))
    runner._contract, runner._contract_sources = copy.deepcopy(contract), {}
    runner.build_contract = lambda: (copy.deepcopy(contract), {})
    runner.validate_before_save = lambda: None
    runner._provenance = [provenance.started(0)]
    runner._distributed_state = None
    if world_size > 1:
        class _State(LocalLadderTaskState):
            def plan(self, rank):
                return (world_size, 11, 12, 13, int(self.runner.rank_layout["max_local_targets"]), 21, 14, 15, 16, 17,
                        18, 19, 20)

        runner._distributed_state = _State(runner, "cpu")
        runner._distributed_state.initialize()
        runner._distributed_state.agree_setup(setup_failure)
    return runner


def _update(runner, update, counter=None, label=None):
    """One update of the synthetic stream on a runner: the candidates and episodes recorded, the boundary (several
    ranks: the sampler and the pool's merge; one process: the sampler, then the pool's before_update), the pool's
    update; returns the rank's log part (the runner's _rank_part) or the one process's metrics, and the update's restore
    draw over its targets. ``label``: the frames' uid rank per target (default: the rank that runs them)."""
    world_size = runner.gpu_world_size
    rank = runner.gpu_global_rank
    reset, pool = runner._reset_sampler, runner._continuation_pool
    reset.queue(_events(update))
    pool.candidates.append(_mine(_frames(pool.state_codec, update, label or (lambda target: rank)), pool.target_ids))
    pool.episode_groups.add(**_mine(_episodes(update), pool.target_ids))
    if runner._distributed_state is not None:
        runner._distributed_state.synchronize()
        if counter is not None:
            assert counter.take() == {"all_reduce": 1}, "a PPO boundary is one all_reduce"
    else:
        reset.synchronize_target_outcomes()
    pool.before_update()
    _set_counters(pool, update, rank, world_size)
    returned = pool.after_update()
    assert (returned == {}) == (world_size > 1)
    draw = pool.pool.sample(torch.tensor(pool.target_ids).repeat(4))
    rows = draw[draw >= 0]
    return runner._rank_part() if world_size > 1 else returned, pool.pool.uid[rows].tolist()


def _continues_alike(resumed, runner, rng):
    """The resumed runner's next two updates equal the uninterrupted runner's (each from the same generator state)."""
    for update in (10, 11):
        torch.set_rng_state(rng)
        mine = _update(resumed, update)
        torch.set_rng_state(rng)
        theirs = _update(runner, update)
        assert _same(_state(resumed)["rows"], _state(runner)["rows"]), update
        assert _same(_without_parts(mine), _without_parts(theirs)), update
        rng = torch.get_rng_state()


def _plain(value):
    """Arrays as lists, the timings left out (they differ between runs)."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items() if key != "timings"}
    return value


def _without_parts(result):
    """An update's result without its timings: (the log part or the metrics, the restore draw)."""
    part, draw = result
    return (_plain(part) if "pool" in part else _without_timings(part)), draw


def _state(runner):
    pool = runner._continuation_pool
    return dict(sampler=runner._reset_sampler.state_dict(), pool=pool.state_dict(), rows=pool.pool.state_dict(),
                rng=torch.get_rng_state())


def _same(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _init(rank, path, world_size=2):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{path}/gloo", rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=120))


# -- one process vs two ranks over the same stream ---------------------------------------------------------------------


def _equality_worker(rank, path):
    _init(rank, path)
    try:
        counter = Counter()
        runner = _runner(rank, 2, path)
        assert counter.take() == {"all_gather": 1}, "a setup is one all_gather"
        one = _runner(0, 1, path, layout=ONE)
        one._reset_sampler._target_sampler.reports = True
        for update in range(3):
            torch.manual_seed(7 + update)
            # Both runs label every frame with its owner rank's uid: the pools are compared on the same frames.
            part, draw = _update(runner, update, counter, label=OWNER.get)
            torch.manual_seed(7 + update)
            whole, whole_draw = _update(one, update, label=OWNER.get)
            # The rank's sampler state is the one process's state of the rank's grasps (pooled over their rows), bit for
            # bit; its probabilities rule Q over its own grasps; the pool rows its targets'.
            local, every = runner._reset_sampler._target_sampler, one._reset_sampler._target_sampler
            grasps = torch.tensor([every.grasp_ids.index(g) for g in local.grasp_ids])
            assert local.grasp_ids == tuple(sorted({GRASP_OF[t] for t in own(rank)}))
            for name in ("row_reach", "outcomes"):
                assert torch.equal(getattr(local, name), getattr(every, name)[grasps]), name
            failure = (1.0 - local.final_reach) ** 2
            scale = torch.maximum(failure.mean() / 0.45, (1.0 - failure.mean()) / 4.0)
            torch.testing.assert_close(local.grasp_probability, (1.0 + (failure - failure.mean()) / scale)
                                       / len(local.grasp_ids), rtol=0, atol=1e-15)
            if rank == 1:
                # Grasp 13's two rows share its state; each row takes half of its probability.
                assert int(local.outcomes[local.grasp_ids.index(13)]) > 0
                assert local.probability[0] == local.probability[1] == local.grasp_probability[0] / 2
            pool, reference = runner._continuation_pool.pool, one._continuation_pool.pool
            mine = torch.isin(reference.target, torch.tensor(own(rank)))
            for name in pool.FIELDS:
                assert torch.equal(pool.rows_of(name), reference.rows_of(name)[mine]), name
            # The same restore draws pick the same rows (the same uids) of the rank's targets.
            torch.manual_seed(11)
            mine_draw = pool.uid[pool.sample(torch.tensor(own(rank)).repeat(3))].tolist()
            torch.manual_seed(11)
            every_draw = reference.uid[reference.sample(torch.tensor(own(rank)).repeat(3))].tolist()
            assert mine_draw == every_draw
            # The log: one gather_object - the per-target tables of fixed shapes, the episode groups as the sparse
            # cells with episodes (a fixed field layout) - merged on rank 0 by global id.
            shapes = (part["sampler"]["table"].shape, part["sampler"]["grasp_table"].shape, part["pool"]["table"].shape,
                      part["pool"]["scalars"].shape, sorted(part["pool"]["groups"]))
            assert part["sampler"]["grasp_table"].shape == (LAYOUT["max_local_grasps"], K + 11)
            cells = part["pool"]["groups"]["cells"]
            assert len(cells) <= len(_mine(_episodes(update), own(rank))["targets"])
            gathered = [None, None] if rank == 0 else None
            dist.gather_object({"part": part, "shapes": shapes}, gathered, dst=0)
            counter.take()
            if rank == 0:
                assert gathered[0]["shapes"] == gathered[1]["shapes"]
                sampler, pool_metrics = runner._merge_rank_parts([payload["part"] for payload in gathered])
                sampler = expand_tables(sampler)
                assert _without_probabilities(sampler) == _without_probabilities(expand_tables(every.metrics())), update
                assert sampler["Curriculum/grasp_sampling/grasp_13/rows"] == 2.0
                assert (sampler["Curriculum/target_sampling/113/samples"]
                        == sampler["Curriculum/target_sampling/114/samples"]
                        == sampler["Curriculum/grasp_sampling/grasp_13/samples"])
                expected = _without_timings(whole)
                assert _without_timings(pool_metrics) == expected, update
                assert any(key.startswith("ContinuationPool/") and key.endswith("/episodes") for key in expected)
                assert any(key.startswith("continuation_pool_pool/211/") for key in expected)
    finally:
        dist.destroy_process_group()


def test_one_process_and_two_ranks_over_the_same_stream_log_the_same_metrics(tmp_path):
    mp.spawn(_equality_worker, args=(str(tmp_path),), nprocs=2, join=True)


# -- save -> resume ------------------------------------------------------------------------------------------------------


def _save(runner, iteration, counter=None):
    """OnPolicyRunner's save point on every rank (the hook after the log), then rank 0's save() of the same path."""
    runner.current_learning_iteration = iteration
    runner.save_point(iteration)
    if counter is not None:
        assert counter.take() == {"all_gather": 1, "broadcast": 1}, "a save point is one all_gather and one broadcast"
    path = os.path.join(runner.logger.log_dir, f"model_{iteration}.pt")
    runner.save(path)
    assert runner.take_pending_failure() is None
    assert counter is None or counter.take() == {}
    dist.barrier()
    return path


def _resolved(path):
    """The model file Isaac Lab's --resume takes from the run directory ``path`` (its own resolver, the launcher's
    default pattern)."""
    import re

    from isaaclab_tasks.utils.parse_cfg import get_checkpoint_path

    return os.path.basename(get_checkpoint_path(os.path.dirname(path), re.escape(os.path.basename(path)) + "$",
                                                "model_.*.pt"))


def _failing_write(write, match):
    def failing(payload, target):
        if match(str(target)):
            raise OSError("an injected write failure")
        return write(payload, target)
    return failing


def _resume_worker(rank, path):
    from manipulation.tasks.kestrel.core.checkpoint import store

    _init(rank, path)
    try:
        counter = Counter()
        runner = _runner(rank, 2, path)
        counter.take()
        for update in range(2):
            _update(runner, update, counter)
        runner._advantage_scale.fits = 5
        model = _save(runner, 2, counter)
        saved = _state(runner)
        assert saved["pool"]["rows"]["count"] > 0
        rows_2 = runner._own_rows[0]
        shutil.copy(rows_2, f"{rows_2}.copy")
        for update in (2, 3):
            _update(runner, update)
        _save(runner, 4)
        latest = _state(runner)
        # The later model published, each rank removed its rows file of the earlier save point; the shards stay, in
        # rank_shards/, and --resume takes the latest model file.
        assert not rows_2.exists() and runner._own_rows[0].exists()
        assert len(glob.glob(f"{path}/rank_shards/*.shard.pt")) == 4
        assert _resolved(path) == "model_4.pt"

        def load(candidate, model_path):
            counter.take()
            try:
                return candidate.load(model_path)
            finally:
                assert counter.take() == {"all_gather": 1}, "a resume is one status all_gather"

        # The latest-but-one checkpoint: the sampler, counters and generators exactly; its rows files were removed
        # when the later model file was published, so every rank resumes with an EMPTY pool (plan C's rule).
        older = _runner(rank, 2, path)
        load(older, model)
        assert _same(older._reset_sampler.state_dict(), saved["sampler"])
        assert len(older._continuation_pool.pool.uid) == 0 and torch.equal(torch.get_rng_state(), saved["rng"])
        assert older._continuation_pool.updates == saved["pool"]["updates"]

        # The latest checkpoint resumes exactly and continues bit for bit.
        resumed = _runner(rank, 2, path)
        load(resumed, f"{path}/model_4.pt")
        assert resumed.current_learning_iteration == 4 and resumed._advantage_scale.fits == 5
        got = _state(resumed)
        for name in ("sampler", "pool", "rows", "rng"):
            assert _same(got[name], latest[name]), name
        _continues_alike(resumed, runner, latest["rng"])

        # Refusals, on every rank together after the one status all_gather (no other collective inside the resume's
        # guard: fr3-ladder B1, the advantage scale's all_reduce on the rank that got further hung the tampered-shard
        # resume); the refusing runner then takes no save, load or training.
        def refused(model_path, match, make=lambda: _runner(rank, 2, path)):
            candidate = make()
            with pytest.raises((RuntimeError, ValueError, FileNotFoundError), match=match):
                load(candidate, model_path)
            with pytest.raises(RuntimeError, match="refused a checkpoint load"):
                candidate.save_point(9)
            with pytest.raises(RuntimeError, match="refused a checkpoint load"):
                candidate.learn(1)

        failed_on = r"Checkpoint load failed on rank\(s\) \[1\]"
        refused(model, "not this run's", lambda: _runner(rank, 2, path, layout={**LAYOUT, "max_local_targets": 5}))
        refused(model, "not this run's", lambda: _runner(rank, 2, path, layout={**LAYOUT, "max_local_grasps": 4}))
        refused(model, "another rank, world size, object sharding", lambda: _runner(rank, 2, path,
                                                                                    shards=((0, 1), (2,))))
        # A shard whose bytes are not the model's (rank 1's replaced): rank 1 names it, rank 0 the failing rank.
        shard = glob.glob(f"{path}/rank_shards/it4_*.rank1of2.shard.pt")[0]
        if rank == 1:
            shutil.copy(shard, f"{shard}.copy")
            store.write(dict(torch.load(shard, weights_only=True), seed=-1), shard)
        dist.barrier()
        refused(f"{path}/model_4.pt", "is not the checkpoint's" if rank == 1 else failed_on)
        dist.barrier()
        if rank == 1:
            os.replace(f"{shard}.copy", shard)
        # The latest checkpoint's rows file gone on rank 1 (no later model superseded it): refused together.
        latest_rows = runner._own_rows[0]
        dist.barrier()
        if rank == 1:
            os.rename(latest_rows, f"{latest_rows}.away")
        dist.barrier()
        refused(f"{path}/model_4.pt", "is missing" if rank == 1 else failed_on)
        dist.barrier()
        if rank == 1:
            os.rename(f"{latest_rows}.away", latest_rows)
        # The older checkpoint with rank 1's rows file back: rank 1 would restore its rows, rank 0 fall back to an
        # empty pool - decided after the one status all_gather, so both ranks refuse the mixed resume together.
        if rank == 1:
            shutil.copy(f"{rows_2}.copy", rows_2)
        dist.barrier()
        refused(model, "refusing a mixed resume")
        dist.barrier()
        if rank == 1:
            os.remove(rows_2)
        # A model file whose iteration is not its shards' (an edited copy).
        if rank == 0:
            content = torch.load(f"{path}/model_4.pt", weights_only=True)
            store.write(dict(content, iter=3), f"{path}/edited_iteration.pt")
        dist.barrier()
        refused(f"{path}/edited_iteration.pt", "its model of iteration 3")

        # A failed save point keeps the latest published checkpoint whole: rank 1's shard write fails, then rank 0's
        # model file; both raise together, no model_6.pt, and model_4 still resumes exactly with its rows.
        write = store.write
        runner.current_learning_iteration = 6
        if rank == 1:
            store.write = _failing_write(write, lambda target: target.endswith(".rank1of2.shard.pt"))
        with pytest.raises(RuntimeError, match=r"failed on rank\(s\) \[1\]"):
            runner.save_point(6)
        store.write = write
        assert counter.take() == {"all_gather": 1}
        if rank == 0:
            store.write = _failing_write(write, lambda target: target.endswith("model_6.pt"))
        with pytest.raises(RuntimeError, match="could not be published by rank 0"):
            runner.save_point(6)
        store.write = write
        assert counter.take() == {"all_gather": 1, "broadcast": 1}
        assert not os.path.exists(f"{path}/model_6.pt") and latest_rows.exists() and runner._own_rows[0] == latest_rows
        # The failed save points' files were reclaimed on every rank (no model names them).
        dist.barrier()
        assert not glob.glob(f"{path}/rank_shards/*it6_*")
        dist.barrier()
        again = _runner(rank, 2, path)
        load(again, f"{path}/model_4.pt")
        got = _state(again)
        for name in ("sampler", "pool", "rows"):
            assert _same(got[name], latest[name]), name
    finally:
        dist.destroy_process_group()


def test_save_resume_is_exact_an_older_checkpoint_empties_the_pool_and_mismatches_are_refused_together(tmp_path):
    mp.spawn(_resume_worker, args=(str(tmp_path),), nprocs=2, join=True)
    # One process refuses the two-rank checkpoint (its world size).
    single = _runner(0, 1, tmp_path, layout=ONE)
    with pytest.raises(ValueError, match="world size 1"):
        single.load(str(tmp_path / "model_4.pt"))


def test_one_process_saves_and_resumes_its_shard_and_rows_exactly(tmp_path):
    """One process writes the same shard and rows files (world size 1, no collective), keeps its latest rows file only
    and resumes exactly."""
    runner = _runner(0, 1, tmp_path, layout=ONE)
    for update in range(2):
        _update(runner, update)
    runner.current_learning_iteration = 1
    runner.save(str(tmp_path / "model_1.pt"))
    first = runner._own_rows[0]
    _update(runner, 2)
    runner.current_learning_iteration = 2
    runner.save(str(tmp_path / "model_2.pt"))
    # OnPolicyRunner's final save of the same model file writes nothing again.
    runner.save(str(tmp_path / "model_2.pt"))
    assert not first.exists() and runner._own_rows[0].exists()
    assert len(glob.glob(f"{tmp_path}/rank_shards/it2_*.rank0of1.shard.pt")) == 1
    saved = _state(runner)
    resumed = _runner(0, 1, tmp_path, layout=ONE)
    resumed.load(str(tmp_path / "model_2.pt"))
    got = _state(resumed)
    for name in ("sampler", "pool", "rows", "rng"):
        assert _same(got[name], saved[name]), name
    _continues_alike(resumed, runner, saved["rng"])


def test_without_the_scale_no_scale_state_is_saved_and_the_two_kinds_refuse_each_other(tmp_path):
    """agent.advantage_scale.enabled False: the checkpoint has no advantage_scale section, its contract records none, and
    it resumes exactly; a run with the scale refuses it and it refuses a checkpoint trained with the scale."""
    from manipulation.tasks.kestrel.core.checkpoint.schema import INFOS_KEY
    from manipulation.tasks.kestrel.task.advantage_scale import NO_ADVANTAGE_SCALE_CONTRACT

    plain, scaled = tmp_path / "plain", tmp_path / "scaled"
    runner = _runner(0, 1, plain, layout=ONE, scale=False)
    assert runner._state_sections() == _runner(0, 1, scaled, layout=ONE)._state_sections() - {"advantage_scale"}
    for update in range(2):
        _update(runner, update)
    runner.current_learning_iteration = 1
    runner.save(str(plain / "model_1.pt"))
    header = torch.load(plain / "model_1.pt", weights_only=False)["infos"][INFOS_KEY]
    assert "advantage_scale" not in header["state"]
    assert header["contract"]["training"]["advantage_scale"] == NO_ADVANTAGE_SCALE_CONTRACT
    saved = _state(runner)
    resumed = _runner(0, 1, plain, layout=ONE, scale=False)
    resumed.load(str(plain / "model_1.pt"))
    got = _state(resumed)
    for name in ("sampler", "pool", "rows", "rng"):
        assert _same(got[name], saved[name]), name
    _continues_alike(resumed, runner, saved["rng"])
    with pytest.raises(Exception, match="contract"):
        _runner(0, 1, scaled, layout=ONE).load(str(plain / "model_1.pt"))
    other = _runner(0, 1, scaled, layout=ONE)
    _update(other, 0)
    other.current_learning_iteration = 0
    other.save(str(scaled / "model_0.pt"))
    with pytest.raises(Exception, match="contract"):
        _runner(0, 1, scaled, layout=ONE, scale=False).load(str(scaled / "model_0.pt"))


def _shard_of(model_path):
    from manipulation.tasks.kestrel.core.checkpoint.schema import INFOS_KEY

    model = torch.load(model_path, weights_only=True)
    entry = model["infos"][INFOS_KEY]["state"]["target_sampler"]["shards"][0]
    return model, entry, torch.load(os.path.join(os.path.dirname(model_path), entry["file"]), weights_only=True)


def test_one_process_keeps_other_directories_rows_and_refuses_inconsistent_or_unsuperseded_resumes(tmp_path,
                                                                                                  monkeypatch):
    """Codex r14 on one process: a save into another directory keeps the first directory's rows (its latest checkpoint
    still resumes them); a failing removal of a superseded rows file is only reported; a shard whose rows count
    disagrees with its pool section (the shard and the model's entry re-hashed) is refused; an entry named model_<N>.pt
    that is no file does not authorize the empty fallback; a resumed stream keeps its origin seed in later shards."""
    from manipulation.tasks.kestrel.core.checkpoint import store

    first, second = tmp_path / "A", tmp_path / "B"
    first.mkdir()
    second.mkdir()
    runner = _runner(0, 1, first, layout=ONE)
    for update in range(3):
        _update(runner, update)

    def save(directory, iteration, name=None):
        runner.current_learning_iteration = iteration
        runner.save(str(directory / (name or f"model_{iteration}.pt")))
        return runner._own_rows[0]

    rows_a = save(first, 2)
    assert runner._continuation_pool.state_dict()["rows"]["count"] > 0
    save(second, 3)
    assert rows_a.exists()
    _runner(0, 1, first, layout=ONE).load(str(first / "model_2.pt"))
    # A superseded rows file that cannot be removed: reported, the save stands, nothing pending.
    monkeypatch.setattr(type(rows_a), "unlink", lambda self, missing_ok=False: (_ for _ in ()).throw(OSError("busy")))
    save(second, 4)
    monkeypatch.undo()
    assert runner.take_pending_failure() is None and (second / "model_4.pt").exists()
    rows_4 = runner._own_rows[0]
    save(second, 5)
    assert not rows_4.exists()
    # Another file name of the same iteration keeps model_5's rows (Codex r15: best.pt after model_5.pt); one path saved
    # again at a later iteration is written again (latest.pt).
    save(second, 5, "best.pt")
    _runner(0, 1, second, layout=ONE).load(str(second / "model_5.pt"))
    save(first, 7, "latest.pt")
    save(first, 8, "latest.pt")
    assert torch.load(first / "latest.pt", weights_only=True)["iter"] == 8
    # A model file made visible by a write that then failed (its directory's fsync): its shard and rows stay.
    write = store.write

    def visible_then_failing(payload, target):
        digest = write(payload, target)
        if str(target).endswith("model_9.pt"):
            raise OSError("an injected fsync failure after the rename")
        return digest

    monkeypatch.setattr(store, "write", visible_then_failing)
    with pytest.raises(OSError, match="after the rename"):
        save(first, 9)
    monkeypatch.undo()
    _runner(0, 1, first, layout=ONE).load(str(first / "model_9.pt"))
    # The model's entry and the shard re-hashed with another row count than the shard's pool section: refused.
    model, entry, shard = _shard_of(first / "model_2.pt")
    shard["rows"]["count"] = entry["rows"] = 0
    entry["sha256"] = store.write(shard, first / entry["file"])
    store.write(model, first / "edited.pt")
    with pytest.raises(ValueError, match="references disagree"):
        _runner(0, 1, first, layout=ONE).load(str(first / "edited.pt"))
    # Only a later model FILE supersedes model_4 (whose rows model_5's save removed): a directory of that name does not.
    os.rename(second / "model_5.pt", second / "model_5.away")
    (second / "model_9.pt").mkdir()
    with pytest.raises(FileNotFoundError, match="missing"):
        _runner(0, 1, second, layout=ONE).load(str(second / "model_4.pt"))
    os.rmdir(second / "model_9.pt")
    os.rename(second / "model_5.away", second / "model_5.pt")
    # The origin seed: a run configured with another seed resumes the stream and records the stream's seed.
    resumed = _runner(0, 1, second, layout=ONE)
    resumed._task_env.cfg.seed = 999
    resumed.load(str(second / "model_5.pt"))
    resumed.current_learning_iteration = 6
    resumed.save(str(second / "model_6.pt"))
    assert _shard_of(second / "model_6.pt")[2]["seed"] == 42


def test_a_pool_refuses_rows_it_cannot_index_as_saved():
    """ContinuationStates.validate_rows (the resume's rows check): rows in another order (the index needs each target's
    rows together in slot order), a foreign target, a uid of another rank or twice, float ids and too many rows per
    target are refused; the saved rows pass."""
    from manipulation.tasks.kestrel.task.pool.core import make_uid

    pool = bare((111, 211), PoolCodec(), capacity=3, rank=1, world_size=2).pool
    rows = dict(pool.empty_state_dict())
    count = 4
    rows.update(states=torch.zeros(count, pool.state_width), errors=torch.zeros(count, ERRORS),
                target=torch.tensor([111, 111, 211, 211]), uid=make_uid(torch.arange(1, 5), 1),
                fingerprint=torch.zeros(count, 2, dtype=torch.long), recorded=torch.zeros(count, dtype=torch.long),
                score=torch.zeros(count), donor_h=torch.zeros(count, dtype=torch.long),
                milestone=torch.zeros(count, dtype=torch.bool))
    pool.validate_rows(rows, 1)
    reversed_rows = {name: (value.flip(0) if isinstance(value, torch.Tensor) else value) for name, value in rows.items()}
    # A uid above the saved serial counter (a restored pool would issue it again).
    runtime = bare((111, 211), PoolCodec(), capacity=3, rank=1, world_size=2)
    runtime.pool.load_state_dict(rows)
    saved = runtime.state_dict()
    assert runtime.validate_rows_state(saved, runtime.rows_state())
    with pytest.raises(ValueError, match="outside the saved serial"):
        runtime.validate_rows_state(dict(saved, serial=2), runtime.rows_state())
    for bad, match in ((reversed_rows, "grouped by target"), (dict(rows, target=torch.tensor([111, 111, 211, 999])),
                                                                "does not own"),
                       (dict(rows, uid=make_uid(torch.arange(1, 5), 0)), "of rank 1"),
                       (dict(rows, uid=make_uid(torch.tensor([1, 1, 2, 3]), 1)), "not unique"),
                       (dict(rows, target=rows["target"].double()), "int64"),
                       (dict(rows, target=torch.tensor([211, 211, 211, 211])), "exceed 3")):
        with pytest.raises(ValueError, match=match):
            pool.validate_rows(bad, 1)


# -- fail together -------------------------------------------------------------------------------------------------------


def _failure_worker(rank, path):
    _init(rank, path)
    try:
        counter = Counter()
        # A setup failure on rank 1: both ranks raise together after the one setup all_gather.
        with pytest.raises(RuntimeError, match=r"setup failed on rank\(s\) \[1\]"):
            _runner(rank, 2, path, setup_failure=ValueError("an injected setup failure") if rank == 1 else None)
        assert counter.take() == {"all_gather": 1}
        runner = _runner(rank, 2, path)
        state, pool = runner._distributed_state, runner._continuation_pool
        counter.take()
        # Plans that differ (rank 1's sampler rows): both ranks raise naming the word, after the one all_gather.
        from manipulation.tasks.kestrel.task.course.rank_local import LocalLadderTaskState

        class _Different(LocalLadderTaskState):
            def plan(self, rank):
                return (2, 11, 12, 13, 4, 21, 14 + rank, 15, 16, 17, 18, 19, 20)

        different = _Different(runner, "cpu")
        different.initialize()
        with pytest.raises(RuntimeError, match=r"plans differ \(\['sampler_rows'\]\)"):
            different.agree_setup(None)
        assert counter.take() == {"all_gather": 1}

        def boundary_fails(on, match):
            counter.take()
            with pytest.raises(RuntimeError, match=f"failed on rank {on}.*{match}" if rank == on else
                               f"failed on rank {on}"):
                state.synchronize()
            assert counter.take() == {"all_reduce": 1}

        # A sampler failure on rank 1: every rank raises; the update count stays the same on both.
        runner._reset_sampler.fail_next = rank == 1
        boundary_fails(1, "an injected boundary failure")
        assert state.updates == 0
        state.synchronize()
        # The pool's merge fails on rank 1 (after the sampler applied its endings): inside the same guard.
        merge = pool.merge_rollout
        if rank == 1:
            def failing_merge(check_capture=True):
                raise RuntimeError("an injected merge failure")
            pool.merge_rollout = failing_merge
        boundary_fails(1, "an injected merge failure")
        pool.merge_rollout = merge
        # The rollout's NaN flags on rank 0 (the deferred check: no read of its own) and the pool's exact-capture flag
        # on rank 1 ride in the boundary's failure word.
        check = runner.alg.rollout_nan_check
        values = torch.tensor([[0.0, float("nan") if rank == 0 else 0.0]])
        check.record({"policy": values}, torch.zeros(1), torch.zeros(1))
        check.check()
        assert check.flags is None
        boundary_fails(0, "observation group 'policy'")
        if rank != 0:
            check.raise_pending()
        pool.state_codec.inexact = rank == 1
        boundary_fails(1, "an injected inexact capture")
        pool.state_codec.inexact = False
        # The boundary's flags fail to build on rank 1 (inside the guard; Codex r14).
        flags = runner.boundary_flags
        if rank == 1:
            def failing_flags():
                raise RuntimeError("an injected flag failure")
            runner.boundary_flags = failing_flags
        boundary_fails(1, "an injected flag failure")
        runner.boundary_flags = flags
        # A failure recorded since the last boundary (a log or a checkpoint write) on rank 0 raises on both.
        if rank == 0:
            runner.record_failure(RuntimeError("an injected log failure"))
        boundary_fails(0, "an injected log failure")
        state.synchronize()
        assert state.updates == 2
        # Several ranks: the pool's update builds no metric part (the log's guarded provider does, Codex r14).
        build = pool._update_device_part
        pool._update_device_part = None
        assert pool.after_update() == {}
        pool._update_device_part = build
        assert pool.take_metric_device_part() is not None and pool.take_metric_device_part() is None
        # learn()'s range: ranks that would train different iterations raise together after one all_reduce.
        counter.take()
        with pytest.raises(RuntimeError, match="would train different iterations"):
            state.agree_learn(0, 5 + rank)
        assert counter.take() == {"all_reduce": 1}
        state.agree_learn(3, 8)
        with pytest.raises(RuntimeError, match="runs no iteration"):
            state.agree_learn(3, 3)
        # learn()'s end: a failure recorded on rank 1 after its last fail-together point raises on both.
        counter.take()
        with pytest.raises(RuntimeError, match="failed on rank 1 after its last fail-together point"):
            state.agree_end(RuntimeError("an injected late failure") if rank == 1 else None)
        assert counter.take() == {"all_reduce": 1}
        state.agree_end(None)
        # Save points at different iterations: both raise after the one all_gather, each reclaiming its files.
        counter.take()
        runner.current_learning_iteration = 4 + rank
        with pytest.raises(RuntimeError, match="different iterations"):
            runner.save_point(4 + rank)
        assert counter.take() == {"all_gather": 1}
        dist.barrier()
        assert not glob.glob(f"{path}/rank_shards/*") and not glob.glob(f"{path}/model_*.pt")
    finally:
        dist.destroy_process_group()


def _node_term_failure_worker(rank, path):
    """The finger-node term (task_state.hand_node_way: the way tables, the rope value, the signed distance) is first
    built at the environment's construction, before the runner: rank 1's build fails there (a grasp its rope value file
    lacks) and is only recorded; the runner's _build_runtime (build_stage_runtime: tracker.hand_node_way) raises it inside
    the setup agreement, so both ranks raise together after the one setup all_gather, rank 0 with a term that built."""
    from manipulation.tasks.kestrel.core.rl.runner import StageRunner
    from manipulation.tasks.kestrel.task.course.rank_local import LocalLadderTaskState
    from manipulation.tasks.kestrel.task.state.task_state import KestrelTaskState

    _init(rank, path)
    try:
        tracker = KestrelTaskState.__new__(KestrelTaskState)
        tracker.hand_nodes, tracker._hand_node_failure = None, None

        def build():
            if rank == 1:
                raise ValueError("The rope value file r.npz has no chains for 1 grasps of the run: [212].")
            return "term"

        tracker._build_hand_node_way = build
        assert KestrelTaskState._node_term(tracker) == (None if rank == 1 else "term")
        runner = _runner(rank, 2, path)

        class _Same(LocalLadderTaskState):
            def plan(self, rank):
                return (2, 11, 12, 13, int(self.runner.rank_layout["max_local_targets"]), 21, 14, 15, 16, 17, 18, 19,
                        20)

        runner._distributed_state = _Same(runner, "cpu")
        runner._distributed_state.initialize()
        runner._build_runtime = lambda train_cfg: KestrelTaskState.hand_node_way(tracker)
        counter = Counter()
        with pytest.raises(RuntimeError, match=r"setup failed on rank\(s\) \[1\]"):
            StageRunner._build_and_agree(runner, {})
        assert counter.take() == {"all_gather": 1}
    finally:
        dist.destroy_process_group()


def test_a_node_term_failure_recorded_at_the_environments_construction_raises_on_every_rank(tmp_path):
    mp.spawn(_node_term_failure_worker, args=(str(tmp_path),), nprocs=2, join=True)


def test_a_failure_on_one_rank_raises_on_every_rank_together(tmp_path):
    mp.spawn(_failure_worker, args=(str(tmp_path),), nprocs=2, join=True)


# -- the log: one gather_object ------------------------------------------------------------------------------------------


class _Writer:
    def __init__(self):
        self.values = {}

    def add_scalar(self, name, value, iteration):
        self.values[(iteration, name)] = float(value)


def _logger_worker(rank, path):
    from manipulation.tasks.kestrel.core.rl.distributed_logger import DistributedLogger
    from manipulation.tasks.kestrel.core.rl.runner import StageRunner
    from tests.kestrel.fakes import InlineLogWriter

    _init(rank, path)
    try:
        logger = DistributedLogger(log_dir=None, cfg={"algorithm": {"rnd_cfg": None}, "num_steps_per_env": 2},
                                   env_cfg={}, num_envs=2, is_distributed=True, gpu_world_size=2,
                                   gpu_global_rank=rank, device="cpu")
        logger.writer = InlineLogWriter(logger, _Writer()) if rank == 0 else None
        logger.logger_type = "tensorboard"
        logger.console = None
        # The runner's target logging: the writer's ids are the run's whole selection, not the rank's own.
        host = SimpleNamespace(logger=logger, _task_env=SimpleNamespace(cfg=SimpleNamespace(global_target_ids=TARGETS)),
                               _target_ids=own(rank), _configure_episode_metrics=lambda: None)
        StageRunner._configure_target_logging(host)
        assert logger.target_ids == TARGETS
        failures = []
        calls = {"n": 0}

        def part():
            calls["n"] += 1
            if rank == 1 and calls["n"] == 3:
                raise RuntimeError("an injected part failure")
            targets = np.full(4, -1, dtype=np.int64)
            targets[:len(own(rank))] = own(rank)
            # The fourth log's part of rank 1 cannot be pickled.
            unpicklable = (lambda: None) if rank == 1 and calls["n"] == 4 else None
            return {"targets": targets, "value": np.arange(4, dtype=np.float64) + 10 * rank, "extra": unpicklable}

        def merge(parts):
            assert len({part["value"].shape for part in parts}) == 1
            ids = np.concatenate([p["targets"] for p in parts])
            values = np.concatenate([p["value"] for p in parts])
            return {f"Curriculum/rank_local/{t}/value": float(v) for t, v in zip(ids, values) if t >= 0}, {}

        logger.rank_part_provider, logger.rank_part_merger = part, merge
        logger.failure_sink = failures.append
        sent, gather_object = [], dist.gather_object
        dist.gather_object = lambda obj, *args, **kwargs: (sent.append(len(obj)), gather_object(obj, *args, **kwargs))
        counter = Counter()
        for iteration in range(4):
            logger.log(it=iteration, start_it=0, total_it=4, collect_time=0.1 + rank, learn_time=0.2,
                       loss_dict={"value": 0.0}, learning_rate=0.001, action_std=torch.tensor([0.35]),
                       rnd_weight=None, print_minimal=True)
            assert counter.take() == {"all_gather": 1, "gather": 1}, "a log is one gather_object"
        # gather_object pads every rank's bytes to the longest: rank 0 sends none of its own.
        assert len(sent) == 4 and all((size == 0) == (rank == 0) for size in sent)
        # The third log failed to build on rank 1, the fourth to pickle there: rank 1 recorded its own failures, rank 0
        # the payloads' statuses.
        assert len(failures) == 2
        # The pickling failure's text: "Can't get local object ..." (Python 3.12; "Can't pickle local object ..." before).
        expected = (["failed on rank 1"] * 2 if rank == 0 else ["an injected part failure", "local object"])
        for failure, text in zip(failures, expected):
            assert text in str(failure), (failure, text)
        if rank == 0:
            values = logger.writer.values
            for iteration in range(2):
                assert values[(iteration, "Curriculum/rank_local/211/value")] == 13.0
                assert values[(iteration, "Curriculum/rank_local/112/value")] == 1.0
                assert values[(iteration, "Perf/collection_time")] == pytest.approx(1.1)
            assert (2, "Curriculum/rank_local/211/value") not in values
            assert (3, "Curriculum/rank_local/211/value") not in values
    finally:
        dist.destroy_process_group()


def test_the_log_is_one_gather_object_of_fixed_shapes_and_a_part_failure_reaches_both_ranks(tmp_path):
    mp.spawn(_logger_worker, args=(str(tmp_path),), nprocs=2, join=True)


def test_the_writer_names_every_ranks_targets():
    """StageRunner._configure_target_logging: above the per-target TensorBoard limit counted over the run's whole
    selection (80 targets, 40 per rank), rank 0's writer diverts every rank's per-target scalars to its target_metrics
    files; the episode accumulator keeps the rank's own targets (Codex r12: root's 40 local ids kept them in
    TensorBoard)."""
    from manipulation.tasks.kestrel.core.rl.episode_metrics import diverts_target_metrics
    from manipulation.tasks.kestrel.core.rl.runner import StageRunner

    everyone = tuple(range(1000, 1080))
    configured = []
    host = SimpleNamespace(logger=SimpleNamespace(), _target_ids=everyone[:40],
                           _task_env=SimpleNamespace(cfg=SimpleNamespace(global_target_ids=everyone)),
                           _configure_episode_metrics=lambda: configured.append(True))
    StageRunner._configure_target_logging(host)
    assert host.logger.target_ids == everyone and diverts_target_metrics(host.logger)


def test_the_layout_counts_every_ranks_targets_from_the_partition():
    """rank_local.local_target_counts / local_grasp_counts: per rank the selection's targets whose object is in its
    shard and their parent grasps (one process: every target and grasp), from the configuration alone; rank_layout
    records both and their maxima."""
    from manipulation.tasks.kestrel.task.course.rank_local import (local_grasp_counts,
                                                                    local_target_counts,
                                                                    rank_layout)

    objects = sorted(set(OBJECT_OF.values()))
    selection = SimpleNamespace(target_ids=TARGETS, slots=list(range(len(TARGETS))), object_slots=objects,
                                target_set=SimpleNamespace(arrays={"object_slot": [OBJECT_OF[t] for t in TARGETS]},
                                                           grasp_ids=lambda: dict(GRASP_OF)))
    def cfg(shards, placement="sharded"):
        return SimpleNamespace(object_shards=shards, object_placement=placement)

    assert local_target_counts(cfg(SHARDS), selection) == (2, 4)
    assert local_target_counts(cfg(((0, 1, 2),)), selection) == (6,)
    assert local_grasp_counts(cfg(SHARDS), selection) == (2, 3)
    assert local_grasp_counts(cfg(((0, 1, 2),)), selection) == (5,)
    assert rank_layout(cfg(SHARDS), selection) == LAYOUT
    assert rank_layout(cfg(((0, 1, 2),)), selection) == ONE
    # Shared targets: the same record on any number of ranks.
    assert rank_layout(cfg(((0, 1, 2),), "replicated"), selection) == {
        "object_placement": "replicated", "max_local_targets": 6, "max_local_grasps": 5}


def _plan_runner(rank, *, spawn=None, targets=None, keys=("a", "b", "c"), rows=ROWS, grasps=GRASP_OF):
    from manipulation.tasks.kestrel.task.advantage_scale import (AdvantageScale,
                                                                  AdvantageScaleConfig)
    from manipulation.tasks.kestrel.task.course.rank_local import local_target_counts

    objects = sorted(set(OBJECT_OF.values()))
    selection = SimpleNamespace(target_ids=TARGETS, slots=list(range(len(TARGETS))), object_slots=objects,
                                target_set=SimpleNamespace(arrays={"object_slot": [OBJECT_OF[t] for t in TARGETS]},
                                                           digest="d" * 64, grasp_ids=lambda: dict(GRASP_OF)))
    cfg = SimpleNamespace(RANK_LOCAL_TARGETS=True, object_shards=SHARDS, global_target_ids=TARGETS, object_keys=keys,
                          object_spawn_slots=SHARDS[rank] if spawn is None else spawn, object_placement="sharded")
    counts = local_target_counts(cfg, selection)
    scale = AdvantageScale(SimpleNamespace(is_recurrent=False, hidden_output_dim=lambda: 4), AdvantageScaleConfig(),
                           "cpu", distributed=True)
    return SimpleNamespace(task_env=SimpleNamespace(cfg=cfg), rank_selection=selection,
                           rank_layout={"world_size": 2, "local_target_counts": list(counts),
                                        "max_local_targets": max(counts)},
                           _reset_sampler=SimpleNamespace(
                               _selected_target_ids=own(rank) if targets is None else targets,
                               _target_sampler=SimpleNamespace(row_labels=rows, grasp_of_target=tuple(
                                   grasps[t] for t in (own(rank) if targets is None else targets)))),
                           _continuation_pool=SimpleNamespace(ladder_identity={"layout": "B", "rows": list(rows),
                                                                               "palm_points": "wrist"}),
                           metric_schema=lambda: (tuple(rows), "pool"), save_schedule=lambda: (2, True),
                           _advantage_scale=scale, _contract={"training": {"advantage_scale": scale.contract()}},
                           cfg={"algorithm": {"schedule": "fixed"}, "num_steps_per_env": 16})


def test_the_setup_plan_checks_the_rank_against_the_partition():
    """LocalLadderTaskState.plan: the same words on every rank of a consistent partition (world size, selection with
    the TargetSet digest, ownership, object keys, padding, the sampler's rows, the pool's ladder, the metric schema, the
    save schedule and the advantage scale's initial parameters - built alike on two ranks without a broadcast); other
    rows change their words; a rank spawning other slots, running other targets, or a partition splitting one physical
    object over ranks is refused."""
    from manipulation.tasks.kestrel.task.course.rank_local import LocalLadderTaskState

    plans = [LocalLadderTaskState(_plan_runner(rank), "cpu").plan(rank) for rank in range(2)]
    fields = LocalLadderTaskState.PLAN_FIELDS
    assert plans[0] == plans[1] and len(plans[0]) == len(fields) and plans[0][0] == 2
    assert plans[0][fields.index("padding")] == 4
    other = LocalLadderTaskState(_plan_runner(1, rows=ROWS[:-1]), "cpu").plan(1)
    assert [name for name, a, b in zip(fields, plans[1], other) if a != b] == ["sampler_rows", "pool_ladder",
                                                                              "metric_schema"]
    with pytest.raises(ValueError, match="spawns slots"):
        LocalLadderTaskState(_plan_runner(1, spawn=(1,)), "cpu").plan(1)
    with pytest.raises(ValueError, match="not its objects' targets"):
        LocalLadderTaskState(_plan_runner(0, targets=(111,)), "cpu").plan(0)
    with pytest.raises(ValueError, match="one owner rank per physical object"):
        LocalLadderTaskState(_plan_runner(0, keys=("a", "a", "c")), "cpu").plan(0)
    # A sampler keyed by other grasps than the TargetSet's parent grasps is refused.
    with pytest.raises(ValueError, match="other grasps"):
        LocalLadderTaskState(_plan_runner(1, grasps={**GRASP_OF, 114: 14}), "cpu").plan(1)

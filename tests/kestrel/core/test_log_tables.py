"""The log's per-target tables (episode_metrics.PairTable / MetricTable) pool and write as the scalar pairs they replace,
the fixed-layout summaries keep their by-key pooling, and the writer process (log_writer.LogWriter) drops a report
instead of waiting, copies its RAM files into the run directory and removes them."""

from datetime import timedelta
import os
import time

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

from manipulation.tasks.kestrel.core.rl.episode_metrics import (PairTable, expand_tables,
                                                                 pool_episode_totals, read_target_metrics)
from tests.kestrel.fakes import InlineLogWriter
from tests.kestrel.metric_tables import table_pairs


def _by_key_means(every_rank):
    """The former pooling (DistributedLogger before the tables): every pair added by key from 0.0 in rank order, a tag
    dropped where its pooled count is 0."""
    sums = {}
    for totals in every_rank:
        for key, (value, count) in table_pairs(totals).items():
            aggregate = sums.setdefault(key, [0.0, 0.0])
            aggregate[0] += value
            aggregate[1] += count
    return {key: total / count for key, (total, count) in sums.items() if count}


def test_pair_tables_pool_value_for_value_as_their_scalar_pairs():
    generator = np.random.default_rng(3)
    tails = ("a", "b", "c")
    every_rank = []
    for rank in range(3):
        # Overlapping ids (a replicated sampler's ranks) in any order, zero counts on some cells and whole rows.
        ids = generator.permutation(np.arange(40, dtype=np.int64))[:25]
        counts = generator.integers(0, 3, size=(25, 3)).astype(np.float64)
        counts[rank::5] = 0.0
        sums = generator.normal(size=(25, 3)) * (counts != 0)
        every_rank.append({"Ladder/row_01_0/reached_rate": [float(rank), float(rank % 2)],
                           "family": PairTable(head="Curriculum/target_sampling", tails=tails, ids=ids, sums=sums,
                                               counts=counts)})
    pooled = expand_tables(pool_episode_totals(every_rank))
    reference = _by_key_means(every_rank)
    assert pooled.keys() == reference.keys()
    # Bit for bit: the same additions in the same order, the same division.
    assert all(pooled[key] == reference[key] or (np.isnan(pooled[key]) and np.isnan(reference[key]))
               for key in reference)
    assert any(key.startswith("Curriculum/target_sampling/") for key in pooled)


def test_a_table_replaces_an_earlier_sources_scalars_of_its_cells_as_the_pairs_did():
    from types import SimpleNamespace

    from manipulation.tasks.kestrel.core.rl.episode_metrics import local_episode_totals, totals_means

    # A reset's per-target scalars left in the step extras (before the logger deferred them), then the start monitor's
    # table: its cells replace them - with its value, or with no value where its count is 0 - as its pairs did.
    stale = {"Curriculum/target_sampling/5/success_wrap_start": 0.0, "Curriculum/target_sampling/5/episodes_wrap_start": 9.0,
             "Curriculum/target_sampling/6/success_wrap_start": 0.25, "Episode/success": 1.0}
    table = PairTable(head="Curriculum/target_sampling", tails=("success_wrap_start", "episodes_wrap_start"),
                      ids=np.array([5], dtype=np.int64), sums=np.array([[0.0, 2.0]]), counts=np.array([[0.0, 1.0]]))
    logger = SimpleNamespace(ep_extras=[stale], sampling_metrics_provider=lambda: {"start": table})
    means = expand_tables(totals_means(local_episode_totals(logger)))
    assert means == {"Curriculum/target_sampling/5/episodes_wrap_start": 2.0,
                     "Curriculum/target_sampling/6/success_wrap_start": 0.25, "Episode/success": 1.0}


class _FixedLayoutLog:
    """A fixed-layout summary (ladder.LadderEpisodeLog's contract): every tag every update, zero-count pairs included."""

    def __init__(self, rank):
        self.rank = rank

    def drain(self):
        return {"Ladder/row_01_0/reached_rate": [3.0, 4.0] if self.rank == 0 else [0.0, 0.0],
                "Ladder/row_02_1/reached_rate": [0.0, 0.0],
                "Ladder/row_03_2/paid_rate": [0.0, 0.0] if self.rank == 0 else [1.0, 2.0]}

    def clear(self):
        pass


class _Writer:
    def __init__(self):
        self.values = {}

    def add_scalar(self, name, value, iteration):
        self.values[(iteration, name)] = float(value)


def _worker(rank, rendezvous, log_dir, destination):
    from manipulation.tasks.kestrel.core.rl.distributed_logger import DistributedLogger
    from manipulation.tasks.kestrel.core.rl.episode_metrics import TargetEpisodeMetrics

    torch.set_num_threads(1)
    torch.distributed.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2,
                                         timeout=timedelta(seconds=30))
    logger = DistributedLogger(log_dir=log_dir if rank == 0 else None,
                               cfg={"algorithm": {"rnd_cfg": None}, "num_steps_per_env": 2,
                                    "target_metrics_interval": 1}, env_cfg={}, num_envs=2,
                               is_distributed=True, gpu_world_size=2, gpu_global_rank=rank, device="cpu")
    logger.writer = InlineLogWriter(logger, _Writer()) if rank == 0 else None
    logger.logger_type = "tensorboard"
    # Above the per-target TensorBoard limit: the per-target values go to the target_metrics files.
    logger.target_ids = tuple(range(1, 81))
    own = tuple(range(1, 41)) if rank == 0 else tuple(range(41, 81))
    accumulator = TargetEpisodeMetrics(own, "cpu")
    logger.target_metric_accumulator = accumulator
    logger.episode_total_accumulators = (_FixedLayoutLog(rank),)
    ids = np.asarray(own, dtype=np.int64)
    wrap = np.where(ids % 3 == 0, 0.0, ids * 1.0)
    logger.sampling_metrics_provider = lambda: {"start": PairTable(
        head="Curriculum/target_sampling", tails=("episodes_wrap_start", "success_wrap_start"), ids=ids,
        sums=np.stack((ids * 0.5, wrap * 0.5), 1), counts=np.stack((np.ones(len(ids)), wrap), 1))}
    try:
        with torch.inference_mode():
            accumulator.add(torch.tensor([own[0], own[1], own[0]]), {"a": torch.tensor([1.0, 2.0, 4.0])})
        logger.process_env_step(torch.tensor([1.0, 3.0]), torch.tensor([True, True]), {"log": {"success": torch.ones(2)}})
        logger.log(it=0, start_it=0, total_it=1, collect_time=0.1, learn_time=0.2, loss_dict={"value": 0.0},
                   learning_rate=0.001, action_std=torch.tensor([0.35]), rnd_weight=None, print_minimal=True)
        if rank == 0:
            torch.save({name: value for (step, name), value in logger.writer.writer.values.items()}, destination)
    finally:
        torch.distributed.destroy_process_group()


def test_two_ranks_pool_fixed_layout_pairs_with_a_zero_local_count_and_per_target_tables(tmp_path):
    output, log_dir = tmp_path / "seen.pt", tmp_path / "run"
    mp.spawn(_worker, args=(str(tmp_path / "rendezvous"), str(log_dir), str(output)), nprocs=2, join=True)
    scalars = torch.load(output, weights_only=True)
    # A pair with a zero count on one rank pools with the other's; a tag is dropped only where its POOLED count is 0;
    # the tags reach the writer unchanged.
    assert scalars["Ladder/row_01_0/reached_rate"] == 0.75
    assert scalars["Ladder/row_03_2/paid_rate"] == 0.5
    assert "Ladder/row_02_1/reached_rate" not in scalars
    assert scalars["Perf/log_writer_dropped_updates"] == 0.0
    # Above the per-target limit the per-target tables reach the target_metrics file as the scalars they stand for:
    # each rank's targets, the per-reset means, a cell without a count absent.
    assert not any(name.startswith(("Metrics/target/", "Curriculum/target_sampling/")) for name in scalars)
    written = {tag: values[0] for tag, values in read_target_metrics(log_dir).items()}
    assert written["Metrics/target/1/a"] == 2.5 and written["Metrics/target/2/a"] == 2.0
    assert written["Metrics/target/41/a"] == 2.5 and written["Metrics/target/42/a"] == 2.0
    assert "Metrics/target/3/a" not in written
    assert written["Curriculum/target_sampling/7/episodes_wrap_start"] == 3.5
    assert written["Curriculum/target_sampling/7/success_wrap_start"] == 0.5
    assert written["Curriculum/target_sampling/80/episodes_wrap_start"] == 40.0
    # Target 6 (6 % 3 == 0): its success pair has count 0 - no value.
    assert "Curriculum/target_sampling/6/success_wrap_start" not in written
    assert "Curriculum/target_sampling/6/episodes_wrap_start" in written
    assert len(written) == 4 + 80 + 80 - 26


def _task_logger(log_dir):
    from manipulation.tasks.kestrel.core.rl.task_logger import TaskLogger

    logger = TaskLogger(log_dir=str(log_dir), cfg={"algorithm": {"rnd_cfg": None}, "num_steps_per_env": 2,
                                                   "target_metrics_interval": 4}, env_cfg={}, num_envs=2,
                        is_distributed=False, gpu_world_size=1, gpu_global_rank=0, device="cpu")
    logger.logger_type = "tensorboard"
    logger.target_ids = tuple(range(100))
    return logger


def _scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    values = {}
    for path in sorted(run_dir.glob("events.out.tfevents.*")):
        events = EventAccumulator(str(path), size_guidance={"scalars": 0})
        events.Reload()
        for tag in events.Tags()["scalars"]:
            values.update({(tag, event.step): event.value for event in events.Scalars(tag)})
    return values


def test_the_writer_process_drops_a_full_queue_pins_itself_and_copies_its_ram_files(tmp_path, monkeypatch):
    from manipulation.tasks.kestrel.core.rl import log_writer

    monkeypatch.setattr(log_writer, "MAX_PENDING_UPDATES", 1)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    logger = _task_logger(run_dir)
    writer = logger.writer = log_writer.LogWriter(logger.writer_state())
    try:
        # The writer process takes seconds to start: the reports after the first find the queue full.
        for iteration in range(4):
            logger.process_env_step(torch.tensor([1.0, 2.0]), torch.tensor([True, False]),
                                    {"log": {"success": torch.ones(2), f"Metrics/target/{iteration}/a": 1.0 + iteration}})
            start = time.perf_counter()
            logger.log(it=iteration, start_it=0, total_it=8, collect_time=0.1, learn_time=0.2, loss_dict={"value": 0.0},
                       learning_rate=0.001, action_std=torch.tensor([0.35]), rnd_weight=None, print_minimal=True)
            assert time.perf_counter() - start < 1.0
        assert writer.updates == 4 and writer.dropped_updates == 3
        deadline = time.monotonic() + 120
        while os.sched_getaffinity(writer._process.pid) != set(writer.cpus) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert os.sched_getaffinity(writer._process.pid) == set(writer.cpus)
        assert writer.cpus == log_writer.writer_cpus(os.sched_getaffinity(0))
        # Wait until the first report is written (its slot back), then one more report and a checkpoint's flush.
        while not writer._slots.acquire(timeout=1.0):
            assert time.monotonic() < deadline
        writer._slots.release()
        logger.process_env_step(torch.tensor([1.0, 2.0]), torch.tensor([True, False]),
                                {"log": {"success": torch.ones(2), "Metrics/target/4/a": 5.0}})
        logger.log(it=4, start_it=0, total_it=8, collect_time=0.1, learn_time=0.2, loss_dict={"value": 0.0},
                   learning_rate=0.001, action_std=torch.tensor([0.35]), rnd_weight=None, print_minimal=True)
        logger.save_model(str(run_dir / "model_4.pt"), 4)
        while not (run_dir / "target_metrics" / "it_000004.npz").exists():
            assert time.monotonic() < deadline
            time.sleep(0.2)
        pid = writer._process.pid
        staging = [name for name in os.listdir("/dev/shm") if name.startswith(f"fg_log_writer_run_{pid}_")]
        assert len(staging) == 1
    finally:
        logger.stop_logging_writer()
    assert not os.path.exists(os.path.join("/dev/shm", staging[0]))
    scalars = _scalars(run_dir)
    assert {step for tag, step in scalars if tag == "Perf/log_writer_dropped_updates"} == {0, 4}
    assert scalars[("Perf/log_writer_dropped_updates", 0)] == 0.0
    assert scalars[("Perf/log_writer_dropped_updates", 4)] == 3.0
    assert {step for tag, step in scalars if tag == "Loss/value"} == {0, 4}
    files = sorted(path.name for path in (run_dir / "target_metrics").iterdir())
    assert files == ["it_000000.npz", "it_000004.npz"]
    written = read_target_metrics(run_dir)
    assert written["Metrics/target/0/a"] == {0: 1.0}
    # The dropped reports' per-target values are in their interval's file.
    assert [written[f"Metrics/target/{target}/a"] for target in (1, 2, 3, 4)] == [
        {4: 2.0}, {4: 3.0}, {4: 4.0}, {4: 5.0}]
    with np.load(run_dir / "target_metrics" / "it_000004.npz") as data:
        assert data["updates"].tolist() == [1, 4, 4]


def test_a_continued_runs_file_replaces_the_shorter_one_written_at_the_stop(tmp_path):
    """A run stopped after update 143 (its last file of the updates 141 .. 143) and continued from a checkpoint of
    update 120 writes those updates again: the new file of 141 .. 160 replaces it_000143; the files of other intervals
    stay."""
    from manipulation.tasks.kestrel.core.rl.episode_metrics import write_npz
    from manipulation.tasks.kestrel.core.rl.log_writer import _RunDirectoryCopy

    staging, run_dir = tmp_path / "ram", tmp_path / "run"
    for folder, first, last in ((run_dir, 121, 140), (run_dir, 141, 143), (staging, 141, 160)):
        (folder / "target_metrics").mkdir(parents=True, exist_ok=True)
        write_npz(folder / "target_metrics" / f"it_{last:06d}.npz", tags=np.asarray([b"a"]), values=np.ones(1),
                  updates=np.asarray([first, last, last - first + 1]))
    assert _RunDirectoryCopy(staging, run_dir).flush(None)
    assert sorted(path.name for path in (run_dir / "target_metrics").iterdir()) == ["it_000140.npz", "it_000160.npz"]

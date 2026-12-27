"""A run with more than PER_TARGET_TENSORBOARD_LIMIT targets keeps its per-target scalars out of TensorBoard: they go,
under the same tag and value, to <log_dir>/target_metrics/it_<iteration>.npz (tags UTF-8 bytes, values float64), and
TensorBoard keeps every other scalar. A run with at most the limit writes exactly what it wrote before. A file covers
agent.target_metrics_interval updates: every episode of them counts once."""
from __future__ import annotations

import io
import math
import struct
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest
import torch

from manipulation.tasks.kestrel.core.rl import episode_metrics
from manipulation.tasks.kestrel.core.rl.episode_metrics import (
    PER_TARGET_TENSORBOARD_LIMIT, divert_target_metrics, flush_target_metrics, names_a_target, read_target_metrics,
    write_scalar_metrics,
)
from tests.kestrel.fakes import inline_writer


class _Writer:
    def __init__(self):
        self.scalars = {}

    def add_scalar(self, tag, value, iteration):
        self.scalars[tag] = float(value)


def _logger(tmp_path, count):
    from types import SimpleNamespace

    return SimpleNamespace(logger_type="plain", writer=_Writer(), log_dir=str(tmp_path),
                           target_ids=tuple(range(630093000, 630093000 + count)))


def test_runs_up_to_the_limit_write_every_scalar_to_tensorboard(tmp_path):
    logger = _logger(tmp_path, PER_TARGET_TENSORBOARD_LIMIT)
    metrics = {"Curriculum/course/target_630093001/stage": 8.1, "Curriculum/course/stage": 8.0, "reward": 1.5}
    assert write_scalar_metrics(logger, metrics, 7) is metrics
    assert logger.writer.scalars == {"Curriculum/course/target_630093001/stage": 8.1, "Curriculum/course/stage": 8.0,
                                     "Episode/reward": 1.5}
    loss = {"continuation_pool_pool/630093001/states": 3.0}
    assert divert_target_metrics(logger, loss, loss=True) is loss
    flush_target_metrics(logger, 7)
    assert not (tmp_path / "target_metrics").exists()


def test_large_runs_move_per_target_scalars_to_one_file_per_log(tmp_path):
    logger = _logger(tmp_path, 1000)
    metrics = {"Curriculum/course/target_630093001/stage": 8.1, "Curriculum/target_sampling/630093002/mastered": 0.0,
               "ContinuationPool/630093003/1024/pool/episodes": 4.0, "Targets/630093004/Success/course_rate": 0.75,
               "Curriculum/course/stage": 8.0, "ContinuationPool/updated": 1.0, "reward": 1.5, "Metrics/nan": math.nan}
    kept = write_scalar_metrics(logger, metrics, 701)
    assert kept == {"Curriculum/course/stage": 8.0, "ContinuationPool/updated": 1.0, "reward": 1.5,
                    "Metrics/nan": kept["Metrics/nan"]} and math.isnan(kept["Metrics/nan"])
    assert set(logger.writer.scalars) == {"Curriculum/course/stage", "ContinuationPool/updated", "Episode/reward",
                                          "Metrics/nan"}
    loss = {"continuation_pool_pool/630093001/states": 3.0, "surrogate": torch.tensor(0.5),
            "continuation_pool_yield_total/630093999/original/admitted": 2.0}
    assert divert_target_metrics(logger, loss, loss=True) == {"surrogate": loss["surrogate"]}
    assert "continuation_pool_pool/630093001/states" in loss  # the caller's dict is untouched
    flush_target_metrics(logger, 701)
    flush_target_metrics(logger, 702)  # nothing buffered: no file
    assert sorted(p.name for p in (tmp_path / "target_metrics").iterdir()) == ["it_000701.npz"]
    with np.load(tmp_path / "target_metrics" / "it_000701.npz") as data:
        assert data["tags"].dtype.kind == "S" and data["values"].dtype == np.float64
        # The reader of the earlier AC100 runs (x6/ac100_contact.py) decodes the tags as bytes.
        assert [tag.decode() for tag in data["tags"]][0] == "Curriculum/course/target_630093001/stage"
    assert read_target_metrics(tmp_path) == {
        "Curriculum/course/target_630093001/stage": {701: 8.1},
        "Curriculum/target_sampling/630093002/mastered": {701: 0.0},
        "ContinuationPool/630093003/1024/pool/episodes": {701: 4.0},
        "Targets/630093004/Success/course_rate": {701: 0.75},
        "Loss/continuation_pool_pool/630093001/states": {701: 3.0},
        "Loss/continuation_pool_yield_total/630093999/original/admitted": {701: 2.0}}
    assert set(read_target_metrics(tmp_path, ("Curriculum/course/",))) == {"Curriculum/course/target_630093001/stage"}


def test_unicode_tag_files_still_read(tmp_path):
    (tmp_path / "target_metrics").mkdir()
    np.savez_compressed(tmp_path / "target_metrics" / "it_001200.npz",
                        tags=np.array(["Curriculum/course/target_630093001/stage"], dtype=str), values=np.array([8.0]))
    assert read_target_metrics(tmp_path) == {"Curriculum/course/target_630093001/stage": {1200: 8.0}}


def test_tag_answers_are_memoized_and_follow_the_target_ids(tmp_path):
    from types import SimpleNamespace

    logger = SimpleNamespace(target_ids=tuple(range(1000, 1100)), log_dir=str(tmp_path))
    metrics = {"Curriculum/course/target_1001/stage": 1.0, "Curriculum/course/stage": 2.0, "x/2000/y": 3.0,
               "ContinuationPool/1050/0/pool/episodes": 4.0}
    first = divert_target_metrics(logger, metrics)
    assert first == divert_target_metrics(logger, metrics) == {"Curriculum/course/stage": 2.0, "x/2000/y": 3.0}
    logger.target_ids = tuple(range(2000, 2100))
    assert divert_target_metrics(logger, metrics) == {"Curriculum/course/target_1001/stage": 1.0,
                                                      "Curriculum/course/stage": 2.0,
                                                      "ContinuationPool/1050/0/pool/episodes": 4.0}
    ids = frozenset(str(t) for t in logger.target_ids)
    assert [names_a_target(tag, ids) for tag in metrics] == [False, False, True, False]


# ---------------------------------------------------------------------------------------------------- end to end
def _event_rows(directory):
    """(tag, step, float32 bits) of every scalar value in the event files, and whether a custom-scalar layout exists."""
    from tensorboard.compat.proto import event_pb2
    rows, layout = [], False
    for path in sorted(Path(directory).glob("events.out.tfevents.*")):
        data = path.read_bytes()
        offset = 0
        while offset < len(data):
            (length,) = struct.unpack("<Q", data[offset:offset + 8])
            event = event_pb2.Event.FromString(data[offset + 12:offset + 12 + length])
            offset += 16 + length
            for value in event.summary.value:
                if value.HasField("simple_value"):
                    rows.append((value.tag, event.step, struct.pack("<f", value.simple_value)))
                elif value.metadata.plugin_data.plugin_name == "custom_scalars":
                    layout = True
    return rows, layout


def _file_rows(directory):
    rows = []
    for path in sorted((Path(directory) / "target_metrics").glob("it_*.npz")):
        step = int(path.stem.removeprefix("it_"))
        with np.load(path) as data:
            bits = data["values"].astype(np.float32).view(np.uint32).tolist()
            rows.extend((tag.decode(), step, struct.pack("<I", word)) for tag, word in zip(data["tags"].tolist(), bits))
    return rows


TARGETS = tuple(range(85733, 85733 + 70))


def _stage_logger(directory, targets, interval=1):
    from torch.utils.tensorboard import SummaryWriter
    from manipulation.tasks.kestrel.core.rl.task_logger import TaskLogger
    from manipulation.tasks.kestrel.task import metrics

    logger = TaskLogger(log_dir=str(directory), cfg={"algorithm": {"rnd_cfg": None}, "num_steps_per_env": 2,
                                                     "target_metrics_interval": interval},
                        env_cfg={}, num_envs=4, is_distributed=False, gpu_world_size=1, gpu_global_rank=0, device="cpu")
    inline_writer(logger, SummaryWriter(str(directory), flush_secs=10))
    logger.logger_type = "tensorboard"
    logger.console = metrics.log_console
    logger.target_ids = targets
    return logger


def _loss(iteration, targets):
    values = {"value": 0.1 + iteration, "surrogate": torch.tensor(0.25), "continuation_pool_pool_states": 3.0,
              "continuation_pool_source_original": 0.75, "continuation_pool_source_pool": 0.25,
              "ContinuationPool/updated": 1.0, "update_time/ppo": 0.5}
    for target in targets[:5]:
        values.update({f"continuation_pool_pool/{target}/{name}": float(k + target % 7 + iteration)
                       for k, name in enumerate(("states", "mean_band", "best_band", "mean_age"))})
        values[f"continuation_pool_yield/{target}/original/candidates"] = 2.0
        # The replay table of the episodes started at band 2.
        values[f"ContinuationPool/{target}/2/original/episodes"] = 3.0 + iteration
        values[f"ContinuationPool/{target}/2/original/successes"] = 1.0
        values[f"ContinuationPool/{target}/2/original/finals"] = 0.0
        for name in ("pos", "rot", "node_way", "node_angle", "palm6_pos", "pos_limit", "rot_limit", "node_way_limit",
                     "node_angle_limit", "length", "highest_row", "paid_rows"):
            values[f"ContinuationPool/{target}/2/original/{name}"] = 0.01 * (target % 11) + iteration
    return values


def _sampling_tables(targets):
    """A sampler's per-target and per-grasp MetricTables and a per-target episode family table (some cells without a
    value), as ResetScene.sampling_metric_totals and the target metric accumulator hand them to the episode means."""
    from manipulation.tasks.kestrel.core.rl.episode_metrics import TARGET_EPISODE_FAMILY, MetricTable

    ids = np.asarray(targets).astype(np.str_)
    grasps = np.strings.add("grasp_", np.arange(3 * len(ids)).astype(np.str_))
    rates = np.linspace(0.0, 1.0, 2 * len(ids)).reshape(-1, 2)
    return {"Curriculum/target_sampling/ladder_sampler": MetricTable(
                rows=ids, heads=("Curriculum/target_sampling",) * 2, tails=("probability", "mastered"),
                values=rates, present=np.arange(2 * len(ids)).reshape(-1, 2) % 5 != 0),
            "Curriculum/grasp_sampling/ladder_sampler": MetricTable(
                rows=grasps, heads=("Curriculum/grasp_sampling",), tails=("probability",),
                values=np.linspace(0.0, 1.0, len(grasps))[:, None]),
            TARGET_EPISODE_FAMILY: MetricTable(
                rows=ids, heads=(TARGET_EPISODE_FAMILY,) * 2, tails=("success_rate", "ladder_highest_row"),
                values=rates[:, ::-1] * 9.0, present=np.arange(2 * len(ids)).reshape(-1, 2) % 3 != 1)}


def _run(directory, targets=TARGETS, tables=False, console=None):
    logger = _stage_logger(directory, targets)
    if tables:
        logger.sampling_metrics_provider = lambda: _sampling_tables(targets)
    for iteration in range(2):
        for step in range(2):
            log = {f"Metrics/target/{target}/position_error_m": 0.001 * (target % 13) + step for target in targets[:9]}
            log.update({"Metrics/grasp/target_position_error_m": 0.02 + iteration, "Metrics/contact_ready_rate": 0.5})
            logger.process_env_step(torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor([True, False, True, False]),
                                    {"log": log})
        captured = io.StringIO()
        with redirect_stdout(captured):
            logger.log(it=iteration, start_it=0, total_it=2, collect_time=1.5, learn_time=0.5,
                       loss_dict=_loss(iteration, targets), learning_rate=1e-4, action_std=torch.tensor([0.35]),
                       rnd_weight=None)
        if console is not None:
            console.append(captured.getvalue())
    logger.writer.close()
    return _event_rows(directory)


def test_the_stage_console_writes_tensorboard_plus_files_equal_to_everything_in_tensorboard(tmp_path, monkeypatch):
    rows, layout = _run(tmp_path / "split")
    files = _file_rows(tmp_path / "split")
    monkeypatch.setattr(episode_metrics, "PER_TARGET_TENSORBOARD_LIMIT", 10 ** 9)
    reference, reference_layout = _run(tmp_path / "reference")
    assert not (tmp_path / "reference" / "target_metrics").exists()
    ids = frozenset(str(t) for t in TARGETS)
    assert reference_layout and not layout  # the custom layout only charts per-target tags
    assert files and all(names_a_target(tag, ids) for tag, _, _ in files)
    assert not any(names_a_target(tag, ids) for tag, _, _ in rows)
    assert sorted(rows + files) == sorted(reference)
    # Every per-target kind is in the files: episode targets, the replay table and the pool counters.
    kinds = {tag.split("/")[0] + "/" + tag.split("/")[1] for tag, _, _ in files}
    assert {"Targets/85733", "ContinuationPool/85733", "Loss/continuation_pool_pool", "Loss/ContinuationPool"} <= kinds
    assert sorted({step for _, step, _ in files}) == [0, 1]


def test_above_the_limit_the_writer_keeps_the_tables_whole_with_the_files_tensorboard_and_console_of_their_cells(
        tmp_path, monkeypatch):
    """Fix 4 (12-20): above the limit the writer process keeps every table whole (writer_means_view): the per-target
    episode family's under the stage's readable names, the samplers' per-target and per-grasp tables as they are - to
    the target_metrics file and to the console's family sums. The
    TensorBoard events, the files' tags and values and the console's text equal those of the writer that expanded
    every table into its scalars."""
    from manipulation.tasks.kestrel.core.rl import task_logger

    console = []
    rows, _ = _run(tmp_path / "whole", tables=True, console=console)
    files = _file_rows(tmp_path / "whole")
    monkeypatch.setattr(task_logger, "writer_means_view", lambda logger, means: episode_metrics.expand_tables(means))
    reference_console = []
    reference, _ = _run(tmp_path / "expanded", tables=True, console=reference_console)
    assert rows == reference
    assert sorted(files) == sorted(_file_rows(tmp_path / "expanded"))
    assert console == reference_console and all("PPO " in text for text in console)
    kinds = {tag.split("/")[0] + "/" + tag.split("/")[1] for tag, _, _ in files}
    assert {"Curriculum/target_sampling", "Curriculum/grasp_sampling", "Targets/85733"} <= kinds
    assert any(tag.endswith("/Ladder/highest_row") for tag, _, _ in files)


@pytest.mark.parametrize("count", [1, PER_TARGET_TENSORBOARD_LIMIT])
def test_small_runs_write_the_same_tensorboard_with_and_without_the_rule(tmp_path, monkeypatch, count):
    rows, layout = _run(tmp_path / "rule", TARGETS[:count])
    monkeypatch.setattr(episode_metrics, "PER_TARGET_TENSORBOARD_LIMIT", 10 ** 9)
    reference, reference_layout = _run(tmp_path / "reference", TARGETS[:count])
    assert rows == reference and layout and reference_layout  # file order, value bits and the layout
    assert not (tmp_path / "rule" / "target_metrics").exists()


def test_a_metric_table_is_its_scalars_below_the_limit_and_one_block_of_the_file_above(tmp_path):
    """Codex final review #12: the continuation pool's per-target metrics travel as one MetricTable (tags
    heads/row/tails): a run up to the limit gets the same scalars it had, a larger run gets the same tags and values in
    its target_metrics file."""
    from manipulation.tasks.kestrel.core.rl.episode_metrics import MetricTable

    table = MetricTable(rows=np.array(["630093001", "630093002"]),
                        heads=("continuation_pool_pool", "continuation_pool_yield"), tails=("states", "pool/admitted"),
                        values=np.array([[3.0, 1.0], [0.0, 2.0]]))
    expected = {"continuation_pool_pool/630093001/states": 3.0, "continuation_pool_yield/630093001/pool/admitted": 1.0,
                "continuation_pool_pool/630093002/states": 0.0, "continuation_pool_yield/630093002/pool/admitted": 2.0}
    small = _logger(tmp_path / "small", PER_TARGET_TENSORBOARD_LIMIT)
    assert divert_target_metrics(small, {"continuation_pool_targets": table, "surrogate": 0.5}, loss=True) == {
        **expected, "surrogate": 0.5}
    large = _logger(tmp_path / "large", 1000)
    loss = {"continuation_pool_targets": table, "surrogate": 0.5,
            "continuation_pool_pool/630093003/states": 4.0}
    assert divert_target_metrics(large, loss, loss=True) == {"surrogate": 0.5}
    flush_target_metrics(large, 9)
    assert read_target_metrics(tmp_path / "large") == {
        "Loss/continuation_pool_pool/630093003/states": {9: 4.0},
        **{"Loss/" + tag: {9: value} for tag, value in expected.items()}}


# --------------------------------------------------------------------------------------------------- the write interval
def _interval_run(directory, interval, updates=12):
    """The stage's logger over the same stream of updates - the episode accumulator, the start monitor's state, the
    sampler's tables, the pool's episode groups and per-target table - with a file every ``interval`` updates."""
    from manipulation.tasks.kestrel.core.rl.episode_metrics import MetricTable, PairTable, TargetEpisodeMetrics
    from manipulation.tasks.kestrel.task import metrics
    from manipulation.tasks.kestrel.task.pool.sampling import EpisodeGroups

    logger = _stage_logger(directory, TARGETS, interval)
    logger.report_metrics = metrics.console_metrics
    logger.target_metric_accumulator = TargetEpisodeMetrics(TARGETS, "cpu")
    ids, groups = np.asarray(TARGETS, dtype=np.int64), EpisodeGroups(TARGETS, 4)
    generator, state = torch.Generator().manual_seed(5), np.zeros((len(ids), 2))
    for update in range(updates):
        count = 25 if update != 7 else 0   # an update without a finished episode
        draw = torch.rand(count, 24, generator=generator)
        ended = torch.as_tensor(TARGETS)[(draw[:, 0] * len(TARGETS)).long()]
        if count:
            logger.target_metric_accumulator.add(ended, {"position_error_m": draw[:, 1],
                                                         "success_rate": draw[:, 2].round()})
            logger.target_metric_accumulator.count_ended(ended, draw[:, 3] < 0.2)
            groups.add(ended, (draw[:, 4] * 4).long(), (draw[:, 5] * 2).long(),
                       draw[:, 6:6 + EpisodeGroups.WIDTH - 10], draw[:, :4], draw[:, 2] < 0.5, draw[:, 3] < 0.5,
                       draw[:, 1] * 300, draw[:, 2] * 4, draw[:, 3] * 4)
        state = 0.9 * state + np.stack((ids % 3 == update % 3, ids % 6 == update % 6), 1)
        logger.sampling_metrics_provider = lambda state=state, update=update: {
            **_sampling_tables(TARGETS),
            "start": PairTable(head="Curriculum/target_sampling", tails=("success_wrap_start",), ids=ids,
                               sums=state[:, 1:].copy(), counts=state[:, :1].copy(), state=True)}
        pool = MetricTable(rows=ids.astype(np.str_), heads=("continuation_pool_pool", "continuation_pool_yield"),
                           tails=("states", "original/admitted"), rules=("latest", "sum"),
                           values=np.stack((ids % 11 + update, ids % (update + 2)), 1).astype(np.float64))
        logger.process_env_step(torch.ones(4), torch.zeros(4, dtype=torch.bool), {"log": {"Metrics/x": float(update)}})
        with redirect_stdout(io.StringIO()):
            logger.log(it=update, start_it=0, total_it=updates + 3, collect_time=1.5, learn_time=0.5,
                       loss_dict={"value": 0.5, "continuation_pool_targets": pool, "continuation_pool_pool_states": 1.0,
                                  "continuation_pool_source_original": 1.0, "continuation_pool_source_pool": 0.0,
                                  **groups.collect()}, learning_rate=1e-4,
                       action_std=torch.tensor([0.35]), rnd_weight=None)
    logger.writer.close()
    return _event_rows(directory)[0]


def test_a_file_counts_every_episode_of_its_interval_once_and_has_the_latest_states(tmp_path):
    """The same twelve updates with a file each and with one every five: the files end at the updates 0, 5, 10 and - the
    writer's stop - 11; a count is the sum of the updates' counts, a mean the updates' means weighted by their episodes,
    a state its last value. TensorBoard is the same, every update."""
    assert _interval_run(tmp_path / "each", 1) == _interval_run(tmp_path / "five", 5)
    each, five = read_target_metrics(tmp_path / "each"), read_target_metrics(tmp_path / "five")
    spans = {0: range(0, 1), 5: range(1, 6), 10: range(6, 11), 11: range(11, 12)}
    for last, span in spans.items():
        with np.load(tmp_path / "five" / "target_metrics" / f"it_{last:06d}.npz") as data:
            assert data["updates"].tolist() == [span[0], last, len(span)]
    assert set(each) == set(five)
    kinds = set()
    for tag, files in five.items():
        found = [last for last, span in spans.items() if any(update in each[tag] for update in span)]
        assert sorted(files) == found, tag
        for last in found:
            updates = [update for update in spans[last] if update in each[tag]]
            values = np.array([each[tag][update] for update in updates])
            head, name = tag.rsplit("/", 1)
            if name in ("episodes", "successes", "finals", "admitted"):
                kinds.add("sum")
                assert files[last] == values.sum(), tag
            elif "ContinuationPool/" in tag:
                kinds.add("mean")
                weights = np.array([each[f"{head}/episodes"][update] for update in updates])
                assert files[last] == pytest.approx((values * weights).sum() / weights.sum(), rel=1e-12), tag
            elif tag.startswith("Curriculum/") or "continuation_pool_pool" in tag:
                kinds.add("latest")
                assert files[last] == values[-1], tag
            elif len(updates) == 1:
                assert files[last] == pytest.approx(values[0], rel=1e-15), tag
    assert kinds == {"sum", "mean", "latest"}
    # The accumulator's means (one value per update and target here): their plain mean, and the solver's fault rate over
    # the ending episodes.
    target = max(TARGETS, key=lambda t: len(each.get(f"Targets/{t}/Position_cm/episode_end", {})))
    tag = f"Targets/{target}/Position_cm/episode_end"
    values = [each[tag][update] for update in spans[5] if update in each[tag]]
    assert len(values) > 1 and five[tag][5] == pytest.approx(np.mean(values), rel=1e-12)
    assert any(tag.startswith("Metrics/target_solver_fault/") for tag in five)


def test_a_dropped_reports_per_target_values_count_in_their_interval(tmp_path):
    from manipulation.tasks.kestrel.core.rl.episode_metrics import MetricTable
    from manipulation.tasks.kestrel.task import metrics

    logger = _stage_logger(tmp_path, TARGETS, 4)
    logger.report_metrics = metrics.console_metrics
    table = MetricTable(rows=np.asarray([f"{TARGETS[0]}/0/pool"]), heads=("ContinuationPool",) * 2,
                        tails=("episodes", "pos"), values=np.array([[2.0, 0.5]]), rules=("sum", "mean"),
                        weights=np.array([[2.0]]))
    writer = logger.writer_process_logger(logger.writer_state(), logger.writer.writer)
    payload = {"means": {}, "curriculum": None, "buffers": {}, "dropped_updates": 0,
               "kwargs": {"it": 1, "total_it": 100, "loss_dict": {"ContinuationPool/updated": 1.0,
                                                             "ContinuationPool/groups": table}}}
    for update in (1, 2, 3, 4):
        payload["kwargs"]["it"] = update
        writer.write_dropped_report(payload)
    writer.finish()
    prefix = f"ContinuationPool/{TARGETS[0]}/0/pool/"
    assert read_target_metrics(tmp_path) == {
        head + prefix + name: {4: value} for head in ("", "Loss/") for name, value in (("episodes", 8.0), ("pos", 0.5))}
    assert _event_rows(tmp_path)[0] == []

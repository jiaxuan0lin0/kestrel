import math

import pytest
import torch

from manipulation.tasks.kestrel.core.rl.episode_metrics import TargetEpisodeMetrics, metric_totals, write_scalar_metrics
from tests.kestrel.metric_tables import table_pairs
from tests.kestrel.fakes import InlineLogWriter


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_batched_target_statistics_match_per_reset_means(device):
    # Large int64 identities must not be rounded through floating-point labels.
    ids = (20091970, 86255, 95239)
    accumulator = TargetEpisodeMetrics(ids, device)
    expected = {}
    for labels, rows in [
        ([20091970, 86255, 86255, -1], [[1., 4.], [0., 8.], [2., 2.], [99., 99.]]),
        ([86255, 20091970, 20091970], [[7., 9.], [2., 6.], [4., 4.]]),
    ]:
        labels = torch.tensor(labels, device=device)
        rows = torch.tensor(rows, device=device)
        with torch.inference_mode():
            accumulator.add(labels, {"a": rows[:, 0], "b": rows[:, 1]})
        for label in labels.cpu().unique().tolist():
            if label < 0:
                continue
            means = rows[labels == label].double().mean(0).cpu().tolist()
            for name, value in zip(("a", "b"), means):
                total = expected.setdefault(f"Metrics/target/{label}/{name}", [0., 0])
                total[0] += value
                total[1] += 1
    assert table_pairs(accumulator.drain()) == expected
    assert table_pairs(accumulator.drain()) == {}


def test_the_drain_reports_each_targets_solver_faults_over_its_ending_episodes():
    """The solver-faulted episodes, which every other statistic leaves out, per target over its ending episodes, the
    share of the targets with one and the episode rate; nothing before an episode ends."""
    accumulator = TargetEpisodeMetrics((7, 9, 11), "cpu")
    assert accumulator.drain() == {}
    accumulator.count_ended(torch.tensor([7, 7, 9, -1, 7]), torch.tensor([True, False, False, True, False]))
    accumulator.count_ended(torch.tensor([9]), torch.tensor([True]))
    drained = accumulator.drain()
    assert table_pairs({"faults": drained.pop("Metrics/target_solver_fault")}) == {
        "Metrics/target_solver_fault/7/episode_rate": [1.0, 3.0],
        "Metrics/target_solver_fault/9/episode_rate": [1.0, 2.0]}
    assert drained == {"Metrics/solver/fault_target_share": [2.0, 2.0],
                       "Metrics/solver/fault_episode_rate": [2.0, 5.0]}
    assert accumulator.drain() == {}


def test_mixed_metric_totals_preserve_counts_missing_keys_and_host_scalars():
    assert metric_totals([
        {"a": 2., "b": torch.tensor([1., 3.]), "empty": torch.empty(0)},
        {"a": torch.tensor(4.), "c": [7., 9.]},
    ]) == {"a": [6., 2], "b": [4., 2], "empty": [0., 0], "c": [16., 2]}


def test_batched_tensorboard_events_keep_tags_values_and_iterations(tmp_path):
    from types import SimpleNamespace
    from torch.utils.tensorboard import SummaryWriter
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    with SummaryWriter(str(tmp_path)) as writer:
        logger = SimpleNamespace(writer=writer, logger_type="tensorboard")
        write_scalar_metrics(logger, {"reward": 1.25, "Metrics/target/20091970/a": .5}, 17)
    events = EventAccumulator(str(tmp_path)).Reload()
    for name, expected in {"Episode/reward": 1.25, "Metrics/target/20091970/a": .5}.items():
        entry, = events.Scalars(name)
        assert entry.step == 17 and entry.value == expected


def _event_values(directory):
    """Every (tag, step, float32 bits of the value) in file order, and the number of events carrying values."""
    import struct
    from pathlib import Path
    from tensorboard.compat.proto import event_pb2
    rows, events = [], 0
    for path in sorted(Path(directory).glob("events.out.tfevents.*")):
        data = path.read_bytes()
        offset = 0
        while offset < len(data):
            (length,) = struct.unpack("<Q", data[offset:offset + 8])
            event = event_pb2.Event.FromString(data[offset + 12:offset + 12 + length])
            offset += 16 + length
            events += bool(event.summary.value)
            rows.extend((value.tag, event.step, struct.pack("<f", value.simple_value)) for value in event.summary.value)
    return rows, events


def _upstream_logger(directory, *, task_writer=False):
    from torch.utils.tensorboard import SummaryWriter
    from manipulation.tasks.kestrel.core.rl.task_logger import TaskLogger
    logger = TaskLogger(log_dir=None, cfg={"algorithm": {"rnd_cfg": None}, "num_steps_per_env": 3}, env_cfg={},
                        num_envs=4, is_distributed=False, gpu_world_size=1, gpu_global_rank=0, device="cpu")
    logger.writer = SummaryWriter(str(directory), flush_secs=10)
    if task_writer:
        # TaskLogger.log hands its reports to the writer (in process here).
        logger.writer = InlineLogWriter(logger, logger.writer)
    logger.logger_type = "tensorboard"
    return logger


def _loss_dict(iteration):
    values = {f"continuation_pool_outcome/{target}/pool/metric_{k}": 0.001 * (k + 1) * (iteration + 1) + target
              for target in (111, 213) for k in range(40)}
    values.update({"value": 0.1 + iteration, "count": 7 + iteration, "nan": math.nan, "inf": -math.inf,
                   "negative_zero": -0.0, "tiny": 1e-45, "large": 3.4e38 * 10, "tensor": torch.tensor(0.3 + iteration),
                   "double_tensor": torch.tensor(1 / 3, dtype=torch.float64)})
    if torch.cuda.is_available():
        values["cuda_tensor"] = torch.tensor(2.5 + iteration, device="cuda")
    return values


def test_one_event_per_step_logs_the_upstream_tag_step_value_sequence(tmp_path):
    from contextlib import redirect_stdout
    import io
    from rsl_rl.utils.logger import Logger
    from manipulation.tasks.kestrel.core.rl.episode_metrics import one_event_per_step
    reference, batched = _upstream_logger(tmp_path / "reference"), _upstream_logger(tmp_path / "batched")
    for iteration in range(3):
        for logger in (reference, batched):
            logger.rewbuffer.extend([1.5 * iteration, 2.0])
            logger.lenbuffer.extend([10.0, 11.0 + iteration])
            kwargs = dict(it=iteration, start_it=0, total_it=3, collect_time=7.25, learn_time=1.5,
                          loss_dict=_loss_dict(iteration), learning_rate=1e-4, action_std=torch.tensor([0.35, 0.2]),
                          rnd_weight=None, print_minimal=True)
            with redirect_stdout(io.StringIO()):
                if logger is reference:
                    Logger.log(logger, **kwargs)
                else:
                    with one_event_per_step(logger):
                        Logger.log(logger, **kwargs)
            assert logger.writer is not None and hasattr(logger.writer, "file_writer")
    for logger in (reference, batched):
        logger.writer.close()
    expected, expected_events = _event_values(tmp_path / "reference")
    values, events = _event_values(tmp_path / "batched")
    # Train/mean_reward/time is written at step int(total time), every other value at the iteration.
    assert values == expected and len(expected) == expected_events
    assert events == 2 * 3
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    a = EventAccumulator(str(tmp_path / "reference"), size_guidance={"scalars": 0}).Reload()
    b = EventAccumulator(str(tmp_path / "batched"), size_guidance={"scalars": 0}).Reload()
    assert a.Tags()["scalars"] == b.Tags()["scalars"]
    for tag in a.Tags()["scalars"]:
        assert [(s.step, struct_bits(s.value)) for s in a.Scalars(tag)] == \
               [(s.step, struct_bits(s.value)) for s in b.Scalars(tag)], tag


def struct_bits(value):
    import struct
    return struct.pack("<f", value)


def test_one_event_per_step_passes_writer_doubles_through():
    from types import SimpleNamespace
    from manipulation.tasks.kestrel.core.rl.episode_metrics import one_event_per_step
    calls = []
    writer = SimpleNamespace(add_scalar=lambda *args: calls.append(args))
    logger = SimpleNamespace(writer=writer, logger_type="tensorboard")
    with one_event_per_step(logger):
        assert logger.writer is writer
        logger.writer.add_scalar("Loss/value", 1.0, 3)
    assert calls == [("Loss/value", 1.0, 3)]


def test_the_stage_console_writes_the_loss_scalars_of_an_update_as_one_event(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from manipulation.tasks.kestrel.task import metrics
    directories = {"reference": tmp_path / "reference", "batched": tmp_path / "batched"}
    for name, directory in directories.items():
        if name == "reference":
            # The per-value upstream writes (the reference): no batching around Logger.log.
            monkeypatch.setattr(metrics, "one_event_per_step", lambda logger: nullcontext())
        else:
            monkeypatch.undo()
        logger = _upstream_logger(directory, task_writer=True)
        logger.console = metrics.log_console
        logger.target_ids = (111,)
        for iteration in range(2):
            logger.process_env_step(torch.tensor([2.0, 4.0, 1.0, 0.0]), torch.tensor([True, True, False, True]),
                                    {"log": {"Metrics/target/111/position_error_m": 0.1 + iteration,
                                             "Metrics/target/111/success_rate": 0.5}})
            logger.log(it=iteration, start_it=0, total_it=2, collect_time=5.5, learn_time=1.25,
                       loss_dict=_loss_dict(iteration), learning_rate=1e-4, action_std=torch.tensor([0.35]),
                       rnd_weight=None)
        logger.writer.close()
    expected, expected_events = _event_values(directories["reference"])
    values, events = _event_values(directories["batched"])
    assert values == expected
    loss_tags = sum(1 for tag, step, _ in expected if tag.startswith("Loss/") and step == 0)
    assert loss_tags > 80 and expected_events > 2 * loss_tags
    # Per update: the stage's metrics event, the loss / policy / performance / train event, the time-axis event and the
    # writer's count of dropped reports; once, the custom-scalar layout.
    assert events == 2 * 4 + 1

from contextlib import redirect_stdout
import io

import pytest
import torch
from rsl_rl.utils.logger import Logger

from manipulation.tasks.kestrel.core.rl.episode_metrics import TargetEpisodeMetrics
from manipulation.tasks.kestrel.core.rl.task_logger import TaskLogger
from tests.kestrel.fakes import InlineLogWriter
from tests.kestrel.metric_tables import table_pairs


class Writer:
    def __init__(self):
        self.values = {}

    def add_scalar(self, name, value, iteration):
        self.values[iteration, name] = float(value)


def make_logger(cls=TaskLogger, *, intrinsic=False):
    logger = cls(log_dir=None, cfg={"algorithm": {"rnd_cfg": {"enabled": True} if intrinsic else None},
                                   "num_steps_per_env": 3}, env_cfg={}, num_envs=128,
                 is_distributed=False, gpu_world_size=1, gpu_global_rank=0, device="cpu")
    # The upstream reference writes synchronously; TaskLogger hands its reports to the writer (in process here).
    logger.writer = Writer() if cls is Logger else InlineLogWriter(logger, Writer())
    logger.logger_type = "tensorboard"
    return logger


def log(logger, iteration=0):
    logger.log(it=iteration, start_it=0, total_it=2, collect_time=.2, learn_time=.3,
               loss_dict={"value": .25}, learning_rate=.001, action_std=torch.tensor([.35]),
               rnd_weight=.5, print_minimal=False)


@pytest.mark.parametrize("intrinsic", [False, True])
def test_deferred_history_and_episode_values_match_upstream_across_rollouts(intrinsic):
    reference, batched = make_logger(Logger, intrinsic=intrinsic), make_logger(intrinsic=intrinsic)
    for iteration in range(2):
        for step in range(3):
            rewards = torch.arange(128).float() / 128 + step
            dones = torch.arange(128) % (step + 1) == 0
            bonus = rewards / 2 if intrinsic else None
            for logger in (reference, batched):
                logger.process_env_step(rewards, dones, {"log": {
                    "success": torch.tensor([.2, .7]), "Metrics/target/20091970/error": float(step)}}, bonus)
        for logger in (reference, batched):
            with redirect_stdout(io.StringIO()):
                log(logger, iteration)
        # The writer's count of dropped reports is TaskLogger's own (0: the in-process writer writes every report).
        dropped = {key: batched.writer.values.pop(key) for key in list(batched.writer.values)
                   if key[1] == "Perf/log_writer_dropped_updates"}
        assert dropped == {(iteration, "Perf/log_writer_dropped_updates"): 0.0}
        assert batched.writer.values == pytest.approx(reference.writer.values)
        for name in ("rewbuffer", "lenbuffer", *(["erewbuffer", "irewbuffer"] if intrinsic else [])):
            assert list(getattr(batched, name)) == list(getattr(reference, name))
        assert not batched.ep_extras and not batched._pending_episode_history


def test_target_and_sampling_tables_flush_once_and_host_scalars_stay_on_host(monkeypatch):
    logger = make_logger()
    accumulator = logger.target_metric_accumulator = TargetEpisodeMetrics((20091970,), "cpu")
    accumulator.add(torch.tensor([20091970, 20091970]), {"success_rate": torch.tensor([1., 0.])})
    logger.sampling_metrics_provider = lambda: {"TargetSampling/20091970/probability": [1., 1]}
    logger.ep_extras = [{"host_scalar": 3.}]
    original_tensor = torch.tensor

    def no_metric_upload(*args, **kwargs):
        assert "device" not in kwargs, "Logging must not upload reduced host scalars"
        return original_tensor(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", no_metric_upload)
    output = io.StringIO()
    with redirect_stdout(output):
        log(logger)
    assert logger.writer.values[0, "Metrics/target/20091970/success_rate"] == .5
    assert logger.writer.values[0, "TargetSampling/20091970/probability"] == 1.
    assert logger.writer.values[0, "Episode/host_scalar"] == 3.
    assert "Mean episode host_scalar:" in output.getvalue()
    assert table_pairs(accumulator.drain()) == {}


def test_disabled_writer_does_not_retain_diagnostic_tensors():
    logger = make_logger()
    logger.writer = None
    accumulator = logger.target_metric_accumulator = TargetEpisodeMetrics((17,), "cpu")
    with torch.inference_mode():
        accumulator.add(torch.tensor([17]), {"success_rate": torch.ones(1)})
    logger.ep_extras = [{"value": torch.ones(1)}]
    log(logger)
    assert not logger.ep_extras
    assert table_pairs(accumulator.drain()) == {}

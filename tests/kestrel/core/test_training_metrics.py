import pytest
import torch

from manipulation.tasks.kestrel.core.rl.task_logger import TaskLogger
from tests.kestrel.fakes import inline_writer


class _Writer:
    def __init__(self):
        self.values = {}
        self.layouts = []

    def add_scalar(self, name, value, iteration):
        self.values[iteration, name] = float(value)

    def add_custom_scalars(self, layout):
        self.layouts.append(layout)


def test_contact_logger_keeps_original_metric_names_and_units():
    logger = TaskLogger(
        log_dir=None, cfg={'algorithm': {'rnd_cfg': None}, 'num_steps_per_env': 2},
        env_cfg={}, num_envs=1, is_distributed=False, gpu_world_size=1,
        gpu_global_rank=0, device='cpu',
    )
    # The presentation the runner sets for a Contact run (no place search).
    logger.console = None
    writer = inline_writer(logger, _Writer())
    logger.logger_type = 'tensorboard'
    logger.ep_extras = [{'Metrics/target/4/position_error_m': .16}]
    logger.log(
        it=0, start_it=0, total_it=1, collect_time=.2, learn_time=.3,
        loss_dict={}, learning_rate=.001, action_std=torch.tensor([.35]),
        rnd_weight=None, print_minimal=True,
    )
    assert writer.values[0, 'Metrics/target/4/position_error_m'] == pytest.approx(.16)
    assert not any(name.startswith('Targets/') for _, name in writer.values)


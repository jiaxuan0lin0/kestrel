"""The run's discount (user 12-16: 0.998 at 60 Hz; 0.99 12-15 to 12-16, 0.998 from 11-17). Until 11-27 M11's auxiliary potentials (H, the
reference-contact recall and K / N) settled gamma Phi' - Phi on their own ledgers, policy-neutral only at PPO's gamma;
the best-so-far shaping (best_progress.py) replaced them and takes no discount. What stays: PPO's gamma and the task
state's discount are the one constant (contract.py refuses anything else). No simulator."""
from __future__ import annotations

from manipulation.tasks.kestrel.core.constants import DISCOUNT


def test_ppos_gamma_and_the_task_states_discount_are_the_one_constant():
    import inspect

    from manipulation.tasks.kestrel.task import contract
    from manipulation.tasks.kestrel.task.env_cfg import KestrelEnvCfg
    from manipulation.tasks.kestrel.task.runner_cfg import KestrelRunnerCfg

    assert DISCOUNT == 0.998
    train_cfg = KestrelRunnerCfg().to_dict()
    env_cfg = KestrelEnvCfg()
    assert train_cfg["algorithm"]["gamma"] == DISCOUNT == env_cfg.actions.task_state.potential_discount
    assert "state.potential_discount != DISCOUNT" in inspect.getsource(contract.validate_kestrel_training_configuration)

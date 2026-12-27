from __future__ import annotations

import numpy as np

TASK = "Isaac-Kestrel-FR3-H22-v0"


def test_the_task_cfg_passes_hydra_and_keeps_the_pair_friction_table() -> None:
    """train.py's Hydra path: any argument Hydra keeps (here a ``hydra.*`` one) makes register_task convert the whole
    env cfg into an OmegaConf config, so the cfg must be serialisable (no tuple dict keys), and the composed values
    applied back leave the solver's pair-friction table unchanged."""
    from hydra.core.config_store import ConfigStore
    from isaaclab_tasks.utils.hydra import _apply_resolved_config, register_task

    from manipulation.tasks.kestrel.registry import register_gym_tasks

    register_gym_tasks()
    env_cfg, agent_cfg, hydra_args = register_task(TASK, "rsl_rl_cfg_entry_point", overrides=["hydra.verbose=false"])
    assert hydra_args == ["hydra.verbose=false"]
    pair = env_cfg.sim.physics.solver_cfg.pair_friction
    table = pair.table()
    assert np.isclose(table[4, 5], 0.35) and np.isclose(table[5, 4], 0.35)  # object-table entry
    node = ConfigStore.instance().load(f"{TASK}.yaml").node
    env_cfg, _ = _apply_resolved_config(env_cfg, agent_cfg, node)
    np.testing.assert_array_equal(env_cfg.sim.physics.solver_cfg.pair_friction.table(), table)

"""The task's identity and its explicit, idempotent Gym registration (nothing here imports the simulator)."""
from __future__ import annotations

TASK_ID = "Isaac-Kestrel-FR3-H22-v0"
ENV_ENTRY_POINT = "manipulation.tasks.kestrel.core.env:KestrelEnv"
_TASK_PACKAGE = "manipulation.tasks.kestrel.task"
ENV_CFG_ENTRY_POINT = f"{_TASK_PACKAGE}.env_cfg:KestrelEnvCfg"
RUNNER_CFG_ENTRY_POINT = f"{_TASK_PACKAGE}.runner_cfg:KestrelRunnerCfg"
RUNNER_ENTRY_POINT = f"{_TASK_PACKAGE}.runner:KestrelRunner"


def register_gym_tasks() -> tuple[str, ...]:
    import gymnasium as gym

    kwargs = {"env_cfg_entry_point": ENV_CFG_ENTRY_POINT, "rsl_rl_cfg_entry_point": RUNNER_CFG_ENTRY_POINT}
    registered = gym.registry.get(TASK_ID)
    if registered is None:
        gym.register(id=TASK_ID, entry_point=ENV_ENTRY_POINT, disable_env_checker=True, kwargs=kwargs)
    elif (registered.entry_point != ENV_ENTRY_POINT or registered.disable_env_checker is not True
          or registered.kwargs != kwargs):
        raise ValueError(f"Conflicting registration for {TASK_ID}: {registered.entry_point!r} versus "
                         f"{ENV_ENTRY_POINT!r}; kwargs={registered.kwargs!r} versus {kwargs!r}")
    return (TASK_ID,)


__all__ = ["ENV_CFG_ENTRY_POINT", "ENV_ENTRY_POINT", "RUNNER_CFG_ENTRY_POINT", "RUNNER_ENTRY_POINT", "TASK_ID",
           "register_gym_tasks"]

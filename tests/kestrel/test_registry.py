"""Explicit task registration and the Isaac Lab callback contract."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
TASKS = ("Isaac-Kestrel-FR3-H22-v0",)


def test_package_task_and_registry_imports_do_not_register_tasks():
    code = '''
import importlib, json, sys
import gymnasium as gym
before = set(gym.registry)
package = 'manipulation.tasks.kestrel'
for name in ('', '.task', '.registry'):
    importlib.import_module(package + name)
assert set(gym.registry) == before
assert not any(name.startswith(package + '.core.env') for name in sys.modules)
print(json.dumps(sorted(set(gym.registry) - before)))
'''
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                            check=True, text=True, capture_output=True)
    assert json.loads(result.stdout.strip()) == []


def test_registration_is_idempotent_and_matches_the_entry_points(monkeypatch):
    import gymnasium as gym
    from manipulation.tasks.kestrel.registry import (ENV_CFG_ENTRY_POINT, ENV_ENTRY_POINT,
                                                      RUNNER_CFG_ENTRY_POINT, register_gym_tasks)

    for task in TASKS:
        monkeypatch.delitem(gym.registry, task, raising=False)
    assert register_gym_tasks() == TASKS
    specs = {task: gym.registry[task] for task in TASKS}
    assert register_gym_tasks() == TASKS
    assert all(gym.registry[task] is specs[task] for task in TASKS)
    actual = specs[TASKS[0]]
    assert actual.entry_point == ENV_ENTRY_POINT
    assert actual.disable_env_checker is True
    assert actual.kwargs == {"env_cfg_entry_point": ENV_CFG_ENTRY_POINT, "rsl_rl_cfg_entry_point": RUNNER_CFG_ENTRY_POINT}


def test_registration_refuses_a_conflicting_task(monkeypatch):
    import gymnasium as gym
    from gymnasium.envs.registration import EnvSpec
    from manipulation.tasks.kestrel.registry import register_gym_tasks

    monkeypatch.setitem(gym.registry, TASKS[0], EnvSpec(TASKS[0], entry_point="different:Environment"))
    with pytest.raises(ValueError, match="Conflicting registration"):
        register_gym_tasks()


def test_the_entry_points_name_the_task_classes():
    from importlib import import_module
    from manipulation.tasks.kestrel import registry

    for entry_point, name in ((registry.ENV_CFG_ENTRY_POINT, "KestrelEnvCfg"),
                              (registry.RUNNER_CFG_ENTRY_POINT, "KestrelRunnerCfg"),
                              (registry.RUNNER_ENTRY_POINT, "KestrelRunner")):
        module, attribute = entry_point.split(":")
        assert attribute == name and isinstance(getattr(import_module(module), attribute), type)


def test_isaaclab_callback_registers_the_same_tasks_and_preserves_arguments(monkeypatch):
    from manipulation.tasks import register_tasks, register_tasks_for_isaaclab

    arguments = ["train.py", "--task", TASKS[0], "agent.save_interval=3"]
    monkeypatch.setattr(sys, "argv", arguments)
    assert register_tasks() == list(TASKS)
    assert register_tasks_for_isaaclab() == arguments[1:]
    assert sys.argv is arguments

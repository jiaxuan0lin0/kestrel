from __future__ import annotations


import gymnasium as gym

from manipulation.tasks.kestrel import registry

ENTRY_POINT = 'manipulation.tasks.kestrel.core.env:KestrelEnv'

def test_every_registration_builds_the_kestrel_environment():
    ids = registry.register_gym_tasks()
    assert ids == (registry.TASK_ID,)
    assert {gym.registry[name].entry_point for name in ids} == {ENTRY_POINT}

"""A resume may seed the balanced failure settlement's schedule (initial_g / initial_cost_rate) without failing the
Kestrel reward check; every other reward parameter still has to match the recipe (user 11-06 base2 continuation)."""
from types import SimpleNamespace

import pytest

from manipulation.tasks.kestrel.task.contract import validate_reward_configuration
from manipulation.tasks.kestrel.task.mdp.rewards import KestrelRewardsCfg


def _env(rewards):
    return SimpleNamespace(cfg=SimpleNamespace(rewards=rewards))


def test_the_recipe_passes_and_schedule_seeds_may_differ():
    rewards = KestrelRewardsCfg()
    validate_reward_configuration(_env(rewards))
    rewards.balanced_failure_tail.params = {**rewards.balanced_failure_tail.params, "initial_g": 1.0,
                                            "initial_cost_rate": 1.083}
    validate_reward_configuration(_env(rewards))


def test_other_settlement_parameters_must_match():
    rewards = KestrelRewardsCfg()
    rewards.balanced_failure_tail.params = {**rewards.balanced_failure_tail.params, "update_steps": 32}
    with pytest.raises(ValueError, match="balanced_failure_tail"):
        validate_reward_configuration(_env(rewards))

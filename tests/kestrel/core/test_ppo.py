
from __future__ import annotations

import copy

import pytest
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from manipulation.tasks.kestrel.core.checkpoint.schema import IncompatibleCheckpoint
from manipulation.tasks.kestrel.core.rl.ppo import KestrelPPO
from tests.kestrel.core.test_value_normalization import install_harness_value_normalization
from tests.kestrel.fakes import StdMLPModel


def _make(algorithm_type=KestrelPPO, num_envs=7, **kwargs):
    torch.manual_seed(17)
    obs = TensorDict({"policy": torch.randn(num_envs, 4)}, [num_envs])
    groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = StdMLPModel(
        obs, groups, "actor", 3, hidden_dims=[8],
        distribution_cfg={
            "class_name": "rsl_rl.modules:GaussianDistribution",
            "init_std": 0.35,
            "std_type": "log",
        },
    )
    critic = MLPModel(obs, groups, "critic", 1, hidden_dims=[8])
    storage = RolloutStorage("rl", num_envs, 4, obs, [3], "cpu")
    # The task's PPO never clips the value loss (its loss is in normalized units); upstream's default would.
    algorithm = algorithm_type(
        actor, critic, storage, num_learning_epochs=2, num_mini_batches=2,
        learning_rate=3e-4, desired_kl=0.02, use_clipped_value_loss=False, **kwargs,
    )
    return algorithm, obs


def _with_the_task_groups(upstream):
    """Upstream PPO with the task's optimizer rule: the mean network, the critic and the std vector in three groups,
    the critic and the std held at 3e-4 before each step (upstream's schedule writes its rate into every group)."""
    std = list(upstream.actor.exploration_std_parameters())
    mean = [p for p in upstream.actor.parameters() if all(p is not q for q in std)]
    upstream.optimizer = torch.optim.Adam([{"params": mean}, {"params": list(upstream.critic.parameters())},
                                           {"params": std}], lr=3e-4)

    def hold(optimizer, args, kwargs):
        for group in optimizer.param_groups[1:]:
            group["lr"] = 3e-4

    upstream.optimizer.register_step_pre_hook(hold)
    return upstream


def _collect(algorithm, obs):
    torch.manual_seed(31)
    with torch.inference_mode():
        for _ in range(4):
            action = algorithm.act(obs)
            rewards = -(action - 0.2).square().sum(-1)
            algorithm.process_env_step(
                obs, rewards, torch.zeros(obs.batch_size[0], dtype=torch.bool), {}
            )
        algorithm.compute_returns(obs)






@pytest.mark.parametrize("num_envs", [1, 7])
def test_logging_preserves_upstream_actor_update_lr_and_rng(num_envs):
    expected, obs = _make(PPO, num_envs)
    _with_the_task_groups(expected)
    # The validated harness's rl_games value normalization on upstream's PPO (test_value_normalization.py).
    install_harness_value_normalization(expected)
    actual, actual_obs = _make(KestrelPPO, num_envs)
    _collect(expected, obs)
    _collect(actual, actual_obs)
    torch.manual_seed(43)
    expected_losses = expected.update()
    expected_rng = torch.get_rng_state()
    torch.manual_seed(43)
    actual_losses = actual.update()
    assert torch.equal(torch.get_rng_state(), expected_rng)
    # Upstream's update under the same optimizer rule and value normalization: the loss terms, the schedule and both
    # networks' steps.
    for key in ("surrogate", "entropy", "value"):
        assert actual_losses[key] == expected_losses[key]
    assert actual.learning_rate == expected.learning_rate != 3e-4
    for name in ("actor", "critic"):
        for key, value in getattr(expected, name).state_dict().items():
            torch.testing.assert_close(getattr(actual, name).state_dict()[key], value, rtol=0, atol=0)
    assert actual_losses["desired_kl"] == 0.02
    assert actual_losses["kl_max"] >= actual_losses["kl"] >= 0.0
    assert actual_losses["critic_learning_rate"] == actual_losses["std_learning_rate"] == 3e-4
    assert "get_kl_divergence" not in vars(actual.actor)


def test_fixed_schedule_matches_upstream_exactly():
    expected, obs = _make(PPO, schedule="fixed")
    install_harness_value_normalization(expected)
    actual, actual_obs = _make(schedule="fixed")
    _collect(expected, obs)
    _collect(actual, actual_obs)
    torch.manual_seed(43)
    expected_losses = expected.update()
    torch.manual_seed(43)
    actual_losses = actual.update()
    for key, value in expected_losses.items():
        assert actual_losses[key] == value
    for name in ("actor", "critic"):
        for key, value in getattr(expected, name).state_dict().items():
            torch.testing.assert_close(getattr(actual, name).state_dict()[key], value, rtol=0, atol=0)


def test_optimizer_has_one_named_group_per_role():
    algorithm, _ = _make()
    actor, critic, std = algorithm.optimizer.param_groups
    assert (actor["name"], critic["name"], std["name"]) == ("actor", "critic", "std")
    (log_std,) = std["params"]
    assert log_std is algorithm.actor.distribution.log_std_param
    assert [id(p) for p in actor["params"]] == [id(p) for p in algorithm.actor.parameters() if p is not log_std]
    assert [id(p) for p in critic["params"]] == [id(p) for p in algorithm.critic.parameters()]
    assert actor["lr"] == critic["lr"] == std["lr"] == algorithm.critic_learning_rate == algorithm.std_learning_rate
    assert algorithm.std_learning_rate == 3e-4


def test_adaptive_schedule_moves_only_the_actor_step():
    adaptive, obs = _make()
    fixed, fixed_obs = _make(schedule="fixed")
    _collect(adaptive, obs)
    _collect(fixed, fixed_obs)
    torch.manual_seed(43)
    adaptive.update()
    torch.manual_seed(43)
    fixed.update()
    assert adaptive.learning_rate != 3e-4  # the schedule acted on this update
    assert adaptive.optimizer.param_groups[0]["lr"] == adaptive.learning_rate
    assert adaptive.optimizer.param_groups[1]["lr"] == adaptive.optimizer.param_groups[2]["lr"] == 3e-4
    # Gradients are clipped per network, so every critic step matches the fixed schedule's only if it used 3e-4.
    for key, value in fixed.critic.state_dict().items():
        torch.testing.assert_close(adaptive.critic.state_dict()[key], value, rtol=0, atol=0)
    assert any(not torch.equal(p, q) for p, q in zip(adaptive.actor.parameters(), fixed.actor.parameters()))


@pytest.mark.parametrize("load_cfg", [None, {"optimizer": True, "iteration": False}])
def test_checkpoint_round_trip_restores_the_actor_rate_and_keeps_the_configured_critic_rate(load_cfg):
    original, obs = _make()
    _collect(original, obs)
    original.update()
    original.desired_kl = 0.01
    original.learning_rate = 2.25e-5
    original.optimizer.param_groups[0]["lr"] = 2.25e-5
    saved = copy.deepcopy(original.save())
    assert [g["name"] for g in saved["optimizer_state_dict"]["param_groups"]] == ["actor", "critic", "std"]
    for group in saved["optimizer_state_dict"]["param_groups"][1:]:
        group["lr"] = 7e-4  # saved under another configuration
    resumed, _ = _make()
    resumed.load(saved, load_cfg, strict=True)
    assert resumed.learning_rate == resumed.optimizer.param_groups[0]["lr"] == 2.25e-5
    assert resumed.optimizer.param_groups[1]["lr"] == resumed.optimizer.param_groups[2]["lr"] == 3e-4
    assert resumed.desired_kl == 0.02
    assert len(resumed.optimizer.state) == len(original.optimizer.state) > 0


def test_logs_exact_minibatch_scheduler_statistics_and_resets_each_update(monkeypatch):
    algorithm, _ = _make()
    samples = [torch.tensor([0.0, 0.0]), torch.tensor([0.002, 0.006]),
               torch.tensor([0.02, 0.02]), torch.tensor([0.04, 0.06])]
    # An existing per-instance method must also survive the scoped observer.
    kl_values = iter(samples)
    original = lambda *args: next(kl_values)
    algorithm.actor.get_kl_divergence = original

    def update(self):
        for _ in samples:
            self.actor.get_kl_divergence(None, None)
        return {"value": 1.0}

    monkeypatch.setattr(PPO, "update", update)
    for _ in range(2):
        kl_values = iter(samples)
        losses = algorithm.update()
        assert losses["kl"] == pytest.approx(0.0185)
        assert losses["kl_max"] == pytest.approx(0.05)
        assert losses["kl_high_fraction"] == 0.25
        assert losses["kl_low_fraction"] == 0.25  # zero does not raise LR
        assert algorithm.actor.get_kl_divergence is original


@pytest.mark.parametrize("instance_override", [False, True])
def test_exception_restores_actor_method(monkeypatch, instance_override):
    algorithm, _ = _make()
    if instance_override:
        algorithm.actor.get_kl_divergence = lambda *args: None
    original = algorithm.actor.get_kl_divergence

    def fail(self):
        raise RuntimeError("test update failure")

    monkeypatch.setattr(PPO, "update", fail)
    with pytest.raises(RuntimeError, match="test update failure"):
        algorithm.update()
    assert algorithm.actor.get_kl_divergence == original
    assert ("get_kl_divergence" in vars(algorithm.actor)) == instance_override


def test_fixed_schedule_does_not_report_unmeasured_kl():
    algorithm, obs = _make(schedule="fixed")
    _collect(algorithm, obs)
    assert "kl" not in algorithm.update()


@pytest.mark.parametrize("load_cfg", [None, {"optimizer": True, "iteration": False}])
def test_shared_group_checkpoint_is_incompatible_before_any_state_is_installed(load_cfg):
    original, obs = _make(PPO)
    _collect(original, obs)
    original.update()
    resumed, _ = _make()
    before = copy.deepcopy(resumed.actor.state_dict())
    with pytest.raises(IncompatibleCheckpoint, match="checkpoint-schema-v1"):
        resumed.load(copy.deepcopy(original.save()), load_cfg, strict=True)
    for key, value in before.items():
        assert torch.equal(resumed.actor.state_dict()[key], value)


def test_weights_only_load_keeps_the_configured_learning_rates():
    original, _ = _make()
    original.optimizer.param_groups[0]["lr"] = 2.25e-5
    resumed, _ = _make()
    resumed.load(original.save(), {"actor": True, "critic": True}, strict=True)
    assert resumed.learning_rate == 3e-4
    assert [group["lr"] for group in resumed.optimizer.param_groups] == [3e-4, 3e-4, 3e-4]


@pytest.mark.parametrize('schedule', ['adaptive', 'fixed'])
def test_only_the_pre_update_hook_runs_once_per_iteration_not_per_minibatch(schedule):
    algorithm, obs = _make(schedule=schedule)
    # The per-step exposure and post-update commit hooks were removed with
    # curriculum rollback; stale instance attributes must never be invoked.
    assert not hasattr(KestrelPPO, 'before_act_callback')
    assert not hasattr(KestrelPPO, 'after_update_callback')
    calls = []
    algorithm.before_act_callback = lambda: calls.append(('act', algorithm.storage.step))
    algorithm.before_update_callback = lambda: calls.append(('prepare', algorithm.storage.step))
    algorithm.after_update_callback = lambda: calls.append(('complete', algorithm.storage.step))
    for iteration in range(2):
        _collect(algorithm, obs)
        algorithm.update()
        assert calls == [('prepare', 4)] * (iteration + 1)


@pytest.mark.parametrize('schedule', ['adaptive', 'fixed'])
def test_grasp_replay_records_each_step_and_merges_after_the_curriculum_hook(schedule):
    algorithm, obs = _make(schedule=schedule)
    calls = []

    class Replay:
        def record_step(self):
            calls.append(('record', algorithm.storage.step))

        def before_update(self):
            calls.append(('merge', algorithm.storage.step))

        def after_update(self):
            calls.append(('metrics', algorithm.storage.step))
            return {'replay_pool_states': 3.}

    algorithm.rollout_observers = (Replay(),)
    algorithm.before_update_callback = lambda: calls.append(('prepare', algorithm.storage.step))
    for _ in range(2):
        calls.clear()
        _collect(algorithm, obs)
        losses = algorithm.update()
        # A fixed schedule returns before the KL summary; the pool metrics still arrive.
        assert calls == [('record', step) for step in range(4)] + [('prepare', 4), ('merge', 4), ('metrics', 0)]
        assert losses['replay_pool_states'] == 3.


def test_failed_update_runs_only_the_pre_update_hook(monkeypatch):
    algorithm, obs = _make()
    calls = []
    algorithm.before_update_callback = lambda: calls.append('prepare')
    _collect(algorithm, obs)
    def fail(self):
        raise RuntimeError('optimizer failure')
    monkeypatch.setattr(PPO, 'update', fail)
    with pytest.raises(RuntimeError, match='optimizer failure'):
        algorithm.update()
    assert calls == ['prepare']
    assert not hasattr(algorithm, 'after_update_callback')


def test_failed_post_update_synchronization_runs_only_the_pre_update_hook(monkeypatch):
    import manipulation.tasks.kestrel.core.rl.ppo as module
    algorithm, _ = _make()
    calls = []
    algorithm.is_multi_gpu = True
    algorithm.before_update_callback = lambda: calls.append('prepare')
    monkeypatch.setattr(PPO, 'update', lambda self: {'value': 1.})
    # A one-rank world without a process group: the value normalization's moment all-reduce is the identity.
    monkeypatch.setattr(torch.distributed, 'all_reduce', lambda tensor, *args, **kwargs: None)
    def fail(*args):
        raise RuntimeError('synchronization failure')
    monkeypatch.setattr(module, 'synchronize_batch_norm_buffers', fail)
    with pytest.raises(RuntimeError, match='synchronization failure'):
        algorithm.update()
    assert calls == ['prepare']
    assert not hasattr(algorithm, 'after_update_callback')


@pytest.mark.parametrize("desired_kl", [0.01, 0.02])
def test_the_cli_override_sets_the_kl_target(monkeypatch, desired_kl):
    import sys
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from manipulation.tasks.kestrel.registry import register_gym_tasks

    register_gym_tasks()
    monkeypatch.setattr(sys, "argv", ["kl-config-check", f"agent.algorithm.desired_kl={desired_kl}"])
    _, cfg = resolve_task_config("Isaac-Kestrel-FR3-H22-v0", "rsl_rl_cfg_entry_point")
    assert cfg.algorithm.desired_kl == desired_kl
    assert cfg.algorithm.learning_rate == 3e-4
    assert cfg.algorithm.schedule == "adaptive"

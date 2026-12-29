"""The learning rate of the actor's LSTM (agent.actor_lstm_learning_rate): fixed, or the epoch-KL rule's as by default."""
from __future__ import annotations

import copy
import math

import pytest
import torch

from manipulation.tasks.kestrel.core.rl import square_decay
from tests.kestrel.core.test_sapg_block_std_vector import _alg, _train

RATE, KAPPA = 3e-4, 0.04


def _fixed_rate_alg(rate=RATE, **settings):
    alg, layout = _alg(epochs=2, mini_batches=2, kl_schedule="epoch_mean", learning_rate=1e-4,
                       **{"epoch_start_learning_rate": 2e-4} | settings)
    alg.configure_lstm_square_decay(actor=KAPPA, critic=0.08)
    alg.configure_actor_lstm_learning_rate(rate)
    return alg, layout


def _step_groups(alg, layout):
    """The groups' (rate, square decay summed so far) at every optimizer step of one update."""
    steps = []
    handle = alg.optimizer.register_step_pre_hook(lambda optimizer, args, kwargs: steps.append(
        {group["name"]: (group["lr"], group.get("pending_shrink")) for group in optimizer.param_groups}))
    losses = _train(alg, layout)["losses"]
    handle.remove()
    return steps, losses


def test_the_actors_lstm_keeps_its_fixed_rate_while_the_kl_moves_the_others_also_after_a_resume(monkeypatch):
    monkeypatch.setattr(square_decay, "SMALLEST_SHRINK", float("inf"))   # the decay is only summed
    alg, layout = _fixed_rate_alg()
    names = {id(parameter): f"{role}{name}" for role, model in (("", alg.actor), ("critic.", alg.critic))
             for name, parameter in model.named_parameters()}
    members = {group["name"]: [names.get(id(parameter)) for parameter in group["params"]]
               for group in alg.optimizer.param_groups}
    assert members["actor_lstm"] == ["lstm.weight_ih_l0", "lstm.weight_hh_l0"]
    vectors = [f"lstm.{name}" for name in ("bias_ih_l0", "bias_hh_l0")]
    assert members["actor_lstm_vectors"] == vectors
    assert not any(name.startswith("lstm.") for name in members["actor"])
    assert members["critic_lstm"] == ["critic.lstm.weight_ih_l0", "critic.lstm.weight_hh_l0"]
    assert {f"critic.{name}" for name in vectors} <= set(members["critic"])
    per_rate = KAPPA * 3.0 * alg.actor.lstm.hidden_size

    def check(steps, losses, alg, before=0):
        for count, step in enumerate(steps, before + 1):
            assert step["actor_lstm"] == (RATE, {per_rate: pytest.approx(count * per_rate * RATE ** 2, rel=1e-5)})
            assert step["actor_lstm_vectors"] == (RATE, None) and step["critic"][1] is None
        assert losses["actor_lstm_learning_rate"] == RATE != losses.get("learning_rate", alg.learning_rate)
        return [step["actor"][0] for step in steps]

    steps, losses = _step_groups(alg, layout)
    rates, done = check(steps, losses, alg), len(steps)
    assert rates[0] == 2e-4 and rates[-1] != rates[0]                      # the KL rule moved the other layers' rate
    adaptive = alg.learning_rate
    assert adaptive not in (RATE, 2e-4)
    saved = copy.deepcopy(alg.save())
    resumed, layout = _fixed_rate_alg()
    resumed.load(saved, None, True)
    assert resumed.learning_rate == adaptive
    groups = {group["name"]: group for group in resumed.optimizer.param_groups}
    assert groups["actor"]["lr"] == adaptive and groups["actor_lstm"]["lr"] == groups["actor_lstm_vectors"]["lr"] == RATE
    steps, losses = _step_groups(resumed, layout)
    assert check(steps, losses, resumed, before=done)[0] == adaptive       # the sum is in the checkpoint


def test_by_default_the_actors_lstm_follows_the_kl_rate_up_to_its_bound(monkeypatch):
    """The task's configuration as train.py resolves it."""
    from isaaclab_tasks.utils import resolve_task_config

    from manipulation.tasks.kestrel.registry import TASK_ID, register_gym_tasks

    monkeypatch.setattr(square_decay, "SMALLEST_SHRINK", float("inf"))   # the decay is only summed
    register_gym_tasks()
    _, agent = resolve_task_config(TASK_ID, "rsl_rl_cfg_entry_point", overrides=[])
    names = ("epoch_start_learning_rate", "epoch_min_learning_rate", "epoch_max_learning_rate")
    settings = {name: getattr(agent.algorithm, name) for name in names}
    assert agent.actor_lstm_learning_rate is None and list(settings.values()) == [1e-4, 1e-6, 1e-2]
    alg, layout = _fixed_rate_alg(agent.actor_lstm_learning_rate, epoch_kl_threshold=1e12, **settings)
    steps = [step for _ in range(8) for step in _step_groups(alg, layout)[0]]
    rates = [step["actor"][0] for step in steps]
    assert rates[0] == 1e-4 and rates[-1] == 1e-2 == alg.learning_rate     # the KL rule reached the bound and stayed
    per_rate, total = KAPPA * 3.0 * alg.actor.lstm.hidden_size, 0.0
    for step, rate in zip(steps, rates):
        total -= math.log1p(-per_rate * rate ** 2)
        assert "actor_lstm_vectors" not in step and step["actor_lstm"] == (rate, {per_rate: pytest.approx(total, rel=1e-5)})


def test_the_fixed_rate_moves_the_parameters_by_that_rate_and_excludes_the_rate_ratio():
    alg, _ = _alg(kl_schedule="epoch_mean")
    alg.configure_actor_lstm_learning_rate(RATE)                           # without a decay the matrices get their group too
    for group in alg.optimizer.param_groups:
        group["lr"] = 5e-3                                                 # what the KL schedule writes into every group
    before = {name: value.detach().clone() for name, value in alg.actor.named_parameters()}
    for parameter in alg.actor.parameters():
        parameter.grad = torch.ones_like(parameter)
    alg.optimizer.step()
    for name, value in alg.actor.named_parameters():
        if name.startswith("lstm.") or name == "mlp.0.weight":             # Adam's first step is the rate itself
            step = float((before[name] - value.detach()).abs().max())
            assert step == pytest.approx(RATE if name.startswith("lstm.") else 5e-3, rel=1e-2), name
    alg, _ = _alg(kl_schedule="epoch_mean")
    alg.configure_actor_lstm_learning_rate(None)
    assert alg.OPTIMIZER_GROUPS == ("actor", "critic", "std") and alg.actor_lstm_learning_rate is None
    alg.configure_lstm_norm_cap(100.0)
    alg.configure_lstm_rate_ratio(0.5)
    with pytest.raises(ValueError, match="both set"):
        alg.configure_actor_lstm_learning_rate(RATE)

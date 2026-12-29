"""agent.actor_lstm_square_decay (12-13): the actor's LSTM matrices shrink by kappa * (rate / r0)^2 per optimizer step,
r0 = 1 / sqrt(3 * hidden_size), so the size at which it balances Adam's growth does not move with the rate."""
from __future__ import annotations

import pytest
import torch

from manipulation.tasks.kestrel.core.rl import square_decay
from tests.kestrel.core.test_sapg_block_std_vector import _alg, _train

KAPPA = 0.114


def _matrices(alg):
    return [alg.actor.lstm.weight_ih_l0, alg.actor.lstm.weight_hh_l0]


def test_the_matrices_shrink_by_kappa_times_the_squared_rate_over_the_initialization_scale():
    alg, _ = _alg(kl_schedule="epoch_mean")
    alg.configure_lstm_square_decay(actor=KAPPA, critic=0.0)
    assert alg.OPTIMIZER_GROUPS[-1] == "actor_lstm"
    per_rate = KAPPA * 3.0 * alg.actor.lstm.hidden_size
    others = [p.detach().clone() for p in alg.actor.parameters() if all(p is not m for m in _matrices(alg))]
    for rate in (1e-2, 2e-2):  # twice the rate: four times the shrink; high enough that one step's is applied at once
        for group in alg.optimizer.param_groups:
            group["lr"] = rate
        before = [m.detach().clone() for m in _matrices(alg)]
        for parameter in alg.actor.parameters():
            parameter.grad = torch.zeros_like(parameter)  # Adam's own step is 0: the decay alone acts
        alg.optimizer.step()
        for matrix, old in zip(_matrices(alg), before):
            # float32 entries round the shrink of one entry; the Frobenius norm in float64 resolves it.
            shrink = 1.0 - float(torch.linalg.vector_norm(matrix.double()) / torch.linalg.vector_norm(old.double()))
            assert shrink == pytest.approx(per_rate * rate * rate, rel=1e-2)
            torch.testing.assert_close(matrix, old * (1.0 - per_rate * rate * rate), rtol=1e-6, atol=0)
    kept = [p for p in alg.actor.parameters() if all(p is not m for m in _matrices(alg))]
    for parameter, old in zip(kept, others):
        torch.testing.assert_close(parameter, old, rtol=0, atol=0)


def _record(alg, monkeypatch):
    """Every optimizer step's (rate, torch's weight decay, the shrink so far, which is only summed here) by group."""
    monkeypatch.setattr(square_decay, "SMALLEST_SHRINK", float("inf"))
    steps = []
    alg.optimizer.register_step_pre_hook(lambda optimizer, args, kwargs: steps.append(
        {group["name"]: (group["lr"], group["weight_decay"], group.get("pending_shrink")) for group in optimizer.param_groups}))
    return steps


def test_every_step_of_an_update_decays_at_its_own_rate(monkeypatch):
    alg, layout = _alg(epochs=3, mini_batches=2, kl_schedule="epoch_mean")
    alg.configure_lstm_square_decay(actor=KAPPA, critic=0.0)
    per_rate, steps, total = KAPPA * 3.0 * alg.actor.lstm.hidden_size, _record(alg, monkeypatch), 0.0
    _train(alg, layout)
    assert len(steps) == 6
    for step in steps:
        rate, _, pending = step["actor_lstm"]
        assert rate == step["actor"][0]
        total += per_rate * rate ** 2
        assert pending == {per_rate: pytest.approx(total, rel=1e-5)}
        assert all(value[1] == 0.0 for value in step.values())
    assert alg.lstm_square_decay_contract()["actor_kappa"] == KAPPA


def test_the_critic_takes_the_same_square_decay_at_its_own_rate_and_the_actor_path_is_unchanged(monkeypatch):
    """agent.critic_lstm_square_decay (12-20): the critic's LSTM shrinks by kappa * (rate / r0)^2 at every step with the critic's
    fixed rate and r0 of the critic's LSTM; the actor's group keeps its own decay; the critic's constant-lambda decay is
    refused beside it."""
    critic_kappa = 0.04
    alg, layout = _alg(epochs=3, mini_batches=2, kl_schedule="epoch_mean")
    alg.configure_lstm_square_decay(actor=KAPPA, critic=critic_kappa)
    assert alg.OPTIMIZER_GROUPS[-2:] == ("actor_lstm", "critic_lstm")
    actor_rate = KAPPA * 3.0 * alg.actor.lstm.hidden_size
    critic_rate = critic_kappa * 3.0 * alg.critic.lstm.hidden_size
    steps, actor_total = _record(alg, monkeypatch), 0.0
    _train(alg, layout)
    assert len(steps) == 6
    for count, step in enumerate(steps, 1):
        assert step["critic_lstm"][0] == alg.critic_learning_rate == step["critic"][0]
        critic_total = count * critic_rate * alg.critic_learning_rate ** 2
        assert step["critic_lstm"][2] == {critic_rate: pytest.approx(critic_total, rel=1e-5)}
        assert step["actor_lstm"][0] == step["actor"][0]
        actor_total += actor_rate * step["actor"][0] ** 2
        assert step["actor_lstm"][2] == {actor_rate: pytest.approx(actor_total, rel=1e-5)}
        assert all(value[1] == 0.0 for value in step.values())
    contract = alg.lstm_square_decay_contract()
    assert contract["actor_kappa"] == KAPPA and contract["critic_kappa"] == critic_kappa
    alg, _ = _alg(kl_schedule="epoch_mean")
    alg.configure_lstm_weight_decay(actor=0.0, critic=0.1)
    with pytest.raises(ValueError, match="both set"):
        alg.configure_lstm_square_decay(actor=0.0, critic=critic_kappa)


def test_one_decay_per_group():
    alg, _ = _alg(kl_schedule="epoch_mean")
    alg.configure_lstm_weight_decay(actor=0.15, critic=0.0)
    with pytest.raises(ValueError, match="both set"):
        alg.configure_lstm_square_decay(actor=KAPPA, critic=0.0)
    alg, _ = _alg(kl_schedule="epoch_mean")
    alg.configure_lstm_square_decay(actor=0.0, critic=0.0)
    assert alg.lstm_square_decay_contract() is None and "actor_lstm" not in alg.OPTIMIZER_GROUPS


def test_the_std_group_steps_at_the_actors_rate_when_it_follows():
    alg, layout = _alg(kl_schedule="epoch_mean", std_learning_rate=7e-4)
    alg.configure_std_rate_follows_actor(True)
    seen = []
    alg.optimizer.register_step_pre_hook(lambda optimizer, args, kwargs: seen.append(
        {group["name"]: group["lr"] for group in optimizer.param_groups}))
    losses = _train(alg, layout)["losses"]
    assert seen and all(rates["std"] == rates["actor"] != 7e-4 for rates in seen)
    assert losses["std_learning_rate"] == alg.learning_rate

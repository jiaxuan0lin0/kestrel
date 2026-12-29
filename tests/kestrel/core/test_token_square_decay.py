"""agent.actor_token_square_decay / critic_token_square_decay (user 12-28): every matrix of the entity and surface tokens shrinks by
kappa * (rate / its size at the start)^2 before every optimizer step, and no parameter of a network is left without a decision."""
from __future__ import annotations

import copy

import pytest
import torch

from manipulation.tasks.kestrel.core.rl.model.token_decay import decay_class, token_decay_sizes
from tests.kestrel.task.test_entity_tokens import LARGE, _alg, _each

KAPPA = {"actor": 0.04, "critic": 0.08}


@pytest.fixture(scope="module", params=[{"fusion": True}, LARGE], ids=["base", "large"])
def alg(request):
    alg = _alg(_each(**request.param))
    alg.configure_lstm_square_decay(**KAPPA)
    alg.configure_head_square_decay(**KAPPA)
    alg.configure_attention_square_decay(project=0.04, output_projection=0.0)
    alg.configure_token_square_decay(**KAPPA)
    return alg


def _of(role, model):
    return {name: parameter for name, parameter in model.named_parameters()}


def test_every_parameter_has_a_decision_and_the_decays_in_use_are_those_decisions(alg):
    in_place = {id(getattr(alg, name.partition(".")[0]).get_parameter(name.partition(".")[2]))
                for name in alg.attention_square_decay_tensors}
    grouped = {id(p) for group in alg.optimizer.param_groups if group["name"].endswith("_lstm") or "_head_" in group["name"]
               for p in group["params"]}
    for role, model in (("actor", alg.actor), ("critic", alg.critic)):
        parameters = _of(role, model)
        undecided = [name for name in parameters if decay_class(name) is None]
        assert not undecided, f"{role}: decide in token_decay.py whether these are decayed: {undecided}"
        elsewhere = {name for name in parameters if decay_class(name) == "elsewhere" and not name.startswith("split_head")}
        assert elsewhere == {name for name, p in parameters.items() if id(p) in in_place | grouped}
        assert set(alg.token_square_decay[role]["parameters"]) == {name for name in parameters if decay_class(name) == "token"}
        # 5 of each layer, 2 of the join, 1 of the inputs, 22 of the surface; of the head its input map and 3 of each block.
        assert len(alg.token_square_decay[role]["parameters"]) == 5 * len(model.entity_tokens.layers) + 25
        assert len([name for name in alg.head_square_decay_tensors if name.startswith(role)]) == 7


def test_the_size_at_the_start_is_the_one_that_the_decay_refers_to(alg):
    for model in (alg.actor, alg.critic):
        parameters = dict(model.named_parameters())
        for name, size in token_decay_sizes(model).items():
            weight = parameters[name].detach()
            if weight.numel() < 1000:
                continue                                                # too few numbers for their rms
            if isinstance(size, torch.Tensor):                          # a token's unused columns are 0
                used = (weight != 0).sum((1, 2))
                torch.testing.assert_close((weight.square().sum((1, 2)) / used).sqrt(), size.flatten(), rtol=0.1, atol=0)
            else:
                assert float(weight.square().mean().sqrt()) == pytest.approx(size, rel=0.06), name


def test_each_shrinks_at_its_networks_rate_and_nothing_else_moves(alg):
    alg.critic_learning_rate = 3e-3                                     # high rates: one step's shrink is applied at once
    for group in alg.optimizer.param_groups:
        group["lr"] = 2e-3                                              # the hook sets the critic's fixed groups
    before = {role: {n: p.detach().clone() for n, p in getattr(alg, role).named_parameters()} for role in KAPPA}
    for role in KAPPA:
        for parameter in getattr(alg, role).parameters():
            parameter.grad = torch.zeros_like(parameter)                # Adam's own step is 0: the decay alone acts
    alg.optimizer.step()
    for role, kappa in KAPPA.items():
        rate = 2e-3 if role == "actor" else alg.critic_learning_rate
        for name, parameter in getattr(alg, role).named_parameters():
            size = token_decay_sizes(getattr(alg, role)).get(name)
            if size is not None:
                torch.testing.assert_close(parameter, before[role][name] * (1.0 - kappa * (rate / size) ** 2), rtol=1e-6, atol=0)
            elif decay_class(name) == "none" and "log_std" not in name:
                assert torch.equal(parameter, before[role][name]), name


def test_loading_a_checkpoint_does_not_shrink_the_weights(alg):
    before = {role: {n: p.detach().clone() for n, p in getattr(alg, role).named_parameters()} for role in KAPPA}
    pending = [dict(group["pending_shrink"]) for group in alg.optimizer.param_groups if "pending_shrink" in group]
    assert len(pending) == 2 + 2 + 2 * 7 and any(value for sums in pending for value in sums.values())
    alg.load(copy.deepcopy(alg.save()), None, True)
    for role in KAPPA:
        for name, parameter in getattr(alg, role).named_parameters():
            assert torch.equal(parameter, before[role][name]), name
    assert pending == [group["pending_shrink"] for group in alg.optimizer.param_groups if "pending_shrink" in group]


def test_zero_is_none_and_it_is_refused_without_tokens():
    alg = _alg(_each(fusion=True))
    alg.configure_token_square_decay(actor=0.0, critic=0.0)
    assert not alg.token_square_decay and alg.token_square_decay_contract() is None
    with pytest.raises(ValueError, match="critic_token_square_decay"):
        alg.configure_token_square_decay(actor=0.0, critic=-1.0)
    alg.critic.entity_tokens = None
    with pytest.raises(ValueError, match="entity tokens"):
        alg.configure_token_square_decay(actor=0.0, critic=0.08)

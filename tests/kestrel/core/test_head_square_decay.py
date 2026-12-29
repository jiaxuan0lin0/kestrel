"""agent.actor_head_square_decay / critic_head_square_decay (user 12-20, step 6): each hidden Linear weight of a role's
MLP head (the resnet head's branch Linears and its bias-free projection) shrinks by kappa * (rate / r0)^2 per optimizer
step, r0 = 1 / sqrt(3 * fan_in) the tensor's initialization rms, the same on every rank - torch's decoupled decay in its own group <role>_head_<k>, the weight
decay kappa * rate / r0^2 set before every step: the actor's groups at the actor's adaptive rate, the critic's at its
fixed rate; the output Linear, biases, LayerNorms, embedding, attention and std are not decayed."""
from __future__ import annotations

import pytest
import torch
from rsl_rl.storage import RolloutStorage

from manipulation.tasks.kestrel.core.rl import sapg, square_decay
from manipulation.tasks.kestrel.core.rl.model.d2 import D2_ACTION_DIM, D2RecurrentPointNetModel
from manipulation.tasks.kestrel.core.rl.model.recurrent import RecurrentPointNetModel
from manipulation.tasks.kestrel.core.rl.ppo import KestrelPPO
from manipulation.tasks.kestrel.core.rl.split_teacher import SplitTeacher
from tests.kestrel.core.test_sapg_block_std_vector import CONFIG, D2_DISTRIBUTION, GROUPS, KEY, _train
from tests.kestrel.core.test_sapg_identity import HIDDEN, observations

KAPPA = 0.5
# The resnet stream over [H, H, 16, 16]: skips identity, identity, projection H -> 16, identity.
HEAD_WEIGHTS = ["mlp.0.linear.weight", "mlp.1.linear.weight", "mlp.2.linear.weight", "mlp.2.projection.weight",
                "mlp.3.linear.weight"]


def _alg(epochs=1, mini_batches=2, seed=0):
    """test_sapg_block_std_vector._alg with the resnet head on both roles (epoch_mean schedule)."""
    torch.manual_seed(seed)
    obs = observations(4, torch.zeros(4, dtype=torch.long))
    blocks = dict(policy_block_group=KEY, policy_blocks=CONFIG.blocks, policy_block_embedding_dim=CONFIG.embedding_dim)
    head = dict(hidden_dims=[HIDDEN, HIDDEN, 16, 16], head="resnet", recurrent_hidden_size=HIDDEN)
    actor = D2RecurrentPointNetModel(obs, GROUPS, "actor", D2_ACTION_DIM, distribution_cfg=dict(D2_DISTRIBUTION),
                                     split_head={"hidden_dims": [16]}, **head, **blocks)
    critic = RecurrentPointNetModel(obs, GROUPS, "critic", 1, recurrent_bypass_groups=("contact_memory_context",),
                                    **head, **blocks)
    layout = sapg.BlockLayout(8, CONFIG, "cpu")
    storage = RolloutStorage("rl", 8, 32, observations(8, layout.train_block), [D2_ACTION_DIM], "cpu")
    alg = KestrelPPO(actor, critic, storage, num_learning_epochs=epochs, num_mini_batches=mini_batches,
                      learning_rate=3e-4, desired_kl=0.02, entropy_coef=1.0, gamma=0.99, lam=0.95,
                      kl_schedule="epoch_mean")
    alg.split_teacher = SplitTeacher(alg.actor, distributed=False, world_size=1)
    alg.sapg = sapg.LeaderFollowerUpdate(alg, layout, distributed=False)
    alg.configure_lstm_square_decay(actor=0.04, critic=0.04)
    return alg, layout


def test_the_decay_takes_exactly_the_heads_hidden_linear_weights_and_every_parameter_one_group():
    alg, _ = _alg()
    initial = {f"{role}.{name}": p.detach().double().square().mean().sqrt().item()
               for role, model in (("actor", alg.actor), ("critic", alg.critic)) for name, p in model.named_parameters()}
    alg.configure_head_square_decay(actor=KAPPA, critic=KAPPA)
    names = [f"{role}_head_{k}" for role in ("actor", "critic") for k in range(5)]
    assert list(alg.OPTIMIZER_GROUPS) == ["actor", "critic", "std", "actor_lstm", "critic_lstm", *names]
    tensors = alg.head_square_decay_tensors
    assert [tensors[name]["parameter"] for name in names] == [f"{role}.{weight}" for role in ("actor", "critic")
                                                             for weight in HEAD_WEIGHTS]
    groups = {group["name"]: group["params"] for group in alg.optimizer.param_groups}
    for name in names:
        role, weight = tensors[name]["parameter"].split(".", 1)
        (param,) = groups[name]
        assert param is dict({"actor": alg.actor, "critic": alg.critic}[role].named_parameters())[weight]
        # r0 = 1 / sqrt(3 * fan_in), the initialization's rms (the drawn tensor's within its sampling error).
        assert tensors[name]["r0"] == 1.0 / (3.0 * param.shape[1]) ** 0.5
        assert tensors[name]["r0"] == pytest.approx(initial[tensors[name]["parameter"]], rel=0.05)
    # Every PPO parameter in exactly one group (the split head trains only from its teacher).
    split = {id(p) for p in alg.actor.split_head.parameters()}
    expected = [id(p) for p in alg.actor.parameters() if id(p) not in split] + [id(p) for p in alg.critic.parameters()]
    held = [id(p) for params in groups.values() for p in params]
    assert len(held) == len(set(held)) and sorted(held) == sorted(expected)
    # Not decayed: the output Linear, biases, LayerNorms, the embedding, the attention, the std.
    decayed = {tensors[name]["parameter"] for name in names}
    assert not any(name.endswith(("bias", "norm.weight")) or ".mlp.4." in name or ".mlp.5." in name
                   or "block_embedding" in name or "log_std" in name for name in decayed)
    contract = alg.head_square_decay_contract()
    assert contract["actor_kappa"] == contract["critic_kappa"] == KAPPA and list(contract["tensors"]) == names


def test_each_head_weight_shrinks_by_kappa_times_its_rate_over_its_r0_squared():
    alg, _ = _alg()
    alg.configure_head_square_decay(actor=KAPPA, critic=KAPPA)
    groups = {group["name"]: group for group in alg.optimizer.param_groups}
    head = {name: (groups[name]["params"][0], entry["r0"]) for name, entry in alg.head_square_decay_tensors.items()}
    others = [(p, p.detach().clone()) for model in (alg.actor, alg.critic) for p in model.parameters()
              if all(p is not w for w, _ in head.values())]
    alg.critic_learning_rate = 6e-3                                   # high rates: one step's shrink is applied at once
    for rate in (4e-3, 8e-3):
        for group in alg.optimizer.param_groups:
            group["lr"] = rate                                        # the hook resets the critic's fixed groups
        before = {name: weight.detach().clone() for name, (weight, _) in head.items()}
        for model in (alg.actor, alg.critic):
            for p in model.parameters():
                p.grad = torch.zeros_like(p)                          # Adam's own step is 0: the decay alone acts
        alg.optimizer.step()
        for name, (weight, r0) in head.items():
            lr = alg.critic_learning_rate if name.startswith("critic") else rate
            shrink = KAPPA * (lr / r0) ** 2
            torch.testing.assert_close(weight, before[name] * (1.0 - shrink), rtol=1e-6, atol=0)
            measured = 1.0 - float(torch.linalg.vector_norm(weight.double()) / torch.linalg.vector_norm(before[name].double()))
            assert measured == pytest.approx(shrink, rel=1e-2)
    lstm = {id(alg.actor.lstm.weight_ih_l0), id(alg.actor.lstm.weight_hh_l0), id(alg.critic.lstm.weight_ih_l0),
            id(alg.critic.lstm.weight_hh_l0)}
    for p, old in others:
        if id(p) not in lstm:
            torch.testing.assert_close(p, old, rtol=0, atol=0)


def test_every_step_of_an_update_adds_each_head_groups_shrink_at_its_rate(monkeypatch):
    monkeypatch.setattr(square_decay, "SMALLEST_SHRINK", float("inf"))   # it is only summed
    alg, layout = _alg(epochs=2, mini_batches=2)
    alg.configure_head_square_decay(actor=KAPPA, critic=KAPPA)
    per_rate = {name: KAPPA / entry["r0"] ** 2 for name, entry in alg.head_square_decay_tensors.items()}
    steps = []
    alg.optimizer.register_step_pre_hook(lambda optimizer, args, kwargs: steps.append(
        {group["name"]: (group["lr"], group["weight_decay"], group.get("pending_shrink")) for group in optimizer.param_groups}))
    _train(alg, layout)
    assert len(steps) == 4
    totals = dict.fromkeys(per_rate, 0.0)
    for step in steps:
        for name, rate in per_rate.items():
            lr = step["critic"][0] if name.startswith("critic") else step["actor"][0]
            totals[name] += rate * lr ** 2
            assert step[name][0] == lr and step[name][2] == {rate: pytest.approx(totals[name], rel=1e-5)}
        assert step["critic"][0] == alg.critic_learning_rate
        assert all(value[1] == 0.0 for value in step.values())            # torch's own decay is not used
        assert all(step[name][2] is None for name in ("actor", "critic", "std"))


def test_ranks_with_different_initializations_agree_on_the_contract_and_the_decay():
    # Every rank draws its own initialization (seed + rank) before rank 0's parameters are broadcast.
    contracts = []
    for seed in (42, 43):
        alg, _ = _alg(seed=seed)
        alg.configure_head_square_decay(actor=KAPPA, critic=KAPPA)
        contracts.append(alg.head_square_decay_contract())
    assert contracts[0] == contracts[1]


def test_zero_keeps_the_groups_and_the_contract_unchanged():
    alg, _ = _alg()
    alg.configure_head_square_decay(actor=0.0, critic=0.0)
    assert alg.head_square_decay_contract() is None and not any("_head_" in name for name in alg.OPTIMIZER_GROUPS)
    with pytest.raises(ValueError, match="actor_head_square_decay"):
        alg.configure_head_square_decay(actor=-1.0, critic=0.0)

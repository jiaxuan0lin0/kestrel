"""D2 actor (core/rl/model/d2.py), its teacher (core/rl/split_teacher.py) and their PPO integration (core/rl/ppo.py)."""

from __future__ import annotations

import pytest
import torch
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

import manipulation.tasks.kestrel.core.rl.model.model as models
from manipulation.tasks.kestrel.core.mdp.observations import POLICY_OBSERVATION_DIM
from manipulation.tasks.kestrel.core.rl.model.d2 import (
    D2_ACTION_DIM,
    D2_GAUSSIAN_DIM,
    SPLIT_GROUP,
    TEACHER_GROUP,
    D2RecurrentPointNetModel,
)
from manipulation.tasks.kestrel.core.rl.model.model import OBJECT_INDEX_COLUMN
from manipulation.tasks.kestrel.core.rl.model.recurrent import RecurrentPointNetModel
from manipulation.tasks.kestrel.core.rl.ppo import KestrelPPO
from manipulation.tasks.kestrel.core.rl.runner_cfg import D2NetSqrtGaussianDistributionCfg
from manipulation.tasks.kestrel.core.rl.split_head import split_commands
from manipulation.tasks.kestrel.core.rl.split_teacher import SplitTeacher, repad

LANES = 8
STEPS = 16


def _split_state(count, generator):
    rand = lambda *s: torch.rand(*s, generator=generator)  # noqa: E731
    p_lo, p_hi = -rand(count, 22) * 10.0, rand(count, 22) * 10.0
    f_max = 0.5 + rand(count, 22) * 2.0
    p = p_lo + (p_hi - p_lo) * rand(count, 22)
    f = (2.0 * rand(count, 22) - 1.0) * f_max
    reading = 0.6 * rand(count, 22)
    return torch.cat((p, f, p_lo, p_hi, f_max, reading), dim=-1)


def _obs(count, generator=None):
    policy = torch.randn(count, POLICY_OBSERVATION_DIM, generator=generator)
    policy[:, OBJECT_INDEX_COLUMN] = 0.0
    load = torch.rand(count, 22, generator=generator) * (torch.rand(count, 22, generator=generator) < 0.3)
    return TensorDict({"policy": policy, SPLIT_GROUP: _split_state(count, generator), TEACHER_GROUP: load},
                      batch_size=[count])


def _models():
    torch.manual_seed(0)
    obs = _obs(4)
    groups = {"actor": ["policy", SPLIT_GROUP], "critic": ["policy"]}
    actor = D2RecurrentPointNetModel(obs, groups, "actor", D2_ACTION_DIM, hidden_dims=[32, 16], distribution_cfg=D2NetSqrtGaussianDistributionCfg().to_dict(),
                                     recurrent_hidden_size=24, split_head={"hidden_dims": [16]})
    critic = RecurrentPointNetModel(obs, groups, "critic", 1, hidden_dims=[32, 16], recurrent_hidden_size=24)
    return actor, critic


def test_the_trunk_never_reads_the_split_state_and_the_std_is_per_sampled_latent():
    actor, _ = _models()
    assert SPLIT_GROUP not in actor._fused_groups() and SPLIT_GROUP in actor.obs_groups
    assert actor.block_log_std.shape == (1, D2_GAUSSIAN_DIM)
    # The recipe's initial std (D2NetSqrtGaussianDistributionCfg, user 12-11): 0.6 on every sampled latent.
    std = actor.distribution.log_std_param.exp()
    torch.testing.assert_close(std, torch.full((D2_GAUSSIAN_DIM,), 0.6))
    assert torch.equal(actor.block_log_std[0].exp(), std)
    a = _obs(LANES, torch.Generator().manual_seed(1))
    b = a.clone()
    b[SPLIT_GROUP] = _split_state(LANES, torch.Generator().manual_seed(9))
    actor.ensure_memory(LANES)
    state = actor.initial_state(LANES)
    with torch.no_grad():
        mean_a = actor(a, hidden_state=state)
        mean_b = actor(b, hidden_state=state)
    # Same trunk and task head; only the load estimates may read the split state.
    torch.testing.assert_close(mean_a[..., :D2_GAUSSIAN_DIM], mean_b[..., :D2_GAUSSIAN_DIM])


def test_stored_action_env_action_and_likelihood():
    actor, _ = _models()
    obs = _obs(LANES, torch.Generator().manual_seed(2))
    actor.ensure_memory(LANES)
    with torch.no_grad():
        action = actor(obs, stochastic_output=True)
        log_prob = actor.get_output_log_prob(action)
        changed = action.clone()
        changed[:, D2_GAUSSIAN_DIM:] = torch.rand_like(changed[:, D2_GAUSSIAN_DIM:])
        assert action.shape == (LANES, D2_ACTION_DIM)
        torch.testing.assert_close(actor.get_output_log_prob(changed), log_prob)
        assert bool(((action[:, D2_GAUSSIAN_DIM:] > 0) & (action[:, D2_GAUSSIAN_DIM:] < 1)).all())
        env = actor.env_actions(action, obs)
        # The environment action carries the bounded commands themselves (D2RecurrentPointNetModel.env_actions).
        u_q, u_f = env[:, 6:28], env[:, 28:50]
        torch.testing.assert_close(env[:, :6], action[:, :6])
        expected = split_commands(action[:, 6:28], action[:, 28:], obs[SPLIT_GROUP])
        torch.testing.assert_close(u_q, expected[0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(u_f, expected[1], rtol=1e-5, atol=1e-5)
        entropy_groups = actor.distribution.entropy_per_group
        assert entropy_groups.shape == (LANES, 2 + 22)


def _rollout(alg, generator):
    with torch.inference_mode():
        env_actions = []
        for _ in range(STEPS):
            obs = _obs(LANES, generator)
            env_actions.append(alg.act(obs))
            rewards = -env_actions[-1][:, 6:].square().mean(-1)
            dones = torch.rand(LANES, generator=generator) < 0.1
            alg.process_env_step(obs, rewards, dones, {})
        alg.compute_returns(_obs(LANES, generator))
    return torch.stack(env_actions)


def _alg():
    actor, critic = _models()
    storage = RolloutStorage("rl", LANES, STEPS, _obs(LANES), [D2_ACTION_DIM], "cpu")
    alg = KestrelPPO(actor, critic, storage, num_learning_epochs=1, num_mini_batches=2,
                      learning_rate=3e-4, desired_kl=0.02)
    alg.split_teacher = SplitTeacher(actor)
    return alg


def test_ppo_keeps_the_split_head_outside_its_optimizer_and_the_teacher_trains_only_it():
    alg = _alg()
    actor = alg.actor
    split = {id(param) for param in actor.split_head.parameters()}
    names = [group["name"] for group in alg.optimizer.param_groups]
    assert names == ["actor", "critic", "std"]
    held = {id(param) for group in alg.optimizer.param_groups for param in group["params"]}
    assert not split & held
    assert {id(param) for param in actor.parameters()} - split <= held
    env_actions = _rollout(alg, torch.Generator().manual_seed(3))
    stored = alg.storage.actions
    assert env_actions.shape == stored.shape == (STEPS, LANES, D2_ACTION_DIM)
    assert not torch.allclose(env_actions[..., 6:], stored[..., 6:])
    head_before = [param.detach().clone() for param in actor.split_head.parameters()]
    task_before = [param.detach().clone() for param in actor.mlp.parameters()]
    losses = alg.update()
    assert all(param.grad is None for param in actor.split_head.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(head_before, actor.split_head.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(task_before, actor.mlp.parameters()))
    assert losses["split_teacher_bce"] > 0.0 and 0.0 <= losses["split_teacher_hard_accuracy"] <= 1.0


def test_teacher_gradient_never_reaches_the_trunk_or_the_task_head():
    alg = _alg()
    actor = alg.actor
    _rollout(alg, torch.Generator().manual_seed(4))
    batch = next(alg.storage.recurrent_mini_batch_generator(1, 1))
    actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0], stochastic_output=True)
    for param in actor.parameters():
        param.grad = None
    trunk = [param.detach().clone() for param in actor.lstm.parameters()] + \
            [param.detach().clone() for param in actor.mlp.parameters()]
    alg.split_teacher.step_minibatch()
    after = list(actor.lstm.parameters()) + list(actor.mlp.parameters())
    assert all(torch.equal(a, b) for a, b in zip(trunk, after))
    assert all(param.grad is None for param in actor.parameters())


def test_ppo_likelihood_gradient_never_reaches_the_split_head():
    alg = _alg()
    actor = alg.actor
    _rollout(alg, torch.Generator().manual_seed(5))
    batch = next(alg.storage.recurrent_mini_batch_generator(1, 1))
    actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0], stochastic_output=True)
    actor.get_output_log_prob(batch.actions).sum().backward()
    assert all(param.grad is None for param in actor.split_head.parameters())
    assert any(param.grad is not None for param in actor.mlp.parameters())


def test_sequence_replay_reproduces_the_stored_load_estimates_and_means():
    alg = _alg()
    actor = alg.actor
    _rollout(alg, torch.Generator().manual_seed(6))
    storage = alg.storage
    padded, masks, (state, _) = storage.window(0, torch.arange(LANES))
    # The PPO update's sequence forward from the window's saved memory.
    actor(padded, masks=masks, hidden_state=state, stochastic_output=True)
    torch.testing.assert_close(actor.output_mean, storage.distribution_params[0], rtol=1e-5, atol=1e-5)
    latent = actor.get_latent(padded, masks, state)
    load = actor.load_estimate(latent, actor._head_observations(padded, masks))
    torch.testing.assert_close(load, storage.actions[..., D2_GAUSSIAN_DIM:], rtol=1e-5, atol=1e-5)


def test_repad_inverts_unpad():
    from manipulation.tasks.kestrel.core.rl.sequence_storage import split_and_pad_trajectories, unpad

    generator = torch.Generator().manual_seed(7)
    value = torch.randn(STEPS, LANES, 3, generator=generator)
    dones = torch.rand(STEPS, LANES, 1, generator=generator) < 0.2
    padded, masks = split_and_pad_trajectories(value, dones)
    steps = masks.T.nonzero(as_tuple=True)
    torch.testing.assert_close(repad(unpad(padded, steps, len(masks)), steps, masks), padded)


def test_the_force_heads_start_as_the_actor_without_them_and_add_the_grip_scale_and_the_pad_forces_to_the_mean():
    """agent.actor.force_heads (the split redesign, 12-12): the same seed builds the same actor with a zero force head,
    so the first means are equal; a grip scale moves every joint's net drive in proportion to its held feed-forward
    within the rated room; a pad force moves only its finger's joints, by J^T a over one increment's torque; PPO's
    gradient reaches the head."""
    from manipulation.tasks.kestrel.core.rl.model.d2 import FORCE_HEAD_DIM
    from manipulation.tasks.kestrel.core.rl.split_head import split_features

    groups = {"actor": ["policy", SPLIT_GROUP], "critic": ["policy"]}
    cfg = lambda: dict(hidden_dims=[32, 16], distribution_cfg=D2NetSqrtGaussianDistributionCfg().to_dict(),  # noqa: E731
                       recurrent_hidden_size=24, split_head={"hidden_dims": [16]})
    torch.manual_seed(0)
    plain = D2RecurrentPointNetModel(_obs(4), groups, "actor", D2_ACTION_DIM, **cfg())
    torch.manual_seed(0)
    actor = D2RecurrentPointNetModel(_obs(4), groups, "actor", D2_ACTION_DIM, force_heads=True, **cfg())
    shared = dict(plain.named_parameters())
    for name, value in actor.named_parameters():
        if name.startswith("force_head."):
            assert not value.any()
        else:
            assert torch.equal(value, shared[name]), name
    obs = _obs(LANES, torch.Generator().manual_seed(4))
    for model in (plain, actor):
        model.ensure_memory(LANES)
    with torch.no_grad():
        torch.testing.assert_close(actor(obs), plain(obs), rtol=0, atol=0)
    _, f, _, _, f_max, reading = split_features(obs[SPLIT_GROUP])
    latent = torch.zeros(LANES, actor.force_head.in_features)
    with torch.no_grad():
        # The grip scale alone: tanh(3) of the held pattern over its largest entry, clipped to the rated room.
        actor.force_head.bias[0] = 3.0
        grip = actor.force_terms(latent, obs[SPLIT_GROUP])
        expected = torch.tanh(torch.tensor(3.0)) * f / f.abs().amax(-1, keepdim=True).clamp_min(1.0)
        torch.testing.assert_close(grip, torch.minimum(torch.maximum(expected, -f_max - f), f_max - f))
        assert bool((f + grip).abs().le(f_max + 1e-6).all())
        # A force at the index pad alone (the head's outputs 4 ... 6): only the index joints (5 ... 8) move.
        actor.force_head.bias.zero_()
        actor.force_head.bias[4:7] = torch.tensor([0.02, -0.03, 0.01])
        finger = actor.force_terms(latent, obs[SPLIT_GROUP])
        assert bool((finger[:, 5:9] != 0).all()) and not finger[:, :5].any() and not finger[:, 9:].any()
        torque = actor.pad_jacobian(reading)[:, 1].transpose(-1, -2) @ actor.force_head.bias[4:7]
        torch.testing.assert_close(finger, torque * f_max / actor.pad_jacobian.rated, rtol=1e-5, atol=1e-7)
        # A large force: the finger's term keeps its direction and its largest entry is one increment.
        actor.force_head.bias[4:7] *= 1.0e5
        large = actor.force_terms(latent, obs[SPLIT_GROUP])
        torch.testing.assert_close(large.abs().amax(-1), torch.ones(LANES))
        torch.testing.assert_close(large, finger / finger.abs().amax(-1, keepdim=True), rtol=1e-4, atol=1e-6)
        actor.force_head.bias.zero_()
    assert FORCE_HEAD_DIM == 16
    mean = actor(obs)[:, :D2_GAUSSIAN_DIM]
    mean[:, 6:].square().sum().backward()
    assert bool(actor.force_head.weight.grad.abs().sum() > 0) and bool(actor.force_head.bias.grad.abs().sum() > 0)


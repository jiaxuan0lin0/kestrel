"""The actor's exploration std (11-16, the baseline's): every SAPG block owns one state-independent log std vector (one
vector without SAPG); the row's log std is its own block's vector in every state, unit slope, no forward bound, starting
at the configured log init std (since 12-11 the recipe's 0.6 on the base and the hand, not an init donor's) and
capped at 1 by PPO's projection after every optimizer step. The model is e77ac52d's "block_vector" form with the SAPG
identity after the actor's recurrence (that commit's own single-stream path) bit for bit, from the same initial
weights."""
from __future__ import annotations

import copy
import importlib.util
import math
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

import manipulation.tasks.kestrel.core.rl.model.model as models
from manipulation.tasks.kestrel.core.checkpoint.schema import IncompatibleCheckpoint
from manipulation.tasks.kestrel.core.mdp.observations import POLICY_OBSERVATION_DIM
from manipulation.tasks.kestrel.core.rl import sapg
from manipulation.tasks.kestrel.core.rl.model.d2 import (
    D2_ACTION_DIM,
    D2_GAUSSIAN_DIM,
    SPLIT_GROUP,
    D2NetSqrtGaussianDistribution,
    D2RecurrentPointNetModel,
    d2_log_abs_det_jacobian,
)
from manipulation.tasks.kestrel.core.rl.model.model import OBJECT_INDEX_COLUMN, STD_CONTRACT
from manipulation.tasks.kestrel.core.rl.model.recurrent import RecurrentPointNetModel
from manipulation.tasks.kestrel.core.rl.ppo import KestrelPPO
from manipulation.tasks.kestrel.core.rl.runner import check_conditional_std_load, prepare_model_load
from manipulation.tasks.kestrel.core.rl.runner_cfg import (
    D2NetSqrtGaussianDistributionCfg,
    SqrtGaussianDistributionCfg,
)
from manipulation.tasks.kestrel.core.rl.sapg import POLICY_BLOCK_GROUP as KEY
from manipulation.tasks.kestrel.core.rl.split_teacher import SplitTeacher
from tests.kestrel.core.test_sapg_identity import HIDDEN, LEADER, observations, sapg_rollout

CONFIG = sapg.SapgConfig()
BLOCKS = CONFIG.blocks
GROUPS = {"actor": ["policy", SPLIT_GROUP, KEY], "critic": ["policy", "progress", "contact_memory_context", KEY]}
# The recipe's D2 distribution: init std 0.6 on the base's latents and the hand's net drives (user 12-11).
D2_DISTRIBUTION = D2NetSqrtGaussianDistributionCfg().to_dict()
# The commit this line was built on: its model chain in its "block_vector" form, with its SAPG actor's identity flag
# pinned to False (its single-stream path), is the reference.
ROOT = Path(__file__).resolve().parents[3]
PACKAGE = "manipulation.tasks.kestrel.core.rl.model"


# --------------------------------------------------------------------------------------------------------- builders
def _models(*, seed=0, classes=None, config=CONFIG, base_form=None):
    """The SAPG D2 actor of the main recipe and the recurrent critic (test_sapg_identity's, unperturbed); ``classes``
    another model chain, ``base_form`` the std form the base's chain is built in."""
    actor_class, critic_class, distribution = classes or (D2RecurrentPointNetModel, RecurrentPointNetModel,
                                                          D2_DISTRIBUTION)
    torch.manual_seed(seed)
    obs = observations(4, torch.zeros(4, dtype=torch.long))
    blocks = dict(policy_block_group=KEY, policy_blocks=config.blocks, policy_block_embedding_dim=config.embedding_dim)
    form = {} if base_form is None else {"std_form": base_form}
    actor = actor_class(obs, GROUPS, "actor", D2_ACTION_DIM, hidden_dims=[32, 16], distribution_cfg=dict(distribution), recurrent_hidden_size=HIDDEN,
                        split_head={"hidden_dims": [16]}, **blocks, **form)
    critic = critic_class(obs, GROUPS, "critic", 1, hidden_dims=[32, 16], recurrent_hidden_size=HIDDEN, recurrent_bypass_groups=("contact_memory_context",), **blocks)
    return actor, critic


def _alg(*, classes=None, base_form=None, config=CONFIG, lanes=8, steps=32, mini_batches=2, epochs=1,
         multi_gpu_cfg=None, **ppo):
    """test_sapg_identity.sapg_alg: PPO (``ppo`` overrides its settings), the D2 split teacher and the SAPG update."""
    actor, critic = _models(classes=classes, config=config, base_form=base_form)
    layout = sapg.BlockLayout(lanes, config, "cpu")
    storage = RolloutStorage("rl", lanes, steps, observations(lanes, layout.train_block), [D2_ACTION_DIM], "cpu")
    settings = dict(learning_rate=3e-4, desired_kl=0.02, entropy_coef=1.0, gamma=0.99, lam=0.95) | ppo
    alg = KestrelPPO(actor, critic, storage, num_learning_epochs=epochs, num_mini_batches=mini_batches,
                      multi_gpu_cfg=multi_gpu_cfg, **settings)
    distributed = multi_gpu_cfg is not None
    alg.split_teacher = SplitTeacher(alg.actor, distributed=distributed,
                                     world_size=multi_gpu_cfg["world_size"] if distributed else 1)
    alg.sapg = sapg.LeaderFollowerUpdate(alg, layout, distributed=distributed)
    return alg, layout


def _train(alg, layout, rank=0):
    """One rollout and one full update: the rollout's storage, every minibatch's actor gradients (before Adam), the
    losses, the parameters and Adam's state."""
    grads = []
    alg.optimizer.register_step_pre_hook(lambda optimizer, args, kwargs: grads.append(
        [None if p.grad is None else p.grad.detach().clone() for p in alg.actor.parameters()]))
    torch.manual_seed(1000 + 17 * rank)
    sapg_rollout(alg, layout, torch.Generator().manual_seed(50 + 17 * rank))
    st = alg.storage
    rollout = {"actions": st.actions.clone(), "log_prob": st.actions_log_prob.clone(), "values": st.values.clone(),
               "mean": st.distribution_params[0].clone(), "std": st.distribution_params[1].clone(),
               "advantages": st.advantages.clone()}
    torch.manual_seed(2000 + 17 * rank)
    losses = {key: value for key, value in alg.update().items() if not key.startswith("update_time/")}
    params = [p.detach().clone() for p in [*alg.actor.parameters(), *alg.critic.parameters()]]
    return dict(rollout=rollout, grads=grads, losses=losses, params=params,
                optimizer=copy.deepcopy(alg.optimizer.state_dict()), lr=alg.learning_rate)


def _forward(actor, blocks, seed=3):
    """One rollout step from zero memory on the lanes of ``blocks``."""
    obs = observations(len(blocks), torch.tensor(blocks), torch.Generator().manual_seed(seed))
    actor.reset()
    actions = actor(obs, stochastic_output=True)
    return obs, actions


def _norm(parameters):
    return sum(float(p.grad.abs().sum()) for p in parameters if p.grad is not None)


def _mean_path(actor):
    """Every actor parameter outside the std (the split head trains only from its teacher)."""
    excluded = {id(p) for p in actor.split_head.parameters()}
    return [(name, p) for name, p in actor.named_parameters() if id(p) not in excluded and name != "block_log_std"]


# ------------------------------------------------------------------------------------- the base's model chain (git)
# ---------------------------------------------------------------------------------------------------------- the vector
def test_the_recipe_starts_every_block_at_the_per_channel_std_with_one_vector_per_block():
    actor, critic = _models()
    assert actor.block_log_std.shape == (BLOCKS, D2_GAUSSIAN_DIM) and actor.block_log_std.requires_grad
    assert critic.block_log_std is None and not hasattr(actor, "std_mlp")
    assert (D2_DISTRIBUTION["init_std"], D2_DISTRIBUTION["net_init_std"]) == (0.6, 0.6)
    initial = torch.full((D2_GAUSSIAN_DIM,), math.log(0.6))
    torch.testing.assert_close(actor.distribution.log_std_param, initial)
    assert all(torch.equal(row, actor.distribution.log_std_param) for row in actor.block_log_std)
    assert actor.split_contract()["net_init_std"] == 0.6
    assert actor.has_block_std and actor.recurrent_contract()["std"] == "none_state_independent_block_vector"
    _forward(actor, [0, 1, 2, 3])
    assert torch.equal(actor.distribution.std, actor.block_log_std.detach()[:4].exp())
    # Another configured init std starts there in every block (the palm and the net drives on their own).
    distribution = {**D2_DISTRIBUTION, "init_std": 0.35, "net_init_std": 0.25}
    other, _ = _models(classes=(D2RecurrentPointNetModel, RecurrentPointNetModel, distribution))
    expected = torch.tensor([math.log(0.35)] * 6 + [math.log(0.25)] * 22)
    assert all(torch.equal(row, expected) for row in other.block_log_std)


def test_the_vector_std_reads_no_state_and_each_row_its_own_blocks_vector():
    actor, _ = _models()
    with torch.no_grad():
        actor.block_log_std.copy_(torch.randn(BLOCKS, D2_GAUSSIAN_DIM, generator=torch.Generator().manual_seed(4)))
    blocks = torch.tensor([0, 1, 2, 3] * 2)
    _forward(actor, blocks.tolist(), seed=3)
    first_mean, first_std = actor.distribution.mean.detach(), actor.distribution.std.detach()
    # Other observations and a non-zero memory: the mean moves, the std does not.
    obs = observations(len(blocks), blocks, torch.Generator().manual_seed(9))
    actor(obs, stochastic_output=True)
    assert not torch.allclose(actor.distribution.mean, first_mean)
    assert torch.equal(actor.distribution.std, first_std)
    # The row IS the log std (no bounded map): above 0 included.
    assert bool((actor.block_log_std > 0.0).any())
    assert torch.equal(first_std, actor.block_log_std.detach()[blocks].exp())
    # Blocks differ only through their vectors: equal vectors give equal stds.
    with torch.no_grad():
        actor.block_log_std[1] = actor.block_log_std[0]
    actor(obs, stochastic_output=True)
    std = actor.distribution.std
    assert torch.equal(std[blocks == 0], std[blocks == 1]) and not torch.equal(std[blocks == 0], std[blocks == 2])


def test_an_init_donor_leaves_the_configured_std_and_donates_everything_else(monkeypatch):
    """User 12-11: a donor load copies every learned entry but the actor's exploration std, which keeps the run's
    configured per-channel initial std (the donor's std 1 is not taken)."""
    from manipulation.tasks.kestrel.core.rl import init_donor

    donor_actor, donor_critic = _models(seed=5)
    with torch.no_grad():
        donor_actor.block_log_std.zero_()
        donor_actor.distribution.log_std_param.zero_()
    actor, critic = _models(seed=0)
    configured = {key: value.clone() for key, value in actor.state_dict().items()
                  if key in init_donor.CONFIGURED_ENTRIES["actor"]}
    assert set(configured) == {"block_log_std", "distribution.log_std_param"}
    # The column bookkeeping is the same layout on both sides (its own tests are elsewhere).
    monkeypatch.setattr(init_donor, "observation_column_names", lambda task_env: {})
    monkeypatch.setattr(init_donor, "_fresh_normalizer", lambda model: True)  # this model normalizes nothing
    monkeypatch.setattr(init_donor, "fused_input_names",
                        lambda model, columns: [f"c{k}" for k in range(model._fused_dim())])
    monkeypatch.setattr("isaaclab.utils.seed.configure_seed", lambda seed: None)
    donor = {"seed": 7}
    for role, model in (("actor", donor_actor), ("critic", donor_critic)):
        names = [f"c{k}" for k in range(model._fused_dim())]
        donor[role] = {"state_dict": {key: value.detach().clone() for key, value in model.state_dict().items()},
                       "fused_input_names": names, "weight_key": init_donor._weight_key(model),
                       "zeroed_input_names": [names[k] for k in model.zeroed_input_columns()]}
    path = Path(__import__("tempfile").mkdtemp()) / "donor.pt"
    torch.save(donor, path)
    runner = NS(task_env=None, alg=NS(actor=actor, critic=critic), cfg={"seed": 42})
    record = init_donor.load_init_donor(runner, path)
    assert record["configured"] == {"actor": ["block_log_std", "distribution.log_std_param"], "critic": []}
    for role, model in (("actor", actor), ("critic", critic)):
        for key, value in model.state_dict().items():
            if key in configured:
                assert torch.equal(value, configured[key]), key
            elif not key.startswith("obs_normalizer."):
                assert torch.equal(value, donor[role]["state_dict"][key]), key
    torch.testing.assert_close(actor.block_log_std[0].detach(), torch.full((D2_GAUSSIAN_DIM,), math.log(0.6)))


def test_ppos_projection_caps_the_std_at_one_and_leaves_the_gradient_and_adam_alone():
    """User 12-11: after every optimizer step the std table is projected to log std <= 0 in place; below the cap the
    step is plain Adam's, the gradient and Adam's moments are untouched, the forward has no clamp, and no other
    parameter is projected."""
    alg, layout = _alg()
    actor = alg.actor
    group = next(group for group in alg.optimizer.param_groups if group["name"] == "std")
    start = torch.full((BLOCKS, D2_GAUSSIAN_DIM), -2e-4)
    start[:, ::2] = -0.3
    with torch.no_grad():
        actor.block_log_std.copy_(start)
    grad = torch.linspace(-1.0, 1.0, BLOCKS * D2_GAUSSIAN_DIM).reshape(BLOCKS, D2_GAUSSIAN_DIM)
    reference = start.clone().requires_grad_(True)
    plain = type(alg.optimizer)([reference], lr=alg.std_learning_rate, betas=group["betas"], eps=group["eps"],
                                weight_decay=group["weight_decay"])
    with torch.no_grad():
        for p in actor.parameters():
            p.add_(0.5)  # every other parameter above 0 (none of them is projected)
        actor.block_log_std.copy_(start)
    others = {name: p.detach().clone() for name, p in actor.named_parameters() if name != "block_log_std"}
    for step in range(2):
        alg.optimizer.zero_grad(set_to_none=True)
        actor.block_log_std.grad = grad.clone()
        reference.grad = grad.clone()
        alg.optimizer.step()
        plain.step()
        expected = reference.detach().clamp(max=0.0)
        assert torch.equal(actor.block_log_std.detach(), expected), step
        assert torch.equal(actor.block_log_std.grad, grad)
        mine, theirs = alg.optimizer.state[actor.block_log_std], plain.state[reference]
        assert torch.equal(mine["exp_avg"], theirs["exp_avg"]) and torch.equal(mine["exp_avg_sq"], theirs["exp_avg_sq"])
        with torch.no_grad():
            reference.copy_(expected)  # the next plain step from the projected point
    pushed_up = grad < 0.0
    assert bool((actor.block_log_std[pushed_up & (start > -1e-3)] == 0.0).all())
    assert bool((actor.block_log_std <= 0.0).all())
    assert bool((actor.block_log_std[~pushed_up] < start[~pushed_up]).all())
    assert all(torch.equal(p, others[name]) for name, p in actor.named_parameters() if name != "block_log_std")
    # A whole update ends every row at or below the cap (the entropy pushes the std up).
    with torch.no_grad():
        actor.block_log_std.zero_()
    _train(alg, layout)
    assert bool((actor.block_log_std <= 0.0).all()) and bool((actor.block_log_std == 0.0).any())
    # No clamp in the forward: a row above the cap (set by hand) is read as is.
    with torch.no_grad():
        actor.block_log_std.fill_(0.3)
    actor.reset(hidden_state=actor.initial_state(4))  # four lanes now
    _forward(actor, [0, 1, 2, 3])
    assert torch.equal(actor.distribution.std, torch.full((4, D2_GAUSSIAN_DIM), 0.3).exp())


def test_the_sqrt_maps_entropy_quadrature_holds_at_and_above_std_one():
    """The mapped distribution's entropy (Gaussian entropy minus the expected log-Jacobian by quadrature) has no bound
    on the std: at log std 0 and 0.5 it matches a Monte Carlo estimate."""
    distribution = D2NetSqrtGaussianDistribution(D2_GAUSSIAN_DIM)
    generator = torch.Generator().manual_seed(11)
    mean = torch.randn(3, D2_GAUSSIAN_DIM, generator=generator, dtype=torch.float64)
    for log_std in (0.0, 0.5):
        std = torch.full_like(mean, math.exp(log_std))
        exact = distribution.entropy_of(mean, std)
        samples = mean + std * torch.randn(200_000, *mean.shape, generator=generator, dtype=torch.float64)
        gaussian = torch.distributions.Normal(mean, std).entropy().sum(-1)
        jacobian = d2_log_abs_det_jacobian(samples).sum(-1)
        monte_carlo = gaussian + jacobian.mean(0)
        # Five Monte Carlo standard errors.
        tolerance = 5.0 * jacobian.std(0) / math.sqrt(len(samples))
        assert bool(((exact - monte_carlo).abs() < tolerance).all()), (exact, monte_carlo, tolerance)


def test_the_entropy_of_a_blocks_rows_moves_only_that_blocks_vector():
    actor, _ = _models()
    blocks = torch.tensor([1, 3, 1, 0])
    _forward(actor, blocks.tolist())
    actor.zero_grad(set_to_none=True)
    entropy = actor.output_entropy
    torch.testing.assert_close(entropy.detach(), actor.distribution.entropy.detach())
    entropy[blocks == 1].sum().backward()
    grad = actor.block_log_std.grad
    assert grad is not None and grad.shape == (BLOCKS, D2_GAUSSIAN_DIM)
    assert float(grad[1].abs().sum()) > 0.0 and float(grad[[0, 2, 3]].abs().sum()) == 0.0
    # The mean is detached in the entropy: no mean-path parameter moves.
    assert _norm(p for _, p in _mean_path(actor)) == 0.0


def test_the_surrogate_of_a_blocks_rows_reaches_its_vector_and_no_other():
    actor, _ = _models()
    blocks = torch.tensor([2, 3, 2, 0, 1])
    _, actions = _forward(actor, blocks.tolist())
    advantages = torch.randn(len(blocks), generator=torch.Generator().manual_seed(5))
    for block in range(BLOCKS):
        actor.zero_grad(set_to_none=True)
        _forward(actor, blocks.tolist())
        log_prob = actor.get_output_log_prob(actions)
        ratio = (log_prob - log_prob.detach()).exp()
        (-(advantages * ratio)[blocks == block]).sum().backward()
        grad = actor.block_log_std.grad
        assert float(grad[block].abs().sum()) > 0.0
        assert float(grad[torch.arange(BLOCKS) != block].abs().sum()) == 0.0
        assert all(p.grad is None for p in actor.split_head.parameters())


def test_a_one_block_minibatch_gives_the_whole_table_a_gradient():
    """The rows read the full (blocks, dim) table: a rank whose minibatch holds one block still produces a gradient
    tensor of the table's whole shape (zero rows for the absent blocks), so the distributed reduction packs the same
    tensors on every rank."""
    actor, _ = _models()
    _forward(actor, [LEADER, LEADER])
    actor.zero_grad(set_to_none=True)
    log_prob = actor.get_output_log_prob(actor.distribution.sample())
    (actor.output_entropy.sum() + log_prob.sum()).backward()
    excluded = {id(p) for p in actor.split_head.parameters()}
    assert all(p.grad is not None for p in actor.parameters() if id(p) not in excluded)
    grad = actor.block_log_std.grad
    assert grad.shape == (BLOCKS, D2_GAUSSIAN_DIM)
    assert float(grad[LEADER].abs().sum()) > 0.0 and float(grad[:LEADER].abs().sum()) == 0.0


def test_a_ppo_update_trains_every_blocks_vector_with_its_own_adam_group():
    """PPO's 'std' Adam group holds the table alone (its own fixed learning rate, not the mean's adaptive one); one
    update moves every block's row; the per-block std readouts remain."""
    alg, layout = _alg()
    actor = alg.actor
    groups = {group["name"]: group for group in alg.optimizer.param_groups}
    assert len(groups["std"]["params"]) == 1 and groups["std"]["params"][0] is actor.block_log_std
    assert not any(p is actor.block_log_std for p in groups["actor"]["params"])
    before = actor.block_log_std.detach().clone()
    result = _train(alg, layout)
    moved = (actor.block_log_std.detach() - before).abs().sum(-1)
    assert bool((moved > 0.0).all())
    for block in range(BLOCKS):
        for name in ("pose", "fingers"):
            assert f"sapg/std_{name}_block{block}" in result["losses"]
    # The rollout's std is each lane's own block's vector (the initial one: every block starts at the D2 init std).
    expected = before[layout.train_block].exp()
    assert torch.equal(result["rollout"]["std"], expected.expand_as(result["rollout"]["std"]))
    # Adam moves an element by at most about its learning rate per step: one update (here 1 epoch x 2 minibatches)
    # moves a row by at most 2 x the std's 3e-4, whatever the KL rule does to the mean's rate. "About": Adam's second
    # bias-corrected step slightly exceeds the rate when two consecutive gradients are nearly equal (by up to ~0.1 %:
    # g2 = 1.05 g1 gives 1.00098 lr), hence the 2e-3 margin.
    assert alg.learning_rate != alg.std_learning_rate == groups["std"]["lr"] == 3e-4
    assert float((actor.block_log_std.detach() - before).abs().max()) <= 2 * 3e-4 * (1 + 2e-3)


def _minibatch(config):
    alg, layout = _alg(config=config, mini_batches=1)
    sapg_rollout(alg, layout, torch.Generator().manual_seed(41))
    update, actor = alg.sapg, alg.actor
    view = update.actor_view(actor)
    batch = next(update.recurrent_mini_batch_generator(1, 1))
    view(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0], stochastic_output=True)
    return alg, update, actor, view, batch


SIMTOOLREAL_LADDER = (0.001, 0.00067, 0.00033, 0.0)


HAND_LADDER = (0.0004, 0.0003, 0.0002, 0.0)


def test_a_zero_leader_entropy_coefficient_gives_the_leader_no_entropy_gradient():
    """Per-channel ladders ending with the leader's 0 (SimToolReal's): the configuration, its runner path and
    contract accept them; the leader rows' entropy bonus is exactly 0 and moves no leader row; a full
    update runs."""
    config = sapg.SapgConfig(entropy_ladder_arm=SIMTOOLREAL_LADDER, entropy_ladder_hand=HAND_LADDER)
    cfg = NS(actor=NS(), critic=NS(), algorithm=NS(entropy_coef=0.005), obs_groups={"actor": ["policy"],
                                                                                   "critic": ["policy"]})
    sapg.configure_runner_cfg(cfg, config)
    assert sapg.sapg_config({"sapg": cfg.sapg}) == config
    assert config.contract()["entropy_ladder_arm"] == list(SIMTOOLREAL_LADDER)
    assert config.contract()["entropy_ladder_hand"] == list(HAND_LADDER)
    for name in sapg.ENTROPY_LADDERS:
        for bad in ((0.001, 0.00067, 0.00033, -1e-9), (0.001, 0.00067, 0.00033, float("nan"))):
            with pytest.raises(ValueError, match="nonnegative"):
                sapg.SapgConfig(**{name: bad})
    alg, update, actor, view, _ = _minibatch(config)
    actor.zero_grad(set_to_none=True)
    bonus = view.output_entropy
    leader_rows = update.current_blocks == LEADER
    assert bool(leader_rows.any()) and bool((bonus.detach()[leader_rows] == 0.0).all())
    bonus.mean().backward()
    grad = actor.block_log_std.grad
    assert float(grad[LEADER].abs().sum()) == 0.0 and bool((grad[:LEADER].abs().sum(-1) > 0.0).all())
    alg, layout = _alg(config=config)
    result = _train(alg, layout)
    assert all(math.isfinite(value) for value in result["losses"].values())


def test_each_channels_ladder_reaches_only_its_own_columns():
    """User 12-11: the bonus is sum_g c[block, channel(g)] H_g. A plain Gaussian hand latent has dH/dlog std = 1, so a
    block's hand column gets exactly c_hand[block] x (its rows' share of the minibatch); a channel whose ladder is 0
    gets no gradient (here the floating palm's two balls are the base channel)."""
    arm = (0.003, 0.002, 0.001, 0.0005)
    for arm_ladder, hand_ladder in ((arm, (0.0,) * 4), ((0.0,) * 4, HAND_LADDER)):
        config = sapg.SapgConfig(entropy_ladder_arm=arm_ladder, entropy_ladder_hand=hand_ladder)
        _, update, actor, view, _ = _minibatch(config)
        actor.zero_grad(set_to_none=True)
        bonus = view.output_entropy
        bonus.mean().backward()
        grad = actor.block_log_std.grad
        share = torch.stack([(update.current_blocks == b).sum() for b in range(BLOCKS)]).float() / bonus.numel()
        hand = (torch.tensor(hand_ladder) * share)[:, None].expand(BLOCKS, D2_GAUSSIAN_DIM - 6)
        torch.testing.assert_close(grad[:, 6:], hand, rtol=1e-6, atol=0.0)
        if sum(arm_ladder):
            assert bool((grad[share > 0, :6].abs() > 0.0).all())
        else:
            assert float(grad[:, :6].abs().sum()) == 0.0


# ------------------------------------------------------------------------------------- no SAPG: one vector, the scale
def _single(*, scale=False):
    torch.manual_seed(0)
    count = 6
    policy = torch.randn(count, POLICY_OBSERVATION_DIM)
    policy[:, OBJECT_INDEX_COLUMN] = 0.0
    values = {"policy": policy}
    groups = ["policy"]
    if scale:
        values["episode_noise_scale"] = torch.rand(count, 1) + 0.25
        groups.append("episode_noise_scale")
    obs = TensorDict(values, batch_size=[count])
    actor = models.GoalConditionedPointNetModel(
        obs, {"actor": groups}, "actor", 50, hidden_dims=[16, 12], distribution_cfg=SqrtGaussianDistributionCfg().to_dict(),
        exploration_scale_group="episode_noise_scale" if scale else None)
    return actor, obs


def test_without_sapg_the_std_is_one_vector_and_keeps_the_episode_noise_scale():
    vector, obs = _single(scale=True)
    assert vector.block_log_std.shape == (1, 50) and not vector.has_block_std
    _, log_std = vector.policy_stats(obs)
    # log std = the row + log b: the episode's scale still multiplies the std outside the network.
    assert torch.equal(log_std, vector.block_log_std.detach()[0] + obs["episode_noise_scale"].log())
    torch.testing.assert_close(vector.block_log_std.detach()[0], torch.full((50,), math.log(0.35)))
    vector(obs, stochastic_output=True)
    assert vector._entropy_log_std is None  # the single policy's entropy is the distribution's own
    vector.zero_grad(set_to_none=True)
    vector.output_entropy.sum().backward()
    assert vector.block_log_std.grad is not None and float(vector.block_log_std.grad.abs().sum()) > 0.0


# --------------------------------------------------------------------------------- checkpoints, contract, schema
def _payload(alg, exploration=None):
    return {**alg.save(), "contract": {"shared": {"exploration": copy.deepcopy(exploration or STD_CONTRACT)}}}


# e77ac52d's contract of the deleted conditional std heads (shared.exploration).
HEAD_CONTRACT = {"kind": "conditional_std_sqrt_log", "form": "block_head", "hidden_dims": "same_as_mean",
                 "log_std_bounds": [-6.0, 0.0], "input": "actor_latent_without_policy_block_embedding",
                 "encoder_gradient": False}


def test_save_load_round_trip_and_the_refused_head_checkpoint():
    source, layout = _alg()
    _train(source, layout)
    saved = _payload(source)
    target, _ = _alg()
    prepared = prepare_model_load(copy.deepcopy(saved), target, saved["contract"])
    target.load(prepared, None, True)
    assert torch.equal(target.actor.block_log_std, source.actor.block_log_std)
    for key, value in source.actor.state_dict().items():
        assert torch.equal(target.actor.state_dict()[key], value), key
    (position,) = target.optimizer.state_dict()["param_groups"][2]["params"]  # the 'std' group's table
    moments = target.optimizer.state_dict()["state"][position]
    assert torch.equal(moments["exp_avg"], source.optimizer.state_dict()["state"][position]["exp_avg"])
    # A checkpoint of the deleted heads (its std_mlp entries, its exploration contract): refused before any weight
    # moves; strict loading refuses it as well.
    head = {name: value for name, value in saved["actor_state_dict"].items() if name != "block_log_std"}
    head = {**saved, "actor_state_dict": {**head, "std_mlp.0.0.weight": torch.zeros(32, HIDDEN)},
            "contract": {"shared": {"exploration": HEAD_CONTRACT}}}
    with pytest.raises(IncompatibleCheckpoint, match="loads only a checkpoint with std vectors"):
        check_conditional_std_load(head, target, head["contract"])
    with pytest.raises(IncompatibleCheckpoint, match="contract disagree"):
        check_conditional_std_load(saved, target, head["contract"])
    with pytest.raises(RuntimeError, match="block_log_std"):
        target.actor.load_state_dict(head["actor_state_dict"])


# --------------------------------------------------------------------------------------------- two CPU (Gloo) ranks
def _gather(value):
    parts = [torch.empty_like(value) for _ in range(2)]
    dist.all_gather(parts, value.contiguous())
    return parts


def _check(rank):
    alg, layout = _alg(multi_gpu_cfg={"global_rank": rank, "world_size": 2})
    if rank == 1:
        # Every row of this rank plays the leader: its minibatches reach only the leader's vector.
        layout.train_block[:] = LEADER
    local = []
    original = alg.reduce_parameters

    def reduce_parameters():
        grad = alg.actor.block_log_std.grad
        local.append(None if grad is None else grad.detach().clone())
        packed = sum(p.numel() for p in [*alg.actor.parameters(), *alg.critic.parameters()] if p.grad is not None)
        lengths = _gather(torch.tensor([packed]))
        assert torch.equal(lengths[0], lengths[1])
        original()

    alg.reduce_parameters = reduce_parameters
    _train(alg, layout, rank)
    assert local and all(grad is not None and grad.shape == (BLOCKS, D2_GAUSSIAN_DIM) for grad in local)
    if rank == 1:
        assert all(float(grad[:LEADER].abs().sum()) == 0.0 and float(grad[LEADER].abs().sum()) > 0.0
                   for grad in local)
    else:
        assert all(bool((grad.abs().sum(-1) > 0.0).all()) for grad in local)
    for value in alg.actor.state_dict().values():
        mine, theirs = _gather(value)
        assert torch.equal(mine, theirs)


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=300))
    try:
        _check(rank)
    finally:
        dist.destroy_process_group()


def test_two_ranks_pack_the_whole_table_when_one_rank_holds_only_leader_rows(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path / "gloo"),), nprocs=2, join=True)

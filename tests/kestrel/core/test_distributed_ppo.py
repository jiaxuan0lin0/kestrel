
from __future__ import annotations

import copy
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict
from torch import nn

from manipulation.tasks.kestrel.core.rl.distributed_normalization import (
    DistributedEmpiricalNormalization,
    GoalErrorAwareNormalization,
    normalize_distributed_advantages,
    synchronize_batch_norm_buffers,
)
from manipulation.tasks.kestrel.core.rl.ppo import KestrelPPO
from tests.kestrel.fakes import StdMLPModel


def test_single_process_normalization_is_exact_and_checkpoint_compatible():
    ordinary = EmpiricalNormalization(4)
    distributed = DistributedEmpiricalNormalization(4)
    generator = torch.Generator().manual_seed(31)
    for size in (7, 1, 15):
        batch = torch.randn(size, 4, generator=generator)
        ordinary.update(batch)
        distributed.update(batch)
        assert ordinary.state_dict().keys() == distributed.state_dict().keys()
        for name, value in ordinary.state_dict().items():
            torch.testing.assert_close(distributed.state_dict()[name], value, rtol=0, atol=0)
        torch.testing.assert_close(distributed(batch), ordinary(batch), rtol=0, atol=0)
    ordinary.load_state_dict(distributed.state_dict(), strict=True)
    distributed.load_state_dict(ordinary.state_dict(), strict=True)


def _assert_same_on_all_ranks(value):
    gathered = [torch.empty_like(value) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, value)
    for peer in gathered:
        torch.testing.assert_close(peer, value, rtol=0, atol=0)


def _check_population_statistics(rank, world_size):
    prior = torch.tensor([[1e6 + 1, -1e6 + 2], [1e6 + 3, -1e6 + 6]], dtype=torch.float64)
    empty = DistributedEmpiricalNormalization(2).double()
    empty.update(prior[:0])
    assert empty.count.item() == 0
    torch.testing.assert_close(empty._mean, torch.zeros(1, 2, dtype=torch.float64))
    torch.testing.assert_close(empty._var, torch.ones(1, 2, dtype=torch.float64))
    old = EmpiricalNormalization(2).double()
    old.update(prior)
    normalizer = DistributedEmpiricalNormalization(2).double()
    normalizer.load_state_dict(old.state_dict(), strict=True)
    batches = [
        [prior + 10 * index if index < 2 else prior[:0] for index in range(world_size)],
        [prior[:0] for _ in range(world_size)],
        [prior[:1] - 4 if index == 0 else prior.repeat(index, 1) + 30 for index in range(world_size)],
    ]
    population = prior
    for round_batches in batches:
        normalizer.update(round_batches[rank])
        population = torch.cat((population, *round_batches))
        assert normalizer.count.item() == population.shape[0]
        torch.testing.assert_close(normalizer._mean, population.mean(0, keepdim=True), rtol=0, atol=1e-9)
        torch.testing.assert_close(normalizer._var, population.var(0, correction=0, keepdim=True), rtol=1e-9, atol=1e-9)
        for value in normalizer.state_dict().values():
            _assert_same_on_all_ranks(value)

    # A global checkpoint contains the historical population only once and can
    # still load into an ordinary single-process RSL-RL model.
    old.load_state_dict(normalizer.state_dict(), strict=True)
    normalizer.eval()
    saved = copy.deepcopy(normalizer.state_dict())
    normalizer.update(prior)
    normalizer.train()
    normalizer.until = int(normalizer.count)
    normalizer.update(prior)
    for name, value in saved.items():
        torch.testing.assert_close(normalizer.state_dict()[name], value, rtol=0, atol=0)

    advantages = [torch.arange(index * 3, dtype=torch.float32) + 5 * index for index in range(world_size)]
    actual = normalize_distributed_advantages(advantages[rank])
    all_advantages = torch.cat(advantages)
    expected = (advantages[rank] - all_advantages.mean()) / (all_advantages.std() + 1e-8)
    torch.testing.assert_close(actual, expected)

    batch_norm = nn.Sequential(nn.BatchNorm1d(2))
    batch_norm(prior.float() + rank * 10)
    canonical = copy.deepcopy(batch_norm.state_dict()) if rank == 0 else None
    synchronize_batch_norm_buffers(batch_norm)
    for name, value in batch_norm.state_dict().items():
        _assert_same_on_all_ranks(value)
        if rank == 0:
            torch.testing.assert_close(value, canonical[name], rtol=0, atol=0)

    # A resumed magnitude normalizer has different historical populations for
    # old state features and newly appended physical magnitudes.
    magnitude = GoalErrorAwareNormalization(4, 2).double()
    magnitude.count.fill_(len(prior))
    magnitude._mean[:, :2] = prior.mean(0, keepdim=True)
    magnitude._var[:, :2] = prior.var(0, correction=0, keepdim=True)
    magnitude._std[:, :2] = magnitude._var[:, :2].sqrt()
    old_population = prior
    new_population = prior[:0]
    for round_batches in batches:
        magnitude.update(torch.cat((round_batches[rank], round_batches[rank] / 1.e6), dim=-1))
        old_population = torch.cat((old_population, *round_batches))
        new_population = torch.cat((new_population, *(batch / 1.e6 for batch in round_batches)))
        assert magnitude.count == len(old_population)
        assert magnitude.goal_error_magnitude_count == len(new_population)
        for columns, population in ((slice(None, 2), old_population), (slice(2, None), new_population)):
            torch.testing.assert_close(magnitude._mean[:, columns], population.mean(0, keepdim=True), atol=1e-9, rtol=1e-9)
            torch.testing.assert_close(magnitude._var[:, columns], population.var(0, correction=0, keepdim=True), atol=1e-9, rtol=1e-9)
        for value in magnitude.state_dict().values():
            _assert_same_on_all_ranks(value)


def _make_distributed_algorithm(rank, world_size, normalize_per_batch):
    torch.manual_seed(51)
    obs = TensorDict({"policy": torch.randn(4, 3) + rank}, [4])
    groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = StdMLPModel(
        obs, groups, "actor", 2, hidden_dims=[8], obs_normalization=True,
        distribution_cfg={"class_name": "rsl_rl.modules:GaussianDistribution", "init_std": 0.35, "std_type": "log"},
    )
    critic = MLPModel(obs, groups, "critic", 1, hidden_dims=[8], obs_normalization=True)
    algorithm = KestrelPPO(
        actor, critic, RolloutStorage("rl", 4, 3, obs, [2], "cpu"),
        num_learning_epochs=2, num_mini_batches=2, learning_rate=3e-4,
        normalize_advantage_per_mini_batch=normalize_per_batch,
        multi_gpu_cfg={"global_rank": rank, "world_size": world_size},
    )
    return algorithm, obs


def _check_real_ppo(rank, world_size, normalize_per_batch):
    algorithm, obs = _make_distributed_algorithm(rank, world_size, normalize_per_batch)
    initial_weight = next(algorithm.actor.parameters()).detach().clone()
    callback_calls = []
    stale_calls = []
    # DDP wires only the pre-update synchronization; the per-step exposure and
    # post-update commit hooks were removed and stale attributes stay unused.
    assert not hasattr(KestrelPPO, "before_act_callback")
    assert not hasattr(KestrelPPO, "after_update_callback")
    algorithm.before_update_callback = lambda: callback_calls.append(algorithm.storage.step)
    algorithm.before_act_callback = lambda: stale_calls.append(("act", algorithm.storage.step))
    algorithm.after_update_callback = lambda: stale_calls.append(("complete", algorithm.storage.step))
    for iteration in range(2):
        torch.manual_seed(80 + rank + iteration)
        with torch.inference_mode():
            for step in range(3):
                action = algorithm.act(obs)
                next_obs = TensorDict({"policy": obs["policy"] + 0.1}, [4])
                rewards = -(action - rank).square().sum(-1)
                algorithm.process_env_step(next_obs, rewards, torch.zeros(4, dtype=torch.bool), {})
                obs = next_obs
            algorithm.compute_returns(obs)
        if not normalize_per_batch:
            raw_local = algorithm.storage.returns - algorithm.storage.values
            gathered = [torch.empty_like(raw_local) for _ in range(world_size)]
            dist.all_gather(gathered, raw_local)
            population = torch.cat(gathered)
            expected = (raw_local - population.mean()) / (population.std() + 1e-8)
            torch.testing.assert_close(algorithm.storage.advantages, expected)
        for model in (algorithm.actor, algorithm.critic):
            assert model.obs_normalizer.count.item() == (iteration + 1) * world_size * 12
        losses = algorithm.update()
        assert not torch.equal(next(algorithm.actor.parameters()), initial_weight)
        assert all(torch.isfinite(torch.tensor(value)) for value in losses.values())
        assert callback_calls == [3] * (iteration + 1)
        assert stale_calls == []
        assert algorithm.normalize_advantage_per_mini_batch is normalize_per_batch
        assert "mini_batch_generator" not in vars(algorithm.storage)
        assert "get_kl_divergence" not in vars(algorithm.actor)
        _assert_same_on_all_ranks(torch.tensor(list(losses.values())))
        _assert_same_on_all_ranks(torch.tensor(algorithm.learning_rate))
        # Only the actor's rate is broadcast; the critic and the std hold their configured rates on every rank.
        rates = [group["lr"] for group in algorithm.optimizer.param_groups]
        assert rates == [algorithm.learning_rate, 3e-4, 3e-4]
        _assert_same_on_all_ranks(torch.tensor(rates, dtype=torch.float64))
        for model in (algorithm.actor, algorithm.critic):
            for value in model.state_dict().values():
                _assert_same_on_all_ranks(value)


def _check_metric_aggregation(rank, world_size):
    algorithm, _ = _make_distributed_algorithm(rank, world_size, False)
    original_update = PPO.update
    values = [torch.tensor([0.002 + 0.01 * rank]), torch.tensor([0.04 + 0.01 * rank])]
    iterator = iter(values)
    algorithm.actor.get_kl_divergence = lambda *args: next(iterator)

    def fake_update(self):
        for _ in values:
            self.actor.get_kl_divergence(None, None)
        return {"value": float(rank + 1)}

    PPO.update = fake_update
    try:
        losses = algorithm.update()
    finally:
        PPO.update = original_update
    assert losses["value"] == pytest.approx((world_size + 1) / 2)
    mean_rank = (world_size - 1) / 2
    assert losses["kl"] == pytest.approx(0.021 + 0.01 * mean_rank)
    assert losses["kl_max"] == pytest.approx(0.04 + 0.01 * mean_rank)
    assert losses["kl_high_fraction"] == 0.5
    assert losses["kl_low_fraction"] == 0.0


def _distributed_worker(rank, world_size, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        _check_population_statistics(rank, world_size)
        _check_real_ppo(rank, world_size, False)
        _check_real_ppo(rank, world_size, True)
        _check_metric_aggregation(rank, world_size)
    finally:
        dist.destroy_process_group()


def test_three_process_pooled_statistics_and_ppo(tmp_path):
    mp.spawn(_distributed_worker, args=(3, str(tmp_path / "gloo")), nprocs=3, join=True)

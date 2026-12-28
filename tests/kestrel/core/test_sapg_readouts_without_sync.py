"""SAPG's per-step reward readouts and the reset's per-block outcome readouts without host synchronizations: the same
metric sums and counts, bit for bit, as the boolean selections they replace, and the sampler readiness untouched (every
block's training lanes feed the sampler, which sets it)."""
from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.core.rl import sapg

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))]


def _bits(tensor):
    return tensor.view({4: torch.int32, 8: torch.int64}[tensor.element_size()])


def _record_step_by_selection(update, rewards):
    """LeaderFollowerUpdate.record_step before: one boolean selection per block."""
    reward = rewards.reshape(-1).double()
    for index in range(update.config.blocks):
        selected = update.layout.train_block == index
        update.metrics.add(f"sapg/reward_block{index}", reward[selected].sum(), selected.sum())


def _record_outcomes_by_selection(update, env_ids, success, terminations=None):
    """LeaderFollowerUpdate.record_outcomes before: the caller's selected episodes, one selection per block and term."""
    blocks = update.layout.train_block[env_ids]
    success = success.double()
    terms = {name: flags.double() for name, flags in (terminations or {}).items() if name != "success"}
    for index in range(update.config.blocks):
        selected = blocks == index
        count = selected.sum()
        update.metrics.add(f"sapg/success_block{index}", success[selected].sum(), count)
        for name, flags in terms.items():
            update.metrics.add(f"sapg/termination_{name}_block{index}", flags[selected].sum(), count)


def _record_block_outcomes_by_selection(term, env, env_ids, monitor):
    """ResetScene._record_block_outcomes before: the valid episodes selected on the host."""
    completed = env.reset_buf[env_ids] & (env.episode_length_buf[env_ids] > 0)
    valid = completed & term._target_outcome_ready[env_ids] & (term._episode_target_slot[env_ids] >= 0)
    manager = env.termination_manager
    success = manager.get_term("success")[env_ids]
    terminations = {name: (manager.get_term(name)[env_ids] & ~success)[valid] for name in manager.active_terms}
    _record_outcomes_by_selection(monitor, env_ids[valid], success[valid], terminations)


def _update(num_envs, device):
    config = sapg.SapgConfig()
    layout = sapg.BlockLayout(num_envs, config, device)
    actor = SimpleNamespace(block_log_std=torch.zeros(config.blocks, 51))  # the FR3 width
    alg = SimpleNamespace(entropy_coef=1.0, normalize_advantage_per_mini_batch=False, actor_loss_mask=None,
                          device=device, actor=actor)
    return sapg.LeaderFollowerUpdate(alg, layout, distributed=False)


def _same_metrics(a, b):
    assert list(a.values) == list(b.values)
    for name in a.values:
        assert torch.equal(_bits(a.values[name]), _bits(b.values[name])), name


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("num_envs", [8, 2048, 8192, 1001])
def test_the_reward_readouts_equal_the_block_selections(device, num_envs):
    fast, reference = _update(num_envs, device), _update(num_envs, device)
    generator = torch.Generator().manual_seed(num_envs)
    for step in range(5):
        rewards = (torch.randn(num_envs, generator=generator) * 10.0 ** (step - 2)).to(device)
        if step == 3:
            rewards = rewards.to(torch.float64)
        fast.record_step(rewards)
        _record_step_by_selection(reference, rewards)
    _same_metrics(fast.metrics, reference.metrics)


@pytest.mark.parametrize("device", DEVICES)
def test_the_reset_block_outcomes_equal_the_host_selections(device):
    from manipulation.tasks.kestrel.core.mdp.reset import ResetScene

    num_envs = 512
    generator = torch.Generator().manual_seed(3)
    fast_update, reference_update = _update(num_envs, device), _update(num_envs, device)
    names = ("success", "time_out", "lift_drop", "object_out_of_bounds", "hand_object_overload")
    ready = torch.rand(num_envs, generator=generator) < 0.7
    slots = torch.randint(-1, 16, (num_envs,), generator=generator)

    def scene():
        term = object.__new__(ResetScene)
        term._update_statistics = True
        term._target_outcome_ready = ready.clone().to(device)
        term._episode_target_slot = slots.to(device)
        return term

    fast_term, reference_term = scene(), scene()
    for _ in range(12):
        flags = {name: (torch.rand(num_envs, generator=generator) < 0.3).to(device) for name in names}
        manager = SimpleNamespace(active_terms=list(flags), get_term=lambda name, flags=flags: flags[name])
        env = SimpleNamespace(reset_buf=(torch.rand(num_envs, generator=generator) < 0.5).to(device),
                              episode_length_buf=torch.randint(0, 3, (num_envs,), generator=generator).to(device),
                              termination_manager=manager)
        count = int(torch.randint(0, num_envs, (1,), generator=generator))
        env_ids = torch.randperm(num_envs, generator=generator)[:count].to(device=device, dtype=torch.int32)
        ResetScene._record_block_outcomes(fast_term, env, env_ids, fast_update)
        _record_block_outcomes_by_selection(reference_term, env, env_ids, reference_update)
        assert torch.equal(fast_term._target_outcome_ready, reference_term._target_outcome_ready)
    _same_metrics(fast_update.metrics, reference_update.metrics)
    assert fast_update.metrics.report(False) == reference_update.metrics.report(False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_the_readouts_do_not_synchronize():
    from manipulation.tasks.kestrel.core.mdp.reset import ResetScene

    update = _update(256, "cuda")
    term = object.__new__(ResetScene)
    term._update_statistics = True
    term._target_outcome_ready = torch.ones(256, dtype=torch.bool, device="cuda")
    term._episode_target_slot = torch.zeros(256, dtype=torch.long, device="cuda")
    flags = {"success": torch.rand(256, device="cuda") < 0.5, "time_out": torch.rand(256, device="cuda") < 0.5}
    manager = SimpleNamespace(active_terms=list(flags), get_term=lambda name: flags[name])
    env = SimpleNamespace(reset_buf=torch.ones(256, dtype=torch.bool, device="cuda"),
                          episode_length_buf=torch.ones(256, dtype=torch.long, device="cuda"), termination_manager=manager)
    ids = torch.arange(0, 256, 3, dtype=torch.int32, device="cuda")
    rewards = torch.randn(256, device="cuda")
    update.record_step(rewards)
    ResetScene._record_block_outcomes(term, env, ids, update)
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        update.record_step(rewards)
        ResetScene._record_block_outcomes(term, env, ids, update)
    finally:
        torch.cuda.set_sync_debug_mode(previous)

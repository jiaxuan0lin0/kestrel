"""The settled-wrap reset's start-kind monitor adds every ending episode (the unselected ones as +0.0) instead of
selecting them on the host: the decayed monitor is the same, bit for bit."""
from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.core.mdp.reset import ResetScene
from manipulation.tasks.kestrel.core.mdp.settled_wrap import SettledWrapReset

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))]


def _monitor_by_selection(term, env, env_ids):
    """SettledWrapReset._record_target_outcomes' monitor before: the selected rows only."""
    completed = env.reset_buf[env_ids] & (env.episode_length_buf[env_ids] > 0)
    slots = term._episode_target_slot[env_ids]
    valid = completed & term._target_outcome_ready[env_ids] & (slots >= 0)
    success = env.termination_manager.get_term("success")[env_ids].to(torch.float64)
    wrap = term.contact_start[env_ids]
    term._start_monitor.mul_(term._start_monitor_decay)
    for kind, mask in ((0, valid & wrap), (1, valid & ~wrap)):
        term._start_monitor[kind, 0].index_add_(0, slots[mask], torch.ones_like(success[mask]))
        term._start_monitor[kind, 1].index_add_(0, slots[mask], success[mask])


@pytest.mark.parametrize("device", DEVICES)
def test_the_start_monitor_equals_the_selected_sums(device, monkeypatch):
    monkeypatch.setattr(ResetScene, "_record_target_outcomes", lambda self, env, env_ids: None)
    num_envs, targets = 300, 13
    generator = torch.Generator().manual_seed(4)

    def term():
        reset = object.__new__(SettledWrapReset)
        reset._update_statistics = True
        reset._start_monitor = torch.zeros(2, 2, targets, dtype=torch.float64, device=device)
        reset._start_monitor_decay = 1.0 - (1.0 / 60.0) / 50.0
        return reset

    fast, reference = term(), term()
    for step in range(200):
        slots = torch.randint(-1, targets, (num_envs,), generator=generator).to(device)
        ready = (torch.rand(num_envs, generator=generator) < 0.8).to(device)
        wrap = (torch.rand(num_envs, generator=generator) < 0.5).to(device)
        for reset in (fast, reference):
            reset._episode_target_slot, reset._target_outcome_ready, reset.contact_start = slots, ready, wrap
        success = (torch.rand(num_envs, generator=generator) < 0.4).to(device)
        manager = SimpleNamespace(get_term=lambda name, success=success: success)
        env = SimpleNamespace(reset_buf=(torch.rand(num_envs, generator=generator) < 0.3).to(device),
                              episode_length_buf=torch.randint(0, 2, (num_envs,), generator=generator).to(device),
                              termination_manager=manager)
        count = int(torch.randint(0, num_envs, (1,), generator=generator))
        env_ids = torch.randperm(num_envs, generator=generator)[:count].to(device=device, dtype=torch.int32)
        SettledWrapReset._record_target_outcomes(fast, env, env_ids)
        if count:
            _monitor_by_selection(reference, env, env_ids)
        assert torch.equal(fast._start_monitor.view(torch.int64), reference._start_monitor.view(torch.int64)), step
    assert fast._start_monitor.sum() > 0

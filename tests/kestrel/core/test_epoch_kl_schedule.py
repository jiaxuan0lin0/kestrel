"""agent.algorithm.kl_schedule (12-10): "epoch_mean" = rl_games' AdaptiveScheduler (schedule_type "standard", as
SimToolReal uses it) - the actor's rate starts at epoch_start_learning_rate, is held through each epoch, and after each
epoch moves x1.5 / /1.5 on the epoch's mean minibatch KL (averaged over the ranks) against epoch_kl_threshold, within
[epoch_min_learning_rate, epoch_max_learning_rate] and the ceiling; the actor's LSTM decay group follows it, the critic
and the std keep their fixed rates. "minibatch" (default) is rsl_rl's rule, unchanged."""
from __future__ import annotations

import sys
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from manipulation.tasks.kestrel.core.rl.runner_cfg import RunnerCfg
from tests.kestrel.core.test_sapg_block_std_vector import _alg, _train

STD_RATE = 1e-4
EPOCHS, MINI_BATCHES = 3, 2


def _epoch_alg(*, decay=0.0, **ppo):
    alg, layout = _alg(epochs=EPOCHS, mini_batches=MINI_BATCHES, std_learning_rate=STD_RATE, kl_schedule="epoch_mean",
                       **ppo)
    alg.configure_lstm_weight_decay(actor=decay, critic=0.0)
    return alg, layout


def _recorded_update(alg, layout, rank=0):
    """One update with every minibatch's KL mean (this rank's) and every optimizer step's group rates recorded."""
    kls, steps = [], []
    original = alg.actor.get_kl_divergence

    def recording(*args, **kwargs):
        kl = original(*args, **kwargs)
        kls.append(kl.detach().mean())
        return kl

    alg.actor.get_kl_divergence = recording
    hook = alg.optimizer.register_step_pre_hook(  # after the fixed-rate hook: the rates each step uses
        lambda optimizer, args, kwargs: steps.append({g["name"]: g["lr"] for g in optimizer.param_groups}))
    try:
        result = _train(alg, layout, rank)
    finally:
        hook.remove()
        del alg.actor.get_kl_divergence
    return kls, steps, result


def _expected(start, epoch_means, alg):
    """rl_games' AdaptiveScheduler.update after each epoch (then the ceiling): the rate of every epoch and the last."""
    settings, rate, held = alg.epoch_schedule, start, []
    for kl in epoch_means:
        held.append(rate)
        if kl > 2.0 * settings["kl_threshold"]:
            rate = max(rate / 1.5, settings["min_learning_rate"])
        elif kl < 0.5 * settings["kl_threshold"]:
            rate = min(rate * 1.5, settings["max_learning_rate"])
        if alg.learning_rate_ceiling is not None:
            rate = min(rate, alg.learning_rate_ceiling)
    return held, rate


def _epoch_means(kls):
    return [float(torch.stack(kls[e * MINI_BATCHES:(e + 1) * MINI_BATCHES]).to(torch.float64).mean())
            for e in range(EPOCHS)]


def test_the_default_is_rsl_rl_per_minibatch_rule_and_the_configuration_carries_the_rl_games_settings():
    alg, _ = _alg()
    assert alg.kl_schedule == "minibatch" and alg.kl_schedule_contract() == {"kind": "minibatch"}
    assert alg.learning_rate == 3e-4 and not alg._learning_rate_frozen
    algorithm = RunnerCfg().algorithm.to_dict()
    assert {key: algorithm[key] for key in ("kl_schedule", "epoch_kl_threshold", "epoch_start_learning_rate",
                                            "epoch_min_learning_rate", "epoch_max_learning_rate")} == {
        "kl_schedule": "minibatch", "epoch_kl_threshold": 0.016, "epoch_start_learning_rate": 1e-4,
        "epoch_min_learning_rate": 1e-6, "epoch_max_learning_rate": 1e-2}


def test_epoch_mean_starts_the_actor_at_its_own_rate_and_the_critic_keeps_learning_rate():
    alg, _ = _epoch_alg(decay=0.15)
    assert {g["name"]: g["lr"] for g in alg.optimizer.param_groups} == {
        "actor": 1e-4, "critic": 3e-4, "std": STD_RATE, "actor_lstm": 1e-4}
    contract = alg.kl_schedule_contract()
    assert contract["kind"] == "epoch_mean" and contract["kl_threshold"] == 0.016
    assert (contract["start_learning_rate"], contract["min_learning_rate"], contract["max_learning_rate"]) == (1e-4, 1e-6, 1e-2)


@pytest.mark.parametrize("settings", [
    {},  # rl_games' values
    {"epoch_kl_threshold": 1e-12},  # every epoch above twice it: /1.5
    {"epoch_kl_threshold": 1e12},  # every epoch below half of it: x1.5
    {"epoch_kl_threshold": 1e-12, "epoch_min_learning_rate": 8e-5},  # the lower bound
    {"epoch_kl_threshold": 1e12, "epoch_max_learning_rate": 1.6e-4},  # the upper bound
    {"epoch_kl_threshold": 1e12, "learning_rate_ceiling": 2e-4},  # the ceiling over the bound
])
def test_the_rate_is_held_within_each_epoch_and_moves_by_the_epoch_mean_kl(settings):
    alg, layout = _epoch_alg(decay=0.15, **settings)
    start = alg.learning_rate
    for _ in range(2):  # the second update starts at the first one's last rate
        kls, steps, result = _recorded_update(alg, layout)
        assert len(kls) == len(steps) == EPOCHS * MINI_BATCHES
        held, last = _expected(start, _epoch_means(kls), alg)
        assert [step["actor"] for step in steps] == [rate for rate in held for _ in range(MINI_BATCHES)]
        assert all(step["actor_lstm"] == step["actor"] and step["critic"] == alg.critic_learning_rate and step["std"] == STD_RATE
                   for step in steps)
        assert alg.learning_rate == result["lr"] == last
        assert result["losses"]["learning_rate"] == last if "learning_rate" in result["losses"] else True
        # The rows' KL sum over their count in float64 (equal minibatches: the mean of the float32 minibatch means).
        assert result["losses"]["kl_epoch_last"] == pytest.approx(_epoch_means(kls)[-1], rel=1e-6)
        start = last
    if "epoch_min_learning_rate" in settings:
        assert last == 8e-5
    if "epoch_max_learning_rate" in settings:
        assert last == 1.6e-4
    if "learning_rate_ceiling" in settings:
        assert last == 2e-4


@pytest.mark.parametrize("bad", [{"kl_schedule": "epoch"}, {"epoch_kl_threshold": 0.0}, {"epoch_start_learning_rate": True},
                                 {"epoch_min_learning_rate": 1e-2, "epoch_max_learning_rate": 1e-3},
                                 {"kl_schedule": "epoch_mean", "schedule": "fixed"}])
def test_invalid_schedule_settings_raise(bad):
    with pytest.raises(ValueError, match="kl_schedule|epoch_"):
        _alg(**bad)


def test_the_cli_selects_the_epoch_rule(monkeypatch):
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from manipulation.tasks.kestrel.registry import register_gym_tasks

    register_gym_tasks()
    monkeypatch.setattr(sys, "argv", ["kl-schedule-check", "agent.algorithm.kl_schedule=epoch_mean"])
    _, override = resolve_task_config("Isaac-Kestrel-FR3-H22-v0", "rsl_rl_cfg_entry_point")
    assert override.algorithm.kl_schedule == "epoch_mean" and override.algorithm.learning_rate == 3e-4


# ------------------------------------------------------------------------------------------- two CPU (Gloo) ranks
def _check_two_ranks(rank):
    alg, layout = _alg(epochs=EPOCHS, mini_batches=MINI_BATCHES, std_learning_rate=STD_RATE, kl_schedule="epoch_mean",
                       multi_gpu_cfg={"global_rank": rank, "world_size": 2})
    alg.configure_lstm_weight_decay(actor=0.15, critic=0.0)
    start = alg.learning_rate
    for update in range(2):
        kls, steps, _ = _recorded_update(alg, layout, rank + 2 * update)
        local = torch.tensor(_epoch_means(kls), dtype=torch.float64)
        parts = [torch.empty_like(local) for _ in range(2)]
        dist.all_gather(parts, local)
        means = (parts[0] + parts[1]) / 2  # the epoch means of both ranks' minibatches
        held, last = _expected(start, means.tolist(), alg)
        assert [step["actor"] for step in steps] == [rate for rate in held for _ in range(MINI_BATCHES)]
        assert alg.learning_rate == last
        rates = torch.tensor([g["lr"] for g in alg.optimizer.param_groups], dtype=torch.float64)
        gathered = [torch.empty_like(rates) for _ in range(2)]
        dist.all_gather(gathered, rates)
        assert torch.equal(gathered[0], gathered[1])
        start = last


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=300))
    try:
        _check_two_ranks(rank)
    finally:
        dist.destroy_process_group()


def test_two_ranks_move_the_rate_on_the_mean_of_both_ranks_epoch_kls(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path / "gloo"),), nprocs=2, join=True)

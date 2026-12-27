"""The actor's exploration std vector in its own Adam group at its own fixed step size (agent.algorithm.
std_learning_rate): the KL-adaptive schedule, its ceiling and its multi-GPU broadcast set only the actor's mean group,
the critic and the std keep their configured rates, a resume takes them from the current configuration, and with equal
rates the three groups step exactly as one group did."""
from __future__ import annotations

import copy
import math
import sys
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

import manipulation.tasks.kestrel.core.rl.model.model as models
from manipulation.tasks.kestrel.core.checkpoint import store
from manipulation.tasks.kestrel.core.checkpoint.schema import (
    INFOS_KEY,
    IncompatibleCheckpoint,
    read_header,
)
from manipulation.tasks.kestrel.core.rl.ppo import KestrelPPO
from manipulation.tasks.kestrel.core.rl.runner_cfg import RunnerCfg
from tests.kestrel.core.test_sapg_block_std_vector import _alg, _forward, _single, _train

STD_RATE = 1e-4  # distinct from the critic's 3e-4 and from every rate the actor's schedule reaches here


def _groups(alg):
    return {group["name"]: group for group in alg.optimizer.param_groups}


def _first_step_gradients(alg):
    """A likelihood + entropy gradient on every block's std row and on the mean path (the D2 recipe's actor)."""
    actor = alg.actor
    _forward(actor, [0, 1, 2, 3])
    alg.optimizer.zero_grad()
    log_prob = actor.get_output_log_prob(actor.distribution.sample())
    (actor.output_entropy.sum() + log_prob.sum()).backward()


# ----------------------------------------------------------------------------------------------- group membership
def test_the_std_group_holds_exactly_the_std_vector_and_the_split_head_stays_outside():
    alg, _ = _alg()
    actor, critic = alg.actor, alg.critic
    assert KestrelPPO.OPTIMIZER_GROUPS == ("actor", "critic", "std")
    assert [group["name"] for group in alg.optimizer.param_groups] == list(KestrelPPO.OPTIMIZER_GROUPS)
    groups = _groups(alg)
    assert actor.exploration_std_parameters() == (actor.block_log_std,) and critic.exploration_std_parameters() == ()
    assert len(groups["std"]["params"]) == 1 and groups["std"]["params"][0] is actor.block_log_std
    assert all(p is not actor.block_log_std for p in groups["actor"]["params"])
    split = {id(p) for p in actor.split_head.parameters()}
    held = [id(p) for group in alg.optimizer.param_groups for p in group["params"]]
    assert len(held) == len(set(held)) and not split & set(held)
    # Every other actor parameter (in its order) is in the actor group, every critic parameter in the critic group.
    assert [id(p) for p in groups["actor"]["params"]] == [
        id(p) for p in actor.parameters() if id(p) not in split and p is not actor.block_log_std]
    assert [id(p) for p in groups["critic"]["params"]] == [id(p) for p in critic.parameters()]
    # The single-policy actor (Grasp, PoseSearch) names its one vector the same way.
    single, _ = _single()
    assert single.exploration_std_parameters() == (single.block_log_std,)


def test_ppo_refuses_an_actor_that_names_no_std():
    obs = TensorDict({"policy": torch.randn(4, 3)}, [4])
    groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = MLPModel(obs, groups, "actor", 2, hidden_dims=[8],
                     distribution_cfg={"class_name": "rsl_rl.modules:GaussianDistribution", "init_std": 0.35,
                                       "std_type": "log"})
    critic = MLPModel(obs, groups, "critic", 1, hidden_dims=[8])
    with pytest.raises(ValueError, match="exploration_std_parameters"):
        KestrelPPO(actor, critic, RolloutStorage("rl", 4, 2, obs, [2], "cpu"), learning_rate=3e-4)
    actor.exploration_std_parameters = lambda: ()
    with pytest.raises(ValueError, match="empty"):
        KestrelPPO(actor, critic, RolloutStorage("rl", 4, 2, obs, [2], "cpu"), learning_rate=3e-4)


# ------------------------------------------------------------------------------------------------------------ rates
def test_after_the_schedule_moves_the_rate_one_step_uses_the_three_rates_and_adams_first_step_shows_them():
    """The schedule's write into every group (upstream) is undone for the critic and the std before the step; Adam's
    first step is lr * sign(g), so the std moves by exactly its own rate and a mean weight by the actor's."""
    alg, _ = _alg(std_learning_rate=STD_RATE)
    actor = alg.actor
    groups = _groups(alg)
    _first_step_gradients(alg)
    std_before, std_grad = actor.block_log_std.detach().clone(), actor.block_log_std.grad.detach().clone()
    mean = [p for p in groups["actor"]["params"] if p.grad is not None and float(p.grad.abs().max()) > 1e-3]
    assert mean
    mean_before, mean_grads = [p.detach().clone() for p in mean], [p.grad.detach().clone() for p in mean]
    alg.learning_rate = 7.5e-4
    for group in alg.optimizer.param_groups:  # what upstream's adaptive schedule does before each step
        group["lr"] = alg.learning_rate
    alg.optimizer.step()
    assert [group["lr"] for group in alg.optimizer.param_groups] == [7.5e-4, 3e-4, STD_RATE]
    moved = actor.block_log_std.detach() - std_before
    signal = std_grad.abs() > 1e-4  # Adam's eps (1e-8) is negligible against these gradients
    assert int(signal.sum()) > 0.9 * std_grad.numel()
    torch.testing.assert_close(moved[signal], -STD_RATE * std_grad.sign()[signal], rtol=1e-3, atol=0)
    assert bool((moved[std_grad == 0] == 0).all())
    for parameter, before, grad in zip(mean, mean_before, mean_grads, strict=True):
        selected = grad.abs() > 1e-4
        torch.testing.assert_close((parameter.detach() - before)[selected], -7.5e-4 * grad.sign()[selected],
                                   rtol=1e-3, atol=0)


def test_a_real_adaptive_update_keeps_the_critic_and_std_rates_and_logs_them():
    alg, layout = _alg(std_learning_rate=STD_RATE)
    before = alg.actor.block_log_std.detach().clone()
    result = _train(alg, layout)
    assert alg.learning_rate != 3e-4, "the schedule acted on this update"
    assert [group["lr"] for group in alg.optimizer.param_groups] == [alg.learning_rate, 3e-4, STD_RATE]
    assert result["losses"]["std_learning_rate"] == STD_RATE and result["losses"]["critic_learning_rate"] == 3e-4
    # 1 epoch x 2 minibatches: each element moves by at most about 2 x its own rate (Adam's second bias-corrected step
    # exceeds the rate by up to ~0.1 % for nearly equal consecutive gradients, hence the 2e-3 margin).
    assert float((alg.actor.block_log_std.detach() - before).abs().max()) <= 2 * STD_RATE * (1 + 2e-3)


def test_the_learning_rate_ceiling_caps_only_the_actor_group():
    alg, _ = _alg(std_learning_rate=2e-3, learning_rate_ceiling=1e-3)
    _first_step_gradients(alg)
    alg.learning_rate = 1e-2
    for group in alg.optimizer.param_groups:
        group["lr"] = alg.learning_rate
    alg.optimizer.step()
    assert [group["lr"] for group in alg.optimizer.param_groups] == [1e-3, 3e-4, 2e-3]


def test_equal_rates_and_a_fixed_schedule_step_bit_for_bit_like_the_one_group_adam():
    """The change is only the rate: with actor = critic = std rate, k steps of the three groups equal a single-group
    Adam over the same parameters (the old order: actor without the split head, then critic) and gradients."""
    alg, _ = _alg(schedule="fixed", std_learning_rate=3e-4)
    split = {id(p) for p in alg.actor.split_head.parameters()}
    live = [p for p in alg.actor.parameters() if id(p) not in split] + list(alg.critic.parameters())
    reference = [p.detach().clone().requires_grad_(True) for p in live]
    single = torch.optim.Adam(reference, lr=3e-4)
    generator = torch.Generator().manual_seed(7)
    for _ in range(5):
        for p, q in zip(live, reference, strict=True):
            grad = torch.randn(p.shape, generator=generator)
            p.grad, q.grad = grad.clone(), grad.clone()
        alg.optimizer.step()
        single.step()
        for p, q in zip(live, reference, strict=True):
            assert torch.equal(p.detach(), q.detach())
    assert [group["lr"] for group in alg.optimizer.param_groups] == [3e-4, 3e-4, 3e-4]


# ------------------------------------------------------------------------------------------------------- checkpoints
def test_resume_restores_the_std_moments_and_takes_the_configured_std_rate(capsys):
    source, layout = _alg(std_learning_rate=STD_RATE)
    _train(source, layout)
    saved = copy.deepcopy(source.save())
    assert [group["name"] for group in saved["optimizer_state_dict"]["param_groups"]] == ["actor", "critic", "std"]
    saved["optimizer_state_dict"]["param_groups"][2]["lr"] = 5e-4  # saved under another configuration
    target, _ = _alg(std_learning_rate=2e-4)
    capsys.readouterr()
    target.load(copy.deepcopy(saved), None, True)
    assert [group["lr"] for group in target.optimizer.param_groups] == [source.learning_rate, 3e-4, 2e-4]
    assert target.learning_rate == source.learning_rate
    assert "std learning_rate=0.0002 (configured, fixed)" in capsys.readouterr().out
    vector, origin = target.actor.block_log_std, source.actor.block_log_std
    assert torch.equal(vector, origin)
    moments, original = target.optimizer.state[vector], source.optimizer.state[origin]
    assert set(moments) == set(original) == {"step", "exp_avg", "exp_avg_sq"}
    assert float(original["exp_avg"].abs().sum()) > 0.0
    for key in moments:
        assert torch.equal(moments[key], original[key]), key
    # The next step continues from the restored moments at the configured rate.
    _first_step_gradients(target)
    target.optimizer.step()
    assert target.optimizer.param_groups[2]["lr"] == 2e-4


def test_with_the_std_following_the_actor_the_start_up_and_restore_lines_report_the_actors_rate(capsys):
    source, layout = _alg(std_learning_rate=STD_RATE)
    _train(source, layout)
    saved = copy.deepcopy(source.save())
    target, _ = _alg(std_learning_rate=2e-4)
    target.configure_std_rate_follows_actor(True)
    follows = "std learning_rate=the actor's adaptive rate (std_rate_follows_actor; now {:.6g})"
    summary = target.learning_rate_summary()
    assert follows.format(target.learning_rate) in summary and "std learning_rate=0.0002" not in summary
    capsys.readouterr()
    target.load(saved, None, True)
    out = capsys.readouterr().out
    assert follows.format(source.learning_rate) in out and "std learning_rate=0.0002" not in out
    assert target.optimizer.param_groups[2]["lr"] == source.learning_rate


def test_an_optimizer_with_the_two_old_groups_is_refused_before_any_state_moves():
    source, _ = _alg()
    actor, critic = source.actor, source.critic
    split = {id(p) for p in actor.split_head.parameters()}
    old = torch.optim.Adam([{"params": [p for p in actor.parameters() if id(p) not in split], "name": "actor"},
                            {"params": list(critic.parameters()), "name": "critic"}], lr=3e-4)
    saved = {**copy.deepcopy(source.save()), "optimizer_state_dict": old.state_dict()}
    target, _ = _alg()
    with torch.no_grad():
        target.actor.block_log_std.add_(0.5)
    before = copy.deepcopy(target.actor.state_dict())
    with pytest.raises(IncompatibleCheckpoint, match=r"groups \['actor', 'critic', 'std'\]; got \['actor', 'critic'\]"):
        target.load(saved, None, True)
    for key, value in before.items():
        assert torch.equal(target.actor.state_dict()[key], value), key
    # Schema 20 (the two-group layout) is refused at the header already.
    payload = store.payload({"actor_state_dict": {}, "critic_state_dict": {}, "optimizer_state_dict": {}}, 3,
                            "kestrel", {"shared": {}, "stage": {}, "training": {}},
                            {"target_sampler": {}}, [], {})
    payload["infos"][INFOS_KEY]["schema_version"] = 20
    with pytest.raises(IncompatibleCheckpoint, match="schema 20 checkpoints"):
        read_header(payload)


# ---------------------------------------------------------------------------------------------------- configuration
@pytest.mark.parametrize("value", [0, 0.0, -1e-4, math.nan, math.inf, None, True, "3e-4"])
def test_an_invalid_std_learning_rate_raises(value):
    with pytest.raises(ValueError, match="std_learning_rate"):
        _alg(std_learning_rate=value)


def test_the_configuration_default_reaches_ppo_and_a_cli_override_wins(monkeypatch):
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from manipulation.tasks.kestrel.registry import register_gym_tasks

    cfg = RunnerCfg()
    assert cfg.algorithm.std_learning_rate == 3e-4 and cfg.algorithm.to_dict()["std_learning_rate"] == 3e-4
    alg, _ = _alg()
    assert alg.std_learning_rate == 3e-4, "the constructor default equals the configuration default"
    register_gym_tasks()
    task = "Isaac-Kestrel-FR3-H22-v0"
    monkeypatch.setattr(sys, "argv", ["std-lr-config-check"])
    _, default = resolve_task_config(task, "rsl_rl_cfg_entry_point")
    assert default.algorithm.std_learning_rate == 3e-4
    monkeypatch.setattr(sys, "argv", ["std-lr-config-check", "agent.algorithm.std_learning_rate=0.0001"])
    _, override = resolve_task_config(task, "rsl_rl_cfg_entry_point")
    assert override.algorithm.std_learning_rate == 1e-4
    assert override.algorithm.learning_rate == 3e-4 and override.algorithm.schedule == "adaptive"


# ------------------------------------------------------------------------------------------- two CPU (Gloo) ranks
def _gather(value):
    parts = [torch.empty_like(value) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, value.contiguous())
    return parts


def _check_two_ranks(rank):
    alg, layout = _alg(multi_gpu_cfg={"global_rank": rank, "world_size": 2}, std_learning_rate=STD_RATE)
    for update in range(2):
        _train(alg, layout, rank + 2 * update)
        rates = torch.tensor([group["lr"] for group in alg.optimizer.param_groups], dtype=torch.float64)
        assert rates.tolist() == [alg.learning_rate, 3e-4, STD_RATE]
        mine, theirs = _gather(rates)
        assert torch.equal(mine, theirs)
        for value in (alg.actor.block_log_std.detach(), *alg.actor.state_dict().values()):
            mine, theirs = _gather(value)
            assert torch.equal(mine, theirs)


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=300))
    try:
        _check_two_ranks(rank)
    finally:
        dist.destroy_process_group()


def test_two_ranks_broadcast_only_the_actor_rate_and_keep_one_std_vector(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path / "gloo"),), nprocs=2, join=True)


# ------------------------------------------------------------------------------------------------ LSTM weight decay
ACTOR_DECAY, CRITIC_DECAY = 0.05, 0.02


def _lstm_matrices(model):
    return [model.lstm.weight_ih_l0, model.lstm.weight_hh_l0]


def test_zero_decay_changes_nothing_and_a_decay_moves_exactly_that_roles_lstm_matrices():
    alg, _ = _alg()
    before = {group["name"]: [id(p) for p in group["params"]] for group in alg.optimizer.param_groups}
    alg.configure_lstm_weight_decay(actor=0.0, critic=0.0)
    assert {group["name"]: [id(p) for p in group["params"]] for group in alg.optimizer.param_groups} == before
    assert alg.OPTIMIZER_GROUPS == ("actor", "critic", "std")
    assert alg.lstm_weight_decay_contract() == {"actor": 0.0, "critic": 0.0}
    # The first run's setting (research 12-10): the actor's LSTM only; the critic's group stays as it is.
    alg.configure_lstm_weight_decay(actor=ACTOR_DECAY, critic=0.0)
    assert [group["name"] for group in alg.optimizer.param_groups] == list(alg.OPTIMIZER_GROUPS) == [
        "actor", "critic", "std", "actor_lstm"]
    groups = _groups(alg)
    decayed = [id(p) for p in _lstm_matrices(alg.actor)]
    assert [id(p) for p in groups["actor_lstm"]["params"]] == decayed
    assert [id(p) for p in groups["actor"]["params"]] == [i for i in before["actor"] if i not in decayed]
    assert [id(p) for p in groups["critic"]["params"]] == before["critic"]
    assert {name: group["weight_decay"] for name, group in groups.items()} == {
        "actor": 0, "critic": 0, "std": 0, "actor_lstm": ACTOR_DECAY}
    held = [id(p) for group in alg.optimizer.param_groups for p in group["params"]]
    assert len(held) == len(set(held)) == sum(len(ids) for ids in before.values())
    assert alg.lstm_weight_decay_contract()["actor"] == ACTOR_DECAY
    with pytest.raises(RuntimeError, match="configured once"):
        alg.configure_lstm_weight_decay(actor=ACTOR_DECAY, critic=0.0)
    both, _ = _alg()
    both.configure_lstm_weight_decay(actor=ACTOR_DECAY, critic=CRITIC_DECAY)
    assert [group["name"] for group in both.optimizer.param_groups] == [
        "actor", "critic", "std", "actor_lstm", "critic_lstm"]
    assert [id(p) for p in _groups(both)["critic_lstm"]["params"]] == [id(p) for p in _lstm_matrices(both.critic)]
    for value in (-1e-3, float("nan"), True):
        with pytest.raises(ValueError, match="lstm_weight_decay"):
            _alg()[0].configure_lstm_weight_decay(actor=value, critic=0.0)
        with pytest.raises(ValueError, match="lstm_weight_decay"):
            _alg()[0].configure_lstm_weight_decay(actor=0.0, critic=value)


def test_the_lstm_matrices_decay_decoupled_at_their_groups_current_rates():
    """W <- W - lr * lambda * W - lr * adam_step: Adam's first step is g / (|g| + eps); the actor's LSTM at the actor's
    (scheduled) rate and its decay, the critic's at the critic's fixed rate and its own decay, every other parameter
    without decay (to float32 rounding, a few ulps; the decay terms themselves are ~1e-6 here)."""
    alg, _ = _alg(std_learning_rate=STD_RATE)
    alg.configure_lstm_weight_decay(actor=ACTOR_DECAY, critic=CRITIC_DECAY)
    generator = torch.Generator().manual_seed(7)
    for group in alg.optimizer.param_groups:
        for p in group["params"]:
            p.grad = torch.randn(p.shape, generator=generator)
    checked = {(role, kind): (_lstm_matrices(model) if kind == "lstm" else [model.mlp[0].weight])
               for role, model in (("actor", alg.actor), ("critic", alg.critic)) for kind in ("lstm", "mlp")}
    before = {key: [(p.detach().clone(), p.grad.clone()) for p in params] for key, params in checked.items()}
    alg.learning_rate = 7.5e-4
    for group in alg.optimizer.param_groups:  # what upstream's adaptive schedule does before each step
        group["lr"] = alg.learning_rate
    alg.optimizer.step()
    assert {group["name"]: group["lr"] for group in alg.optimizer.param_groups} == {
        "actor": 7.5e-4, "critic": 3e-4, "std": STD_RATE, "actor_lstm": 7.5e-4, "critic_lstm": 3e-4}
    for (role, kind), params in checked.items():
        rate = 7.5e-4 if role == "actor" else 3e-4
        decay = 0.0 if kind == "mlp" else (ACTOR_DECAY if role == "actor" else CRITIC_DECAY)
        for p, (w, g) in zip(params, before[(role, kind)], strict=True):
            torch.testing.assert_close(p.detach(), w - rate * decay * w - rate * g / (g.abs() + 1e-8), rtol=0, atol=3e-8)


def test_lstm_weight_decay_updates_resume_and_refuse_the_other_group_layout():
    source, layout = _alg(std_learning_rate=STD_RATE)
    source.configure_lstm_weight_decay(actor=ACTOR_DECAY, critic=0.0)
    _train(source, layout)
    assert [group["lr"] for group in source.optimizer.param_groups] == [
        source.learning_rate, 3e-4, STD_RATE, source.learning_rate]
    saved = copy.deepcopy(source.save())
    target, _ = _alg(std_learning_rate=STD_RATE)
    target.configure_lstm_weight_decay(actor=ACTOR_DECAY, critic=0.0)
    target.load(copy.deepcopy(saved), None, True)
    for mine, theirs in zip(target.optimizer.state_dict()["state"].values(),
                            saved["optimizer_state_dict"]["state"].values(), strict=True):
        for key in mine:
            assert torch.equal(torch.as_tensor(mine[key]), torch.as_tensor(theirs[key]))
    assert [group["weight_decay"] for group in target.optimizer.param_groups] == [0, 0, 0, ACTOR_DECAY]
    with pytest.raises(IncompatibleCheckpoint, match="groups"):
        _alg(std_learning_rate=STD_RATE)[0].load(copy.deepcopy(saved), None, True)
    plain, plain_layout = _alg(std_learning_rate=STD_RATE)
    _train(plain, plain_layout)
    decayed, _ = _alg(std_learning_rate=STD_RATE)
    decayed.configure_lstm_weight_decay(actor=ACTOR_DECAY, critic=0.0)
    with pytest.raises(IncompatibleCheckpoint, match="groups"):
        decayed.load(copy.deepcopy(plain.save()), None, True)


# --------------------------------------------------------------------------------------------------- LSTM norm cap
CAP = 2.0


def _radii(lstm):
    return [CAP * math.sqrt(matrix.numel() / (3.0 * lstm.hidden_size)) for matrix in (lstm.weight_ih_l0, lstm.weight_hh_l0)]


def test_the_norm_cap_projects_the_actors_lstm_matrices_after_a_step_and_changes_nothing_else():
    alg, _ = _alg()
    before = {group["name"]: [id(p) for p in group["params"]] for group in alg.optimizer.param_groups}
    alg.configure_lstm_norm_cap(0.0)
    assert {group["name"]: [id(p) for p in group["params"]] for group in alg.optimizer.param_groups} == before
    assert alg.lstm_norm_cap_contract() is None and alg.OPTIMIZER_GROUPS == ("actor", "critic", "std")
    alg.configure_lstm_norm_cap(CAP)
    groups = _groups(alg)
    assert list(groups) == list(alg.OPTIMIZER_GROUPS) == ["actor", "critic", "std", "actor_lstm"]
    ih, hh = _lstm_matrices(alg.actor)
    assert [id(p) for p in groups["actor_lstm"]["params"]] == [id(ih), id(hh)] and groups["actor_lstm"]["weight_decay"] == 0
    radius_ih, radius_hh = _radii(alg.actor.lstm)
    assert alg.lstm_norm_cap_contract()["actor_frobenius_radius"] == {"weight_ih_l0": radius_ih, "weight_hh_l0": radius_hh}
    # The initialization itself (U(-1/sqrt(H), 1/sqrt(H))) is at one nominal norm, inside the ball.
    assert abs(float(ih.norm()) * CAP / radius_ih - 1) < 0.05 and abs(float(hh.norm()) * CAP / radius_hh - 1) < 0.05
    with torch.no_grad():  # the input matrix beyond its ball, the recurrent one well inside
        ih.mul_(1.5 * radius_ih / ih.norm())
        hh.mul_(0.5 * radius_hh / hh.norm())
    generator = torch.Generator().manual_seed(7)
    for group in alg.optimizer.param_groups:
        for p in group["params"]:
            p.grad = torch.randn(p.shape, generator=generator)
    others = [alg.actor.mlp[0].weight, *_lstm_matrices(alg.critic), alg.actor.lstm.bias_ih_l0]
    start = {id(p): (p.detach().clone(), p.grad.clone()) for p in (ih, hh, *others)}
    alg.learning_rate = 7.5e-4
    for group in alg.optimizer.param_groups:
        group["lr"] = alg.learning_rate
    alg.optimizer.step()

    def adam(p, rate):  # Adam's first step
        w, g = start[id(p)]
        return w - rate * g / (g.abs() + 1e-8)

    stepped = adam(ih, 7.5e-4)
    torch.testing.assert_close(ih.detach(), stepped * (radius_ih / stepped.norm()), rtol=0, atol=1e-7)
    assert abs(float(ih.norm()) / radius_ih - 1) < 1e-6
    torch.testing.assert_close(hh.detach(), adam(hh, 7.5e-4), rtol=0, atol=3e-8)  # inside: Adam's step as it is
    for p, rate in zip(others, (7.5e-4, 3e-4, 3e-4, 7.5e-4), strict=True):
        torch.testing.assert_close(p.detach(), adam(p, rate), rtol=0, atol=3e-8)
    # The projection moves the parameter only: Adam's moments are those of the gradient.
    for p in (ih, hh):
        state, gradient = alg.optimizer.state[p], start[id(p)][1]
        torch.testing.assert_close(state["exp_avg"], 0.1 * gradient)
        torch.testing.assert_close(state["exp_avg_sq"], 0.001 * gradient * gradient)
    with pytest.raises(RuntimeError, match="configured once"):
        alg.configure_lstm_norm_cap(CAP)
    for value in (-1.0, float("nan"), True):
        with pytest.raises(ValueError, match="actor_lstm_norm_cap"):
            _alg()[0].configure_lstm_norm_cap(value)


def test_the_rate_ratio_steps_the_actors_lstm_matrices_at_a_fraction_of_the_actors_rate():
    alg, _ = _alg()
    with pytest.raises(ValueError, match="set the cap too"):
        alg.configure_lstm_rate_ratio(0.25)
    alg.configure_lstm_norm_cap(100.0)  # a ball far outside: nothing is projected here
    alg.configure_lstm_rate_ratio(1)
    assert alg.lstm_rate_ratio == 1.0
    assert "actor_lstm_rate_as_a_fraction_of_the_actor_adaptive_rate" not in alg.lstm_norm_cap_contract()
    alg.configure_lstm_rate_ratio(0.25)
    assert alg.lstm_norm_cap_contract()["actor_lstm_rate_as_a_fraction_of_the_actor_adaptive_rate"] == 0.25
    ih, hh = _lstm_matrices(alg.actor)
    generator = torch.Generator().manual_seed(7)
    for group in alg.optimizer.param_groups:
        for p in group["params"]:
            p.grad = torch.randn(p.shape, generator=generator)
    others = [alg.actor.mlp[0].weight, *_lstm_matrices(alg.critic), alg.actor.lstm.bias_ih_l0]
    start = {id(p): (p.detach().clone(), p.grad.clone()) for p in (ih, hh, *others)}
    alg.learning_rate = 7.5e-4
    for group in alg.optimizer.param_groups:  # the schedule writes the actor's rate into every group
        group["lr"] = alg.learning_rate
    alg.optimizer.step()

    def adam(p, rate):  # Adam's first step
        w, g = start[id(p)]
        return w - rate * g / (g.abs() + 1e-8)

    for p in (ih, hh):
        torch.testing.assert_close(p.detach(), adam(p, 0.25 * 7.5e-4), rtol=0, atol=3e-8)
    for p, rate in zip(others, (7.5e-4, 3e-4, 3e-4, 7.5e-4), strict=True):  # the actor's bias keeps the actor's rate
        torch.testing.assert_close(p.detach(), adam(p, rate), rtol=0, atol=3e-8)
    assert _groups(alg)["actor_lstm"]["lr"] == 0.25 * 7.5e-4 and _groups(alg)["actor"]["lr"] == 7.5e-4
    for value in (0, -1.0, float("nan"), True, "0.25"):
        with pytest.raises(ValueError, match="actor_lstm_rate_ratio"):
            _alg()[0].configure_lstm_rate_ratio(value)



def test_a_capped_run_continues_a_decayed_checkpoint_without_the_decay():
    source, layout = _alg(std_learning_rate=STD_RATE)
    source.configure_lstm_weight_decay(actor=ACTOR_DECAY, critic=0.0)
    _train(source, layout)
    saved = copy.deepcopy(source.save())
    target, target_layout = _alg(std_learning_rate=STD_RATE)
    target.configure_lstm_norm_cap(CAP)
    radii = _radii(target.actor.lstm)
    beyond = copy.deepcopy(saved)  # as a long decayed run leaves it: the recurrent matrix slightly beyond its ball
    recurrent = beyond["actor_state_dict"]["lstm.weight_hh_l0"]
    recurrent.mul_(1.01 * radii[1] / recurrent.norm())
    target.load(beyond, None, True)
    # Projected on loading, before the first rollout: the direction kept, the length the radius.
    loaded = target.actor.lstm.weight_hh_l0.detach()
    torch.testing.assert_close(loaded, recurrent * (radii[1] / recurrent.norm()), rtol=0, atol=1e-7)
    assert abs(float(loaded.norm()) / radii[1] - 1) < 1e-6
    assert torch.equal(target.actor.lstm.weight_ih_l0, source.actor.lstm.weight_ih_l0)  # inside its ball: as saved
    # The checkpoint's groups, weights and Adam state; the decay of the current configuration (none).
    assert [group["name"] for group in target.optimizer.param_groups] == ["actor", "critic", "std", "actor_lstm"]
    assert [group["weight_decay"] for group in target.optimizer.param_groups] == [0, 0, 0, 0]
    for mine, theirs in zip(target.optimizer.state_dict()["state"].values(),
                            saved["optimizer_state_dict"]["state"].values(), strict=True):
        for key in mine:
            assert torch.equal(torch.as_tensor(mine[key]), torch.as_tensor(theirs[key]))
    _train(target, target_layout)
    # The cap bounds both matrices; whether the last step left the recurrent one on its sphere or just inside it depends
    # on that step's direction, not on the cap.
    norms = [float(matrix.norm()) for matrix in _lstm_matrices(target.actor)]
    assert norms[0] <= radii[0] * (1 + 1e-6) and norms[1] <= radii[1] * (1 + 1e-6)
    # A decayed run resumes its own checkpoint with its decay (the saved group option is not what decides).
    again, _ = _alg(std_learning_rate=STD_RATE)
    again.configure_lstm_weight_decay(actor=2 * ACTOR_DECAY, critic=0.0)
    again.load(copy.deepcopy(saved), None, True)
    assert [group["weight_decay"] for group in again.optimizer.param_groups] == [0, 0, 0, 2 * ACTOR_DECAY]


def test_the_cap_amendment_accepts_the_contracts_a_decayed_and_a_capped_run_record():
    from manipulation.tasks.kestrel.task.runner import _require_cap_replaces_decay

    def contract(alg):  # the two recurrent-PPO entries the runner records (core/rl/runner.py)
        recurrent = {"lstm_weight_decay": alg.lstm_weight_decay_contract()}
        if alg.lstm_norm_cap_contract() is not None:
            recurrent["lstm_norm_cap"] = alg.lstm_norm_cap_contract()
        return {"training": {"recurrent_ppo": recurrent}}

    decayed, capped, plain, both = (_alg()[0] for _ in range(4))
    decayed.configure_lstm_weight_decay(actor=ACTOR_DECAY, critic=0.0)
    capped.configure_lstm_norm_cap(CAP)
    both.configure_lstm_weight_decay(actor=ACTOR_DECAY, critic=0.0)
    both.configure_lstm_norm_cap(CAP)
    _require_cap_replaces_decay(contract(decayed), contract(capped))
    for saved, live in ((plain, capped), (decayed, plain), (decayed, both), (capped, capped), (decayed, decayed)):
        with pytest.raises(ValueError, match="lstm_norm_cap amendment"):
            _require_cap_replaces_decay(contract(saved), contract(live))



def test_the_rate_amendment_accepts_two_capped_runs_that_differ_in_the_lstm_rate_fraction_alone():
    from manipulation.tasks.kestrel.task.runner import _require_lstm_rate_alone

    def contract(alg):
        recurrent = {"lstm_weight_decay": alg.lstm_weight_decay_contract()}
        if alg.lstm_norm_cap_contract() is not None:
            recurrent["lstm_norm_cap"] = alg.lstm_norm_cap_contract()
        return {"training": {"recurrent_ppo": recurrent}}

    capped, quarter, third, plain, wider = (_alg()[0] for _ in range(5))
    capped.configure_lstm_norm_cap(CAP)
    quarter.configure_lstm_norm_cap(CAP)
    quarter.configure_lstm_rate_ratio(0.25)
    third.configure_lstm_norm_cap(CAP)
    third.configure_lstm_rate_ratio(1.0 / 3.0)
    wider.configure_lstm_norm_cap(2 * CAP)
    wider.configure_lstm_rate_ratio(0.25)
    for saved, live in ((capped, quarter), (quarter, capped), (quarter, third)):
        _require_lstm_rate_alone(contract(saved), contract(live))
    for saved, live in ((capped, capped), (quarter, quarter), (plain, quarter), (capped, plain), (capped, wider)):
        with pytest.raises(ValueError, match="lstm_rate_ratio amendment"):
            _require_lstm_rate_alone(contract(saved), contract(live))

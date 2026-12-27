"""rl_games' value normalization of KestrelPPO's critic (core/rl/value_normalization.py)."""
from __future__ import annotations

import copy
from datetime import timedelta

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from manipulation.tasks.kestrel.core.rl.ppo import KestrelPPO
from manipulation.tasks.kestrel.core.rl.value_normalization import (
    VALUE_CLIP,
    VALUE_EPSILON,
    ValueNormalization,
)
from tests.kestrel.fakes import StdMLPModel


class RlGamesRunningMeanStd:
    """numpy transcription of rl_games' RunningMeanStd (algos_torch/running_mean_std.py) for one scalar: mean 0, var 1,
    count 1 at the start; each batch merged by _update_mean_var_count_from_moments with torch.var's unbiased variance."""

    def __init__(self) -> None:
        self.mean, self.var, self.count = np.float64(0.0), np.float64(1.0), np.float64(1.0)

    def update(self, x) -> None:
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        batch_mean, batch_var, batch_count = x.mean(), x.var(ddof=1), x.size
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta ** 2 * self.count * batch_count / tot_count
        self.mean, self.var, self.count = new_mean, m2 / tot_count, tot_count


def harness_merge(state: dict, x: torch.Tensor) -> None:
    """The validated harness's merge, verbatim (train_probe48.py, VALUE_NORM == "rlgames"; single process)."""
    x = x.detach().reshape(-1).double()
    moments = torch.stack((x.new_tensor(float(x.numel())), x.sum(), (x * x).sum()))
    n, total_sum, total_sq = (float(v) for v in moments)
    batch_mean = total_sum / n
    batch_var = max(total_sq - n * batch_mean ** 2, 0.0) / (n - 1.0)
    batch_count = n
    delta = batch_mean - state["mean"]
    total = state["count"] + batch_count
    m2 = state["var"] * state["count"] + batch_var * batch_count + delta ** 2 * state["count"] * batch_count / total
    state["mean"], state["var"], state["count"] = state["mean"] + delta * batch_count / total, m2 / total, total


def install_harness_value_normalization(algorithm: PPO) -> dict:
    """The harness's rl_games value normalization on an upstream PPO: a forward hook on the critic's last Linear (raw
    output during update) and a wrapper of update that merges the stored values, then the returns, and swaps in the
    clipped normalized returns. Returns its live statistics."""
    last = [module for module in algorithm.critic.mlp if isinstance(module, torch.nn.Linear)][-1]
    state = {"mean": 0.0, "var": 1.0, "count": 1.0, "train": False}

    def denorm(module, inputs, output):
        if state["train"]:
            return output
        return (state["var"] + 1e-5) ** 0.5 * output.clamp(-5.0, 5.0) + state["mean"]

    last.register_forward_hook(denorm)
    update_before = algorithm.update

    def update():
        st = algorithm.storage
        raw_returns = st.returns
        harness_merge(state, st.values)
        harness_merge(state, raw_returns)
        scale = (state["var"] + 1e-5) ** 0.5
        st.returns = ((raw_returns - state["mean"]) / scale).clamp(-5.0, 5.0)
        state["train"] = True
        try:
            return update_before()
        finally:
            state["train"] = False
            st.returns = raw_returns

    algorithm.update = update
    return state


def _batches(seed=5):
    generator = torch.Generator().manual_seed(seed)
    # Rollout-like value / return batches: offsets and spreads far from the prior N(0, 1), sizes 2 .. 4096.
    return [torch.randn(size, generator=generator) * spread + offset
            for size, spread, offset in ((4096, 20.0, 50.0), (2, 3.0, -7.0), (517, 0.1, 80.0), (1024, 35.0, 12.0))]


def _statistics(normalization: ValueNormalization) -> tuple[float, float, float]:
    return tuple(float(value) for value in (normalization.mean, normalization.var, normalization.count))


def test_the_initial_state_is_rl_games_and_the_statistics_are_float64_buffers():
    normalization = ValueNormalization()
    assert _statistics(normalization) == (0.0, 1.0, 1.0)
    assert {name: (value.dtype, value.shape) for name, value in normalization.state_dict().items()} == {
        name: (torch.float64, torch.Size([])) for name in ("mean", "var", "count")}
    assert list(normalization.parameters()) == []
    assert (VALUE_EPSILON, VALUE_CLIP) == (1e-5, 5.0)


def test_the_merge_follows_the_rl_games_formula_over_several_batches():
    normalization, reference = ValueNormalization(), RlGamesRunningMeanStd()
    for batch in _batches():
        normalization.update(batch)
        reference.update(batch.numpy())
        np.testing.assert_allclose(_statistics(normalization), (reference.mean, reference.var, reference.count),
                                   rtol=1e-12, atol=0)
    # The cumulative statistics are those of the prior sample and every element merged so far.
    assert float(normalization.count) == 1 + sum(batch.numel() for batch in _batches())


def test_the_merge_is_the_harness_arithmetic_bit_for_bit():
    normalization, state = ValueNormalization(), {"mean": 0.0, "var": 1.0, "count": 1.0}
    for batch in _batches(seed=11):
        normalization.update(batch.reshape(-1, 1))      # the storage's (steps, lanes, 1) layout is flattened
        harness_merge(state, batch)
        assert _statistics(normalization) == (state["mean"], state["var"], state["count"])


def test_a_constant_batch_merges_with_zero_variance_and_one_value_is_refused():
    normalization = ValueNormalization()
    normalization.update(torch.full((9,), 3.0))
    mean, var, count = _statistics(normalization)
    # The prior (0, 1, 1) and nine 3s: M2 = 1 + 0 + 3^2 * 1 * 9 / 10.
    assert count == 10.0 and mean == pytest.approx(2.7) and var == pytest.approx(0.91)
    with pytest.raises(ValueError, match="two values"):
        normalization.update(torch.ones(1))
    assert _statistics(normalization) == (mean, var, count)


def _with_statistics(mean: float, var: float) -> ValueNormalization:
    normalization = ValueNormalization()
    normalization.mean.fill_(mean)
    normalization.var.fill_(var)
    return normalization


def test_denormalization_clamps_the_network_output_and_the_loss_scope_returns_it_unchanged():
    normalization = _with_statistics(12.5, 9.0)
    output = torch.tensor([[-7.0], [-5.0], [-1.0], [0.0], [2.5], [5.0], [6.0]])
    scale = torch.tensor((9.0 + 1e-5) ** 0.5, dtype=torch.float32)
    expected = scale * output.clamp(-5.0, 5.0) + torch.tensor(12.5)
    actual = normalization.denormalize(output)
    assert actual.dtype == torch.float32 and actual.shape == output.shape
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual[0] == actual[1] and actual[-1] == actual[-2]          # the clamp at -5 / +5
    with normalization.normalized_output():
        assert normalization.denormalize(output) is output
        with pytest.raises(RuntimeError, match="nest"):
            with normalization.normalized_output():
                pass
    torch.testing.assert_close(normalization.denormalize(output), expected, rtol=0, atol=0)
    # Two denormalizations outside the loss scope counted: -7 below the clip, 6 above it (-5 and 5 are not cut).
    readouts = normalization.readouts(torch.zeros(2, dtype=torch.long), 1)
    assert readouts["output_clip_low_fraction"] == readouts["output_clip_high_fraction"] == 2 / 14
    # The counts restart with every readout.
    readouts = normalization.readouts(torch.zeros(2, dtype=torch.long), 1)
    assert readouts["output_clip_low_fraction"] == readouts["output_clip_high_fraction"] == 0.0
    with torch.inference_mode():
        normalization.denormalize(-output)                            # a rollout's inference mode
    readouts = normalization.readouts(torch.zeros(2, dtype=torch.long), 1)
    assert (readouts["output_clip_low_fraction"], readouts["output_clip_high_fraction"]) == (1 / 7, 1 / 7)


def test_the_loss_targets_are_the_clipped_normalized_returns():
    normalization = _with_statistics(-3.0, 4.0)
    returns = torch.tensor([[-30.0], [-13.0], [-3.0], [0.0], [7.0], [7.1], [40.0], [1.0]])
    scale = (4.0 + 1e-5) ** 0.5
    targets, clipped = normalization.normalize(returns)
    standardized = (returns + 3.0) / scale
    torch.testing.assert_close(targets, standardized.clamp(-5.0, 5.0), rtol=0, atol=0)
    assert targets.dtype == returns.dtype and targets.abs().max() == 5.0
    # -30, -13 (-4.99999), +7.1 and +40 vs the clip: -30, 7.1 and 40 lie outside, -13 (|z| < 5) and 7 (z < 5) inside.
    assert clipped.tolist() == [1, 2]
    readouts = normalization.readouts(clipped, returns.numel())
    assert readouts.pop("std") == pytest.approx((4.0 + 1e-5) ** 0.5, rel=1e-15)
    assert readouts == {"mean": -3.0, "target_clip_fraction": 3 / 8, "target_clip_low_fraction": 1 / 8,
                        "target_clip_high_fraction": 2 / 8, "output_clip_low_fraction": 0.0,
                        "output_clip_high_fraction": 0.0}
    # Denormalizing a target inside the clip gives its return back.
    torch.testing.assert_close(normalization.denormalize(targets[2:5]), returns[2:5], rtol=1e-6, atol=1e-5)


def _algorithm(algorithm_type=KestrelPPO, num_envs=6, **kwargs):
    torch.manual_seed(23)
    obs = TensorDict({"policy": torch.randn(num_envs, 4)}, [num_envs])
    groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = StdMLPModel(obs, groups, "actor", 3, hidden_dims=[8], distribution_cfg={
        "class_name": "rsl_rl.modules:GaussianDistribution", "init_std": 0.35, "std_type": "log"})
    critic = MLPModel(obs, groups, "critic", 1, hidden_dims=[8])
    storage = RolloutStorage("rl", num_envs, 4, obs, [3], "cpu")
    kwargs.setdefault("use_clipped_value_loss", False)               # upstream's default clips
    algorithm = algorithm_type(actor, critic, storage, num_learning_epochs=2, num_mini_batches=2, learning_rate=3e-4,
                               desired_kl=0.02, **kwargs)
    return algorithm, obs


def _rollout(algorithm, obs, scale=40.0, offset=25.0, seed=31, spike=0.0, spike_step=1):
    """Rewards far outside N(0, 1), so that the statistics move; ``spike`` on lane 0's step ``spike_step`` (outlying
    returns up to that step, which clip), an episode end and a time-out."""
    torch.manual_seed(seed)
    with torch.inference_mode():
        for step in range(4):
            action = algorithm.act(obs)
            rewards = offset + scale * (action[:, 0] - 0.1 * step)
            rewards[0] += spike * (step == spike_step)
            dones = torch.zeros(obs.batch_size[0], dtype=torch.bool)
            dones[step % obs.batch_size[0]] = step == 2
            time_outs = torch.zeros_like(dones)
            time_outs[1] = step == 3
            algorithm.process_env_step(obs, rewards, dones, {"time_outs": time_outs})
        algorithm.compute_returns(obs)


def test_ppo_installs_the_normalization_on_the_critic_and_refuses_the_clipped_value_loss():
    algorithm, obs = _algorithm()
    assert algorithm.value_normalization is algorithm.critic.value_normalization
    assert {f"value_normalization.{name}" for name in ("mean", "var", "count")} <= set(algorithm.critic.state_dict())
    # No parameters: the optimizer still holds exactly the actor's, the critic's and the std's.
    assert sum(len(group["params"]) for group in algorithm.optimizer.param_groups) == len(
        list(algorithm.actor.parameters())) + len(list(algorithm.critic.parameters()))
    normalization = algorithm.value_normalization
    normalization.mean.fill_(4.0)
    normalization.var.fill_(16.0)
    with torch.no_grad():
        raw = algorithm.critic.mlp(algorithm.critic.get_latent(obs))
        torch.testing.assert_close(algorithm.critic(obs), normalization.denormalize(raw), rtol=0, atol=0)
        with normalization.normalized_output():
            torch.testing.assert_close(algorithm.critic(obs), raw, rtol=0, atol=0)
    with pytest.raises(ValueError, match="never clipped"):
        _algorithm(use_clipped_value_loss=True)
    with pytest.raises(ValueError, match="already carries"):
        KestrelPPO(algorithm.actor, algorithm.critic, algorithm.storage)


@pytest.mark.parametrize("schedule", ["adaptive", "fixed"])
def test_the_update_is_the_harness_value_normalization_bit_for_bit(schedule):
    expected, obs = _algorithm(PPO, schedule=schedule)
    # Upstream's optimizer under the task's rule (three groups, the critic and the std at 3e-4).
    from tests.kestrel.core.test_ppo import _with_the_task_groups

    _with_the_task_groups(expected)
    harness = install_harness_value_normalization(expected)
    actual, actual_obs = _algorithm(schedule=schedule)
    outputs = _record_raw_outputs(actual)
    for update in range(3):
        spike = 1e4 if update == 2 else 0.0
        _rollout(expected, obs, seed=31 + update, spike=spike)
        _rollout(actual, actual_obs, seed=31 + update, spike=spike)
        # The rollout's values (and so its returns and advantages) used the previous update's statistics.
        for name in ("values", "returns", "advantages", "rewards"):
            torch.testing.assert_close(getattr(actual.storage, name), getattr(expected.storage, name), rtol=0, atol=0)
        returns = actual.storage.returns.clone()
        torch.manual_seed(43 + update)
        expected_losses = expected.update()
        torch.manual_seed(43 + update)
        actual_losses = actual.update()
        assert _statistics(actual.value_normalization) == (harness["mean"], harness["var"], harness["count"])
        for key in ("surrogate", "entropy", "value"):
            assert actual_losses[key] == expected_losses[key]
        for name in ("actor", "critic"):
            for key, value in getattr(expected, name).state_dict().items():
                torch.testing.assert_close(getattr(actual, name).state_dict()[key], value, rtol=0, atol=0)
        # The raw returns are back in the storage; the logged statistics are the merged ones.
        assert torch.equal(actual.storage.returns, returns) and not actual.value_normalization._normalized_output
        scale = (harness["var"] + 1e-5) ** 0.5
        assert actual_losses["value_normalization/mean"] == harness["mean"]
        assert actual_losses["value_normalization/std"] == pytest.approx(scale, rel=1e-15)
        normalized = (returns - harness["mean"]) / scale
        low, high = float((normalized < -5.0).sum()) / 24, float((normalized > 5.0).sum()) / 24
        assert actual_losses["value_normalization/target_clip_low_fraction"] == low
        assert actual_losses["value_normalization/target_clip_high_fraction"] == high
        assert actual_losses["value_normalization/target_clip_fraction"] == pytest.approx(low + high, rel=1e-15)
        # The rollout's outputs: 4 x 6 values and 6 bootstrap values, none beyond the clip at these weights.
        assert _clip_shares(outputs) == (actual_losses["value_normalization/output_clip_low_fraction"],
                                         actual_losses["value_normalization/output_clip_high_fraction"]) == (0.0, 0.0)
        assert sum(output.numel() for output in outputs) == 30
        outputs.clear()
    # The last rollout's spike: lane 0's first two returns lie outside the clip, above it.
    assert harness["count"] == 1 + 3 * 2 * 6 * 4 and (low, high) == (0.0, 2 / 24)
    # The statistics left the prior: the critic's outputs are not preserved (no PopArt rewrite).
    assert abs(harness["mean"]) > 1.0 and harness["var"] > 4.0


def _record_raw_outputs(algorithm) -> list:
    """The critic network's raw outputs (its last Linear) of every forward outside the PPO loss scope."""
    outputs = []

    def record(module, inputs, output):
        if not algorithm.value_normalization._normalized_output:
            outputs.append(output.detach().clone())

    algorithm.critic.mlp[-1].register_forward_hook(record)
    return outputs


def _clip_shares(outputs) -> tuple[float, float]:
    values = torch.cat([output.reshape(-1) for output in outputs])
    return float((values < -VALUE_CLIP).sum()) / values.numel(), float((values > VALUE_CLIP).sum()) / values.numel()


def test_the_clip_readouts_split_low_and_high_targets_and_rollout_outputs():
    algorithm, obs = _algorithm()
    with torch.no_grad():
        # Raw network values well beyond the clip on both sides.
        algorithm.critic.mlp[-1].weight.mul_(60.0)
    outputs = _record_raw_outputs(algorithm)
    torch.manual_seed(3)
    generator = torch.Generator().manual_seed(9)
    with torch.inference_mode():
        for step in range(4):
            step_obs = TensorDict({"policy": obs["policy"] + 2.0 * torch.randn(6, 4, generator=generator)}, [6])
            action = algorithm.act(step_obs)
            rewards = 25.0 + 40.0 * action[:, 0] + 1e4 * (step == 0) * (torch.arange(6) == 0)
            algorithm.process_env_step(step_obs, rewards, torch.zeros(6, dtype=torch.bool), {})
        algorithm.compute_returns(step_obs)
    returns = algorithm.storage.returns.clone()
    losses = algorithm.update()
    low, high = _clip_shares(outputs)
    assert sum(output.numel() for output in outputs) == 30 and low + high > 0.0
    assert (losses["value_normalization/output_clip_low_fraction"],
            losses["value_normalization/output_clip_high_fraction"]) == (low, high)
    normalized = (returns - losses["value_normalization/mean"]) / losses["value_normalization/std"]
    # Lane 0's first return (the spike) alone lies beyond the clip, above it.
    assert (losses["value_normalization/target_clip_low_fraction"],
            losses["value_normalization/target_clip_high_fraction"]) == (0.0, 1 / 24)
    assert int((normalized > 5.0).sum()) == 1 and int((normalized < -5.0).sum()) == 0


def test_the_value_loss_regresses_the_unclamped_output_on_the_clipped_targets(monkeypatch):
    algorithm, obs = _algorithm()
    # One minibatch, one epoch: upstream's value loss is the MSE over every row before the critic's only step.
    algorithm.num_learning_epochs = algorithm.num_mini_batches = 1
    # One outlying return among the update's 48 merged values: it alone lies beyond the clip (two could not, |z| <= 4.9).
    _rollout(algorithm, obs, spike=1e4, spike_step=0)
    with torch.no_grad():
        # Network outputs beyond the clip, so that the loss's unclamped forward differs from the clamped one.
        algorithm.critic.mlp[-1].weight.mul_(40.0)
        algorithm.critic.mlp[-1].bias.add_(12.0)
        network = algorithm.critic.mlp(algorithm.critic.get_latent(obs))
    assert float(network.abs().max()) > 2 * VALUE_CLIP
    seen = {}
    original_update = PPO.update

    def update(self):
        # Inside the loss scope: the returns the generators read and the critic's forward.
        seen["returns"] = self.storage.returns.clone()
        seen["values"] = self.critic(self.storage.observations.flatten(0, 1)).detach()
        return original_update(self)

    raw_returns = algorithm.storage.returns.clone()
    state = {"mean": 0.0, "var": 1.0, "count": 1.0}
    harness_merge(state, algorithm.storage.values)
    harness_merge(state, raw_returns)
    monkeypatch.setattr(PPO, "update", update)
    losses = algorithm.update()
    scale = (state["var"] + 1e-5) ** 0.5
    targets = ((raw_returns - state["mean"]) / scale).clamp(-5.0, 5.0)
    torch.testing.assert_close(seen["returns"], targets, rtol=0, atol=0)
    assert float(seen["returns"].abs().max()) == VALUE_CLIP
    # The rows are step-major: the first rollout step's rows are the observations themselves (a batch of 24 rows
    # rounds like the batch of 6 to about one ulp), unclamped.
    torch.testing.assert_close(seen["values"][:obs.batch_size[0]], network, rtol=1e-6, atol=1e-6)
    assert float(seen["values"].abs().max()) > 2 * VALUE_CLIP
    assert losses["value"] == pytest.approx(float((targets.flatten(0, 1) - seen["values"]).square().mean()), rel=1e-6)


def test_the_statistics_round_trip_through_the_algorithm_checkpoint():
    original, obs = _algorithm()
    for update in range(2):
        _rollout(original, obs, seed=7 + update)
        original.update()
    saved = copy.deepcopy(original.save())
    critic = saved["critic_state_dict"]
    assert {key: critic[f"value_normalization.{key}"].item() for key in ("mean", "var", "count")} == dict(
        zip(("mean", "var", "count"), _statistics(original.value_normalization)))
    resumed, _ = _algorithm()
    assert _statistics(resumed.value_normalization) == (0.0, 1.0, 1.0)
    resumed.load(saved, None, strict=True)
    assert _statistics(resumed.value_normalization) == _statistics(original.value_normalization)
    assert all(value.dtype == torch.float64 for value in resumed.value_normalization.state_dict().values())
    # The restored statistics interpret the restored weights: the same values in reward units.
    with torch.no_grad():
        torch.testing.assert_close(resumed.critic(obs), original.critic(obs), rtol=0, atol=0)
    # A critic state without the statistics (a pre-normalization checkpoint) does not load strictly.
    for key in ("mean", "var", "count"):
        critic.pop(f"value_normalization.{key}")
    with pytest.raises(RuntimeError, match="value_normalization"):
        _algorithm()[0].load(saved, None, strict=True)


def _distributed_worker(rank, world_size, rendezvous, results):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=60))
    try:
        # The module: every rank merges its own batches; the union is the batch.
        normalization = ValueNormalization()
        for index, batch in enumerate(_batches(seed=100 + rank)):
            # Unequal rank batches too (33 and 34 elements).
            normalization.update(batch[: 33 + rank] if index == 2 else batch, distributed=True)
        local = torch.stack((normalization.mean, normalization.var, normalization.count))
        gathered = [torch.empty_like(local) for _ in range(world_size)]
        dist.all_gather(gathered, local)
        # The PPO: values and returns of every rank's rollout, then the update's merge.
        algorithm, obs = _algorithm(multi_gpu_cfg={"global_rank": rank, "world_size": world_size})
        with torch.no_grad():
            algorithm.critic.mlp[-1].weight.mul_(60.0)                  # raw values beyond the clip
        outputs = _record_raw_outputs(algorithm)
        obs = TensorDict({"policy": obs["policy"] + rank}, obs.batch_size)
        _rollout(algorithm, obs, offset=25.0 + 30.0 * rank, seed=31 + rank, spike=1e4 if rank == 0 else 0.0,
                 spike_step=0)
        values, returns = algorithm.storage.values.clone(), algorithm.storage.returns.clone()
        losses = algorithm.update()
        readouts = {key: value for key, value in losses.items() if key.startswith("value_normalization/")}
        everyone = [None] * world_size
        dist.all_gather_object(everyone, (readouts, torch.cat([output.reshape(-1) for output in outputs]).tolist()))
        statistics = torch.stack([value for value in algorithm.value_normalization.state_dict().values()])
        ppo_gathered = [torch.empty_like(statistics) for _ in range(world_size)]
        dist.all_gather(ppo_gathered, statistics)
        rollouts = [torch.empty_like(values) for _ in range(world_size)], [torch.empty_like(returns) for _ in range(world_size)]
        dist.all_gather(rollouts[0], values)
        dist.all_gather(rollouts[1], returns)
        if rank == 0:
            # Plain lists: no tensor storage shared with a process that has exited when the queue is read.
            results.put({"module": [value.tolist() for value in gathered], "ppo": [value.tolist() for value in ppo_gathered],
                         "values": torch.cat(rollouts[0]).tolist(), "returns": torch.cat(rollouts[1]).tolist(),
                         "readouts": [entry[0] for entry in everyone], "outputs": [entry[1] for entry in everyone]})
    finally:
        dist.destroy_process_group()


def test_two_ranks_hold_identical_statistics_equal_to_the_merge_of_all_their_data(tmp_path):
    context = mp.get_context("spawn")
    results = context.SimpleQueue()
    mp.spawn(_distributed_worker, args=(2, str(tmp_path / "gloo"), results), nprocs=2, join=True)
    result = results.get()
    # Bit-identical on both ranks.
    assert result["module"][0] == result["module"][1] and result["ppo"][0] == result["ppo"][1]
    single = ValueNormalization()
    for index in range(4):
        parts = [_batches(seed=100 + rank)[index] for rank in range(2)]
        if index == 2:
            parts = [part[: 33 + rank] for rank, part in enumerate(parts)]
        single.update(torch.cat(parts))
    np.testing.assert_allclose(result["module"][0], _statistics(single), rtol=1e-12, atol=0)
    single = ValueNormalization()
    single.update(torch.tensor(result["values"]))
    single.update(torch.tensor(result["returns"]))
    np.testing.assert_allclose(result["ppo"][0], _statistics(single), rtol=1e-12, atol=0)
    assert result["ppo"][0][2] == 1 + 2 * 2 * 6 * 4
    # The readouts: the same numbers on both ranks, the shares over both ranks' targets and rollout outputs.
    first, second = result["readouts"]
    assert first == second and first["value_normalization/mean"] == result["ppo"][0][0]
    statistics = _with_statistics(result["ppo"][0][0], result["ppo"][0][1])
    _, clipped = statistics.normalize(torch.tensor(result["returns"]))
    assert (first["value_normalization/target_clip_low_fraction"],
            first["value_normalization/target_clip_high_fraction"]) == (clipped[0].item() / 48, clipped[1].item() / 48)
    assert clipped.tolist() == [0, 1]                                   # rank 0's spike
    outputs = torch.tensor(result["outputs"][0] + result["outputs"][1])
    assert outputs.numel() == 2 * 30
    assert (first["value_normalization/output_clip_low_fraction"],
            first["value_normalization/output_clip_high_fraction"]) == (
        float((outputs < -5.0).sum()) / 60, float((outputs > 5.0).sum()) / 60)

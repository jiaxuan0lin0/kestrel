"""SAPG (core/rl/sapg.py): the block layout and configuration, every block's on-policy rows normalized as plain PPO,
the minibatch generators and their labels, the per-block entropy coefficients and readouts, the outcome monitor and the
update state."""
from __future__ import annotations

import math
from dataclasses import asdict
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tensordict import TensorDict

from manipulation.tasks.kestrel.core.rl import sapg
from manipulation.tasks.kestrel.core.rl.sapg import POLICY_BLOCK_GROUP as KEY

CONFIG = sapg.SapgConfig()
LEADER = CONFIG.leader


def _std_table(width=29):
    """A stand-in actor: the per-block log std table only (std 1, at the cap)."""
    return SimpleNamespace(block_log_std=torch.zeros(CONFIG.blocks, width))


def _layout(num_envs=16384):
    return sapg.BlockLayout(num_envs, CONFIG, "cpu")


def test_layout_blocks_and_leader_lanes():
    layout = _layout()
    # Every environment is a training lane: the blocks split all of them, the leader is the last.
    assert layout.sizes == [4096, 4096, 4096, 4096]
    assert [s.start for s in layout.slices] == [0, 4096, 8192, 12288]
    leader = layout.train_block == LEADER
    assert int(leader.sum()) == 4096 and bool(leader[12288:].all()) and not bool(leader[:12288].any())


def test_config_validates_the_ladders():
    for name in sapg.ENTROPY_LADDERS:
        with pytest.raises(ValueError):
            sapg.SapgConfig(**{name: (0.01, 0.005)})
        with pytest.raises(ValueError):
            sapg.SapgConfig(**{name: (0.01, 0.005, -1e-4, 0.0)})
    with pytest.raises(ValueError):
        sapg.SapgConfig(blocks=1, entropy_ladder_arm=(0.01,), entropy_ladder_hand=(0.01,))
    assert sapg.sapg_config({}) is None
    ladders = {"entropy_ladder_arm": [0.01, 0.005, 0.001, 0.0001], "entropy_ladder_hand": [0.01, 0.005, 0.001, 0.0001]}
    assert sapg.sapg_config({"sapg": ladders}) == CONFIG
    assert {name: CONFIG.contract()[name] for name in sapg.ENTROPY_LADDERS} == ladders


def test_the_configuration_is_blocks_embedding_and_ladder_only():
    """The SAPG configuration has three fields: borrowing, the follower tether and the adaptive coupling are no
    options, and the contract names the identity after the recurrence with one memory stream per lane."""
    contract = sapg.RECIPE.contract()
    assert {field for field in asdict(sapg.RECIPE)} == {"blocks", "embedding_dim", *sapg.ENTROPY_LADDERS}
    assert contract["embedding"] == "actor_and_critic_own_tables_after_recurrence_one_memory_stream_per_lane"
    assert contract["advantage_normalization"] == "global_over_on_policy_rows"
    assert contract["entropy"] == ("per_sample_sum_over_action_groups_of_the_blocks_channel_coefficient_times_the_"
                                   "group_entropy")
    assert not {"borrowed", "tether", "coupling", "loss_denominator", "seed"} & set(contract)
    # User 12-11: one ladder per channel (launch-overridable through agent.sapg); 12-18 the raised, narrower ladders.
    assert sapg.RECIPE.entropy_ladder_arm == (8.5e-4, 7.0e-4, 5.9e-4, 5.0e-4)
    assert sapg.RECIPE.entropy_ladder_hand == (4.8e-4, 4.0e-4, 3.4e-4, 2.9e-4)
    for name in ("borrow", "borrowed_surrogate", "borrowed_centre", "borrowed_estimator", "borrowed_weight_cap",
                 "follower_tether_beta", "seed", "follower_kl_budget", "follower_kl_budget_start",
                 "follower_kl_budget_delay", "follower_kl_budget_ramp", "follower_kl_coef_min", "borrowed_scale",
                 "borrowed_negative_weight", "advantage_standardization", "leader_std_floor", "leader_std"):
        with pytest.raises(TypeError):
            sapg.SapgConfig(**{name: None})
        with pytest.raises(TypeError):
            sapg.sapg_config({"sapg": {**asdict(sapg.RECIPE), name: False}})
    for name in ("COUPLING_BETA_INIT", "COUPLING_BETA_MAX", "BORROWED_SURROGATES", "BORROWED_CENTRES",
                 "BORROWED_ESTIMATORS", "BORROWED_LOG_WEIGHT_CAP", "truncated_is_gae", "gae_unit_response",
                 "gaussian_kl", "Rows"):
        assert not hasattr(sapg, name), name
    for name in ("follower", "tether", "borrowed_surrogate_log_prob", "record_leader_std_gradients",
                 "keep_original_teacher_rows", "on_original_rows"):
        assert not hasattr(sapg.LeaderFollowerUpdate, name), name


def test_the_runner_configuration_carries_the_three_fields():
    cfg = SimpleNamespace(actor=SimpleNamespace(), critic=SimpleNamespace(), algorithm=SimpleNamespace(entropy_coef=0.005),
                          obs_groups={"actor": ["policy"], "critic": ["policy"]})
    sapg.configure_runner_cfg(cfg)
    assert cfg.sapg == {"blocks": 4, "embedding_dim": 32, "entropy_ladder_arm": [8.5e-4, 7.0e-4, 5.9e-4, 5.0e-4],
                        "entropy_ladder_hand": [4.8e-4, 4.0e-4, 3.4e-4, 2.9e-4]}
    assert sapg.sapg_config({"sapg": cfg.sapg}) == sapg.RECIPE


def _update(steps=5, envs=8, config=CONFIG):
    """A LeaderFollowerUpdate on a synthetic rollout; the stand-in algorithm's actor is only the FR3 arm's (4, 29) log
    std table, no critic (the advantages never evaluate them)."""
    torch.manual_seed(3)
    layout = sapg.BlockLayout(envs, config, "cpu")
    observations = TensorDict({"x": torch.randn(steps, envs, 3),
                               KEY: layout.train_block.float()[None, :, None].expand(steps, envs, 1).clone()},
                              batch_size=[steps, envs])
    storage = SimpleNamespace(
        num_transitions_per_env=steps, observations=observations, rewards=torch.randn(steps, envs, 1),
        dones=(torch.rand(steps, envs, 1) < 0.2).byte(), values=torch.randn(steps, envs, 1),
        actions=torch.randn(steps, envs, 3), actions_log_prob=torch.randn(steps, envs, 1),
        returns=torch.randn(steps, envs, 1), advantages=torch.randn(steps, envs, 1),
        distribution_params=(torch.randn(steps, envs, 3), torch.rand(steps, envs, 3) + 0.5))
    alg = SimpleNamespace(storage=storage, gamma=0.9, device="cpu", entropy_coef=1.0, actor=_std_table(),
                          normalize_advantage_per_mini_batch=False, actor_loss_mask=None, is_multi_gpu=False,
                          clip_param=0.2, scale_rows=lambda refresh=False: storage.observations.reshape(-1),
                          discards=torch.zeros(steps, envs, dtype=torch.bool))
    return alg, sapg.LeaderFollowerUpdate(alg, layout, distributed=False)


def test_the_rows_are_normalized_as_plain_ppo_with_per_block_readouts():
    alg, update = _update()
    st = alg.storage
    raw = st.advantages.clone()
    assert update.compute_advantages(None) is None
    flat = raw.reshape(-1).double()
    torch.testing.assert_close(st.advantages.reshape(-1).double(), (flat - flat.mean()) / (flat.std() + 1e-8),
                               rtol=1e-5, atol=1e-6)
    report = update.metrics.report(False)
    total = 0.0
    for block, columns in enumerate(update.layout.slices):
        part = raw[:, columns].double()
        assert report[f"sapg/advantage_raw_mean_block{block}"] == pytest.approx(float(part.mean()))
        assert report[f"sapg/advantage_raw_rms_block{block}"] == pytest.approx(float(part.square().mean().sqrt()))
        total += report[f"sapg/advantage_normalized_mean_block{block}"] * part.numel()
    # The normalized rows average to zero over the blocks together.
    assert total == pytest.approx(0.0, abs=1e-4)
    assert not any("borrowed" in name or "tether" in name for name in report)


def test_the_scale_weights_every_row_before_the_normalization():
    alg, update = _update()
    st = alg.storage
    seen = {}
    weights = torch.linspace(0.5, 2.0, st.advantages.numel())

    class Scale:
        def weights(self, observations, advantages, controlled):
            seen.update(rows=len(observations), controlled=controlled.clone(), raw=advantages.clone())
            return advantages * weights, {"scale": 1.0}

    raw = st.advantages.clone().reshape(-1)
    assert update.compute_advantages(Scale()) == {"scale": 1.0}
    assert seen["rows"] == raw.numel() and bool(seen["controlled"].all())
    torch.testing.assert_close(seen["raw"], raw)
    weighted = (raw * weights).double()
    torch.testing.assert_close(st.advantages.reshape(-1).double(),
                               (weighted - weighted.mean()) / (weighted.std() + 1e-8), rtol=1e-5, atol=1e-6)


def test_minibatches_need_this_rollouts_normalized_advantages():
    _, update = _update()
    with pytest.raises(RuntimeError, match="normalized advantages"):
        next(update.mini_batch_generator(2, 1))
    update.compute_advantages(None)
    next(update.mini_batch_generator(2, 1))
    update.finish_update()
    with pytest.raises(RuntimeError, match="normalized advantages"):
        next(update.recurrent_mini_batch_generator(2, 1))


def test_flat_minibatches_reuse_one_permutation_of_the_rollout_rows():
    alg, update = _update()
    update.compute_advantages(None)
    st = alg.storage
    stored = st.actions.flatten(0, 1)
    seen = []
    for batch in update.mini_batch_generator(4, 2):
        torch.testing.assert_close(update.current_old_log_prob, batch.old_actions_log_prob.reshape(-1))
        rows = [int((stored == row).all(1).nonzero()) for row in batch.actions]
        torch.testing.assert_close(batch.advantages, st.advantages.flatten(0, 1)[rows])
        torch.testing.assert_close(batch.observations[KEY], st.observations[KEY].flatten(0, 1)[rows])
        seen.append(rows)
    size = stored.shape[0] // 4
    epoch = [row for rows in seen[:4] for row in rows]
    assert all(len(rows) == size for rows in seen) and len(set(epoch)) == 4 * size
    assert seen[:4] == seen[4:]  # rsl_rl's generator: one permutation for every epoch


def test_entropy_coefficients_follow_the_block_label_and_the_channel():
    # User 12-11: per row sum_g c[block, channel(g)] H_g - the FR3 arm's seven groups at the arm ladder, the hand's 22
    # latents at the hand ladder.
    config = sapg.SapgConfig(entropy_ladder_arm=(0.01, 0.005, 0.001, 0.0),
                             entropy_ladder_hand=(0.002, 0.001, 5e-4, 0.0))
    _, update = _update(config=config)
    per_group = torch.arange(1.0, 6.0)[:, None] * torch.cat((torch.full((7,), 1.0), torch.full((22,), 2.0)))

    class Inner:
        distribution = SimpleNamespace(std=torch.ones(5, 29))
        output_entropy_per_group = per_group

        def __call__(self, obs, **kwargs):
            return None

    view = update.actor_view(Inner())
    update.current_old_log_prob = torch.zeros(5)  # set by the generator in an update
    view(TensorDict({KEY: torch.tensor([[0.0], [1.0], [2.0], [3.0], [3.0]])}, batch_size=[5]), stochastic_output=True)
    rows = torch.arange(1.0, 6.0)
    arm, hand = torch.tensor([0.01, 0.005, 0.001, 0.0, 0.0]), torch.tensor([0.002, 0.001, 5e-4, 0.0, 0.0])
    torch.testing.assert_close(view.output_entropy, rows * (7 * arm + 44 * hand))
    assert update.coefficients.shape == (4, 29)
    assert torch.equal(update.coefficients[:, :7], torch.tensor(config.entropy_ladder_arm)[:, None].expand(4, 7))
    assert torch.equal(update.coefficients[:, 7:], torch.tensor(config.entropy_ladder_hand)[:, None].expand(4, 22))
    # A floating palm's two 3-D balls are two arm-channel groups.
    assert torch.equal(config.entropy_coefficients(28)[:, :2], torch.tensor(config.entropy_ladder_arm)[:, None].expand(4, 2))
    assert config.entropy_coefficients(28).shape == (4, 24)
    report = update.metrics.report(False)
    # The readout is the plain (unweighted) entropy.
    assert report["sapg/entropy_block0"] == 51.0 and report["sapg/entropy_block3"] == 4.5 * 51
    assert report["sapg/std_pose_block2"] == 1.0


def test_a_minibatch_without_its_generator_labels_is_refused():
    _, update = _update()
    obs = TensorDict({KEY: torch.zeros(3, 1)}, batch_size=[3])
    with pytest.raises(RuntimeError, match="labels do not match"):
        update.begin_minibatch(obs)  # no generator: no stored log-probabilities
    update.current_old_log_prob = torch.zeros(3)
    update.begin_minibatch(obs)
    with pytest.raises(RuntimeError, match="no labels"):
        update.begin_minibatch(obs, masks=torch.ones(16, 3, dtype=torch.bool))


def test_the_clip_fraction_counts_every_row():
    _, update = _update()
    update.current_old_log_prob = torch.zeros(4)  # the generator's labels of the minibatch
    update.record_ratio(torch.tensor([0.0, 0.1, 0.3, -0.5]))  # ratios 1, 1.11, 1.35, 0.61
    assert update.metrics.report(False)["sapg/clip_fraction_on_policy"] == 0.5


def test_outcomes_record_each_blocks_failure_mix():
    layout = sapg.BlockLayout(8, sapg.SapgConfig(), "cpu")
    holder = SimpleNamespace(layout=layout, config=layout.config, metrics=sapg.Metrics("cpu"))
    ids = torch.arange(8)
    success = torch.tensor([1, 0, 0, 0, 1, 1, 0, 0], dtype=torch.bool)
    time_out = torch.tensor([0, 1, 0, 1, 0, 0, 1, 0], dtype=torch.bool)
    overload = torch.tensor([0, 0, 1, 0, 0, 0, 0, 1], dtype=torch.bool)
    sapg.LeaderFollowerUpdate.record_outcomes(holder, ids, success, {"success": success, "time_out": time_out,
                                                                     "hand_object_overload": overload})
    report = holder.metrics.report(False)
    blocks = layout.train_block[ids]
    for index in range(layout.config.blocks):
        selected = blocks == index
        assert report[f"sapg/success_block{index}"] == pytest.approx(float(success[selected].double().mean()))
        assert report[f"sapg/termination_time_out_block{index}"] == pytest.approx(
            float(time_out[selected].double().mean()))
        assert report[f"sapg/termination_hand_object_overload_block{index}"] == pytest.approx(
            float(overload[selected].double().mean()))
    assert not any(name.startswith("sapg/termination_success") for name in report)


def test_the_reset_hands_every_termination_term_to_the_block_monitor():
    from manipulation.tasks.kestrel.core.mdp.reset import ResetScene

    term = object.__new__(ResetScene)
    term._update_statistics = True
    term._target_outcome_ready = torch.tensor([True, True, False, True])
    term._episode_target_slot = torch.tensor([0, 1, 1, 0])
    flags = {"success": torch.tensor([True, False, False, False]), "time_out": torch.tensor([False, True, True, False]),
             "hand_object_overload": torch.tensor([False, False, False, True])}
    manager = SimpleNamespace(active_terms=list(flags), get_term=lambda name: flags[name])
    env = SimpleNamespace(reset_buf=torch.tensor([True, True, True, True]),
                          episode_length_buf=torch.tensor([5, 5, 5, 0]), termination_manager=manager)
    seen = {}

    def record(ids, success, terminations, mask=None):
        # The monitor receives every ending episode and the valid ones as a mask (no host-side selection).
        mask = torch.ones_like(ids, dtype=torch.bool) if mask is None else mask
        seen.update(ids=ids[mask], success=success[mask],
                    terminations={name: value[mask] for name, value in terminations.items()})

    monitor = SimpleNamespace(record_outcomes=record)
    ids = torch.arange(4)
    ResetScene._record_block_outcomes(term, env, ids, monitor)
    # Completed (length > 0), ready and with a target slot: envs 0 and 1.
    assert seen["ids"].tolist() == [0, 1] and seen["success"].tolist() == [True, False]
    assert {name: value.tolist() for name, value in seen["terminations"].items()} == {
        "success": [True, False], "time_out": [False, True], "hand_object_overload": [False, False]}


# The reports' rank-local data: rank 0's episode endings (blocks 0-2 only; the leader block 3 has none), both ranks'
# per-step rewards, rank 0's root-mean-square readout.
REPORT_IDS = torch.tensor([0, 1, 2, 3, 4, 5])
REPORT_SUCCESS = torch.tensor([1, 0, 1, 1, 0, 0], dtype=torch.bool)
REPORT_TIME_OUT = torch.tensor([0, 1, 0, 0, 1, 1], dtype=torch.bool)
REPORT_REWARDS = (torch.arange(8.0), 10.0 + torch.arange(8.0))


def _report_worker(rank, world_size, rendezvous, results):
    """Two updates of one rank's LeaderFollowerUpdate: rank 0 has episode endings (outcome names) and a
    root-mean-square name, rank 1 only the per-step rewards in the first update and no names at all in the second.
    After each report a sentinel all-reduce checks that both ranks' collectives still pair up."""
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=60))
    try:
        layout = sapg.BlockLayout(8, CONFIG, "cpu")
        alg = SimpleNamespace(entropy_coef=1.0, normalize_advantage_per_mini_batch=False, actor_loss_mask=None,
                              device="cpu", actor=_std_table())
        update = sapg.LeaderFollowerUpdate(alg, layout, distributed=True)
        outputs = []
        for case in ("subset", "empty"):
            if rank == 0 or case == "subset":
                update.record_step(REPORT_REWARDS[rank])
            if rank == 0:
                update.record_outcomes(REPORT_IDS, REPORT_SUCCESS,
                                       {"success": REPORT_SUCCESS, "time_out": REPORT_TIME_OUT})
                update.metrics.add_rms("sapg/advantage_raw_rms_block0", torch.tensor(8.0), torch.tensor(2.0))
            report = update.finish_update()
            sentinel = torch.tensor([float(rank + 1)])
            dist.all_reduce(sentinel)
            outputs.append((report, float(sentinel)))
        everyone = [None] * world_size
        dist.all_gather_object(everyone, outputs)
        if rank == 0:
            results.put(everyone)
    finally:
        dist.destroy_process_group()


def test_a_rank_without_episode_endings_reports_with_the_other_ranks(tmp_path):
    """The 2-GPU smoke's hang (11-18): outcome names exist only on a rank where an episode ended; its report reduced
    its own sorted names (and a rank with none returned before the collective), so the ranks' collectives no longer
    paired up. Every rank now reduces the union of the names and reports the same global values."""
    context = mp.get_context("spawn")
    results = context.SimpleQueue()
    mp.spawn(_report_worker, args=(2, str(tmp_path / "gloo"), results), nprocs=2, join=True)
    (first, second) = results.get()
    assert first == second                                              # every rank: the same reports
    layout = sapg.BlockLayout(8, CONFIG, "cpu")
    blocks = layout.train_block[REPORT_IDS]
    for case, (report, sentinel) in zip(("subset", "empty"), first):
        assert sentinel == 3.0                                          # the next collective paired up
        for block in range(CONFIG.blocks):
            lanes = layout.train_block == block
            rewards = [values[lanes] for values in (REPORT_REWARDS if case == "subset" else REPORT_REWARDS[:1])]
            assert report[f"sapg/reward_block{block}"] == pytest.approx(float(torch.cat(rewards).mean()))
            selected = blocks == block
            if selected.any():
                assert report[f"sapg/success_block{block}"] == pytest.approx(
                    float(REPORT_SUCCESS[selected].double().mean()))
                assert report[f"sapg/termination_time_out_block{block}"] == pytest.approx(
                    float(REPORT_TIME_OUT[selected].double().mean()))
            else:
                # A name whose global count is 0 is dropped, as before.
                assert f"sapg/success_block{block}" not in report
        # Rank 0's root-mean-square name is a root on every rank: sqrt(8 / 2).
        assert report["sapg/advantage_raw_rms_block0"] == 2.0
    assert sum(name.startswith("sapg/success_block") for name in first[0][0]) == 3


def test_finish_update_counts_and_round_trips():
    _, update = _update()
    update.finish_update()
    assert update.updates == 1
    state = update.state_dict()
    _, other = _update()
    other.load_state_dict(state)
    assert other.updates == 1
    with pytest.raises(ValueError):
        other.load_state_dict({**state, "contract": {**state["contract"], "blocks": 3}})


def test_the_update_logs_each_blocks_largest_std_and_its_latents_at_the_cap_per_channel():
    # User 12-11: per block and channel (arm 0:7, hand 7:29) the largest std and the number of latents at the cap 1.
    alg, update = _update()
    table = torch.full((4, 29), math.log(0.5))
    table[0, 2] = table[1, 10] = table[1, 20] = 0.0
    table[2, :7] = math.log(0.6)
    table[3, 8] = math.log(0.9)
    alg.actor.block_log_std = table
    report = update.finish_update()
    expected = {(0, "arm"): (1.0, 1), (0, "hand"): (0.5, 0), (1, "arm"): (0.5, 0), (1, "hand"): (1.0, 2),
                (2, "arm"): (0.6, 0), (2, "hand"): (0.5, 0), (3, "arm"): (0.5, 0), (3, "hand"): (0.9, 0)}
    for (block, channel), (largest, capped) in expected.items():
        assert report[f"sapg/std_max_{channel}_block{block}"] == pytest.approx(largest, rel=1e-6)
        assert report[f"sapg/std_at_cap_{channel}_block{block}"] == capped


def test_update_refuses_a_nonunit_entropy_coefficient():
    alg, update = _update()
    alg.entropy_coef = 0.005
    with pytest.raises(ValueError):
        sapg.LeaderFollowerUpdate(alg, update.layout, distributed=False)




@pytest.mark.skipif(not torch.cuda.is_available(), reason="PointNet++ requires CUDA")
def test_model_block_embedding_and_block_std_vectors():
    """The real PointNet++ model with SAPG blocks: a block embedding in both models, one state-independent std vector
    per block in the actor, every row starting at init_std."""
    from manipulation.tasks.kestrel.core.mdp.observations import (
        POLICY_OBSERVATION_DIM,
    )
    from manipulation.tasks.kestrel.core.rl.model.model import (
        OBJECT_INDEX_COLUMN,
        GoalConditionedPointNetModel,
    )

    torch.manual_seed(0)
    batch = 8
    policy = torch.randn(batch, POLICY_OBSERVATION_DIM, device="cuda") * 0.1
    policy[:, OBJECT_INDEX_COLUMN] = 0.0
    blocks = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], device="cuda")
    obs = TensorDict({"policy": policy, KEY: blocks[:, None].float()}, batch_size=[batch])
    groups = {"actor": ["policy", KEY], "critic": ["policy", KEY]}
    common = dict(hidden_dims=[64, 32], activation="elu", obs_normalization=True, policy_block_group=KEY,
                  policy_blocks=4, policy_block_embedding_dim=32)
    actor = GoalConditionedPointNetModel(obs, groups, "actor", 50, distribution_cfg={
        "class_name": "manipulation.tasks.kestrel.core.rl.model.action_distribution:"
                      "SqrtGaussianDistribution", "init_std": 0.35}, **common).cuda()
    critic = GoalConditionedPointNetModel(obs, groups, "critic", 1, **common).cuda()
    assert actor.block_embedding.shape == critic.block_embedding.shape == (4, 32)
    assert actor.has_block_std and actor.block_log_std.shape == (4, 50) and critic.block_log_std is None
    assert actor.mlp[0].in_features == actor.non_point_dim + 32
    mean, log_std = actor.policy_stats(obs)
    # Every block starts at init_std.
    torch.testing.assert_close(log_std, torch.full_like(log_std, math.log(0.35)))
    same_state = obs[:1].expand(4).clone()
    same_state[KEY] = torch.arange(4, device="cuda")[:, None].float()
    means, _ = actor.policy_stats(same_state)
    assert not torch.allclose(means[0], means[1])
    with torch.no_grad():
        actor.block_log_std[2] += 0.3
    _, shifted = actor.policy_stats(obs)
    assert torch.equal(shifted[blocks != 2], log_std[blocks != 2])
    assert bool((shifted[blocks == 2] > log_std[blocks == 2]).all())
    other = obs.clone()
    other[KEY] = ((blocks + 1) % 4)[:, None].float()
    assert not torch.allclose(critic(obs), critic(other))
    assert actor(obs).shape == (batch, 50)
    with pytest.raises(ValueError):
        GoalConditionedPointNetModel(obs, {"actor": [KEY, "policy"]}, "actor", 1, policy_block_group=KEY,
                                     policy_blocks=4, policy_block_embedding_dim=32)

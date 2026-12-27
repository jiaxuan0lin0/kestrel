"""Balanced failure settlement (core/mdp/balanced_failure.py; user 11-06, agreed with Codex in two rounds)."""

import inspect
import math
from types import SimpleNamespace

import pytest
import torch
from isaaclab.managers import RewardTermCfg

from manipulation.tasks.kestrel.core.constants import DISCOUNT
from manipulation.tasks.kestrel.core.mdp import balanced_failure as bf
from manipulation.tasks.kestrel.core.mdp.absorbing_failure import discounted_tail_table

N, H, U, DT = 8, 20, 4, 0.05
# The term's delta here: the break-even rate at this test's control step (Contact's rule).
# The synthetic schedules' threshold (their mechanics, not the run's gamma); the stages' configured thresholds use the
# run's discount at 60 Hz.
DELTA = bf.early_failure_rate(0.998, DT)
DELTA_60HZ = bf.early_failure_rate(DISCOUNT, 1.0 / 60.0)


class _Terms:
    def __init__(self, n):
        self.values = {name: torch.zeros(n, dtype=torch.bool) for name in
                       ("time_out", "hand_table_overload", "hand_object_overload", "object_out_of_bounds", "success")}
        self.active_terms = list(self.values)
        self.dones = torch.zeros(n, dtype=torch.bool)

    def get_term(self, name):
        return self.values[name]

    def get_term_cfg(self, name):
        return SimpleNamespace(time_out=name == "time_out")

    def set(self, **flags):
        for name in self.values:
            self.values[name] = torch.tensor(flags.get(name, [False] * N))
        self.dones = torch.zeros(N, dtype=torch.bool)
        for value in self.values.values():
            self.dones |= value


def _env(blocks=None, **params):
    """The fake environment and the term; ``blocks``: every lane's SAPG block (the policy block observation with
    max + 1 blocks)."""
    terms = _Terms(N)
    rewards = SimpleNamespace(active_terms=["fight_cost", "pose_potential", bf.TERM_NAME],
                              _step_reward=torch.zeros(N, 3))
    cfg = SimpleNamespace(is_finite_horizon=True)
    env = SimpleNamespace(num_envs=N, device="cpu", cfg=cfg, max_episode_length=H, step_dt=DT,
                          termination_manager=terms, reward_manager=rewards,
                          episode_length_buf=torch.ones(N, dtype=torch.long), extras={"log": {}})
    if blocks is not None:
        env.policy_block_ids = torch.tensor(blocks)
        cfg.observations = SimpleNamespace(policy_block=SimpleNamespace(block=SimpleNamespace(
            params={"blocks": max(blocks) + 1})))
    term = bf.BalancedFailureTail(RewardTermCfg(func=bf.BalancedFailureTail, weight=1.0,
                                                params={"update_steps": U, "delta": DELTA, **params}), env)
    term.reset(None)
    return env, term


def _step(env, term, cost_rate=0.0, **flags):
    env.reward_manager._step_reward[:, 0] = -cost_rate  # weighted per-second rate of the cost term
    env.termination_manager.set(**flags)
    reward = term(env, update_steps=U) * env.step_dt
    done = env.termination_manager.dones
    if bool(done.any()):
        term.reset(done.nonzero().flatten())
        env.episode_length_buf[done] = 0
    env.episode_length_buf += 1
    return reward


def test_the_ramp_target_runs_from_20_to_60_percent():
    shares = torch.tensor([0.0, 0.2, 0.4, 0.6, 0.9], dtype=torch.float64)
    assert bf.ramp_target(shares).tolist() == pytest.approx([0.0, 0.0, 0.5, 1.0, 1.0])


def test_a_fresh_schedule_charges_nothing_and_the_ramp_is_monotone_and_rate_limited():
    env, term = _env()
    all_true = [True] * N
    # Episodes succeed at their first step: the success share of complete cohorts is 1.
    rewards = []
    for _ in range(U * 40):
        rewards.append(_step(env, term, success=all_true))
    assert all(float(r.abs().sum()) == 0.0 for r in rewards)  # no failures yet
    g = term.schedule.g.item()
    assert 0.0 < g <= bf.RAMP_STEP * 40 + 1e-9
    # A collapse of the success share does not lower g.
    for _ in range(U * 10):
        _step(env, term, hand_object_overload=all_true)
    assert term.schedule.g.item() >= g


def test_the_cost_rate_tracks_the_time_out_episodes_after_enough_samples():
    env, term = _env()
    assert term.schedule.cost_rate.tolist() == [bf.INITIAL_COST_RATE]
    for _ in range(U * 60):
        timeout = (env.episode_length_buf >= H).tolist()
        _step(env, term, cost_rate=0.8, time_out=timeout)
    assert term.schedule.cost_rate.item() == pytest.approx(0.8, rel=1e-4)
    assert term.schedule.time_out_window.sum().item() >= bf.MIN_TIME_OUTS


def test_a_failure_pays_the_latched_rate_times_the_remaining_discounted_time():
    env, term = _env(initial_g=1.0, initial_cost_rate=1.5)  # every lane latched at the reset
    kappa = 1.0 * (1.5 - term.delta)
    env.episode_length_buf[:] = 5
    flags = [False] * N
    flags[2] = True
    reward = _step(env, term, hand_table_overload=flags)
    tail = discounted_tail_table(H, DT, DISCOUNT, 1.0)
    assert reward[2].item() == pytest.approx(kappa * tail[H - 5].item(), rel=1e-6)
    assert float(reward.abs().sum() - reward[2].abs()) == 0.0
    # The schedule moving later does not change an episode already latched.
    term._block_kappa = term._block_kappa * 2.0
    env.episode_length_buf[3] = 5
    flags = [False] * N
    flags[3] = True
    assert _step(env, term, object_out_of_bounds=flags)[3].item() == pytest.approx(kappa * tail[H - 5].item(), rel=1e-6)
    assert term.delta == pytest.approx(DELTA)


def test_every_block_keeps_its_own_schedule_and_every_lane_pays_its_blocks_rate():
    """User 12-03 ("改成各算各的"): c_hat, g and kappa per SAPG block from the block's own training lanes; a block with
    too few time-outs keeps its held rate; every environment is a training lane."""
    blocks = [0, 0, 1, 1, 2, 2, 3, 3]
    env, term = _env(blocks=blocks, initial_g=[1.0, 1.0, 0.0, 0.0], initial_cost_rate=[1.6, 2.0, 1.6, 1.6])
    rates = torch.tensor([0.8, 0.8, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0])
    for step in range(U * 40):
        # Block 0 times out at every step (2 x 4 x 20 = 160 time-outs in 20 updates), block 1 once every 2 updates
        # (10: held), block 2 succeeds, block 3 fails.
        time_out = [True, True, step % (2 * U) == 0, False, False, False, False, False]
        _step(env, term, cost_rate=rates, time_out=time_out, success=[False] * 4 + [True, True, False, False],
              hand_object_overload=[False] * 6 + [True, True])
    state = term.schedule
    assert state.time_out_window.sum(0).tolist() == [160.0, 10.0, 0.0, 0.0]
    assert state.cost_rate.tolist() == pytest.approx([0.8, 2.0, 1.6, 1.6], rel=1e-6)
    assert state.success_share.tolist() == [0.0, 0.0, 1.0, 0.0]
    g2 = bf.RAMP_STEP * (40 - term.cohort_delay)
    assert state.g.tolist() == pytest.approx([1.0, 1.0, g2, 0.0], abs=2 * bf.RAMP_STEP)
    assert state.lanes.tolist() == [2.0, 2.0, 2.0, 2.0]
    kappa = state.g * (state.cost_rate - term.delta).clamp_min(0.0)
    assert kappa.tolist() == pytest.approx([0.8 - term.delta, 2.0 - term.delta, state.g[2].item() * (1.6 - term.delta),
                                            0.0], rel=1e-6)
    term.reset(None)
    assert torch.equal(term.episodes.kappa, kappa.float()[torch.tensor(blocks)])
    # A failure pays its own block's rate.
    env.episode_length_buf[:] = 5
    reward = _step(env, term, hand_table_overload=[True, False, True, False, True, False, False, False])
    tail = discounted_tail_table(H, DT, DISCOUNT, 1.0)[H - 5].item()
    assert [reward[lane].item() for lane in (0, 2, 4)] == pytest.approx([k * tail for k in kappa[:3].tolist()],
                                                                        rel=1e-6)
    log = env.extras["log"]
    prefix = "Metrics/balanced_failure/"
    for block in range(4):
        for name, values in (("g", state.g), ("cost_rate", state.cost_rate), ("kappa", kappa),
                             ("success_share", state.success_share)):
            assert log[f"{prefix}{name}_block{block}"] == pytest.approx(values[block].item(), rel=1e-12)
    assert log[prefix + "time_outs_20_block1"] == 10.0
    assert log[prefix + "kappa"] == pytest.approx(kappa.sum().item() / 4, rel=1e-12)
    assert log[prefix + "success_share"] == 0.0 and log[prefix + "time_outs_20"] == 0.0  # the leader's


def test_the_term_must_follow_every_cost_term_and_log_its_schedule():
    env, term = _env()
    env.reward_manager.active_terms = [bf.TERM_NAME, "fight_cost"]
    term._cost_ids = None
    with pytest.raises(ValueError, match="after every"):
        _step(env, term)
    env, term = _env()
    _step(env, term, success=[True] * N)
    assert {"Metrics/balanced_failure/g", "Metrics/balanced_failure/cost_rate"} <= set(env.extras["log"])


def test_the_contract_and_the_rollout_length_check():
    from manipulation.tasks.kestrel.core.rl.runner import _validate_balanced_failure_updates

    cfg = RewardTermCfg(func=bf.BalancedFailureTail, weight=1.0, params={"update_steps": 16, "delta": DELTA})
    contract = bf.balanced_failure_contract(SimpleNamespace(cfg=SimpleNamespace(rewards=SimpleNamespace(
        balanced_failure_tail=cfg))))
    assert contract["update_steps"] == 16 and contract["g"]["ramp"] == [0.2, 0.6] and not contract["checkpointed"]
    assert bf.balanced_failure_contract(SimpleNamespace(cfg=SimpleNamespace(rewards=None))) is None
    env = SimpleNamespace(cfg=SimpleNamespace(rewards=SimpleNamespace(balanced_failure_tail=cfg)))
    _validate_balanced_failure_updates(env, {"num_steps_per_env": 16})
    _validate_balanced_failure_updates(SimpleNamespace(cfg=SimpleNamespace()), {"num_steps_per_env": 32})
    with pytest.raises(ValueError, match="num_steps_per_env"):
        _validate_balanced_failure_updates(env, {"num_steps_per_env": 32})


def test_the_surcharge_threshold_is_the_terms_delta_and_kestrels_follows_gamma():
    # User 12-11 (option C): Kestrel's surcharge starts 0.111/s below the break-even (0.49/s at gamma 0.998); user
    # 12-15: it follows gamma (2.92/s at 0.99; 12-16 0.998 again: 0.4902/s). Was: Kestrel's surcharge starts above 0.49/s, no longer the 60 Hz break-even 0.6012/s.
    from manipulation.tasks.kestrel.task.mdp.rewards import KestrelRewardsCfg

    delta = KestrelRewardsCfg().balanced_failure_tail.params["delta"]
    assert delta == pytest.approx(DELTA_60HZ - 0.111) and DISCOUNT == 0.998 and delta == pytest.approx(0.4902, abs=1e-4)
    # The reward manager accepts only parameters the term's call names (isaaclab _resolve_common_term_cfg).
    assert "delta" in inspect.signature(bf.BalancedFailureTail.__call__).parameters
    for delta, kappa in ((0.49, 0.06), (0.6012, 0.0)):
        _, term = _env(initial_g=1.0, initial_cost_rate=0.55, delta=delta)
        assert term.delta == delta and term.kappa().item() == pytest.approx(kappa, abs=1e-6)
    contract = bf.balanced_failure_contract(SimpleNamespace(cfg=SimpleNamespace(rewards=SimpleNamespace(
        balanced_failure_tail=RewardTermCfg(func=bf.BalancedFailureTail, weight=1.0,
                                            params={"update_steps": 16, "delta": 0.49})))))
    assert contract["delta"] == 0.49 and contract["kappa"].startswith("g_b * max(c_hat_b - delta, 0)")
    for bad in (-0.1, math.inf):
        with pytest.raises(ValueError, match="delta"):
            _env(delta=bad)


def test_a_continued_run_starts_its_schedule_from_the_given_values():
    env, _ = _env()
    term = bf.BalancedFailureTail(RewardTermCfg(func=bf.BalancedFailureTail, weight=1.0, params={
        "update_steps": U, "initial_g": 1.0, "initial_cost_rate": 2.52, "delta": DELTA}), env)
    assert (term.schedule.g.tolist(), term.schedule.cost_rate.tolist()) == ([1.0], [2.52])
    assert term.kappa().item() == pytest.approx(2.52 - term.delta)
    with pytest.raises(ValueError, match="initial_g"):
        bf.BalancedFailureTail(RewardTermCfg(func=bf.BalancedFailureTail, weight=1.0, params={
            "update_steps": U, "initial_g": 1.5, "delta": DELTA}), env)


def test_g_counts_hover_start_episodes_only_and_c_hat_keeps_every_time_out():
    # User 11-11: near (wrap) starts and continuation-pool restores leave g's success share alone; without a reset that
    # marks them (the fixture above) every episode counts.
    env, term = _env()
    near = torch.tensor([True, False] * (N // 2))
    pool = SimpleNamespace(kind=torch.tensor([0, 1, 0, 0] * (N // 4)))
    reset = SimpleNamespace(contact_start=near, continuation_pool=pool)
    env.event_manager = SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=reset))
    hover = ~near & (pool.kind == 0)
    assert hover.tolist() == [False, False, False, True, False, False, False, True]
    _step(env, term, success=[True] * N)
    # Every episode started in update 0 (the fixture's reset) and ended now.
    assert term.counters.cohorts[0].tolist() == [[float(hover.sum()), float(hover.sum())]]
    _step(env, term, cost_rate=0.3, time_out=[True] * N)
    assert term.counters.waits[:, 1].sum().item() == N  # the waiting-path samples: every time-out
    contract = bf.balanced_failure_contract(SimpleNamespace(cfg=SimpleNamespace(rewards=SimpleNamespace(
        balanced_failure_tail=RewardTermCfg(func=bf.BalancedFailureTail, weight=1.0,
                                            params={"update_steps": U, "delta": DELTA})))))
    assert "hover-start" in contract["g"]["statistic"]


# ---- 11-13 (exp/sapg-hover-ramp-20261113): a8401e6's rule on the new SAPG recipe line ------------------------------
NEAR = [True] * 4 + [False] * 4  # lanes 0-3 began from a near (wrap) start, lanes 4-7 from a hover start


def _starts(env, near, kind=None):
    """The reset term's start markers: core/mdp/settled_wrap.py ``contact_start`` and, in Kestrel, the
    continuation pool's ``kind`` (0 = an original reset, 1 = a pool restore)."""
    reset = SimpleNamespace(contact_start=torch.tensor(near))
    if kind is not None:
        reset.continuation_pool = SimpleNamespace(kind=torch.tensor(kind))

    def get_term_cfg(name):
        if name != "reset_scene":
            raise ValueError(f"Event term '{name}' not found.")
        return SimpleNamespace(func=reset)

    env.event_manager = SimpleNamespace(get_term_cfg=get_term_cfg)
    return env


def _endings(near, near_success):
    """Every episode ends at its next step: the lanes marked ``near`` succeed and the others fail if ``near_success``,
    the reverse otherwise."""
    success = [lane == near_success for lane in near]
    return dict(success=success, hand_object_overload=[not s for s in success])


@pytest.mark.parametrize("near_success,share", [(True, 0.0), (False, 1.0)])
def test_only_hover_start_episodes_move_the_success_share_and_g(near_success, share):
    env, term = _env()
    _starts(env, NEAR)
    for _ in range(U * 40):
        _step(env, term, **_endings(NEAR, near_success))
    # Over all starts both streams would read 1/2.
    assert term.schedule.success_share.item() == pytest.approx(share)
    assert env.extras["log"]["Metrics/balanced_failure/success_share"] == pytest.approx(share)
    if share == 0.0:
        assert term.schedule.g.item() == 0.0
    else:
        assert term.schedule.g.item() == pytest.approx(bf.RAMP_STEP * (40 - term.cohort_delay), abs=2 * bf.RAMP_STEP)


def test_a_pool_restore_of_the_leader_does_not_move_the_share_and_kind_zero_is_the_near_start_rule():
    restored = [0, 0, 0, 0, 1, 1, 0, 0]  # lanes 4 and 5: hover lanes whose episodes are continuation-pool restores
    results = {}
    for name, kind in (("pool", restored), ("fresh", [0] * N), ("no_pool", None)):
        env, term = _env()
        _starts(env, NEAR, kind)
        for _ in range(U * 40):
            # The near starts and the restored lanes succeed, the fresh hover lanes 6 and 7 fail.
            success = [near or lane in (4, 5) for lane, near in enumerate(NEAR)]
            _step(env, term, success=success, hand_object_overload=[not s for s in success])
        results[name] = (term.schedule.success_share.item(), term.schedule.g.item(), term.counters.cohorts.clone())
    assert results["pool"][0] == 0.0 and results["pool"][1] == 0.0  # only lanes 6 and 7 count, and they fail
    assert results["fresh"][0] == pytest.approx(0.5)  # the four hover lanes count
    assert results["fresh"][:2] == results["no_pool"][:2] and torch.equal(results["fresh"][2], results["no_pool"][2])


class _LeaderOnlyReference:
    """BalancedFailureTail without the ladder as of c71c5c6c9 (one schedule from the leader's lanes; without SAPG
    every lane): its per-step bookkeeping, update and reset, in plain Python numbers."""

    def __init__(self, env):
        self.env = env
        self.failure_names = bf.failure_termination_names(env.termination_manager)
        self.delta, self.beta = DELTA, 2.0 ** (-1.0 / bf.HALF_LIFE_UPDATES)
        self.unit_tail = discounted_tail_table(H, DT, DISCOUNT, 1.0)
        self.powers = DISCOUNT ** torch.arange(H + 1, dtype=torch.float32)
        self.delay = math.ceil(H / U) + 1
        self.slots = self.delay + 2
        self.kappa_e, self.cost_num, self.cost_den = torch.zeros(N), torch.zeros(N), torch.zeros(N)
        self.start_update = torch.zeros(N, dtype=torch.long)
        self.g, self.cost_rate, self.cost_a, self.cost_b = 0.0, bf.INITIAL_COST_RATE, 0.0, 0.0
        self.success_a = self.success_b = self.success_share = 0.0
        self.window, self.update, self.steps = [0.0] * bf.HALF_LIFE_UPDATES, 0, 0
        self.cohorts, self.pending = torch.zeros(self.slots, 2), torch.zeros(2)

    def kappa(self):
        return self.g * max(self.cost_rate - self.delta, 0.0)

    def __call__(self):
        env, terms = self.env, self.env.termination_manager
        elapsed = env.episode_length_buf
        failed = torch.zeros(N, dtype=torch.bool)
        for name in self.failure_names:
            failed |= terms.get_term(name)
        succeeded = terms.get_term("success") & ~failed
        timed_out = terms.get_term("time_out") & ~failed & ~succeeded
        weight = self.powers[(elapsed - 1).clamp(0, H)]
        self.cost_num += weight * -env.reward_manager._step_reward[:, 0] * DT
        self.cost_den += weight * DT
        ended = terms.dones
        tail = torch.where(failed, self.kappa_e * self.unit_tail[(H - elapsed).clamp(0, H)], torch.zeros(N))
        slots = self.start_update % self.slots
        self.cohorts.index_put_((slots, torch.zeros_like(slots)), succeeded.float() * ended.float(), accumulate=True)
        self.cohorts.index_put_((slots, torch.ones_like(slots)), ended.float(), accumulate=True)
        waits = (ended & timed_out).nonzero().flatten()
        rates = self.cost_num[waits] / self.cost_den[waits].clamp_min(1e-9)
        self.pending += torch.stack((rates.sum(), torch.tensor(float(rates.numel()))))
        self.steps += 1
        if self.steps % U == 0:
            self.update += 1
            complete = self.update - self.delay
            if complete >= 0:
                successes, starts = self.cohorts[complete % self.slots].tolist()
                self.cohorts[complete % self.slots] = 0.0
                self.success_a = self.beta * self.success_a + (1 - self.beta) * successes
                self.success_b = self.beta * self.success_b + (1 - self.beta) * starts
                if self.success_b > 0:
                    self.success_share = self.success_a / self.success_b
            cost_sum, count = self.pending.tolist()
            self.pending.zero_()
            self.cost_a = self.beta * self.cost_a + (1 - self.beta) * cost_sum
            self.cost_b = self.beta * self.cost_b + (1 - self.beta) * count
            self.window = self.window[1:] + [count]
            if sum(self.window) >= bf.MIN_TIME_OUTS and self.cost_b > 0:
                self.cost_rate = self.cost_a / self.cost_b
            low, high = bf.RAMP
            target = min(max((self.success_share - low) / (high - low), 0.0), 1.0)
            self.g += min(bf.RAMP_STEP, max(target - self.g, 0.0))
        return tail / DT

    def reset(self, ids):
        self.kappa_e[ids] = self.kappa()
        self.start_update[ids] = self.update
        self.cost_num[ids] = 0.0
        self.cost_den[ids] = 0.0


def test_one_block_reproduces_the_leader_only_schedule():
    """Without SAPG (one block) the same episode stream gives c71c5c6c9's rewards, schedule and logs: through the
    ramp, the published cost rate and the latched tails (to float32 summation order: the time-out rates are summed per
    environment and update instead of per step)."""
    generator = torch.Generator().manual_seed(3)
    stream = []
    for _ in range(U * 60):
        u = torch.rand(N, generator=generator)
        stream.append((torch.rand(N, generator=generator) * 2.0, dict(
            success=(u < 0.35).tolist(), hand_object_overload=((u >= 0.35) & (u < 0.5)).tolist(),
            time_out=((u >= 0.5) & (u < 0.6)).tolist())))
    env, term = _env()
    reference_env, _ = _env()
    reference = _LeaderOnlyReference(reference_env)
    reference.reset(slice(None))
    for cost_rate, flags in stream:
        reward = _step(env, term, cost_rate=cost_rate, **flags)
        reference_env.reward_manager._step_reward[:, 0] = -cost_rate
        reference_env.termination_manager.set(**flags)
        expected = reference() * DT
        done = reference_env.termination_manager.dones
        reference.reset(done.nonzero().flatten())
        reference_env.episode_length_buf[done] = 0
        reference_env.episode_length_buf += 1
        assert torch.allclose(reward, expected, rtol=1e-5, atol=1e-7)
        state = term.schedule
        assert state.update == reference.update
        assert [state.g.item(), state.cost_rate.item(), state.success_share.item(),
                state.time_out_window.sum().item()] == pytest.approx(
            [reference.g, reference.cost_rate, reference.success_share, sum(reference.window)], rel=1e-6)
    log = env.extras["log"]
    for name, value in (("g", reference.g), ("cost_rate", reference.cost_rate), ("kappa", reference.kappa()),
                        ("success_share", reference.success_share), ("time_outs_20", sum(reference.window))):
        assert log["Metrics/balanced_failure/" + name] == pytest.approx(value, rel=1e-6)
        assert log["Metrics/balanced_failure/" + name + "_block0"] == log["Metrics/balanced_failure/" + name]
    assert reference.g > 0.2 and reference.cost_rate != bf.INITIAL_COST_RATE and reference.kappa() > 0


def test_failed_near_start_and_restored_episodes_still_pay_the_latched_tail():
    env, term = _env(initial_g=1.0, initial_cost_rate=1.5)
    _starts(env, NEAR, [0, 0, 0, 0, 1, 0, 0, 0])
    kappa = 1.0 * (1.5 - term.delta)
    env.episode_length_buf[:] = 5
    flags = [False] * N
    flags[1] = flags[4] = flags[6] = True  # a near start, a pool restore and a fresh hover start fail
    reward = _step(env, term, hand_table_overload=flags)
    tail = discounted_tail_table(H, DT, DISCOUNT, 1.0)
    assert reward[6].item() == pytest.approx(kappa * tail[H - 5].item(), rel=1e-6)
    assert reward[1].item() == reward[4].item() == reward[6].item()
    assert float(reward.abs().sum()) == pytest.approx(3 * abs(reward[6].item()))


WORLD = 2


def _worker(rank, rendezvous):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=WORLD)
    try:
        # Rank 0: the hover starts succeed and the near starts fail; rank 1 the reverse, with three hover lanes, one of
        # them a pool restore.
        near = NEAR if rank == 0 else [True] * 5 + [False] * 3
        kind = [0] * N if rank == 0 else [0] * 5 + [1, 0, 0]
        hover_success = rank == 0
        env, term = _env()
        _starts(env, near, kind)
        for _ in range(U * 40):
            success = [(not lane) == hover_success for lane in near]
            _step(env, term, success=success, hand_object_overload=[not s for s in success])
        # Pooled fresh hover starts: 4 successes of 4 + 0 of 2 per step -> 2/3 (all starts would read 9/16).
        assert term.schedule.success_share.item() == pytest.approx(2 / 3, rel=1e-6)
        shares = [torch.zeros(1, dtype=torch.float64) for _ in range(WORLD)]
        dist.all_gather(shares, term.schedule.success_share.clone())
        assert shares[0].item() == shares[1].item()
        assert term.schedule.g.item() == pytest.approx(bf.RAMP_STEP * (40 - term.cohort_delay), abs=2 * bf.RAMP_STEP)
    finally:
        dist.destroy_process_group()


def test_two_ranks_pool_the_hover_start_cohorts(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_worker, args=(str(tmp_path / "gloo"),), nprocs=WORLD, join=True)

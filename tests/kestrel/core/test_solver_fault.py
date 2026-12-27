"""The solver fault's task wiring (core/newton/solver_health.py) without a simulator: the faulted environments' step
reward zeroed by the last reward term, no failure and no success, and the PPO boundary's stop on the fault rate."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.core.mdp.potential import failure_term_names, failure_terminations
from manipulation.tasks.kestrel.core.newton import solver_health as sh
from manipulation.tasks.kestrel.core.rl.ppo import RolloutNanCheck

N = 4


def _health():
    """A SolverHealth's fault counters only (no backend): the counter vector's last three entries."""
    health = object.__new__(sh.SolverHealth)
    health.counters = torch.zeros(3, dtype=torch.int32)
    health._faults_with_failure, health._fault_counts, health._faults = (health.counters[:1], health.counters[1:],
                                                                         health.counters[2:])
    health.env_steps = 0
    return health


def _env(faults, names=("time_out", "object_out_of_bounds", sh.SOLVER_FAULT_TERM, "success")):
    values = {name: torch.zeros(N, dtype=torch.bool) for name in names}
    if sh.SOLVER_FAULT_TERM in values:
        values[sh.SOLVER_FAULT_TERM] = torch.tensor(faults)
    manager = SimpleNamespace(active_terms=list(names), dones=torch.stack(tuple(values.values())).any(0),
                              get_term=values.__getitem__,
                              get_term_cfg=lambda name: SimpleNamespace(time_out=name == "time_out"))
    rewards = SimpleNamespace(_step_reward=torch.ones(N, 3))
    return SimpleNamespace(termination_manager=manager, reward_manager=rewards, solver_health=_health())


def test_the_last_reward_term_zeroes_the_faulted_environments_whole_step_reward():
    env = _env([False, True, False, True])
    env.reward_manager._step_reward[1, 0] = float("nan")
    env.reward_manager._step_reward[3, 2] = float("inf")
    assert sh.zero_reward_on_solver_fault(env) == 0.0
    step = env.reward_manager._step_reward
    assert step[[1, 3]].eq(0.0).all() and step[[0, 2]].eq(1.0).all()
    # Without the termination nothing is faulted.
    env = _env([True] * N, names=("time_out", "success"))
    sh.zero_reward_on_solver_fault(env)
    assert env.reward_manager._step_reward.eq(1.0).all() and not sh.fault_mask(env).any()


def test_a_fault_discards_the_steps_earlier_endings_after_counting_the_ones_with_a_failure(monkeypatch):
    """The termination runs inside Isaac Lab's TerminationManager.compute after the time-out and the failures (stored in
    ``_term_dones``, the time-out or-ed into ``_truncated_buf``): for the faulted environments it counts the failures
    ending in the same step, then drops every earlier ending and the truncation; the other environments keep theirs."""
    names = ("time_out", "object_out_of_bounds", sh.SOLVER_FAULT_TERM, "success")
    term_dones = torch.zeros(N, len(names), dtype=torch.bool)
    term_dones[:, 0] = torch.tensor([False, False, True, True])        # time-out
    term_dones[:, 1] = torch.tensor([False, True, False, True])        # failure
    manager = SimpleNamespace(active_terms=list(names), _term_dones=term_dones, _truncated_buf=term_dones[:, 0].clone(),
                              get_term=lambda name: term_dones[:, names.index(name)], dones=term_dones.any(1),
                              get_term_cfg=lambda name: SimpleNamespace(time_out=name == "time_out"))
    health = _health()
    health.overflow_latch = torch.zeros(N, dtype=torch.int32)
    non_finite = torch.tensor([False, True, True, False])
    env = SimpleNamespace(termination_manager=manager, solver_health=health,
                          sim=SimpleNamespace(backend_manager=SimpleNamespace(get_non_finite_worlds=lambda: non_finite)))
    monkeypatch.setattr(sh.wp, "to_torch", lambda array: array)
    faults = sh.solver_fault(env)
    assert faults.tolist() == [False, True, True, False]
    assert health._faults_with_failure.tolist() == [1]                  # env 1: fault + failure; env 2's is a time-out
    term_dones[:, 2] = faults                                           # Isaac Lab stores the term's value
    assert term_dones[:, 0].tolist() == [False, False, False, True]
    assert term_dones[:, 1].tolist() == [False, False, False, True]
    assert manager._truncated_buf.tolist() == [False, False, False, True]
    assert failure_terminations(env).tolist() == [False, False, False, True]


def test_a_solver_fault_is_no_failure_and_the_faulted_episodes_are_not_counted():
    env = _env([False, True, False, False])
    assert failure_term_names(env.termination_manager) == ("object_out_of_bounds",)
    assert not failure_terminations(env).any()
    ids = torch.tensor([1, 2])
    assert sh.faulted(env, ids).tolist() == [True, False]


@pytest.mark.parametrize("deferred", [False, True])
def test_the_rollout_check_stops_on_the_fault_rate_after_the_nan_columns(deferred):
    check = RolloutNanCheck()
    check.deferred = deferred
    exceeded = torch.tensor([False])
    check.fault_rate_exceeded = lambda: exceeded
    obs = {"policy": torch.zeros(N, 2)}
    check.record(obs, torch.zeros(N), torch.zeros(N))
    check.check()
    if deferred:
        assert not bool(check.pending_failed())
        check.raise_pending()
    exceeded[0] = True
    check.record(obs, torch.zeros(N), torch.zeros(N))
    if deferred:
        check.check()
        assert bool(check.pending_failed())
        with pytest.raises(RuntimeError, match="solver faults"):
            check.raise_pending()
    else:
        with pytest.raises(RuntimeError, match="solver faults"):
            check.check()


@pytest.mark.parametrize("deferred", [False, True])
def test_the_rollout_check_stops_on_a_shared_buffer_overflow_after_the_fault_rate(deferred):
    """With both solver checks bound, a shared-buffer overflow alone raises its own error; the fault rate's comes first
    when both are set."""
    check = RolloutNanCheck()
    check.deferred = deferred
    exceeded, overflowed = torch.tensor([False]), torch.tensor([False])
    check.fault_rate_exceeded, check.pool_overflowed = (lambda: exceeded), (lambda: overflowed)
    obs = {"policy": torch.zeros(N, 2)}

    def run():
        check.record(obs, torch.zeros(N), torch.zeros(N))
        check.check()
        if deferred:
            check.raise_pending()

    run()
    overflowed[0] = True
    with pytest.raises(RuntimeError, match="shared contact buffer"):
        run()
    exceeded[0] = True
    with pytest.raises(RuntimeError, match="solver faults"):
        run()


def test_the_fault_rate_stops_the_run_only_from_the_minimum_count():
    """A 64-environment update (1024 env-steps): one fault, above FAULT_RATE_LIMIT of the env-steps, does not stop the
    run; FAULT_MIN_COUNT faults do."""
    health = _health()
    health.overflow_latch = torch.zeros(64, dtype=torch.int32)
    faults = torch.zeros(64, dtype=torch.bool)
    faults[3] = True
    for _ in range(16):
        health.take_faults(faults if health._faults.item() == 0 else torch.zeros_like(faults))
    assert health.env_steps == 1024 and 1 > sh.FAULT_RATE_LIMIT * health.env_steps
    assert not bool(health.fault_rate_exceeded())
    health._faults.fill_(sh.FAULT_MIN_COUNT - 1)
    assert not bool(health.fault_rate_exceeded())
    health._faults.fill_(sh.FAULT_MIN_COUNT)
    assert bool(health.fault_rate_exceeded())


def test_a_dropped_rows_step_faults_its_world_and_counts_apart_from_the_non_finite_ones():
    """The latch a substep set (FAULT_BITS) faults its world at the step's termination, counted as an overflow fault
    unless the state is also non-finite; the latch is cleared for the next step."""
    health = _health()
    health.overflow_latch = torch.tensor([0, 1, 1, 0], dtype=torch.int32)
    faults = health.take_faults(torch.tensor([True, False, True, False]))
    assert faults.tolist() == [True, True, True, False]
    assert health.counters.tolist() == [0, 1, 3] and health.env_steps == N
    assert not bool(health.overflow_latch.any())
    assert health.take_faults(torch.zeros(N, dtype=torch.bool)).tolist() == [False] * N

"""Absorbing failure settlement (core/mdp/absorbing_failure.py; user 11-06: arm D of the r16e2 line, in Kestrel
only after the from-scratch Contact with it waited for the time-out)."""

from types import SimpleNamespace

import pytest
import torch
from isaaclab.managers import RewardTermCfg

from manipulation.tasks.kestrel.core.constants import DISCOUNT
from manipulation.tasks.kestrel.core.mdp import absorbing_failure as af


def test_the_tail_table_is_the_discounted_absorbing_cost():
    table = af.discounted_tail_table(300, 0.05, 0.999, 2.0)
    assert table[0].item() == 0.0
    for n in (1, 10, 290, 300):
        expected = -2.0 * 0.05 * sum(0.999 ** k for k in range(1, n + 1))
        assert table[n].item() == pytest.approx(expected, rel=1e-6)
    assert bool((table[1:] < table[:-1]).all())
    torch.testing.assert_close(af.discounted_tail_table(5, 0.1, 1.0, 3.0),
                               torch.tensor([0.0, -0.3, -0.6, -0.9, -1.2, -1.5]))
    for bad in ((0, 0.05, 0.999, 2.0), (True, 0.05, 0.999, 2.0), (10, 0.0, 0.999, 2.0), (10, 0.05, 1.5, 2.0),
                (10, 0.05, 0.999, -1.0), (10, float("nan"), 0.999, 2.0)):
        with pytest.raises(ValueError):
            af.discounted_tail_table(*bad)


def test_a_dive_at_step_ten_costs_what_the_r16e2_smoke_measured():
    # Round-4 GPU smoke of the r16e2 line: hover dives at median step 10 were charged about -25 (H 300, gamma .999).
    table = af.discounted_tail_table(300, 0.05, 0.999, 2.0)
    value = af.failure_settlement(torch.tensor([10]), torch.tensor([True]), table).item()
    assert value == pytest.approx(-2.0 * 0.05 * 0.999 * (1 - 0.999 ** 290) / 0.001, rel=1e-6)
    assert -25.5 < value < -24.5


def test_the_settlement_charges_failures_by_the_remaining_horizon_only():
    table = af.discounted_tail_table(20, 0.05, DISCOUNT, 2.0)
    elapsed = torch.tensor([1, 5, 20, 25, 5])
    failed = torch.tensor([True, True, True, True, False])
    torch.testing.assert_close(af.failure_settlement(elapsed, failed, table),
                               torch.stack((table[19], table[15], table[0], table[0], torch.tensor(0.0))))


class _Terminations:
    def __init__(self, terms, time_outs=("time_out",)):
        self._terms = terms
        self._time_outs = set(time_outs)
        self.active_terms = list(terms)

    def get_term(self, name):
        return self._terms[name]

    def get_term_cfg(self, name):
        return SimpleNamespace(time_out=name in self._time_outs)


NAMES = ("time_out", "hand_table_overload", "hand_object_overload", "object_out_of_bounds", "success")


def _env(terms, elapsed, *, finite=True, horizon=20, dt=0.05):
    return SimpleNamespace(num_envs=len(elapsed), device="cpu", cfg=SimpleNamespace(is_finite_horizon=finite),
                           max_episode_length=horizon, step_dt=dt, termination_manager=_Terminations(terms),
                           episode_length_buf=torch.tensor(elapsed))


def _term(env, weight=1.0):
    return af.AbsorbingFailureTail(RewardTermCfg(func=af.AbsorbingFailureTail, weight=weight), env)


def test_the_failure_endings_leave_out_time_outs_and_success():
    manager = _Terminations({name: None for name in NAMES})
    assert af.failure_termination_names(manager) == ("hand_table_overload", "hand_object_overload",
                                                     "object_out_of_bounds")
    with pytest.raises(ValueError):
        af.failure_termination_names(_Terminations({"time_out": None, "success": None}))


def test_one_tail_per_failed_episode_failure_wins_and_success_or_time_out_pay_nothing():
    t = torch.tensor
    terms = {"time_out": t([False, False, False, True, False, False]),
             "hand_table_overload": t([False, True, False, False, False, True]),
             "hand_object_overload": t([True, True, False, False, False, False]),
             "object_out_of_bounds": t([False, False, False, False, True, False]),
             "success": t([False, True, True, False, False, False])}
    env = _env(terms, [3, 7, 9, 20, 12, 25])
    table = af.discounted_tail_table(20, 0.05, DISCOUNT, af.KAPPA_PER_SECOND)
    expected = t([table[17].item(), table[13].item(), 0.0, 0.0, table[8].item(), 0.0])
    torch.testing.assert_close(_term(env)(env) * env.step_dt, expected)


def test_the_term_needs_finite_horizon_endings_and_weight_one():
    terms = {name: torch.tensor([False]) for name in NAMES}
    with pytest.raises(ValueError, match="finite-horizon"):
        _term(_env(terms, [1], finite=False))
    with pytest.raises(ValueError, match="weight 1"):
        _term(_env(terms, [1]), weight=2.0)


def test_the_tail_table_is_no_continuation_snapshot_tensor():
    # The continuation codecs bind every per-environment tensor of a reward term; the table is a _fixed constant.
    term = _term(_env({name: torch.tensor([False] * 21) for name in NAMES}, [0] * 21))
    assert [name for name, value in vars(term).items() if isinstance(value, torch.Tensor)] == ["_fixed_tail_table"]


def _contract_env(term, episode_length_s=15.0):
    done = lambda time_out=False: SimpleNamespace(func=object(), time_out=time_out)
    terminations = SimpleNamespace(time_out=done(True), hand_table_overload=done(), hand_object_overload=done(),
                                   object_out_of_bounds=done(), success=done(), unused=None)
    return SimpleNamespace(step_dt=0.05, cfg=SimpleNamespace(rewards=SimpleNamespace(absorbing_failure_tail=term),
                                                             terminations=terminations,
                                                             episode_length_s=episode_length_s))


def test_the_contract_records_the_settlement_from_the_configuration_and_none_without_the_term():
    contract = af.absorbing_failure_contract(_contract_env(RewardTermCfg(func=af.AbsorbingFailureTail, weight=1.0)))
    assert (contract["horizon_steps"], contract["kappa_per_second"], contract["gamma"]) == (300, 2.0, DISCOUNT)
    assert contract["mask"] == ["hand_object_overload", "hand_table_overload", "object_out_of_bounds"]
    # Built reward managers hold the term instance in the same cfg object.
    built = RewardTermCfg(func=af.AbsorbingFailureTail.__new__(af.AbsorbingFailureTail), weight=1.0)
    assert af.absorbing_failure_contract(_contract_env(built, 10.0))["horizon_steps"] == 200
    assert af.absorbing_failure_contract(_contract_env(None)) is None
    assert af.absorbing_failure_contract(SimpleNamespace(cfg=SimpleNamespace(rewards=None))) is None
    with pytest.raises(ValueError, match="weight 1"):
        af.absorbing_failure_contract(_contract_env(RewardTermCfg(func=af.AbsorbingFailureTail, weight=0.5)))


def test_the_task_does_not_configure_the_fixed_rate_tail():
    # User 11-06: the balanced settlement replaced it.
    from manipulation.tasks.kestrel.task.env_cfg import KestrelEnvCfg

    cfg = KestrelEnvCfg()
    assert af.absorbing_failure_contract(SimpleNamespace(cfg=cfg, step_dt=cfg.sim.dt * cfg.decimation)) is None


def test_the_task_carries_the_balanced_tail():
    from manipulation.tasks.kestrel.core.mdp.balanced_failure import BalancedFailureTail
    from manipulation.tasks.kestrel.core.newton.solver_health import SOLVER_FAULT_REWARD
    from manipulation.tasks.kestrel.task.mdp.rewards import KestrelRewardsCfg

    cfg = KestrelRewardsCfg()
    assert not hasattr(cfg, "absorbing_failure_tail")
    # Kestrel has no reference-contact guidance since 11-23 (N and K removed, exp/fr3-nodes-20261123).
    assert not hasattr(cfg, "reference_contact_auxiliary")
    names = [name for name, value in vars(cfg).items() if hasattr(value, "func")]
    # The balanced tail follows every cost term; only arm B's claw-back and the solver fault's zeroing (the step's
    # reward of a faulted episode, core/newton/solver_health.py) come after it.
    assert names[names.index("balanced_failure_tail") + 1:] == ["fall_clawback", SOLVER_FAULT_REWARD]
    assert cfg.balanced_failure_tail.func is BalancedFailureTail

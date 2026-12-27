from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

import manipulation.tasks.kestrel.core.mdp.rewards as safety
import manipulation.tasks.kestrel.core.sensing.feedforward_fight as fight
from manipulation.tasks.kestrel.core.checkpoint.schema import (
    IncompatibleCheckpoint,
)
from manipulation.tasks.kestrel.core.checkpoint.shared_contract import (
    HAND_FEEDFORWARD_FIGHT_KIND,
    hand_feedforward_fight_contract,
    validate_hand_feedforward_fight_term,
)
from manipulation.tasks.kestrel.core.checkpoint.store import require_equal
from manipulation.tasks.kestrel.core.mdp.rewards import FeedforwardFightCost
from manipulation.tasks.kestrel.core.task_state.tracker import (
    TaskStateTracker,
)

H = lambda x: math.sqrt(1.0 + x * x) - 1.0
DT = 0.05

def _sample(meter, step, q, target, ff, *, lower=-1.0, upper=0.5, kp=2.0, s=0.1, effort=1.0, postlift=None):
    """One sample of ``len(q)`` single-joint environments with uniform bounds and gains."""
    q, target, ff = (torch.tensor(value, dtype=torch.float32).unsqueeze(-1) for value in (q, target, ff))
    n = len(q)
    full = lambda value: torch.full((n, 1), value)
    postlift = torch.zeros(n, dtype=torch.bool) if postlift is None else torch.tensor(postlift)
    meter.sample(step, q, target, ff, full(lower), full(upper), full(kp), torch.tensor([s]), full(effort), postlift)

def test_the_overlap_is_the_smaller_magnitude_only_where_the_signs_oppose():
    p = torch.tensor([0.6, 0.6, -0.2, 0.0, 0.3, -0.5])
    f = torch.tensor([-0.4, 0.4, 0.3, -0.7, 0.0, 0.5])
    torch.testing.assert_close(fight.fight_overlap(p, f), torch.tensor([0.4, 0.0, 0.2, 0.0, 0.0, 0.5]))

def test_the_step_cost_charges_opposition_only_and_exempts_the_bound():
    meter = fight.HandFeedforwardFightMeter(6, DT, 'cpu')
    _sample(meter, 1, q=[0.0, 0.0, 0.0, 0.6, 0.6, 0.15], target=[0.3, 0.3, 0.3, 0.5, 0.4, 0.0], ff=[0.0, 0.4, -0.4, 0.3, 0.3, 0.3])
    expected = torch.tensor([0.0, 0.0, H(2.0), 0.0, H(1.0), H(1.5)])
    torch.testing.assert_close(meter.step_cost, expected)
    raw = torch.tensor([0.0, 0.0, H(2.0), H(1.0), H(1.5), H(1.5)])
    torch.testing.assert_close(meter.raw_cost_s[:, 0], DT * raw)
    torch.testing.assert_close(meter.cost_s[:, 0], DT * expected)
    assert meter.outside_steps[:, 0].tolist() == [0, 0, 0, 1, 1, 0]
    assert meter.fight_steps[:, 0].tolist() == [0, 0, 1, 0, 0, 1]

def test_the_same_held_opposition_costs_the_same_per_second_at_20_and_60_hz():
    """w is a held-state torque over the fixed cost unit Kp s0 (s0 = 0.075 rad), integrated with the control
    step: one second of the same opposition costs the same at either rate."""
    from manipulation.tasks.kestrel.core.sensing.hand_command_over_limit import hand_state_cost_unit_rad

    unit = float(hand_state_cost_unit_rad(1)[0])
    costs = []
    for rate_hz in (20.0, 60.0):
        meter = fight.HandFeedforwardFightMeter(1, control_dt=1.0 / rate_hz, device='cpu')
        for step in range(int(rate_hz)):  # q* = 0.4 at q = 0 (P = 0.8) against tau_ff = -0.5 for one second
            _sample(meter, step, [0.0], [0.4], [-0.5], kp=2.0, s=unit)
        costs.append(float(meter.cost_s[0, 0]))
    assert costs[0] == pytest.approx(costs[1], rel=1e-6)
    assert costs[0] == pytest.approx(H(0.5 / (2.0 * 0.075)), rel=1e-6)


def test_only_outward_feedforward_beyond_the_allowance_pays_the_increment():
    kp, step, upper, lower = (2.0, 0.1, 1.0, 0.0)
    deg = math.radians(1.0)
    q = [0.5, upper + 0.3 * deg, upper + 1.5 * deg, upper + 1.5 * deg, upper + 1.5 * deg, upper + 1.5 * deg, lower - 1.5 * deg]
    target = [0.5, upper, upper, upper, upper, upper - 2.0 * deg, lower]
    feedforward = [0.3, 0.3, 0.3, -0.3, 0.0, 0.3, -0.3]
    n = len(q)
    meter = fight.HandFeedforwardFightMeter(n, control_dt=DT, device='cpu', outside=True)
    column = lambda values: torch.tensor(values, dtype=torch.float64).unsqueeze(-1)
    meter.sample(0, column(q), column(target), column(feedforward), column([lower] * n), column([upper] * n), column([kp] * n), torch.tensor([step], dtype=torch.float64), column([10.0] * n), torch.zeros(n, dtype=torch.float64))
    unit = kp * step
    beyond = 1.5 * deg - fight.OUTSIDE_FIGHT_DEAD_ZONE_RAD
    plain = H(kp * beyond / unit)
    projected = kp * 2.0 * deg / unit
    extended = kp * (2.0 * deg + beyond) / unit
    expected = [0.0, 0.0, plain, 0.0, 0.0, H(extended) - H(projected), plain]
    assert meter.outside_cost_s[:, 0].tolist() == pytest.approx([DT * value for value in expected], rel=1e-06, abs=1e-09)
    assert meter.outside_cost_s[:, 1].tolist() == [0.0] * n
    assert meter.step_cost[5].item() + meter.outside_cost_s[5, 0].item() / DT == pytest.approx(H(extended), rel=1e-06)
    assert meter.step_cost[:5].tolist() == [0.0] * 5
    meter.reset(torch.tensor([2]))
    assert meter.outside_cost_s[2].tolist() == [0.0, 0.0]

def test_the_meter_splits_phases_counts_once_per_step_and_resets_selected_envs():
    meter = fight.HandFeedforwardFightMeter(2, DT, 'cpu')
    _sample(meter, 7, q=[0.0, 0.0], target=[0.3, 0.3], ff=[-0.4, -0.4], effort=0.3, postlift=[False, True])
    _sample(meter, 7, q=[0.0, 0.0], target=[0.9, 0.9], ff=[-0.9, -0.9], postlift=[False, True])
    torch.testing.assert_close(meter.time_s, torch.tensor([[DT, 0.0], [0.0, DT]]))
    torch.testing.assert_close(meter.cost_s, torch.tensor([[DT * H(2.0), 0.0], [0.0, DT * H(2.0)]]))
    assert meter.beyond_effort_steps.tolist() == [[1.0, 0.0], [0.0, 1.0]]
    torch.testing.assert_close(meter.overlap_sum, torch.tensor([[2.0, 0.0], [0.0, 2.0]]))
    torch.testing.assert_close(meter.feedforward_sum, torch.tensor([[2.0, 0.0], [0.0, 2.0]]))
    _sample(meter, 8, q=[0.0, 0.0], target=[0.0, 0.0], ff=[0.0, 0.0], postlift=[True, True])
    torch.testing.assert_close(meter.time_s, torch.tensor([[DT, DT], [0.0, 2 * DT]]))
    meter.reset(torch.tensor([1]))
    assert meter.time_s[1].tolist() == [0.0, 0.0] and meter.step_cost[1] == 0.0
    torch.testing.assert_close(meter.time_s[0], torch.tensor([DT, DT]))

def test_the_metrics_pool_exposure_and_omit_unsampled_phases():
    meter = fight.HandFeedforwardFightMeter(3, DT, 'cpu')
    _sample(meter, 1, q=[0.0, 0.0, 0.0], target=[0.3, 0.0, 0.3], ff=[-0.4, 0.0, -0.4], postlift=[True, True, False])
    _sample(meter, 2, q=[0.0, 0.0, 0.0], target=[0.3, 0.0, 0.3], ff=[-0.4, 0.0, -0.4], postlift=[True, False, False])
    ids = torch.tensor([0, 1])
    from manipulation.tasks.kestrel.core.rl.episode_metrics import EpisodePair, metric_totals, totals_means

    metrics = fight.hand_feedforward_fight_metrics(meter, ids, num_joints=1)
    post = 'Metrics/feedforward_fight/postlift'
    rate = 2 * DT * H(2.0) / (3 * DT)
    assert isinstance(metrics[f'{post}/rate'], EpisodePair) and float(metrics[f'{post}/rate'].count) == 1.0
    torch.testing.assert_close(metrics[f'{post}/rate'].sum, torch.tensor(rate))
    torch.testing.assert_close(metrics[f'{post}/fight_share'].sum, torch.tensor(2.0 / 3.0))
    torch.testing.assert_close(metrics[f'{post}/J'], torch.tensor(DT * H(2.0)))
    only_prelift = fight.hand_feedforward_fight_metrics(meter, torch.tensor([2]), num_joints=1)
    # The phase these episodes never sampled: its pooled values add nothing (count 0, a finite 0 sum).
    unsampled = only_prelift[f'{post}/rate']
    assert float(unsampled.count) == 0.0 and float(unsampled.sum) == 0.0 and f'{post}/J' in only_prelift
    assert float(only_prelift['Metrics/feedforward_fight/prelift/rate'].count) == 1.0
    # The totals: the mean over the batches that sampled the phase; a tag no batch sampled is dropped.
    totals = metric_totals([metrics, only_prelift])
    assert totals[f'{post}/rate'] == [pytest.approx(rate), 1.0]
    means = totals_means(metric_totals([only_prelift]))
    assert f'{post}/rate' not in means and f'{post}/J' in means

def test_the_tracker_samples_its_hand_state_with_the_synchronized_latch():
    tracker = TaskStateTracker.__new__(TaskStateTracker)
    tracker._hand_feedforward_fight = fight.HandFeedforwardFightMeter(2, DT, 'cpu')
    q = torch.tensor([[0.0, 0.1, 0.6], [0.0, 0.2, 0.0]])
    # The controller's safe limits differ on purpose: the meter reads the hand's soft (command) range at the endpoint.
    controller = SimpleNamespace(joint_pos_target=torch.tensor([[0.5, 0.3], [0.3, 0.0]]), safe_joint_pos_limits=torch.tensor([[-1.0, 0.2], [-1.0, 0.2]]).expand(2, 2, 2), _scaled_joint_limits=lambda limits: (limits[..., 0], limits[..., 1]))
    endpoint = torch.tensor([[-1.0, 0.5], [-1.0, 0.5]]).expand(2, 2, 2)
    hand = SimpleNamespace(_joint_ids=[2, 0], command_joint_limits=endpoint, command_joint_limits_at=lambda joint_pos: endpoint, controller=controller, feedforward_torque=torch.tensor([[0.3, -0.4], [-0.4, 0.0]]))
    tracker._env = SimpleNamespace(common_step_counter=3, action_manager=SimpleNamespace(get_term=lambda name: hand))
    tracker._robot = SimpleNamespace(data=SimpleNamespace(joint_pos=SimpleNamespace(torch=q)))
    actuator = SimpleNamespace(stiffness=torch.full((2, 4), 2.0), effort_limit=torch.full((2, 4), 1.0))
    tracker._hand_over_limit = SimpleNamespace(actuator=actuator, columns=torch.tensor([3, 1]), unit=torch.tensor([0.1, 0.1]),
                                               nominal_stiffness=actuator.stiffness.index_select(1, torch.tensor([3, 1])))
    tracker.lifecycle = SimpleNamespace(prelift_latched=torch.tensor([True, False]))
    tracker.sample_hand_feedforward_fight()
    torch.testing.assert_close(tracker.hand_feedforward_fight_meter.step_cost, torch.tensor([H(2.0), H(2.0)]))
    torch.testing.assert_close(tracker.hand_feedforward_fight_meter.time_s, torch.tensor([[0.0, DT], [DT, 0.0]]))


def _projection_tracker(coupled):
    """Held 0.9 against bounds of the last command update reaching 1.0, while the soft range at the endpoint joints ends
    at 0.5: with the coupled side soft limits an FE partner moved; without them a reset left the held target beyond the
    scalar soft range."""
    tracker = TaskStateTracker.__new__(TaskStateTracker)
    tracker._hand_feedforward_fight = fight.HandFeedforwardFightMeter(1, DT, 'cpu')
    controller = SimpleNamespace(joint_pos_target=torch.tensor([[0.9]]), safe_joint_pos_limits=torch.tensor([[[-1.0, 1.0]]]), _scaled_joint_limits=lambda limits: (limits[..., 0], limits[..., 1]))
    hand = SimpleNamespace(_joint_ids=[0], coupled_side_soft_limits=coupled, command_joint_limits_at=lambda joint_pos: torch.tensor([[[-1.0, 0.5]]]), controller=controller, feedforward_torque=torch.tensor([[-1.5]]))
    tracker._env = SimpleNamespace(common_step_counter=3, action_manager=SimpleNamespace(get_term=lambda name: hand))
    tracker._robot = SimpleNamespace(data=SimpleNamespace(joint_pos=SimpleNamespace(torch=torch.tensor([[0.0]]))))
    actuator = SimpleNamespace(stiffness=torch.full((1, 1), 2.0), effort_limit=torch.full((1, 1), 1.0))
    tracker._hand_over_limit = SimpleNamespace(actuator=actuator, columns=torch.tensor([0]), unit=torch.tensor([0.1]),
                                               nominal_stiffness=actuator.stiffness.index_select(1, torch.tensor([0])))
    tracker.lifecycle = SimpleNamespace(prelift_latched=torch.tensor([False]))
    tracker.sample_hand_feedforward_fight()
    return tracker.hand_feedforward_fight_meter.step_cost


def test_with_coupled_side_limits_the_tracker_projects_a_stale_held_target_into_the_endpoint_range():
    # P = Kp (Pi_C(0.9) - 0) = 1.0 against tau_ff -1.5: overlap 1.0 = 5 increments (unprojected it would be 7.5).
    torch.testing.assert_close(_projection_tracker(True), torch.tensor([H(5.0)]))


def test_without_coupled_side_limits_the_tracker_also_projects_a_held_target_beyond_the_soft_range():
    # A reset from measured joints beyond the scalar soft range: Pi(0.9) = 0.5, P = 1.0 against -1.5, overlap 1.0 =
    # 5 increments as with the coupling (the held 0.9 against the update bounds would give 7.5).
    torch.testing.assert_close(_projection_tracker(False), torch.tensor([H(5.0)]))

def _term(weight=-1.0, cost=0.02):
    env = SimpleNamespace(num_envs=2, device='cpu', cfg=SimpleNamespace(actions=SimpleNamespace(task_state=SimpleNamespace(feedforward_fight_cost_rate=cost))))
    return (FeedforwardFightCost(SimpleNamespace(weight=weight, params={}), env), env)

def test_the_reward_term_returns_the_coefficient_times_the_sampled_cost(monkeypatch):
    meter = fight.HandFeedforwardFightMeter(2, DT, 'cpu')
    calls = []
    tracker = SimpleNamespace(hand_feedforward_fight_meter=meter, sync_latest=lambda: calls.append('sync'), sample_hand_feedforward_fight=lambda: (calls.append('sample'), _sample(meter, 1, q=[0.0, 0.0], target=[0.3, 0.0], ff=[-0.4, 0.0])))
    monkeypatch.setattr(safety, 'get_task_state', lambda _: tracker)
    term, env = _term()
    torch.testing.assert_close(term(env), torch.tensor([0.02 * H(2.0), 0.0]))
    assert calls == ['sync', 'sample']
    free, env = _term(cost=0.0)
    torch.testing.assert_close(free(env), torch.zeros(2))
    monkeypatch.setattr(safety, 'get_task_state', lambda _: SimpleNamespace(hand_feedforward_fight_meter=None))
    torch.testing.assert_close(term(env), torch.zeros(2))
    with pytest.raises(ValueError, match='weight -1'):
        _term(weight=-0.02)

def test_a_positive_cost_needs_the_term_with_weight_minus_one():
    term = FeedforwardFightCost.__new__(FeedforwardFightCost)

    def env(active, func, weight, cost=0.02):
        term_cfg = SimpleNamespace(func=func, weight=weight)
        return SimpleNamespace(cfg=SimpleNamespace(actions=SimpleNamespace(task_state=SimpleNamespace(feedforward_fight_cost_rate=cost))), reward_manager=SimpleNamespace(active_terms=active, get_term_cfg=lambda _: term_cfg))
    validate_hand_feedforward_fight_term(env(['feedforward_fight_cost'], term, -1.0))
    validate_hand_feedforward_fight_term(env([], None, 0.0, cost=0.0))
    for bad in (env([], term, -1.0), env(['feedforward_fight_cost'], object(), -1.0), env(['feedforward_fight_cost'], term, -0.02)):
        with pytest.raises(ValueError, match='feedforward_fight_cost'):
            validate_hand_feedforward_fight_term(bad)

def _state(cost):
    return SimpleNamespace(feedforward_fight_cost_rate=cost)

def test_the_contract_entry_exists_only_with_a_positive_cost_and_validates():
    assert hand_feedforward_fight_contract(_state(0.0)) is None
    with pytest.raises(AttributeError, match='feedforward_fight_cost_rate'):
        hand_feedforward_fight_contract(SimpleNamespace())
    entry = hand_feedforward_fight_contract(_state(0.02))
    assert entry['kind'] == HAND_FEEDFORWARD_FIGHT_KIND and entry['per_second'] == 0.02
    require_equal(dict(entry), entry, {}, what='contract')
    for bad in ({**entry, 'per_second': 0.0}, {**entry, 'per_second': -0.02}, {**entry, 'per_second': None}, {**entry, 'kind': 'x'}, {**entry, 'overlap': 'x'}, {key: value for key, value in entry.items() if key != 'damping'}):
        with pytest.raises(IncompatibleCheckpoint, match='differs'):
            require_equal(bad, entry, {}, what='contract')
    for cost in (-0.02, math.nan, math.inf, True):
        with pytest.raises(ValueError, match='finite and not negative'):
            hand_feedforward_fight_contract(_state(cost))


def _runner(factory, options, *, cost):
    runner = factory(**options)
    runner.task_env.cfg.actions.task_state.feedforward_fight_cost_rate = cost
    runner._contract, runner._contract_sources = runner.build_contract()
    assert ('feedforward_fight' in runner._contract['shared']['hand_control_costs']) == (cost > 0.0)
    return runner

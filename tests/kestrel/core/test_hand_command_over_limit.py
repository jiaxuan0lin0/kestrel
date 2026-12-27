from __future__ import annotations

from manipulation.tasks.kestrel.core.checkpoint.store import require_equal


def _roundtrip_shared(shared, stage='contact_sapg'):
    import io

    from manipulation.tasks.kestrel.core.checkpoint import schema, store
    actor = {'weight': torch.tensor([0.25, -0.75])}
    contract = {'shared': shared, 'stage': {}, 'training': {}}
    state = {'target_sampler': {}}
    payload = store.payload({'actor_state_dict': actor, 'critic_state_dict': {}, 'optimizer_state_dict': {}}, 7, stage, contract, state, [], None)
    stream = io.BytesIO()
    torch.save(payload, stream)
    stream.seek(0)
    restored = torch.load(stream, weights_only=True)
    header = schema.read_header(restored)
    require_equal(header.contract, contract, {}, what='fresh shared contract')
    assert header.stage == stage and restored['iter'] == 7
    torch.testing.assert_close(restored['actor_state_dict']['weight'], actor['weight'], rtol=0, atol=0)
import math
from types import SimpleNamespace

import pytest
import torch

from tests.kestrel.fakes import LiveSensing

import manipulation.tasks.kestrel.core.task_state.tracker as task_state_module
from manipulation.controllers.h22_mit import (
    H22MITController,
    H22MITControllerCfg,
)
from manipulation.robots import H22_JOINT_NAMES
from manipulation.tasks.kestrel.core.control.actions import H22MITAction
from manipulation.tasks.kestrel.core.control.joint_index import NewtonPDGroup
from manipulation.tasks.kestrel.core.mdp.rewards import (
    hand_command_over_limit_cost,
)
from manipulation.tasks.kestrel.core.sensing.hand_command_over_limit import (
    HAND_OVER_LIMIT_METRIC_JOINTS,
    HAND_STATE_COST_UNIT_RAD,
    RANGE_SCALE,
    HandOverLimitMeter,
    hand_actuator_columns,
    hand_state_cost_unit_rad,
    over_limit_cost,
    torque_over_limit,
)
from manipulation.tasks.kestrel.core.task_state.tracker import (
    TaskStateCfg,
    TaskStateTracker,
)
from manipulation.tasks.kestrel.core.sensing.hand_feedforward_bias import joint_fingers
from tests.kestrel.fakes import attach_hand_limit_doubles, complete_tracker

# A full command increment of these unit tests and the held-state cost unit s0 (fixed 0.075 rad at any rate and speed).
INCREMENT = 0.075
PHYSICS_DT = 1.0 / 240.0
CONTROL_DT = 12 * PHYSICS_DT


def test_the_state_parts_use_a_fixed_cost_unit_and_a_full_speed_push_costs_the_same_at_any_rate():
    """u and b (held state) are charged in the fixed s0 = 0.075 rad, not in the control step's increment; the
    discarded request c of a step is a speed fraction: one second of pushing a bound at full speed costs 1 at 20 and
    at 60 Hz (RANGE_SCALE H(1) = 1 per second)."""
    assert HAND_STATE_COST_UNIT_RAD == 0.075
    torch.testing.assert_close(hand_state_cost_unit_rad(22), torch.full((22,), INCREMENT))
    for rate_hz in (20.0, 60.0):
        increment = 1.5 / rate_hz
        controller = H22MITController(H22MITControllerCfg(action_scale_rad=increment), num_envs=1, num_joints=1,
                                         device='cpu')
        controller.record_discarded_requests()
        q, limits = torch.full((1, 1), 0.3), torch.tensor([[[-0.2, 0.3]]])
        controller.reset(q)
        cost = 0.0
        for _ in range(int(rate_hz)):
            controller.set_bounded_command(torch.ones(1, 1), q, limits)
            cost += RANGE_SCALE * float(over_limit_cost(controller.discarded_request / increment)) / rate_hz
        assert cost == pytest.approx(1.0), rate_hz
    # The same torque excess, the same u at both rates (the increment is not involved).
    unit = hand_state_cost_unit_rad(1)
    u = torque_over_limit(torch.tensor([[2.3]]), torch.tensor([[2.0]]), torch.tensor([[4.0]]), unit)
    assert u.item() == pytest.approx(0.3 / (4.0 * INCREMENT))

def _h(x):
    return math.sqrt(1.0 + x * x) - 1.0

def test_the_torque_part_is_zero_up_to_the_limit_and_grows_without_bound_beyond():
    effort, kp = (torch.full((1, 5), 2.0), torch.full((1, 5), 4.0))
    inside = torch.tensor([[0.0, 1.9, 2.0, -2.0, -1.0]])
    assert not torque_over_limit(inside, effort, kp, torch.tensor(INCREMENT)).any()
    beyond = torch.tensor([[2.0001, -2.0001, 2.3, -2.3, 2.0 + 0.9]])
    u = torque_over_limit(beyond, effort, kp, torch.tensor(INCREMENT))
    torch.testing.assert_close(u, (beyond.abs() - 2.0) / (4.0 * INCREMENT))
    cost = over_limit_cost(u).flatten()
    assert 0.0 < cost[0] < 1e-06, 'quadratic near the limit, no dead band'
    assert cost[0] == cost[1] and cost[2] == cost[3], 'sign symmetric'
    assert cost[2].item() == pytest.approx(_h(1.0)) and cost[4].item() == pytest.approx(_h(3.0))
    deep = over_limit_cost(torch.tensor([10.0, 50.0, 1000000.0]))
    torch.testing.assert_close(deep, torch.tensor([_h(10.0), _h(50.0), 1000000.0 - 1.0]))
    marginal = over_limit_cost(torch.tensor([20.0, 21.0])).diff()
    assert marginal.item() == pytest.approx(1.0, abs=0.002), 'linear tail: one cost unit per increment, no bound'

def test_equal_motor_sums_cost_the_same_including_pd_feedforward_cancellation():
    kp, kd, effort = (torch.full((3, 1), 4.0), torch.full((3, 1), 0.1), torch.full((3, 1), 2.0))
    q, qdot = (torch.zeros(3, 1), torch.full((3, 1), 0.5))
    target = torch.tensor([[(2.6 + 0.05) / 4.0], [(1.6 + 0.05) / 4.0], [(6.6 + 0.05) / 4.0]])
    feedforward = torch.tensor([[0.0], [1.0], [-4.0]])
    computed = kp * (target - q) - kd * qdot + feedforward
    cost = over_limit_cost(torque_over_limit(computed, effort, kp, torch.tensor(INCREMENT))).flatten()
    torch.testing.assert_close(cost, cost[:1].expand(3))
    assert cost[0] > 0.0

class _HandGroup(NewtonPDGroup):
    """The explicit hand PD group view (core/control/joint_index.NewtonPDGroup) of an articulation whose 22 joints are
    in reversed joint-name order: its effort telemetry is the group's computed effort (N, 22), written by the tests."""
    computed_effort = None

    def __init__(self, n):
        self.joint_names = list(reversed(H22_JOINT_NAMES))
        self.joint_indices = torch.arange(22)
        self.computed_effort = torch.zeros(n, 22)
        self.effort_limit = torch.arange(1.0, 23.0).flip(0).repeat(n, 1)
        self.stiffness = torch.full((n, 22), 4.0)

    @property
    def effort_telemetry(self):
        return self.computed_effort


def _robot(*groups):
    """A robot whose actuator groups (joint_index.actuator_groups) are ``groups``."""
    return SimpleNamespace(_task_actuator_groups={f'group_{index}': group for index, group in enumerate(groups)})


def test_actuator_columns_follow_the_joint_names():
    _, columns = hand_actuator_columns(_robot(_HandGroup(1)), H22_JOINT_NAMES, 'cpu')
    assert columns.tolist() == list(reversed(range(22)))
    with pytest.raises(ValueError, match='one explicit PD group'):
        hand_actuator_columns(_robot(_HandGroup(1), _HandGroup(1)), H22_JOINT_NAMES, 'cpu')

def _controller(record: bool) -> H22MITController:
    controller = H22MITController(H22MITControllerCfg(action_scale_rad=INCREMENT), num_envs=3, num_joints=2, device='cpu')
    if record:
        controller.record_discarded_requests()
    return controller

def test_the_controller_records_the_request_its_clamp_discards_without_changing_the_target():
    limits = torch.tensor([[-0.2, 0.3], [0.0, 1.0]]).repeat(3, 1, 1)
    q = torch.tensor([[0.29, 0.5], [0.3, 0.0], [0.0, 0.98]])
    recorded, plain = (_controller(True), _controller(False))
    assert plain.discarded_request is None
    for controller in (recorded, plain):
        controller.reset(q)
    actions = torch.tensor([[1.0, 0.0], [0.0, -0.5], [0.5, 1.0]])
    for controller in (recorded, plain):
        controller.set_bounded_command(actions, q, limits)
    torch.testing.assert_close(recorded.joint_pos_target, plain.joint_pos_target, rtol=0.0, atol=0.0)
    requested = q + actions * INCREMENT
    expected = (requested - limits[..., 1]).clamp_min(0.0) + (limits[..., 0] - requested).clamp_min(0.0)
    torch.testing.assert_close(recorded.discarded_request, expected)
    assert recorded.discarded_request[0, 0].item() == pytest.approx(0.29 + INCREMENT - 0.3)
    assert recorded.discarded_request[1, 0] == 0 and recorded.discarded_request[1, 1].item() == pytest.approx(0.5 * INCREMENT)
    recorded.set_bounded_command(torch.zeros(3, 2), q, limits)
    assert not recorded.discarded_request.any()
    recorded.set_bounded_command(actions, q, limits)
    recorded.reset(q, torch.tensor([0]))
    assert not recorded.discarded_request[0].any() and recorded.discarded_request[2].any()

def test_the_action_term_reports_the_discarded_request_in_increments():
    controller = _controller(True)
    term = H22MITAction.__new__(H22MITAction)
    term._sensors = LiveSensing()
    term._controller = controller
    q = torch.full((3, 2), 0.29)
    controller.reset(q)
    controller.set_bounded_command(torch.ones(3, 2), q, torch.tensor([[-0.2, 0.3], [-1.0, 1.0]]).repeat(3, 1, 1))
    torch.testing.assert_close(term.discarded_request_increments[:, 0], torch.full((3,), (0.29 + INCREMENT - 0.3) / INCREMENT))
    assert not term.discarded_request_increments[:, 1].any()
    term._controller = _controller(False)
    with pytest.raises(RuntimeError, match='Contact and Grasp stages only'):
        term.discarded_request_increments

def test_the_meter_charges_the_tick_mean_torque_part_and_only_meters_the_two_range_parts():
    """12-11: the range parts c and d are metered (their step costs, integrals and counts) but not charged: the step
    cost is the torque part (plus the bias part, zero here); the PPO bounds loss prices the discards instead."""
    meter = HandOverLimitMeter(2, 3, PHYSICS_DT, CONTROL_DT, 'cpu', joint_finger=torch.tensor([0, 1, 2]))
    postlift = torch.tensor([False, True])
    u_of = lambda tick: torch.tensor([[2.0 * (tick % 2), 0.0, 0.0], [1.0, 1.0, 0.0]])
    c = torch.tensor([[0.0, 0.5, 0.0], [1.0, 0.0, 0.0]])
    d = torch.tensor([[0.0, 0.0, 0.25], [0.0, 0.0, 0.0]])
    tick = 0
    for _ in range(2):
        meter.begin_control_step(c, d)
        meter.sample(tick, u_of(tick), postlift)
        for _substep in range(12):
            tick += 1
            meter.sample(tick, u_of(tick), postlift)
        meter.sample(tick, u_of(tick), postlift)
    assert meter.torque_step_ticks == 12
    torque = torch.stack([over_limit_cost(u_of(k)).sum(-1) for k in range(tick - 11, tick + 1)]).mean(0)
    range_part = over_limit_cost(c).sum(-1)
    ff_part = over_limit_cost(d).sum(-1)
    torch.testing.assert_close(meter.step_cost, torque)
    assert meter.step_cost[0].item() == pytest.approx(0.5 * _h(2.0))
    torch.testing.assert_close(meter.range_step_cost, range_part)
    torch.testing.assert_close(meter.ff_range_step_cost, ff_part)
    assert ff_part[0].item() == pytest.approx(_h(0.25)) and ff_part[1] == 0
    torch.testing.assert_close(meter.ff_range_cost_s, 2 * CONTROL_DT * ff_part)
    assert meter.ff_range_steps.tolist() == [[0.0, 0.0, 2.0], [0.0, 0.0, 0.0]]
    total = torch.stack([over_limit_cost(u_of(k)).sum(-1) for k in range(0, tick + 1)]).sum(0) * PHYSICS_DT
    torch.testing.assert_close(meter.torque_cost_s, total)
    torch.testing.assert_close(meter.torque_cost_postlift_s, total * postlift)
    torch.testing.assert_close(meter.range_cost_s, 2 * CONTROL_DT * range_part)
    assert meter.range_steps.tolist() == [[0.0, 2.0, 0.0], [2.0, 0.0, 0.0]] and meter.steps.tolist() == [2.0, 2.0]
    assert meter.torque_ticks[0].tolist() == [12.0, 0.0, 0.0] and meter.u_max[1].tolist() == [1.0, 1.0, 0.0]
    meter.reset(torch.tensor([1]))
    assert meter.torque_cost_s[1] == 0 and meter.range_cost_s[1] == 0 and (meter.u_max[1].sum() == 0)
    assert meter.range_step_cost[1] == 0 and meter.torque_cost_s[0] > 0
    meter.reset(torch.tensor([0]))
    assert meter.ff_range_cost_s[0] == 0 and meter.ff_range_step_cost[0] == 0 and not meter.ff_range_steps[0].any()
    meter.begin_control_step(torch.zeros(2, 3), torch.zeros(2, 3))
    assert not meter.step_cost.any()
    # The parts of a step's request are c and d only: no other record enters the cost.
    assert not any(name.startswith('stop_') for name in vars(meter)), 'no hard-stop rejection part'

def _tracker_with_meter(n=2, *, postlift=False):
    actuator = _HandGroup(n)
    _, columns = hand_actuator_columns(_robot(actuator), H22_JOINT_NAMES, 'cpu')
    tracker = TaskStateTracker.__new__(TaskStateTracker)
    tracker.cfg = TaskStateCfg()
    tracker._hand_over_limit = SimpleNamespace(meter=HandOverLimitMeter(n, 22, PHYSICS_DT, CONTROL_DT, 'cpu', joint_finger=joint_fingers(H22_JOINT_NAMES)), actuator=actuator, columns=columns, unit=hand_state_cost_unit_rad(22), nominal_stiffness=actuator.stiffness.index_select(1, columns), tick=None)
    tracker.lifecycle = SimpleNamespace(prelift_latched=torch.full((n,), postlift))
    attach_hand_limit_doubles(tracker, n)
    return (complete_tracker(tracker, n), actuator)

def test_the_tracker_samples_the_actuators_computed_effort_by_joint_name():
    tracker, actuator = _tracker_with_meter()
    canonical_effort = torch.arange(1.0, 23.0)
    index_pip = H22_JOINT_NAMES.index('right_index_PIP')
    actuator.computed_effort[0, 21 - index_pip] = canonical_effort[index_pip] + 0.3
    actuator.computed_effort[1, 21 - index_pip] = canonical_effort[index_pip]
    tracker.hand_over_limit_meter.begin_control_step(torch.zeros(2, 22), torch.zeros(2, 22))
    TaskStateTracker._sample_hand_over_limit(tracker, 7)
    meter = tracker.hand_over_limit_meter
    assert meter.torque_step_ticks == 1
    assert meter.u_max[0, index_pip].item() == pytest.approx(1.0, rel=1e-05)
    assert meter.u_max[0].sum().item() == pytest.approx(1.0, rel=1e-05) and (not meter.u_max[1].any())
    assert meter.step_cost[0].item() == pytest.approx(_h(1.0), rel=1e-05) and meter.step_cost[1] == 0
    metrics = TaskStateTracker._hand_over_limit_episode_metrics(tracker, torch.tensor([0, 1]))
    assert metrics['Metrics/hand_command_over_limit/index_PIP/u_max'].item() == pytest.approx(0.5, rel=1e-05)
    assert metrics['Metrics/hand_command_over_limit/torque_share'].item() == pytest.approx(1.0 / 44.0)
    assert metrics['Metrics/hand_command_over_limit/ticks_per_step'].item() == 1.0
    assert {f'Metrics/hand_command_over_limit/{name.removeprefix('right_')}/range_share' for name in HAND_OVER_LIMIT_METRIC_JOINTS} <= set(metrics)
    bare = TaskStateTracker.__new__(TaskStateTracker)
    bare._hand_over_limit = None
    assert TaskStateTracker.hand_over_limit_meter.fget(bare) is None

def test_process_actions_starts_the_step_with_the_hand_terms_discarded_requests():
    tracker, _ = _tracker_with_meter()
    c = torch.zeros(2, 22)
    c[1, H22_JOINT_NAMES.index('right_thumb_CMC_AA')] = 0.6
    d = torch.zeros(2, 22)
    d[0, H22_JOINT_NAMES.index('right_thumb_IP')] = 0.5
    # The tracker reads exactly the two discard records of the hand term (a namespace without any other attribute).
    hand = SimpleNamespace(discarded_request_increments=c, feedforward_discard_increments=d)
    tracker._empty_actions = torch.zeros(2, 0)
    tracker._env = SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda name: {'hand': hand}[name]))
    tracker._reference_pose_metrics = lambda: (None, None, None, None, None)
    tracker.lifecycle.initialize_approach_records = lambda *args: None
    started = []
    tracker.safety = SimpleNamespace(begin_control_step=lambda: started.append(True))
    TaskStateTracker.process_actions(tracker, torch.zeros(2, 0))
    meter = tracker.hand_over_limit_meter
    # Metered, not charged (12-11).
    assert not meter.step_cost.any()
    assert meter.ff_range_step_cost[0].item() == pytest.approx(_h(0.5), rel=1e-5)
    assert meter.range_step_cost[1].item() == pytest.approx(_h(0.6), rel=1e-5)
    assert meter.range_steps[1].sum() == 1 and meter.ff_range_steps[0].sum() == 1 and meter.steps.tolist() == [1.0, 1.0]
    assert started == [True]

def test_the_reward_is_the_step_cost_and_sums_to_weight_times_the_integrals(monkeypatch):
    tracker, actuator = _tracker_with_meter()
    synced = []
    tracker.sync_latest = lambda: synced.append(True)
    monkeypatch.setattr(task_state_module, 'get_task_state', lambda env: tracker)
    weight = -0.15
    torch.manual_seed(0)
    reward_sum = torch.zeros(2)
    tick = 0
    for _ in range(5):
        tracker.hand_over_limit_meter.begin_control_step(torch.rand(2, 22), 0.9 * torch.rand(2, 22))
        for _substep in range(12):
            tick += 1
            actuator.computed_effort = (2.0 * torch.rand(2, 22) - 1.0) * 1.3 * actuator.effort_limit
            TaskStateTracker._sample_hand_over_limit(tracker, tick)
        reward_sum += hand_command_over_limit_cost(None) * weight * CONTROL_DT
    assert len(synced) == 5
    meter = tracker.hand_over_limit_meter
    torch.testing.assert_close(reward_sum / weight, meter.torque_cost_s)
    assert bool((meter.range_cost_s > 0).all() and (meter.ff_range_cost_s > 0).all())
    tracker._hand_over_limit = None
    with pytest.raises(RuntimeError, match='Grasp reward'):
        hand_command_over_limit_cost(None)

def test_a_fully_discarded_increment_costs_nothing_and_the_torque_part_stays_unscaled(monkeypatch):
    assert RANGE_SCALE == 1.0 + math.sqrt(2.0) and RANGE_SCALE * _h(1.0) == pytest.approx(1.0)
    tracker, actuator = _tracker_with_meter()
    tracker.sync_latest = lambda: None
    monkeypatch.setattr(task_state_module, 'get_task_state', lambda env: tracker)
    index_pip = H22_JOINT_NAMES.index('right_index_PIP')
    c = torch.zeros(2, 22)
    c[0, index_pip] = 1.0
    tracker.hand_over_limit_meter.begin_control_step(c, torch.zeros(2, 22))
    actuator.computed_effort[1, 21 - index_pip] = actuator.effort_limit[1, 21 - index_pip] + 4.0 * INCREMENT
    TaskStateTracker._sample_hand_over_limit(tracker, 1)
    torch.testing.assert_close(hand_command_over_limit_cost(None), torch.tensor([0.0, _h(1.0)]))
    assert tracker.hand_over_limit_meter.range_step_cost[0].item() == pytest.approx(_h(1.0))

def test_shared_contract_storage_round_trip():
    _roundtrip_shared({"supplemental": {"value": 1}})


def test_a_moved_bound_projects_the_held_target_before_the_increment():
    """Anti-windup: when the command bound lies inside the held target (the bound moved - a coupled range shrinks under
    it - or a reset left the target beyond it), a zero action discards nothing, an inward action moves from the bound,
    and only a real push past it is discarded."""
    controller = _controller(True)
    q = torch.zeros(3, 2)
    wide = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]]).repeat(3, 1, 1)
    controller.reset(q)
    controller.set_bounded_command(torch.tensor([[1.0, 0.0]] * 3), q, wide)
    controller._joint_pos_target[:, 0] = 0.4
    narrow = wide.clone()
    narrow[:, 0, 1] = 0.1
    actions = torch.tensor([[0.0, 0.0], [-1.0, 0.0], [1.0, 0.0]])
    controller.set_bounded_command(actions, q, narrow)
    step = INCREMENT                                   # the controller scales the bounded action linearly
    assert controller.discarded_request[0, 0] == 0 and controller.joint_pos_target[0, 0].item() == pytest.approx(0.1)
    assert controller.discarded_request[1, 0] == 0
    assert controller.joint_pos_target[1, 0].item() == pytest.approx(0.1 - step)
    assert controller.discarded_request[2, 0].item() == pytest.approx(step)
    assert controller.joint_pos_target[2, 0].item() == pytest.approx(0.1)

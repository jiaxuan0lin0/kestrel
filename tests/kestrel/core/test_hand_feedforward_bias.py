"""Feed-forward bias part of the hand over-limit cost (user 11-05; ported from the old-code experiment copy
aot_contact81_coupled_cost_D_r16e2, revised with the bounded feed-forward accumulator: the own-FF excursion beyond the
soft range is always charged, the drive a hard stop blocks only in free air)."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from manipulation.robots import H22_JOINT_NAMES
from manipulation.tasks.kestrel.core.sensing import hand_feedforward_bias as fb
from manipulation.tasks.kestrel.core.sensing.hand_command_over_limit import (
    RANGE_SCALE,
    HandOverLimitMeter,
    over_limit_cost,
)
from manipulation.tasks.kestrel.core.task_state.tracker import TaskStateCfg, TaskStateTracker
from tests.kestrel.fakes import attach_hand_limit_doubles, complete_tracker

J = len(H22_JOINT_NAMES)
NAMES = H22_JOINT_NAMES
DEG = math.radians
# The held-state cost unit s0 (fixed 0.075 rad; hand_command_over_limit.hand_state_cost_unit_rad) at any rate.
INCREMENT = 0.075
KP = 4.0
PHYSICS_DT = 1.0 / 240.0
CONTROL_DT = 12 * PHYSICS_DT


def t(*values):
    return torch.tensor([list(values)], dtype=torch.float32)


# ----------------------------------------------------------------------------------------------- pure formulas
def amount(q, lo, hi, target, ff, kp=2.0, hard_lo=-1.0, hard_hi=1.0):
    return float(fb.feedforward_bias_amount(t(q), t(lo), t(hi), t(target), t(ff), t(kp), t(hard_lo), t(hard_hi))[0, 0])


def test_inside_the_range_nothing_is_charged_whatever_the_feedforward():
    assert amount(0.1, -0.2, 0.2, 0.2, 5.0) == 0.0
    assert amount(-0.19, -0.2, 0.2, -0.2, -5.0) == 0.0


def test_beyond_the_range_only_the_overlap_with_the_feedforward_equilibrium_is_charged():
    # q 0.1 beyond u; v = 0.2 + 0.4 / 2 = 0.4, 0.2 beyond u: the measured 0.1 is charged.
    assert amount(0.3, -0.2, 0.2, 0.2, 0.4) == pytest.approx(0.1)
    # Large excursion, small own feed-forward (v 0.02 beyond u): only 0.02.
    assert amount(0.5, -0.2, 0.2, 0.2, 0.04) == pytest.approx(0.02)
    # Pushed out by a contact or a neighbour (feed-forward zero or inward): nothing.
    assert amount(0.5, -0.2, 0.2, 0.2, 0.0) == 0.0
    assert amount(0.5, -0.2, 0.2, 0.2, -0.3) == 0.0
    # Lower side mirrors it.
    assert amount(-0.3, -0.2, 0.2, -0.2, -0.4) == pytest.approx(0.1)


def test_a_stale_held_target_beyond_a_moved_bound_is_projected_first():
    assert amount(0.3, -0.2, 0.2, 0.5, 0.0) == 0.0


def test_hard_stop_blocked_drive_is_charged_at_coincident_and_separate_stops():
    # Coincident soft / hard lower stop at 0 (thumb IP): q rests on it, v = -0.1 -> the blocked 0.1.
    assert amount(0.0, 0.0, 1.5, 0.0, -0.2, hard_lo=0.0, hard_hi=1.6) == pytest.approx(0.1)
    assert amount(0.00005, 0.0, 1.5, 0.0, -0.2, hard_lo=0.0, hard_hi=1.6) == pytest.approx(0.1, abs=1e-6)
    assert amount(0.01, 0.0, 1.5, 0.0, -0.2, hard_lo=0.0, hard_hi=1.6) == 0.0
    # Soft -5 deg, hard -10 deg: at the hard stop with v at -15 deg -> motion 5 + stop 5 = [l - v]+.
    a = amount(DEG(-10.0), DEG(-5.0), 1.5, DEG(-5.0), 2.0 * DEG(-10.0), hard_lo=DEG(-10.0))
    assert a == pytest.approx(DEG(10.0), abs=1e-6)
    assert amount(1.0, -0.2, 1.0, 1.0, 0.3, hard_hi=1.0) == pytest.approx(0.15)
    assert amount(1.0, -0.2, 1.0, 1.0, -0.3, hard_hi=1.0) == 0.0


def test_parts_split_the_excursion_from_the_blocked_stop_drive():
    # Pinky CMC-like joint: soft [0, 15] deg, hard [0, 25] deg, held at the upper hard stop with the target at 15 deg.
    kp = 1.75
    q, lo, hi, z, f = t(DEG(25.0)), t(0.0), t(DEG(15.0)), t(DEG(15.0)), t(0.5285)
    motion, stop = fb.feedforward_bias_parts(q, lo, hi, z, f, t(kp), t(0.0), t(DEG(25.0)))
    assert float(motion[0, 0]) == pytest.approx(DEG(10.0), abs=1e-6), "FF cancelling the pull-back beyond the bound"
    assert float(stop[0, 0]) == pytest.approx(0.5285 / kp - DEG(10.0), abs=1e-6), "the drive the hard stop blocks"
    total = fb.feedforward_bias_amount(q, lo, hi, z, f, t(kp), t(0.0), t(DEG(25.0)))
    assert float(total[0, 0]) == pytest.approx(0.5285 / kp, abs=1e-6)


def test_finger_maps():
    assert fb.joint_fingers(NAMES).tolist() == [0] * 5 + [1] * 4 + [2] * 4 + [3] * 4 + [4] * 5


# ------------------------------------------------------------------------------------- tracker / meter integration
def make_tracker(n=3):
    class IdealPDActuator:
        """The explicit hand PD group's view (core/control/joint_index.NewtonPDGroup): articulation = group order."""
        is_implicit_model = False
        joint_names = list(reversed(H22_JOINT_NAMES))

        def __init__(self):
            self.joint_indices = torch.arange(J)
            self.effort_telemetry = torch.zeros(n, J)
            self.effort_limit = torch.full((n, J), 10.0)
            self.stiffness = torch.full((n, J), KP)

    actuator = IdealPDActuator()
    columns = torch.tensor([actuator.joint_names.index(name) for name in H22_JOINT_NAMES])
    tracker = TaskStateTracker.__new__(TaskStateTracker)
    tracker.cfg = TaskStateCfg()
    meter = HandOverLimitMeter(n, J, PHYSICS_DT, CONTROL_DT, "cpu", joint_finger=fb.joint_fingers(NAMES))
    tracker._hand_over_limit = SimpleNamespace(meter=meter, actuator=actuator, columns=columns,
                                               nominal_stiffness=actuator.stiffness.index_select(1, columns).clone(),
                                               unit=torch.full((J,), INCREMENT), finger_support=None, tick=None)
    tracker.lifecycle = SimpleNamespace(prelift_latched=torch.zeros(n, dtype=torch.bool))
    hand, support = attach_hand_limit_doubles(tracker, n)
    return complete_tracker(tracker, n), hand, support, meter


def run_step(tracker, meter, first_tick, ticks=12, before_tick=None):
    n = tracker._env.num_envs
    meter.begin_control_step(torch.zeros(n, J), torch.zeros(n, J))
    for k in range(ticks):
        if before_tick is not None:
            before_tick(k)
        TaskStateTracker._sample_hand_over_limit(tracker, first_tick + k)
    return first_tick + ticks


def push_pinky_aa(tracker, hand, beyond=DEG(4.0), ff=0.4):
    """Pinky MCP AA beyond its lower bound -1 by ``beyond`` with an outward feed-forward."""
    j = NAMES.index("right_pinky_MCP_AA")
    tracker._robot.data.joint_pos.torch[:, j] = -1.0 - beyond
    hand.controller.joint_pos_target[:, j] = -1.0
    hand.feedforward_torque[:, j] = -ff
    return j


def test_own_feedforward_excursion_is_charged_whether_or_not_the_finger_touches_anything():
    tracker, hand, support, meter = make_tracker()
    # Ring MCP AA pushed out by the pinky without own feed-forward: not charged.
    tracker._robot.data.joint_pos.torch[:, NAMES.index("right_ring_MCP_AA")] = -1.2
    push_pinky_aa(tracker, hand)
    tick = run_step(tracker, meter, 1, ticks=1)
    tick = run_step(tracker, meter, tick)
    expected = float(over_limit_cost(torch.tensor(DEG(4.0) / INCREMENT)))
    torch.testing.assert_close(meter.bias.step_cost, torch.full((3,), expected))
    torch.testing.assert_close(meter.step_cost, torch.full((3,), RANGE_SCALE * expected), msg="native parts zero")
    pinky, ring = fb.HAND_FINGERS.index("pinky"), fb.HAND_FINGERS.index("ring")

    def touch(k):
        support.zero_()
        support[1, pinky] = True                          # env 1: the pinky presses the object
        support[2, ring] = True                           # env 2: the ring on the table (another finger)

    tick = run_step(tracker, meter, tick, before_tick=touch)
    torch.testing.assert_close(meter.bias.step_cost, torch.full((3,), expected),
                               msg="outward feed-forward beyond the soft range against the pull-back is never support")
    support[0] = True                                     # unknown contact data (a fault) does not exempt it either
    tick = run_step(tracker, meter, tick)
    torch.testing.assert_close(meter.bias.step_cost, torch.full((3,), expected))


def coincident_and_beyond_stops(tracker, hand):
    """Thumb IP at a coincident lower stop (soft = hard = -1.5) pressed into it; index DIP at a hard stop -1.5 beyond its
    soft bound -1 with an own drive past the stop. Returns the per-step costs (thumb IP stop drive, index DIP excursion,
    index DIP excursion plus stop drive)."""
    ip, dip = NAMES.index("right_thumb_IP"), NAMES.index("right_index_DIP")
    hand.soft_limits[:, ip, 0] = -1.5
    tracker._robot.data.joint_pos.torch[:, ip] = -1.5
    hand.controller.joint_pos_target[:, ip] = -1.5
    hand.feedforward_torque[:, ip] = -0.2                 # v = -1.55: 0.05 rad of drive the stop blocks
    tracker._robot.data.joint_pos.torch[:, dip] = -1.5
    hand.controller.joint_pos_target[:, dip] = -1.0
    hand.feedforward_torque[:, dip] = -2.4                # v = -1.6: 0.5 rad excursion + 0.1 rad blocked drive
    cost = lambda rad: float(over_limit_cost(torch.tensor(rad / INCREMENT)))  # noqa: E731
    return cost(0.05), cost(0.5), cost(0.6)


def test_the_stop_drive_is_exempt_for_a_supported_finger_and_the_excursion_never():
    tracker, hand, support, meter = make_tracker()
    ip_stop, dip_motion, dip_full = coincident_and_beyond_stops(tracker, hand)
    thumb, index = fb.HAND_FINGERS.index("thumb"), fb.HAND_FINGERS.index("index")

    def touch(k):
        support.zero_()
        support[1, thumb] = True                          # env 1: the thumb presses the object
        support[2, index] = True                          # env 2: the index presses the object

    tick = run_step(tracker, meter, 1, ticks=1, before_tick=touch)
    tick = run_step(tracker, meter, tick, before_tick=touch)
    assert float(meter.bias.step_cost[0]) == pytest.approx(ip_stop + dip_full), "free air: excursions and stop drives"
    assert float(meter.bias.step_cost[1]) == pytest.approx(dip_full), "supported thumb: its stop drive exempt"
    assert float(meter.bias.step_cost[2]) == pytest.approx(ip_stop + dip_motion), \
        "supported index: the stop drive exempt, the excursion (FF cancelling the pull-back) charged"
    support.zero_()
    support[0] = True                                     # unknown data (a fault) counts as support for the stop drive
    tick = run_step(tracker, meter, tick)
    assert float(meter.bias.step_cost[0]) == pytest.approx(dip_motion)


def test_duplicate_ticks_and_resets():
    tracker, hand, support, meter = make_tracker()
    ip_stop, dip_motion, dip_full = coincident_and_beyond_stops(tracker, hand)
    tick = run_step(tracker, meter, 1, ticks=1)
    tick = run_step(tracker, meter, tick)
    assert float(meter.bias.step_cost[0]) == pytest.approx(ip_stop + dip_full)
    before = meter.bias.tick_cost_unsupported.clone()
    for k in range(tick - 12, tick):
        TaskStateTracker._sample_hand_over_limit(tracker, k)
    torch.testing.assert_close(meter.bias.tick_cost_unsupported, before)
    assert meter.bias.ticks == 12
    meter.reset(torch.tensor([0]))                        # first step after a reset: support unknown
    assert float(meter.bias.closed_cost_s[0]) == 0.0
    tick = run_step(tracker, meter, tick)
    assert float(meter.bias.step_cost[0]) == pytest.approx(dip_motion), "unknown support: only the stop drives exempt"
    assert float(meter.bias.step_cost[2]) == pytest.approx(ip_stop + dip_full)
    tick = run_step(tracker, meter, tick)
    assert float(meter.bias.step_cost[0]) == pytest.approx(ip_stop + dip_full)


def test_episode_metric_integrates_the_charged_cost():
    tracker, hand, support, meter = make_tracker()
    push_pinky_aa(tracker, hand)
    tick = run_step(tracker, meter, 1, ticks=1)
    meter.reset(torch.arange(3))
    steps = 5
    for _ in range(steps):
        tick = run_step(tracker, meter, tick)
    metrics = TaskStateTracker._hand_over_limit_episode_metrics(tracker, torch.arange(3))
    step_cost = float(meter.bias.step_cost[0])
    prefix = "Metrics/hand_command_over_limit"
    assert float(metrics[f"{prefix}/bias_J"]) == pytest.approx(steps * CONTROL_DT * step_cost), "every step charged"
    assert f"{prefix}/range_J" in metrics and f"{prefix}/ff_range_J" in metrics, "the native metrics stay"
    one = 1.0 / J
    assert float(metrics[f"{prefix}/bias_share"]) == pytest.approx(one, rel=1e-5)
    assert float(metrics[f"{prefix}/bias_unsupported_share"]) == pytest.approx(one, rel=1e-5)
    assert float(metrics[f"{prefix}/warning3_share"]) == pytest.approx(one, rel=1e-5), "pinky AA 4 deg"
    assert float(metrics[f"{prefix}/unsupported_finger_share"]) == pytest.approx(1.0)


def test_the_reward_sums_to_weight_times_all_integrals(monkeypatch):
    import manipulation.tasks.kestrel.core.task_state.tracker as task_state_module
    from manipulation.tasks.kestrel.core.mdp.rewards import hand_command_over_limit_cost

    tracker, hand, support, meter = make_tracker()
    tracker.sync_latest = lambda: None
    monkeypatch.setattr(task_state_module, "get_task_state", lambda env: tracker)
    push_pinky_aa(tracker, hand)
    tick = run_step(tracker, meter, 1, ticks=1)
    meter.reset(torch.arange(3))
    total = torch.zeros(3)
    for _ in range(4):
        tick = run_step(tracker, meter, tick)
        total += hand_command_over_limit_cost(None) * CONTROL_DT
    bias_s = meter.bias.closed_cost_s + CONTROL_DT * meter.bias.step_cost
    torch.testing.assert_close(total, meter.torque_cost_s + RANGE_SCALE * (meter.range_cost_s + meter.ff_range_cost_s
                                                                            + bias_s))

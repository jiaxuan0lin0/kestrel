"""The fused hand over-limit tick (core/sensing/hand_over_limit_tick.py) against the separate readers it replaces, tick
by tick: torque_over_limit with HandOverLimitMeter.sample and the feed-forward bias parts with
FeedforwardBiasPart.sample, on random efforts beyond and inside the limits, joints beyond the soft range and at the
hard stops, held feed-forwards, finger support and the prelift latch, across control-step boundaries."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from manipulation.robots import H22_JOINT_NAMES
from manipulation.tasks.kestrel.core.sensing.hand_command_over_limit import (
    HandOverLimitMeter,
    over_limit_cost,
    torque_over_limit,
)
from manipulation.tasks.kestrel.core.sensing.hand_feedforward_bias import (
    FEEDFORWARD_BIAS_WARNING_RAD,
    feedforward_bias_parts,
    joint_fingers,
)
from manipulation.tasks.kestrel.core.sensing.hand_over_limit_tick import HandOverLimitTick
from tests.kestrel.fakes import TensorProperty

N, J, ARTICULATION, TICKS, PER_STEP = 64, len(H22_JOINT_NAMES), 29, 12, 4
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
METER_EXACT = ("ticks", "torque_ticks", "u_max")
BIAS_EXACT = ("supported", "last_supported", "joint_ticks", "bias_joint_ticks", "unsupported_bias_joint_ticks",
              "warning_joint_ticks", "unsupported_warning_joint_ticks", "finger_ticks", "unsupported_finger_ticks")
# torch row reductions and index_add_ (their own order) and torch.hypot: a few float32 ulps.
METER_ROUNDED = ("torque_step_sum", "torque_cost_s", "torque_cost_postlift_s")
BIAS_ROUNDED = ("tick_cost_supported", "tick_cost_unsupported", "step_cost")


def _world(device, generator):
    """The explicit hand PD group (its articulation columns and a permuted column order), the robot's joint state and
    limits and the hand action term's held command, shared by both meters."""
    def uniform(low, high, *shape):
        return low + (high - low) * torch.rand(*shape, generator=generator, device=device)

    group = torch.randperm(ARTICULATION, generator=generator, device=device)[:J]
    actuator = SimpleNamespace(joint_indices=group, effort_telemetry=torch.zeros(N, ARTICULATION, device=device),
                               effort_limit=uniform(0.5, 2.0, N, J))
    hand_ids = torch.randperm(ARTICULATION, generator=generator, device=device)[:J].tolist()
    hard = torch.stack((uniform(-0.4, -0.2, N, ARTICULATION), uniform(1.4, 1.7, N, ARTICULATION)), dim=-1)
    robot = SimpleNamespace(data=SimpleNamespace(joint_pos=TensorProperty(torch.zeros(N, ARTICULATION, device=device)),
                                                 joint_pos_limits=TensorProperty(hard)))
    soft = torch.stack((uniform(-0.2, 0.0, N, J), uniform(1.2, 1.5, N, J)), dim=-1)
    hand = SimpleNamespace(_joint_ids=hand_ids, command_joint_limits=soft,
                           feedforward_torque=torch.zeros(N, J, device=device),
                           controller=SimpleNamespace(cfg=SimpleNamespace(joint_limit_scale=0.95),
                                                      joint_pos_target=torch.zeros(N, J, device=device)))
    columns = torch.randperm(J, generator=generator, device=device)
    stiffness = uniform(2.0, 5.0, N, J)
    unit = uniform(0.05, 0.1, J)
    return actuator, columns, stiffness, unit, robot, hand


def _state(actuator, columns, stiffness, unit, device):
    meter = HandOverLimitMeter(N, J, 1.0 / 240.0, 1.0 / 60.0, device, joint_finger=joint_fingers(H22_JOINT_NAMES))
    return SimpleNamespace(meter=meter, actuator=actuator, columns=columns, nominal_stiffness=stiffness, unit=unit,
                           tick=None)


def _separate(state, robot, hand, tick, postlift, support):
    """The tick as the tracker's _sample_hand_over_limit ran before the fusion."""
    actuator, columns, stiffness = state.actuator, state.columns, state.nominal_stiffness
    effort = actuator.effort_telemetry.index_select(1, actuator.joint_indices)
    u = torque_over_limit(effort.index_select(1, columns), actuator.effort_limit.index_select(1, columns), stiffness,
                          state.unit)
    state.meter.sample(tick, u, postlift)
    ids = torch.tensor(hand._joint_ids, device=u.device)
    joint_pos = robot.data.joint_pos.torch.index_select(1, ids)
    soft = hand.command_joint_limits * float(hand.controller.cfg.joint_limit_scale)
    hard = robot.data.joint_pos_limits.torch.index_select(1, ids)
    lower, upper = soft[..., 0], soft[..., 1]
    motion, stop = feedforward_bias_parts(joint_pos, lower, upper, hand.controller.joint_pos_target,
                                          hand.feedforward_torque, stiffness, hard[..., 0], hard[..., 1])
    unsupported = motion + stop
    excess = torch.maximum(joint_pos - upper, lower - joint_pos)
    state.meter.bias.sample(over_limit_cost(motion / state.unit), over_limit_cost(unsupported / state.unit), support,
                            unsupported > 0.0, excess > FEEDFORWARD_BIAS_WARNING_RAD)


@pytest.mark.parametrize("device", DEVICES)
def test_the_fused_tick_equals_the_separate_readers(device):
    generator = torch.Generator(device=device).manual_seed(5)
    actuator, columns, stiffness, unit, robot, hand = _world(device, generator)
    new, old = (_state(actuator, columns, stiffness, unit, device) for _ in range(2))
    fused = HandOverLimitTick(new, robot, hand)
    hard = robot.data.joint_pos_limits.torch
    zero = torch.zeros(N, J, device=device)
    for tick in range(TICKS):
        if tick % PER_STEP == 0:
            for state in (new, old):
                state.meter.begin_control_step(zero, zero)
        excess = torch.rand(N, J, generator=generator, device=device) - 0.6
        sign = torch.where(torch.rand(N, J, generator=generator, device=device) < 0.5, -1.0, 1.0)
        actuator.effort_telemetry.zero_()
        actuator.effort_telemetry[:, actuator.joint_indices] = sign * (actuator.effort_limit + excess)
        q = -0.45 + 2.2 * torch.rand(N, ARTICULATION, generator=generator, device=device)
        at_stop = torch.rand(N, ARTICULATION, generator=generator, device=device)
        q = torch.where(at_stop < 0.1, hard[..., 1], torch.where(at_stop < 0.2, hard[..., 0], q))
        robot.data.joint_pos.torch.copy_(q)
        hand.controller.joint_pos_target.copy_(-0.3 + 2.0 * torch.rand(N, J, generator=generator, device=device))
        hand.feedforward_torque.copy_(torch.randn(N, J, generator=generator, device=device))
        support = torch.rand(N, 5, generator=generator, device=device) < 0.4
        postlift = torch.rand(N, generator=generator, device=device) < 0.5
        fused(tick, postlift, support)
        _separate(old, robot, hand, tick, postlift, support)
        for owner, exact, rounded in ((lambda s: s.meter, METER_EXACT, METER_ROUNDED),
                                      (lambda s: s.meter.bias, BIAS_EXACT, BIAS_ROUNDED)):
            for name in exact:
                torch.testing.assert_close(getattr(owner(new), name), getattr(owner(old), name), rtol=0.0, atol=0.0,
                                           msg=lambda m: f"tick {tick} {name}: {m}")
            for name in rounded:
                torch.testing.assert_close(getattr(owner(new), name), getattr(owner(old), name), rtol=1.0e-5,
                                           atol=1.0e-6, msg=lambda m: f"tick {tick} {name}: {m}")
        assert (new.meter.last_tick, new.meter.torque_step_ticks, new.meter.bias.ticks) == (
            old.meter.last_tick, old.meter.torque_step_ticks, old.meter.bias.ticks)
    # The inputs reach every part: torque excess, both bias cases, the warnings and the post-lift integral.
    for state in (new, old):
        assert state.meter.torque_ticks.sum() > 0 and state.meter.torque_cost_postlift_s.sum() > 0
        assert state.meter.bias.bias_joint_ticks.sum() > state.meter.bias.unsupported_bias_joint_ticks.sum() > 0
        assert state.meter.bias.warning_joint_ticks.sum() > 0
        assert (state.meter.bias.tick_cost_unsupported > state.meter.bias.tick_cost_supported).any()

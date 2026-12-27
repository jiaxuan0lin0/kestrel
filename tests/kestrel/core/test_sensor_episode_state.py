"""A continuation-pool restore continues the stored episode's sensing (core/sensing/sensor_model.py capture_episode /
restore_episode, user 11-20): on a scripted state with every sensing model on and the FR3's end effector read with the
proprioception, a row captured mid-episode and restored into another environment at a later tick carries every draw,
the event state and the rings (rotated into the current ticks' slots: the proprioception with the palm and fr3_link8
poses, the object frames in flight by their due ticks, the hand's and the arm's command FIFOs), and the restored
environment then reads, sends
(hand, FR3 joint target with its arrival flag, base) and reports exactly what the stored one did from the same physical
state at the same episode tick; a fresh episode still draws its own values and is not touched. The estimator's
per-exposure draws (dropout, jitter, gap onsets, kinds, lengths, fit durations, registration residuals) are keyed by
the episode's seed and the exposure's episode-relative index: a restore into another environment, or into a process
younger than the episode, continues them as well (the tracking loss, user 11-20, Codex design round 2)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.core.sensing.sensor_model import configure_training_sensors
from tests.kestrel.core.test_sensor_model import (
    ARM, DECIMATION, FITTING, FREE, HAND, HIDDEN, JOINTS, N, PALM, RELOCK, Scripted, _term, _unit_quaternions)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="The sensor model's kernels run on CUDA.")
B, C = 21, 27
STEPS = 6


def _training(**changes):
    sensors = SimpleNamespace()
    configure_training_sensors(SimpleNamespace(actions=SimpleNamespace(sensors=sensors)))
    return {**vars(sensors), **changes}


def _commands(generator):
    hand = (torch.randn(N, HAND, generator=generator, device="cuda"), torch.randn(N, HAND, generator=generator, device="cuda"))
    base = (torch.randn(N, 3, generator=generator, device="cuda"), _unit_quaternions(N, generator),
            torch.rand(N, generator=generator, device="cuda") > 0.2)
    arm = (torch.randn(N, ARM, generator=generator, device="cuda"),)
    return hand, base, arm


def _step(term, scripted, held, new):
    """One control step in the environment's order: the commands the reset / restore / last step left begin it, then the
    step's commands are sent at each tick (recorded per tick), then the observation."""
    (hand, base, arm), (new_hand, new_base, new_arm) = held, new
    term.arm_begin(*arm)
    term.base_begin(*base)
    term.hand_begin(*hand)
    sent = []
    for k in range(DECIMATION):
        target, feedforward = term.hand_command(*new_hand)
        position, orientation, ready = term.base_command(*new_base)
        arm_target, arrived = term.arm_command(*new_arm, k == 0)
        sent.append(tuple(value.clone() for value in (target, feedforward, position, orientation, ready, arm_target,
                                                      arrived)))
        scripted.show(term.count)
        term.apply_actions()
    scripted.show(term.count)
    state = term.robot_state(True)
    reading = (state.joint_pos.clone(), state.joint_vel.clone(), state.palm_pose_w.clone(), state.palm_vel_w.clone(),
               term.object_pose_w(True).clone(), state.end_effector_pose_w.clone(), term.object_pose_age_s().clone())
    return sent, reading, term.context().clone()


def _quiet(term):
    """No per-tick or per-step random draw of the process's own streams from here on (the reading noise, holds,
    misses: keyed by the tick and the environment): the continuation is a function of the episode state and the inputs
    alone. The estimator's draws stay on: they are the episode's own."""
    for name in ("hand_joint_position_noise_std_rad", "hand_joint_velocity_noise_std_rad_s", "hand_hold_probability",
                 "command_miss_probability"):
        setattr(term.cfg, name, 0.0)


@cuda
def test_a_restored_row_continues_the_stored_episodes_sensing_exactly():
    torch.manual_seed(13)
    scripted = Scripted(seed=4)
    # Every model on at training settings; events made frequent so the captured state has holds, misses and gaps of
    # both kinds.
    term = _term(scripted, **_training(hand_hold_probability=0.3, command_miss_probability=0.1,
                                       object_outage_rate_per_s=(2.0, 6.0), object_long_gap_probability=0.5,
                                       end_effector_body_name="fr3_link8"))
    origins = torch.stack((2.5 * torch.arange(N, device="cuda"), -1.75 * torch.arange(N, device="cuda"),
                           torch.zeros(N, device="cuda")), -1)
    term._env.scene = SimpleNamespace(env_origins=origins)
    # Long delays in the even environments, so that the continuation reads every ring.
    even = torch.arange(0, N, 2, device="cuda")
    term.set_episode_draws(even, hand_action_delay=5, arm_action_delay=7, proprioception_delay=4, object_pose_delay=30)
    generator = torch.Generator(device="cuda").manual_seed(9)
    held = _commands(generator)
    for step in range(30):
        new = _commands(generator)
        _step(term, scripted, held, new)
        held = new
    # The stored environment: one with an object frame in flight that arrives within the continuation, in a hold and a
    # gap if there is one.
    due = term._buffers["object_arrivals"][:, :, 8]
    in_flight = ((due >= 0) & (due < (term.count - term.start + STEPS * DECIMATION).float()[None])).any(0)
    events = (term.hold_left > 0).long() + (term.outage_active > 0.5).long() + 4 * in_flight.long()
    A = int(even[events[even].argmax()])
    assert bool(in_flight[A])
    layout = term.episode_layout()
    rows = {name: ring.shape[0] for name, ring in layout.rings}
    assert rows == {"proprio_ring": 6, "object_arrivals": 37, "hand_ring": 7, "arm_ring": 9, "base_ring": 9}
    # The palm's and the end effector's poses of the proprioception ring are world positions.
    assert term._world_positions["proprio_ring"] == (2 * JOINTS, 2 * JOINTS + 13)
    _quiet(term)
    term.set_episode_draws([A])    # nothing replaced: the next read is computed again
    # The observation the stored row continues from (read again without the per-observation noise).
    state = term.robot_state(True)
    observation = tuple(value[A].clone() for value in (state.joint_pos, state.joint_vel, state.palm_pose_w,
                                                       state.palm_vel_w, term.object_pose_w(True),
                                                       state.end_effector_pose_w))
    context = term.context()[A].clone()
    age_at_capture = term.object_pose_age_s()[A].clone()
    capture_count = term.count
    episode_tick = capture_count - int(term.start[A])
    stored = {name: value[A].clone() for name, value in layout.values + layout.ticks}
    stored_rings = {name: ring[:, A].clone() for name, ring in layout.rings}
    stored_start = int(term.start[A])
    ids = torch.tensor([A], device="cuda")
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        row = term.capture_episode(ids)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert row.shape == (1, layout.width) and row.dtype == torch.float32
    held_at_capture = tuple(tuple(value[A].clone() for value in group) for group in held)
    state_at_capture = {name: value[A].clone() for name, value in scripted.states[capture_count].items()}

    # The stored environment's continuation: its inputs, its simulated states and what it reads, sends and reports.
    inputs, states, reference = [], [], []
    for _ in range(STEPS):
        new = _commands(generator)
        inputs.append(tuple(tuple(value[A].clone() for value in group) for group in new))
        start_tick = term.count
        reference.append(_step(term, scripted, held, new))
        states.append([{name: value[A].clone() for name, value in scripted.states[tick].items()}
                       for tick in range(start_tick + 1, start_tick + DECIMATION + 1)])
        held = new
    # Other ticks pass (a shift that no ring length divides), then B restores A's row and C starts fresh.
    for _ in range(5):
        new = _commands(generator)
        _step(term, scripted, held, new)
        held = new
    restore_count = term.count
    shift = restore_count - capture_count
    assert all(shift % length for length in rows.values())
    pair = torch.tensor([B, C], device="cuda")
    term.reset(pair)
    reset_b = term.capture_episode(torch.tensor([B], device="cuda"))
    fresh_c = term.capture_episode(torch.tensor([C], device="cuda"))
    target = torch.tensor([B], device="cuda")
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        term.restore_episode(target, row)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    # (a) B's state is the stored one: the draws and event state as stored, every tick moved by the shift, every ring
    # row rotated into its tick's slot; capture -> restore -> capture round-trips (world positions within float32
    # rounding of the origin change).
    restored = {name: value[B] for name, value in layout.values + layout.ticks}
    for name, value in stored.items():
        if name in dict(layout.ticks):
            expected = value + shift
            assert torch.equal(restored[name], expected), name
        elif name not in term._world_positions:
            assert torch.equal(restored[name], value), name
    assert int(term.start[B]) == stored_start + shift and restore_count - int(term.start[B]) == episode_tick
    for name, ring in layout.rings:
        length = ring.shape[0]
        world = torch.zeros(ring.shape[2], dtype=torch.bool, device="cuda")
        for first in term._world_positions.get(name, ()):
            world[first:first + 3] = True
        for tick in range(capture_count - length, capture_count):
            new_row, old_row = ring[(tick + shift) % length, B], stored_rings[name][tick % length]
            for first in term._world_positions.get(name, ()):
                torch.testing.assert_close(new_row[first:first + 3] - origins[B], old_row[first:first + 3] - origins[A],
                                           rtol=0, atol=2e-5)
            assert torch.equal(new_row[~world], old_row[~world]), name
    again = term.capture_episode(torch.tensor([B], device="cuda"))
    positions = torch.zeros(layout.width, dtype=torch.bool, device="cuda")
    positions[layout.positions] = True
    assert torch.equal(again[:, ~positions], row[:, ~positions])
    torch.testing.assert_close(again[:, positions], row[:, positions], rtol=0, atol=2e-5)
    # (c) nothing of the reset's draw survives in B: its fresh state differed and is gone.
    assert not torch.equal(reset_b[:, ~positions], row[:, ~positions])
    # (b) C's episode is the reset's fresh draw, untouched by B's restore: it starts now with cleared event state.
    assert torch.equal(term.capture_episode(torch.tensor([C], device="cuda")), fresh_c)
    assert int(term.start[C]) == restore_count and int(term.tracking_state[C]) == FREE
    assert int(term.fit_end[C]) == restore_count and int(term.gap_frames_missed[C]) == 0
    assert int(term.hold_left[C]) == 0 and not term.hold_mask[C].any() and int(term.command_miss[C]) == 0
    assert not torch.equal(term.bias[C], stored["bias"]) and int(term.episode_seed[C]) != int(stored["episode_seed"])

    # B continues as A did: the same commands left held, the same simulated states (at B's origin) and inputs; every
    # reading, sent command and the critic's sensing context equal A's at the same episode tick.
    offset = origins[B] - origins[A]
    held = tuple(tuple(value.clone() for value in group) for group in held)
    for group, values in zip(held, held_at_capture):
        for value, own in zip(group, values):
            value[B] = own
    current = scripted.states[restore_count]
    for name, value in state_at_capture.items():
        current[name][B] = value
    current["object"][B, :3] += offset
    current["body_link_pose_w"][B, :, :3] += offset
    scripted.show(restore_count)
    # The first observation after the restore: the stored one.
    state = term.robot_state(True)
    first = (state.joint_pos[B], state.joint_vel[B], state.palm_pose_w[B], state.palm_vel_w[B], term.object_pose_w(True)[B],
             state.end_effector_pose_w[B])
    for k, (value, expected) in enumerate(zip(first, observation)):
        if k in (2, 4, 5):
            torch.testing.assert_close(value[:3] - offset, expected[:3], rtol=0, atol=2e-5)
            value, expected = value[3:], expected[3:]
        assert torch.equal(value, expected)
    assert torch.equal(term.context()[B], context)
    for (sent_a, reading_a, context_a), step_inputs, step_states in zip(reference, inputs, states):
        new = _commands(generator)
        for group, values in zip(new, step_inputs):
            for value, own in zip(group, values):
                value[B] = own
        for k, tick_state in enumerate(step_states):
            tick = term.count + k + 1
            scripted.show(tick)
            for name, value in tick_state.items():
                scripted.states[tick][name][B] = value
            scripted.states[tick]["object"][B, :3] += offset
            scripted.states[tick]["body_link_pose_w"][B, :, :3] += offset
        sent_b, reading_b, context_b = _step(term, scripted, held, new)
        held = new
        for tick_a, tick_b in zip(sent_a, sent_b):
            assert all(torch.equal(a[A], b[B]) for a, b in zip(tick_a, tick_b))
        joint_pos, joint_vel, palm_pose, palm_vel, object_pose, end_effector_pose, _ = reading_b
        assert torch.equal(joint_pos[B], reading_a[0][A]) and torch.equal(joint_vel[B], reading_a[1][A])
        assert torch.equal(palm_vel[B], reading_a[3][A]) and torch.equal(palm_pose[B, 3:], reading_a[2][A, 3:])
        torch.testing.assert_close(palm_pose[B, :3] - offset, reading_a[2][A, :3], rtol=0, atol=2e-5)
        torch.testing.assert_close(object_pose[B, :3] - offset, reading_a[4][A, :3], rtol=0, atol=2e-5)
        assert torch.equal(object_pose[B, 3:], reading_a[4][A, 3:])
        assert torch.equal(reading_b[6][B], reading_a[6][A])
        torch.testing.assert_close(end_effector_pose[B, :3] - offset, reading_a[5][A, :3], rtol=0, atol=2e-5)
        assert torch.equal(end_effector_pose[B, 3:], reading_a[5][A, 3:])
        assert torch.equal(context_b[B], context_a[A])
    # The continuation crossed delayed reads, held frames, a stored frame in flight and the stored outage / hold state.
    assert term.count - int(term.start[B]) == episode_tick + STEPS * DECIMATION
    ages = [float(age_at_capture)] + [float(reading[6][A]) for _, reading, _ in reference]
    assert any(later < earlier for earlier, later in zip(ages, ages[1:])), ages


def _tracking_trace(term, scripted, row, ticks, states=None, offset=None):
    """``ticks`` recorded ticks of the estimator (the object pipeline alone), from the episode tick of ``row`` on. Per
    tick: (episode tick, the tracking state, the not-tracking flag, the gap's counters, the fixed bias, the fit
    residual, the composed bias, the held frame with its exposure tick, the true object pose of ``row``); per control
    step's observation also its delivered pose and age. ``states``: the true object poses of ``row`` per episode tick to
    replay (at ``offset`` from the stored environment's origin)."""
    trace = []
    for _ in range(ticks):
        tick = term.count
        episode_tick = tick - int(term.start[row])
        scripted.show(tick)
        if states is not None:
            scripted.states[tick]["object"][row] = states[episode_tick]
            scripted.states[tick]["object"][row, :3] += offset
            scripted.show(tick)
        term.apply_actions()
        entry = dict(tick=episode_tick, state=int(term.tracking_state[row]), active=term.outage_active[row].clone(),
                     counters=torch.stack((term.gap_frames_left[row], term.gap_frames_missed[row],
                                           term.registration_requested[row], term.relock_count[row],
                                           term.fit_ticks[row])).clone(),
                     fit_end=int(term.fit_end[row]) - int(term.start[row]), fixed=term.fixed_bias[row].clone(),
                     residual=term.fit_residual[row].clone(), bias=term.bias[row].clone(),
                     held=term._buffers["held"][row].clone(), true=scripted.states[tick]["object"][row].clone())
        if term.count % DECIMATION == 0:
            scripted.show(term.count)
            if states is not None:
                scripted.states[term.count]["object"][row] = states[episode_tick + 1]
                scripted.states[term.count]["object"][row, :3] += offset
                scripted.show(term.count)
            entry.update(pose=term.object_pose_w(True)[row].clone(), age=term.object_pose_age_s()[row].clone())
        trace.append(entry)
    return trace


# Restore scenarios (a gap at every free exposure from the episode's first one): the capture in the middle of a short
# gap (after its second hidden exposure: at least 3), of a long gap (after its tenth: at least 15) and of a pending fit
# (after the 42nd exposure: the fit starts at the 16th exposure or later and lasts at least 30); the continuation's
# length crosses the re-lock, the registration and the next gaps.
SCENARIOS = {
    "short_gap": dict(long_probability=0.0, capture_ticks=16, state=HIDDEN, continuation_ticks=480),
    "long_gap": dict(long_probability=1.0, capture_ticks=80, state=HIDDEN, continuation_ticks=720),
    "pending_fit": dict(long_probability=1.0, capture_ticks=336, state=FITTING, continuation_ticks=480),
}


@cuda
@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_a_restore_into_a_process_younger_than_the_episode_continues_its_tracking_loss(scenario):
    """Codex final review #5 and the tracking loss (user 11-20): a successor process restores an episode older than its
    own tick count, so the restored start lies below 0. In the middle of a short gap, of a long gap and of a pending
    fit, the restored environment's estimator - its state and counters, the fit's end (episode-relative), both bias
    parts and their composition, the held frame with its exposure stamp, the delivered pose and its age - equals the
    stored episode's at every episode tick, the dropout, the jitter, the next gaps' draws and the registration's new
    residual included (keyed by the episode, not the process)."""
    spec = SCENARIOS[scenario]
    torch.manual_seed(21)
    cfg = _training(object_outage_rate_per_s=(0.1, 0.1), object_long_gap_probability=spec["long_probability"],
                    end_effector_body_name="fr3_link8")
    scripted = Scripted(seed=6)
    term = _term(scripted, **cfg)
    origins = torch.stack((2.5 * torch.arange(N, device="cuda"), torch.zeros(N, device="cuda"),
                           torch.zeros(N, device="cuda")), -1)
    term._env.scene = SimpleNamespace(env_origins=origins)
    _quiet(term)
    A = 3
    # A new episode with a gap at every free exposure.
    term.reset(torch.tensor([A], device="cuda"))
    term.set_episode_draws([A], outage_rate=1.0e6)
    _tracking_trace(term, scripted, A, spec["capture_ticks"])
    assert int(term.tracking_state[A]) == spec["state"], int(term.tracking_state[A])
    row = term.capture_episode(torch.tensor([A], device="cuda"))
    episode_tick = term.count - int(term.start[A])
    reference = _tracking_trace(term, scripted, A, spec["continuation_ticks"])
    states = {entry["tick"]: entry["true"] for entry in reference}
    states[reference[-1]["tick"] + 1] = scripted.states[term.count]["object"][A].clone()
    # The successor: a fresh process two control steps old restores the row into B.
    successor_scripted = Scripted(seed=7)
    successor = _term(successor_scripted, **cfg)
    successor._env.scene = SimpleNamespace(env_origins=origins)
    _quiet(successor)
    _tracking_trace(successor, successor_scripted, 0, 2 * DECIMATION)
    B = 5
    successor.reset(torch.tensor([B], device="cuda"))
    successor.restore_episode(torch.tensor([B], device="cuda"), row)
    assert int(successor.start[B]) < 0 and successor.count - int(successor.start[B]) == episode_tick
    offset = origins[B] - origins[A]
    trace = _tracking_trace(successor, successor_scripted, B, spec["continuation_ticks"], states, offset)
    assert [entry["tick"] for entry in trace] == [entry["tick"] for entry in reference]
    for a, b in zip(reference, trace):
        for name in ("state", "fit_end"):
            assert a[name] == b[name], (name, a["tick"])
        for name in ("active", "counters", "fixed", "residual", "bias", "age"):
            if name in a:
                assert torch.equal(a[name], b[name]), (name, a["tick"])
        # The held frame and the delivered pose: positions at B's origin, everything else bit for bit.
        for name in ("held", "pose"):
            if name in a:
                torch.testing.assert_close(b[name][:3] - offset, a[name][:3], rtol=0, atol=2e-5)
                assert torch.equal(b[name][3:], a[name][3:]), (name, a["tick"])
    # The continuation crossed the gap's end and a publication; the long ones a registration (a new residual).
    states_seen = {entry["state"] for entry in reference}
    stamps = {int(entry["held"][7]) for entry in reference}
    assert FREE in states_seen and len(stamps) > 1 and (RELOCK in states_seen or scenario == "pending_fit")
    residuals = {tuple(entry["residual"].tolist()) for entry in reference}
    assert (len(residuals) > 1) == (scenario != "short_gap")
    assert all(torch.equal(entry["fixed"], reference[0]["fixed"]) for entry in reference)

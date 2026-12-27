"""The sensing model (core/sensing/sensor_model.py) on a scripted state, exact against the definitions: delayed reads,
the hand's and the arm's per-tick command FIFOs (the FR3 joint target with its arrival flag, and the floating hand's base
pose command, both under the arm delay) across control steps, episode starts (a reset or a restore right after
it), the object pose estimator's composed bias, frame clock, per-exposure delays and newest-stamp delivery, hold and
dropout, the command events (hand holds,
whole-command misses), the tracking loss (family A: gap onsets on the free exposures, short gaps and their re-lock, long
gaps and their registration with a new fit residual), the delivered pose's age and the hand joint reading noise."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import warp as wp

from manipulation.tasks.kestrel.core.control.actions import BaseDeltaPoseAction
from manipulation.tasks.kestrel.core.sensing import sensor_kernels
from manipulation.tasks.kestrel.core.sensing.sensor_model import SensorModelAction, SensorModelActionCfg
from tests.kestrel.task.ladder_helpers import lift_band

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="The sensor model's kernels run on CUDA.")


@wp.kernel
def _jitter_probe(pose: wp.array2d(dtype=float), position_std: float, rotation_max: float, seed: int,
                  out: wp.array2d(dtype=float)):
    """The estimator frame (sensor_kernels._frame) of an identity pose without bias for exposure n of a stream."""
    n = wp.tid()
    position, orientation = sensor_kernels._frame(pose, wp.vec3(0.0, 0.0, 0.0), wp.vec4(0.0, 0.0, 0.0, 1.0), 0,
                                                  position_std, rotation_max, seed, 4 * n)
    for k in range(3):
        out[n, k] = position[k]
    for k in range(4):
        out[n, 3 + k] = orientation[k]


def test_the_rotation_jitter_is_an_angle_uniform_about_an_isotropic_axis():
    """The user 11-30 (SimToolReal's sample_delta_quat_xyzw on our 30 Hz frames): per exposure a rotation of an angle
    uniform in [-5 / sqrt(2), 5 / sqrt(2)] deg about an isotropic unit axis - the angle within its bound, its magnitude
    uniform, every octant of the rotation's direction an eighth (no positive-octant axis), the rotation vector's per-axis
    SD 3.54 / 3 = 1.18 deg; the position per axis N(0, 7 mm^2). The kernels' own function, on the CPU."""
    import numpy as np

    from manipulation.tasks.kestrel.core.sensing.sensor_model import (
        TRAINING_OBJECT_JITTER_POSITION_STD_M, TRAINING_OBJECT_JITTER_ROTATION_MAX_RAD)

    bound = TRAINING_OBJECT_JITTER_ROTATION_MAX_RAD
    assert math.degrees(bound) == pytest.approx(5.0 / math.sqrt(2.0)) and TRAINING_OBJECT_JITTER_POSITION_STD_M == 0.007
    n = 400_000
    pose = torch.zeros(1, 7)
    pose[0, 6] = 1.0
    out = torch.zeros(n, 7)
    wp.launch(_jitter_probe, dim=n, inputs=[wp.from_torch(pose), 0.007, float(bound), 12345],
              outputs=[wp.from_torch(out)], device="cpu")
    q = out[:, 3:].double()
    v, w = q[:, :3], q[:, 3]
    assert bool((w > 0.0).all()) and torch.allclose(q.norm(dim=-1), torch.ones(n, dtype=torch.float64), atol=1e-6)
    sine = v.norm(dim=-1)
    angle = 2.0 * torch.atan2(sine, w)
    assert float(angle.max()) <= bound * (1.0 + 1e-5)
    quantiles = torch.quantile(angle.float(), torch.tensor([0.25, 0.5, 0.75])).double() / bound
    assert quantiles.tolist() == pytest.approx([0.25, 0.5, 0.75], abs=0.005)
    rotation_vector = v / sine.clamp_min(1e-30)[:, None] * angle[:, None]
    sd = torch.rad2deg(rotation_vector.std(dim=0))
    assert sd.tolist() == pytest.approx([5.0 / math.sqrt(2.0) / 3.0] * 3, rel=0.01)
    assert abs(5.0 / math.sqrt(2.0) / 3.0 - 1.18) < 0.005
    octant = ((v > 0.0).long() * torch.tensor([1, 2, 4])).sum(-1)
    shares = torch.bincount(octant, minlength=8).double() / n
    assert np.allclose(shares.numpy(), 1.0 / 8.0, atol=0.005), shares
    assert out[:, :3].std(dim=0).tolist() == pytest.approx([0.007] * 3, rel=0.01)


@wp.kernel
def _latency_probe(base: wp.array(dtype=wp.int32), seed: wp.array(dtype=wp.int32), exposures: int, jitter: int,
                   low: int, high: int, out: wp.array(dtype=wp.int32)):
    """The delivery delay (sensor_kernels._latency) of exposure n % exposures of the episode n // exposures."""
    n = wp.tid()
    episode = n // exposures
    out[n] = sensor_kernels._latency(base[episode], seed[episode], n % exposures, jitter, low, high)


def test_an_exposures_delay_is_uniform_over_episodes_and_its_jitter_triangular():
    """The user 11-30 (Codex delay_sampling_20261130): per exposure L = B + U1 - U2 (U1, U2 independent uniform on
    {0..4}) where that lies in [0, 36], else B. With B uniform on 0..36 per episode, L is uniform on 0..36 over the
    exposures of all episodes; away from the range's ends L - B has the triangle law (5 - |k|) / 25; a draw is a
    function of (episode seed, exposure index). The kernels' own function, on the CPU."""
    import numpy as np

    from manipulation.tasks.kestrel.core.sensing.sensor_model import (
        TRAINING_OBJECT_POSE_DELAY_JITTER_TICKS, TRAINING_OBJECT_POSE_DELAY_TICKS)

    assert TRAINING_OBJECT_POSE_DELAY_JITTER_TICKS == 4 and TRAINING_OBJECT_POSE_DELAY_TICKS == (0, 36)
    episodes, exposures = 37 * 1000, 16
    generator = torch.Generator().manual_seed(17)
    base = (torch.arange(episodes) % 37).int()          # every base equally often
    seed = torch.randint(0, sensor_kernels.EPISODE_SEEDS, (episodes,), generator=generator).int()
    out = torch.zeros(episodes * exposures, dtype=torch.int32)
    launch = lambda: wp.launch(_latency_probe, dim=out.shape[0], device="cpu",  # noqa: E731
                               inputs=[wp.from_torch(base), wp.from_torch(seed), exposures, 4, 0, 36],
                               outputs=[wp.from_torch(out)])
    launch()
    delay = out.view(episodes, exposures).long()
    first = delay.clone()
    launch()
    assert torch.equal(out.view(episodes, exposures).long(), first)
    assert int(delay.min()) == 0 and int(delay.max()) == 36
    shares = torch.bincount(delay.flatten(), minlength=37).double() / delay.numel()
    assert np.allclose(shares.numpy(), 1.0 / 37.0, atol=1e-3), shares
    jitter = delay - base.long()[:, None]
    assert int(jitter.abs().max()) <= 4
    interior = (base >= 4) & (base <= 32)
    law = torch.bincount((jitter[interior] + 4).flatten(), minlength=9).double() / jitter[interior].numel()
    assert np.allclose(law.numpy(), [(5 - abs(k)) / 25 for k in range(-4, 5)], atol=2e-3), law
    # At the range's ends an out-of-range proposal keeps the base: B = 0 keeps 0 for J <= 0 (15 / 25).
    assert abs(float((delay[base == 0] == 0).double().mean()) - 15 / 25) < 0.01
    # The tests' replica (_delay) is the kernel's function.
    assert all(_delay(int(seed[e]), j, int(base[e]), 4, 0, 36) == int(delay[e, j]) for e in range(200)
               for j in range(exposures))


DECIMATION, N, JOINTS, BODIES, PALM, END_EFFECTOR, HAND, ARM = 4, 32, 28, 3, 1, 2, 22, 7
# The hand drives the articulation's last 22 joints.
HAND_JOINT_IDS = list(range(JOINTS - HAND, JOINTS))


def _unit_quaternions(count, generator):
    q = torch.randn(count, 4, generator=generator, device="cuda")
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)


class Scripted:
    """The simulated state of every tick (random, stored) behind fake robot and object data views."""

    def __init__(self, seed=0):
        self.generator = torch.Generator(device="cuda").manual_seed(seed)
        self.states = {}
        self.robot = SimpleNamespace(data=SimpleNamespace(**{name: SimpleNamespace(torch=None) for name in (
            "joint_pos", "joint_vel", "body_link_pose_w", "body_link_vel_w")}))
        self.object = SimpleNamespace(data=SimpleNamespace(root_link_pose_w=SimpleNamespace(torch=None)))

    def _draw(self):
        g = self.generator
        pose = torch.randn(N, BODIES, 7, generator=g, device="cuda")
        pose[..., 3:] = _unit_quaternions(N * BODIES, g).view(N, BODIES, 4)
        obj = torch.randn(N, 7, generator=g, device="cuda")
        obj[:, 3:] = _unit_quaternions(N, g)
        return dict(joint_pos=torch.randn(N, JOINTS, generator=g, device="cuda"),
                    joint_vel=torch.randn(N, JOINTS, generator=g, device="cuda"), body_link_pose_w=pose,
                    body_link_vel_w=torch.randn(N, BODIES, 6, generator=g, device="cuda"), object=obj)

    def show(self, tick, replace=None):
        """The live state is tick's (drawn once; ``replace``: these environments' state changes now, a restore)."""
        if tick not in self.states:
            self.states[tick] = self._draw()
        if replace is not None:
            fresh = self._draw()
            for value, new in zip(self.states[tick].values(), fresh.values()):
                value[replace] = new[replace]
        state = self.states[tick]
        for name in ("joint_pos", "joint_vel", "body_link_pose_w", "body_link_vel_w"):
            getattr(self.robot.data, name).torch = state[name].clone()
        self.object.data.root_link_pose_w.torch = state["object"].clone()


def _term(scripted, **cfg):
    term = SensorModelAction.__new__(SensorModelAction)
    term.cfg = SensorModelActionCfg(asset_name="robot", **cfg)
    hand = SimpleNamespace(controller=SimpleNamespace(num_joints=HAND), _joint_ids=HAND_JOINT_IDS)
    # The scripted robot sends both arm commands: the FR3's joint target and a floating base's pose command (a
    # BaseDeltaPoseAction term: the term keeps the base FIFO).
    terms = {"hand": hand, "base": BaseDeltaPoseAction.__new__(BaseDeltaPoseAction)}
    term._env = SimpleNamespace(num_envs=N, device="cuda:0", cfg=SimpleNamespace(decimation=DECIMATION),
                                physics_dt=1.0 / 240.0, action_manager=SimpleNamespace(get_term=lambda name: terms[name],
                                                                                      active_terms=list(terms)))
    term._asset, term._object, term._palm_body_id = scripted.robot, scripted.object, PALM
    term._end_effector_body_id = END_EFFECTOR if term.cfg.end_effector_body_name is not None else -1
    term._setup()
    term._object_frames = SimpleNamespace(count=1024)      # the shape table's frames; no object is shown
    scripted.show(0)
    term.reset(None)
    return term


# The estimator's tracking states (core/sensing/sensor_kernels.py).
FREE, HIDDEN, RELOCK, FITTING = 0, 1, 2, 3
DT = 1.0 / 240.0
# The tracking loss at the training settings (configure_training_sensors) with a rate given per test.
TRACKING = dict(object_frame_period_ticks=(8, 8), object_long_gap_probability=0.1, object_short_gap_frames=(3, 12),
                object_long_gap_frames=(15, 30), object_registration_missed_frames=15, object_relock_exposures=2,
                object_registration_duration_s=(1.0, 1.5), object_fixed_bias_position_radius_m=0.003,
                object_fixed_bias_rotation_max_rad=0.026, object_fit_residual_position_radius_m=0.002,
                object_fit_residual_rotation_max_rad=0.0175)


class Loop:
    """Control steps of the environment's order: the command terms' begin and composition, then per tick the sent
    commands, the record and the simulation step, then the observation."""

    def __init__(self, term, scripted, seed=1):
        self.term, self.scripted = term, scripted
        self.generator = torch.Generator(device="cuda").manual_seed(seed)
        self.hand = (torch.zeros(N, HAND, device="cuda"), torch.zeros(N, HAND, device="cuda"))
        self.base = (torch.zeros(N, 3, device="cuda"), _unit_quaternions(N, self.generator),
                     torch.zeros(N, dtype=torch.bool, device="cuda"))
        self.arm = torch.zeros(N, ARM, device="cuda")
        self.held = {}   # tick -> the commands held at that tick
        self.sent = {}   # tick -> the commands the actuators received
        self.pre = {}    # environment -> the command held before its episode's first command (per episode start)
        self.events = []  # control step -> its command events (miss, hold mask, hold steps left)
        self.outage = {}  # tick -> whether the estimator was not tracking after its record
        self.bias = {}    # tick -> the bias its record left
        self.tracking = {}  # tick -> the estimator's tracking state its record left
        scripted.show(term.count)

    def restore_commands(self, ids):
        """A restore writes held commands right after the reset."""
        g = self.generator
        for value in (*self.hand, self.base[0], self.arm):
            value[ids] = torch.randn(len(ids), value.shape[1], generator=g, device="cuda")
        self.base[1][ids] = _unit_quaternions(len(ids), g)
        self.base[2][ids] = True

    def step(self):
        """Commands per tick: hand target, hand feed-forward, base position, orientation, readiness (columns 0-4), the
        arm target (5) and, sent only, the arm's arrival flag (6)."""
        term, g = self.term, self.generator
        term.arm_begin(self.arm)
        term.base_begin(*self.base)
        term.hand_begin(*self.hand)
        if term.delays_commands:
            self.events.append((term.command_miss.clone(), term.hold_mask.clone(), term.hold_left.clone()))
        fresh = (term.start == term.count).nonzero().flatten().tolist()
        for n in fresh:
            self.pre[n] = tuple(value[n].clone() for value in (*self.hand, *self.base, self.arm))
        # The step's new command (composed in place, as the controllers do).
        for value in (*self.hand, self.base[0], self.arm):
            value.copy_(torch.randn(value.shape, generator=g, device="cuda"))
        self.base[1].copy_(_unit_quaternions(N, g))
        self.base[2].fill_(True)
        for k in range(DECIMATION):
            tick = term.count
            self.held[tick] = tuple(value.clone() for value in (*self.hand, *self.base, self.arm))
            hand = term.hand_command(*self.hand)
            base = term.base_command(*self.base)
            arm = term.arm_command(self.arm, k == 0)
            self.sent[tick] = tuple(value.clone() for value in (*hand, *base, *arm))
            self.scripted.show(tick)
            term.apply_actions()
            self.outage[tick], self.bias[tick] = term.outage_active.clone(), term.bias.clone()
            self.tracking[tick] = term.tracking_state.clone()
        self.scripted.show(term.count)


@cuda
def test_zero_delays_read_the_live_state_bit_for_bit():
    scripted = Scripted()
    # Every model switched on, every draw zero: the recording, reading and frame paths run.
    term = _term(scripted, hand_action_delay_ticks=(0, 6), arm_action_delay_ticks=(0, 8),
                 proprioception_delay_ticks=(0, 6), object_pose_delay_ticks=(0, 36))
    term.set_episode_draws(None, hand_action_delay=0, arm_action_delay=0, proprioception_delay=0, object_pose_delay=0)
    loop = Loop(term, scripted)
    for _ in range(6):
        loop.step()
        state = term.robot_state(True)
        data = scripted.robot.data
        assert torch.equal(state.joint_pos, data.joint_pos.torch) and torch.equal(state.joint_vel, data.joint_vel.torch)
        assert torch.equal(state.palm_pose_w, data.body_link_pose_w.torch[:, PALM])
        assert torch.equal(state.palm_vel_w, data.body_link_vel_w.torch[:, PALM])
        assert torch.equal(term.object_pose_w(True), scripted.object.data.root_link_pose_w.torch)
    for tick, sent in loop.sent.items():
        assert all(torch.equal(a, b) for a, b in zip(sent, loop.held[tick]))
        assert torch.equal(sent[6], torch.full((N,), int(tick % DECIMATION == 0), dtype=torch.int32, device="cuda"))


@cuda
@pytest.mark.parametrize("proprioception, object_pose, hand_delay, arm_delay", [(12, 24, 6, 8), (3, 7, 5, 0),
                                                                               (6, 36, 4, 7)])
def test_fixed_delays_read_the_delayed_state_and_send_the_delayed_command(proprioception, object_pose, hand_delay,
                                                                          arm_delay):
    """The hand's commands arrive after the hand's delay, the arm's (the FR3 joint target with its arrival flag; the
    floating hand's base pose command) after the arm's own; the actor reads the end effector with the proprioception."""
    scripted = Scripted()
    term = _term(scripted, hand_action_delay_ticks=(hand_delay,) * 2, arm_action_delay_ticks=(arm_delay,) * 2,
                 proprioception_delay_ticks=(proprioception,) * 2, object_pose_delay_ticks=(object_pose,) * 2,
                 end_effector_body_name="link8")
    loop = Loop(term, scripted)
    for _ in range(14):
        loop.step()
        count = term.count
        state, obj = term.robot_state(True), term.object_pose_w(True)
        source = scripted.states[max(count - proprioception, 0)]
        assert torch.equal(state.joint_pos, source["joint_pos"]) and torch.equal(state.joint_vel, source["joint_vel"])
        assert torch.equal(state.palm_pose_w, source["body_link_pose_w"][:, PALM])
        assert torch.equal(state.palm_vel_w, source["body_link_vel_w"][:, PALM])
        assert torch.equal(state.end_effector_pose_w, source["body_link_pose_w"][:, END_EFFECTOR])
        assert torch.equal(obj, scripted.states[max(count - object_pose, 0)]["object"])
    for tick, sent in loop.sent.items():
        # A delay longer than one control step sends the command of two steps back. Hand: target and feed-forward;
        # base: position, orientation, readiness; arm: the joint target.
        for delay, columns in ((hand_delay, (0, 1)), (arm_delay, (2, 3, 4, 5))):
            if tick >= delay:
                assert all(torch.equal(sent[c], loop.held[tick - delay][c]) for c in columns)
            else:
                for n in range(N):
                    assert all(torch.equal(sent[c][n], loop.pre[n][c]) for c in columns)
        # The arm's new commands arrive on the delayed first ticks of the control steps; the pre-episode command never
        # (the controller goes on with the ramp the reset or restore left).
        arrived = (tick - arm_delay) % DECIMATION == 0 if tick >= arm_delay else False
        assert torch.equal(sent[6], torch.full((N,), int(arrived), dtype=torch.int32, device="cuda"))


@cuda
def test_an_episode_start_reads_its_start_state_and_sends_its_restored_command():
    """A reset (or a restore after it) at the observation: no sample of the previous episode reaches the actor or the
    actuators; the delays are drawn again."""
    scripted = Scripted()
    term = _term(scripted, hand_action_delay_ticks=(6, 6), arm_action_delay_ticks=(6, 6),
                 proprioception_delay_ticks=(5, 5), object_pose_delay_ticks=(30, 30))
    loop = Loop(term, scripted)
    for _ in range(12):
        loop.step()
    ids = torch.tensor([1, 4, 9, 30], device="cuda")
    start = term.count
    term.reset(ids)
    scripted.show(start, replace=ids)           # the restored physical state
    loop.restore_commands(ids)                  # the restored held commands
    for _ in range(10):
        loop.step()
        count = term.count
        state, obj = term.robot_state(True), term.object_pose_w(True)
        for n in ids.tolist():
            source = scripted.states[max(count - 5, start)]
            assert torch.equal(state.joint_pos[n], source["joint_pos"][n])
            assert torch.equal(state.palm_pose_w[n], source["body_link_pose_w"][n, PALM])
            assert torch.equal(obj[n], scripted.states[max(count - 30, start)]["object"][n])
    for tick in range(start, start + 6):
        for n in ids.tolist():
            assert all(torch.equal(a[n], b) for a, b in zip(loop.sent[tick][:6], loop.pre[n]))
            # The restored pre-episode arm command never arrives: the controller goes on with its restored ramp.
            assert int(loop.sent[tick][6][n]) == 0
    for tick in range(start + 6, start + 20):
        for n in ids.tolist():
            assert all(torch.equal(a[n], b[n]) for a, b in zip(loop.sent[tick][:6], loop.held[tick - 6]))


def _quat_mul(a, b):
    """(..., 4) x (..., 4) -> a (x) b, (x, y, z, w)."""
    return torch.stack((
        a[..., 3] * b[..., 0] + a[..., 0] * b[..., 3] + a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
        a[..., 3] * b[..., 1] - a[..., 0] * b[..., 2] + a[..., 1] * b[..., 3] + a[..., 2] * b[..., 0],
        a[..., 3] * b[..., 2] + a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0] + a[..., 2] * b[..., 3],
        a[..., 3] * b[..., 3] - a[..., 0] * b[..., 0] - a[..., 1] * b[..., 1] - a[..., 2] * b[..., 2]), dim=-1)


def _angle(q):
    return 2.0 * torch.atan2(torch.linalg.vector_norm(q[..., :3], dim=-1), q[..., 3].abs())


@cuda
def test_a_world_bias_offsets_the_estimated_pose_exactly():
    """The bias is the fixed episode part (a 3 mm ball, <= 1.5 deg) composed with the fit residual (2 mm, <= 1 deg):
    position f_p + r_p, rotation q_r (x) q_f; every frame carries it exactly, the critic's context the composition."""
    scripted = Scripted()
    term = _term(scripted, object_fixed_bias_position_radius_m=0.003, object_fixed_bias_rotation_max_rad=0.026,
                 object_fit_residual_position_radius_m=0.002, object_fit_residual_rotation_max_rad=0.0175)
    bias, fixed, residual = term.bias.clone(), term.fixed_bias.clone(), term.fit_residual.clone()
    for part, radius, angle in ((fixed, 0.003, 0.026), (residual, 0.002, 0.0175)):
        assert float(torch.linalg.vector_norm(part[:, :3], dim=-1).max()) <= radius
        assert float(_angle(part[:, 3:]).max()) <= angle + 1e-6
        assert float(torch.linalg.vector_norm(part[:, 3:], dim=-1).sub(1).abs().max()) < 1e-6
    assert torch.equal(bias[:, :3], fixed[:, :3] + residual[:, :3])
    torch.testing.assert_close(bias[:, 3:], _quat_mul(residual[:, 3:], fixed[:, 3:]), rtol=0, atol=1e-7)
    assert not torch.equal(fixed, residual)
    loop = Loop(term, scripted)
    for _ in range(4):
        loop.step()
        true, seen = scripted.object.data.root_link_pose_w.torch, term.object_pose_w(True)
        assert torch.equal(seen[:, :3], true[:, :3] + bias[:, :3])
        torch.testing.assert_close(seen[:, 3:], _quat_mul(bias[:, 3:], true[:, 3:]), rtol=0, atol=2e-7)
    # The critic's context carries the composed bias (cm, rotation vector in units of 5 deg).
    context = term.context()
    torch.testing.assert_close(context[:, 4:7], bias[:, :3] / 0.01)
    axis = bias[:, 3:6] / torch.linalg.vector_norm(bias[:, 3:6], dim=-1, keepdim=True)
    torch.testing.assert_close(context[:, 7:10], axis * _angle(bias[:, 3:])[:, None] / math.radians(5.0), rtol=0,
                               atol=1e-5)


@cuda
def test_the_frame_clock_holds_each_frame_from_its_capture_plus_the_delay():
    scripted = Scripted()
    period, phase, delay = 8, 3, 10
    term = _term(scripted, object_pose_delay_ticks=(delay, delay), object_frame_period_ticks=(period, period))
    term.set_episode_draws(None, frame_phase=phase)
    loop = Loop(term, scripted)
    ages = set()
    for _ in range(16):
        loop.step()
        count, seen = term.count, term.object_pose_w(True)
        captures = [c for c in range(phase, count - delay + 1, period)]
        source = captures[-1] if captures else None
        expected = scripted.states[source if source is not None else 0]["object"]
        assert torch.equal(seen, expected)
        if source is not None:
            ages.add(count - source)
    assert min(ages) >= delay and max(ages) <= delay + period - 1 and len(ages) > 1


@cuda
def test_the_newest_exposure_is_delivered_and_an_older_late_one_never_replaces_it():
    """The delivery rule (the user 11-30; Codex's regression, logs/analysis/delay_sampling_20261130/reply1.md) on the
    record and read kernels, each exposure's delay scripted through the base delay (no jitter) - overtakes far beyond
    the training jitter: phase 4, period 8; exposure 4 (due 24) is overtaken by 12 (delay 0) and discarded at 24, 20 is
    dropped: the actor shows 12 at 24, age 12 ticks; 28 (due 36) and 36 (delay 0) are both due at 36: 36 at once, age
    0; 52 (due 56) replaces 44 (due 56) in its slot; delays up to 36 across the slot ring's wrap. A read writes nothing
    (read again after a fresh launch); after a reset no frame of the old episode arrives, also where the old frame's
    episode-relative due tick and slot meet the new episode's."""
    scripted = Scripted(seed=14)
    term = _term(scripted, object_pose_delay_ticks=(0, 36), object_frame_period_ticks=(8, 8))
    term.set_episode_draws(None, frame_phase=4, object_pose_delay=0)
    # Exposure tick -> its delay (None: dropped).
    cases = {4: 20, 12: 0, 20: None, 28: 8, 36: 0, 44: 12, 52: 4, 60: 36, 68: 36, 76: 30, 84: 5, 92: 36, 100: 0,
             108: 36, 116: 36, 124: 1, 132: 3, 140: 36}
    age_dt = torch.tensor(DT, dtype=torch.float32)

    def observe(t, expected, start):
        for _ in range(2):
            pose, age = term.object_pose_w(True).clone(), term.object_pose_age_s()[:, 0].clone()
            assert torch.equal(pose, scripted.states[expected]["object"]), (t, expected)
            assert torch.equal(age, (torch.full((N,), t - expected, dtype=torch.float32, device="cuda") * age_dt)), t
            # The critic reads the same age in its sensing context (the actor does not read it).
            assert torch.equal(term.context()[:, 15], age), t
            term.set_episode_draws(None)                  # the next read launches again on the same tick
        return expected - start

    stamps = {}
    for t in range(148):
        scripted.show(t)
        if t in cases:
            term.cfg.object_frame_dropout = 1.0 if cases[t] is None else 0.0
            if cases[t] is not None:
                term.set_episode_draws(None, object_pose_delay=cases[t])
        if t % DECIMATION == 0:
            expected = max([0] + [c for c, d in cases.items() if d is not None and c + d <= t])
            stamps[t] = observe(t, expected, 0)
        term.apply_actions()
    assert [stamps[t] for t in range(0, 60, 4)] == [0, 0, 0, 12, 12, 12, 12, 12, 12, 36, 36, 36, 36, 36, 52]
    # A new episode at tick 148 (= 4 x 37): frames 116 (due 152) and 140 (due 176) are in flight; nothing published
    # from here on. The old frame due at its episode tick 152 sits in the slot of tick 300, the new episode's tick 152.
    start = term.count
    term.reset(None)
    term.set_episode_draws(None, frame_phase=4, object_pose_delay=36)
    term.cfg.object_frame_dropout = 1.0
    for t in range(start, start + 160):
        scripted.show(t)
        if t % DECIMATION == 0:
            assert observe(t, start, start) == 0
        term.apply_actions()


@cuda
def test_an_exposure_on_the_resets_tick_is_the_resets_reading():
    """The user 11-30: the reset's reading and an exposure on the reset's tick (frame 0 at phase 0) are one pose
    realization - the frame in flight is the reading itself, so the pose the actor reads is the same before and after
    its arrival (age from the reset's tick); at another phase the first exposure is its own draw with its own stamp. The
    object at rest, with bias and jitter, a 10-tick delay."""
    scripted = Scripted(seed=15)
    delay = 10
    term = _term(scripted, object_pose_delay_ticks=(delay, delay), object_frame_period_ticks=(8, 8),
                 object_fixed_bias_position_radius_m=0.003, object_fixed_bias_rotation_max_rad=0.026,
                 object_jitter_position_std_m=0.007, object_jitter_rotation_max_rad=0.06)
    phase_zero = torch.arange(N, device="cuda") % 2 == 0
    term.set_episode_draws(None, frame_phase=torch.where(phase_zero, 0, 3))
    for t in range(24):
        scripted.show(t)
        scripted.states[t]["object"].copy_(scripted.states[0]["object"])
    readings = {}
    for t in range(24):
        scripted.show(t)
        if t % DECIMATION == 0:
            readings[t] = (term.object_pose_w(True).clone(), term.object_pose_age_s()[:, 0].clone())
        term.apply_actions()
        if t == 0:
            # Frame 0 of the phase-0 environments in flight (due at 10): the reset's reading with its stamp.
            slot = term._buffers["object_arrivals"][delay % (delay + 1)]
            held = term._buffers["held"]
            assert torch.equal(slot[phase_zero, :8], held[phase_zero])
            assert bool((slot[phase_zero, 7] == 0).all() & (slot[phase_zero, 8] == delay).all())
    first = readings[0][0]

    def age(ticks):
        return ticks.float() * torch.tensor(DT, dtype=torch.float32)

    zero = torch.zeros(N, dtype=torch.long, device="cuda")
    for t in (4, 8, 12, 16):
        # Phase 0: the reading through frame 0's arrival at 10 until frame 1 (exposed at 8) arrives at 18.
        assert torch.equal(readings[t][0][phase_zero], first[phase_zero]), t
        assert torch.equal(readings[t][1][phase_zero], age(zero + t)[phase_zero]), t
    assert torch.equal(readings[20][1][phase_zero], age(zero + 12)[phase_zero])
    assert not torch.isclose(readings[20][0][phase_zero, :3], first[phase_zero, :3]).all(-1).any()
    # Phase 3: frame 0 exposed at 3 arrives at 13 - a different realization with the stamp 3.
    for t in (4, 8, 12):
        assert torch.equal(readings[t][0][~phase_zero], first[~phase_zero]), t
    assert torch.equal(readings[16][1][~phase_zero], age(zero + 13)[~phase_zero])
    assert not torch.isclose(readings[16][0][~phase_zero, :3], first[~phase_zero, :3]).all(-1).any()


@cuda
def test_a_lost_frame_keeps_the_last_visible_one():
    scripted = Scripted()
    term = _term(scripted, object_pose_delay_ticks=(7, 7), object_frame_dropout=1.0)
    loop = Loop(term, scripted)
    for _ in range(10):
        loop.step()
        assert torch.equal(term.object_pose_w(True), scripted.states[0]["object"])


@cuda
def test_zero_draws_give_the_actor_the_critics_lift_command_bit_for_bit():
    """The lift command's two copies (Kestrel observations.LiftCommand: the actor's (T - its measured object
    height) / 30 cm, the critic's against the simulated height, the same exact T stored at C; the user 11-28) with every
    sensing model on and zero draws: equal bit for bit at every step and across an episode start, and the one launch
    equals the torch column."""
    from manipulation.tasks.kestrel.task.course.lift import LiftState
    from manipulation.tasks.kestrel.task.mdp.observations import LiftCommand

    scripted = Scripted()
    term = _term(scripted, hand_action_delay_ticks=(0, 6), arm_action_delay_ticks=(0, 8),
                 proprioception_delay_ticks=(0, 6), object_pose_delay_ticks=(0, 36), end_effector_body_name="link8")
    zero = dict(hand_action_delay=0, arm_action_delay=0, proprioception_delay=0, object_pose_delay=0)
    term.set_episode_draws(None, **zero)
    # The policy's frame is the recorded one: the object's surface centroid is its origin.
    term._object_frames = SimpleNamespace(object_pose=lambda pose, measured: pose)
    loop = Loop(term, scripted)
    lift = LiftState(N, "cuda", 1 / 240, hold_steps=48, carry_ticks=12, control_ticks=DECIMATION)
    every_other = torch.arange(N, device="cuda") % 2 == 0
    lift_band(lift, slice(None), every_other)
    everyone = torch.arange(N, device="cuda")

    class Tracker:
        lift_object_height_m = property(lambda self: scripted.object.data.root_link_pose_w.torch[:, 2])

    tracker = Tracker()
    tracker.lift = lift
    command = LiftCommand.__new__(LiftCommand)
    command._tracker, command._kernel, command._sensors = tracker, None, term
    for step in range(8):
        loop.step()
        true_height = scripted.object.data.root_link_pose_w.torch[:, 2]
        if step == 0:                                   # the episode start
            lift.bind_targets(everyone, true_height)
        if step == 4:                                   # some episodes start again
            ids = torch.arange(1, N, 3, device="cuda")
            term.reset(ids)
            term.set_episode_draws(ids, **zero)
            lift.bind_targets(ids, true_height[ids])
        if step in (2, 6):                              # B10 confirmed: the lift starts (T stays the start's)
            lift.start_lift(every_other, true_height, torch.tensor([[0.0, 0.0, 0.0, 1.0]], device="cuda").expand(N, 4))
        actor, critic = command(None, measured=True).clone(), command(None, measured=False).clone()
        assert term.records and torch.equal(actor, critic)
        # The one launch is the torch column's float32 operations.
        assert torch.equal(critic, LiftCommand.torch_columns(lift.height_target, true_height))
        assert critic.shape == (N, 1)


@cuda
def test_the_per_tick_and_per_step_work_never_synchronizes_the_host():
    scripted = Scripted()
    term = _term(scripted, **TRACKING, hand_action_delay_ticks=(0, 6), arm_action_delay_ticks=(0, 8),
                 proprioception_delay_ticks=(0, 6), object_pose_delay_ticks=(0, 36), object_pose_delay_jitter_ticks=4,
                 object_jitter_position_std_m=0.004, object_jitter_rotation_max_rad=0.035, object_frame_dropout=0.025,
                 hand_joint_position_noise_std_rad=0.01, hand_joint_velocity_noise_std_rad_s=0.1,
                 hand_hold_probability=0.05, command_miss_probability=0.01, object_outage_rate_per_s=(0.0, 0.2))
    loop = Loop(term, scripted)
    loop.step()
    hand, base, arm = loop.hand, loop.base, loop.arm
    ids = torch.tensor([2, 5, 7], device="cuda")
    # Gaps of both kinds in progress (a huge rate in half of the environments: a gap at every free exposure).
    term.set_episode_draws(torch.arange(0, N, 2, device="cuda"), outage_rate=1.0e6)
    for _ in range(40):
        loop.step()
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for _ in range(3):
            term.arm_begin(arm)
            term.base_begin(*base)
            term.hand_begin(*hand)
            for k in range(DECIMATION):
                term.hand_command(*hand)
                term.base_command(*base)
                term.arm_command(arm, k == 0)
                term.apply_actions()
            term.robot_state(True)
            term.object_pose_w(True)
            term.object_pose_age_s()
            term.context()
            term.reset(ids)
    finally:
        torch.cuda.set_sync_debug_mode("default")


@cuda
def test_a_hold_resends_q_and_tau_of_exactly_its_joints_for_its_steps_and_a_miss_resends_every_command():
    """The actuators receive, after each command's own delay, the sent command: per control step the held one, except
    a hold's joints (both q* and tau_ff) and every command of a missed step, which repeat the last sent one. A hold takes
    3 distinct joints for 1 ... 6 control steps and starts only when none is active."""
    torch.manual_seed(3)
    scripted = Scripted()
    hand_delay, arm_delay = 3, 5
    term = _term(scripted, hand_action_delay_ticks=(hand_delay,) * 2, arm_action_delay_ticks=(arm_delay,) * 2,
                 hand_hold_probability=0.3, hand_hold_joints=3, hand_hold_steps=(1, 6), command_miss_probability=0.1)
    loop = Loop(term, scripted)
    for _ in range(80):
        loop.step()
    # The sent commands of the reference: the episode's pre-first-command command, then per step the held command
    # where nothing is frozen.
    pre = [torch.stack([loop.pre[n][c] for n in range(N)]) for c in range(6)]
    last, reference, arrivals = [value.clone() for value in pre], {}, {}
    for step, (miss, mask, _) in enumerate(loop.events):
        frozen_hand = (miss.bool().unsqueeze(-1) | mask.bool())
        for tick in range(step * DECIMATION, (step + 1) * DECIMATION):
            held = loop.held[tick]
            for c in (0, 1):
                last[c] = torch.where(frozen_hand, last[c], held[c])
            for c in (2, 3, 4, 5):
                keep = miss.bool().view(-1, *([1] * (held[c].ndim - 1)))
                last[c] = torch.where(keep, last[c], held[c])
            reference[tick] = [value.clone() for value in last]
            # A missed step's arm target never arrives as a new command.
            arrivals[tick] = (~miss.bool()).int() if tick % DECIMATION == 0 else torch.zeros_like(miss)
    for tick, sent in loop.sent.items():
        for delay, columns in ((hand_delay, (0, 1)), (arm_delay, (2, 3, 4, 5))):
            expected = reference[tick - delay] if tick >= delay else pre
            assert all(torch.equal(sent[c], expected[c]) for c in columns)
        expected = arrivals[tick - arm_delay] if tick >= arm_delay else torch.zeros_like(sent[6])
        assert torch.equal(sent[6], expected)
    # The hold structure: 3 joints, constant while steps remain, 1 ... 6 steps, a new one only after the last ended.
    started = 0
    for (_, mask, left), (_, previous_mask, previous_left) in zip(loop.events[1:], loop.events[:-1]):
        going = previous_left > 0
        assert torch.equal(mask[going], previous_mask[going]) and torch.equal(left[going], previous_left[going] - 1)
        fresh = ~going & (mask.sum(-1) > 0)
        assert (mask[~going].sum(-1) == 0).logical_or(mask[~going].sum(-1) == 3).all()
        assert ((left[fresh] >= 0) & (left[fresh] <= 5)).all() and (left[~going & ~fresh] == 0).all()
        started += int(fresh.sum())
    misses = sum(int(miss.sum()) for miss, _, _ in loop.events)
    assert started > 100 and 0 < misses < 0.25 * N * len(loop.events)
    # The critic's context: the latest step's miss flag and hold mask (after the delivered object pose's age).
    miss, mask, _ = loop.events[-1]
    context = term.context()
    assert torch.equal(context[:, 14], miss.float()) and torch.equal(context[:, 16:], mask)


def _pcg(state):
    """Warp's rand_pcg (warp/native/rand.h) on Python ints."""
    b = (state * 747796405 + 2891336453) & 0xFFFFFFFF
    c = (((b >> ((b >> 28) + 4)) ^ b) * 277803737) & 0xFFFFFFFF
    return ((c >> 22) ^ c) & 0xFFFFFFFF


def _usable(seed, frame, dropout):
    """Whether the exposure ``frame`` of the episode keyed by ``seed`` survives the dropout (sensor_kernels._kept: the
    first draw of the stream rand_init(seed, 4 frame))."""
    state = _pcg((seed + _pcg((4 * frame) & 0xFFFFFFFF)) & 0xFFFFFFFF)
    return not ((_pcg(state) >> 8) / 16777216.0 < float(torch.tensor(dropout, dtype=torch.float32)))


def _delay(seed, frame, base, jitter, low, high):
    """The delivery delay of the exposure ``frame`` (sensor_kernels._latency): the base plus U1 - U2 from the stream
    rand_init(seed, 4 frame + 3) (warp's randi: rand_pcg(state) % (max - min) + min) where that lies in [low, high],
    else the base."""
    if jitter <= 0:
        return base
    state = _pcg((seed + _pcg((4 * frame + 3) & 0xFFFFFFFF)) & 0xFFFFFFFF)
    state = _pcg(state)
    u1 = state % (jitter + 1)
    state = _pcg(state)
    u2 = state % (jitter + 1)
    delay = base + u1 - u2
    return delay if low <= delay <= high else base


def _estimator_trace(term, scripted, ticks, every=None):
    """``ticks`` recorded ticks of the estimator on one live state (``every``: all environments start a new episode
    every that many ticks, before that tick's record). Per tick, stacked (T, N, ...): the tick, the start, the phase,
    the episode seed, the tracking state before and after the record, the gap's missed exposures, the registration
    request, the fit's end, the bias parts and the held frame (pose and exposure tick)."""
    names = ("start", "frame_phase", "episode_seed", "gap_frames_missed", "registration_requested", "fit_end",
             "fixed_bias", "fit_residual", "bias")
    rows = {name: [] for name in ("tick", "before", "after", "held", *names)}
    for _ in range(ticks):
        if every and term.count % every == 0 and term.count:
            term.reset(None)
        rows["before"].append(term.tracking_state.clone())
        rows["tick"].append(term.count)
        term.apply_actions()
        rows["after"].append(term.tracking_state.clone())
        rows["held"].append(term._buffers["held"].clone())
        for name in names:
            rows[name].append(getattr(term, name).clone())
    trace = {name: torch.stack(value).cpu() for name, value in rows.items() if name != "tick"}
    trace["tick"] = torch.tensor(rows["tick"])[:, None].expand(-1, N)
    offset = trace["tick"] - trace["start"] - trace["frame_phase"].long()
    trace["exposure"] = (offset >= 0) & (offset % 8 == 0)
    trace["frame"] = torch.div(offset, 8, rounding_mode="floor")
    return trace


@cuda
def test_gaps_start_at_the_episode_rate_on_free_exposures_with_the_short_and_long_split_and_lengths():
    """Family A (user 11-20, Codex design round 2): on each free exposure a gap starts with 1 - exp(-lambda / 30); 10 %
    of the gaps are long. A short gap hides U{3..12} exposures, a long one U{15..30}; only a long gap's 15th missed
    exposure requests a registration, whose fit lasts U(1.0, 1.5) s. lambda is drawn per episode in U(0, 0.2) / s."""
    torch.manual_seed(8)
    scripted = Scripted(seed=3)
    term = _term(scripted, **TRACKING, object_outage_rate_per_s=(3.0, 3.0), object_frame_dropout=0.025)
    trace = _estimator_trace(term, scripted, 12000, every=1500)        # 8 episodes per environment
    exposure, before, after = trace["exposure"], trace["before"], trace["after"]
    free = exposure & (before == FREE)
    onsets = free & (after == HIDDEN)
    # The rate's estimate from the per-exposure onset share p = 1 - exp(-lambda T), T = 8 ticks.
    rate = -math.log(1.0 - float(onsets.sum()) / float(free.sum())) / (8 * DT)
    assert int(onsets.sum()) > 1500 and 2.75 < rate < 3.25, rate
    # The gaps' ends: their hidden exposures (the missed count) and their registration request.
    ends = (before == HIDDEN) & (after == RELOCK)
    lengths, requests = trace["gap_frames_missed"][ends], trace["registration_requested"][ends]
    long_gap = lengths >= 15
    share = float(long_gap.float().mean())
    assert 0.07 < share < 0.13, share
    short, long = lengths[~long_gap], lengths[long_gap]
    assert set(short.tolist()) == set(range(3, 13)) and abs(float(short.float().mean()) - 7.5) < 0.3
    assert set(long.tolist()) <= set(range(15, 31)) and abs(float(long.float().mean()) - 22.5) < 1.5
    assert torch.equal(requests, long_gap.int())
    # A fit starts only after a requested registration; it lasts the gap's draw in [1.0, 1.5] s.
    fits = (before == RELOCK) & (after == FITTING)
    assert bool((trace["registration_requested"][fits] == 1).all())
    duration = trace["fit_end"][fits] - trace["tick"][fits]
    assert int(duration.min()) >= 240 and int(duration.max()) <= 360 and 285 < float(duration.float().mean()) < 315
    registrations = (before == FITTING) & (after == FREE)
    assert int(registrations.sum()) > 100 and bool((trace["tick"][registrations] >= trace["fit_end"][registrations]).all())
    # The episode's rate at the training range.
    term = _term(scripted, **TRACKING, object_outage_rate_per_s=(0.0, 0.2))
    rates = []
    for _ in range(300):
        term.reset(None)
        rates.append(term.outage_rate.clone())
    rates = torch.cat(rates)                                         # 9600 episodes: std of the mean 0.0006
    assert float(rates.min()) >= 0.0 and float(rates.max()) <= 0.2 and abs(float(rates.mean()) - 0.1) < 0.003


@cuda
def test_a_short_gap_relocks_on_the_second_usable_exposure_and_a_long_gap_registers_with_a_new_residual():
    """Every exposure's transition: a free usable exposure is published; nothing from a gap's onset on; after a gap the
    first usable exposure re-locks and the second is published (a short gap: the fit residual kept) or starts the fit (a
    long gap); the first usable exposure at or after the fit's end is published with a new fit residual (the fixed part
    unchanged), the only residual changes. A dropped exposure is not usable; drops alone never request a registration."""
    torch.manual_seed(4)
    scripted = Scripted(seed=5)
    dropout = 0.2
    term = _term(scripted, **{**TRACKING, "object_long_gap_probability": 0.5}, object_outage_rate_per_s=(6.0, 6.0),
                 object_frame_dropout=dropout)
    true = scripted.states[0]["object"].cpu()
    trace = _estimator_trace(term, scripted, 6000, every=2000)
    checked = {"published": 0, "relock": 0, "registration": 0, "drop": 0}
    for n in range(N):
        usable_count = 0
        for t in range(trace["tick"].shape[0]):
            if not bool(trace["exposure"][t, n]):
                continue
            tick, start, seed = int(trace["tick"][t, n]), int(trace["start"][t, n]), int(trace["episode_seed"][t, n])
            usable = _usable(seed, int(trace["frame"][t, n]), dropout)
            was, now = int(trace["before"][t, n]), int(trace["after"][t, n])
            if tick == start:
                # The reset's reading and an exposure at the start share the stamp 0: only the transition is checked.
                assert was == FREE and now in (FREE, HIDDEN)
                usable_count = 0
                continue
            # A publish stamps the held frame with this exposure's tick.
            published = int(trace["held"][t, n, 7]) == tick - start
            residual_changed = not torch.equal(trace["fit_residual"][t, n], trace["fit_residual"][t - 1, n])
            assert torch.equal(trace["fixed_bias"][t, n], trace["fixed_bias"][t - 1, n])
            if was == FREE:
                assert published == (usable and now == FREE)
                checked["drop"] += int(not usable and now == FREE)
                if now == HIDDEN:
                    usable_count = 0
            elif was == HIDDEN:
                assert not published and now in (HIDDEN, RELOCK)
            elif was == RELOCK:
                usable_count += int(usable)
                requested = int(trace["registration_requested"][t, n])
                assert requested == int(int(trace["gap_frames_missed"][t, n]) >= 15)
                if usable_count == 2:
                    assert now == (FITTING if requested else FREE) and published == (not requested)
                    checked["relock"] += int(not requested)
                else:
                    assert now == RELOCK and not published
            elif was == FITTING:
                due = usable and tick >= int(trace["fit_end"][t, n])
                assert (now == FREE) == due and published == due and residual_changed == due
                if due:
                    checked["registration"] += 1
                    bias = trace["bias"][t, n]
                    fixed, residual = trace["fixed_bias"][t, n], trace["fit_residual"][t, n]
                    assert torch.equal(bias[:3], fixed[:3] + residual[:3])
                    torch.testing.assert_close(bias[3:], _quat_mul(residual[3:], fixed[3:]), rtol=0, atol=1e-7)
                    # The refined frame: the true pose with the new composed bias.
                    assert torch.equal(trace["held"][t, n, :3], true[n, :3] + bias[:3])
            if was != FITTING:
                assert not residual_changed
            checked["published"] += int(published)
    assert checked["relock"] > 300 and checked["registration"] > 100 and checked["drop"] > 300, checked


@cuda
def test_the_actor_reads_the_delivered_poses_age():
    """age_s = clip(observation time - exposure time of the delivered pose, 0, 3): the pose the actor reads is the frame
    exposed at that tick (the reset's reading: the reset's tick); a held frame keeps its stamp, a newly delivered one's
    age is its own delivery delay (the episode's base plus the exposure's jitter) plus the time since, a registration's
    pose carries the stamp of its refined frame. A read may show the exposure of its own tick (a zero-delay frame, the
    read evaluating that tick's arrival before its record): its pose carries the bias that tick's record commits, a
    registration's redraw included, so each read is checked once the next step has recorded its tick (Codex review of
    9152564d2, item 3: the oracle searched only the ticks before the read). Environment 0 is that case: base delay 0,
    phase 4, episode seed 1 - exposure 4 is kept and free, due at tick 4, the first read shows it at age 0."""
    torch.manual_seed(6)
    scripted = Scripted(seed=9)
    term = _term(scripted, **{**TRACKING, "object_long_gap_probability": 0.5}, object_outage_rate_per_s=(6.0, 6.0),
                 object_pose_delay_ticks=(0, 36), object_pose_delay_jitter_ticks=4, object_frame_dropout=0.025)
    term.set_episode_draws(torch.tensor([0], device="cuda"), object_pose_delay=0, frame_phase=4, episode_seed=1)
    seeds, phases, bases = (term.episode_seed.tolist(), term.frame_phase.tolist(), term.object_pose_delay.tolist())
    loop = Loop(term, scripted)
    steps = 300
    frames = torch.zeros(steps * DECIMATION + DECIMATION, N, 3, device="cuda")
    reads = []
    for step in range(steps + 1):
        loop.step()
        count = term.count
        # Every recorded tick's frame position (the true pose with the bias its record left).
        for t in range(count - DECIMATION, count):
            frames[t] = scripted.states[t]["object"][:, :3] + loop.bias[t][:, :3]
        if step < steps:
            reads.append((count, term.object_pose_w(True)[:, :3].clone(), term.object_pose_age_s().clone(),
                          term.start.clone()))
    previous, delivered = None, {"new": 0, "registration": 0}
    for step, (count, seen, age, start) in enumerate(reads):
        assert age.shape == (N, 1)
        # The delivered pose is one of the frames exposed up to and including the read's own tick.
        ticks = torch.arange(count + 1, device="cuda")[:, None]
        match = (frames[:count + 1] == seen[None]).all(-1) & (ticks >= start)
        if step == 0:
            assert int(match[:, 0].nonzero().max()) == 4 and float(age[0, 0]) == 0.0
        assert bool(match.any(0).all())
        exposed = (match.long() * ticks).max(0).values
        expected = ((count - exposed).float() * torch.tensor(DT, dtype=torch.float32)).clamp(0.0, 3.0)
        assert torch.equal(age[:, 0], expected)
        delivered_frame = exposed > start
        # Each delivered frame's own delay (its exposure's index on the frame clock).
        frames_index = torch.div(exposed - start - term.frame_phase, 8, rounding_mode="floor").tolist()
        latency = torch.tensor([_delay(seeds[n], frames_index[n], bases[n], 4, 0, 36) for n in range(N)], device="cuda")
        assert bool((count - exposed >= latency)[delivered_frame].all())
        if previous is not None:
            fresh = exposed != previous
            # A newly delivered frame: its delay plus at most a control step.
            lag = count - exposed - latency
            assert bool(((lag >= 0) & (lag < DECIMATION))[fresh & delivered_frame].all())
            delivered["new"] += int((fresh & delivered_frame).sum())
            # A registration's refined frame: exposed at the tick the estimator left FITTING.
            registered = torch.tensor([bool(fresh[n]) and int(exposed[n]) > 0 and int(loop.tracking.get(
                int(exposed[n]) - 1, torch.zeros(N, dtype=torch.int32, device="cuda"))[n]) == FITTING
                for n in range(N)], device="cuda")
            delivered["registration"] += int(registered.sum())
        previous = exposed
    assert delivered["new"] > 400 and delivered["registration"] > 10, delivered


@cuda
def test_an_emptied_arrival_slot_keeps_no_payload():
    """Codex review of 9152564d2, item 1: a slot a frame's arrival consumes or a reset clears keeps no payload (its pose
    and stamp 0), so a NaN pose in flight when its episode is reset never reaches the next episode's captured state
    (the continuation pool admits finite states only), while a pending NaN frame is still part of the state."""
    scripted = Scripted(seed=21)
    term = _term(scripted, object_pose_delay_ticks=(0, 36), object_frame_period_ticks=(8, 8))
    term._env.scene = SimpleNamespace(env_origins=torch.zeros(N, 3, device="cuda"))
    term.set_episode_draws(None, object_pose_delay=torch.arange(N, device="cuda") % 37, frame_phase=7)
    ids = torch.tensor([0], device="cuda")
    # Environment 0: the frame exposed at tick 7 (a NaN pose) is due at 43.
    term.set_episode_draws(ids, object_pose_delay=36)
    arrivals = term._buffers["object_arrivals"]
    for t in range(80):
        scripted.show(t)
        if t == 7:
            scripted.object.data.root_link_pose_w.torch[0, 0] = float("nan")
        if t == 8:
            assert not bool(torch.isfinite(term.capture_episode(ids)).all())
            term.reset(ids)
            term.set_episode_draws(ids, object_pose_delay=36, frame_phase=4)
            assert bool(torch.isfinite(term.capture_episode(ids)).all())
        term.apply_actions()
        empty = arrivals[..., 8] == -1.0
        assert bool((arrivals[..., :8][empty] == 0.0).all()), t
        assert bool(torch.isfinite(term.object_pose_w(True)).all())
    assert bool(torch.isfinite(term.capture_episode(torch.arange(N, device="cuda"))).all())


@cuda
def test_the_age_is_clipped_at_three_seconds():
    """No delivery for longer than 3 s (a long gap from the first exposure and a 4 s fit): the age holds 3 s until the
    registration's frame arrives, then that frame's age."""
    torch.manual_seed(2)
    scripted = Scripted(seed=2)
    term = _term(scripted, **{**TRACKING, "object_long_gap_probability": 1.0, "object_long_gap_frames": (30, 30),
                              "object_registration_duration_s": (4.0, 4.0)},
                 object_outage_rate_per_s=(1.0e6, 1.0e6), object_pose_delay_ticks=(7, 7))
    loop = Loop(term, scripted)
    ages, unclipped = [], []
    for _ in range(420):
        loop.step()
        ages.append(term.object_pose_age_s()[:, 0].clone())
        unclipped.append((term.count - term.start).float() * DT)
    ages, unclipped = torch.stack(ages), torch.stack(unclipped)
    held = unclipped < 4.0                      # before any registration's frame can arrive
    torch.testing.assert_close(ages[held], unclipped[held].clamp(max=3.0), rtol=0, atol=1e-5)
    assert float(ages.max()) == 3.0 and bool((ages[unclipped > 3.0] <= 3.0).all())
    # The registration's frame arrived in every environment: its age is below the cap again.
    assert bool((ages[-1] < 3.0).all())


@cuda
def test_a_gap_at_the_first_exposure_holds_the_resets_reading():
    """DR line owner (11-20): a gap from an episode's first exposure holds the reset's reading - the first measured pose
    with the episode's bias draw (and its own jitter), exposed at the reset's tick - from the reset observation through
    the gap and its re-lock, never zeros and never the previous episode's frame; the first published frame then arrives
    with its own exposure stamp."""
    torch.manual_seed(12)
    scripted = Scripted(seed=11)
    delay = 3
    term = _term(scripted, **{**TRACKING, "object_long_gap_probability": 0.0, "object_short_gap_frames": (12, 12)},
                 object_pose_delay_ticks=(delay, delay), object_jitter_position_std_m=0.004,
                 object_outage_rate_per_s=(0.1, 0.1))
    loop = Loop(term, scripted)
    for _ in range(10):
        loop.step()
    previous = term.object_pose_w(True).clone()
    # A new episode on a new object state, a gap at every free exposure from its first one.
    scripted.show(term.count, replace=torch.arange(N, device="cuda"))
    term.reset(None)
    term.set_episode_draws(None, outage_rate=1.0e6)
    start = int(term.start[0])
    first = term.object_pose_w(True).clone()
    assert torch.equal(term.object_pose_age_s()[:, 0], torch.zeros(N, device="cuda"))
    # Exposures 0 ... 11 hidden, 12 re-locks, 13 is the first published frame (no dropout).
    published = start + term.frame_phase.long() + 13 * 8
    for _ in range(40):
        loop.step()
        count, reading, age = term.count, term.object_pose_w(True), term.object_pose_age_s()[:, 0]
        holding = count < published + delay
        assert torch.equal(reading[holding], first[holding])
        expected = torch.where(holding, torch.full_like(published, count - start), count - published)
        assert torch.equal(age, (expected.float() * torch.tensor(DT, dtype=torch.float32)).clamp(0.0, 3.0))
        assert not torch.equal(reading[~holding], first[~holding]) or not bool((~holding).any())
    assert not bool((count < published + delay).any())
    assert not torch.isclose(first, previous).all(-1).any() and first[:, :3].abs().sum(-1).gt(0).all()
    # The reset's measurement: the object pose of the episode's first tick with the episode's bias, within the jitter.
    true = scripted.states[start]["object"]
    error = (first[:, :3] - true[:, :3] - term.bias[:, :3]).abs()
    assert float(error.max()) < 5 * 0.004 and float(error.max()) > 0.0


@cuda
def test_hand_joint_noise_reaches_only_the_actors_hand_joint_reading_with_its_std():
    """Zero-mean Gaussian noise of 0.01 rad / 0.1 rad/s on the measured hand joints only, fresh at every observation and
    the same for every read of one observation; the simulated state, the base joints, the palm and the sent commands
    carry none."""
    torch.manual_seed(7)
    scripted = Scripted()
    term = _term(scripted, hand_action_delay_ticks=(0, 6), hand_joint_position_noise_std_rad=0.01,
                 hand_joint_velocity_noise_std_rad_s=0.1)
    term.set_episode_draws(None, hand_action_delay=0)
    loop = Loop(term, scripted)
    position, velocity = [], []
    for _ in range(60):
        loop.step()
        live = scripted.states[term.count]
        state, again, true = term.robot_state(True), term.robot_state(True), term.robot_state(False)
        assert torch.equal(state.joint_pos, again.joint_pos)
        assert torch.equal(true.joint_pos, live["joint_pos"]) and torch.equal(true.joint_vel, live["joint_vel"])
        assert torch.equal(state.joint_pos[:, :JOINTS - HAND], live["joint_pos"][:, :JOINTS - HAND])
        assert torch.equal(state.joint_vel[:, :JOINTS - HAND], live["joint_vel"][:, :JOINTS - HAND])
        assert torch.equal(state.palm_pose_w, live["body_link_pose_w"][:, PALM])
        assert torch.equal(state.palm_vel_w, live["body_link_vel_w"][:, PALM])
        position.append(state.joint_pos[:, HAND_JOINT_IDS] - live["joint_pos"][:, HAND_JOINT_IDS])
        velocity.append(state.joint_vel[:, HAND_JOINT_IDS] - live["joint_vel"][:, HAND_JOINT_IDS])
    for noise, std in ((torch.stack(position), 0.01), (torch.stack(velocity), 0.1)):
        assert abs(float(noise.std()) / std - 1.0) < 0.03 and abs(float(noise.mean())) < 0.03 * std
        # Fresh per observation: consecutive observations' noise is uncorrelated.
        assert abs(float(torch.corrcoef(torch.stack((noise[1:].flatten(), noise[:-1].flatten())))[0, 1])) < 0.03
    for tick, sent in loop.sent.items():
        assert all(torch.equal(a, b) for a, b in zip(sent, loop.held[tick]))

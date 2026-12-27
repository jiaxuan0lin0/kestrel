"""The fused _target_metrics (target_metrics_kernel.py, one launch) against the torch steps: random poses, joints and
bands with planted NaN / infinities / signed zeros and values at the float32-rounded bounds, the ladder rows' palm
and pad gates on and off (plan C: a row judges only what it gates; no preparation bands since 12-02), both palm metrics
(the wrist's distance and the six-point m6, palm_points.py). The kernel runs on the CPU device too
(test_tick_kernels.cpu_kernels). Every flag and the capture state are equal; the hand errors bit for bit on CUDA
(ATen's lane order); the values read through the frame transforms (TorchScript quaternion helpers) and the pseudo-Huber
costs within float32 rounding (ROUNDED)."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from manipulation.tasks.kestrel.task.state import target_metrics_kernel
from manipulation.tasks.kestrel.task.course.palm_points import PalmPointError
from manipulation.tasks.kestrel.task.course.tolerances import DEFAULT_COURSE_TOLERANCE_BOUNDS
from manipulation.tasks.kestrel.task.state.task_state import KestrelTaskState
from tests.kestrel.task import tick_records
from tests.kestrel.task.test_tick_kernels import DEVICES, cpu_kernels

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="The fused kernels run on CUDA.")
JOINTS, BODIES, PALM = 22, 4, 2
BUFFERS = ("final_pose_eligible", "final_pose_eligible_alt", "target_metrics_valid",
           "target_position_error_m", "target_rotation_error_rad", "target_hand_rms_error_rad",
           "target_hand_max_error_rad", "target_hand_abs_error_rad", "target_quality", "target_cost", "hand_quality",
           "hand_cost", "goal_position_palm", "goal_rotation_vector_palm", "episode_initial_position_error_m",
           "episode_initial_rotation_error_rad", "_initial_pose_pending", "target_wrist_position_error_m",
           "target_palm6_error_m", "_reference_valid")
# Within float32 rounding: the frame transforms and the pseudo-Huber hypotenuse (target_metrics_kernel.py).
ROUNDED = ("target_position_error_m", "target_rotation_error_rad", "target_quality", "target_cost", "hand_quality",
           "hand_cost", "goal_position_palm", "goal_rotation_vector_palm", "episode_initial_position_error_m",
           "episode_initial_rotation_error_rad", "target_wrist_position_error_m", "target_palm6_error_m")


def assert_matches(actual, expected, label, rounded, device):
    """Bit for bit, or within float32 rounding where ``rounded`` (and for every float off CUDA, whose torch reductions
    have their own order; PyTorch's CPU kernels - vectorised math, TorchScript's CPU fuser - round a little further from
    the kernel there: up to 1.6e-5 relative on these draws, 1e-5 on CUDA)."""
    if actual.is_floating_point() and (rounded or device != "cuda"):
        rtol = 1.0e-5 if device == "cuda" else 5.0e-5
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=1.0e-6, equal_nan=True,
                                   msg=lambda m: f"{label}: {m}")
    else:
        tick_records.assert_bits_equal(actual, expected, label)


@pytest.fixture
def device_kernels(monkeypatch):
    cpu_kernels(monkeypatch, target_metrics_kernel)


def _unit(generator, *shape, device):
    return torch.nn.functional.normalize(torch.randn(*shape, generator=generator, device=device), dim=-1)


def _tracker(n, device, fused, six=False):
    t = object.__new__(KestrelTaskState)
    t._fused_tick_kernels = fused
    t._fixed_target_metrics_kernel = None
    t._palm_point_error = PalmPointError(device) if six else None
    bounds = DEFAULT_COURSE_TOLERANCE_BOUNDS
    t._course_tolerance_bounds = bounds
    t._final_hand_joint_tolerance_rad = torch.tensor(bounds.final_hand_joint_rad, dtype=torch.float32, device=device)
    t._hand_reward_scale = torch.full((JOINTS,), 0.2, device=device)
    t.cfg = SimpleNamespace(hand_band_max_weight=0.25, palm_points="six" if six else "wrist")
    t._grasp_palm_body_id = PALM
    t._hand_joint_ids = slice(6, 6 + JOINTS)
    t._robot = SimpleNamespace(data=SimpleNamespace(body_link_pose_w=SimpleNamespace(), joint_pos=SimpleNamespace()))
    # The node kernel's maxima are inputs here (_apply); its own test is test_hand_nodes.py.
    t._refresh_hand_nodes = lambda rows=None: None
    t._asset = SimpleNamespace(data=SimpleNamespace(root_link_pose_w=SimpleNamespace()))
    for name in BUFFERS:
        shape = (n, JOINTS) if name == "target_hand_abs_error_rad" else (n, 3) if name.startswith("goal_") else (n,)
        flag = name.endswith(("eligible", "eligible_alt", "_valid")) or name == "_initial_pose_pending"
        dtype = torch.bool if flag else torch.float32
        setattr(t, name, torch.zeros(shape, dtype=dtype, device=device))
    # The arm's palm buffers (task_state._init_stage): on the wrist arm the wrist distance is the palm position error's
    # buffer and m6 its own launch; on the six-point arm m6 is the palm position error's buffer.
    t._palm_six_point_error = t._palm_point_error or PalmPointError(device)
    if six:
        t.target_palm6_error_m = t.target_position_error_m
    else:
        t.target_wrist_position_error_m = t.target_position_error_m
    if fused:
        # The kernel on any device (task_state builds it on CUDA only).
        t._fixed_target_metrics_kernel = target_metrics_kernel.TargetMetricsKernel(t)
    return t


def _special(values, generator, bounds=()):
    flat = values.view(-1)
    specials = [math.nan, math.inf, -math.inf, -0.0, 0.0]
    for bound in bounds:
        b = np.float32(bound)
        specials += [float(b), float(np.nextafter(b, np.float32(np.inf))), float(np.nextafter(b, np.float32(-np.inf)))]
    rows = torch.randint(0, flat.numel(), (len(specials), max(1, flat.numel() // 150)), generator=generator,
                         device=flat.device)
    for row, value in zip(rows, specials):
        flat[row] = value
    return values


def _inputs(n, device, generator):
    rand = lambda *shape: torch.rand(*shape, generator=generator, device=device)
    bounds = DEFAULT_COURSE_TOLERANCE_BOUNDS
    from isaaclab.utils.math import quat_apply, quat_mul

    object_pose = torch.cat((0.1 * rand(n, 3), _unit(generator, n, 4, device=device)), -1)
    body_pose = torch.cat((0.1 * rand(n, BODIES, 3), _unit(generator, n, BODIES, 4, device=device)), -1)
    # Palms near their targets in the object frame (a few mm / degrees off), quaternions off the unit norm by about
    # the tolerance, NaN / inf states.
    target_position = 0.05 * (rand(n, 3) - 0.5)
    target_quaternion = _unit(generator, n, 4, device=device)
    offset = torch.nn.functional.normalize(torch.cat((0.06 * (rand(n, 3) - 0.5), torch.ones(n, 1, device=device)), -1),
                                           dim=-1)
    palm_position_object = target_position + 0.02 * (rand(n, 3) - 0.5)
    body_pose[:, PALM, :3] = object_pose[:, :3] + quat_apply(object_pose[:, 3:], palm_position_object)
    body_pose[:, PALM, 3:] = quat_mul(object_pose[:, 3:], quat_mul(target_quaternion, offset))
    scale = 1.0 + torch.where(rand(n) < 0.1, 2e-3 * (rand(n) - 0.5), torch.zeros(n, device=device))
    body_pose[:, PALM, 3:] *= scale[:, None]
    body_pose[rand(n) < 0.01, PALM, 1] = math.nan
    object_pose[rand(n) < 0.01, 5] = math.inf
    joints = 0.5 * rand(n, 6 + JOINTS)
    joints[rand(n) < 0.01, 10] = math.nan
    target_hand = joints[:, 6:] + 0.3 * (rand(n, JOINTS) - 0.5)
    return dict(
        object_pose=object_pose, body_pose=body_pose, joints=joints, target_position=target_position,
        target_quaternion=target_quaternion, target_hand=target_hand,
        episode_position=_special(0.03 * rand(n), generator, (bounds.final_position_m,)),
        episode_rotation=_special(0.3 * rand(n), generator, (bounds.final_rotation_rad,)),
        episode_node_position=_special(0.05 * rand(n), generator, (bounds.final_node_position_m,)),
        episode_node_rotation=_special(0.4 * rand(n), generator, (bounds.final_node_rotation_rad,)),
        palm_gate=rand(n) < 0.7, pad_gate=rand(n) < 0.6,
        node_way=_special(0.06 * rand(n), generator, (bounds.final_node_position_m,)),
        node_angle=_special(0.4 * rand(n), generator, (bounds.final_node_rotation_rad,)),
        reference_valid=rand(n) < 0.8)


def _apply(t, x):
    t._asset.data.root_link_pose_w.torch = x["object_pose"].clone()
    t._robot.data.body_link_pose_w.torch = x["body_pose"].clone()
    t._robot.data.joint_pos.torch = x["joints"].clone()
    t._final_target_palm_position_object = x["target_position"].clone()
    t._final_target_palm_quaternion_object = x["target_quaternion"].clone()
    t._final_target_hand_q = x["target_hand"].clone()
    t.episode_position_tolerance_m, t.episode_rotation_tolerance_rad = x["episode_position"].clone(), x["episode_rotation"].clone()
    t.episode_node_position_tolerance_m = x["episode_node_position"].clone()
    t.episode_node_rotation_tolerance_rad = x["episode_node_rotation"].clone()
    t.episode_palm_gate, t.episode_pad_gate = x["palm_gate"].clone(), x["pad_gate"].clone()
    t._reference_valid = x["reference_valid"].clone()
    t.target_node_way_max_m, t.target_node_angle_max_rad = x["node_way"].clone(), x["node_angle"].clone()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("six", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_the_fused_target_metrics_equal_the_torch_steps(seed, six, device, device_kernels):
    n = 4099
    generator = torch.Generator(device=device).manual_seed(seed)
    reference, fused = _tracker(n, device, False, six), _tracker(n, device, True, six)
    # Isaac Lab's quaternion helpers are TorchScript functions: their first calls run the profiling executor, whose
    # unfused kernels round differently from the optimized graph every later call runs; the torch steps compare after
    # the warm-up.
    warm = _inputs(n, device, generator)
    for t in (reference, fused):
        _apply(t, warm)
    for _ in range(4):
        reference._target_metrics(), fused._target_metrics()
    for tick in range(6):
        x = _inputs(n, device, generator)
        # A capture tick: the same rows pending on both paths (the fused tail captures them in its launch).
        pending = (torch.rand(n, generator=generator, device=device) < 0.5) & (tick == 2)
        for t in (reference, fused):
            _apply(t, x)
            t._initial_pose_pending.copy_(pending)
        results = [t._target_metrics() for t in (reference, fused)]
        assert reference._fixed_target_metrics_kernel is None and fused._fixed_target_metrics_kernel is not None
        # The fused tracker took the launch, not the torch fallback.
        assert fused._fixed_target_metrics_kernel.applies(fused._robot.data.joint_pos.torch[:, 6:])
        for index, (a, b) in enumerate(zip(*results)):
            assert_matches(b, a, (tick, "result", index), index < 2, device)
        for name in BUFFERS:
            assert_matches(getattr(fused, name), getattr(reference, name), (tick, name), name in ROUNDED, device)
        if tick == 2:
            captured = pending & ~reference._initial_pose_pending
            assert bool(captured.any()) and bool((pending & reference._initial_pose_pending).any())
            assert bool(reference._reference_valid[captured].all())
        # Every mask takes both values.
        for name in ("final_pose_eligible", "final_pose_eligible_alt", "target_metrics_valid"):
            value = getattr(reference, name)
            assert bool(value.any()) and not bool(value.all()), (tick, name)
        assert bool(results[0][2].any()) and not bool(results[0][2].all())
        _assert_row_gates(reference, results[0][2], x)
        # The palm position error is the arm's metric, the wrist's distance kept: m6 >= it on the six-point arm.
        wrist = reference.target_wrist_position_error_m
        finite = torch.isfinite(wrist) & torch.isfinite(reference.target_position_error_m)
        # m6 includes the wrist origin (its own float32 length: torch's norm may round the other way by an ulp or two -
        # 2 ulps on seed 2's draws since the level column left the inputs, 12-02).
        m6 = reference.target_palm6_error_m[finite]
        assert bool((m6 >= wrist[finite] * (1.0 - 4.0 * torch.finfo(torch.float32).eps)).all())
        assert bool((m6 > wrist[finite]).any())
        if six:
            assert reference.target_palm6_error_m is reference.target_position_error_m
        else:
            assert reference.target_wrist_position_error_m is reference.target_position_error_m


def _assert_row_gates(t, eligible, x):
    """The episode eligibility (the lifecycle's target_pose_eligible) at every row: valid, the palm within the row's
    limits where it gates the palm, the worst pad within the row's pad limits where it gates the pads (plan C; until
    12-02 the lift / strict rows took the preparation bands)."""
    palm = (t.target_position_error_m <= x["episode_position"]) & (t.target_rotation_error_rad <= x["episode_rotation"])
    pads = (x["node_way"] <= x["episode_node_position"]) & (x["node_angle"] <= x["episode_node_rotation"])
    expected = t.target_metrics_valid & (~x["palm_gate"] | palm) & (~x["pad_gate"] | pads)
    assert torch.equal(eligible, expected)
    lower = t.target_metrics_valid
    # Both gates were exercised: an ungated failing palm / pad passes, a gated one fails.
    assert bool((lower & ~x["palm_gate"] & ~palm & eligible).any()) and bool((lower & ~x["pad_gate"] & ~pads & eligible).any())
    assert not bool((lower & x["palm_gate"] & ~palm & eligible).any())


@pytest.mark.parametrize("device", DEVICES)
def test_other_layouts_take_the_torch_tail(device, device_kernels):
    n = 32
    t = _tracker(n, device, True)
    _apply(t, _inputs(n, device, torch.Generator(device=device).manual_seed(4)))
    kernel = t._target_metrics_kernel()
    hand_q = t._robot.data.joint_pos.torch[:, 6:]
    assert kernel.applies(hand_q)
    assert not kernel.applies(hand_q.double())
    t.target_node_way_max_m = t.target_node_way_max_m[:5]
    assert not kernel.applies(hand_q)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("six", [False, True])
def test_a_row_refresh_writes_the_full_refresh_bits_on_its_rows_and_nothing_else(six, device, device_kernels):
    """A restore refreshes its rows only (refresh_target_cache(ids)): every per-environment buffer on those rows as the
    full launch writes it from the same state - pending captures included -, every other row as it was."""
    n = 517
    generator = torch.Generator(device=device).manual_seed(11)
    t = _tracker(n, device, True, six)
    _apply(t, _inputs(n, device, generator))
    t._target_metrics()
    _apply(t, _inputs(n, device, generator))
    t._initial_pose_pending.copy_(torch.rand(n, generator=generator, device=device) < 0.5)
    rows = torch.randperm(n, generator=generator, device=device)[:37]
    buffers = {name: value for name, value in vars(t).items()
               if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == n}
    before = {name: value.clone() for name, value in buffers.items()}
    t._target_metrics()
    full = {name: value.clone() for name, value in buffers.items()}
    for name, value in buffers.items():
        value.copy_(before[name])
    t._target_metrics(rows)
    other = torch.ones(n, dtype=torch.bool, device=device)
    other[rows] = False
    changed = 0
    for name, value in buffers.items():
        bits = (lambda a: a) if value.dtype == torch.bool else (lambda a: a.contiguous().view(
            {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]))
        assert torch.equal(bits(value[rows]), bits(full[name][rows])), name
        assert torch.equal(bits(value[other]), bits(before[name][other])), name
        changed += not torch.equal(bits(value[rows]), bits(before[name][rows]))
    assert changed >= 10 and bool(before["_initial_pose_pending"][rows].any())


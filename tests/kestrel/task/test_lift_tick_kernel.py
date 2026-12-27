"""The fused lift tick (lift_kernel.py) equals task_state._update_lift's torch steps (LiftState.update with the
grasp-held masks) bit for bit - every buffer, the set-down edge, the per-tick
qualification at the rows' tolerances and the height error included (the user 12-11): random ticks with planted NaN /
infinities / signed zeros and a steady object in some environments (the qualification passes there). No C, P or
certificate since 12-02: the lift's start (the rise from B10) is the ladder boundary's (test_ladder_event.py)."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.task.course.lift import LiftState
from manipulation.tasks.kestrel.task.course.ladder import ladder_layout
from manipulation.tasks.kestrel.task.state.centroid_height import CentroidHeight
from manipulation.tasks.kestrel.task.state.task_state import (KestrelTaskState,
                                                               KestrelTaskStateCfg,
                                                               course_tolerance_bounds)
from tests.kestrel.task import tick_records

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="The fused kernels run on CUDA.")
BODIES, PALM, LINK8 = 5, 3, 1
# The lift windows' per-row bands (layout R's lift rows 11 ... 11.8 and 12).
BOUNDS = course_tolerance_bounds(KestrelTaskStateCfg())
LAYOUT = ladder_layout("T", BOUNDS)


def _lift_state(lift):
    out = {name: value for name, value in vars(lift).items() if isinstance(value, torch.Tensor)}
    return out


def _special(values, generator):
    flat = values.view(-1)
    rows = torch.randint(0, flat.numel(), (5, max(1, flat.numel() // 200)), generator=generator, device=flat.device)
    for row, value in zip(rows, (math.nan, math.inf, -math.inf, -0.0, 0.0)):
        flat[row] = value
    return values


def _tracker(n, device, fused, generator):
    rand = lambda *shape: torch.rand(*shape, generator=generator, device=device)
    t = object.__new__(KestrelTaskState)
    t._fused_tick_kernels = fused
    lift = LiftState(n, device, 1.0 / 240.0, hold_steps=48, carry_ticks=12, control_ticks=4)
    torch.manual_seed(0)
    for name, value in vars(lift).items():
        if isinstance(value, torch.Tensor):
            if value.dtype == torch.bool:
                value.copy_(torch.rand(value.shape, device=device) < 0.5)
            elif value.dtype == torch.int64:
                value.copy_(torch.randint(0, 50, value.shape, device=device))
            else:
                value.copy_(torch.rand(value.shape, device=device) * 0.2 - 0.02)
    lift.reference_quat.copy_(torch.nn.functional.normalize(torch.randn(n, 4, device=device), dim=-1))
    # The set-down run around its limit (the edge from the first ticks).
    lift.rest_ticks.copy_(torch.randint(0, lift.set_down_window + 2, (n,), device=device))
    t.lift = lift
    t.lifecycle = SimpleNamespace()
    t.safety = SimpleNamespace()
    t._grasp_palm_body_id, t._end_effector_body_id = PALM, LINK8
    t._robot = SimpleNamespace(data=SimpleNamespace(body_link_pose_w=SimpleNamespace(torch=None),
                                                    root_link_pose_w=SimpleNamespace(torch=None)))
    t._asset = SimpleNamespace(data=SimpleNamespace(body_mass=SimpleNamespace(torch=None),
                                                    root_link_pose_w=SimpleNamespace(torch=None)))
    t._env = SimpleNamespace(scene=SimpleNamespace(env_origins=None), cfg=SimpleNamespace(sim=SimpleNamespace(gravity=(0.0, 0.0, -9.81))))
    t._course_tolerance_bounds, t._ladder_table = BOUNDS, LAYOUT.table(device)
    t.ladder = SimpleNamespace(K=LAYOUT.K)
    # Objects whose surface centroid is their recorded origin.
    t._fixed_centroid_height = CentroidHeight((torch.arange(n, device=device) % 5).int(), torch.zeros(5, 3, device=device))
    return t


def _inputs(n, device, generator, tick, anchor, steady):
    rand = lambda *shape: torch.rand(*shape, generator=generator, device=device)
    flag = lambda rate, *shape: rand(*(shape or (n,))) < rate
    pose = torch.zeros(n, BODIES, 7, device=device)
    pose[..., :3] = 0.05 * rand(n, BODIES, 3)
    pose[..., 3:] = torch.nn.functional.normalize(torch.randn(n, BODIES, 4, generator=generator, device=device), dim=-1)
    pose[rand(n) < 0.01, PALM, :] = math.nan
    pose[rand(n) < 0.01, PALM, 2] = math.inf
    pose[rand(n) < 0.01, LINK8, 2] = math.nan
    origins = 0.01 * rand(n, 3)
    base = 0.01 * rand(n, 7)
    mass = _special(0.3 * rand(n, 2), generator)
    # The object's root pose: its z over the same range as the random height targets (row 12's band and both sides of
    # the target reached), with planted non-finite values and signed zeros (the lift reads the z column in place).
    object_pose = torch.rand(n, 7, generator=generator, device=device)
    object_pose[:, 2] = 0.2 * rand(n) - 0.02
    # A steady object (``steady`` > 0): within ``steady`` [m] per axis of its ``anchor`` at every tick (4 mm: inside
    # the hold radius, 8 mm: across it at times), at times exactly on it.
    jitter = torch.where(rand(n, 1) < 0.3, 0.0, steady[:, None] * (2.0 * rand(n, 3) - 1.0) / 2.0)
    object_pose[:, :3] = torch.where(steady[:, None] > 0, anchor + jitter, object_pose[:, :3])
    object_pose[:, 2] = _special(object_pose[:, 2].clone(), generator)
    # The steady environments mostly at their row's grasp (the qualification's run grows there).
    good = (steady > 0) & (rand(n) > 0.03)
    x = dict(
        drop=flag(0.05), severe=flag(0.03), excessive=flag(0.03), stable=flag(0.6), terminal=flag(0.6),
        target_eligible=flag(0.6), hold_count=torch.randint(0, 60, (n,), generator=generator, device=device),
        threshold=torch.where(rand(n) < 0.5, 48, 12).long(), table=flag(0.2), reference=flag(0.6),
        completion=flag(0.5), possession=flag(0.6), object_table=flag(0.3),
        final_pose=flag(0.5), reference_valid=flag(0.9),
        force=_special(5.0 * rand(n), generator),
        # The largest hand body's object force: often at or below the set-down's 0.1 N.
        hand_force=_special(torch.where(rand(n) < 0.5, 0.12 * rand(n), 2.0 * rand(n)), generator),
        # The summed arm / bracket object force (the return / drop charge's robot contact): often at or below 0.1 N.
        arm_force=_special(torch.where(rand(n) < 0.7, 0.12 * rand(n), 2.0 * rand(n)), generator),
        pose=pose, origins=origins, base=base, mass=mass, object_pose=object_pose,
        boundary=tick % 4 == 3,
        # The current row (the lift rows often) and the window grasp's errors around the airborne bands.
        level=torch.where(rand(n) < 0.7, torch.randint(LAYOUT.lift_row, LAYOUT.K + 1, (n,), generator=generator,
                                                       device=device),
                          torch.randint(1, LAYOUT.K + 1, (n,), generator=generator, device=device)),
        metrics_valid=flag(0.9), position=_special(0.06 * rand(n), generator), rotation=0.4 * rand(n),
        way=0.03 * rand(n), angle=0.6 * rand(n))
    for name in ("drop", "severe", "excessive", "table"):
        x[name] &= ~good
    for name in ("final_pose", "reference_valid", "metrics_valid"):
        x[name] |= good
    for name in ("position", "rotation", "way", "angle"):
        x[name] = torch.where(good, 0.1 * x[name], x[name])
    return x


def _apply(t, x):
    lc, sf = t.lifecycle, t.safety
    lc.drop_latched, lc.grasp_stable_latched = x["drop"].clone(), x["stable"].clone()
    lc.terminal_pose_eligible, lc.target_pose_eligible = x["terminal"].clone(), x["target_eligible"].clone()
    lc.success_hold_steps_count, lc.success_hold_steps_by_env = x["hold_count"].clone(), x["threshold"].clone()
    lc.success_hold_threshold = lc.success_hold_steps_by_env
    sf.severe_table_collision_latched, sf.excessive_object_contact_latched = x["severe"].clone(), x["excessive"].clone()
    sf.current_table_contacting = x["table"].clone()
    sf.hand_object_peak_n = x["hand_force"].clone()
    t.arm_contacts = SimpleNamespace(object_total=x["arm_force"].clone())
    t._tick_reference_possession = x["reference"].clone()
    t.episode_completion_contact, t.object_table_contacting = x["completion"].clone(), x["object_table"].clone()
    t.final_pose_eligible, t._reference_valid = x["final_pose"].clone(), x["reference_valid"].clone()
    t.object_table_contact_force_n = x["force"].clone()
    t._robot.data.body_link_pose_w.torch = x["pose"].clone()
    t._robot.data.root_link_pose_w.torch = x["base"].clone()
    t._asset.data.body_mass.torch = x["mass"].clone()
    t._asset.data.root_link_pose_w.torch = x["object_pose"].clone()
    t._env.scene.env_origins = x["origins"].clone()
    t.episode_course_level, t.target_metrics_valid = x["level"].clone(), x["metrics_valid"].clone()
    t.target_position_error_m, t.target_rotation_error_rad = x["position"].clone(), x["rotation"].clone()
    t.target_node_way_max_m, t.target_node_angle_max_rad = x["way"].clone(), x["angle"].clone()
    t._endpoint_sample = x["boundary"]


@cuda
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_fused_lift_tick_equals_the_torch_steps(seed):
    device, n = "cuda", 4099
    generator = torch.Generator(device=device).manual_seed(seed)
    reference = _tracker(n, device, False, torch.Generator(device=device).manual_seed(100 + seed))
    fused = _tracker(n, device, True, torch.Generator(device=device).manual_seed(100 + seed))
    seen, qualified = set(), torch.zeros(n, dtype=torch.bool, device=device)
    # Surface centroids up to 1 cm off the recorded origins.
    centroid = 0.01 * (2.0 * torch.rand(5, 3, generator=generator, device=device) - 1.0)
    for t in (reference, fused):
        t.centroid_height.centroid_m.copy_(centroid)
    # The steady environments (60 %, half of them jittering across the hold radius) and their anchors: z within 2 cm
    # of the target (the lift rows' tolerances met, row 12's at times).
    draw = torch.rand(n, generator=generator, device=device)
    steady = torch.where(draw < 0.3, 0.004, torch.where(draw < 0.6, 0.008, 0.0))
    anchor = 0.5 * torch.rand(n, 3, generator=generator, device=device)
    anchor[:, 2] = reference.lift.height_target + 0.04 * torch.rand(n, generator=generator, device=device) - 0.02
    for tick in range(64):
        x = _inputs(n, device, generator, tick, anchor, steady)
        previous = {k: v.clone() for k, v in _lift_state(reference.lift).items()}
        if tick in (21, 50):
            ids = torch.arange(tick % 3, n, 7, device=device)
            for t in (reference, fused):
                t.lift.reset(ids)
        for t in (reference, fused):
            if tick % 4 == 0:
                t.lift.begin_control_step()
            _apply(t, x)
            t._update_lift(x["possession"].clone())
        assert reference._fixed_lift_tick_kernel is None and fused._fixed_lift_tick_kernel is not None
        a, b = _lift_state(reference.lift), _lift_state(fused.lift)
        for name in a:
            tick_records.assert_bits_equal(b[name], a[name], (tick, name))
            if not torch.equal(tick_records.bits(a[name]), tick_records.bits(previous[name])):
                seen.add(name)
        qualified |= reference.lift.interval_hold
    untouched = set(_lift_state(reference.lift)) - seen
    # The row flags, H, z_grasp and T belong to the episode start and the binding; the lift's start (the rise, the tilt
    # reference, the time) to B10's confirming boundary (start_lift); the slip's reference to the observation
    # (LiftState.slip).
    assert untouched <= {"active", "strict", "step_rise", "grasp_height", "height_target", "slip_reference",
                         "slip_referenced", "c_rise", "reference_quat", "start_time_s"}, untouched
    assert {"rest_ticks", "slip_referenced", "hold_ticks", "interval_hold", "max_tilt_rad"} <= seen
    # The qualification passed somewhere.
    assert int(qualified.sum()) > 50
    assert {"lifted", "drop_charged", "lift_ticks", "return_ticks", "drop_ticks", "events", "step_charge"} <= seen


@cuda
def test_other_layouts_take_the_torch_steps():
    device, n = "cuda", 32
    generator = torch.Generator(device=device).manual_seed(3)
    t = _tracker(n, device, True, generator)
    x = _inputs(n, device, generator, 0, torch.zeros(n, 3, device=device), torch.zeros(n, device=device))
    _apply(t, x)
    kernel = t._lift_tick_kernel()
    assert kernel.applies(x["possession"])
    assert not kernel.applies(x["possession"].double())
    t.lifecycle.drop_latched = None
    assert not kernel.applies(x["possession"])


@cuda
def test_the_lift_command_launch_equals_its_torch_column():
    """observations.LiftCommand's one launch (lift_kernel.LiftCommandKernel) equals its torch column
    (lift.remaining_height_column) bit for bit on CUDA (the CPU torch column divides where CUDA multiplies by the
    reciprocal: within one ulp): (T - z_obj) / 30 cm, 0 where not finite, with planted NaN / infinities / signed zeros in
    the target and the height."""
    from manipulation.tasks.kestrel.task.course.lift_kernel import LiftCommandKernel
    from manipulation.tasks.kestrel.task.mdp.observations import LiftCommand

    device, n = "cuda", 4099
    generator = torch.Generator(device=device).manual_seed(5)
    target = _special(torch.rand(n, generator=generator, device=device) * 0.6 + 0.6, generator)
    height = _special(torch.rand(n, generator=generator, device=device) * 1.6, generator)
    kernel = LiftCommandKernel(device, n)
    launched = kernel(target, height)
    expected = LiftCommand.torch_columns(target, height)
    assert launched.shape == (n, 1) == expected.shape
    tick_records.assert_bits_equal(launched, expected, "lift_command")
    torch.testing.assert_close(launched.cpu(), LiftCommand.torch_columns(target.cpu(), height.cpu()), rtol=0.0,
                               atol=3e-7)
    assert bool(expected.isfinite().all()) and bool((expected < -1.0).any()) and bool((expected > 2.0).any())
    assert bool((expected == 0.0).any())


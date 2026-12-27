"""The fused small steps of the physics tick (tick_kernel.py: the success gate, the
contact memory observed at every row, the recovery costs, the press, the post-lift timers,
the lifecycle's derived inputs, the fixed final hold, the ladder's control interval with its reference-S2 bits, the hand's
load, the object's support - the table's |F_z| read from the sensor's force matrix in place - and the NaN-propagating
maxima of the four errors and the tick's effective depth D*) equal _tick_after_contact's torch steps bit for bit. The other tick components are stubs that record what they
receive, identical on both paths; every buffer the steps write and every value they hand on is compared. The kernels run
on the CPU too (the same Warp kernels launched on the CPU device: cpu_kernels below), so the comparison runs without a
GPU."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import warp as wp

from manipulation.tasks.kestrel.core.kernels.launch import CachedLaunch
from warp._src.types import is_array

from manipulation.tasks.kestrel.core.task_state.tracker import ReferencePoseMetrics
from manipulation.tasks.kestrel.task.guidance.contact_memory import ContactMemory
from manipulation.tasks.kestrel.task.course.tolerances import CourseToleranceBounds
from manipulation.tasks.kestrel.task.course.ladder import (
    FINAL_STAGE_TICK, TICKS_PER_LEVEL, LadderState, ladder_layout)
from manipulation.tasks.kestrel.task.state.table_support import SUPPORT_X_M, SUPPORT_Y_M
from manipulation.tasks.kestrel.task.state.task_state import KestrelTaskState
from tests.kestrel.task import tick_records

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="The fused kernels run on CUDA.")
# The devices the fused kernels are compared on: the CPU (Warp's CPU device, cpu_kernels) and CUDA where present.
DEVICES = ["cpu", pytest.param("cuda", marks=cuda)]
DT = 1.0 / 240.0
BOUNDS = CourseToleranceBounds(final_position_m=0.02, final_rotation_rad=math.radians(10.0))
LAYOUT = ladder_layout("T", BOUNDS)
class CpuLaunch:
    """CachedLaunch's call on any device: the real CachedLaunch on CUDA, else ``launch(dim, args)`` = wp.launch on the
    CPU device with zero-copy views (array arguments are tensors of the kernel argument's dtype, vector dtypes from
    their trailing dimension)."""

    def __init__(self, kernel, device) -> None:
        self.kernel = kernel
        self._dtypes = [arg.type.dtype if is_array(arg.type) else None for arg in kernel.adj.args]
        self._cuda = CachedLaunch(kernel, device) if torch.device(device).type == "cuda" else None

    def __call__(self, dim, args) -> None:
        if self._cuda is not None:
            self._cuda(dim, args)
            return
        if (dim if isinstance(dim, int) else min(dim)) <= 0:
            return
        inputs = [wp.from_torch(value, dtype=dtype) if dtype is not None else value
                  for value, dtype in zip(args, self._dtypes)]
        wp.launch(self.kernel, dim=dim, inputs=inputs, device="cpu")


def cpu_kernels(monkeypatch, *modules) -> None:
    """Let the fused kernels of ``modules`` (their module-level CachedLaunch) run on the CPU device."""
    for module in modules:
        monkeypatch.setattr(module, "CachedLaunch", CpuLaunch)


def fused_tick_kernels(tracker):
    """The tracker's fused tick kernels, built on any device (task_state builds them on CUDA only)."""
    from manipulation.tasks.kestrel.task.state.tick_kernel import TickKernels

    tracker._fixed_tick_kernels = TickKernels(tracker)
    return tracker._fixed_tick_kernels


@pytest.fixture
def device_kernels(monkeypatch):
    from manipulation.tasks.kestrel.task.state import tick_kernel

    cpu_kernels(monkeypatch, tick_kernel)
STATE = ("object_table_excess_impulse_n_s", "post_lift_time_s",
         "object_table_contact_after_prelift_time_s", "post_lift_object_table_contact", "post_lift_hand_table_contact",
         "airborne_time_s", "final_hold_steps_count", "final_hold_steps_count_alt", "target_effective_depth_m")


def _cfg(press_rate):
    from manipulation.tasks.kestrel.core.constants import TABLE_CONTACT_MAXIMUM_COST_RATE
    from manipulation.tasks.kestrel.task.state.task_state import (
        SIDE_REALIZED_FINAL_POSSESSION_SEMANTICS)

    # The press charge capped at Kestrel's 3 / s (PLAN_D addendum B (a)): at the rate 0.05 / s per N an excess
    # above 60 N reaches the cap (_inputs draws such forces).
    return SimpleNamespace(possession_semantics=SIDE_REALIZED_FINAL_POSSESSION_SEMANTICS,
                           prelift_height_m=0.01, post_lift_clearance_m=0.005, object_table_contact_force_n=0.1,
                           post_lift_object_table_contact_cost_rate=1.0, lift_blend_full_height_m=0.1,
                           prelift_clearance_m=0.01, object_table_press_cost_rate=press_rate,
                           object_table_press_max_cost_rate=TABLE_CONTACT_MAXIMUM_COST_RATE,
                           hand_object_instant_limit_n=60.0, object_table_press_allowance_n=2.0,
                           pose_gate_release_distance_m=0.08, possession_finger_force_n=0.1,
                           table_surface_height_m=0.0)


def _tracker(n, device, fused, press_rate, calls):
    t = object.__new__(KestrelTaskState)
    t._fused_tick_kernels = fused
    # The support rule on (test_the_fused_tick_steps_equal_the_torch_steps sets layout T's arm's, off, too).
    t.support_rule = True
    t.cfg = _cfg(press_rate)
    # The effective depth's holding band and resting allowance (task_state: ladder.holding_palm_band of the layout's
    # bounds, ladder.RESTING_ALLOWANCE_M), float32.
    from manipulation.tasks.kestrel.core.kernels.warp_math import f32
    from manipulation.tasks.kestrel.task.course.ladder import (RESTING_ALLOWANCE_M,
                                                                holding_palm_band)

    t.effective_depth_constants = (*(f32(v) for v in holding_palm_band(BOUNDS)), f32(RESTING_ALLOWANCE_M))
    t._env = SimpleNamespace(physics_dt=DT, cfg=SimpleNamespace(sim=SimpleNamespace(gravity=(0.0, 0.0, -9.81))),
                             scene=SimpleNamespace(env_origins=None))
    t._asset = SimpleNamespace(data=SimpleNamespace(body_mass=SimpleNamespace(torch=None),
                                                    root_link_pose_w=SimpleNamespace(torch=None)))
    t._table_force = None
    t._object_table_force = lambda: t._table_force
    t.contact_memory = ContactMemory(n, device, DT)
    t.ladder = LadderState(n, device, 12, LAYOUT)
    t.episode_goal_index = torch.full((n,), 11, dtype=torch.long, device=device)
    t.safety = SimpleNamespace(cumulative_table_cost=torch.zeros(n, device=device))
    t.lift = SimpleNamespace()
    t.lifecycle = SimpleNamespace(update=lambda **kwargs: calls.setdefault("lifecycle", []).append(
        {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in kwargs.items()}))
    t._target_metrics = lambda: (t.target_quality, t.target_cost, t.target_eligible)
    t._sample_object_clearance = lambda: calls.setdefault("clearance", []).append(True)
    t._update_lift = lambda possession: calls.setdefault("lift", []).append((possession.clone(),))
    t._update_lift_drop = lambda sample: calls.setdefault("lift_drop", []).append(True)
    for name in STATE:
        dtype = torch.long if name.startswith("final_hold_steps_count") else torch.bool if name.startswith("post_lift_") and name.endswith("contact") else torch.float32
        setattr(t, name, torch.zeros(n, dtype=dtype, device=device))
    if fused:
        fused_tick_kernels(t)
    return t


def _special(values, generator):
    flat = values.view(-1)
    rows = torch.randint(0, flat.numel(), (5, max(1, flat.numel() // 100)), generator=generator, device=flat.device)
    for row, value in zip(rows, (math.nan, math.inf, -math.inf, -0.0, 0.0)):
        flat[row] = value
    return values


def _inputs(n, device, generator):
    rand = lambda *shape: torch.rand(*shape, generator=generator, device=device)
    flag = lambda rate: rand(n) < rate
    grid = [0, 4096, 7168, 8192, TICKS_PER_LEVEL, FINAL_STAGE_TICK]
    level = (torch.tensor(grid, dtype=torch.float64, device=device)[
        torch.randint(0, len(grid), (n,), generator=generator, device=device)] / TICKS_PER_LEVEL).float()
    level[rand(n) < 0.02] = math.nan
    level[rand(n) < 0.01] = math.inf
    mass = 0.4 * rand(n, 2)
    # Around weight + allowance, small, and 60-140 N of excess (the press cap's side at 0.05 / s per N).
    kind = rand(n)
    force = _special(torch.where(kind < 0.4, mass[:, 0] * 9.81 + 2.0 + 0.5 * (rand(n) - 0.5),
                                 torch.where(kind < 0.7, mass[:, 0] * 9.81 + 2.0 + 60.0 + 80.0 * rand(n),
                                             0.3 * rand(n))), generator)
    reference = ReferencePoseMetrics(_special(0.16 * rand(n), generator), rand(n), rand(n), rand(n), rand(n), rand(n),
                                     flag(0.5))
    values = dict(
        level=level, identity=flag(0.6), required=flag(0.3),
        possession=flag(0.6), severe=flag(0.05), excessive=flag(0.03), drop=flag(0.05), stable=flag(0.2),
        prelift=flag(0.5), table=flag(0.2), object_table=flag(0.3), airborne=flag(0.4), final_pose=flag(0.5),
        clearance=_special(0.03 * rand(n) - 0.01, generator), force=force, mass=mass, hand_quality=_special(rand(n), generator),
        position=rand(n), rotation=rand(n), completion=flag(0.5), reference=reference,
        # The contact rows (row 0, A's 8.1) and the tick's identity-witness possession (Codex round 3 item 5).
        contact_gate=flag(0.3), identity_true=flag(0.6), final_pose_alt=flag(0.6),
        way=_special(0.1 * rand(n), generator), angle=_special(rand(n), generator), valid=flag(0.95),
        # The reference hand's signed height h [m] (the tick's live and seated depths: its effective depth D*, the
        # critic's).
        height=_special(0.04 * rand(n) - 0.03, generator),
        sample=SimpleNamespace(possession=flag(0.6), thumb_touching=flag(0.5), other_finger_touching=flag(0.5),
                               relative_object_height_m=0.05 * rand(n), reference=reference),
        # The largest hand body object force (object_safety.py; the hand's load at 0.1 N, the user 11-29): at, above
        # and below the threshold (drawn last: the earlier draws keep their sequence).
        hand_peak=torch.where(flag(0.1), torch.full((n,), 0.1, device=device),
                              torch.where(flag(0.6), 0.1 + rand(n), 0.1 * rand(n))),
        **_support_inputs(n, device, generator))
    # The tick's thumb-pad pair (A0's condition; the user 11-30), drawn after everything else.
    values["pad_pair"] = flag(0.5)
    return values


def _support_inputs(n, device, generator):
    """The object's support inputs (table_support.object_supported; layout R): the environment origins, the object's
    root pose - its centre mostly inside the table footprint minus the edge band, else on or across the band's limits
    (an exact limit too) -, the object-table sensor's force matrix (N, 1, 1, 3) with F_z pressing above the contact
    threshold mostly, at it, below it or special."""
    rand = lambda *shape: torch.rand(*shape, generator=generator, device=device)
    origins = 0.5 * (rand(n, 3) - 0.5)
    low = torch.tensor([SUPPORT_X_M[0], SUPPORT_Y_M[0]], device=device)
    high = torch.tensor([SUPPORT_X_M[1], SUPPORT_Y_M[1]], device=device)
    centre = low + (high - low) * rand(n, 2)
    edge = torch.where(rand(n, 2) < 0.5, low, high) + 0.02 * (rand(n, 2) - 0.5)
    centre = torch.where((rand(n) < 0.08)[:, None], edge, centre)
    centre[rand(n) < 0.02] = low.expand(n, 2)[0]
    pose = torch.cat((origins[:, :2] + centre, rand(n, 1), torch.nn.functional.normalize(rand(n, 4), dim=-1)), -1)
    force = 0.5 * (rand(n, 1, 1, 3) - 0.5)
    kind = rand(n)
    force[:, 0, 0, 2] = torch.where(kind < 0.9, -(0.1 + 3.0 * rand(n)), torch.where(kind < 0.94, -0.1, 0.05 * rand(n)))
    _special(force[:, 0, 0, 2], generator)
    return dict(origins=origins, object_pose=pose, table_force=force.contiguous())


def _strided(value: torch.Tensor) -> torch.Tensor:
    """``value`` (n, k) as Newton lays out a body's rows: the middle body of a (n, 3, k) buffer (strides (3 k, 1))."""
    buffer = torch.full((value.shape[0], 3, value.shape[1]), math.nan, dtype=value.dtype, device=value.device)
    buffer[:, 1] = value
    return buffer[:, 1]


def _apply(t, x):
    t.episode_course_lambda = x["level"].clone()
    t._tick_reference_possession = x["identity"].clone()
    t._tick_identity_possession = x["identity_true"].clone()
    t.episode_contact_gate = x["contact_gate"].clone()
    t.episode_contact_required = x["required"].clone()
    t.safety.severe_table_collision_latched = x["severe"].clone()
    t.safety.excessive_object_contact_latched = x["excessive"].clone()
    t.safety.current_table_contacting = x["table"].clone()
    t.safety.hand_object_peak_n = x["hand_peak"].clone()
    t.current_pad_pair = x["pad_pair"].clone()
    t._env.scene.env_origins = x["origins"].clone()
    t._asset.data.root_link_pose_w.torch = _strided(x["object_pose"])
    t._table_force = x["table_force"].clone()
    t.lifecycle.drop_latched, t.lifecycle.grasp_stable_latched = x["drop"].clone(), x["stable"].clone()
    t.lifecycle.prelift_latched = x["prelift"].clone()
    t.object_table_contacting, t.airborne_ready = x["object_table"].clone(), x["airborne"].clone()
    t.prelift_airborne_ready = x["airborne"].clone()
    t.object_clearance_m, t.object_table_contact_force_n = x["clearance"].clone(), x["force"].clone()
    t._asset.data.body_mass.torch = _strided(x["mass"])
    t.hand_quality = x["hand_quality"].clone()
    t.target_position_error_m, t.target_rotation_error_rad = x["position"].clone(), x["rotation"].clone()
    t.target_node_way_max_m, t.target_node_angle_max_rad = x["way"].clone(), x["angle"].clone()
    t.target_reference_height_m = x["height"].clone()
    t.target_effective_depth_m = torch.full_like(x["height"], 7.0)
    t.target_metrics_valid = x["valid"].clone()
    t.target_quality = t.target_cost = x["position"]
    t.target_eligible = x["final_pose"]
    t.target_hand_rms_error_rad, t.target_hand_abs_error_rad = x["position"], x["position"]
    t.final_pose_eligible = x["final_pose"].clone()
    t.final_pose_eligible_alt = x["final_pose_alt"].clone()
    t.episode_completion_contact = x["completion"].clone()


# The tick values formed from a division by a Python number (tick_kernel.py writes them as a multiplication by the
# float32 reciprocal, CUDA's torch rule): the lift height quality (clearance / prelift clearance), the post-lift
# clearance cost (/ the clearance floor) and what they feed.
CPU_DIVISION_OUTPUTS = {"lift_progress_quality", "post_lift_clearance_cost", "object_table_cost_rate"}


def _assert_equal(actual, expected, label, device, ulp_names) -> None:
    """Bit-equal; on the CPU a float32 value named in CPU_DIVISION_OUTPUTS may be one ulp off (recorded)."""
    if device == "cpu" and actual.dtype == torch.float32 and not torch.equal(tick_records.bits(actual),
                                                                               tick_records.bits(expected)):
        name = label[-1]
        up = torch.nextafter(expected, torch.full_like(expected, math.inf))
        down = torch.nextafter(expected, torch.full_like(expected, -math.inf))
        same = (tick_records.bits(actual) == tick_records.bits(expected)) | (actual == up) | (actual == down) \
            | ((actual == 0.0) & (expected == 0.0))
        assert bool(same.all()), (label, "beyond one ulp")
        ulp_names.add(name)
        return
    tick_records.assert_bits_equal(actual, expected, label)


def _canonical_max(value: torch.Tensor) -> torch.Tensor:
    """The interval maxima with one NaN and one zero: LadderState.accumulate's torch.maximum picks the NaN payload and
    the zero's sign by its own rule (the CPU's vectorized maximum returns 0xffffffff for a NaN and the second operand of
    -0 / +0; the kernel keeps the input NaN and the first zero) - neither changes a comparison of the event, every other
    bit must agree."""
    return torch.where(torch.isnan(value), torch.full_like(value, math.nan), value + 0.0)


def _state(t):
    out = {name: getattr(t, name) for name in STATE}
    # D*'s NaN (a non-finite clearance or height): the payload is the torch constant's or Warp's (no comparison reads
    # it).
    out["target_effective_depth_m"] = _canonical_max(out["target_effective_depth_m"])
    for owner in ("contact_memory",):
        out.update({f"{owner}.{k}": v for k, v in vars(getattr(t, owner)).items() if isinstance(v, torch.Tensor)})
    out["safety.cumulative_table_cost"] = t.safety.cumulative_table_cost
    out.update({f"ladder.{name}": getattr(t.ladder, name) for name in ("interval_max", "interval_clear",
                                                                        "interval_loaded", "interval_loaded_any",
                                                                        "interval_supported", "interval_contact",
                                                                        "interval_pads", "interval_above")})
    return out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("press_rate, support_rule", [(0.0, True), (0.05, True), (0.05, False)])
@pytest.mark.parametrize("seed", [0, 1])
def test_the_fused_tick_steps_equal_the_torch_steps(seed, press_rate, support_rule, device, device_kernels):
    """``support_rule`` False: an arm without layout R's support rule (best_progress.ARMS, arm B) - the object reads
    supported at every tick on both paths."""
    n = 4099
    generator = torch.Generator(device=device).manual_seed(seed)
    calls = ({}, {})
    ulp_names = set()
    reference, fused = (_tracker(n, device, flag, press_rate, record) for flag, record in zip((False, True), calls))
    for t in (reference, fused):
        t.support_rule = support_rule
    start = _special(torch.rand(n, generator=generator, device=device), generator)
    for t in (reference, fused):
        t.safety.cumulative_table_cost = start.clone()
    capped = torch.zeros(n, dtype=torch.bool, device=device)
    for tick in range(40):
        x = _inputs(n, device, generator)
        # The press charge at its cap: a live tick with more than 60 N above weight + allowance.
        pressed = torch.nan_to_num(x["force"], nan=60.0, posinf=60.0, neginf=0.0) - x["mass"][:, 0] * 9.81 - 2.0
        capped |= ~(x["drop"] | x["severe"] | x["excessive"]) & (pressed > 60.0)
        if tick in (13, 29):
            ids = torch.arange(tick % 4, n, 3, device=device)
            for t in (reference, fused):
                t.contact_memory.reset(ids)
        if tick in (7, 21, 33):
            # A control boundary (ladder_kernel.py / LadderState.record) opens the next interval.
            for t in (reference, fused):
                t.ladder.interval_max.fill_(-math.inf)
                t.ladder.interval_clear.fill_(True)
                t.ladder.interval_loaded.fill_(True)
                t.ladder.interval_loaded_any.fill_(False)
                t.ladder.interval_supported.fill_(True)
                t.ladder.interval_contact.fill_(True)
                t.ladder.interval_pads.fill_(True)
                t.ladder.interval_above.fill_(True)
        for t in (reference, fused):
            _apply(t, x)
            t._tick_after_contact(x["sample"])
        assert reference._fixed_tick_kernels is None and fused._fixed_tick_kernels is not None
        # The fused tracker took the launches, not the torch fallback.
        assert fused._fixed_tick_kernels.applies(x["identity"], x["sample"].possession, x["reference"].position_error_m)
        assert not fused._asset.data.root_link_pose_w.torch.is_contiguous()
        a, b = _state(reference), _state(fused)
        for name in a:
            if name == "ladder.interval_max":
                a[name], b[name] = _canonical_max(a[name]), _canonical_max(b[name])
            _assert_equal(b[name], a[name], (tick, name), device, ulp_names)
    # The memory ran at every row, the interval kept and broke its S2 bits and its maxima went NaN through a pad error
    # while staying clear.
    assert bool((reference.contact_memory.s2_run > 1).any())
    ladder = reference.ladder
    assert bool(ladder.interval_loaded_any.any()) and bool((~ladder.interval_contact).any())
    assert bool((~ladder.interval_loaded).any()) and bool(ladder.interval_loaded_any.any())
    assert bool(ladder.interval_pads.any()) and bool((~ladder.interval_pads).any())
    if support_rule:
        assert bool(ladder.interval_supported.any()) and bool((~ladder.interval_supported).any())
    else:
        assert bool(ladder.interval_supported.all())
    # The drop test (whatever the support rule) both ways.
    assert bool(ladder.interval_above.any()) and bool((~ladder.interval_above).any())
    assert bool((torch.isnan(ladder.interval_max[:, 2]) & ladder.interval_clear).any())
    assert bool(capped.any())
    # The values the steps hand on: the lifecycle's inputs, the lift's possession, the gates.
    assert len(calls[0]["lifecycle"]) == len(calls[1]["lifecycle"]) == 40
    for tick, (expected, actual) in enumerate(zip(calls[0]["lifecycle"], calls[1]["lifecycle"])):
        assert expected.keys() == actual.keys()
        for name in expected:
            if isinstance(expected[name], torch.Tensor):
                _assert_equal(actual[name], expected[name], (tick, "lifecycle", name), device, ulp_names)
    # On the CPU only the outputs of a division by a Python number may differ, by one ulp (CUDA's torch multiplies by
    # the float32 reciprocal as the kernel does, the CPU's divides); everything else - the memory, the
    # interval - bit for bit.
    assert ulp_names <= CPU_DIVISION_OUTPUTS, ulp_names
    for name in ("lift",):
        for tick, (expected, actual) in enumerate(zip(calls[0][name], calls[1][name])):
            for index, (a, b) in enumerate(zip(expected, actual)):
                if isinstance(a, torch.Tensor):
                    tick_records.assert_bits_equal(b, a, (tick, name, index))
                else:
                    assert a == b
    assert len(calls[0]["clearance"]) == len(calls[1]["clearance"]) == 40


@pytest.mark.parametrize("device", DEVICES)
def test_other_layouts_take_the_torch_steps(device, device_kernels):
    n = 64
    calls = {}
    t = _tracker(n, device, True, 0.0, calls)
    x = _inputs(n, device, torch.Generator(device=device).manual_seed(3))
    _apply(t, x)
    t.safety.cumulative_table_cost = torch.zeros(n, device=device)
    kernels = t._tick_kernels()
    args = (x["identity"], x["sample"].possession, x["reference"].position_error_m)
    assert kernels.applies(*args)
    t.ladder.interval_max = t.ladder.interval_max.double()
    assert not kernels.applies(*args)


@pytest.mark.parametrize("fused", (False, True))
def test_the_memory_runs_at_every_row(fused, device_kernels):
    """The contact memory's S2 run counts from row 0 on (the per-row follower left with the potentials, 11-27)."""
    n, device = 4, "cpu"
    generator = torch.Generator(device=device).manual_seed(5)
    t = _tracker(n, device, fused, 0.0, {})
    x = _inputs(n, device, generator)
    for name in ("severe", "excessive", "drop"):
        x[name].fill_(False)
    x["level"].fill_(0.0)
    x["required"].fill_(False)
    held = torch.tensor([True, True, False, False])
    x["sample"].possession = held
    steps = round(0.2 / DT)
    for _ in range(steps):
        _apply(t, x)
        t._tick_after_contact(x["sample"])
    assert t.contact_memory.s2_run.tolist() == [steps, steps, 0, 0]


def test_a_pad_nan_leaves_the_interval_clear_and_its_maxima_nan(device_kernels):
    """Appendix R2 (2): the interval's validity is the target metrics' and the overloads only; a NaN error makes its
    column's maximum NaN (a row that judges it fails, one that does not is unaffected) - the torch steps and the fused
    tick alike; the reference-S2 bit is the tick's identity-witness possession, the load bits the largest hand body
    object force at the possession threshold (the user 11-29)."""
    n, device = 3, "cpu"
    generator = torch.Generator(device=device).manual_seed(11)
    for fused in (False, True):
        t = _tracker(n, device, fused, 0.0, {})
        x = _inputs(n, device, generator)
        for name in ("severe", "excessive", "drop", "table"):
            x[name].fill_(False)
        x["valid"].fill_(True)
        x["identity_true"] = torch.tensor([True, False, True])
        x["way"] = torch.tensor([math.nan, 0.01, 0.02])
        x["angle"] = torch.tensor([0.1, math.nan, 0.3])
        # The reference hand's height h (a NaN in env 1: its D* NaN, the interval's D* column too).
        x["clearance"] = torch.tensor([0.0, 0.0, 0.0])
        x["height"] = torch.tensor([0.01, math.nan, -0.004])
        x["hand_peak"] = torch.tensor([0.1, 0.0999, 25.0])
        x["pad_pair"] = torch.tensor([True, False, True])
        _apply(t, x)
        t._tick_after_contact(x["sample"])
        ladder = t.ladder
        assert ladder.interval_clear.tolist() == [True, True, True]
        assert torch.isnan(ladder.interval_max[0, 2]) and torch.isnan(ladder.interval_max[1, 3])
        assert torch.isnan(ladder.interval_max[1, 4]) and ladder.interval_max[0, 4].item() == 0.0
        assert ladder.interval_max[2].tolist()[2:5] == pytest.approx([0.02, 0.3, 0.004])
        assert torch.isnan(t.target_effective_depth_m[1])
        assert ladder.interval_contact.tolist() == [True, False, True]
        assert ladder.interval_loaded.tolist() == ladder.interval_loaded_any.tolist() == [True, False, True]
        assert ladder.interval_pads.tolist() == [True, False, True]
        # A later finite error keeps the NaN; a later tick without S2 breaks interval_contact, one without the load
        # interval_loaded (any stays).
        x["way"] = torch.tensor([0.0, 0.0, 0.5])
        x["identity_true"] = torch.tensor([False, False, True])
        x["hand_peak"] = torch.tensor([0.0, 3.0, 25.0])
        x["pad_pair"] = torch.tensor([False, True, True])
        _apply(t, x)
        t._tick_after_contact(x["sample"])
        assert torch.isnan(ladder.interval_max[0, 2]) and ladder.interval_max[2, 2].item() == pytest.approx(0.5)
        assert ladder.interval_contact.tolist() == [False, False, True]
        assert ladder.interval_loaded.tolist() == [False, False, True]
        assert ladder.interval_loaded_any.tolist() == [True, True, True]
        assert ladder.interval_pads.tolist() == [False, False, True]

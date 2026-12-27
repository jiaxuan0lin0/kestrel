"""The final stage split into bands 11 and 12 (SPEC_final_split, 11-23; user: "最终阶段拆成两步，先在任意高度用最终抓姿保持住，再要求
H ±1 cm"; the ladder's bands since 11-25): the per-tick qualification's edges (the user 12-11; torch steps and the fused
kernel bit for bit; row 12's band on the object's height around its target, PLAN_D addendum B; the object ring's
10.000 / 10.001 mm and its invalidation), bands 11 and 12's binding (band 10's limits, the from-band-8 hand shaping)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.task.course.ladder import (
    FINAL_STAGE_TICK, FINAL_STRICT_TICK, TICKS_PER_LEVEL)
from manipulation.tasks.kestrel.task.course.lift import LiftState
from manipulation.tasks.kestrel.task.course.ladder import ladder_layout
from manipulation.tasks.kestrel.task.state.centroid_height import CentroidHeight
from manipulation.tasks.kestrel.task.state.task_state import (KestrelTaskState,
                                                               KestrelTaskStateCfg,
                                                               course_tolerance_bounds)
from tests.kestrel.task import tick_records
from tests.kestrel.task.ladder_helpers import bind_level, lift_band

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="The fused kernels run on CUDA.")
BODIES, PALM, LINK8 = 5, 3, 1
LEVEL_11, LEVEL_12 = FINAL_STAGE_TICK / TICKS_PER_LEVEL, FINAL_STRICT_TICK / TICKS_PER_LEVEL
GRASP, RISE = 0.20, 0.05                        # link8's z_grasp and dH
TARGET = 0.85                                   # the object's height target [m] (world z)
# The qualification scenarios, one environment each (_scenario): the object steady at its target from tick 0 (the
# ring full from tick 48), the grasp held from tick 4; the control intervals ending at ticks 51, 55, ..., 75 (7) qualify
# unless the scenario breaks them.
SCENARIOS = ("steady", "s2_break", "table_touch", "object_rests", "moves_10mm", "moves_10p001mm", "object_nan",
             "height_miss", "strict_steady", "strict_grasp_miss", "safety")
STRICT = ("height_miss", "strict_steady", "strict_grasp_miss")
TICKS = 76
BREAK = 60                                      # the tick a scenario breaks (the interval 60 .. 63)


def _scenario_tracker(device, fused):
    """A task state with only what _update_lift reads, every lift buffer zero, the lift started (B10 confirmed), at row 11
    (the strict scenarios at row 12)."""
    n = len(SCENARIOS)
    t = object.__new__(KestrelTaskState)
    t._fused_tick_kernels = fused
    lift = LiftState(n, device, 1.0 / 240.0, hold_steps=48, carry_ticks=12, control_ticks=4)
    strict = torch.tensor([name in STRICT for name in SCENARIOS], device=device)
    lift_band(lift, slice(None), torch.ones(n, dtype=torch.bool, device=device), strict)
    lift.step_rise.fill_(RISE)
    lift.grasp_height.fill_(GRASP)
    lift.height_target.fill_(TARGET)
    # Row 12's band 1.5 cm: the object 1.6 cm off its target misses it (row 11's 5 cm would not).
    lift.height_target[SCENARIOS.index("height_miss")] = TARGET - 0.016
    lift.reference_quat[:, 3] = 1.0
    t.lift = lift
    t.lifecycle = SimpleNamespace()
    t.safety = SimpleNamespace()
    t._grasp_palm_body_id, t._end_effector_body_id = PALM, LINK8
    t._robot = SimpleNamespace(data=SimpleNamespace(body_link_pose_w=SimpleNamespace(torch=None),
                                                    root_link_pose_w=SimpleNamespace(torch=None)))
    t._asset = SimpleNamespace(data=SimpleNamespace(body_mass=SimpleNamespace(torch=None),
                                                    root_link_pose_w=SimpleNamespace(torch=None)))
    t._env = SimpleNamespace(scene=SimpleNamespace(env_origins=None),
                             cfg=SimpleNamespace(sim=SimpleNamespace(gravity=(0.0, 0.0, -9.81))))
    # The lift windows' rows (layout R): row 11 (its 5 cm / airborne palm band) or the strict row 12; the window grasp's
    # errors zero (inside every band: the grasp follows final_pose).
    bounds = course_tolerance_bounds(KestrelTaskStateCfg())
    layout = ladder_layout("T", bounds)
    t._course_tolerance_bounds, t._ladder_table, t.ladder = bounds, layout.table(device), SimpleNamespace(K=layout.K)
    t.episode_course_level = torch.where(strict, layout.K, layout.lift_row)
    for name in ("target_position_error_m", "target_rotation_error_rad", "target_node_way_max_m",
                 "target_node_angle_max_rad"):
        setattr(t, name, torch.zeros(n, device=device))
    # The object's surface centroid is its recorded origin.
    t._fixed_centroid_height = CentroidHeight(torch.zeros(n, dtype=torch.int32, device=device), torch.zeros(1, 3, device=device))
    return t


def _scenario_inputs(device, tick):
    """One tick of every scenario: the canonical final grasp held off the table from tick 4 on, the object at its
    target and still from tick 0; each scenario breaks one condition at BREAK (moves_*: from BREAK on, by 10.000 /
    10.001 mm)."""
    n = len(SCENARIOS)
    index = {name: k for k, name in enumerate(SCENARIOS)}
    on = torch.full((n,), tick >= 4, device=device)
    final_pose = on.clone()
    possession, object_table, table, severe = on.clone(), ~on, torch.zeros_like(on), torch.zeros_like(on)
    if tick == BREAK:
        possession[index["s2_break"]] = False           # no S2: no condition since 12-02, it qualifies
        table[index["table_touch"]] = True              # the hand side on the table: the interval fails
        object_table[index["object_rests"]] = True      # the object's other end on it: table support (11-28)
        final_pose[index["strict_grasp_miss"]] = False  # one tick outside row 12's final bands
        severe[index["safety"]] = True                  # not running
    pose = torch.zeros(n, BODIES, 7, device=device)
    pose[..., 6] = 1.0
    pose[:, PALM, :3] = torch.tensor([0.30, 0.0, GRASP + RISE + 0.10], device=device)
    pose[:, LINK8, 2] = GRASP + RISE                    # link8 dH above its grasp height (the base at z = 0)
    object_pose = torch.zeros(n, 7, device=device)
    object_pose[:, 6] = 1.0
    object_pose[:, 2] = TARGET                          # the object exactly at its target
    if tick >= BREAK:
        # The object root 10.000 mm (exactly the hold radius: it qualifies) or 10.001 mm from the ring's oldest.
        object_pose[index["moves_10mm"], 0] = 0.010
        object_pose[index["moves_10p001mm"], 0] = 0.010001
    if tick == BREAK:
        object_pose[index["object_nan"], 0] = float("nan")  # a non-finite root: the ring invalid for 49 ticks
    flags = torch.ones(n, dtype=torch.bool, device=device)
    no = torch.zeros(n, dtype=torch.bool, device=device)
    return dict(
        drop=no.clone(), severe=severe, excessive=no.clone(), stable=no.clone(), terminal=no.clone(),
        target_eligible=no.clone(), hold_count=torch.zeros(n, dtype=torch.long, device=device),
        threshold=torch.full((n,), 48, dtype=torch.long, device=device), table=table, reference=flags.clone(),
        completion=flags.clone(), possession=possession, object_table=object_table, final_pose=final_pose,
        reference_valid=flags.clone(), force=torch.full((n,), 0.5, device=device),
        pose=pose, origins=torch.zeros(n, 3, device=device),
        base=torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]] * n, device=device),
        mass=torch.full((n, 2), 0.2, device=device), object_pose=object_pose, boundary=tick % 4 == 3,
        hand_force=torch.full((n,), 2.0, device=device))


def _apply(t, x):
    lc, sf = t.lifecycle, t.safety
    lc.drop_latched, lc.grasp_stable_latched = x["drop"], x["stable"]
    lc.terminal_pose_eligible, lc.target_pose_eligible = x["terminal"], x["target_eligible"]
    lc.success_hold_steps_count, lc.success_hold_steps_by_env = x["hold_count"], x["threshold"]
    lc.success_hold_threshold = lc.success_hold_steps_by_env
    sf.severe_table_collision_latched, sf.excessive_object_contact_latched = x["severe"], x["excessive"]
    sf.current_table_contacting = x["table"]
    sf.hand_object_peak_n = x["hand_force"]
    t.arm_contacts = SimpleNamespace(object_total=torch.zeros_like(x["hand_force"]))
    t._tick_reference_possession = x["reference"]
    t.episode_completion_contact, t.object_table_contacting = x["completion"], x["object_table"]
    t.final_pose_eligible, t._reference_valid = x["final_pose"], x["reference_valid"]
    t.target_metrics_valid = x["final_pose"] & x["reference_valid"]
    t.object_table_contact_force_n = x["force"]
    t._robot.data.body_link_pose_w.torch = x["pose"]
    t._robot.data.root_link_pose_w.torch = x["base"]
    t._asset.data.body_mass.torch = x["mass"]
    t._asset.data.root_link_pose_w.torch = x["object_pose"]
    t._env.scene.env_origins = x["origins"]
    t._endpoint_sample = x["boundary"]


@cuda
def test_the_qualifications_edges_in_the_torch_steps_and_the_fused_kernel():
    """The qualifying control intervals of every scenario, judged identically by both paths (SPEC_final_split 7 on the
    12-11 qualification): one tick without S2 (no condition since 12-02) or with the object resting on the table (table
    support since 11-28) breaks nothing; one tick with the hand side on the table, outside row 12's final bands or not
    running fails its interval; the object root's horizontal moves change nothing (no steadiness since the user's 12-11
    night); row 12 needs 1.5 cm."""
    device = "cuda"
    reference, fused = _scenario_tracker(device, False), _scenario_tracker(device, True)
    intervals = torch.zeros(len(SCENARIOS), dtype=torch.long, device=device)
    for tick in range(TICKS):
        x = _scenario_inputs(device, tick)
        for t in (reference, fused):
            _apply(t, {key: value.clone() if isinstance(value, torch.Tensor) else value for key, value in x.items()})
            t._update_lift(x["possession"].clone())
        assert reference._fixed_lift_tick_kernel is None and fused._fixed_lift_tick_kernel is not None
        for name, value in vars(reference.lift).items():
            if isinstance(value, torch.Tensor):
                tick_records.assert_bits_equal(getattr(fused.lift, name), value, (tick, name))
        if tick % 4 == 3:                               # a control boundary: the ladder reads interval_hold
            intervals += reference.lift.interval_hold.long()
    verdict = dict(zip(SCENARIOS, intervals.tolist()))
    # The run from tick 4 (the grasp held): its 18 intervals count from the first; a moving or non-finite root (x)
    # changes nothing since the user removed the steadiness (12-11 night).
    assert verdict == {"steady": 18, "s2_break": 18, "table_touch": 17, "object_rests": 18, "moves_10mm": 18,
                       "moves_10p001mm": 18, "object_nan": 18, "height_miss": 0, "strict_steady": 18,
                       "strict_grasp_miss": 17, "safety": 17}


def test_the_qualification_starts_at_the_tick_after_the_boundary_that_confirmed_b10():
    """SPEC_final_split 1 with the 12-02 lift (no C) and the 12-11 qualification: B10 confirmed at a boundary (the grasp
    already held off the table, the object steady) binds row 11 - the qualification counts from the next
    tick, so the next boundary's interval qualifies (row 11's first count) and every one after it."""
    state = LiftState(1, "cpu", 1 / 240, hold_steps=48, carry_ticks=12, control_ticks=4)
    lift_band(state, slice(None), torch.tensor([False]), torch.tensor([False]))
    state.step_rise[:] = RISE
    state.grasp_height[:] = GRASP
    b = lambda value: torch.tensor([value])  # noqa: E731
    f = lambda value: torch.tensor([value], dtype=torch.float32)  # noqa: E731

    def control_step():
        for k in range(4):
            state.update(final_grasp_held=b(True), window_grasp_held=b(True),
                         window_height_band=f(0.05), hand_off_table=b(True), possession=b(True),
                         running=b(True), base_height=f(GRASP + 0.02), object_height=f(0.02),
                         base_quat=torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
                         object_table_contact=b(False),
                         table_force_n=f(0.0), weight_n=f(1.0), hand_object_force_n=f(1.0),
                         arm_object_force_n=f(0.0))

    for _ in range(13):
        control_step()                              # held in the air at B10 (below the lift rows): nothing qualifies
        assert state.hold_ticks.item() == 0 and not state.interval_hold.item()
    # The boundary that confirms B10: row 11 bound, the lift started.
    state.active[:] = True
    state.start_lift(b(True), f(0.02), torch.tensor([[0.0, 0.0, 0.0, 1.0]]))
    for count in range(1, 4):
        control_step()
        assert state.hold_ticks.item() == 4 * count and state.interval_hold.item()


def test_the_tracker_binding_of_rows_10_to_12():
    from tests.kestrel.task.test_contract import tracker

    t = tracker(3)
    bind_level(t, slice(None), torch.tensor([1.0, LEVEL_11, LEVEL_12]))
    assert t.lift.active.tolist() == [False, True, True] and t.lift.strict.tolist() == [False, False, True]
    # Layout T's rows "B10", "11", "12" (k 22, 23, 28); the lift and strict rows read the final hold's (the final)
    # bands - the pads' angle band 25 deg - and the finger part (the shape flag).
    assert t.episode_course_level.tolist() == [22, 23, 28]
    assert t.episode_shape.tolist() == [True] * 3
    for band in (t.episode_position_tolerance_m, t.episode_rotation_tolerance_rad, t.episode_node_position_tolerance_m,
                 t.episode_node_rotation_tolerance_rad):
        assert band[1].item() == band[2].item() == band[0].item()
    assert torch.rad2deg(t.episode_node_rotation_tolerance_rad.double()).tolist() == pytest.approx([25.0] * 3)

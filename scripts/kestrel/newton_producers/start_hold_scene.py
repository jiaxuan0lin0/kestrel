"""Batched hold scene of the near-start filter, kit-less Newton (the minimal scene until P2's real reset lands).

One world = the FR3 + H22 hi-fi hand composition (P1's Newton asset ``assets/robots/fr3_h22/fr3_h22_hifi_newton.usda``,
the FR3 base at FR3_BASE_POSITION_M, the hand's 22 Newton PD actuators = the MIT law with the firmware's total-torque
clamp), the arm cell's box table (top z = 0, ARM_TABLE_X/Y_BOUNDS_M) and one free object body whose collider set is a
Newton body variant: every object of the run is stored once, each world selects its own by a tensor write. The model is
built once per worker; a batch writes in place, per world: the variant, the object mass and inertia (inertia per unit
mass x mass, the centre of mass the authored one), the friction factor on every shape of the world, the start state
(arm and hand joints, object pose, zero velocities), the FR3 PD targets (= the written arm joints), the hand targets (=
the written hand joints) and the hand feed-forward torque, then holds ``hold_ticks`` physics ticks with gravity:

* the physics step (hand actuators, the arm's RNEA gravity compensation as joint effort on the 7 FR3 DOFs - the
  training's law, ``eval_inverse_dynamics_passive``, the hand not compensated -, Newton collision, the MuJoCo step) is
  one CUDA graph (AGENTS.md, Newton step only); ``eager`` runs it without capture (fixed solver iterations);
* per tick, eagerly, the training's own contact sensing and safety (core/sensing/contact_sensing.py: its shape-to-row
  mapping - 23 hard hand bodies, the five fingertip pads as their own rows apart from the distal shells, the
  arm/bracket rows -, the normal force summed per row and partner as vectors, one magnitude per row; the stage's
  KestrelContactSafety built by KestrelTaskState._make_safety from the training's task-state
  configuration, fed the FR3 task's columns): the EMA of the total hand + arm/bracket force on the table, and on the
  object, alpha 0.1, latched at 100 N; then one kernel marks a world whose contact rows carry a non-finite solver force
  invalid, and one kernel per world reads the safety's latches, the out-of-bounds rule (object centre below
  MINIMUM_CENTER_Z_M or outside the expanded table box), the first failure term per control step, the force statistics
  of near_hold_check's TickRecorder over the safety's columns, the end-window speeds and the validity (finite row and
  object-table forces, a finite object state with a unit quaternion, no step overflow);
* after the window one kernel freezes the motion (shift, rotation, end speeds).

The judge is the PhysX tool's (manipulation/tasks/kestrel/task/tools/near_hold_check.py):
HOLD_S, END_WINDOW_S, SUSTAIN_TICKS, FAILURE_TERMS, the control step = DECIMATION physics ticks. One host transfer per
batch (the results). Contact physics: P1's ``manipulation.physics.newton`` (solver settings, contact materials, the
pair-friction solver; the friction randomization is its per-world class factors). A variant selection copies the
variant's shape rows, so the object rows get P1's contact materials again after every selection.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import warp as wp

import newton

sys.path.insert(0, str(Path(__file__).resolve().parent))
import producer_scene as ps  # noqa: E402

from manipulation.physics.newton.contact_materials import (  # noqa: E402
    ContactMaterialCfg,
    ShapePatterns,
    apply_rigid_material,
)
from manipulation.physics.newton.pair_friction import PairFrictionCfg, PairFrictionSolverMuJoCo  # noqa: E402
from manipulation.physics.newton.solver_cfg import (  # noqa: E402
    PHYSICS_DT,
    collision_pipeline_kwargs,
    mjwarp_solver_kwargs,
)

from manipulation.robots.fr3_h22_cfg import FR3_BASE_POSITION_M  # noqa: E402
from manipulation.robots.fr3_h22_geometry import (  # noqa: E402
    BRACKET_BODY_NAME,
    FR3_ARMATURE_KG_M2,
    FR3_DAMPING_NM_S_RAD,
    FR3_EFFORT_LIMITS_NM,
    FR3_FRICTION_NM,
    FR3_JOINT_NAMES,
    FR3_STIFFNESS_NM_RAD,
)
from manipulation.h22_hand import H22_JOINT_NAMES  # noqa: E402
from manipulation.h22_joint_limits import h22_joint_limits_rad  # noqa: E402
from manipulation.tasks.kestrel.core.scene.scene_cfg import (  # noqa: E402
    ARM_CONTACT_BODY_NAMES,
    ARM_TABLE_THICKNESS_M,
    ARM_TABLE_X_BOUNDS_M,
    ARM_TABLE_Y_BOUNDS_M,
)
from manipulation.tasks.kestrel.task.safety.out_of_bounds import (  # noqa: E402
    MINIMUM_CENTER_Z_M,
    OUT_OF_BOUNDS_X_M,
    OUT_OF_BOUNDS_Y_M,
)
from manipulation.tasks.kestrel.task.tools.near_hold_check import (  # noqa: E402
    END_WINDOW_S,
    HOLD_S,
    SUSTAIN_TICKS,
)

ROBOT_USD = ps.REPO / "assets" / "robots" / "fr3_h22" / "fr3_h22_hifi_newton.usda"
DT = PHYSICS_DT
# The policy's control step in physics ticks (env.yaml decimation 4 at dt 1/240: 60 Hz).
DECIMATION = 4
HOLD_STEPS = round(HOLD_S / (DECIMATION * DT))
HOLD_TICKS = HOLD_STEPS * DECIMATION
END_STEPS = max(1, round(END_WINDOW_S / (DECIMATION * DT)))
# The per-world statistics (TickRecorder's, those the verdict, force_rule_1126, closeness and the summary read; the
# hand/object backstop's EMA added), all over the training's contact rows (the safety's columns: the 28 hand rows - 23
# hard bodies and the five fingertip pads apart from their distal shells - then the arm/bracket rows; object side: the
# hand rows), then where the review flags' events sit (row index into HoldScene.row_names and physics tick
# 0..hold_ticks-1, -1 none): the table side's per-tick row peak (hand and arm/bracket rows) and the object side's (hand
# rows) at their largest instant value and where their sustained level (the SUSTAIN_TICKS-tick minimum of the per-tick
# peak) last rose, the peak's row at that tick.
STATS = ("hand_table_body_max", "arm_table_body_max", "table_sum_max", "hand_table_sum_max", "hand_object_body_max",
         "hand_object_sum_max", "table_sustained_max", "object_sustained_max", "object_table_minus_weight_max",
         "object_table_minus_weight_min", "object_table_minus_weight_last", "hand_object_sum_last",
         "table_force_ema_max", "object_force_ema_max", "object_weight_n", "object_table_end_max",
         "table_peak_row", "table_peak_tick", "object_peak_row", "object_peak_tick", "table_sustained_row",
         "table_sustained_tick", "object_sustained_row", "object_sustained_tick")
_S = {name: k for k, name in enumerate(STATS)}
GRAVITY = 9.81
# A held object's quaternion must stay a unit quaternion within this (the step renormalizes it).
QUATERNION_NORM_TOLERANCE = 1.0e-3
# The OOB rule: min z, x0, x1, y0, y1.
LIMITS = (MINIMUM_CENTER_Z_M, OUT_OF_BOUNDS_X_M[0], OUT_OF_BOUNDS_X_M[1], OUT_OF_BOUNDS_Y_M[0], OUT_OF_BOUNDS_Y_M[1])


def training_task_state_cfg():
    """The training's task-state configuration (the Kestrel env config's: its contact rows, safety limits and
    EMAs), the source of the scene's contact sensing and safety."""
    from manipulation.tasks.kestrel.task.env_cfg import KestrelEnvCfg

    return KestrelEnvCfg.__dataclass_fields__["actions"].default_factory().task_state


# ------------------------------------------------------------------------------------------------------------ kernels


@wp.kernel
def add_arm_gravity_kernel(gravity: wp.array(dtype=wp.float32), dofs: wp.array(dtype=wp.int32),
                           joint_f: wp.array(dtype=wp.float32)):
    i = wp.tid()
    d = dofs[i]
    joint_f[d] = joint_f[d] + gravity[d]


@wp.func
def _finite(x: float) -> bool:
    return not (wp.isnan(x) or wp.isinf(x))


@wp.kernel
def nonfinite_contact_kernel(
    count: wp.array(dtype=wp.int32),
    shape0: wp.array(dtype=wp.int32),
    shape1: wp.array(dtype=wp.int32),
    force: wp.array(dtype=wp.spatial_vector),
    shape_world: wp.array(dtype=wp.int32),
    invalid: wp.array(dtype=wp.int32),
):
    """A contact row with a non-finite solver force makes its world's hold invalid (the training's sensing drops such a
    row from the sums and only counts it)."""
    i = wp.tid()
    if i >= count[0]:
        return
    a = shape0[i]
    b = shape1[i]
    if a < 0 or b < 0:
        return
    f = wp.spatial_top(force[i])
    if _finite(f[0]) and _finite(f[1]) and _finite(f[2]):
        return
    w = shape_world[a]
    if w < 0:
        w = shape_world[b]
    if w >= 0:
        invalid[w] = 1


@wp.kernel
def judge_tick_kernel(
    tick: int,
    hold_ticks: int,
    decimation: int,
    end_steps: int,
    hand_rows: int,
    table_rows: wp.array2d(dtype=wp.float32),
    object_rows: wp.array2d(dtype=wp.float32),
    object_table: wp.array(dtype=wp.float32),
    table_latch: wp.array(dtype=wp.bool),
    object_latch: wp.array(dtype=wp.bool),
    table_ema: wp.array(dtype=wp.float32),
    object_ema: wp.array(dtype=wp.float32),
    object_body: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_com: wp.array(dtype=wp.vec3),
    weight: wp.array(dtype=wp.float32),
    limits: wp.array(dtype=wp.float32),
    overflow: wp.array(dtype=wp.int32),
    oob: wp.array(dtype=wp.int32),
    alive: wp.array(dtype=wp.int32),
    cause: wp.array(dtype=wp.int32),
    step: wp.array(dtype=wp.int32),
    invalid: wp.array(dtype=wp.int32),
    stats: wp.array2d(dtype=wp.float32),
    ring: wp.array3d(dtype=wp.float32),
    speed: wp.array2d(dtype=wp.float32),
):
    """One physics tick of one world (near_hold_check's judge) after the training's sensing and safety updated: the
    safety's latches (table: the total table force's EMA; object: the total hand + arm/bracket object force's EMA), the
    out-of-bounds latch, the window's statistics (TickRecorder over the safety's columns), and at a control step's end
    the first failure term and the end-window speed samples. A non-finite row force, object-table force or object
    state, a non-unit quaternion or a step overflow makes the hold invalid."""
    w = wp.tid()
    rows = table_rows.shape[1]
    hand_table_max = float(0.0)
    arm_table_max = float(0.0)
    table_sum = float(0.0)
    hand_table_sum = float(0.0)
    hand_object_max = float(0.0)
    hand_object_sum = float(0.0)
    bad = int(0)
    # The rows of this tick's table-side peak (hand and arm/bracket rows) and object-side peak (hand rows).
    table_peak = float(0.0)
    table_arg = int(-1)
    object_arg = int(-1)
    for k in range(rows):
        ft = table_rows[w, k]
        if not _finite(ft):
            bad = 1
            ft = 1.0e9  # TickRecorder's reading of a non-finite force
        table_sum += ft
        if ft > table_peak:
            table_peak = ft
            table_arg = k
        if k < hand_rows:
            hand_table_max = wp.max(hand_table_max, ft)
            hand_table_sum += ft
        else:
            arm_table_max = wp.max(arm_table_max, ft)
    for k in range(hand_rows):
        fo = object_rows[w, k]
        if not _finite(fo):
            bad = 1
            fo = 1.0e9
        if fo > hand_object_max:
            hand_object_max = fo
            object_arg = k
        hand_object_sum += fo
    support = object_table[w]
    if not _finite(support):
        bad = 1
    body = object_body[w]
    X = body_q[body]
    p = wp.transform_get_translation(X)
    # The centre below the top: every tick (the training's tick history); outside the table box: at control steps.
    if p[2] < limits[0]:
        oob[w] = 1
    rq = wp.transform_get_rotation(X)
    tw = body_qd[body]
    norm = wp.sqrt(rq[0] * rq[0] + rq[1] * rq[1] + rq[2] * rq[2] + rq[3] * rq[3])
    finite_state = _finite(p[0] + p[1] + p[2]) and _finite(norm) and wp.abs(norm - 1.0) <= QUATERNION_NORM_TOLERANCE
    finite_state = finite_state and _finite(wp.length(wp.spatial_top(tw)) + wp.length(wp.spatial_bottom(tw)))
    flow = overflow[w]
    if overflow.shape[0] > weight.shape[0]:
        flow = flow | overflow[weight.shape[0]]
    if bad != 0 or (not finite_state) or flow != 0:
        invalid[w] = 1
    if alive[w] == 0:
        return
    if invalid[w] != 0:
        alive[w] = 0
        return
    # The window's statistics (TickRecorder), including this tick.
    excess = support - weight[w]
    # Where the review flags' instant events sit: the largest per-tick peak so far, per side.
    if table_peak > wp.max(stats[w, 0], stats[w, 1]):
        stats[w, 16] = float(table_arg)
        stats[w, 17] = float(tick)
    if hand_object_max > stats[w, 4]:
        stats[w, 18] = float(object_arg)
        stats[w, 19] = float(tick)
    stats[w, 0] = wp.max(stats[w, 0], hand_table_max)
    stats[w, 1] = wp.max(stats[w, 1], arm_table_max)
    stats[w, 2] = wp.max(stats[w, 2], table_sum)
    stats[w, 3] = wp.max(stats[w, 3], hand_table_sum)
    stats[w, 4] = wp.max(stats[w, 4], hand_object_max)
    stats[w, 5] = wp.max(stats[w, 5], hand_object_sum)
    slot = tick % ring.shape[1]
    ring[w, slot, 0] = wp.max(hand_table_max, arm_table_max)
    ring[w, slot, 1] = hand_object_max
    if tick + 1 >= ring.shape[1]:
        low_t = ring[w, 0, 0]
        low_o = ring[w, 0, 1]
        for j in range(1, ring.shape[1]):
            low_t = wp.min(low_t, ring[w, j, 0])
            low_o = wp.min(low_o, ring[w, j, 1])
        if low_t > stats[w, 6]:
            stats[w, 20] = float(table_arg)
            stats[w, 21] = float(tick)
        if low_o > stats[w, 7]:
            stats[w, 22] = float(object_arg)
            stats[w, 23] = float(tick)
        stats[w, 6] = wp.max(stats[w, 6], low_t)
        stats[w, 7] = wp.max(stats[w, 7], low_o)
    stats[w, 8] = wp.max(stats[w, 8], excess)
    stats[w, 9] = wp.min(stats[w, 9], excess)
    stats[w, 10] = excess
    stats[w, 11] = hand_object_sum
    stats[w, 12] = wp.max(stats[w, 12], table_ema[w])
    stats[w, 13] = wp.max(stats[w, 13], object_ema[w])
    # The object-table normal force over the end window (the suspended starts' table-support test).
    if tick >= hold_ticks - end_steps * decimation:
        stats[w, 15] = wp.max(stats[w, 15], support)
    if (tick + 1) % decimation != 0:
        return
    k_step = (tick + 1) / decimation
    if p[0] < limits[1] or p[0] > limits[2] or p[1] < limits[3] or p[1] > limits[4]:
        oob[w] = 1
    # The training's termination order (FAILURE_TERMS): the table backstop, the hand/object backstop, out of bounds.
    first = int(-1)
    if table_latch[w]:
        first = 0
    elif object_latch[w]:
        first = 1
    elif oob[w] != 0:
        first = 2
    if first >= 0:
        cause[w] = first
        step[w] = k_step
        alive[w] = 0
    hold_steps = hold_ticks / decimation
    if k_step > hold_steps - end_steps:
        twist = body_qd[body]
        omega = wp.spatial_bottom(twist)
        com_w = wp.transform_vector(X, body_com[body])
        v_origin = wp.spatial_top(twist) - wp.cross(omega, com_w)
        speed[w, 0] = speed[w, 0] + 1.0e3 * wp.length(v_origin) / float(end_steps)
        speed[w, 1] = speed[w, 1] + wp.degrees(wp.length(omega)) / float(end_steps)


@wp.kernel
def judge_end_kernel(
    object_body: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    start_pose: wp.array(dtype=wp.transform),
    alive: wp.array(dtype=wp.int32),
    speed: wp.array2d(dtype=wp.float32),
    motion: wp.array2d(dtype=wp.float32),
):
    """The window's end: shift [mm], rotation [deg] and the end speeds of the lanes still alive (nan otherwise)."""
    w = wp.tid()
    nan = wp.nan
    if alive[w] == 0:
        for j in range(4):
            motion[w, j] = nan
        return
    X = body_q[object_body[w]]
    X0 = start_pose[w]
    motion[w, 0] = 1.0e3 * wp.length(wp.transform_get_translation(X) - wp.transform_get_translation(X0))
    q = wp.transform_get_rotation(X)
    q0 = wp.transform_get_rotation(X0)
    d = wp.min(wp.abs(q[0] * q0[0] + q[1] * q0[1] + q[2] * q0[2] + q[3] * q0[3]), 1.0)
    motion[w, 1] = wp.degrees(2.0 * wp.acos(d))
    motion[w, 2] = speed[w, 0]
    motion[w, 3] = speed[w, 1]


# ------------------------------------------------------------------------------------------------------------ model


@dataclass
class HoldBatch:
    """Per-world inputs of one batch (torch, on the model's device; W rows)."""

    variant: torch.Tensor  # (W,) int32 object variant id
    mass: torch.Tensor  # (W,) float32 [kg]
    friction: torch.Tensor  # (W, NUM_SURFACE_CLASSES) float32 friction factor per surface class (P1's class_factors)
    arm_q: torch.Tensor  # (W, 7) [rad]
    hand_q: torch.Tensor  # (W, 22) [rad], H22_JOINT_NAMES order
    object_pose: torch.Tensor  # (W, 7) position [m] + quaternion xyzw (environment frame)
    feedforward: torch.Tensor  # (W, 22) hand tau_ff [N m]


def _short(label: str) -> str:
    return label.split("/")[-1]


class HoldScene:
    """The model (``worlds`` copies of one world), its solver and the per-batch hold (module docstring).
    ``specs``: the objects (variant ids = positions), ``library``: P3's ObjectLibrary reading their colliders."""

    def __init__(self, specs: list[ps.ObjectSpec], library: ps.ObjectLibrary, worlds: int, *, device: str = "cuda:0",
                 eager: bool = False, materials: ContactMaterialCfg | None = None,
                 friction: PairFrictionCfg | None = None, deterministic: wp.DeterministicMode | None = None,
                 **solver_overrides) -> None:
        self.device = device
        self.specs = specs
        template = ps.new_builder(-GRAVITY)
        template.add_usd(str(ROBOT_USD), xform=wp.transform(wp.vec3(*FR3_BASE_POSITION_M), wp.quat_identity()),
                         floating=False, load_visual_shapes=False, load_sites=False, load_cameras=False)
        robot_bodies = list(range(template.body_count))
        names = [_short(template.joint_label[j]) for j in range(template.joint_count)]
        qd_start = template.joint_qd_start
        for k, name in enumerate(FR3_JOINT_NAMES):
            d = qd_start[names.index(name)]
            template.joint_target_mode[d] = int(newton.JointTargetMode.POSITION)
            template.joint_target_ke[d] = FR3_STIFFNESS_NM_RAD[k]
            template.joint_target_kd[d] = FR3_DAMPING_NM_S_RAD[k]
            template.joint_armature[d] = FR3_ARMATURE_KG_M2[k]
            template.joint_effort_limit[d] = FR3_EFFORT_LIMITS_NM[k]
            template.joint_friction[d] = FR3_FRICTION_NM[k]
        # The hand's project hard stops on the model (H22MITAction._apply_mechanical_stops writes them before the
        # first step); its commands stay within the soft working range (the zero action's projection, write()).
        for (lower, upper), name in zip(h22_joint_limits_rad(H22_JOINT_NAMES, kind="hard"), H22_JOINT_NAMES):
            d = qd_start[names.index(name)]
            template.joint_limit_lower[d] = lower
            template.joint_limit_upper[d] = upper
        body_names = [_short(template.body_label[b]) for b in robot_bodies]
        cx = 0.5 * (ARM_TABLE_X_BOUNDS_M[0] + ARM_TABLE_X_BOUNDS_M[1])
        cy = 0.5 * (ARM_TABLE_Y_BOUNDS_M[0] + ARM_TABLE_Y_BOUNDS_M[1])
        table = template.add_shape_box(
            -1, xform=wp.transform(wp.vec3(cx, cy, -0.5 * ARM_TABLE_THICKNESS_M), wp.quat_identity()),
            hx=0.5 * (ARM_TABLE_X_BOUNDS_M[1] - ARM_TABLE_X_BOUNDS_M[0]),
            hy=0.5 * (ARM_TABLE_Y_BOUNDS_M[1] - ARM_TABLE_Y_BOUNDS_M[0]), hz=0.5 * ARM_TABLE_THICKNESS_M,
            cfg=newton.ModelBuilder.ShapeConfig(density=0.0), label=ps.TABLE_LABEL)
        # P1's classes by label: the robot's arm bodies carry the composition's root prim path.
        robot_root = "/" + template.body_label[0].strip("/").split("/")[0]
        self.materials = materials or ContactMaterialCfg(patterns=ShapePatterns(arm=robot_root))
        # The object material on the variant sources (a selection copies a variant's own shape rows, as the training's
        # object_collision_props on the USD): no material write on a swap.
        variants = library.variants(specs)
        for vb in variants:
            apply_rigid_material(vb, self.materials)
        obj = ps.add_object(template, variants, kinematic=False)
        # The safety's arm/bracket rows (arm_contacts.arm_contact_rows) need their bodies in the composition.
        missing = (set(ARM_CONTACT_BODY_NAMES) | {BRACKET_BODY_NAME}) - set(body_names)
        if missing:
            raise RuntimeError(f"Watched arm bodies missing in {ROBOT_USD.name}: {sorted(missing)}")
        nb_world = template.body_count
        ns_world = template.shape_count
        nq_world, nqd_world = template.joint_coord_count, template.joint_dof_count
        arm_q = np.array([template.joint_q_start[names.index(n)] for n in FR3_JOINT_NAMES])
        arm_qd = np.array([qd_start[names.index(n)] for n in FR3_JOINT_NAMES])
        hand_q = np.array([template.joint_q_start[names.index(n)] for n in H22_JOINT_NAMES])
        hand_qd = np.array([qd_start[names.index(n)] for n in H22_JOINT_NAMES])
        obj_joint = next(j for j in range(template.joint_count) if template.joint_child[j] == obj)
        obj_q = template.joint_q_start[obj_joint]

        self.model = model = ps.replicate(template, worlds, -GRAVITY, device)
        W = self.worlds = worlds
        # The replicas are laid out world after world (checked below).
        for name, total, per in (("body", model.body_count, nb_world), ("shape", model.shape_count, ns_world),
                                 ("joint_coord", model.joint_coord_count, nq_world),
                                 ("joint_dof", model.joint_dof_count, nqd_world)):
            if total != W * per:
                raise RuntimeError(f"{name} count {total} != {W} x {per}: the replica layout is not world-contiguous.")
        off_q = np.arange(W)[:, None] * nq_world
        off_qd = np.arange(W)[:, None] * nqd_world
        dev = device
        self._arm_q = torch.as_tensor(off_q + arm_q[None], device=dev)
        self._hand_q = torch.as_tensor(off_q + hand_q[None], device=dev)
        self._arm_qd = torch.as_tensor(off_qd + arm_qd[None], device=dev)
        self._hand_qd = torch.as_tensor(off_qd + hand_qd[None], device=dev)
        self._obj_q = torch.as_tensor(off_q + obj_q + np.arange(7)[None], device=dev)
        self.object_body_np = (np.arange(W) * nb_world + obj).astype(np.int32)
        self.object_body = wp.array(self.object_body_np, dtype=wp.int32, device=dev)
        self._object_body_t = wp.to_torch(self.object_body).long()
        self.arm_dofs = wp.array(self._arm_qd.reshape(-1).to(torch.int32), dtype=wp.int32, device=dev)
        world_of_shape = np.repeat(np.arange(W), ns_world)
        self.shape_world = model.shape_world
        if not np.array_equal(model.shape_world.numpy(), world_of_shape):
            raise RuntimeError("Shape worlds are not world-contiguous.")
        self._shape_world_t = torch.as_tensor(world_of_shape, device=dev)
        self._variant_mass = torch.tensor([s.mass for s in specs], dtype=torch.float32, device=dev)
        self._variant_inertia = torch.tensor(np.stack([np.asarray(s.inertia) for s in specs]), dtype=torch.float32,
                                             device=dev)
        self._variant_inv_inertia = torch.linalg.inv(self._variant_inertia)  # once: a batch scales it by the mass ratio
        command = torch.tensor(h22_joint_limits_rad(H22_JOINT_NAMES, kind="soft"), dtype=torch.float32, device=dev)
        self._command_lower, self._command_upper = command[:, 0], command[:, 1]

        self.solver = PairFrictionSolverMuJoCo(model, materials=self.materials, friction=friction or PairFrictionCfg(),
                                               deterministic=deterministic,
                                               **(mjwarp_solver_kwargs("point") | solver_overrides))
        self.pipeline = newton.CollisionPipeline(model, deterministic=deterministic,
                                                 **collision_pipeline_kwargs(worlds, "point"))
        if eager:
            # Fixed iteration count: the conditional solver loop would read its convergence flag back every iteration.
            self.solver.mjw_model.opt.graph_conditional = False
        self._class_factors = wp.to_torch(self.solver.pair_friction.class_factors)
        self.contacts = self.pipeline.contacts()
        self.observables = self.solver.observables(
            [self.solver.ObservableKind.CONTACT_F, self.solver.ObservableKind.OVERFLOW], contacts=self.contacts)
        self.state_0, self.state_1 = model.state(), model.state()
        self.control = model.control()
        self.gravity = wp.zeros(model.joint_dof_count, dtype=wp.float32, device=dev)
        self.eager = eager
        self.graph = None
        # The training's contact rows and safety (Codex p3b2 High 1): the task's contact sensing - its shape-to-row
        # mapping (contact_sensing.contact_sensing_for_env: the 23 hard hand bodies, the five fingertip pads apart from
        # their distal shells, the arm/bracket rows), the normal force summed per row and partner as vectors, one
        # magnitude per row - and the stage's own safety (KestrelTaskState._make_safety from the training's
        # task-state configuration), fed per tick with the columns the FR3 task feeds it (_safety_partner_forces: the
        # table side the hand rows then the arm/bracket rows, the object side the hand rows with zero arm columns, the
        # arm's object total from the sensing).
        from types import SimpleNamespace

        from manipulation.robots.h22_common import H22_DISTAL_PHALANX_BODY_NAMES, H22_HARD_HAND_BODY_NAMES
        from manipulation.tasks.kestrel.core.sensing import contact_sensing as cs
        from manipulation.tasks.kestrel.task.safety.arm_contacts import arm_contact_rows
        from manipulation.tasks.kestrel.task.state.task_state import KestrelTaskState

        cfg = training_task_state_cfg()
        hand_names = tuple(cfg.hand_contact_sensor_names)
        hard = len(H22_HARD_HAND_BODY_NAMES)
        rows = cs.hand_contact_rows(hand_names[:hard], H22_HARD_HAND_BODY_NAMES, hand_names[hard:],
                                    H22_DISTAL_PHALANX_BODY_NAMES)
        layout = cs.build_contact_layout(model, self.solver.shape_table, rows, arm_contact_rows())
        source = cs.NewtonContactSource(contacts=lambda: self.contacts, contact_f=lambda: self.observables.contact_f,
                                        overflow=lambda: self.observables.overflow, body_q=lambda: self.state_0.body_q)
        self.sensing = cs.ContactSensing(layout, source, dev, force_threshold_n=cfg.possession_finger_force_n,
                                         arm_detection_force_n=cfg.hand_table_allowance_n)
        self.sensing.bind_model(model)
        self.safety = KestrelTaskState._make_safety(
            SimpleNamespace(arm_contacts=SimpleNamespace(object_total=self.sensing.arm_object_total_n)),
            SimpleNamespace(num_envs=W, device=dev, physics_dt=DT), cfg)
        self.hand_rows = layout.hand_rows
        # The review flags' row labels: the safety's table columns (hand rows, then arm/bracket rows).
        self.row_names = tuple(self.safety.table_body_names)
        if len(self.row_names) != layout.hand_rows + layout.arm_rows:
            raise RuntimeError("The safety's columns are not the sensing's rows.")
        self._table_rows = torch.zeros(W, len(self.row_names), device=dev)
        self._object_rows = torch.zeros(W, len(self.row_names), device=dev)  # the arm columns stay zero
        self._partner_table, self._partner_object = int(cs.TABLE), int(cs.OBJECT)
        s = self.safety
        self._judge_inputs = [wp.from_torch(self._table_rows), wp.from_torch(self._object_rows),
                              wp.from_torch(self.sensing.object_table_force_n),
                              wp.from_torch(s.severe_table_collision_latched, dtype=wp.bool),
                              wp.from_torch(s.excessive_object_contact_latched, dtype=wp.bool),
                              wp.from_torch(s.table_force_ema_n), wp.from_torch(s.object_force_ema_n)]
        # Judge buffers.
        self.oob = wp.zeros(W, dtype=wp.int32, device=dev)
        self.invalid = wp.zeros(W, dtype=wp.int32, device=dev)
        self.alive = wp.zeros(W, dtype=wp.int32, device=dev)
        self.cause = wp.zeros(W, dtype=wp.int32, device=dev)
        self.step_of = wp.zeros(W, dtype=wp.int32, device=dev)
        self.stats = wp.zeros((W, len(STATS)), dtype=wp.float32, device=dev)
        self.ring = wp.zeros((W, SUSTAIN_TICKS, 2), dtype=wp.float32, device=dev)
        self.speed = wp.zeros((W, 2), dtype=wp.float32, device=dev)
        self.motion = wp.zeros((W, 4), dtype=wp.float32, device=dev)
        self.weight = wp.zeros(W, dtype=wp.float32, device=dev)
        self.start_pose = wp.zeros(W, dtype=wp.transform, device=dev)
        self.limits = wp.array(LIMITS, dtype=wp.float32, device=dev)

    # ---------------------------------------------------------------------------------------------------- physics

    def _physics_step(self) -> None:
        m, s0, c = self.model, self.state_0, self.control
        c.joint_f.zero_()
        for actuator in m.actuators:
            actuator.step(s0, c, None, None, dt=DT)
        newton.eval_inverse_dynamics_passive(m, s0, gravity_force=self.gravity)
        wp.launch(add_arm_gravity_kernel, dim=self.arm_dofs.shape[0], inputs=[self.gravity, self.arm_dofs],
                  outputs=[c.joint_f], device=m.device)
        self.pipeline.collide(s0, self.contacts)
        # The training's pre-actuator hook (contact_sensing_for_env): the collision-time body poses the sensing
        # rotates the rows' normals with.
        self.sensing.snapshot_collision_pose()
        self.solver.step(s0, self.state_1, c, self.contacts, DT, observables=self.observables)
        s0.assign(self.state_1)

    def physics_step(self) -> None:
        if self.eager:
            self._physics_step()
            return
        if self.graph is None:
            self._physics_step()  # warm-up (kernel compilation) outside the capture
            with wp.ScopedCapture(device=self.model.device) as capture:
                self._physics_step()
            self.graph = capture.graph
            return
        wp.capture_launch(self.graph)

    # ---------------------------------------------------------------------------------------------------- batch

    def write(self, batch: HoldBatch) -> None:
        """The batch's model writes (variant, mass, friction; in place) and start state, targets and feed-forward."""
        m = self.model
        flags = m.select_body_variants(wp.from_torch(batch.variant.to(torch.int32).contiguous()), bodies=self.object_body)
        self._class_factors.copy_(batch.friction.to(torch.float32))
        v = batch.variant.long()
        mass = batch.mass.to(torch.float32)
        ratio = mass / self._variant_mass[v]
        inertia = self._variant_inertia[v] * ratio[:, None, None]
        body = self._object_body_t
        wp.to_torch(m.body_mass)[body] = mass
        wp.to_torch(m.body_inv_mass)[body] = 1.0 / mass
        wp.to_torch(m.body_inertia)[body] = inertia
        wp.to_torch(m.body_inv_inertia)[body] = self._variant_inv_inertia[v] / ratio[:, None, None]
        self.solver.notify_model_changed(int(flags) | int(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
                                         | int(newton.ModelFlags.SHAPE_PROPERTIES))
        # Start state: the solver's warm start and applied inputs cleared (a cold start, as PhysX's reset).
        self.solver.reset(self.state_0, flags=0)
        q = wp.to_torch(self.state_0.joint_q)
        q[self._arm_q] = batch.arm_q.to(q.dtype)
        q[self._hand_q] = batch.hand_q.to(q.dtype)
        q[self._obj_q] = batch.object_pose.to(q.dtype)
        wp.to_torch(self.state_0.joint_qd).zero_()
        newton.eval_fk(m, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        target = wp.to_torch(self.control.joint_target_q)
        target[self._arm_q] = batch.arm_q.to(target.dtype)
        # The first zero action projects the held target into the command range (H22MITAction); the start stays the
        # measured joints.
        held = torch.minimum(torch.maximum(batch.hand_q.to(torch.float32), self._command_lower), self._command_upper)
        target[self._hand_q] = held.to(target.dtype)
        act = wp.to_torch(self.control.joint_act)
        act.zero_()
        act[self._hand_qd] = batch.feedforward.to(act.dtype)
        # Judge state.
        for a in (self.oob, self.invalid, self.speed, self.ring, self.step_of):
            a.zero_()
        self.cause.fill_(-1)
        self.step_of.fill_(-1)
        self.alive.fill_(1)
        st = wp.to_torch(self.stats)
        st.zero_()
        st[:, _S["object_table_minus_weight_min"]] = math.inf
        st[:, _S["table_peak_row"]:] = -1.0
        # The training safety's and sensing's per-episode state (as at a training reset).
        self.safety.reset()
        self.sensing.reset()
        wp.to_torch(self.weight).copy_(mass * GRAVITY)
        st[:, _S["object_weight_n"]] = mass * GRAVITY
        wp.to_torch(self.start_pose).copy_(batch.object_pose.to(torch.float32))

    def after_contacts(self, tick: int) -> None:
        """Per tick, after the training's sensing and safety and before the judge: nothing here (a measuring tool's
        kernels)."""

    def sample_safety(self) -> None:
        """One tick's training contact sensing and safety update (tracker._sample_if_new with the FR3 task's columns:
        the hand rows with a faulted partner at +inf, ContactSensing.safety_forces_n)."""
        self.sensing.sample()
        force = self.sensing.safety_forces_n()
        h = self.hand_rows
        self._table_rows[:, :h].copy_(force[..., self._partner_table])
        self._table_rows[:, h:].copy_(self.sensing.arm_table_n)
        self._object_rows[:, :h].copy_(force[..., self._partner_object])
        self.safety.update(self._table_rows, self._object_rows)

    def hold(self, ticks: int = HOLD_TICKS) -> dict[str, np.ndarray]:
        """Hold ``ticks`` physics ticks from the written start; returns the per-world verdict inputs (one transfer)."""
        m, dev = self.model, self.model.device
        c = self.contacts
        for t in range(ticks):
            self.physics_step()
            self.sample_safety()
            wp.launch(nonfinite_contact_kernel, dim=c.rigid_contact_max,
                      inputs=[c.rigid_contact_count, c.rigid_contact_shape0, c.rigid_contact_shape1,
                              self.observables.contact_f, self.shape_world], outputs=[self.invalid], device=dev)
            self.after_contacts(t)
            wp.launch(judge_tick_kernel, dim=self.worlds,
                      inputs=[t, ticks, DECIMATION, END_STEPS, self.hand_rows, *self._judge_inputs, self.object_body,
                              self.state_0.body_q, self.state_0.body_qd, m.body_com, self.weight, self.limits,
                              self.observables.overflow],
                      outputs=[self.oob, self.alive, self.cause, self.step_of, self.invalid, self.stats, self.ring,
                               self.speed], device=dev)
        wp.launch(judge_end_kernel, dim=self.worlds,
                  inputs=[self.object_body, self.state_0.body_q, self.start_pose, self.alive, self.speed],
                  outputs=[self.motion], device=dev)
        motion = wp.to_torch(self.motion)
        packed = torch.cat((wp.to_torch(self.cause).float()[:, None], wp.to_torch(self.step_of).float()[:, None],
                            motion, wp.to_torch(self.stats), wp.to_torch(self.invalid).float()[:, None]),
                           1).cpu().numpy()  # the batch's one host transfer
        out = {"cause": packed[:, 0].astype(np.int64), "step": packed[:, 1].astype(np.int64),
               "shift_mm": packed[:, 2], "rotation_deg": packed[:, 3], "end_speed_mm_s": packed[:, 4],
               "end_angular_speed_deg_s": packed[:, 5]}
        out.update({name: packed[:, 6 + k] for k, name in enumerate(STATS)})
        out["invalid_state"] = packed[:, 6 + len(STATS)]
        return out


__all__ = ["DECIMATION", "END_STEPS", "HOLD_STEPS", "HOLD_TICKS", "HoldBatch", "HoldScene", "STATS"]

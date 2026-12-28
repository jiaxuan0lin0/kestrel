"""The goal pose of the object: where, and how turned, the lift has to bring it. An episode starts with one goal and gets the
next one where it reaches it (next_goal.py).

A native start draws its goal from the arm, so that the arm can reach it and no inverse kinematics is needed: CANDIDATES random
postures around the arm's start posture, each joint within the way it makes in MOTION_S at SPEED_SHARE of its commanded top
speed. A posture's palm with the target grasp in it gives the pose of the object. It counts when the object is inside the box
BOX_M in front of the robot and the arm, the palm and the object keep their distances from the table. Of those that count the
goal is the one whose tilt is nearest to a tilt drawn uniformly in 0 .. TILT_MAX_RAD: the tilt is the angle by which the
direction that is up while the object rests has left the vertical; the heading is free. Where no posture counts, the goal is the
object as it lies, straight up, the centroid of its surface FALLBACK_HEIGHT_M above the robot base.

A next goal (the user 12-27: "20cm 90度转动范围内吧") is drawn the same way around the arm's present posture, each joint within the
way of NEXT_GOAL_MOTION_S, and counts only at most NEXT_GOAL_WAY_M (the centroid) and NEXT_GOAL_TURN_RAD from the object's
present pose. Of those that count it is the one whose turn from the present orientation is nearest to a turn drawn uniformly in
0 .. NEXT_GOAL_TURN_RAD; where none counts, the object as it is held, straight up or down at the fallback's height.

The goal is kept in the frame of the robot base (lift.LiftState.goal_pose), so the table height of the episode moves with it; a
continuation restore brings the stored episode's. ``GoalBinding`` puts it into the world at every start, with its tilt and the
object's position error from it at the start for the log; a next goal is written in both frames at once."""

from __future__ import annotations

import math

import torch
import warp as wp

from manipulation.controllers.fr3_kinematics import ArmChain, _palm_fk, vec7
from manipulation.robots.fr3_h22_geometry import FR3_JOINT_LIMITS_RAD
from manipulation.tasks.kestrel.core.control.arm_actions import FR3_ARM_JOINT_LIMIT_MARGIN_RAD, FR3_ARM_MAX_JOINT_SPEED_RAD_S
from manipulation.tasks.kestrel.core.kernels.launch import KernelLaunch
from manipulation.tensor_rows import row_index

from ..state.goal_distance import goal_errors

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

CANDIDATES = 256
MOTION_S = 2.0
SPEED_SHARE = 0.8
JOINT_RANGE_RAD = tuple(MOTION_S * SPEED_SHARE * speed for speed in FR3_ARM_MAX_JOINT_SPEED_RAD_S)
TILT_MAX_RAD = math.radians(90.0)
# The box of the centroid of the object's surface in the frame of the robot base: x, y, z [m].
BOX_M = ((0.30, 0.75), (-0.35, 0.35), (0.10, 0.50))
# The least heights above the table top [m]: the arm's joints 3 to 7 and its flange, the palm, the lowest point of the object.
ARM_CLEARANCE_M = 0.10
PALM_CLEARANCE_M = 0.08
OBJECT_CLEARANCE_M = 0.05
FALLBACK_HEIGHT_M = (0.25, 0.35)
NEXT_GOAL_MOTION_S = 1.0
NEXT_GOAL_WAY_M = 0.20
NEXT_GOAL_TURN_RAD = math.radians(90.0)

_CANDIDATES = wp.constant(CANDIDATES)
_RANGE = wp.constant(vec7(*JOINT_RANGE_RAD))
_NEXT_RANGE = wp.constant(vec7(*(NEXT_GOAL_MOTION_S * SPEED_SHARE * speed for speed in FR3_ARM_MAX_JOINT_SPEED_RAD_S)))
_NEXT_WAY = wp.constant(NEXT_GOAL_WAY_M)
_NEXT_TURN = wp.constant(NEXT_GOAL_TURN_RAD)
_LOWER = wp.constant(vec7(*(low + FR3_ARM_JOINT_LIMIT_MARGIN_RAD for low, _ in FR3_JOINT_LIMITS_RAD)))
_UPPER = wp.constant(vec7(*(high - FR3_ARM_JOINT_LIMIT_MARGIN_RAD for _, high in FR3_JOINT_LIMITS_RAD)))
_TILT_MAX = wp.constant(TILT_MAX_RAD)
_BOX_LOW = wp.constant(wp.vec3(*(low for low, _ in BOX_M)))
_BOX_HIGH = wp.constant(wp.vec3(*(high for _, high in BOX_M)))
_ARM_CLEARANCE = wp.constant(ARM_CLEARANCE_M)
_PALM_CLEARANCE = wp.constant(PALM_CLEARANCE_M)
_OBJECT_CLEARANCE = wp.constant(OBJECT_CLEARANCE_M)
_FALLBACK_LOW = wp.constant(FALLBACK_HEIGHT_M[0])
_FALLBACK_HIGH = wp.constant(FALLBACK_HEIGHT_M[1])
# The seeds of the launches, as the sensor model's.
_SEED_MODULUS = 2**31 - 1
_SEED_STRIDE = 7_368_787


@wp.func
def _position(poses: wp.array2d(dtype=float), n: int):
    return wp.vec3(poses[n, 0], poses[n, 1], poses[n, 2])


@wp.func
def _rotation(poses: wp.array2d(dtype=float), n: int):
    return wp.quat(poses[n, 3], poses[n, 4], poses[n, 5], poses[n, 6])


@wp.func
def _write(poses: wp.array2d(dtype=float), n: int, position: wp.vec3, rotation: wp.quat):
    for i in range(3):
        poses[n, i] = position[i]
    for i in range(4):
        poses[n, 3 + i] = rotation[i]


@wp.func
def _tilt(rotation: wp.quat, up: wp.vec3):
    """The angle between the vertical and the object's resting up direction ``up`` at the orientation ``rotation``."""
    return wp.acos(wp.clamp(wp.quat_rotate(rotation, up)[2], -1.0, 1.0))


@wp.func
def _object_at(q: vec7, chain: ArmChain, target_position: wp.vec3, to_object: wp.quat, centre: wp.vec3, table: float,
               hull: wp.array2d(dtype=wp.vec3), slot: int, points: int):
    """Whether the arm posture ``q`` counts - the centroid of the object in the box, the arm, the palm and the object clear of
    the table top ``table`` - and the object's position and rotation there, in the frame of the robot base."""
    palm, palm_rotation, axes, nodes, flange_rotation = _palm_fk(q, chain)
    r = palm_rotation * to_object
    p = palm - wp.quat_rotate(r, target_position)
    c = p + wp.quat_rotate(r, centre)
    lowest_node = wp.min(wp.min(wp.min(nodes[2, 2], nodes[3, 2]), wp.min(nodes[4, 2], nodes[5, 2])),
                         wp.min(nodes[6, 2], nodes[7, 2]))
    inside = (c[0] >= _BOX_LOW[0] and c[0] <= _BOX_HIGH[0] and c[1] >= _BOX_LOW[1] and c[1] <= _BOX_HIGH[1]
              and c[2] >= _BOX_LOW[2] and c[2] <= _BOX_HIGH[2])
    counts = bool(False)
    if inside and palm[2] >= table + _PALM_CLEARANCE and lowest_node >= table + _ARM_CLEARANCE:
        lowest = float(1.0e9)
        for v in range(points):
            lowest = wp.min(lowest, wp.quat_rotate(r, hull[slot, v])[2])
        counts = p[2] + lowest >= table + _OBJECT_CLEARANCE
    return counts, p, r


@wp.kernel
def _draw_goals(
    ids: wp.array(dtype=wp.int64), seed: int, chain: ArmChain, table_height: float,
    joint_position: wp.array2d(dtype=float), arm_joints: wp.array(dtype=wp.int32),
    base_pose: wp.array2d(dtype=float), object_pose: wp.array2d(dtype=float), origins: wp.array(dtype=wp.vec3),
    target_position: wp.array(dtype=wp.vec3), target_rotation: wp.array(dtype=wp.quat), rest_up: wp.array(dtype=wp.vec3),
    centroid_slot: wp.array(dtype=wp.int32), centroid: wp.array(dtype=wp.vec3),
    hull_slot: wp.array(dtype=wp.int32), hull: wp.array2d(dtype=wp.vec3), hull_count: wp.array(dtype=wp.int32),
    goal: wp.array2d(dtype=float), kept: wp.array(dtype=wp.int32), posture: wp.array(dtype=vec7),
    totals: wp.array(dtype=wp.int64),
):
    """The goals of the environments ``ids``: world poses in, the goal in the frame of the robot base out. ``target_position`` /
    ``target_rotation``: the palm of the target grasp in the object's frame."""
    n = int(ids[wp.tid()])
    random = wp.rand_init(seed, n)
    base = _position(base_pose, n)
    to_base = wp.quat_inverse(_rotation(base_pose, n))
    centre = centroid[centroid_slot[n]]
    table = origins[n][2] + table_height - base[2]
    wanted = _TILT_MAX * wp.randf(random)
    height = _FALLBACK_LOW + (_FALLBACK_HIGH - _FALLBACK_LOW) * wp.randf(random)
    # Straight up, until a posture counts.
    place = wp.quat_rotate(to_base, _position(object_pose, n) - base)
    turn = to_base * _rotation(object_pose, n)
    place = wp.vec3(place[0], place[1], height - wp.quat_rotate(turn, centre)[2])
    start = vec7()
    for j in range(7):
        start[j] = joint_position[n, arm_joints[j]]
    chosen = start
    to_object = wp.quat_inverse(target_rotation[n])
    slot = hull_slot[n]
    count = int(0)
    nearest = float(1.0e9)
    for k in range(_CANDIDATES):
        q = vec7()
        for j in range(7):
            q[j] = wp.clamp(start[j] + _RANGE[j] * (2.0 * wp.randf(random) - 1.0), _LOWER[j], _UPPER[j])
        counts, p, r = _object_at(q, chain, target_position[n], to_object, centre, table, hull, slot, hull_count[slot])
        if counts:
            count += 1
            miss = wp.abs(_tilt(r, rest_up[n]) - wanted)
            if miss < nearest:
                nearest = miss
                place = p
                turn = r
                chosen = q
    _write(goal, n, place, wp.normalize(turn))
    kept[n] = count
    posture[n] = chosen
    wp.atomic_add(totals, 0, wp.int64(1))
    if count == 0:
        wp.atomic_add(totals, 1, wp.int64(1))


@wp.kernel
def _draw_next_goals(
    due: wp.array(dtype=wp.bool), seed: int, chain: ArmChain, table_height: float,
    joint_position: wp.array2d(dtype=float), arm_joints: wp.array(dtype=wp.int32),
    base_pose: wp.array2d(dtype=float), object_pose: wp.array2d(dtype=float), origins: wp.array(dtype=wp.vec3),
    target_position: wp.array(dtype=wp.vec3), target_rotation: wp.array(dtype=wp.quat),
    centroid_slot: wp.array(dtype=wp.int32), centroid: wp.array(dtype=wp.vec3),
    hull_slot: wp.array(dtype=wp.int32), hull: wp.array2d(dtype=wp.vec3), hull_count: wp.array(dtype=wp.int32),
    goal: wp.array2d(dtype=float), goal_w: wp.array2d(dtype=float), kept: wp.array(dtype=wp.int32),
    posture: wp.array(dtype=vec7), totals: wp.array(dtype=wp.int64),
):
    """The next goals of the environments ``due``: world poses in, the goal in the frame of the robot base and in the world
    out."""
    n = wp.tid()
    if not due[n]:
        return
    random = wp.rand_init(seed, n)
    base = _position(base_pose, n)
    base_rotation = _rotation(base_pose, n)
    to_base = wp.quat_inverse(base_rotation)
    centre = centroid[centroid_slot[n]]
    table = origins[n][2] + table_height - base[2]
    wanted = _NEXT_TURN * wp.randf(random)
    height = _FALLBACK_LOW + (_FALLBACK_HIGH - _FALLBACK_LOW) * wp.randf(random)
    # Straight up or down as it is held, until a posture counts.
    place = wp.quat_rotate(to_base, _position(object_pose, n) - base)
    held = to_base * _rotation(object_pose, n)
    middle = place + wp.quat_rotate(held, centre)
    from_held = wp.quat_inverse(held)
    turn = held
    place = wp.vec3(place[0], place[1], height - wp.quat_rotate(held, centre)[2])
    start = vec7()
    for j in range(7):
        start[j] = joint_position[n, arm_joints[j]]
    chosen = start
    to_object = wp.quat_inverse(target_rotation[n])
    slot = hull_slot[n]
    count = int(0)
    nearest = float(1.0e9)
    for k in range(_CANDIDATES):
        q = vec7()
        for j in range(7):
            q[j] = wp.clamp(start[j] + _NEXT_RANGE[j] * (2.0 * wp.randf(random) - 1.0), _LOWER[j], _UPPER[j])
        counts, p, r = _object_at(q, chain, target_position[n], to_object, centre, table, hull, slot, hull_count[slot])
        change = r * from_held
        turned = 2.0 * wp.atan2(wp.length(wp.vec3(change[0], change[1], change[2])), wp.abs(change[3]))
        if counts and wp.length(p + wp.quat_rotate(r, centre) - middle) <= _NEXT_WAY and turned <= _NEXT_TURN:
            count += 1
            miss = wp.abs(turned - wanted)
            if miss < nearest:
                nearest = miss
                place = p
                turn = r
                chosen = q
    turn = wp.normalize(turn)
    _write(goal, n, place, turn)
    _write(goal_w, n, base + wp.quat_rotate(base_rotation, place), base_rotation * turn)
    kept[n] = count
    posture[n] = chosen
    wp.atomic_add(totals, 0, wp.int64(1))
    if count == 0:
        wp.atomic_add(totals, 1, wp.int64(1))


@wp.kernel
def _bind_goals(
    ids: wp.array(dtype=wp.int64), base_pose: wp.array2d(dtype=float), object_pose: wp.array2d(dtype=float),
    rest_up: wp.array(dtype=wp.vec3), slot: wp.array(dtype=wp.int32), centroid: wp.array(dtype=wp.vec3),
    goal: wp.array2d(dtype=float), goal_w: wp.array2d(dtype=float), tilt: wp.array(dtype=float), distance: wp.array(dtype=float),
):
    n = int(ids[wp.tid()])
    base, turn = _rotation(base_pose, n), _rotation(goal, n)
    _write(goal_w, n, _position(base_pose, n) + wp.quat_rotate(base, _position(goal, n)), base * turn)
    tilt[n] = _tilt(turn, rest_up[n])
    distance[n] = goal_errors(object_pose, goal_w, slot, centroid, n)[0]


class GoalSampler:
    """The goals of native starts, one launch per reset, and the next goals, one launch per control step (the module docstring).
    ``chain`` the arm's kinematics, ``arm_joints`` the seven arm joints' columns of the articulation, ``catalog`` the scene's
    objects (their hulls), ``centroid_m`` the shape table's centroids, ``origins`` (N, 3) the environments' origins and
    ``table_height_m`` the table top above them.
    ``kept`` (N,) counts the postures that counted at the environment's latest draw (0: straight up) and ``posture`` (N, 7) is the
    one its goal came from; the log is the share of the goals that are straight up."""

    TAG = "Metrics/goal/straight_up_share"

    def __init__(self, chain: ArmChain, arm_joints, catalog, centroid_m: torch.Tensor, origins: torch.Tensor,
                 table_height_m: float) -> None:
        device = origins.device
        self._chain, self._table_height = chain, float(table_height_m)
        self._arm_joints = torch.tensor(list(arm_joints), dtype=torch.int32, device=device)
        self._origins, self._catalog = origins.to(torch.float32).contiguous(), catalog
        self._centroid = centroid_m
        self.kept = torch.zeros(len(origins), dtype=torch.int32, device=device)
        self.posture = torch.zeros(len(origins), 7, device=device)
        # The goals drawn and those straight up since the last drain.
        self._totals = torch.zeros(2, dtype=torch.int64, device=device)
        self._seed, self._launches = int(torch.randint(0, _SEED_MODULUS, (1,)).item()), 0
        self._launch, self._next_launch = KernelLaunch(_draw_goals, device), KernelLaunch(_draw_next_goals, device)

    def _next_seed(self) -> int:
        self._launches += 1
        return (self._seed + self._launches * _SEED_STRIDE) % _SEED_MODULUS

    def draw(self, ids: torch.Tensor, joint_position: torch.Tensor, base_pose_w: torch.Tensor, object_pose_w: torch.Tensor,
             target_position: torch.Tensor, target_rotation: torch.Tensor, rest_up: torch.Tensor, goal: torch.Tensor) -> None:
        """Draw the goals of the environments ``ids`` (M,) into ``goal`` (N, 7), from the state the reset wrote: the joints
        (N, J), the world poses of the robot base and of the object, the palm of the target grasp in the object's frame and the
        object's up direction at rest."""
        ids, catalog = row_index(ids), self._catalog
        self._launch(len(ids), (
            ids, self._next_seed(), self._chain, self._table_height, joint_position, self._arm_joints, base_pose_w,
            object_pose_w, self._origins, target_position, target_rotation, rest_up, catalog.global_env_object_index_int32,
            self._centroid, catalog.env_object_index_int32, catalog.hull_points_m, catalog._hull_sizes_device, goal, self.kept,
            self.posture, self._totals))

    def draw_next(self, due: torch.Tensor, joint_position: torch.Tensor, base_pose_w: torch.Tensor,
                  object_pose_w: torch.Tensor, target_position: torch.Tensor, target_rotation: torch.Tensor,
                  goal: torch.Tensor, goal_w: torch.Tensor) -> None:
        """Draw the next goals of the environments ``due`` (N,) bool into ``goal`` (the frame of the robot base) and ``goal_w``
        (the world), (N, 7), from the present state (draw's tensors); the others stay as they are."""
        catalog = self._catalog
        self._next_launch(len(due), (
            due, self._next_seed(), self._chain, self._table_height, joint_position, self._arm_joints, base_pose_w,
            object_pose_w, self._origins, target_position, target_rotation, catalog.global_env_object_index_int32,
            self._centroid, catalog.env_object_index_int32, catalog.hull_points_m, catalog._hull_sizes_device, goal, goal_w,
            self.kept, self.posture, self._totals))

    def clear(self) -> None:
        self._totals.zero_()

    def drain(self) -> dict[str, list[float]]:
        """{tag: [sum, count]} since the last drain (one host transfer)."""
        drawn, straight_up = self._totals.tolist()
        self.clear()
        return {self.TAG: [float(straight_up), float(drawn)]}


class GoalBinding:
    """The goals in the world at the start of an episode, native or restored, one launch per call."""

    def __init__(self, slot: torch.Tensor, centroid_m: torch.Tensor) -> None:
        self._slot, self._centroid = slot, centroid_m
        self._launch = KernelLaunch(_bind_goals, slot.device)

    def __call__(self, ids: torch.Tensor, lift, base_pose_w: torch.Tensor, object_pose_w: torch.Tensor,
                 rest_up: torch.Tensor) -> None:
        """Write ``lift.goal_pose_w``, ``lift.goal_tilt_rad`` and ``lift.start_distance`` of the environments ``ids`` from
        ``lift.goal_pose``."""
        self._launch(len(ids), (ids, base_pose_w, object_pose_w, rest_up, self._slot, self._centroid, lift.goal_pose,
                                lift.goal_pose_w, lift.goal_tilt_rad, lift.start_distance))


def goal_pose_contract() -> dict:
    """The checkpoint's record of the draw."""
    return {"rule": "one_pose_per_native_start_in_the_robot_base_frame_the_object_in_the_target_grasp_at_a_random_arm_posture_"
                    "around_the_start_posture_the_kept_one_whose_tilt_from_the_resting_orientation_is_nearest_to_a_uniform_draw_"
                    "none_kept_the_start_orientation_straight_up_a_restore_keeps_the_stored_one",
            "candidates": CANDIDATES, "joint_range_rad": list(JOINT_RANGE_RAD), "tilt_max_rad": TILT_MAX_RAD,
            "box_m": [list(side) for side in BOX_M],
            "least_heights_above_the_table_m": {"arm_joints_3_to_7_and_flange": ARM_CLEARANCE_M, "palm": PALM_CLEARANCE_M,
                                                "object": OBJECT_CLEARANCE_M},
            "straight_up_height_above_the_base_m": list(FALLBACK_HEIGHT_M),
            "next_goal": {"rule": "the_same_draw_around_the_arms_present_posture_the_kept_one_whose_turn_from_the_objects_"
                                  "present_orientation_is_nearest_to_a_uniform_draw_none_kept_the_present_orientation_"
                                  "straight_up_or_down",
                          "motion_s": NEXT_GOAL_MOTION_S, "way_max_m": NEXT_GOAL_WAY_M, "turn_max_rad": NEXT_GOAL_TURN_RAD}}


__all__ = ["ARM_CLEARANCE_M", "BOX_M", "CANDIDATES", "FALLBACK_HEIGHT_M", "GoalBinding", "GoalSampler", "JOINT_RANGE_RAD",
           "NEXT_GOAL_MOTION_S", "NEXT_GOAL_TURN_RAD", "NEXT_GOAL_WAY_M", "OBJECT_CLEARANCE_M", "PALM_CLEARANCE_M",
           "TILT_MAX_RAD", "goal_pose_contract"]

"""Where the object has to go: the goal pose of the object as the networks read it.

Every episode has one goal, a full pose of the object (course/goal_pose.py). The group gives what is left to do, first for the
object in the axes of the robot base and then for the hand that carries it in the axes of the palm:

* the way of the object to the goal (3), of the origin of the frame the policy sees the object in, over GOAL_UNIT_M, and the
  turn left, the rotation that takes the object's orientation to the goal's (6);
* the way of the palm to where it is when the object is at the goal in the target grasp (3), over GOAL_UNIT_M, and the turn
  between the two (6).

A turn is the first two columns of its matrix minus the unit matrix's. So all columns are 0 at the goal, and none depends on the
axes the episode's policy frame gives the object. They enter the networks as they are, at these constant scales (no running
normalizer).

``object_goal`` holds the actor's reading: the object pose the estimator gives it, the measured palm. The goal goes through the
same episode frame as the object's pose (core/sensing/object_frame.py), so the errors vanish at the goal but for the sensing
errors; the bias of the camera is not in the goal. ``object_goal_true`` holds the same columns of the simulated state, for the
critic. One Warp launch each.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.utils.configclass import configclass

from manipulation.tasks.kestrel.core.kernels.launch import KernelLaunch
from manipulation.tasks.kestrel.core.sensing.object_frame import frame_pose
from manipulation.tasks.kestrel.core.sensing.sensor_model import get_sensor_model
from manipulation.tasks.kestrel.core.task_state.tracker import get_task_state

from ..course.tolerances import GOAL_UNIT_M

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

wp.init()

OBJECT_GOAL_KEY = "object_goal"
COLUMNS = tuple(name for body in ("object", "palm")
                for name in (*(f"{body}_{axis}" for axis in "xyz"),
                             *(f"{body}_rotation_{row}{column}" for column in range(2) for row in range(3))))


@wp.func
def _write(out: wp.array2d(dtype=float), n: int, first: int, value: wp.vec3):
    """Three columns; 0 where not finite."""
    for i in range(3):
        out[n, first + i] = wp.where(wp.isfinite(value[i]), value[i], 0.0)


@wp.func
def _write_turn(out: wp.array2d(dtype=float), n: int, first: int, turn: wp.quat):
    """Six columns: the first two of the matrix of ``turn`` minus the unit matrix's."""
    x = turn[0]
    y = turn[1]
    z = turn[2]
    w = turn[3]
    _write(out, n, first, wp.vec3(-2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)))
    _write(out, n, first + 3, wp.vec3(2.0 * (x * y - w * z), -2.0 * (x * x + z * z), 2.0 * (y * z + w * x)))


@wp.kernel
def _object_goal(object_pose: wp.array2d(dtype=float), goal_pose: wp.array2d(dtype=float), palm_pose: wp.array2d(dtype=float),
                 base_pose: wp.array2d(dtype=float), target_position: wp.array(dtype=wp.vec3),
                 target_rotation: wp.array(dtype=wp.quat), slots: wp.array(dtype=wp.int32), frame: wp.array(dtype=wp.int32),
                 offset: wp.array(dtype=wp.vec3), centroid: wp.array(dtype=wp.vec3), radius: wp.array(dtype=float),
                 rotations: wp.array(dtype=wp.quat), unit: float, out: wp.array2d(dtype=float)):
    """World poses (N, 7): the object's of its episode's frame, the goal's of the recorded frame, the palm's, the robot base's;
    ``target_position`` / ``target_rotation``: the palm of the target grasp in the recorded frame of the object."""
    n = wp.tid()
    goal_position, goal_rotation = frame_pose(goal_pose, n, slots, frame, offset, centroid, radius, rotations)
    now = wp.quat(object_pose[n, 3], object_pose[n, 4], object_pose[n, 5], object_pose[n, 6])
    base = wp.quat(base_pose[n, 3], base_pose[n, 4], base_pose[n, 5], base_pose[n, 6])
    to_base = wp.quat_inverse(base)
    way = goal_position - wp.vec3(object_pose[n, 0], object_pose[n, 1], object_pose[n, 2])
    _write(out, n, 0, wp.quat_rotate(to_base, way) / unit)
    _write_turn(out, n, 3, to_base * (goal_rotation * wp.quat_inverse(now)) * base)
    turn = wp.quat(goal_pose[n, 3], goal_pose[n, 4], goal_pose[n, 5], goal_pose[n, 6])
    place = wp.vec3(goal_pose[n, 0], goal_pose[n, 1], goal_pose[n, 2]) + wp.quat_rotate(turn, target_position[n])
    to_palm = wp.quat_inverse(wp.quat(palm_pose[n, 3], palm_pose[n, 4], palm_pose[n, 5], palm_pose[n, 6]))
    _write(out, n, 9, wp.quat_rotate(to_palm, place - wp.vec3(palm_pose[n, 0], palm_pose[n, 1], palm_pose[n, 2])) / unit)
    _write_turn(out, n, 12, to_palm * (turn * target_rotation[n]))


class ObjectGoalObservation(ManagerTermBase):
    """(N, 18) the module's columns."""

    COLUMNS = COLUMNS
    feature_dim = len(COLUMNS)

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._tracker = get_task_state(env)
        self._sensors = get_sensor_model(env)
        self._robot = env.scene["robot"]
        self._out = torch.zeros(env.num_envs, self.feature_dim, device=env.device)
        self._launch = KernelLaunch(_object_goal, env.device)

    def __call__(self, env: ManagerBasedEnv, measured: bool = True) -> torch.Tensor:
        tracker, sensors = self._tracker, self._sensors
        self._launch(len(self._out), (
            sensors.object_frame_pose_w(measured), tracker.lift.goal_pose_w, sensors.robot_state(measured).palm_pose_w,
            self._robot.data.root_link_pose_w.torch, tracker.final_target_palm_position_object,
            tracker.final_target_palm_quaternion_object, *sensors.object_frames.arguments(), GOAL_UNIT_M, self._out))
        return self._out


@configclass
class ObjectGoalObservationCfg(ObsGroup):
    goal = ObsTerm(func=ObjectGoalObservation)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


def object_goal_contract() -> dict:
    """The checkpoint's record of the group's encoding."""
    return {"kind": "the_way_and_the_turn_of_the_object_to_the_goal_pose_in_the_base_axes_then_those_of_the_palm_to_the_target_"
                    "grasp_at_the_goal_in_the_palm_axes",
            "columns": list(COLUMNS), "unit_m": GOAL_UNIT_M,
            "object_point": "the_origin_of_the_episodes_policy_frame_object_and_goal_alike",
            "rotation": "the_first_two_columns_of_the_matrix_minus_the_unit_matrixs",
            "actor": "the_estimators_object_pose_and_the_measured_palm_raw",
            "critic": "the_simulated_copy_object_goal_true_and_the_actors_columns_raw"}


__all__ = ["COLUMNS", "OBJECT_GOAL_KEY", "ObjectGoalObservation", "ObjectGoalObservationCfg", "object_goal_contract"]

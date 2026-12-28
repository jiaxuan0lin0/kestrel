"""How far each fingertip is from its place in the target grasp: an actor input that ``env.fingertip_error=true`` adds.

The success of a grasp is judged on the five distal pads (guidance/hand_nodes.py): the distance of each pad's centre from its
place in the reference grasp and the rotation of its link from its orientation there, both relative to the object. The policy
group holds everything these errors follow from - the measured joints, the object in the palm, the target palm pose and joints -
but only through the hand's forward kinematics. This group gives them directly. Per finger, thumb to pinky, in the palm frame:

* the way from the pad's centre to its place in the target grasp, 3 columns over POSITION_UNIT_M;
* the turn that brings its link to the target orientation, a rotation vector of at most pi, 3 columns in rad;
* the length of the way over POSITION_UNIT_M, and the angle of the turn in rad.

All columns are linear in the error and zero at the target. The running normalizer scales them like the actor's other inputs that
are live from the first step.

The hand and the object are the readings the actor's other groups use (hand_object_geometry.geometry_pose_reading): the measured
joints and palm, the perceived object. With ``measured=False`` the same term reads the simulated state, for a critic's copy
(true_policy_group). Three Warp launches per step: the forward kinematics of the measured hand and of the target grasp, and the
errors.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.utils.configclass import configclass

from manipulation.robots import H22_JOINT_NAMES, H22_PALM_BODY_NAME
from manipulation.tasks.kestrel.core.kernels.launch import KernelLaunch
from manipulation.tasks.kestrel.core.mdp.hand_object_geometry import geometry_pose_reading
from manipulation.tasks.kestrel.core.sensing.hand_kinematics import HandLinkKinematics
from manipulation.tasks.kestrel.core.sensing.sensor_model import get_sensor_model
from manipulation.tasks.kestrel.core.task_state.tracker import get_task_state

from ..guidance.hand_nodes import FINGERS, PAD_SEGMENT, load_hand_nodes

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

wp.init()

POSITION_UNIT_M = 0.1
# The columns of one finger; the group is (envs, fingers x columns), the fingers thumb to pinky.
FINGER_COLUMNS = ("way_x", "way_y", "way_z", "turn_x", "turn_y", "turn_z", "distance", "angle")


@wp.func
def _position(poses: wp.array3d(dtype=float), n: int, k: int):
    return wp.vec3(poses[n, k, 0], poses[n, k, 1], poses[n, k, 2])


@wp.func
def _rotation(poses: wp.array3d(dtype=float), n: int, k: int):
    return wp.quat(poses[n, k, 3], poses[n, k, 4], poses[n, k, 5], poses[n, k, 6])


@wp.kernel
def _fingertip_error(links: wp.array3d(dtype=float), objects: wp.array2d(dtype=float), targets: wp.array3d(dtype=float),
                     offset: wp.array(dtype=wp.vec3), unit: float, out: wp.array3d(dtype=float)):
    """Finger f of environment n. ``links`` (envs, fingers + 1, 7): the world poses of the pads' links, then the palm's;
    ``objects`` (envs, 7): the object's; ``targets`` (envs, fingers, 7): the pads' links in the target grasp, in the object
    frame; ``offset`` (fingers,): the pads' centres in their links."""
    n, f = wp.tid()
    to_palm = wp.quat_inverse(_rotation(links, n, offset.shape[0]))
    object_position = wp.vec3(objects[n, 0], objects[n, 1], objects[n, 2])
    object_rotation = wp.quat(objects[n, 3], objects[n, 4], objects[n, 5], objects[n, 6])
    link, target = _rotation(links, n, f), object_rotation * _rotation(targets, n, f)
    way = (object_position - _position(links, n, f) + wp.quat_rotate(object_rotation, _position(targets, n, f))
           + wp.quat_rotate(target, offset[f]) - wp.quat_rotate(link, offset[f]))
    way = wp.quat_rotate(to_palm, way) / unit
    turn = to_palm * target * wp.quat_inverse(to_palm * link)
    axis = wp.vec3(turn[0], turn[1], turn[2])
    sine = wp.length(axis)
    angle = 2.0 * wp.atan2(sine, wp.abs(turn[3]))
    if sine > 0.0:
        axis = axis * (wp.where(turn[3] < 0.0, -angle, angle) / sine)
    for k in range(3):
        out[n, f, k] = way[k]
        out[n, f, 3 + k] = axis[k]
    out[n, f, 6] = wp.length(way)
    out[n, f, 7] = angle


class FingertipErrorObservation(ManagerTermBase):
    """(N, 40) the module's columns, finger by finger."""

    COLUMNS = tuple(f"{finger}_{column}" for finger in FINGERS for column in FINGER_COLUMNS)

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._tracker = get_task_state(env)
        self._sensors = get_sensor_model(env)
        robot, device = env.scene["robot"], torch.device(env.device)
        nodes = load_hand_nodes(self._tracker.cfg.hand_nodes_path)
        pads = [k for k, segment in enumerate(nodes.segments) if segment == PAD_SEGMENT]
        links = [nodes.links[k] for k in pads]
        self._offset = torch.tensor(nodes.offsets_m[pads], dtype=torch.float32, device=device)
        self.kinematics = HandLinkKinematics(robot, [*links, H22_PALM_BODY_NAME], env.num_envs, device)
        self.target_kinematics = HandLinkKinematics(robot, links, env.num_envs, device)
        hand_joints, _ = robot.find_joints(list(H22_JOINT_NAMES), preserve_order=True)
        self._hand_joints = torch.tensor(list(hand_joints), dtype=torch.long, device=device)
        self._target_joints = torch.zeros(env.num_envs, robot.num_joints, device=device)
        self._launch = KernelLaunch(_fingertip_error, device)
        self._out = torch.zeros(env.num_envs, len(FINGERS), len(FINGER_COLUMNS), device=device)

    def __call__(self, env: ManagerBasedEnv, measured: bool = True) -> torch.Tensor:
        tracker = self._tracker
        links, obj = geometry_pose_reading(self._sensors, self.kinematics, measured)
        self._target_joints.index_copy_(1, self._hand_joints, tracker.final_target_hand_q)
        targets = self.target_kinematics(self._target_joints, torch.cat(
            (tracker.final_target_palm_position_object, tracker.final_target_palm_quaternion_object), -1))
        self._launch(tuple(self._out.shape[:2]), (links, obj, targets, self._offset, POSITION_UNIT_M, self._out))
        return self._out.flatten(1)


@configclass
class FingertipErrorObservationCfg(ObsGroup):
    error = ObsTerm(func=FingertipErrorObservation)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


def fingertip_error_contract() -> dict:
    """The checkpoint's record of the group's encoding."""
    return {"kind": "per_distal_pad_way_and_turn_to_its_pose_in_the_target_grasp_palm_frame_linear_zero_at_the_target",
            "position_unit_m": POSITION_UNIT_M,
            "pads": "the_graded_distal_pad_centres_and_link_orientations_of_hand_nodes",
            "poses": "forward_kinematics_of_the_measured_joints_on_the_measured_palm_the_perceived_object",
            "actor": "running_mean_std_own_columns", "critic": "none"}


__all__ = ["FINGER_COLUMNS", "FingertipErrorObservation", "FingertipErrorObservationCfg", "POSITION_UNIT_M",
           "fingertip_error_contract"]

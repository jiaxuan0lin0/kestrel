"""The hand of the target grasp at the object's surface, ``target_hand_geometry``: for the actor and the critic, whose surface
tokens (core/rl/model/surface_tokens.py) read the surface where the hand is and where it should be.

The 18 hand keypoints of hand_object_geometry.py with the hand in the environment's target grasp - the target joints on the target
palm pose, both given in the object's recorded frame - and the exact 8 nearest points of the object's cloud at each of the three
levels. Nothing in it is measured and nothing changes within an episode, so there is one group for both roles. Its 272 columns:

* [0, 216): the 432 point ids, packed as in the snapshot (shape/point_tokens.py);
* [216, 270): the 18 target keypoints in the object frame, metres, float32;
* [270]: the object's registration (catalog slot) and
* [271]: the index of the episode's object frame (core/sensing/object_frame.py), both as the bit pattern ``0x3F800000 | value``.

A role's snapshot adds what changes: the palm <- object rotation. The keypoints and the points are computed when an environment's
target or object changes, whatever changed it (a reset, a pool's restore): every call compares the target with the one last
computed. Three launches per step, without a host read: the comparison, the forward kinematics, and the search, whose threads end at
once where nothing changed.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.utils.configclass import configclass

from manipulation.robots import H22_JOINT_NAMES
from manipulation.tasks.kestrel.core.kernels.launch import KernelLaunch
from manipulation.tasks.kestrel.core.mdp.hand_object_geometry import (
    HAND_OBJECT_TOKENS_NORMALIZATION,
    hand_object_token_table,
)
from manipulation.tasks.kestrel.core.scene.object_catalog import object_catalog
from manipulation.tasks.kestrel.core.sensing.hand_kinematics import HandLinkKinematics
from manipulation.tasks.kestrel.core.sensing.sensor_model import get_sensor_model
from manipulation.tasks.kestrel.core.task_state.tracker import get_task_state
from manipulation.tasks.kestrel.shape.keypoints import USD_KEYPOINTS_PATH, load_hand_keypoints
from manipulation.tasks.kestrel.shape.point_tokens import (
    KEYPOINT_COLUMN,
    LEVELS,
    QUATERNION_COLUMN,
    _nearest8,
    snapshot_columns,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False, "fast_math": False})

TARGET_HAND_GEOMETRY_KEY = "target_hand_geometry"
TARGET_REGISTRATION_COLUMN = QUATERNION_COLUMN                              # 270
TARGET_FRAME_COLUMN = TARGET_REGISTRATION_COLUMN + 1                        # 271
TARGET_WIDTH = TARGET_FRAME_COLUMN + 1                                      # 272


@wp.kernel
def _present_target(position: wp.array(dtype=wp.vec3), quaternion: wp.array(dtype=wp.quat), joints: wp.array2d(dtype=float),
                    slots: wp.array(dtype=wp.int32), frame: wp.array(dtype=wp.int32), seen: wp.array2d(dtype=float),
                    changed: wp.array(dtype=wp.int32), palm: wp.array2d(dtype=float), out: wp.array2d(dtype=wp.int32)):
    """The palm poses (N, 7) of the present targets, the object's and the frame's columns, and whether an environment's target or
    object is another than the one ``seen`` holds: (N, 7 + joints) the palm pose and joints last computed; the object's column."""
    n = wp.tid()
    for k in range(3):
        palm[n, k] = position[n][k]
    for k in range(4):
        palm[n, 3 + k] = quaternion[n][k]
    slot = 0x3F800000 | slots[n]
    differs = wp.where(out[n, 270] != slot, 1, 0)
    for k in range(7):
        differs = wp.where(seen[n, k] == palm[n, k], differs, 1)
        seen[n, k] = palm[n, k]
    for k in range(joints.shape[1]):
        differs = wp.where(seen[n, 7 + k] == joints[n, k], differs, 1)
        seen[n, 7 + k] = joints[n, k]
    changed[n] = differs
    out[n, 270] = slot
    out[n, 271] = 0x3F800000 | frame[n]


@wp.kernel
def _target_keypoints(changed: wp.array(dtype=wp.int32), links: wp.array3d(dtype=float), slots: wp.array(dtype=wp.int32),
                      keypoint_link: wp.array(dtype=wp.int32), keypoint_offset: wp.array(dtype=wp.vec3),
                      scale: wp.array(dtype=float), points: wp.array2d(dtype=wp.vec3), order: wp.array2d(dtype=wp.int16),
                      lower: wp.array2d(dtype=wp.vec3), upper: wp.array2d(dtype=wp.vec3), out_int: wp.array2d(dtype=wp.int32),
                      out_float: wp.array2d(dtype=float)):
    """Keypoint k and its nearest points of one level where the target changed. ``links`` (N, links, 7): the target hand's link
    poses in the object frame."""
    n, k, level = wp.tid()
    if changed[n] == 0:
        return
    b = keypoint_link[k]
    turn = wp.quat(links[n, b, 3], links[n, b, 4], links[n, b, 5], links[n, b, 6])
    x = wp.vec3(links[n, b, 0], links[n, b, 1], links[n, b, 2]) + wp.quat_rotate(turn, keypoint_offset[k])
    slot = slots[n]
    ids = _nearest8(x, slot, scale[slot], level, points, order, lower, upper)
    base = (k * 24 + level * 8) // 2
    for j in range(4):
        out_int[n, base + j] = 0x3F800000 | (ids[2 * j + 1] << 11) | ids[2 * j]
    if level == 0:
        for j in range(3):
            out_float[n, 216 + 3 * k + j] = x[j]


class TargetHandGeometryObservation(ManagerTermBase):
    """(N, 272) the module's columns of every environment's present target."""

    NORMALIZATION = HAND_OBJECT_TOKENS_NORMALIZATION

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        names, links, offsets = load_hand_keypoints(getattr(env.cfg, "hand_keypoints_path", str(USD_KEYPOINTS_PATH)))
        self.COLUMNS = snapshot_columns(names)[:KEYPOINT_COLUMN + 3 * len(names)] + ("object_registration", "object_frame")
        self._tracker = get_task_state(env)
        self._sensors = get_sensor_model(env)
        self._slots = object_catalog(env).global_env_object_index_int32
        self.tokens = hand_object_token_table(env)
        robot, device, count = env.scene["robot"], torch.device(env.device), env.num_envs
        self.kinematics = HandLinkKinematics(robot, sorted(set(links)), count, device)
        self._keypoint_link = torch.tensor([self.kinematics.links.index(link) for link in links], dtype=torch.int32,
                                           device=device)
        self._keypoint_offset = torch.tensor(np.asarray(offsets), dtype=torch.float32, device=device)
        hand_joints, _ = robot.find_joints(list(H22_JOINT_NAMES), preserve_order=True)
        self._hand_joints = torch.tensor(list(hand_joints), dtype=torch.long, device=device)
        self._joints = torch.zeros(count, robot.num_joints, device=device)
        self._palm = torch.zeros(count, 7, device=device)
        self._seen = torch.full((count, 7 + len(H22_JOINT_NAMES)), torch.nan, device=device)
        self._changed = torch.zeros(count, dtype=torch.int32, device=device)
        self._out = torch.zeros(count, TARGET_WIDTH, device=device)
        self._bits = self._out.view(torch.int32)
        self._present, self._search = KernelLaunch(_present_target, device), KernelLaunch(_target_keypoints, device)

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        tracker, table, count = self._tracker, self.tokens, len(self._out)
        self._present(count, (
            tracker.final_target_palm_position_object, tracker.final_target_palm_quaternion_object, tracker.final_target_hand_q,
            self._slots, self._sensors.object_frame, self._seen, self._changed, self._palm, self._bits))
        self._joints.index_copy_(1, self._hand_joints, tracker.final_target_hand_q)
        links = self.kinematics(self._joints, self._palm)
        self._search((count, len(self._keypoint_link), LEVELS), (
            self._changed, links, self._slots, self._keypoint_link, self._keypoint_offset, table.scales, table.points,
            table.order, table.lower, table.upper, self._bits, self._out))
        return self._out


@configclass
class TargetHandGeometryObservationCfg(ObsGroup):
    geometry = ObsTerm(func=TargetHandGeometryObservation)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


def target_hand_geometry_contract() -> dict:
    """The checkpoint's record of the group's encoding."""
    return {"kind": "the_hand_keypoints_in_the_target_grasp_and_their_nearest_surface_points_object_frame",
            "columns": "216_packed_point_id_pairs_and_54_keypoints_as_in_the_snapshot_1_registration_1_object_frame_index",
            "width": TARGET_WIDTH, "normalization": HAND_OBJECT_TOKENS_NORMALIZATION, "roles": ["actor", "critic"]}


__all__ = [
    "TARGET_FRAME_COLUMN",
    "TARGET_HAND_GEOMETRY_KEY",
    "TARGET_REGISTRATION_COLUMN",
    "TARGET_WIDTH",
    "TargetHandGeometryObservation",
    "TargetHandGeometryObservationCfg",
    "target_hand_geometry_contract",
]

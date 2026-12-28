"""The frame in which the policy sees its object.

The axes of a mesh are the choice of whoever made it, and so is its origin. A policy that always sees its training objects in
those frames can learn them by heart, and a new object comes with other ones. The policy therefore sees each episode's object in
a frame of its own, drawn at the reset with the other sensing draws (sensor_model.SensorModelAction):

* axes: one of the K rotations of the shape table (shape/policy_table.py), uniform over SO(3); the shape code is the one encoded
  in these axes;
* origin: the centroid of the object's surface, a rule that needs no axes, with the error a reconstructed surface makes: an
  offset in a random direction, its length uniform in [0, ``object_origin_offset``] of the object's radius;
* size: the radius about the centroid times an error factor, uniform in 1 +- ``object_size_error``.

Everything the policy reads in the object's frame passes through :class:`ObjectFrames`: the object's pose (then expressed in the
palm and in the robot base), the target palm pose in the object frame and the shape input. The task itself - physics, rewards,
errors, terminations, the target tables, the surface points near the fingers - keeps the recorded frame of the mesh. The
object's goal pose passes through ``frame_pose`` too (task/mdp/object_goal.py), with the same frame as the pose: at the goal
the two agree.

With the rotation Q of the frame and its origin o in the recorded frame, a recorded pose (p, R) of the object becomes
(p + R o, R Q^T), and a pose (t, S) given in the recorded object frame becomes (Q (t - o), Q S): the product of the two, the
target palm pose in the world, does not change.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from .sensor_model import SensorModelAction

wp.init()


@wp.func
def _origin(slot: int, n: int, offset: wp.array(dtype=wp.vec3), centroid: wp.array(dtype=wp.vec3),
            radius: wp.array(dtype=float)):
    """The origin of environment n's frame in the recorded frame of its object [m]."""
    return centroid[slot] + radius[slot] * offset[n]


@wp.func
def frame_pose(pose: wp.array2d(dtype=float), n: int, slots: wp.array(dtype=wp.int32), frame: wp.array(dtype=wp.int32),
               offset: wp.array(dtype=wp.vec3), centroid: wp.array(dtype=wp.vec3), radius: wp.array(dtype=float),
               rotations: wp.array(dtype=wp.quat)):
    """The pose ``pose[n]`` of the object's recorded frame as the pose of its episode's frame (position, quaternion)."""
    turn = wp.quat(pose[n, 3], pose[n, 4], pose[n, 5], pose[n, 6])
    p = wp.vec3(pose[n, 0], pose[n, 1], pose[n, 2]) + wp.quat_rotate(turn, _origin(slots[n], n, offset, centroid, radius))
    return p, turn * wp.quat_inverse(rotations[frame[n]])


@wp.kernel
def _object_pose(pose: wp.array2d(dtype=float), slots: wp.array(dtype=wp.int32), frame: wp.array(dtype=wp.int32),
                 offset: wp.array(dtype=wp.vec3), centroid: wp.array(dtype=wp.vec3), radius: wp.array(dtype=float),
                 rotations: wp.array(dtype=wp.quat), out: wp.array2d(dtype=float)):
    n = wp.tid()
    p, q = frame_pose(pose, n, slots, frame, offset, centroid, radius, rotations)
    for k in range(3):
        out[n, k] = p[k]
    for k in range(4):
        out[n, 3 + k] = q[k]


@wp.kernel
def _pose_in_object(position: wp.array(dtype=wp.vec3), quaternion: wp.array(dtype=wp.quat), slots: wp.array(dtype=wp.int32),
                    frame: wp.array(dtype=wp.int32), offset: wp.array(dtype=wp.vec3), centroid: wp.array(dtype=wp.vec3),
                    radius: wp.array(dtype=float), rotations: wp.array(dtype=wp.quat), out: wp.array2d(dtype=float)):
    n = wp.tid()
    turn = rotations[frame[n]]
    p = wp.quat_rotate(turn, position[n] - _origin(slots[n], n, offset, centroid, radius))
    q = turn * quaternion[n]
    for k in range(3):
        out[n, k] = p[k]
    for k in range(4):
        out[n, 3 + k] = q[k]


@wp.kernel
def _shape_input(slots: wp.array(dtype=wp.int32), frame: wp.array(dtype=wp.int32), factor: wp.array(dtype=float),
                 codes: wp.array3d(dtype=float), code_row: wp.array(dtype=wp.int32), radius: wp.array(dtype=float),
                 mean: float, std: float, out: wp.array2d(dtype=float)):
    n = wp.tid()
    slot = slots[n]
    width = codes.shape[2]
    for j in range(width):
        out[n, j] = codes[code_row[slot], frame[n], j]
    out[n, width] = (radius[slot] * factor[n] - mean) / std


class ObjectFrames:
    """The poses and the shape input of every environment's object in its episode's frame, one launch each into a persistent
    buffer. The frames are the sensor model's per-environment draws (``object_frame``, ``object_origin_offset``,
    ``object_size_factor``), the objects the catalog's live index."""

    def __init__(self, env: ManagerBasedEnv, sensors: SensorModelAction) -> None:
        from isaaclab.utils.math import quat_from_matrix

        from manipulation.tasks.kestrel.core.kernels.launch import KernelLaunch
        from manipulation.tasks.kestrel.core.mdp.object_shape import policy_shape_table
        from manipulation.tasks.kestrel.core.scene.object_catalog import object_catalog

        self.table = policy_shape_table(env)
        self._rotations = quat_from_matrix(self.table.rotations).contiguous()
        if not bool(torch.isfinite(self._rotations).all()):
            raise ValueError(f"{self.table.path} holds a matrix that is no rotation.")
        self._sensors = sensors
        self._slots = object_catalog(env).global_env_object_index_int32
        self._device = torch.device(env.device)
        if self._slots.device != self.table.codes.device:
            raise ValueError("The shape table and the object catalog must be on one device.")
        n = len(self._slots)
        self._poses = {measured: torch.zeros(n, 7, device=self._device) for measured in (True, False)}
        self._target = torch.zeros(n, 7, device=self._device)
        self._shape = torch.zeros(n, len(self.table.columns), device=self._device)
        self._launch = {kernel: KernelLaunch(kernel, self._device) for kernel in (_object_pose, _pose_in_object, _shape_input)}

    @property
    def count(self) -> int:
        """K, the frames an episode is drawn from."""
        return self.table.frames

    def arguments(self) -> tuple:
        """The kernel arguments of ``frame_pose`` after the pose and the environment."""
        sensors, table = self._sensors, self.table
        return (self._slots, sensors.object_frame, sensors.object_origin_offset, table.centroid_m, table.radius_m,
                self._rotations)

    def object_pose(self, pose_w: torch.Tensor, measured: bool) -> torch.Tensor:
        """(N, 7) the recorded world poses ``pose_w`` (N, 7) of the objects as poses of their episode's frames."""
        out = self._poses[measured]
        self._launch[_object_pose](len(out), (pose_w, *self.arguments(), out))
        return out

    def pose_in_object(self, position: torch.Tensor, quaternion: torch.Tensor) -> torch.Tensor:
        """(N, 7) poses given in the objects' recorded frames, (N, 3) and (N, 4), in their episode's frames."""
        self._launch[_pose_in_object](len(self._target), (position, quaternion, *self.arguments(), self._target))
        return self._target

    def shape_input(self) -> torch.Tensor:
        """(N, width + 1) the shape code of every object in its episode's frame and its standardized radius."""
        table, sensors = self.table, self._sensors
        self._launch[_shape_input](len(self._shape), (
            self._slots, sensors.object_frame, sensors.object_size_factor, table.codes, table.code_row, table.radius_m,
            table.size_mean, table.size_std, self._shape))
        return self._shape


__all__ = ["ObjectFrames"]

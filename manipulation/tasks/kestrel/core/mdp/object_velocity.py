"""The critic's view of how its object moves: the simulated velocity in the FR3 base frame, linear (of the point whose position
the critic reads: the origin of the frame the policy sees the object in, core/sensing/object_frame.py) and angular.

Each vector is divided by one constant, the same for every axis, state and speed, with no upper bound: the columns add,
subtract and turn like velocities, and the object's minus the palm's is the slip in the hand. (asinh, tanh or a bound would
make the scale depend on the speed; asinh per axis turns the vectors by 11 deg in the median, up to 32.) In 47,000 training
states the longest vectors were 1.05 m/s and 57 rad/s: 5 and 19 in these units, no more than the normalized columns reach.
The actor never reads it."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.utils.configclass import configclass

from ..kernels.launch import KernelLaunch
from ..sensing.sensor_model import get_sensor_model

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

wp.init()

OBJECT_VELOCITY_KEY = "object_velocity"
OBJECT_VELOCITY_COLUMNS = (*(f"linear_{axis}_base" for axis in "xyz"), *(f"angular_{axis}_base" for axis in "xyz"))
OBJECT_VELOCITY_DIM = len(OBJECT_VELOCITY_COLUMNS)
OBJECT_LINEAR_VELOCITY_SCALE_M_S = 0.2
OBJECT_ANGULAR_VELOCITY_SCALE_RAD_S = 3.0


@wp.kernel
def _object_velocity(base: wp.array2d(dtype=float), link: wp.array2d(dtype=float), velocity: wp.array2d(dtype=float),
                     frame: wp.array2d(dtype=float), linear_scale: float, angular_scale: float,
                     out: wp.array2d(dtype=float)):
    """``velocity`` (N, 6): of the object's link origin (``link``) in the world; the base does not move."""
    n = wp.tid()
    arm = wp.vec3(frame[n, 0] - link[n, 0], frame[n, 1] - link[n, 1], frame[n, 2] - link[n, 2])
    w = wp.vec3(velocity[n, 3], velocity[n, 4], velocity[n, 5])
    v = wp.vec3(velocity[n, 0], velocity[n, 1], velocity[n, 2]) + wp.cross(w, arm)
    turn = wp.quat(base[n, 3], base[n, 4], base[n, 5], base[n, 6])
    v = wp.quat_rotate_inv(turn, v) / linear_scale
    w = wp.quat_rotate_inv(turn, w) / angular_scale
    for k in range(3):
        out[n, k] = v[k]
        out[n, 3 + k] = w[k]


class ObjectVelocityObservation(ManagerTermBase):
    """(N, 6) OBJECT_VELOCITY_COLUMNS of the simulated state."""

    feature_dim = OBJECT_VELOCITY_DIM
    COLUMNS = OBJECT_VELOCITY_COLUMNS

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._robot, self._object = env.scene["robot"], env.scene["object"]
        self._sensors = get_sensor_model(env)
        self._velocity = torch.zeros(env.num_envs, OBJECT_VELOCITY_DIM, device=env.device)
        self._launch = KernelLaunch(_object_velocity, env.device)

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        del env
        data = self._object.data
        self._launch(len(self._velocity), (
            self._robot.data.root_link_pose_w.torch, data.root_link_pose_w.torch, data.root_link_vel_w.torch,
            self._sensors.object_frame_pose_w(False), OBJECT_LINEAR_VELOCITY_SCALE_M_S,
            OBJECT_ANGULAR_VELOCITY_SCALE_RAD_S, self._velocity))
        return self._velocity


@configclass
class ObjectVelocityCfg(ObsGroup):
    velocity = ObsTerm(func=ObjectVelocityObservation)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


__all__ = ["OBJECT_ANGULAR_VELOCITY_SCALE_RAD_S", "OBJECT_LINEAR_VELOCITY_SCALE_M_S", "OBJECT_VELOCITY_COLUMNS",
           "OBJECT_VELOCITY_DIM", "OBJECT_VELOCITY_KEY", "ObjectVelocityCfg",
           "ObjectVelocityObservation"]

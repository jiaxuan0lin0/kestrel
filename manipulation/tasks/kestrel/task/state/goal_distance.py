"""How far the object is from its goal pose: the two errors the lift's rows, its progress, its metrics and the critic read.

* The position error p [m]: the way of the centroid of the object's surface (shape/policy_table.py: metres in the recorded
  frame of the mesh) to its place at the goal.
* The rotation error r [rad]: the angle of the turn that is left between the object's orientation and the goal's, 0 .. pi.

Neither depends on the origin or the axes of the mesh, and the episode's policy frame (core/sensing/object_frame.py), whose
origin the actor reads, has no part in them.

``goal_errors`` is the one expression of both: the kernels that hold the object's pose - the lift's tick, the ladder's boundary,
the best-so-far progress - call it at the pose they read, and task_state.object_goal_error is its launch for every other
reader."""

from __future__ import annotations

import torch
import warp as wp

from manipulation.tasks.kestrel.core.kernels.launch import KernelLaunch

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.func
def _rotation_matrix(q: wp.quat):
    x = q[0]
    y = q[1]
    z = q[2]
    w = q[3]
    return wp.mat33(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y),
                    2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
                    2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y))


@wp.func
def centroid_way(pose: wp.array2d(dtype=float), goal: wp.array2d(dtype=float), centre: wp.vec3, n: int):
    """The length of the way of the point ``centre`` of the object's frame to its place at the goal."""
    turn = (_rotation_matrix(wp.quat(goal[n, 3], goal[n, 4], goal[n, 5], goal[n, 6]))
            - _rotation_matrix(wp.quat(pose[n, 3], pose[n, 4], pose[n, 5], pose[n, 6])))
    square = float(0.0)
    for i in range(3):
        way = (goal[n, i] - pose[n, i]) + (turn[i, 0] * centre[0] + turn[i, 1] * centre[1] + turn[i, 2] * centre[2])
        square = square + way * way
    return wp.sqrt(square)


@wp.func
def turn_left(pose: wp.array2d(dtype=float), goal: wp.array2d(dtype=float), n: int):
    """The angle of the goal's orientation times the inverse of the present one, from the lengths of the product's vector part
    and scalar part: exact near 0, where the scalar part alone is not. The arc tangent is taken in double precision, so that
    torch's rounds to the same float32."""
    a = wp.quat(goal[n, 3], goal[n, 4], goal[n, 5], goal[n, 6])
    b = wp.quat(pose[n, 3], pose[n, 4], pose[n, 5], pose[n, 6])
    x = (a[0] * b[3] - a[3] * b[0]) + (a[2] * b[1] - a[1] * b[2])
    y = (a[1] * b[3] - a[3] * b[1]) + (a[0] * b[2] - a[2] * b[0])
    z = (a[2] * b[3] - a[3] * b[2]) + (a[1] * b[0] - a[0] * b[1])
    w = a[3] * b[3] + a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    vector = wp.sqrt(x * x + y * y + z * z)
    return wp.float32(wp.float64(2.0) * wp.atan2(wp.float64(vector), wp.float64(wp.abs(w))))


@wp.func
def goal_errors(pose: wp.array2d(dtype=float), goal: wp.array2d(dtype=float), slot: wp.array(dtype=wp.int32),
                centroid: wp.array(dtype=wp.vec3), n: int):
    """(p [m], r [rad]) of environment n's object at the root pose ``pose`` from ``goal``, both (N, 7) world poses of its
    recorded frame (position, xyzw). NaN propagates."""
    return wp.vec2(centroid_way(pose, goal, centroid[slot[n]], n), turn_left(pose, goal, n))


def _matrix(q: torch.Tensor) -> tuple:
    x, y, z, w = q.unbind(-1)
    return ((1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)),
            (2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)),
            (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)))


def _length(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """The root rounded correctly, as the kernels' is (torch's own on the CPU may be one bit off)."""
    square = x * x + y * y + z * z
    return torch.sqrt(square.double()).to(square.dtype)


def goal_errors_reference(pose: torch.Tensor, goal: torch.Tensor, slot: torch.Tensor, centroid: torch.Tensor) -> torch.Tensor:
    """``goal_errors`` of every environment in torch, (N, 2), the same operations in the same order."""
    now, then = _matrix(pose[:, 3:7]), _matrix(goal[:, 3:7])
    centre = centroid[slot.long()].unbind(-1)
    way = []
    for i in range(3):
        turn = [b - a for a, b in zip(now[i], then[i])]
        way.append((goal[:, i] - pose[:, i]) + (turn[0] * centre[0] + turn[1] * centre[1] + turn[2] * centre[2]))
    a, b = goal[:, 3:7].unbind(-1), pose[:, 3:7].unbind(-1)
    vector = _length((a[0] * b[3] - a[3] * b[0]) + (a[2] * b[1] - a[1] * b[2]),
                     (a[1] * b[3] - a[3] * b[1]) + (a[0] * b[2] - a[2] * b[0]),
                     (a[2] * b[3] - a[3] * b[2]) + (a[1] * b[0] - a[0] * b[1]))
    scalar = a[3] * b[3] + a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    turn = 2.0 * torch.atan2(vector.double(), scalar.abs().double())
    return torch.stack((_length(*way), turn.to(vector.dtype)), -1)


@wp.kernel
def _goal_errors(pose: wp.array2d(dtype=float), goal: wp.array2d(dtype=float), slot: wp.array(dtype=wp.int32),
                 centroid: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec2)):
    n = wp.tid()
    out[n] = goal_errors(pose, goal, slot, centroid, n)


class GoalErrors:
    """``slot`` (N,) int32, every environment's row (the catalog's live index: a reset's object swap changes it) of
    ``centroid_m`` (C, 3) float32; both are the kernels' arguments. A call launches into one persistent buffer."""

    def __init__(self, slot: torch.Tensor, centroid_m: torch.Tensor) -> None:
        self.slot, self.centroid_m = slot, centroid_m
        self._out = torch.zeros(len(slot), 2, device=slot.device)
        self._launch = KernelLaunch(_goal_errors, slot.device)

    def __call__(self, pose: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """(N, 2) the errors (p [m], r [rad]) of the root poses ``pose`` (N, 7) from the goals ``goal`` (N, 7), valid until the
        next call."""
        self._launch(len(self._out), (pose, goal, self.slot, self.centroid_m, self._out))
        return self._out


__all__ = ["GoalErrors", "goal_errors", "goal_errors_reference"]

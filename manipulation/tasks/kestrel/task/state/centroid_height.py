"""The height the lift judges: the world z of the centroid of the object's surface.

The centroid is the shape table's (shape/policy_table.py: metres in the recorded frame of the mesh, no axes needed to define it),
carried by the simulated root pose and without the origin error of the episode's policy frame (core/sensing/object_frame.py,
whose origin the actor reads). ``centroid_height`` is the one expression of it: the kernels that hold the object's pose - the
lift's tick, the ladder's boundary, the best-so-far progress - call it at the pose they read, and
task_state.lift_object_height_m is its launch for every other reader."""

from __future__ import annotations

import torch
import warp as wp

from manipulation.tasks.kestrel.core.kernels.launch import KernelLaunch

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.func
def centroid_height(pose: wp.array2d(dtype=float), slot: wp.array(dtype=wp.int32), centroid: wp.array(dtype=wp.vec3), n: int):
    """The world z [m] of the centroid of environment n's object at the root pose ``pose`` (N, 7: position, xyzw)."""
    x = pose[n, 3]
    y = pose[n, 4]
    z = pose[n, 5]
    w = pose[n, 6]
    c = centroid[slot[n]]
    # The third row of the rotation times the centroid.
    return pose[n, 2] + (2.0 * (x * z - w * y) * c[0] + 2.0 * (y * z + w * x) * c[1] + (1.0 - 2.0 * (x * x + y * y)) * c[2])


def centroid_height_reference(pose: torch.Tensor, slot: torch.Tensor, centroid: torch.Tensor) -> torch.Tensor:
    """``centroid_height`` of every environment in torch, the same operations in the same order."""
    x, y, z, w = pose[:, 3:7].unbind(-1)
    a, b, c = centroid[slot.long()].unbind(-1)
    return pose[:, 2] + (2.0 * (x * z - w * y) * a + 2.0 * (y * z + w * x) * b + (1.0 - 2.0 * (x * x + y * y)) * c)


@wp.kernel
def _centroid_heights(pose: wp.array2d(dtype=float), slot: wp.array(dtype=wp.int32), centroid: wp.array(dtype=wp.vec3),
                      out: wp.array(dtype=float)):
    n = wp.tid()
    out[n] = centroid_height(pose, slot, centroid, n)


class CentroidHeight:
    """``slot`` (N,) int32, every environment's row (the catalog's live index: a reset's object swap changes it) of
    ``centroid_m`` (C, 3) float32; both are the kernels' arguments. A call launches into one persistent buffer."""

    def __init__(self, slot: torch.Tensor, centroid_m: torch.Tensor) -> None:
        self.slot, self.centroid_m = slot, centroid_m
        self._out = torch.zeros(len(slot), device=slot.device)
        self._launch = KernelLaunch(_centroid_heights, slot.device)

    def __call__(self, pose: torch.Tensor) -> torch.Tensor:
        """(N,) the heights [m] at the root poses ``pose`` (N, 7), valid until the next call."""
        self._launch(len(self._out), (pose, self.slot, self.centroid_m, self._out))
        return self._out


__all__ = ["CentroidHeight", "centroid_height", "centroid_height_reference"]

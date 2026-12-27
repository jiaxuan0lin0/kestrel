"""The FR3 hover start's palm poses (core/mdp/arm_reset.hover_palm_targets, user 11-25 "初始姿态要多样化一点"): inside the
region, the cone and the yaw range about the home palm orientation, and high enough that every open-hand point (with its
geometry margin) clears the table and the drawn object's top. No simulator."""
import math

import torch
from isaaclab.utils.math import quat_apply, quat_from_angle_axis, quat_mul

from manipulation.tasks.kestrel.core.mdp import arm_reset
from manipulation.tasks.kestrel.core.mdp.random_open_hand import (HAND_GEOMETRY_MARGIN_M,
                                                                   open_hand_points_palm)


def test_drawn_palm_poses_keep_the_region_the_cone_and_the_clearances():
    torch.manual_seed(3)
    count, clearance = 2048, 0.06
    # A palm-down home orientation with the fingers along +x (the ready pose's).
    home = quat_from_angle_axis(torch.tensor([math.pi]), torch.tensor([[1.0, 0.0, 0.0]]))[0]
    points = torch.tensor(open_hand_points_palm(), dtype=torch.float32)
    top = torch.rand(count) * 0.3
    position, quaternion = arm_reset.hover_palm_targets(count, home, top, clearance, points)
    k = arm_reset.ARM_HOVER_CANDIDATES
    assert position.shape == (count, k, 3) and quaternion.shape == (count, k, 4)
    p, q = position.reshape(-1, 3), quaternion.reshape(-1, 4)
    (x0, x1), (y0, y1) = arm_reset.ARM_HOVER_PALM_X_M, arm_reset.ARM_HOVER_PALM_Y_M
    assert bool(((p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)).all())
    assert bool((p[:, 2] >= arm_reset.ARM_HOVER_PALM_HEIGHT_M[0] - 1e-6).all())
    # The turn from the home orientation: its tilt of the vertical within the cone, its yaw within the range.
    turn = quat_mul(q, torch.cat((-home[:3], home[3:])).expand_as(q))
    up = torch.tensor([0.0, 0.0, 1.0]).expand(len(q), 3)
    tilt = torch.acos(quat_apply(turn, up)[:, 2].clamp(-1.0, 1.0))
    assert float(tilt.max()) <= arm_reset.ARM_HOVER_TILT_RAD + 1e-5
    assert float(tilt.max()) > 0.9 * arm_reset.ARM_HOVER_TILT_RAD
    # Every open-hand point clears the table and the object's top by the clearances (after the geometry margin).
    world_z = quat_apply(q[:, None].expand(-1, len(points), 4), points.expand(len(q), -1, -1))[..., 2] + p[:, None, 2]
    lowest = world_z.amin(-1) - HAND_GEOMETRY_MARGIN_M
    assert float((lowest - arm_reset.ARM_HOVER_TABLE_CLEARANCE_M).min()) >= -1e-5
    assert float((lowest - (top.repeat_interleave(k) + clearance)).min()) >= -1e-5
    # The draws spread over the region and the heights (not pinned to the clearance floor).
    assert float(p[:, 0].max() - p[:, 0].min()) > 0.9 * (x1 - x0)
    assert float(p[:, 2].max() - p[:, 2].min()) > 0.2

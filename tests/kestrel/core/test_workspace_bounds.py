from __future__ import annotations
import math
from types import SimpleNamespace
import pytest
import torch
from manipulation.tasks.kestrel.core.mdp.terminations import (
    object_out_of_bounds,
)
from manipulation.tasks.kestrel.core.scene.scene_cfg import TabletopSceneCfg


def _table_footprint_xy():
    """Axis-aligned x and y extent of the scene's table top in the environment frame."""
    table = TabletopSceneCfg(num_envs=1, env_spacing=2.0).table
    size_x, size_y, _ = table.spawn.size
    qx, qy, qz, qw = table.init_state.rot
    assert qx == 0.0 and qy == 0.0, "the footprint below assumes a pure yaw"
    yaw = 2.0 * math.atan2(qz, qw)
    half_x = abs(math.cos(yaw)) * size_x / 2 + abs(math.sin(yaw)) * size_y / 2
    half_y = abs(math.sin(yaw)) * size_x / 2 + abs(math.cos(yaw)) * size_y / 2
    center_x, center_y, _ = table.init_state.pos
    return (
        (center_x - half_x, center_x + half_x),
        (center_y - half_y, center_y + half_y),
    )


def test_an_object_above_the_table_stays_in_and_one_past_its_edge_is_out():

    class Scene(dict):
        pass

    local = torch.tensor(
        [
            [-0.2, 0.0, 0.06],
            [0.44, 0.59, 0.06],
            [-0.46, 0.0, 0.06],
            [0.46, 0.0, 0.06],
            [0.0, -0.61, 0.06],
            [0.0, 0.0, -0.03],
        ]
    )
    origins = torch.tensor([[2.0, -1.0, 0.5]]).repeat(len(local), 1)
    pose = torch.zeros(len(local), 7)
    pose[:, :3] = origins + local
    pose[:, 6] = 1.0
    scene = Scene(
        object=SimpleNamespace(
            data=SimpleNamespace(root_link_pose_w=SimpleNamespace(torch=pose))
        )
    )
    scene.env_origins = origins
    x_bounds, y_bounds = _table_footprint_xy()
    params = dict(
        minimum_center_z_m=-0.02,
        workspace_x_bounds_m=x_bounds,
        workspace_y_bounds_m=y_bounds,
    )
    outside = object_out_of_bounds(SimpleNamespace(scene=scene), **params)
    assert outside.tolist() == [False, False, True, True, True, True]


def test_kestrel_bounds_are_the_box_table_footprint_and_the_fr3_base_is_off_the_table():
    """The FR3-mounted cell: the box table (unchanged, the table top at z = 0), its out-of-bounds box the footprint
    expanded by 0.20 m on every side (the user 11-27: x -0.45 .. 0.50, y -0.55 .. 0.55), and the FR3 base (with its
    pedestal) behind the table's near edge."""
    from manipulation.robots import FR3_BASE_POSITION_M
    from manipulation.tasks.kestrel.core.scene.scene_cfg import ArmTabletopSceneCfg
    from manipulation.tasks.kestrel.task.env_cfg import KestrelEnvCfg

    scene = ArmTabletopSceneCfg(num_envs=1, env_spacing=2.0)
    size_x, size_y, size_z = scene.table.spawn.size
    center_x, center_y, center_z = scene.table.init_state.pos
    assert tuple(scene.table.init_state.rot) == (0.0, 0.0, 0.0, 1.0)
    footprint_x = (center_x - size_x / 2, center_x + size_x / 2)
    footprint_y = (center_y - size_y / 2, center_y + size_y / 2)
    assert footprint_x == pytest.approx((-0.25, 0.30), abs=1e-6)
    assert footprint_y == pytest.approx((-0.35, 0.35), abs=1e-6)
    assert center_z + size_z / 2 == pytest.approx(0.0, abs=1e-9)
    params = KestrelEnvCfg().terminations.object_out_of_bounds.params
    assert params["workspace_x_bounds_m"] == pytest.approx((footprint_x[0] - 0.2, footprint_x[1] + 0.2), abs=1e-6)
    assert params["workspace_y_bounds_m"] == pytest.approx((footprint_y[0] - 0.2, footprint_y[1] + 0.2), abs=1e-6)
    assert params["workspace_x_bounds_m"] == pytest.approx((-0.45, 0.50), abs=1e-6)
    assert params["workspace_y_bounds_m"] == pytest.approx((-0.55, 0.55), abs=1e-6)
    # The object's centre 5 mm below the table top at any tick (the user 11-30; 2 cm until then).
    assert params["minimum_center_z_m"] == pytest.approx(-0.005)
    pedestal = scene.pedestal
    assert pedestal.init_state.pos[0] + pedestal.spawn.size[0] / 2 < footprint_x[0]
    assert FR3_BASE_POSITION_M[0] < footprint_x[0] and FR3_BASE_POSITION_M[2] == 0.0

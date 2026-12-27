from __future__ import annotations
from types import SimpleNamespace
import pytest
import torch
from manipulation.tasks.kestrel.core.mdp.terminations import (
    object_out_of_bounds,
)


def test_an_object_inside_the_tasks_bounds_stays_in_and_one_past_them_is_out():
    from manipulation.tasks.kestrel.task.env_cfg import KestrelEnvCfg

    class Scene(dict):
        pass

    local = torch.tensor(
        [
            [-0.2, 0.0, 0.06],
            [0.49, 0.54, 0.06],
            [-0.46, 0.0, 0.06],
            [0.51, 0.0, 0.06],
            [0.0, -0.56, 0.06],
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
    params = KestrelEnvCfg().terminations.object_out_of_bounds.params
    outside = object_out_of_bounds(SimpleNamespace(scene=scene), **params)
    assert outside.tolist() == [False, False, True, True, True, True]


def test_kestrel_bounds_are_the_box_table_footprint_and_the_fr3_base_is_off_the_table():
    """The FR3-mounted cell: the box table (unchanged, the table top at z = 0), its out-of-bounds box the footprint
    expanded by 0.20 m on every side (the user 11-27: x -0.45 .. 0.50, y -0.55 .. 0.55), and the FR3 base (with its
    pedestal) behind the table's near edge."""
    from manipulation.robots import FR3_BASE_POSITION_M
    from manipulation.tasks.kestrel.core.scene.scene_cfg import TabletopSceneCfg
    from manipulation.tasks.kestrel.task.env_cfg import KestrelEnvCfg

    scene = TabletopSceneCfg(num_envs=1, env_spacing=2.0)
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

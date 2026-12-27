from __future__ import annotations

import itertools
import math

import pytest
import torch

from manipulation.tasks.kestrel.core.sensing.object_clearance import (
    box_table_clearance,
    object_table_recovery_costs,
)


def test_tilted_cube_center_lift_does_not_imply_bottom_clearance():
    pose = torch.tensor([[0.0, 0.0, 0.045, 0.0, math.sin(math.pi / 8), 0.0, math.cos(math.pi / 8)]])
    clearance = box_table_clearance(pose, torch.zeros(1), (0.03, 0.03, 0.03))
    assert clearance.item() == pytest.approx(0.045 - 0.03 * math.sqrt(2), abs=1e-08)
    assert not (clearance >= 0.01).item()

def test_box_clearance_matches_all_eight_rotated_collision_vertices():
    rng = torch.Generator().manual_seed(150915)
    q = torch.randn(128, 4, generator=rng, dtype=torch.float64)
    q /= q.norm(dim=-1, keepdim=True)
    centers = torch.randn(128, 3, generator=rng, dtype=torch.float64)
    origins = torch.randn(128, generator=rng, dtype=torch.float64)
    extents = (0.03, 0.025, 0.04)
    corners = torch.tensor(list(itertools.product(*[(-v, v) for v in extents])), dtype=torch.float64)
    v = corners[None].expand(128, -1, -1)
    u = q[:, None, :3].expand_as(v)
    uv = torch.cross(u, v, dim=-1)
    rotated = v + 2 * (q[:, None, 3:] * uv + torch.cross(u, uv, dim=-1))
    expected = (centers[:, None, :] + rotated)[:, :, 2].min(-1).values - origins
    actual = box_table_clearance(torch.cat((centers, q), -1), origins, extents)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)

@pytest.mark.parametrize('invalid', [float('nan'), float('inf')])
def test_invalid_pose_cannot_qualify_as_airborne(invalid):
    pose = torch.tensor([[0.0, 0.0, 0.1, invalid, 0.0, 0.0, 1.0]])
    assert box_table_clearance(pose, torch.zeros(1), (0.03,) * 3).item() == -torch.inf

def test_recovery_cost_is_continuous_in_clearance_and_monotonic_in_support_force():
    deficit, force_cost = object_table_recovery_costs(torch.tensor([0.02, 0.01, 0.005, 0.0, -0.001]), torch.tensor([0.0, 0.1, 0.11, 0.245, 1.0]), clearance_floor_m=0.01, possession_finger_force_n=0.1)
    torch.testing.assert_close(deficit, torch.tensor([0.0, 0.0, 0.5, 1.0, 1.0]))
    assert force_cost[:2].tolist() == [0.0, 0.0]
    assert 1 < force_cost[2] < force_cost[3] < force_cost[4] < 2

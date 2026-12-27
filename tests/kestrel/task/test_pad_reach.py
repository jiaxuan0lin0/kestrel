"""A0's pad reach distances (task/guidance/object_reach.py; the user 11-30): each pad's point on its DP pad's
reviewed palmar surface, the Warp kernel against its torch reference on random poses (a loaded pad 0, an invalid pose
NaN), and the hull-plane distance itself on a box."""
from __future__ import annotations

import numpy as np
import pytest
import torch
import warp as wp

from manipulation.tasks.kestrel.core.mdp.reference_patches import closest_points
from manipulation.tasks.kestrel.core.sensing import pad_points as pads
from manipulation.tasks.kestrel.core.sensing.palmar_contacts import PALMAR, load_annotation_geometry
from manipulation.tasks.kestrel.task.guidance import object_reach as reach


def _palmar_pad_triangles():
    geometry = load_annotation_geometry()
    mesh_of = {body.body_name: body.mesh for body in geometry.bodies if body.surface == "pad"}
    for finger in pads.FINGERS:
        start, count = geometry.mesh_ranges[mesh_of[f"right_{finger}_DP"]]
        yield geometry.triangles[start:start + count][geometry.labels[start:start + count] == PALMAR].astype(np.float64)


def test_each_pad_point_is_on_its_dp_pads_palmar_surface():
    names, points = pads.pad_points()
    assert names == tuple(f"right_{f}_DP" for f in pads.FINGERS) and points.shape == (5, 3)
    for point, palmar in zip(points, _palmar_pad_triangles()):
        assert closest_points(point.astype(np.float64), palmar)[0].min() < 1e-6


def test_the_pad_point_does_not_depend_on_the_triangulation():
    """Two triangulations of the same palmar surface (each triangle split at its edge midpoints, or at its centroid)
    give the same point."""
    for palmar in _palmar_pad_triangles():
        a, b, c = palmar[:, 0], palmar[:, 1], palmar[:, 2]
        ab, bc, ca, g = (a + b) / 2, (b + c) / 2, (c + a) / 2, palmar.mean(1)
        midpoints = np.concatenate([np.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
        centroids = np.concatenate([np.stack(t, 1) for t in ((a, b, g), (b, c, g), (c, a, g))])
        site = pads.pad_site(palmar)
        for remeshed in (midpoints, centroids):
            np.testing.assert_allclose(pads.pad_site(remeshed[::-1]), site, rtol=0, atol=1e-6)


def test_a_surface_with_distinct_closest_points_has_no_site():
    """A V of two mirrored faces: its centroid lies off the surface, equally close to both faces at distinct points -
    whichever face came first would be the site, so there is none."""
    left = np.array([[-0.01, 0.0, 0.005], [0.0, 0.0, 0.0], [0.0, 0.01, 0.0]])
    right = left * np.array([-1.0, 1.0, 1.0])
    right = right[[1, 0, 2]]
    with pytest.raises(ValueError, match="distinct closest points"):
        pads.pad_site(np.stack([left, right]))
    with pytest.raises(ValueError, match="distinct closest points"):
        pads.pad_site(np.stack([right, left]))


def _quat_rotate_inverse(q, v):
    """xyzw q^-1 v q (torch)."""
    u, w = -q[..., :3], q[..., 3:4]
    t = 2.0 * torch.linalg.cross(u, v)
    return v + w * t + torch.linalg.cross(u, t)


def _quat_rotate(q, v):
    u, w = q[..., :3], q[..., 3:4]
    t = 2.0 * torch.linalg.cross(u, v)
    return v + w * t + torch.linalg.cross(u, t)


def test_the_kernel_matches_the_reference_a_loaded_pad_is_0_and_an_invalid_pose_nan():
    g = torch.Generator().manual_seed(3)
    n, bodies = 64, 7
    box = np.array([[x, y, z] for x in (-0.03, 0.03) for y in (-0.05, 0.05) for z in (-0.01, 0.01)], np.float32)
    planes = torch.from_numpy(reach.hull_planes(box))[None].contiguous()
    plane_count = torch.tensor([planes.shape[1]], dtype=torch.int32)
    body_pose = torch.zeros(n, bodies, 7)
    body_pose[..., :3] = 0.15 * (torch.rand(n, bodies, 3, generator=g) - 0.5)
    body_pose[..., 3:] = torch.nn.functional.normalize(torch.randn(n, bodies, 4, generator=g), dim=-1)
    object_pose = torch.zeros(n, 7)
    object_pose[:, :3] = 0.02 * torch.randn(n, 3, generator=g)
    object_pose[:, 3:] = torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=-1)
    object_pose[5, 3:] = 0.0                                                    # a zero quaternion: NaN
    body_pose[6, 2, 0] = float("nan")                                           # a NaN body position: NaN
    pad_body = torch.tensor([0, 2, 3, 5, 6], dtype=torch.int32)
    pad_point = 0.01 * torch.randn(5, 3, generator=g)
    loaded = torch.rand(n, 5, generator=g) < 0.2
    env_row = torch.zeros(n, dtype=torch.int32)
    env_row[7] = -1                                                             # no hull: NaN
    out = torch.full((n, 5), float("nan"))
    # Only where A0 is the step-start row (h - delta_h = 0; Codex round 5): lane 8 past A0, lane 9 just confirming it.
    h, delta_h = torch.zeros(n, dtype=torch.int64), torch.zeros(n, dtype=torch.int64)
    h[8], h[9], delta_h[9] = 3, 3, 3
    wp.launch(reach._pad_distance, dim=n,
              inputs=[wp.from_torch(body_pose), wp.from_torch(pad_body), wp.from_torch(pad_point, dtype=wp.vec3),
                      wp.from_torch(object_pose), wp.from_torch(env_row), wp.from_torch(planes),
                      wp.from_torch(plane_count), wp.from_torch(loaded), wp.from_torch(h), wp.from_torch(delta_h)],
              outputs=[wp.from_torch(out)], device="cpu")
    pose = body_pose[:, pad_body.long()]
    world = pose[..., :3] + _quat_rotate(pose[..., 3:], pad_point[None].expand(n, 5, 3))
    local = _quat_rotate_inverse(object_pose[:, None, 3:].expand(n, 5, 4), world - object_pose[:, None, :3])
    local[5] = float("nan")
    local[8] = float("nan")
    expected = reach.pad_distance_reference(local, env_row, planes, plane_count, loaded)
    torch.testing.assert_close(out, expected, atol=2e-7, rtol=1e-5, equal_nan=True)
    assert torch.isnan(out[5]).all() and torch.isnan(out[6, 1]) and torch.isnan(out[7]).all()
    assert torch.isnan(out[8]).all() and torch.isfinite(out[9]).any()
    finite = torch.isfinite(out)
    assert (out[loaded & finite] == 0.0).all() and (out[~loaded & finite] > 0.0).any()
    # The hull-plane distance on the box: 2 cm beyond the +x face, 0 inside.
    x = torch.tensor([[[0.05, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    d = reach.pad_distance_reference(x, torch.zeros(1, dtype=torch.int32), planes, plane_count,
                                     torch.zeros(1, 2, dtype=torch.bool))
    assert d[0].tolist() == [pytest_approx(0.02), 0.0]


def pytest_approx(value):
    import pytest

    return pytest.approx(value, abs=1e-6)

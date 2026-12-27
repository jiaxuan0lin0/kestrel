"""The printed solid's mass properties (core/scene/object_mass_properties.py) on solids with known answers: a box, a
cylinder, two disjoint off-centre boxes turned by a rotation (off-diagonal inertia), an inward-facing mesh; the nominal
rule at a dataset scale with the 0.5 kg cap; the principal axes the USD authors."""
from __future__ import annotations

import numpy as np
import pytest

from manipulation.tasks.kestrel.core.scene.object_mass_properties import (
    OBJECT_MASS_MAX_KG,
    PRINT_DENSITY_KG_M3,
    nominal_mass_properties,
    principal_axes,
    quaternion_matrix_xyzw,
    solid_mass_properties,
)

# Outward triangles of an axis-aligned box with corners ordered by (x, y, z) bits.
BOX_TRIANGLES = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],
                          [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])


def _box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return np.array([[hi[0] if c & 1 else lo[0], hi[1] if c & 2 else lo[1], hi[2] if c & 4 else lo[2]]
                     for c in range(8)]), BOX_TRIANGLES.copy()


def _box_inertia(size):
    x, y, z = np.asarray(size, float) ** 2
    return np.prod(size) / 12.0 * np.diag([y + z, x + z, x + y])


def _rotation(seed):
    q = np.random.default_rng(seed).normal(size=4)
    return quaternion_matrix_xyzw(q / np.linalg.norm(q))


def test_box():
    lo, hi = np.array([0.01, -0.03, 0.2]), np.array([0.05, 0.04, 0.32])
    volume, centre, inertia = solid_mass_properties(*_box(lo, hi))
    size = hi - lo
    assert volume == pytest.approx(np.prod(size), rel=1e-12)
    np.testing.assert_allclose(centre, 0.5 * (lo + hi), rtol=0, atol=1e-15)
    np.testing.assert_allclose(inertia, _box_inertia(size), rtol=1e-11, atol=1e-20)


def test_cylinder():
    radius, height, n = 0.03, 0.11, 2048
    angle = 2 * np.pi * np.arange(n) / n
    ring = np.stack([radius * np.cos(angle), radius * np.sin(angle), np.zeros(n)], -1)
    points = np.concatenate([ring, ring + [0, 0, height], [[0, 0, 0], [0, 0, height]]])
    bottom, top = 2 * n, 2 * n + 1
    k, j = np.arange(n), (np.arange(n) + 1) % n
    faces = np.concatenate([np.stack([bottom + 0 * k, j, k], -1), np.stack([top + 0 * k, n + k, n + j], -1),
                            np.stack([k, j, n + j], -1), np.stack([k, n + j, n + k], -1)])
    volume, centre, inertia = solid_mass_properties(points, faces)
    exact = np.pi * radius ** 2 * height
    # The inscribed 2048-gon: relative errors O((2 pi / n)^2) ~ 1e-5.
    assert volume == pytest.approx(exact, rel=2e-5)
    np.testing.assert_allclose(centre, [0, 0, height / 2], rtol=0, atol=1e-12)
    side = exact * (3 * radius ** 2 + height ** 2) / 12
    np.testing.assert_allclose(inertia, np.diag([side, side, exact * radius ** 2 / 2]), rtol=5e-5,
                               atol=1e-6 * side)


def test_rotated_off_centre_asymmetric_solid():
    """Two disjoint boxes of different sizes in one mesh (an asymmetric solid off its frame's origin), then turned by
    R and moved by t: V, c' = R c + t, J' = R J R^T - the parallel-axis composition of the boxes is the reference."""
    boxes = [(np.array([0.0, 0.0, 0.0]), np.array([0.06, 0.02, 0.01])),
             (np.array([0.07, -0.01, 0.0]), np.array([0.09, 0.05, 0.04]))]
    points, faces = [], []
    for lo, hi in boxes:
        p, f = _box(lo, hi)
        faces.append(f + sum(len(q) for q in points))
        points.append(p)
    points, faces = np.concatenate(points), np.concatenate(faces)
    volumes = [np.prod(hi - lo) for lo, hi in boxes]
    centres = [0.5 * (lo + hi) for lo, hi in boxes]
    volume = sum(volumes)
    centre = sum(v * c for v, c in zip(volumes, centres)) / volume
    inertia = sum(_box_inertia(hi - lo) + v * (np.dot(c - centre, c - centre) * np.eye(3) - np.outer(c - centre, c - centre))
                  for (lo, hi), v, c in zip(boxes, volumes, centres))
    rotation, shift = _rotation(3), np.array([0.3, -0.2, 0.15])
    got_volume, got_centre, got_inertia = solid_mass_properties(points @ rotation.T + shift, faces)
    expected = rotation @ inertia @ rotation.T
    assert np.abs(expected - np.diag(np.diag(expected))).max() > 0.1 * np.abs(expected).max()
    assert got_volume == pytest.approx(volume, rel=1e-12)
    np.testing.assert_allclose(got_centre, rotation @ centre + shift, rtol=0, atol=1e-14)
    np.testing.assert_allclose(got_inertia, expected, rtol=0, atol=1e-12 * np.abs(expected).max())
    # An inward-facing copy of the same mesh.
    flipped = solid_mass_properties(points @ rotation.T + shift, faces[:, ::-1])
    assert flipped[0] == pytest.approx(got_volume, rel=1e-12)
    np.testing.assert_allclose(flipped[1], got_centre, rtol=0, atol=1e-14)
    np.testing.assert_allclose(flipped[2], got_inertia, rtol=0, atol=1e-12 * np.abs(expected).max())


def test_nominal_rule_and_the_mass_cap():
    """m = min(450 V1 s^3, 0.5 kg), COM = s c1, inertia = m s^2 J1 / V1: below the cap the solid at 450 kg/m^3, above
    it the cap with the same inertia per unit mass."""
    lo, hi = np.array([-0.4, -0.2, 0.0]), np.array([0.4, 0.3, 0.6])
    volume, centre, per_density = solid_mass_properties(*_box(lo, hi))
    for scale, capped in ((0.08, False), (0.2, True)):
        mass, com, inertia = nominal_mass_properties(volume, centre, per_density, scale)
        solid = PRINT_DENSITY_KG_M3 * volume * scale ** 3
        assert (solid > OBJECT_MASS_MAX_KG) == capped
        assert mass == pytest.approx(min(solid, OBJECT_MASS_MAX_KG), rel=1e-12)
        np.testing.assert_allclose(com, scale * centre, rtol=0, atol=1e-15)
        # The box scaled by s at mass m: m / 12 (s^2 l_y^2 + s^2 l_z^2, ...).
        size = scale * (hi - lo)
        expected = mass * _box_inertia(size) / np.prod(size)
        np.testing.assert_allclose(inertia, expected, rtol=1e-11, atol=1e-12 * np.abs(expected).max())
    assert OBJECT_MASS_MAX_KG == 0.5 and PRINT_DENSITY_KG_M3 == 450.0


def test_principal_axes_reproduce_the_tensor():
    rotation = _rotation(7)
    inertia = rotation @ np.diag([2.0e-4, 5.0e-4, 6.5e-4]) @ rotation.T
    moments, quaternion = principal_axes(inertia)
    axes = quaternion_matrix_xyzw(quaternion)
    assert quaternion[3] >= 0 and abs(np.linalg.norm(quaternion) - 1) < 1e-12
    np.testing.assert_allclose(moments, [2.0e-4, 5.0e-4, 6.5e-4], rtol=1e-12)
    np.testing.assert_allclose(axes @ np.diag(moments) @ axes.T, inertia, rtol=0, atol=1e-16)

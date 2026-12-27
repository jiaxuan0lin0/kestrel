"""Shape normalization, object splits and point sampling for shape pretraining."""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence

import numpy as np
import torch
from torch import Tensor

SHAPE_CLOUD_POINTS = 2048
"""Points per encoder input cloud, the same count as the policy's object cloud."""

SPLIT_NAMES = ("train", "val", "test")


def unit_radius(points: np.ndarray) -> float:
    """Largest distance of a cloud's points from the object-frame origin (the normalization radius).

    Args:
        points: Surface points in the object frame, shape (N, 3), any length unit.

    Returns:
        The radius in the unit of ``points``.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected a finite (N, 3) point array.")
    radius = float(np.linalg.norm(points, axis=1).max())
    if radius <= 0.0:
        raise ValueError("A shape cloud needs at least one point away from the origin.")
    return radius


def axis_extents(points: np.ndarray) -> np.ndarray:
    """Bounding-box edge lengths along the object-frame x, y, z axes, shape (3,), in the unit of ``points``."""
    points = np.asarray(points, dtype=np.float64)
    return points.max(axis=0) - points.min(axis=0)


def normalize_shape(points: np.ndarray, radius: float) -> np.ndarray:
    """Scale a cloud by ``1 / radius`` about the object-frame origin; no translation and no rotation."""
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("The normalization radius must be positive and finite.")
    return np.asarray(points, dtype=np.float64) / radius


def assign_splits(
    names: Sequence[str],
    *,
    seed: int,
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    force_train: Iterable[str] = (),
) -> np.ndarray:
    """Deterministic per-object split (0 train, 1 val, 2 test) from a seeded hash of each object name.

    The split depends only on the name and the seed, so adding objects never moves existing ones. All scales of an
    object share its split because the split is per object.
    """
    if len(fractions) != 3 or min(fractions) < 0.0 or not np.isclose(sum(fractions), 1.0):
        raise ValueError("Split fractions must be three non-negative numbers summing to one.")
    forced = set(force_train)
    missing = forced.difference(names)
    if missing:
        raise ValueError(f"Forced training objects are not in the object list: {sorted(missing)}.")
    edges = np.cumsum(fractions)
    splits = np.empty(len(names), dtype=np.int8)
    for i, name in enumerate(names):
        if name in forced:
            splits[i] = 0
            continue
        digest = hashlib.sha256(f"{seed}:{name}".encode()).digest()
        u = int.from_bytes(digest[:8], "big") / 2.0**64
        splits[i] = int(np.searchsorted(edges, u, side="right"))
    return np.minimum(splits, 2)


def sample_surface(vertices: np.ndarray, faces: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """Area-uniform random points on a triangle mesh, shape (count, 3)."""
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = vertices[np.asarray(faces, dtype=np.int64)]
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if not np.isfinite(area).all() or area.sum() <= 0.0:
        raise ValueError("The mesh has no positive surface area.")
    face = rng.choice(len(area), size=count, p=area / area.sum())
    r1 = np.sqrt(rng.random(count))[:, None]
    r2 = rng.random(count)[:, None]
    return (1.0 - r1) * a[face] + r1 * (1.0 - r2) * b[face] + r1 * r2 * c[face]


def farthest_point_sample(points: Tensor, count: int, start: Tensor) -> Tensor:
    """Farthest-point sampling indices for a batch of clouds.

    Args:
        points: Clouds, shape (B, N, 3).
        count: Number of points to keep (<= N).
        start: First index per cloud, shape (B,).

    Returns:
        Indices into each cloud, shape (B, count), in farthest-point order.
    """
    batch, size, _ = points.shape
    if not 0 < count <= size:
        raise ValueError("count must be within the cloud size.")
    rows = torch.arange(batch, device=points.device)
    indices = torch.empty(batch, count, dtype=torch.long, device=points.device)
    distance = torch.full((batch, size), float("inf"), dtype=points.dtype, device=points.device)
    current = start.to(device=points.device, dtype=torch.long)
    for i in range(count):
        indices[:, i] = current
        last = points[rows, current]
        distance = torch.minimum(distance, (points - last[:, None]).square().sum(-1))
        current = distance.argmax(dim=1)
    return indices


__all__ = [
    "SHAPE_CLOUD_POINTS",
    "SPLIT_NAMES",
    "assign_splits",
    "axis_extents",
    "farthest_point_sample",
    "normalize_shape",
    "sample_surface",
    "unit_radius",
]

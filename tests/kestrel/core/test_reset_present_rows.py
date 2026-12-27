"""The reset's per-object tables restricted to what the reset rows hold: hull_z_range_of computes the products of the
objects that occur among the rows only - bit for bit the values of the loop over every object."""
from __future__ import annotations

import math

import pytest
import torch

from manipulation.tasks.kestrel.core.scene.object_catalog import ObjectCatalog

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))]


def every_object_range(catalog, objects, quaternion_xyzw):
    """hull_z_range_of as it was: one product per catalog object (reference)."""
    q = quaternion_xyzw / torch.linalg.vector_norm(quaternion_xyzw, dim=-1, keepdim=True).clamp_min(1.0e-12)
    x, y, z, w = q.unbind(-1)
    rz = torch.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1)
    lowest, highest = torch.full_like(x, math.inf), torch.full_like(x, -math.inf)
    for index in range(len(catalog.hull_sizes)):
        hull = catalog.hull_points(index)
        offsets = rz @ hull.to(rz.dtype).T
        lowest = torch.where(objects == index, offsets.amin(dim=-1), lowest)
        highest = torch.where(objects == index, offsets.amax(dim=-1), highest)
    return lowest, highest


def _catalog(count, device, generator):
    catalog = object.__new__(ObjectCatalog)
    hulls = [(torch.rand(int(torch.randint(8, 40, (1,), generator=generator)), 3, generator=generator) - 0.5) * 0.1
             for _ in range(count)]
    catalog._set_hulls(tuple(hull.to(device) for hull in hulls))
    return catalog


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_hull_ranges_of_the_present_objects_equal_the_every_object_loop(device, dtype):
    generator = torch.Generator().manual_seed(2)
    catalog = _catalog(100, device, generator)
    for rows, objects_used in ((61, 40), (300, 100), (5, 1), (0, 3)):
        objects = torch.randperm(100, generator=generator)[:objects_used][torch.randint(objects_used, (rows,), generator=generator)]
        quaternion = torch.randn(rows, 4, generator=generator, dtype=torch.float64).to(dtype)
        objects, quaternion = objects.to(device), quaternion.to(device)
        got = catalog.hull_z_range_of(objects, quaternion)
        expected = every_object_range(catalog, objects, quaternion)
        assert all(torch.equal(a, b) for a, b in zip(got, expected))
    # Rows of an index outside the catalog keep +-inf, as no object's product matched them.
    objects = torch.tensor([3, 100, -1, 7], device=device)
    quaternion = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 4, device=device, dtype=dtype)
    got, expected = catalog.hull_z_range_of(objects, quaternion), every_object_range(catalog, objects, quaternion)
    assert all(torch.equal(a, b) for a, b in zip(got, expected)) and math.isinf(got[0][1].item())

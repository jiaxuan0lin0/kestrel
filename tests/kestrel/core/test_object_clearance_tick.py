"""The fused clearance sample (core/sensing/object_clearance_tick.py) against the tracker's torch steps
(TaskStateTracker._sample_object_clearance through object_clearance.hull_table_clearance and the catalog's support
kernel): random hulls and poses around both clearance thresholds, non-finite poses, a zero quaternion, table forces
around the contact threshold (NaN, +inf), the hand on and off the table, with and without the fixed-orientation cache
(orientations kept between ticks hit it). Every buffer and the cache bit for bit."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.core.scene.object_catalog import ObjectCatalog
from manipulation.tasks.kestrel.core.task_state.tracker import TaskStateTracker
from tests.kestrel.task import tick_records
from tests.kestrel.fakes import TensorProperty

N, OBJECTS = 2048, 5
BUFFERS = ("object_clearance_m", "object_table_contact_force_n", "object_table_contacting", "airborne_ready",
           "prelift_airborne_ready")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="The fused clearance runs on CUDA.")


def _catalog(hulls, objects, cached):
    catalog = object.__new__(ObjectCatalog)
    catalog.env_object_index = objects.clone()
    catalog._set_hulls([hull.clone() for hull in hulls])
    if cached:
        catalog.cache_fixed_orientation()
    return catalog


def _tracker(hulls, objects, origins, cached, fused):
    t = object.__new__(TaskStateTracker)
    t.cfg = SimpleNamespace(table_surface_height_m=0.74, object_table_contact_force_n=0.5, post_lift_clearance_m=0.03,
                            prelift_clearance_m=0.05, cube_half_extents_m=(0.03, 0.03, 0.03))
    t._env = SimpleNamespace(scene=SimpleNamespace(env_origins=origins.clone()))
    t._object_catalog = _catalog(hulls, objects, cached)
    t._asset = SimpleNamespace(data=SimpleNamespace(root_link_pose_w=TensorProperty(torch.zeros(N, 7, device="cuda"))))
    t.contact_sensing = SimpleNamespace(object_table_force_n=torch.zeros(N, device="cuda"))
    t.safety = SimpleNamespace(current_table_contacting=torch.zeros(N, dtype=torch.bool, device="cuda"))
    for name in BUFFERS:
        dtype = torch.float32 if name.endswith(("_m", "_n")) else torch.bool
        setattr(t, name, torch.zeros(N, dtype=dtype, device="cuda"))
    if not fused:
        t._fixed_clearance_tick = SimpleNamespace(applies=lambda: False)
    return t


@pytest.mark.parametrize("cached", [False, True])
def test_the_fused_clearance_equals_the_torch_steps(cached):
    generator = torch.Generator(device="cuda").manual_seed(5)
    rand = lambda *shape: torch.rand(*shape, generator=generator, device="cuda")  # noqa: E731
    hulls = [0.02 + 0.06 * (rand(int(k), 3) - 0.5) for k in (8, 23, 5, 40, 17)]
    objects = torch.randint(0, OBJECTS, (N,), generator=generator, device="cuda")
    origins = torch.randn(N, 3, generator=generator, device="cuda")
    reference, fused = (_tracker(hulls, objects, origins, cached, f) for f in (False, True))
    quaternion = torch.nn.functional.normalize(torch.randn(N, 4, generator=generator, device="cuda"), dim=-1)
    for tick in range(5):
        # Half the orientations kept from the last tick (the cache's hits), the rest new.
        renew = rand(N) < 0.5
        quaternion = torch.where(renew[:, None], torch.nn.functional.normalize(
            torch.randn(N, 4, generator=generator, device="cuda"), dim=-1), quaternion)
        pose = torch.cat((origins[:, :2], origins[:, 2:] + 0.74 + 0.12 * rand(N, 1) - 0.02, quaternion), -1)
        pose[rand(N) < 0.01, 2] = math.nan
        pose[rand(N) < 0.01, 5] = math.inf
        pose[rand(N) < 0.005, 3:] = 0.0
        force = 1.0 * rand(N)
        force[rand(N) < 0.01] = math.nan
        force[rand(N) < 0.01] = math.inf
        force[rand(N) < 0.01] = 0.5
        hand = rand(N) < 0.3
        for t in (reference, fused):
            t._asset.data.root_link_pose_w.torch.copy_(pose)
            t.contact_sensing.object_table_force_n.copy_(force)
            t.safety.current_table_contacting.copy_(hand)
            TaskStateTracker._sample_object_clearance(t)
        assert fused._fixed_clearance_tick.applies()
        for name in BUFFERS:
            tick_records.assert_bits_equal(getattr(fused, name), getattr(reference, name), (tick, name))
        if cached:
            for a, b in zip(fused._object_catalog._fixed_orientation_cache,
                            reference._object_catalog._fixed_orientation_cache, strict=True):
                tick_records.assert_bits_equal(a, b, (tick, "cache"))
        # Both thresholds and the contact flag take both values; invalid poses read -inf.
        for name in ("airborne_ready", "prelift_airborne_ready", "object_table_contacting"):
            value = getattr(reference, name)
            assert bool(value.any()) and not bool(value.all()), (tick, name)
        assert bool((reference.object_clearance_m == -math.inf).any())

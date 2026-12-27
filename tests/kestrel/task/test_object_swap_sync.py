"""The FR3 reset's draw and object swap on CUDA without a host synchronization (torch's synchronization debug mode
raises on any synchronizing call): rule 甲's rank-wide draw (ResetScene._draw_grasp_rows / _near_rows, their tables'
first build included), the swap (ArmMountedResetMixin._swap_objects: ObjectCatalog.assign, the variant write with -1
for an unchanged object, the mass refresh and its model write) and the physics bin's inputs after it. The Newton
selection itself is checked under a Warp capture in tests/manipulation/test_variant_swap_graph.py."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.core.mdp.arm_reset import ArmMountedResetMixin, ArmStartLog
from manipulation.tasks.kestrel.core.scene import physics_draws
from manipulation.tasks.kestrel.core.scene.object_catalog import ObjectCatalog
from manipulation.tasks.kestrel.core.scene.object_density import ObjectDensityRandomization, object_density_event
from manipulation.tasks.kestrel.core.targets.target_sampling import LadderTargetSampler
from tests.kestrel.task.test_grasp_keyed_sampling import GRASPS, OBJECTS, ROWS, TARGETS, _Draw


class _Object:
    """The rigid object's writes the swap makes: the variant selection (recorded) and the mass setters."""

    def __init__(self, n, device):
        self.variant = torch.zeros(n, dtype=torch.int32, device=device)
        self.mass = torch.zeros(n, device=device)
        self.inertia = torch.zeros(n, 9, device=device)

    def write_mesh_variant_to_sim(self, variant_ids, env_ids):
        keep = variant_ids < 0
        self.variant[env_ids] = torch.where(keep, self.variant[env_ids], variant_ids)

    def set_masses_index(self, *, masses, body_ids, env_ids):
        self.mass[env_ids.long()] = masses[:, 0]

    def set_inertias_index(self, *, inertias, body_ids, env_ids):
        self.inertia[env_ids.long()] = inertias[:, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_the_draw_and_the_swap_do_not_synchronize_on_cuda(monkeypatch):
    device = torch.device("cuda")
    n = 64
    count = 2
    # Two objects (OBJECTS: object 0 holds five rows, object 1 one); every environment starts on object 1.
    catalog = SimpleNamespace(count=count, global_slot=torch.tensor([3, 7], device=device),
                              env_object_index=torch.ones(n, dtype=torch.long, device=device),
                              _fixed_orientation_cache=(torch.zeros(n, 4, device=device), torch.zeros(n, device=device)),
                              volume_m3=torch.tensor([1e-4, 4e-4], device=device),
                              mass_kg=torch.tensor([0.045, 0.18], device=device),
                              inertia_kg_m2=torch.eye(3, device=device).repeat(count, 1, 1) * 1e-5,
                              center_of_mass_m=torch.zeros(count, 3, device=device))
    catalog.global_env_object_index = catalog.global_slot[catalog.env_object_index]
    catalog.env_object_index_int32 = catalog.env_object_index.int()
    catalog.global_env_object_index_int32 = catalog.global_env_object_index.int()
    catalog.assign = lambda ids, objects: ObjectCatalog.assign(catalog, ids, objects)
    monkeypatch.setattr("manipulation.tasks.kestrel.core.scene.object_catalog.object_catalog",
                        lambda env: catalog)
    monkeypatch.setattr(physics_draws, "graph_model_updates", lambda sim: None)
    obj = _Object(n, device)
    env = SimpleNamespace(num_envs=n, device=device, scene={"object": obj}, sim=None)
    cfg = object_density_event()
    density = ObjectDensityRandomization(cfg, env)
    density(env, None, **cfg.params)
    env._object_density = density
    sampler = LadderTargetSampler(TARGETS, OBJECTS.to(device), 2, device,
                                  near_share=0.5, row_labels=ROWS, grasp_of_target=GRASPS)
    term = _Draw.__new__(_Draw)
    term.__dict__.update(_device=device, _env=env, _target_sampler=sampler, _update_statistics=True,
                         _object_catalog=catalog, _target_slot_object=OBJECTS.to(device), _selected_target_ids=TARGETS,
                         _object=obj, _object_variant=torch.tensor([2, 0], device=device), _object_bodies_swap=True,
                         arm_start_log=ArmStartLog(device))
    near_weight = torch.ones(2, len(TARGETS), dtype=torch.float64, device=device)
    # An episode reset's ids (int32, Isaac Lab's reset buffer).
    env_ids = torch.arange(0, n, 2, device=device, dtype=torch.int32)
    place = density.place.clone()
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        hover, coin = term._draw_grasp_rows(len(env_ids), 0.5)
        objects = term._target_slot_object[hover]
        ArmMountedResetMixin._swap_objects(term, env_ids, objects)
        own = physics_draws.own(env, density, "mass", env_ids)
        slots = term._near_rows(hover, coin, near_weight, (env_ids % 2).long())
    finally:
        torch.cuda.set_sync_debug_mode("default")
    ids = env_ids.long()
    assert torch.equal(catalog.env_object_index[ids], objects)
    assert torch.equal(catalog.global_env_object_index[ids], catalog.global_slot[objects])
    assert torch.equal(catalog.env_object_index_int32[ids].long(), objects)
    assert bool(catalog._fixed_orientation_cache[0][ids].isnan().all())
    # The variant of every swapped environment; the others (object 1 still) kept their variant.
    changed = objects != 1
    assert torch.equal(obj.variant[ids][changed].long(), term._object_variant[objects][changed])
    assert term.arm_start_log.drain()["Reset/object_swap_rate"] == [float(changed.sum()), float(len(ids))]
    # The mass of the environment's own place in its new object's range, written to the model.
    torch.testing.assert_close(obj.mass[ids], density.mass[ids])
    torch.testing.assert_close(own, density.mass[ids])
    assert torch.equal(density.place, place)
    assert torch.equal(torch.tensor(GRASPS, device=device)[slots], torch.tensor(GRASPS, device=device)[hover])


class _PlainObject:
    """A plain spawner's Newton object (one spawned object): it refuses a variant write, as Isaac Lab's does."""

    def write_mesh_variant_to_sim(self, variant_ids, env_ids):
        raise NotImplementedError("Reset-time mesh variant selection is unavailable")


def test_one_spawned_object_swaps_without_a_variant_write():
    """P3's single-target playback (12-20): the scene spawns one object, so it has no clone strategy and its Newton
    object no variant selection; the swap assigns the catalog and logs the resets without a variant write."""
    catalog = SimpleNamespace(configured_specs=("a", "b", "c"), global_slots=(1,), keys=("b",))
    env = SimpleNamespace(cfg=SimpleNamespace(object_spawn_slots=(1,)))
    term = ArmMountedResetMixin.__new__(ArmMountedResetMixin)
    term.__dict__.update(_device=torch.device("cpu"), _object_catalog=catalog,
                         _target_slot_object_cpu=torch.zeros(3, dtype=torch.long))
    variants, spawned = ArmMountedResetMixin._spawn_variants(term, env)
    assert variants.tolist() == [0] and spawned == 1
    assigned = []
    catalog.env_object_index = torch.zeros(4, dtype=torch.long)
    catalog.assign = lambda ids, objects: assigned.append((ids.tolist(), objects.tolist()))
    term.__dict__.update(_env=SimpleNamespace(), _object=_PlainObject(), _object_variant=variants,
                         _object_bodies_swap=spawned > 1, arm_start_log=ArmStartLog("cpu"))
    ArmMountedResetMixin._swap_objects(term, torch.tensor([1, 3], dtype=torch.int32), torch.zeros(2, dtype=torch.long))
    assert assigned == [([1, 3], [0, 0])]
    assert term.arm_start_log.drain()["Reset/object_swap_rate"] == [0.0, 2.0]

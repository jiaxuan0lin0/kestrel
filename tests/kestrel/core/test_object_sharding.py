from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from manipulation.tasks.kestrel.core.targets.defaults import KESTREL_TARGET_SET
from manipulation.tasks.kestrel.core.targets.object_sharding import partition_objects


def test_partition_is_disjoint_complete_balanced_and_repeatable():
    counts = tuple(7 + k % 4 for k in range(100))
    keys = tuple(f"object_{k}" for k in range(100))
    shards = partition_objects(counts, keys, 4)
    assert shards == partition_objects(counts, keys, 4)
    assert [len(shard) for shard in shards] == [25] * 4
    assert sorted(k for shard in shards for k in shard) == list(range(100))
    loads = [sum(counts[k] for k in shard) for shard in shards]
    assert max(loads) - min(loads) <= max(counts)
    assert partition_objects((3,), ("object",), 4) == ((0,),) * 4


def test_every_mode_of_an_object_shares_its_rank_and_the_object_counts_differ_by_at_most_one():
    """The user 11-25 (b): shard by object - all of an object's rest-mode slots on one rank, the objects split as evenly
    as possible by count (100 objects: 25 per rank on 4 ranks, 12 or 13 on 8)."""
    modes = [1 + (k * 7) % 9 for k in range(100)]
    keys = tuple(f"object_{k}" for k, m in enumerate(modes) for _ in range(m))
    counts = tuple(10 for _ in keys)
    for world, sizes in ((4, {25}), (8, {12, 13})):
        shards = partition_objects(counts, keys, world)
        assert sorted(slot for shard in shards for slot in shard) == list(range(len(keys)))
        owners = [{keys[slot] for slot in shard} for shard in shards]
        assert {len(owner) for owner in owners} == sizes and sum(map(len, owners)) == 100
        assert all(not (a & b) for i, a in enumerate(owners) for b in owners[i + 1:])
    assert partition_objects(counts, keys, 1) == (tuple(range(len(keys))),)
    with pytest.raises(ValueError):
        partition_objects(counts, keys[:-1], 4)


@pytest.mark.parametrize("rank_local", [False, True])
def test_scene_shards_keep_the_catalog_and_split_the_targets_of_rank_local_tasks(monkeypatch, rank_local):
    """Every rank spawns its own objects of the global catalog. A replicated configuration keeps the whole selection in its
    requested order on every rank; Kestrel (RANK_LOCAL_TARGETS, B2) runs on each rank only its own objects'
    targets, ascending - disjoint, together the selection - and every rank names the whole selection
    (global_target_ids)."""
    from manipulation.tasks.kestrel.core.env_cfg import ensure_configured_targets
    from manipulation.tasks.kestrel.core.targets.object_sharding import sharding_contract
    from manipulation.tasks.kestrel.core.targets.target_set import load
    from manipulation.tasks.kestrel.task.env_cfg import KestrelEnvCfg
    from tests.kestrel.fakes import wrap_reset_env_cfg
    # Kestrel on its default set (h22_s011_contact has no arm start table).
    config_type, target_set = ((KestrelEnvCfg, KESTREL_TARGET_SET) if rank_local
                               else (wrap_reset_env_cfg, "h22_s011_contact"))
    monkeypatch.setenv("WORLD_SIZE", "4")
    configs = []
    for rank in range(4):
        monkeypatch.setenv("RANK", str(rank))
        cfg = config_type(target_set=target_set)
        ensure_configured_targets(cfg)
        catalog = cfg.actions.task_state.object_catalog
        loaded = load(cfg.target_set)
        objects = {target.target_id: target.object_key for target in loaded.select(cfg.global_target_ids)}
        # The catalog: every physical object of the selection (h22_s011_contact: 4 objects, 16 targets; the
        # Kestrel default set: 200 objects).
        assert len(catalog) == len(set(objects.values()))
        if not rank_local:
            assert len(catalog) == 4 and len(cfg.global_target_ids) == 16
        selected = cfg.events.reset_scene.params["selected_target_ids"]
        assert len(cfg.actions.task_state.grasp_targets) == len(selected)
        # The Newton spawner: one MultiUsdFileCfg variant per spawned slot, the rank's share of the objects.
        slots = cfg.object_spawn_slots
        assert len(slots) in {len(catalog) // 4, -(-len(catalog) // 4)}
        assert cfg.scene.object.spawn.usd_path == [catalog[k].usd_path for k in slots]
        if rank_local:
            # The rank's own objects' targets, ascending.
            assert selected == tuple(sorted(selected))
            assert {objects[t] for t in selected} == {catalog[k].object_key for k in slots}
        else:
            assert selected == cfg.global_target_ids
        configs.append(cfg)
        contract = sharding_contract(cfg, "the_stage_draw")
        assert contract["object_slots_by_rank"] == [list(shard) for shard in cfg.object_shards]
        assert contract["target_sampling"] == "the_stage_draw"
        assert contract["targets"] == ("rank_local_owner_objects_ascending_global_ids" if rank_local
                                       else "global_selection_on_every_rank")
    assert len({cfg.object_spawn_slots for cfg in configs}) == 4
    assert all(cfg.object_shards == configs[0].object_shards for cfg in configs)
    assert all(cfg.global_target_ids == configs[0].global_target_ids for cfg in configs)
    own = [cfg.events.reset_scene.params["selected_target_ids"] for cfg in configs]
    if rank_local:
        assert sorted(t for ids in own for t in ids) == sorted(configs[0].global_target_ids)
    else:
        assert all(ids == own[0] for ids in own)
    replicated = config_type(target_set=target_set, object_placement="replicated")
    assert sharding_contract(replicated, "the_stage_draw") is None
    if rank_local:
        # "replicated" on several ranks: every rank has every target in the requested order and every object, and no
        # partition is recorded.
        ensure_configured_targets(replicated)
        assert replicated.events.reset_scene.params["selected_target_ids"] == configs[0].global_target_ids
        assert replicated.object_spawn_slots == tuple(range(len(replicated.object_keys)))
        assert sharding_contract(replicated, "the_stage_draw") is None
        world = 2 * len(configs[0].actions.task_state.object_catalog)
        monkeypatch.setenv("WORLD_SIZE", str(world))
        monkeypatch.setenv("RANK", "0")
        with pytest.raises(ValueError, match=f"at least {world} physical objects; the selection has {world // 2}"):
            ensure_configured_targets(config_type(target_set=target_set))
        with pytest.raises(ValueError, match="object_placement is one of"):
            ensure_configured_targets(config_type(target_set=target_set, object_placement="split"))
        # One rank keeps the requested order (fr3-ladder B3: the rank-local ascending order is for several ranks).
        monkeypatch.setenv("WORLD_SIZE", "1")
        requested = tuple(reversed(configs[0].global_target_ids))
        single = config_type(target_set=target_set, targets=requested)
        ensure_configured_targets(single)
        assert single.events.reset_scene.params["selected_target_ids"] == single.global_target_ids == requested
    else:
        ensure_configured_targets(replicated)
        # A replicated configuration spawns the whole catalog on every rank.
        assert len(replicated.scene.object.spawn.usd_path) == len(configs[0].actions.task_state.object_catalog)


def test_catalog_maps_local_physics_variants_to_global_object_slots():
    from manipulation.tasks.kestrel.core.scene.object_catalog import object_catalog, dataset_object_cfgs
    from manipulation.tasks.kestrel.core.targets.target_set import load
    target = load("h22_s011")
    specs = dataset_object_cfgs(target.select(target.target_ids).objects)
    class Scene(dict):
        env_regex_ns, env_fmt = "/World/envs/env_.*", "/World/envs/env_{}"
    slots = (1, 3, 1, 3)
    scene = Scene(object=SimpleNamespace(
        # The Newton spawner: one MultiUsdFileCfg variant per spawned slot.
        cfg=SimpleNamespace(prim_path="/World/envs/env_.*/Object", spawn=SimpleNamespace(usd_path=[None, None])),
        # The spawned Newton values: each environment's object's authored ones.
        data=SimpleNamespace(
            body_mass=torch.tensor([[specs[k].mass_kg] for k in slots]),
            body_com_pose_b=torch.tensor([[[*specs[k].center_of_mass_m, 0.0, 0.0, 0.0, 1.0]] for k in slots]),
            body_inertia=torch.tensor([[specs[k].inertia_kg_m2] for k in slots]))))
    # The variant layout the environment recorded before its scene (core/env.py), and a built solver: the catalog
    # verifies the spawned values at once.
    env = SimpleNamespace(_object_catalog=None, scene=scene, device="cpu", num_envs=4, object_variant_layout=[0, 1, 0, 1],
        sim=SimpleNamespace(backend_manager=SimpleNamespace(backend=SimpleNamespace(solver=object()))),
        cfg=SimpleNamespace(object_spawn_slots=(1, 3), actions=SimpleNamespace(task_state=SimpleNamespace(object_catalog=specs))))
    catalog = object_catalog(env)
    assert catalog.env_object_index.tolist() == catalog.global_env_object_index.tolist() == [1, 3, 1, 3]
    # The CPU hull table holds every catalog object (a reset may swap an environment's object); each environment's
    # mask keeps its current object's columns only.
    points, excluded = catalog._hull_tables()
    assert points.shape[0] == sum(catalog.hull_sizes)
    assert (~excluded).sum(1).tolist() == [catalog.hull_sizes[k] for k in (1, 3, 1, 3)]
    # Each environment's Newton values against its own object's authored ones: a swapped assignment, a centre of mass
    # in the unscaled frame or a twice-scaled inertia are caught.
    data = scene["object"].data
    spawned = (data.body_mass.clone(), data.body_com_pose_b.clone(), data.body_inertia.clone())
    for name, change in (("mass", lambda d: d.body_mass.copy_(spawned[0][[1, 0, 3, 2]])),
                         ("center_of_mass", lambda d: d.body_com_pose_b[0, 0, :3].div_(0.11)),
                         ("inertia", lambda d: d.body_inertia[0, 0].mul_(0.11 ** 2))):
        data.body_mass, data.body_com_pose_b, data.body_inertia = (value.clone() for value in spawned)
        change(data)
        env._object_catalog = None
        with pytest.raises(RuntimeError, match=f"spawned Newton {name} differs"):
            object_catalog(env)


def test_sharded_ranks_read_the_same_frozen_object_shape_rows_as_the_full_catalog(tmp_path):
    """Two ranks holding different object slots of one catalog: each environment's object_shape row is the table row of
    its own catalog object, equal to the unsharded catalog's row (core/sensing/object_frame.py)."""
    from manipulation.tasks.kestrel.core.mdp.object_shape import shape_object_name
    from manipulation.tasks.kestrel.core.scene.object_catalog import ObjectCatalog, dataset_object_cfgs
    from manipulation.tasks.kestrel.core.sensing.object_frame import ObjectFrames
    from manipulation.tasks.kestrel.core.targets.target_set import load
    from tests.kestrel.fakes import write_shape_table

    target = load("h22_s011")
    specs = dataset_object_cfgs(target.select(target.target_ids).objects)
    points = ObjectCatalog(specs, torch.arange(4), device="cpu").surface_points_m
    write_shape_table(tmp_path / "table.pt", {shape_object_name(spec.usd_path): p / spec.scale for spec, p in zip(specs, points)})

    def rows(env_slots):
        catalog = ObjectCatalog(specs, torch.as_tensor(env_slots), device="cpu")
        env = SimpleNamespace(_object_catalog=catalog, device="cpu", num_envs=len(env_slots),
                              cfg=SimpleNamespace(shape_table_path=str(tmp_path / "table.pt")))
        sensors = SimpleNamespace(object_frame=torch.full((4,), 3, dtype=torch.int32), object_origin_offset=torch.zeros(4, 3),
                                  object_size_factor=torch.ones(4))
        return ObjectFrames(env, sensors).shape_input()

    full = rows([0, 1, 2, 3])
    assert full.shape == (4, 6) and torch.isfinite(full).all() and len({tuple(row.tolist()) for row in full}) == 4
    for env_slots in ([1, 3, 1, 3], [0, 2, 2, 0]):
        torch.testing.assert_close(rows(env_slots), full[env_slots], rtol=0, atol=0)

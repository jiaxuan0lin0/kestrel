"""A rank-local run's reset over its spawned objects (Codex r12 P0, 11-26): two gloo ranks each configure the stage as a
run does (the configured catalog holds EVERY object, object_spawn_slots the rank's shard), build the scene's catalog
through the production object_catalog(env) - not a pre-compacted fixture - and the ladder reset over it. One compact
index over the rank's spawned objects carries the environments, the targets' objects, the sampler's normalization and
the CSR tables; the configured (global) slots stay on the catalog for the contracts and the policy's object-index
input; the setup agreement over the real configuration passes. No simulator."""
from __future__ import annotations

import os
from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp



def _env(cfg, n):
    """A fake environment of the configured scene: its object asset is the configured spawner (the rank's shard) and
    its spawned mass properties are the rank's object's authored ones."""
    from tests.kestrel.fakes import FakeEnv

    env = FakeEnv(n)
    env.cfg = cfg
    specs = cfg.actions.task_state.object_catalog
    spec = specs[cfg.object_spawn_slots[0]]
    env.object.cfg = cfg.scene.object
    # The rank's shard is one object variant: every world holds it (core/env.py records the clone layout).
    env.object_variant_layout = [0] * n
    env.object.data.body_mass = torch.full((n, 1), float(spec.mass_kg))
    com = torch.zeros(n, 1, 7)
    com[:, 0, :3] = torch.tensor(spec.center_of_mass_m)
    env.object.data.body_com_pose_b = com
    env.object.data.body_inertia = torch.tensor(spec.inertia_kg_m2, dtype=torch.float32).reshape(1, 1, 9).repeat(n, 1, 1)
    # The Newton solver is built: object_catalog checks the spawned mass properties at once.
    env.sim.backend_manager = SimpleNamespace(backend=SimpleNamespace(solver=object(), solver_init_callbacks=[]))
    return env


def _worker(rank, path, target_set_path):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{path}/gloo", rank=rank, world_size=2,
                            timeout=timedelta(seconds=120))
    try:
        from manipulation.tasks.kestrel.core.mdp.observations import object_indices
        from manipulation.tasks.kestrel.core.scene.object_catalog import object_catalog
        from manipulation.tasks.kestrel.task.course.rank_local import (
            LocalLadderTaskState, rank_layout, run_selection)
        from tests.kestrel.core.test_ladder_reset import _LadderReset
        from tests.kestrel.fakes import FakeActionManager, wrap_reset_env_cfg
        from tests.kestrel.core.test_target_selection import _tracker

        cfg = wrap_reset_env_cfg(target_set_path, rank_local=True)    # Kestrel's selection rule
        specs = cfg.actions.task_state.object_catalog
        shard = tuple(cfg.object_spawn_slots)
        # As env_cfg configures a rank: the configured catalog holds every object, the spawner the rank's shard.
        assert len(specs) == 2 and len(cfg.object_shards) == 2 and shard == tuple(cfg.object_shards[rank])
        assert len(shard) == 1
        selected = tuple(cfg.events.reset_scene.params["selected_target_ids"])
        n = 6
        env = _env(cfg, n)
        catalog = object_catalog(env)
        tracker = _tracker(n, env)
        env.action_manager = FakeActionManager(tracker)
        tracker.ladder = SimpleNamespace(ended_target=torch.zeros(n, dtype=torch.long),
                                         ended_h=torch.zeros(n, dtype=torch.long),
                                         ended_source=torch.zeros(n, dtype=torch.long))
        env.extras, env.common_step_counter = {"log": {}}, 0
        term = _LadderReset(SimpleNamespace(params=dict(cfg.events.reset_scene.params)), env)
        # One compact index over the rank's spawned objects; the configured slots beside it.
        assert catalog.count == 1 and catalog.keys == (specs[shard[0]].object_key,)
        assert catalog.global_slots == shard and catalog.configured_specs == tuple(specs)
        assert catalog.env_object_index.tolist() == [0] * n
        assert catalog.global_env_object_index.tolist() == [shard[0]] * n
        assert object_indices(env).tolist() == [shard[0]] * n
        # The reset's targets are the rank's own, all on its one object; the sampler normalizes over them.
        assert term._target_ids.tolist() == list(selected) and term._target_slot_object.tolist() == [0] * len(selected)
        sampler = term._target_sampler
        assert torch.allclose(sampler.probability.sum(), torch.tensor(1.0, dtype=torch.float64))
        slots = term._sample_target_slots(n, torch.arange(n))
        assert bool(((slots >= 0) & (slots < len(selected))).all())
        # The setup agreement over the real configuration (every rank's plan the same).
        from manipulation.tasks.kestrel.task.advantage_scale import (
            AdvantageScale, AdvantageScaleConfig)

        selection = run_selection(cfg)
        rows = term._target_sampler.row_labels
        runner = SimpleNamespace(task_env=SimpleNamespace(cfg=cfg), _reset_sampler=term, rank_selection=selection,
                                 rank_layout=rank_layout(cfg, selection),
                                 _continuation_pool=SimpleNamespace(ladder_identity={"rows": list(rows)}),
                                 metric_schema=lambda: (rows,), save_schedule=lambda: (100, True),
                                 _contract={"targets": list(cfg.global_target_ids)},
                                 cfg={"algorithm": {"schedule": "fixed"}, "num_steps_per_env": 16},
                                 _advantage_scale=AdvantageScale(
                                     SimpleNamespace(is_recurrent=False, hidden_output_dim=lambda: 4),
                                     AdvantageScaleConfig(), "cpu", distributed=True))
        state = LocalLadderTaskState(runner, "cpu")
        state.initialize()
        state.agree_setup(None)
        gathered = [None, None]
        dist.all_gather_object(gathered, (shard, selected))
        assert gathered[0][0] != gathered[1][0] and not set(gathered[0][1]) & set(gathered[1][1])
    finally:
        dist.destroy_process_group()


def test_two_ranks_build_their_reset_from_the_configured_global_catalog(tmp_path):
    from tests.kestrel.core.test_dataset_objects import _two_object_target_set

    target_set = str(_two_object_target_set(tmp_path))
    mp.spawn(_worker, args=(str(tmp_path), target_set), nprocs=2, join=True)

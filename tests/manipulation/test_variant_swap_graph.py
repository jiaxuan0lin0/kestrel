"""Reset-time object swaps under the captured physics step (Isaac Lab, Newton, MuJoCo Warp; the Kestrel reset's
object swap, core/mdp/arm_reset.py ``_swap_objects``).

The scene (table + one object with three basic variants of different collider counts, eight environments) runs one
fixed sequence of reset-time model writes, each followed by 40 physics steps of the object dropped from 2 cm:

1. a swap of six environments (``write_mesh_variant_to_sim``, -1 = keep for the other two) with every environment's
   mass and inertia written after it (the reset's swap + mass refresh: SHAPE_* | BODY_INERTIAL_PROPERTIES);
2. a mass write of three environments only (BODY_INERTIAL_PROPERTIES);
3. a restore: a swap back of four environments, their stored root state and their stored mass;
4. the revert of those masses;
5. the swaps of step 1 again (the recorded combination replayed);
6. a friction write (the pair-friction class factors of four environments, in place; no model flags).

Checked in each run: after every write each environment's body mass, centre of mass, inertia and their inverses are its
variant's (its centre of mass and inertia per unit mass as the variant authors them, the mass the one written), its live
collider rows are its variant's (count, type, source, scale), and MuJoCo Warp's body mass and inertia follow; the
model update never reallocates a model or MuJoCo Warp array. Across runs: the graph run (physics step captured, model
updates replayed from their graphs, manipulation/physics/newton/model_update_graph.py) and the eager run give
bit-identical MuJoCo Warp model fields and Newton body and shape arrays after every write (the mesh source pointers,
process addresses, excepted) and bit-identical body states after every 40 steps. The run
reports the per-write update time (eager notify vs graph replay) and the Warp mempool growth. Finally the variant
selection itself is recorded under a Warp capture and replayed (no host read or synchronization in it).

pytest runs this file as a script, once with the physics step captured in a CUDA graph and once eager.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
OBJECTS = pathlib.Path(os.environ.get("KESTREL_DATA") or REPO / "data") / "datasets/object_library/usd"
OBJECT_USDS = [
    OBJECTS / "s0.11/0cccfa31993d4397856cc17a0f734405.usd",
    OBJECTS / "s0.08/core_bottle_688eacb56a16702f9a6e43b878d5b335.usd",
    OBJECTS / "s0.11/63b96539e5da4fcebd868de736aa572e.usd",
]
NUM_ENVS = 8
STEPS = 40
SWAP = [1, -1, 2, 0, -1, 1, 2, 0]
BACK = [0, 0, -1, -1, 1, -1, -1, 2]
RESTORED = [0, 1, 4, 7]
MASS_ONLY = [0, 3, 5]
# The MuJoCo Warp model fields a reset-time update writes (P1's checklist) and the Newton body arrays.
MJW_FIELDS = ("geom_type", "geom_dataid", "geom_size", "geom_rbound", "geom_aabb", "geom_margin", "geom_gap",
              "geom_friction", "geom_solref", "geom_solimp", "geom_pos", "geom_quat", "body_mass", "body_inertia",
              "body_ipos", "body_iquat", "body_invweight0", "dof_invweight0", "body_subtreemass")
MODEL_FIELDS = ("body_mass", "body_inv_mass", "body_com", "body_inertia", "body_inv_inertia", "shape_flags",
                "shape_type", "shape_source_ptr", "shape_scale", "shape_transform")


def _run(mode: str, out: pathlib.Path) -> dict:
    cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), "--out", str(out)] + (["--eager"] if mode == "eager" else [])
    env = dict(os.environ, PYTHONPATH=f"{REPO}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    proc = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=1800)
    assert proc.returncode == 0, f"{mode} run failed:\n{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}"
    return json.loads(out.read_text())


def test_swaps_masses_and_restores_match_between_graph_and_eager(tmp_path):
    import numpy as np
    import pytest
    import warp as wp

    if not wp.is_cuda_available():
        pytest.skip("CUDA is unavailable")
    if not all(p.exists() for p in OBJECT_USDS):
        pytest.skip("basic object USDs are unavailable")
    reports = {mode: _run(mode, tmp_path / f"{mode}.json") for mode in ("graph", "eager")}
    for mode, report in reports.items():
        assert report["failures"] == [], f"{mode}: {report['failures'][:10]}"
        assert report["cuda_graph"] == (mode == "graph") and report["graphed_updates"] == (mode == "graph")
        assert report["selection_captured"], report
        assert len(set(report["shape_counts"])) == 3, report["shape_counts"]
    graph, eager = (np.load(tmp_path / f"{mode}.npz") for mode in ("graph", "eager"))
    assert sorted(graph.files) == sorted(eager.files) and len(graph.files) > 0
    # Mesh source pointers are addresses of each process's own copies (compared within a run, against the variant's).
    differ = [key for key in graph.files if not key.endswith("shape_source_ptr")
              and not np.array_equal(graph[key], eager[key], equal_nan=True)]
    assert differ == [], differ[:10]
    print(json.dumps({mode: report["timing_ms"] | {"mempool_growth_bytes": report["mempool_growth_bytes"],
                                                   "select_copy_launches": report["select_copy_launches"]}
                      for mode, report in reports.items()}))


def main() -> None:
    import argparse
    from types import SimpleNamespace

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--eager", action="store_true")
    add_launcher_args(parser)
    args = parser.parse_args()

    import time

    import numpy as np
    import torch
    import warp as wp

    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim import SimulationContext
    from isaaclab.utils import configclass, instantiate

    import newton
    from manipulation.physics.newton.contact_materials import ContactMaterialCfg
    from manipulation.physics.newton.isaaclab_solver import PairFrictionMJWarpSolverCfg, object_collision_props
    from manipulation.physics.newton.model_update_graph import graph_model_updates
    from manipulation.physics.newton.solver_cfg import PHYSICS_DT, newton_cfg

    materials = ContactMaterialCfg()

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        table = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            spawn=sim_utils.CuboidCfg(size=(0.6, 0.6, 0.05), collision_props=sim_utils.CollisionPropertiesCfg()),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.025)),
        )
        object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            spawn=sim_utils.MultiUsdFileCfg(usd_path=[str(p) for p in OBJECT_USDS], static=False,
                                            collision_props=object_collision_props(materials)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.12)),
        )

    physics = newton_cfg(NUM_ENVS, deterministic_mode="run_to_run", use_cuda_graph=not args.eager,
                         solver_cfg=PairFrictionMJWarpSolverCfg(contact_materials=materials))
    sim_cfg = sim_utils.SimulationCfg(dt=PHYSICS_DT, physics=physics)
    scene_cfg = SceneCfg(num_envs=NUM_ENVS, env_spacing=1.0)
    failures: list[str] = []
    arrays: dict[str, np.ndarray] = {}
    report = {"cuda_graph": not args.eager, "failures": failures}
    with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), args):
        sim = SimulationContext(sim_cfg)
        scene = instantiate(scene_cfg, sim)
        sim.reset()
        graph_model_updates(sim)
        obj = scene["object"]
        backend = sim.backend_manager.backend
        model = backend.model
        solver = backend.solver
        native = getattr(solver, "native", solver)
        report["graphed_updates"] = backend.capture is not None and solver.model_update_backend is backend
        device = sim.device
        env_ids = torch.arange(NUM_ENVS, device=device, dtype=torch.int64)
        bodies = obj._variant_body_indices.numpy()  # each world's object body
        shape_body = model.shape_body.numpy()
        rows = [np.flatnonzero(shape_body == b) for b in bodies]
        collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
        body_ids = torch.zeros(1, dtype=torch.int32, device=device)
        factors = wp.to_torch(solver.pair_friction.class_factors)
        held = [int(v) for v in obj.mesh_variant_ids.torch.tolist()]
        mass_written = model.body_mass.numpy()[bodies].astype(np.float64)

        def model_arrays() -> dict[str, np.ndarray]:
            return {name: getattr(model, name).numpy().copy() for name in MODEL_FIELDS}

        def mjw_arrays() -> dict[str, np.ndarray]:
            mjm = native.mjw_model
            return {name: getattr(mjm, name).numpy().copy() for name in MJW_FIELDS}

        def pointers() -> dict[str, int]:
            mjm = native.mjw_model
            return ({f"model.{n}": getattr(model, n).ptr for n in MODEL_FIELDS}
                    | {f"mjw.{n}": getattr(mjm, n).ptr for n in MJW_FIELDS})

        def drop() -> None:
            pose = obj.data.default_root_pose.torch.clone()
            pose[:, :3] += scene.env_origins
            pose[:, 2] = scene.env_origins[:, 2] + 0.02 + torch.arange(NUM_ENVS, device=device) * 1e-3
            obj.write_root_pose_to_sim_index(root_pose=pose)
            obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(NUM_ENVS, 6, device=device))

        def write_masses(ids: list[int], masses: np.ndarray) -> None:
            """The mass event's write (core/scene/object_density.py): the mass and the inertia of the same solid."""
            m = model.body_mass.numpy()[bodies[ids]]
            inertia = model.body_inertia.numpy()[bodies[ids]].reshape(len(ids), 9)
            scaled = inertia / m[:, None] * masses[:, None]
            index = torch.tensor(ids, device=device, dtype=torch.int32)
            obj.set_masses_index(masses=torch.tensor(masses, device=device, dtype=torch.float32)[:, None],
                                 body_ids=body_ids, env_ids=index)
            obj.set_inertias_index(inertias=torch.tensor(scaled, device=device, dtype=torch.float32)[:, None],
                                   body_ids=body_ids, env_ids=index)
            mass_written[ids] = masses

        def swap(variants: list[int]) -> None:
            obj.write_mesh_variant_to_sim(torch.tensor(variants, device=device, dtype=torch.int32), env_ids)
            for w, v in enumerate(variants):
                if v >= 0:
                    held[w] = v

        # Each variant's reference: selected in every world, its body's centre of mass, inertia per unit mass and live
        # collider rows (type, source, scale, transform).
        reference = []
        for k in range(len(OBJECT_USDS)):
            swap([k] * NUM_ENVS)
            flags = model.shape_flags.numpy()
            live = rows[0][(flags[rows[0]] & collide) != 0]
            local = live - rows[0][0]
            reference.append({
                "com": model.body_com.numpy()[bodies[0]].copy(),
                "inertia_per_mass": (model.body_inertia.numpy()[bodies[0]] / model.body_mass.numpy()[bodies[0]]).copy(),
                "mass": float(model.body_mass.numpy()[bodies[0]]),
                "live": local,
                "type": model.shape_type.numpy()[live].copy(),
                "source": model.shape_source_ptr.numpy()[live].copy(),
                "scale": model.shape_scale.numpy()[live].copy(),
            })
        report["shape_counts"] = [len(r["live"]) for r in reference]
        swap([0] * NUM_ENVS)
        mass_written[:] = reference[0]["mass"]
        drop()
        sim.step()
        start_pointers = pointers()
        wp.synchronize()
        pool_start = wp.get_mempool_used_mem_current(device) if wp.is_mempool_enabled(device) else 0

        def check(tag: str) -> None:
            mass = model.body_mass.numpy()[bodies]
            com = model.body_com.numpy()[bodies]
            inertia = model.body_inertia.numpy()[bodies]
            inv_mass = model.body_inv_mass.numpy()[bodies]
            inv_inertia = model.body_inv_inertia.numpy()[bodies]
            flags = model.shape_flags.numpy()
            for w in range(NUM_ENVS):
                ref = reference[held[w]]
                if not np.isclose(mass[w], mass_written[w], rtol=1e-6):
                    failures.append(f"{tag}: world {w} mass {mass[w]} != written {mass_written[w]}")
                if not np.allclose(com[w], ref["com"], rtol=0, atol=1e-7):
                    failures.append(f"{tag}: world {w} com {com[w]} != variant {held[w]}'s {ref['com']}")
                if not np.allclose(inertia[w] / mass[w], ref["inertia_per_mass"], rtol=1e-5, atol=1e-12):
                    failures.append(f"{tag}: world {w} inertia per mass differs from variant {held[w]}'s")
                if not np.isclose(inv_mass[w], 1.0 / mass[w], rtol=1e-6):
                    failures.append(f"{tag}: world {w} inverse mass {inv_mass[w]} != 1 / {mass[w]}")
                if not np.allclose(inv_inertia[w] @ inertia[w], np.eye(3), atol=1e-4):
                    failures.append(f"{tag}: world {w} inverse inertia is not the inertia's inverse")
                live = rows[w][(flags[rows[w]] & collide) != 0]
                if not np.array_equal(live - rows[w][0], ref["live"]):
                    failures.append(f"{tag}: world {w} live colliders {live - rows[w][0]} != variant {held[w]}'s")
                    continue
                for name in ("type", "source", "scale"):
                    values = getattr(model, {"type": "shape_type", "source": "shape_source_ptr",
                                             "scale": "shape_scale"}[name]).numpy()[live]
                    if not np.array_equal(values, ref[name]):
                        failures.append(f"{tag}: world {w} collider {name} differs from variant {held[w]}'s")
            # MuJoCo Warp's body mass and inertia (batched per world) follow the Newton body's.
            mjm = native.mjw_model
            body_mass, body_inertia = mjm.body_mass.numpy(), mjm.body_inertia.numpy()
            to_newton = native.mjc_body_to_newton.numpy()
            for w in range(NUM_ENVS):
                b = np.flatnonzero(to_newton[w] == bodies[w])
                if len(b) != 1:
                    failures.append(f"{tag}: world {w} object body has {len(b)} MuJoCo Warp bodies")
                    continue
                if not np.isclose(body_mass[w % len(body_mass), b[0]], mass[w], rtol=1e-6):
                    failures.append(f"{tag}: world {w} MuJoCo Warp body mass {body_mass[w % len(body_mass), b[0]]} "
                                    f"!= {mass[w]}")
                principal = np.sort(np.linalg.eigvalsh(inertia[w].astype(np.float64)))
                if not np.allclose(np.sort(body_inertia[w % len(body_inertia), b[0]]), principal, rtol=1e-4,
                                   atol=1e-12):
                    failures.append(f"{tag}: world {w} MuJoCo Warp principal inertia differs from the Newton body's")
            if pointers() != start_pointers:
                failures.append(f"{tag}: a model or MuJoCo Warp array was reallocated")

        def settle(tag: str, index: int) -> None:
            sim.step()
            scene.update(PHYSICS_DT)
            check(tag)
            for name, value in (mjw_arrays() | {f"model.{k}": v for k, v in model_arrays().items()}).items():
                arrays[f"{index}.{tag}.{name}"] = value
            for _ in range(STEPS - 1):
                sim.step()
                scene.update(PHYSICS_DT)
            arrays[f"{index}.{tag}.root_state"] = obj.data.root_state_w.torch.cpu().numpy().copy() \
                if hasattr(obj.data, "root_state_w") else obj.data.root_link_pose_w.torch.cpu().numpy().copy()
            arrays[f"{index}.{tag}.body_q"] = backend.state_0.body_q.numpy().copy() \
                if hasattr(backend, "state_0") else model.body_q.numpy().copy()

        rng = np.random.default_rng(7)
        # Each environment's own mass place (object_density.py): its mass is the place times its variant's mass.
        place = rng.uniform(0.5, 1.5, NUM_ENVS)

        def own(ids: list[int]) -> np.ndarray:
            return np.array([reference[held[w]]["mass"] for w in ids]) * place[ids]

        # 1. The reset's swap and every environment's mass refresh.
        drop()
        swap(SWAP)
        write_masses(list(range(NUM_ENVS)), own(list(range(NUM_ENVS))))
        settle("swap_mass", 1)
        stored = (obj.data.root_link_pose_w.torch.clone(), obj.data.root_com_vel_w.torch.clone())
        # 2. Mass only.
        drop()
        write_masses(MASS_ONLY, mass_written[MASS_ONLY] * rng.uniform(0.6, 1.4, len(MASS_ONLY)))
        settle("mass_only", 2)
        # 3. A restore: the swap back, the stored root state and the stored mass of the restored environments.
        swap(BACK)
        ids = torch.tensor(RESTORED, device=device, dtype=torch.int32)
        obj.write_root_pose_to_sim_index(root_pose=stored[0][ids.long()], env_ids=ids)
        obj.write_root_velocity_to_sim_index(root_velocity=stored[1][ids.long()], env_ids=ids)
        write_masses(RESTORED, np.array([reference[held[w]]["mass"] for w in RESTORED]) * 1.1)
        settle("restore", 3)
        # 4. The revert: the restored environments' own masses again.
        drop()
        write_masses(RESTORED, own(RESTORED))
        settle("revert", 4)
        # 5. The swap of step 1 again (its recorded combination replayed) with every environment's own mass.
        drop()
        swap(SWAP)
        write_masses(list(range(NUM_ENVS)), own(list(range(NUM_ENVS))))
        settle("swap_mass_again", 5)
        # 6. Friction: the class factors of four environments, in place.
        drop()
        factors[[1, 2, 5, 6]] = torch.tensor(rng.uniform(0.5, 1.5, (4, factors.shape[1])), device=device,
                                             dtype=factors.dtype)
        settle("friction", 6)

        # The update's cost: a write followed by one step against a plain step (20 each, after the recordings).
        def timed(write) -> float:
            torch.cuda.synchronize()
            start = time.perf_counter()
            for i in range(20):
                write(i)
                sim.step()
            torch.cuda.synchronize()
            return (time.perf_counter() - start) / 20 * 1e3

        plain = timed(lambda i: None)
        swaps = timed(lambda i: (swap(SWAP if i % 2 else BACK), write_masses(list(range(NUM_ENVS)), mass_written.copy())))
        masses = timed(lambda i: write_masses(MASS_ONLY, mass_written[MASS_ONLY].copy()))
        report["timing_ms"] = {"plain_step": plain, "swap_and_mass_update": swaps - plain, "mass_update": masses - plain}
        wp.synchronize()
        pool_end = wp.get_mempool_used_mem_current(device) if wp.is_mempool_enabled(device) else 0
        report["mempool_growth_bytes"] = int(pool_end - pool_start)
        # The selection itself under a Warp capture (a host read or a synchronizing call inside would fail the
        # capture), then replayed: each world holds its captured variant (BACK first, so SWAP changes every world it
        # names).
        swap(BACK)
        sim.step()
        selection = torch.tensor(SWAP, device=device, dtype=torch.int32)
        with wp.ScopedCapture(device=device) as capture:
            obj.write_mesh_variant_to_sim(selection, env_ids)
        wp.capture_launch(capture.graph)
        wp.synchronize()
        expected = [v if v >= 0 else held[w] for w, v in enumerate(SWAP)]
        report["selection_captured"] = obj.mesh_variant_ids.torch.tolist() == expected
        if not report["selection_captured"]:
            failures.append(f"captured selection: variants {obj.mesh_variant_ids.torch.tolist()} != {expected}")
        report["held_end"] = expected
        # The selection's launches: the body kernel, one copy per variant shape attribute (Newton's recorded copies),
        # Isaac Lab's id / mask kernels.
        report["select_copy_launches"] = len(model._variant_copy_launches())
    np.savez(pathlib.Path(args.out).with_suffix(".npz"), **arrays)
    pathlib.Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

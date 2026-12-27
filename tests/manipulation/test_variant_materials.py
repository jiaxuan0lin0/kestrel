"""Object variants keep the rigid contact material through reset-time swaps (Isaac Lab, Newton, MuJoCo Warp).

A variant selection copies the variant's own materials, gap / margin and MuJoCo shape attributes into the object's
rows, so the material has to sit on the variants: the object spawner authors it on the USD
(:func:`manipulation.physics.newton.isaaclab_solver.object_collision_props`). The scene (table + one object with three
basic variants, four environments) is checked after the initial selection and after three swaps, the second one
back to variant 0 everywhere:

- the live (colliding) object rows of the model: raw ``solref`` mode, ``solref``, ``solimp``, priority 0, gap, margin;
- the MuJoCo Warp geoms of those rows: ``geom_solref``, ``geom_solimp``;
- the first object-table contacts after the swap (the object is dropped from 5 mm): ``solref``, ``solimp``.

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
NUM_ENVS = 4
SWAPS = ([1, 2, 0, 1], [0, 0, 0, 0], [2, 0, 1, 2])


def _run(mode: str, out: pathlib.Path) -> dict:
    cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), "--out", str(out)] + (["--eager"] if mode == "eager" else [])
    env = dict(os.environ, PYTHONPATH=f"{REPO}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    proc = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=1200)
    assert proc.returncode == 0, f"{mode} run failed:\n{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}"
    return json.loads(out.read_text())


def test_variant_swaps_keep_the_object_material(tmp_path):
    import pytest
    import warp as wp

    if not wp.is_cuda_available():
        pytest.skip("CUDA is unavailable")
    if not all(p.exists() for p in OBJECT_USDS):
        pytest.skip("basic object USDs are unavailable")
    for mode in ("graph", "eager"):
        report = _run(mode, tmp_path / f"{mode}.json")
        assert report["checks"] == 1 + len(SWAPS), report
        assert report["contacts_checked"] == (1 + len(SWAPS)) * NUM_ENVS, report
        assert report["failures"] == [], f"{mode}: {report['failures'][:10]}"


def test_builder_variants_keep_the_rigid_material():
    """Plain Newton: variant builders get the material with :func:`apply_rigid_material` before
    ``add_body_variants``; the rows keep it through selections (CPU)."""
    import numpy as np
    import warp as wp

    import newton
    from manipulation.physics.newton.contact_materials import ContactMaterialCfg, apply_rigid_material
    from newton.solvers import SolverMuJoCo

    cfg = ContactMaterialCfg()
    builder = newton.ModelBuilder()
    SolverMuJoCo.register_custom_attributes(builder)
    body = builder.add_body(label="/Object")
    variants = []
    for k in range(3):
        v = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(v)
        b = v.add_body(label=f"variant_{k}")
        for i in range(k + 1):  # 1, 2, 3 colliders
            v.add_shape_box(b, hx=0.01, hy=0.02, hz=0.03, xform=wp.transform(wp.vec3(0.03 * i, 0.0, 0.0), wp.quat_identity()))
        apply_rigid_material(v, cfg)
        variants.append(v)
    builder.add_body_variants(body, variants)
    model = builder.finalize(device="cpu")
    collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
    for k, selection in enumerate((0, 2, 1, 0)):  # the finalized model holds variant 0
        if k:
            model.select_body_variants(wp.array([selection], dtype=wp.int32, device="cpu"),
                                       bodies=wp.array([body], dtype=wp.int32, device="cpu"))
        live = np.flatnonzero(model.shape_flags.numpy() & collide)
        assert len(live) == selection + 1
        mj = model.mujoco
        assert (mj.solref_mode.numpy()[live] == 1).all()
        np.testing.assert_allclose(mj.solref.numpy()[live], np.broadcast_to(cfg.rigid_solref, (len(live), 2)), rtol=1e-6)
        np.testing.assert_allclose(mj.geom_solimp.numpy()[live], np.broadcast_to(cfg.rigid_solimp, (len(live), 5)), rtol=1e-6)
        assert (mj.geom_priority.numpy()[live] == 0).all()
        np.testing.assert_allclose(model.shape_gap.numpy()[live], cfg.gap, rtol=1e-6)
        np.testing.assert_allclose(model.shape_margin.numpy()[live], cfg.margin, atol=1e-9)


def main() -> None:
    import argparse
    from types import SimpleNamespace

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--eager", action="store_true")
    add_launcher_args(parser)
    args = parser.parse_args()

    import numpy as np
    import torch

    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim import SimulationContext
    from isaaclab.utils import configclass, instantiate

    import newton
    from manipulation.physics.newton.contact_materials import ContactMaterialCfg, SurfaceClass
    from manipulation.physics.newton.isaaclab_solver import PairFrictionMJWarpSolverCfg, object_collision_props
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
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.1)),
        )

    physics = newton_cfg(NUM_ENVS, deterministic_mode="run_to_run", use_cuda_graph=not args.eager,
                         solver_cfg=PairFrictionMJWarpSolverCfg(contact_materials=materials))
    sim_cfg = sim_utils.SimulationCfg(dt=PHYSICS_DT, physics=physics)
    scene_cfg = SceneCfg(num_envs=NUM_ENVS, env_spacing=1.0)
    failures: list[str] = []
    report = {"cuda_graph": not args.eager, "checks": 0, "contacts_checked": 0, "failures": failures}
    with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), args):
        sim = SimulationContext(sim_cfg)
        scene = instantiate(scene_cfg, sim)
        sim.reset()
        obj = scene["object"]
        backend = sim.backend_manager.backend
        model = backend.model
        native = getattr(backend.solver, "native", backend.solver)
        cls = native.shape_table.shape_class
        object_rows = np.flatnonzero(cls == SurfaceClass.OBJECT)
        table_rows = np.flatnonzero(cls == SurfaceClass.TABLE)
        geom_to_shape = native.mjc_geom_to_newton_shape.numpy()  # (worlds, geoms)
        env_ids = torch.arange(NUM_ENVS, device=sim.device, dtype=torch.int64)
        collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
        solref = np.asarray(materials.rigid_solref, dtype=np.float32)
        solimp = np.asarray(materials.rigid_solimp, dtype=np.float32)

        def expect(tag: str, name: str, values: np.ndarray, target) -> None:
            bad = ~np.isclose(values, target, rtol=1e-5, atol=1e-7)
            bad = bad.reshape(len(values), -1).any(axis=1)
            if bad.any():
                failures.append(f"{tag}: {name} at {int(bad.sum())} rows, e.g. {values[bad][0].tolist()} != {np.asarray(target).tolist()}")

        def drop_and_check(tag: str) -> None:
            pose = obj.data.default_root_pose.torch.clone()
            pose[:, :3] += scene.env_origins
            obj.write_root_pose_to_sim_index(root_pose=pose)
            obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(NUM_ENVS, 6, device=sim.device))
            flags = model.shape_flags.numpy()
            live = object_rows[(flags[object_rows] & collide) != 0]
            mj = model.mujoco
            expect(tag, "solref_mode", mj.solref_mode.numpy()[live], 1)
            expect(tag, "solref", mj.solref.numpy()[live], solref)
            expect(tag, "solimp", mj.geom_solimp.numpy()[live], solimp)
            expect(tag, "priority", mj.geom_priority.numpy()[live], 0)
            expect(tag, "gap", model.shape_gap.numpy()[live], materials.gap)
            expect(tag, "margin", model.shape_margin.numpy()[live], materials.margin)
            if len(live) == 0:
                failures.append(f"{tag}: no live object rows")
            mjm = native.mjw_model
            geom_solref, geom_solimp = mjm.geom_solref.numpy(), mjm.geom_solimp.numpy()
            for w in range(geom_to_shape.shape[0]):
                geoms = np.flatnonzero(np.isin(geom_to_shape[w], live))
                expect(f"{tag} world {w}", "mjw geom_solref", geom_solref[w % len(geom_solref), geoms], solref)
                expect(f"{tag} world {w}", "mjw geom_solimp", geom_solimp[w % len(geom_solimp), geoms], solimp)
            touched = np.zeros(NUM_ENVS, dtype=bool)
            for _ in range(120):  # the object falls 0.1 m and settles
                sim.step()
                scene.update(PHYSICS_DT)
                data = native.mjw_data
                n = int(data.nacon.numpy()[0])
                geom, world = data.contact.geom.numpy()[:n], data.contact.worldid.numpy()[:n]
                shapes = np.stack([geom_to_shape[world, geom[:, 0]], geom_to_shape[world, geom[:, 1]]], axis=1)
                hit = np.isin(shapes, object_rows).any(axis=1) & np.isin(shapes, table_rows).any(axis=1)
                first = hit & ~touched[world]  # the first object-table contacts of each world
                if first.any():
                    expect(tag, "first contact solref", data.contact.solref.numpy()[:n][first], solref)
                    expect(tag, "first contact solimp", data.contact.solimp.numpy()[:n][first], solimp)
                    touched[np.unique(world[first])] = True
            report["contacts_checked"] += int(touched.sum())
            if not touched.all():
                failures.append(f"{tag}: no object-table contact in worlds {np.flatnonzero(~touched).tolist()}")
            report["checks"] += 1

        drop_and_check("initial selection")
        for k, variants in enumerate(SWAPS):
            obj.write_mesh_variant_to_sim(torch.tensor(variants, device=sim.device, dtype=torch.int32), env_ids)
            drop_and_check(f"swap {k} -> {variants}")
        report["variant_ids_end"] = obj.mesh_variant_ids.torch.tolist() if hasattr(obj.mesh_variant_ids, "torch") else None
    pathlib.Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

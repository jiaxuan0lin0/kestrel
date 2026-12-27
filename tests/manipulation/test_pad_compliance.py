"""Per-patch pad compliance on Newton: the pad's force-depth law is ``ke`` in N/m against raw-solref objects.

A box on a slide along the index pad's axis is pushed onto the pad with a constant force (gravity off, the hand's
joints held). The object keeps the scene's raw MuJoCo ``solref``; the pad contacts' ``solref`` comes from
:mod:`manipulation.physics.newton.pad_compliance`. At rest the depth-weighted patch depth ``sum d^2 / sum d`` must be
``F / ke`` for light and heavy boxes alike (Newton's own force-space law needs both shapes in force space and would
read the pad's gains as a mass-normalized time constant here), also where MuJoCo's 2 dt floor binds (the lightest box).
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
import warp as wp

import newton
from newton.solvers import SolverMuJoCo

from manipulation.physics.newton.contact_materials import FINGERS, ContactMaterialCfg, SurfaceClass, classify_shapes
from manipulation.physics.newton.pair_friction import (
    PairFrictionCfg,
    PairFrictionSolverMuJoCo,
    _shape_vertices,
    _transform_points,
    build_coverage_maps,
)
from manipulation.physics.newton.solver_cfg import PHYSICS_DT, collision_pipeline_kwargs, mjwarp_solver_kwargs

HAND_USD = (pathlib.Path(__file__).resolve().parents[2] / "assets/robots/h22_hifi_newton"
            / "right_h22_wave_high_res_MITmode.usda")
INDEX = FINGERS.index("index")
HALF = 0.008
FORCE = 10.0  # N
# kg. On the slide MuJoCo's translational inverse weight is 1 / (3 m): 5 g acts as a 15 g free object, below the mass
# at which the stiffness alone needs a time constant under MuJoCo's 2 dt floor (about 22 g free at ke 5800).
MASSES = (0.005, 0.015, 0.300)

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA is unavailable")


def _hand(b: newton.ModelBuilder) -> None:
    b.add_usd(str(HAND_USD), floating=False)
    for j, label in enumerate(b.joint_label):
        if label.split("/")[-1].startswith("right_") and b.joint_dof_dim[j][0] == 0 and b.joint_dof_dim[j][1] == 1:
            dof = b.joint_qd_start[j]
            b.joint_target_ke[dof] = 1.0e4
            b.joint_target_kd[dof] = 20.0
            b.joint_target_mode[dof] = int(newton.JointTargetMode.POSITION)
            b.joint_effort_limit[dof] = 1.0e6


def _quat_from_z(n: np.ndarray) -> np.ndarray:
    v = np.cross([0.0, 0.0, 1.0], n)
    q = np.array([v[0], v[1], v[2], 1.0 + float(n[2])])
    return q / np.linalg.norm(q)


def _slide_pose() -> wp.transform:
    """Box pose with its -z face 0.3 mm off the index pad apex and +z along the pad axis (outward)."""
    probe = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverMuJoCo.register_custom_attributes(probe)
    _hand(probe)
    model = probe.finalize(device="cpu")
    table = classify_shapes(model)
    maps = build_coverage_maps(model, table, PairFrictionCfg())
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    pad = int(table.pad_ids[0, INDEX])
    xf = state.body_q.numpy()[int(model.shape_body.numpy()[pad])].astype(np.float64)
    axis = maps.frame[INDEX][2].astype(np.float64)
    verts = _shape_vertices(model, pad)
    apex = verts[np.argmax(verts @ axis)]
    centre = _transform_points(xf, (apex + axis * (HALF + 0.0003))[None])[0]
    axis_w = _transform_points(np.r_[0.0, 0.0, 0.0, xf[3:]], axis[None])[0]
    return wp.transform(wp.vec3(*centre), wp.quat(*_quat_from_z(axis_w / np.linalg.norm(axis_w))))


def _world(mass: float, pose: wp.transform) -> newton.ModelBuilder:
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverMuJoCo.register_custom_attributes(b)
    _hand(b)
    inertia = mass * (2 * HALF) ** 2 / 6.0
    box = b.add_link(xform=pose, mass=mass, inertia=wp.mat33(np.eye(3) * inertia), label="/Object/box")
    b.add_shape_box(box, hx=HALF, hy=HALF, hz=HALF, cfg=newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.5),
                    label="/Object/box/collider")
    joint = b.add_joint_prismatic(-1, box, axis=(0.0, 0.0, -1.0), parent_xform=pose,
                                  child_xform=wp.transform_identity(), armature=0.0, label="/Object/slide")
    b.add_articulation([joint])
    return b


def _patch_depths(model, solver, contacts, table) -> tuple[list[float], float]:
    """Depth-weighted index-pad patch depth per world [m], and the deepest DP-shell penetration [m]."""
    count = int(contacts.rigid_contact_count.numpy()[0])
    shape0 = contacts.rigid_contact_shape0.numpy()[:count]
    shape1 = contacts.rigid_contact_shape1.numpy()[:count]
    cid = solver._contact_tid_to_cid.numpy()[:count]
    depth = np.where(cid >= 0, -solver.mjw_data.contact.dist.numpy()[np.maximum(cid, 0)], 0.0).clip(min=0.0)
    patch = []
    for w in range(table.pad_ids.shape[0]):  # two worlds
        pad = int(table.pad_ids[w, INDEX])
        d = depth[(shape0 == pad) | (shape1 == pad)]
        patch.append(float((d * d).sum() / d.sum()) if d.sum() > 0 else 0.0)
    shells = table.shell_ids[:, INDEX].reshape(-1)
    on_shell = np.isin(shape0, shells) | np.isin(shape1, shells)
    return patch, float(depth[on_shell].max(initial=0.0))


def test_depth_law_is_ke_against_raw_objects_independent_of_mass():
    pose = _slide_pose()
    scene = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverMuJoCo.register_custom_attributes(scene)
    for mass in MASSES:
        scene.add_world(_world(mass, pose))
    model = scene.finalize(device="cuda:0")
    materials = ContactMaterialCfg()
    solver = PairFrictionSolverMuJoCo(model, materials=materials, friction=PairFrictionCfg(), disable_sensors=True,
                                      **mjwarp_solver_kwargs("point"))
    table = solver.shape_table
    box_shapes = np.flatnonzero(table.shape_class == SurfaceClass.OBJECT)
    assert (model.mujoco.solref_mode.numpy()[box_shapes] == 1).all(), "the object must keep a raw solref"
    pipeline = newton.CollisionPipeline(model, **collision_pipeline_kwargs(len(MASSES), "point"))
    contacts = pipeline.contacts()
    state_0, state_1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    slide = [model.joint_qd_start.numpy()[j] for j, label in enumerate(model.joint_label) if label.endswith("slide")]
    joint_f = control.joint_f.numpy()
    samples, shell = [], 0.0
    for step in range(480):  # 0.5 s force ramp (a step force would carry the box through the pad in one step), 1.5 s hold
        joint_f[slide] = FORCE * min(1.0, (step + 1) / 120.0)
        control.joint_f.assign(joint_f)
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, PHYSICS_DT)
        state_0, state_1 = state_1, state_0
        if step >= 360:
            patch, deepest_shell = _patch_depths(model, solver, contacts, table)
            samples.append(patch)
            shell = max(shell, deepest_shell)
    assert np.isfinite(state_0.body_q.numpy()).all()
    assert shell == 0.0, "the press reached the DP shell"
    depth = np.mean(samples, axis=0)
    expected = FORCE / materials.pad_ke
    np.testing.assert_allclose(depth, expected, rtol=0.05)
    assert np.ptp(depth) < 0.03 * expected, f"depth depends on the object mass: {depth}"

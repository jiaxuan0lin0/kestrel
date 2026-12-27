"""Pair friction of the H22 hi-fi hand on Newton: surface classes, pad coverage and the per-contact kernel.

1. Classification and coefficients: synthetic contacts on the pad, on the DP shell under the pad (covered), on the
   shell away from it (uncovered), on skin, metal, an object and the table; per-world friction randomization.
2. The kernel inside the captured physics step: a box pressed onto the index pad, stepped eagerly and as one CUDA
   graph (deterministic Newton and MuJoCo Warp), gives identical trajectories and contact friction, and the contact
   friction is the pair value.
"""

from __future__ import annotations

import pathlib
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

import newton
from newton.solvers import SolverMuJoCo

from manipulation.physics.newton.contact_materials import FINGERS, ContactMaterialCfg, SurfaceClass, classify_shapes
from manipulation.physics.newton.pad_compliance import PadPatchCompliance
from manipulation.physics.newton.pair_friction import (
    PadTorsionCfg,
    PairFriction,
    PairFrictionCfg,
    PairFrictionSolverMuJoCo,
    _shape_vertices,
    _transform_points,
    vec5,
)
from manipulation.physics.newton.solver_cfg import PHYSICS_DT, collision_pipeline_kwargs, mjwarp_solver_kwargs

HAND_USD = (pathlib.Path(__file__).resolve().parents[2] / "assets/robots/h22_hifi_newton"
            / "right_h22_wave_high_res_MITmode.usda")
INDEX = FINGERS.index("index")

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA is unavailable")


BOX_HALF = 0.008


def world_builder(box_pose: wp.transform | None = None) -> newton.ModelBuilder:
    """One world: the fixed hand (joints held), a 20 g box under /Object and a static table box under /Table."""
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverMuJoCo.register_custom_attributes(b)
    b.add_usd(str(HAND_USD), floating=False)
    for j, label in enumerate(b.joint_label):
        if label.split("/")[-1].startswith("right_") and b.joint_dof_dim[j][0] == 0 and b.joint_dof_dim[j][1] == 1:
            dof = b.joint_qd_start[j]
            b.joint_target_ke[dof] = 1.0e3
            b.joint_target_kd[dof] = 2.0
            b.joint_target_mode[dof] = int(newton.JointTargetMode.POSITION)
    pose = box_pose if box_pose is not None else wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity())
    inertia = 0.02 * (2 * BOX_HALF) ** 2 / 6.0
    box = b.add_body(xform=pose, mass=0.02, inertia=wp.mat33(np.eye(3) * inertia), label="/Object/box")
    b.add_shape_box(box, hx=BOX_HALF, hy=BOX_HALF, hz=BOX_HALF,
                    cfg=newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.5), label="/Object/box/collider")
    b.add_shape_box(-1, xform=wp.transform(wp.vec3(0.0, 0.0, -0.5), wp.quat_identity()), hx=0.3, hy=0.3, hz=0.01,
                    cfg=newton.ModelBuilder.ShapeConfig(mu=0.2), label="/Table/top")
    link = b.add_body(xform=wp.transform(wp.vec3(-0.3, 0.0, 0.0), wp.quat_identity()), mass=1.0,
                      inertia=wp.mat33(np.eye(3) * 1e-3), label="/Robot/fr3_link7")
    b.add_shape_box(link, hx=0.02, hy=0.02, hz=0.02, cfg=newton.ModelBuilder.ShapeConfig(density=0.0),
                    label="/Robot/fr3_link7/collider")
    return b


def build(worlds: int, **kwargs) -> newton.Model:
    scene = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverMuJoCo.register_custom_attributes(scene)
    for _ in range(worlds):
        scene.add_world(world_builder(**kwargs))
    return scene.finalize(device="cuda:0")


def test_classes_and_pair_coefficients():
    model = build(worlds=2)
    table = classify_shapes(model)
    shape_class, cover = table.shape_class, table.cover_finger
    world = model.shape_world.numpy()
    assert (table.pad_ids >= 0).all() and (table.shell_ids[:, :, 0] >= 0).all()
    for w in (0, 1):
        assert (shape_class[(world == w)] == SurfaceClass.PAD).sum() >= len(FINGERS)
        assert (shape_class[(world == w)] == SurfaceClass.OBJECT).sum() == 1
        assert (shape_class[(world == w)] == SurfaceClass.TABLE).sum() == 1
    cfg = PairFrictionCfg()
    friction = PairFriction(model, table, cfg)
    maps = friction.maps

    # Points in the index DP body frame from the coverage map: a covered cell's front surface, the same cell 5 mm
    # below it (the shell's interior / back side), and a cell outside the pad silhouette.
    floor = maps.floor[INDEX]
    covered = np.argwhere(floor < 1e29)
    assert len(covered) > 0.2 * floor.size, "the pad must cover a sizeable part of the DP map"
    i, j = covered[len(covered) // 2]
    frame, origin, lower, cell = maps.frame[INDEX], maps.origin[INDEX], maps.lower[INDEX], maps.cell[INDEX]

    def dp_point(ci, cj, height):
        u, v = lower + (np.array([ci, cj]) + 0.5) * cell
        return origin + u * frame[0] + v * frame[1] + height * frame[2]

    front = floor[i, j] + cfg.cover_tolerance
    p_covered = dp_point(i, j, front)
    p_back = dp_point(i, j, front - 0.005)
    outside = np.argwhere(floor >= 1e29)
    p_outside = dp_point(*outside[0], front)

    def first(mask, w=0):
        return int(np.flatnonzero(mask & (world == w))[0])

    pad = {w: int(table.pad_ids[w, INDEX]) for w in (0, 1)}
    shell = int(table.shell_ids[0, INDEX, 0])
    skin_off_dp = first((shape_class == SurfaceClass.SKIN) & (cover < 0))
    metal = first(shape_class == SurfaceClass.METAL)
    obj = {w: first(shape_class == SurfaceClass.OBJECT, w) for w in (0, 1)}
    tab = {w: first(shape_class == SurfaceClass.TABLE, w) for w in (0, 1)}
    zero = np.zeros(3)
    rows = [  # shape0, point0, shape1, point1, expected classes
        (pad[0], zero, obj[0], zero, SurfaceClass.PAD, SurfaceClass.OBJECT),
        (shell, p_covered, obj[0], zero, SurfaceClass.PAD, SurfaceClass.OBJECT),
        (obj[0], zero, shell, p_covered, SurfaceClass.OBJECT, SurfaceClass.PAD),
        (shell, p_back, obj[0], zero, SurfaceClass.SKIN, SurfaceClass.OBJECT),
        (shell, p_outside, obj[0], zero, SurfaceClass.SKIN, SurfaceClass.OBJECT),
        (shell, p_covered, tab[0], zero, SurfaceClass.PAD, SurfaceClass.TABLE),
        (skin_off_dp, zero, tab[0], zero, SurfaceClass.SKIN, SurfaceClass.TABLE),
        (metal, zero, obj[0], zero, SurfaceClass.METAL, SurfaceClass.OBJECT),
        (obj[0], zero, tab[0], zero, SurfaceClass.OBJECT, SurfaceClass.TABLE),
        (pad[1], zero, obj[1], zero, SurfaceClass.PAD, SurfaceClass.OBJECT),  # world 1: randomized
    ]
    n = len(rows)
    capacity = n + 2  # two slots beyond the count stay untouched
    dev = "cuda:0"
    contacts = SimpleNamespace(
        rigid_contact_count=wp.array([n], dtype=wp.int32, device=dev),
        rigid_contact_shape0=wp.array([r[0] for r in rows] + [pad[0], pad[0]], dtype=wp.int32, device=dev),
        rigid_contact_shape1=wp.array([r[2] for r in rows] + [obj[0], obj[0]], dtype=wp.int32, device=dev),
        rigid_contact_point0=wp.array([r[1] for r in rows] + [zero, zero], dtype=wp.vec3, device=dev),
        rigid_contact_point1=wp.array([r[3] for r in rows] + [zero, zero], dtype=wp.vec3, device=dev),
    )
    tid_to_cid = wp.array(np.arange(capacity, dtype=np.int32), device=dev)
    nacon = wp.array([n], dtype=wp.int32, device=dev)
    initial = np.tile(np.array([9.0, 9.0, 9.0, 7.0, 7.0], np.float32), (capacity, 1))
    contact_friction = wp.array(initial, dtype=vec5, device=dev)
    scale = wp.to_torch(friction.class_factors)
    scale[1, SurfaceClass.PAD] = 1.5
    scale[1, SurfaceClass.OBJECT] = 0.8
    friction.launch(contacts, tid_to_cid, nacon, contact_friction, capacity)
    out = contact_friction.numpy()
    pair = cfg.table()
    expected = {(SurfaceClass.PAD, SurfaceClass.OBJECT): 0.65, (SurfaceClass.SKIN, SurfaceClass.OBJECT): 0.55,
                (SurfaceClass.METAL, SurfaceClass.OBJECT): 0.30, (SurfaceClass.PAD, SurfaceClass.TABLE): 0.5,
                (SurfaceClass.SKIN, SurfaceClass.TABLE): 0.4, (SurfaceClass.OBJECT, SurfaceClass.TABLE): 0.35}
    for k, (_, _, _, _, a, b) in enumerate(rows):
        mu = pair[a, b] * ((0.8 * 1.5 + 0.5 * 0.8) / 1.3 if k == n - 1 else 1.0)
        key = (a, b) if (a, b) in expected else (b, a)
        assert pair[a, b] == pytest.approx(expected[key]), key
        # No torsion without the pad patches (the default pair radius 0: MuJoCo's floor) but object-table's 1 mm.
        spin = mu * 0.001 if {a, b} == {SurfaceClass.OBJECT, SurfaceClass.TABLE} else 1e-5
        np.testing.assert_allclose(out[k, :3], [mu, mu, spin], rtol=1e-6, err_msg=f"row {k}")
        np.testing.assert_array_equal(out[k, 3:], [7.0, 7.0])  # rolling as converted
    np.testing.assert_array_equal(out[n:], initial[n:])


def test_finger_shape_id_map():
    """Per world and finger: the pad is that finger's elastomer collider and the shells are the other colliders of
    the same DP body, all in the row's world."""
    model = build(worlds=3)
    table = classify_shapes(model)
    labels = np.asarray(model.shape_label)
    body = model.shape_body.numpy()
    world = model.shape_world.numpy()
    colliding = (model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0
    assert table.pad_ids.shape == (3, len(FINGERS)) and table.shell_ids.shape[:2] == (3, len(FINGERS))
    for w in range(3):
        for f, name in enumerate(FINGERS):
            pad = int(table.pad_ids[w, f])
            shells = table.shell_ids[w, f][table.shell_ids[w, f] >= 0]
            assert f"right_{name}_elastomer" in labels[pad] and world[pad] == w
            assert model.body_label[body[pad]].endswith(f"right_{name}_DP")
            expected = np.flatnonzero((body == body[pad]) & colliding & (np.arange(len(body)) != pad))
            assert len(shells) >= 1 and sorted(shells.tolist()) == expected.tolist()
            assert (world[shells] == w).all()


def _launch_rows(friction: PairFriction, rows) -> np.ndarray:
    """Run the kernel on synthetic contacts ``(shape0, point0, shape1, point1)``; returns their friction rows."""
    dev = "cuda:0"
    n = len(rows)
    contacts = SimpleNamespace(
        rigid_contact_count=wp.array([n], dtype=wp.int32, device=dev),
        rigid_contact_shape0=wp.array([r[0] for r in rows], dtype=wp.int32, device=dev),
        rigid_contact_shape1=wp.array([r[2] for r in rows], dtype=wp.int32, device=dev),
        rigid_contact_point0=wp.array([r[1] for r in rows], dtype=wp.vec3, device=dev),
        rigid_contact_point1=wp.array([r[3] for r in rows], dtype=wp.vec3, device=dev),
    )
    contact_friction = wp.zeros(n, dtype=vec5, device=dev)
    friction.launch(contacts, wp.array(np.arange(n, dtype=np.int32), device=dev),
                    wp.array([n], dtype=wp.int32, device=dev), contact_friction, n)
    return contact_friction.numpy()


def test_default_table_with_factors_is_the_physx_average():
    """Default pairs with randomized factors equal PhysX's average combine of the randomized materials."""
    model = build(worlds=2)
    table = classify_shapes(model)
    cfg = PairFrictionCfg()
    friction = PairFriction(model, table, cfg)
    world = model.shape_world.numpy()
    shape_class, cover = table.shape_class, table.cover_finger
    representative = {c: int(np.flatnonzero((shape_class == c) & (world == 1) & (cover < 0))[0]) for c in SurfaceClass}
    factors = np.random.default_rng(7).uniform(0.5, 2.0, size=len(SurfaceClass)).astype(np.float32)
    wp.to_torch(friction.class_factors)[1] = wp.to_torch(wp.array(factors, device="cuda:0"))
    material = cfg.material_values()
    zero = np.zeros(3)
    pairs = [(a, b) for a in SurfaceClass for b in SurfaceClass if a <= b]
    out = _launch_rows(friction, [(representative[a], zero, representative[b], zero) for a, b in pairs])
    for k, (a, b) in enumerate(pairs):
        physx = 0.5 * (material[a] * factors[a] + material[b] * factors[b])
        np.testing.assert_allclose(out[k, :2], [physx, physx], rtol=1e-5, err_msg=f"{a.name}-{b.name}")
        # No torsion off the pads (no pad patches here) but object-table's 1 mm (user 12-18).
        spin = physx * 0.001 if (a, b) == (SurfaceClass.OBJECT, SurfaceClass.TABLE) else 1e-5
        assert out[k, 2] == pytest.approx(spin, rel=1e-5), f"{a.name}-{b.name}"


def test_torsion_table_and_pad_depth_rule():
    """Per-pair torsional radius (pad pairs only here; every other pair at MuJoCo's floor) and the experimental pad
    rule r_t = clamp(gain_f delta^exponent, r_min, r_max) from the pad patch's pooled depth."""
    model = build(worlds=2)
    table = classify_shapes(model)
    rule = PadTorsionCfg(gain=(0.02, 0.015, 0.015, 0.015, 0.015), exponent=0.25, r_min=0.001, r_max=0.004)
    cfg = PairFrictionCfg(torsion_radius=0.0, pad_torsion=rule,
                          torsion_pairs=tuple((SurfaceClass.PAD, SurfaceClass(c), 0.003)
                                              for c in range(len(SurfaceClass))))
    friction = PairFriction(model, table, cfg)
    pads = PadPatchCompliance.from_table(model, table)
    world = model.shape_world.numpy()
    shape_class, cover = table.shape_class, table.cover_finger

    def first(c, w=1):
        return int(np.flatnonzero((shape_class == c) & (world == w) & (cover < 0))[0])

    pad, thumb, obj, tab = int(table.pad_ids[1, INDEX]), int(table.pad_ids[1, 0]), first(SurfaceClass.OBJECT), \
        first(SurfaceClass.TABLE)
    slot, key = pads.pad_slot.numpy(), pads.shape_key.numpy()
    depth = pads.patch_depth.numpy()
    depth[slot[pad] * pads.num_keys + key[obj], 1] = 1_000_000  # 1 mm
    depth[slot[thumb] * pads.num_keys + key[obj], 1] = 30_000_000  # 30 mm: clamped to r_max
    pads.patch_depth.assign(depth)  # the pad-table patch stays at 0: clamped to r_min
    zero = np.zeros(3)
    rows = [(pad, obj), (obj, pad), (thumb, obj), (pad, tab), (first(SurfaceClass.SKIN), obj),
            (first(SurfaceClass.METAL), obj), (obj, tab)]
    dev = "cuda:0"
    n = len(rows)
    contacts = SimpleNamespace(
        rigid_contact_count=wp.array([n], dtype=wp.int32, device=dev),
        rigid_contact_shape0=wp.array([r[0] for r in rows], dtype=wp.int32, device=dev),
        rigid_contact_shape1=wp.array([r[1] for r in rows], dtype=wp.int32, device=dev),
        rigid_contact_point0=wp.array([zero] * n, dtype=wp.vec3, device=dev),
        rigid_contact_point1=wp.array([zero] * n, dtype=wp.vec3, device=dev),
    )
    out = wp.zeros(n, dtype=vec5, device=dev)
    friction.launch(contacts, wp.array(np.arange(n, dtype=np.int32), device=dev),
                    wp.array([n], dtype=wp.int32, device=dev), out, n, pads)
    out = out.numpy()
    radius = [0.015 * 1e-3 ** 0.25, 0.015 * 1e-3 ** 0.25, 0.004, 0.001, None, None, None]
    for k, r in enumerate(radius):
        if r is None:  # no torsion: MuJoCo's floor
            assert out[k, 2] == pytest.approx(1e-5), k
        else:
            np.testing.assert_allclose(out[k, 2], out[k, 0] * r, rtol=1e-5, err_msg=f"row {k}")
    # Without the pad patches the pad pairs take their table radius.
    out2 = wp.zeros(n, dtype=vec5, device=dev)
    friction.launch(contacts, wp.array(np.arange(n, dtype=np.int32), device=dev),
                    wp.array([n], dtype=wp.int32, device=dev), out2, n)
    np.testing.assert_allclose(out2.numpy()[:4, 2], out2.numpy()[:4, 0] * 0.003, rtol=1e-5)


def test_coverage_area_report():
    """Pad-covered DP shell area per finger (reported; the pad must cover most of the DP's front)."""
    model = build(worlds=1)
    maps = PairFriction(model, classify_shapes(model)).maps
    area_mm2 = [(maps.floor[f] < 1e29).sum() * (1e3 * maps.cell[f]) ** 2 for f in range(len(FINGERS))]
    print("covered shell area [mm^2]:", dict(zip(FINGERS, np.round(area_mm2, 1))))
    assert all(a > 50.0 for a in area_mm2)


def _quat_from_z(n: np.ndarray) -> np.ndarray:
    """Quaternion (x, y, z, w) rotating +z onto the unit vector n."""
    v = np.cross([0.0, 0.0, 1.0], n)
    c = float(n[2])
    if np.linalg.norm(v) < 1e-9:
        return np.array([0.0, 0.0, 0.0, 1.0]) if c > 0 else np.array([1.0, 0.0, 0.0, 0.0])
    q = np.array([v[0], v[1], v[2], 1.0 + c])
    return q / np.linalg.norm(q)


def _pressed_box_model() -> tuple[newton.Model, int]:
    """One world with the box face 0.5 mm inside the index pad apex (in contact from the first step)."""
    probe = build(worlds=1)
    table = classify_shapes(probe)
    maps = PairFriction(probe, table).maps
    state = probe.state()
    newton.eval_fk(probe, probe.joint_q, probe.joint_qd, state)
    dp_body = int(probe.shape_body.numpy()[table.pad_ids[0, INDEX]])
    xf = state.body_q.numpy()[dp_body].astype(np.float64)
    axis = maps.frame[INDEX][2].astype(np.float64)
    pad = _shape_vertices(probe, int(table.pad_ids[0, INDEX]))
    apex = pad[np.argmax(pad @ axis)]
    centre_w = _transform_points(xf, (apex + axis * (BOX_HALF - 0.0005))[None])[0]
    axis_w = _transform_points(np.r_[0.0, 0.0, 0.0, xf[3:]], axis[None])[0]
    q = _quat_from_z(axis_w / np.linalg.norm(axis_w))
    model = build(worlds=1, box_pose=wp.transform(wp.vec3(*centre_w), wp.quat(*q)))
    box = [i for i, label in enumerate(model.body_label) if label.endswith("/Object/box")][0]
    return model, box


def _run(graph: bool, steps: int = 120):
    model, box = _pressed_box_model()
    mode = wp.DeterministicMode.RUN_TO_RUN
    solver = PairFrictionSolverMuJoCo(model, materials=ContactMaterialCfg(), friction=PairFrictionCfg(),
                                      deterministic=mode, disable_sensors=True, **mjwarp_solver_kwargs("point"))
    pipeline = newton.CollisionPipeline(model, deterministic=mode, **collision_pipeline_kwargs(1, "point"))
    contacts = pipeline.contacts()
    state, control = model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)

    def step():
        pipeline.collide(state, contacts)
        solver.step(state, state, control, contacts, PHYSICS_DT)

    step()  # eager warm-up (sizes the conversion buffers before any capture)
    captured = None
    if graph:
        with wp.ScopedCapture() as capture:
            step()
        captured = capture.graph
    poses, frictions = [], []
    for _ in range(steps):
        if captured is not None:
            wp.capture_launch(captured)
        else:
            step()
        poses.append(state.body_q.numpy()[box].copy())
        count = int(solver.mjw_data.nacon.numpy()[0])
        frictions.append(np.sort(solver.mjw_data.contact.friction.numpy()[:count, :3], axis=0))
    return np.array(poses), frictions, solver


def test_kernel_inside_captured_step_matches_eager():
    eager_pose, eager_friction, _ = _run(graph=False)
    graph_pose, graph_friction, solver = _run(graph=True)
    np.testing.assert_array_equal(graph_pose, eager_pose)
    assert len(eager_friction) == len(graph_friction)
    for a, b in zip(eager_friction, graph_friction):
        np.testing.assert_array_equal(a, b)
    touched = [f for f in graph_friction if len(f)]
    assert touched, "the box never touched the hand"
    pad_object = PairFrictionCfg().table()[SurfaceClass.PAD, SurfaceClass.OBJECT]
    values = np.concatenate([f[:, 0] for f in touched])
    assert np.isclose(values, pad_object).any(), f"no pad-object contact; sliding coefficients seen {np.unique(values)}"
    # The default torsion (each column sorted on its own): MuJoCo's floor off the pads, object-table mu x 1 mm, the pad
    # rule's mu r_t within [mu r_min, mu r_max] on the pad contacts, which the pressed box makes.
    spins = np.concatenate([f[:, 2] for f in touched])
    rule = PairFrictionCfg().pad_torsion
    object_table = PairFrictionCfg().table()[SurfaceClass.OBJECT, SurfaceClass.TABLE] * 0.001
    off_pads = np.isclose(spins, 1e-5) | np.isclose(spins, object_table, rtol=1e-5, atol=0.0)
    assert (~off_pads).any(), "no pad torsion"
    assert ((spins[~off_pads] >= values.min() * rule.r_min * (1 - 1e-5))
            & (spins[~off_pads] <= values.max() * rule.r_max * (1 + 1e-5))).all()

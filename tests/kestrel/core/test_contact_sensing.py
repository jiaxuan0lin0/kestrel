"""The fused contact sensing on Newton + MuJoCo Warp (core/sensing/contact_sensing.py).

Physics scene per world: the fixed H22 hi-fi hand (joints held), a 20 g box under /Object and a static table under
/Table: a box resting on the table carries its weight as an upward object-table force (sign and partner of the
solver's contact force), and every hand row's load equals Newton's SensorContact with the box pressed into the index
pad (the pad row and the DP shell row are told apart by shape). On a hand-written contact buffer: faults (invalid rows,
capacity overflow) reach the witnesses and the safety latch, the normal turns with the collision-time pose, and the
finger support sees point loads before they cancel.
"""

from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest
import torch
import warp as wp

import newton
from newton.solvers import SolverMuJoCo

from manipulation.physics.newton.contact_materials import FINGERS, ContactMaterialCfg
from manipulation.physics.newton.pair_friction import (
    PairFriction,
    PairFrictionCfg,
    PairFrictionSolverMuJoCo,
    _shape_vertices,
    _transform_points,
)
from manipulation.physics.newton.solver_cfg import PHYSICS_DT, collision_pipeline_kwargs, mjwarp_solver_kwargs

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA is unavailable")

HAND_USD = (pathlib.Path(__file__).resolve().parents[3] / "assets/robots/h22_hifi_newton"
            / "right_h22_wave_high_res_MITmode.usda")
BOX_HALF = 0.008
BOX_MASS = 0.02
TABLE_TOP_Z = -0.49
INDEX = FINGERS.index("index")
DEVICE = "cuda:0"


def world_builder(box_pose: wp.transform, gravity: float) -> newton.ModelBuilder:
    b = newton.ModelBuilder(gravity=(0.0, 0.0, gravity))
    SolverMuJoCo.register_custom_attributes(b)
    b.add_usd(str(HAND_USD), floating=False)
    for j, label in enumerate(b.joint_label):
        if label.split("/")[-1].startswith("right_") and b.joint_dof_dim[j][0] == 0 and b.joint_dof_dim[j][1] == 1:
            dof = b.joint_qd_start[j]
            b.joint_target_ke[dof] = 1.0e3
            b.joint_target_kd[dof] = 2.0
            b.joint_target_mode[dof] = int(newton.JointTargetMode.POSITION)
    inertia = BOX_MASS * (2 * BOX_HALF) ** 2 / 6.0
    box = b.add_body(xform=box_pose, mass=BOX_MASS, inertia=wp.mat33(np.eye(3) * inertia), label="/Object/box")
    b.add_shape_box(box, hx=BOX_HALF, hy=BOX_HALF, hz=BOX_HALF,
                    cfg=newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.5), label="/Object/box/collider")
    b.add_shape_box(-1, xform=wp.transform(wp.vec3(0.0, 0.0, TABLE_TOP_Z - 0.01), wp.quat_identity()),
                    hx=0.3, hy=0.3, hz=0.01, cfg=newton.ModelBuilder.ShapeConfig(mu=0.2), label="/Table/top")
    return b


def build(worlds: int, box_pose: wp.transform, gravity: float) -> newton.Model:
    """``worlds`` worlds of the hand, the box and the table; 0: one environment built without worlds (every shape
    global, world -1)."""
    if worlds == 0:
        return world_builder(box_pose, gravity).finalize(device=DEVICE)
    scene = newton.ModelBuilder(gravity=(0.0, 0.0, gravity))
    SolverMuJoCo.register_custom_attributes(scene)
    for _ in range(worlds):
        scene.add_world(world_builder(box_pose, gravity))
    return scene.finalize(device=DEVICE)


class Scene:
    """The pair-friction solver and the collision pipeline with MuJoCo Warp's contact forces, and the sensing (the
    solver keyword arguments overridden by ``solver_overrides``, e.g. a small ``njmax``; the pipeline's by
    ``pipeline_overrides``, e.g. a small ``rigid_contact_max``)."""

    def __init__(self, model: newton.Model, pipeline_overrides: dict | None = None, **solver_overrides):
        from manipulation.robots.h22_common import H22_DISTAL_PHALANX_BODY_NAMES, H22_HARD_HAND_BODY_NAMES
        from manipulation.tasks.kestrel.core.scene.scene_cfg import HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES
        from manipulation.tasks.kestrel.core.sensing import contact_sensing as cs

        self.model = model
        self.solver = PairFrictionSolverMuJoCo(model, materials=ContactMaterialCfg(), friction=PairFrictionCfg(),
                                               **{**mjwarp_solver_kwargs("point"), **solver_overrides})
        self.pipeline = newton.CollisionPipeline(model, **{**collision_pipeline_kwargs(max(model.world_count, 1), "point"),
                                                           **(pipeline_overrides or {})})
        self.contacts = self.pipeline.contacts()
        kinds = [self.solver.ObservableKind.CONTACT_F, self.solver.ObservableKind.OVERFLOW]
        self.observables = self.solver.observables(kinds, contacts=self.contacts)
        self.state_0, self.state_1, self.control = model.state(), model.state(), model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, self.state_0)
        hard = len(H22_HARD_HAND_BODY_NAMES)
        names = HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES
        rows = cs.hand_contact_rows(names[:hard], H22_HARD_HAND_BODY_NAMES, names[hard:],
                                    H22_DISTAL_PHALANX_BODY_NAMES)
        self.layout = cs.build_contact_layout(model, self.solver.shape_table, rows, ())
        source = cs.NewtonContactSource(contacts=lambda: self.contacts, contact_f=lambda: self.observables.contact_f,
                                        overflow=lambda: self.observables.overflow, body_q=lambda: self.state_0.body_q)
        self.sensing = cs.ContactSensing(self.layout, source, DEVICE)
        self.sensing.bind_model(model)
        self.cs = cs

    def step(self) -> None:
        self.pipeline.collide(self.state_0, self.contacts)
        self.sensing.snapshot_collision_pose()   # Isaac Lab's pre-actuator hook: after the collision, before the solve
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, PHYSICS_DT,
                         observables=self.observables)
        self.state_0.assign(self.state_1)

    def shapes(self, partner: int) -> np.ndarray:
        return np.flatnonzero(self.layout.shape_partner == partner)


@pytest.mark.parametrize("worlds", [4, 0])
def test_resting_box_carries_its_weight(worlds):
    """Object-table force = (0, 0, m g) on the box from the table; the hand, far above, has no load. Also for a model
    built without worlds (its shapes global: environment 0)."""
    g = 9.81
    pose = wp.transform(wp.vec3(0.2, 0.2, TABLE_TOP_Z + BOX_HALF + 0.0005), wp.quat_identity())
    scene = Scene(build(worlds, pose, -g))
    envs = max(worlds, 1)
    assert scene.layout.num_envs == envs
    assert (scene.layout.shape_env == np.maximum(scene.model.shape_world.numpy(), 0)).all()
    for _ in range(240):
        scene.step()
    force = torch.zeros(envs, 3, device=DEVICE)
    for _ in range(24):
        scene.step()
        scene.sensing.sample()
        force += scene.sensing.object_table_force_w
    force /= 24
    weight = BOX_MASS * g
    torch.testing.assert_close(force[:, 2], torch.full((envs,), weight, device=DEVICE), rtol=1e-3, atol=0.0)
    assert float(torch.linalg.vector_norm(force[:, :2], dim=-1).max()) < 1e-3 * weight
    assert float(scene.sensing.hand_force_n.abs().max()) == 0.0
    assert all(count == 0.0 for count, _ in scene.sensing.drain().values())


def _quat_from_z(n: np.ndarray) -> np.ndarray:
    """Quaternion (x, y, z, w) rotating +z onto the unit vector n."""
    v = np.cross([0.0, 0.0, 1.0], n)
    if np.linalg.norm(v) < 1e-9:
        return np.array([0.0, 0.0, 0.0, 1.0]) if n[2] > 0 else np.array([1.0, 0.0, 0.0, 0.0])
    q = np.array([v[0], v[1], v[2], 1.0 + float(n[2])])
    return q / np.linalg.norm(q)


def _box_on_index_pad() -> wp.transform:
    """The box with a face 0.5 mm inside the index pad's apex (along the pad's normal axis)."""
    probe = build(1, wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity()), 0.0)
    table = PairFrictionSolverMuJoCo(probe, materials=ContactMaterialCfg(), friction=PairFrictionCfg(),
                                     **mjwarp_solver_kwargs("point")).shape_table
    axis = PairFriction(probe, table).maps.frame[INDEX][2].astype(np.float64)
    state = probe.state()
    newton.eval_fk(probe, probe.joint_q, probe.joint_qd, state)
    pad = int(table.pad_ids[0, INDEX])
    dp_pose = state.body_q.numpy()[int(probe.shape_body.numpy()[pad])].astype(np.float64)
    vertices = _shape_vertices(probe, pad)
    apex = vertices[np.argmax(vertices @ axis)]
    centre = _transform_points(dp_pose, (apex + axis * (BOX_HALF - 0.0005))[None])[0]
    axis_w = _transform_points(np.r_[0.0, 0.0, 0.0, dp_pose[3:]], axis[None])[0]
    return wp.transform(wp.vec3(*centre), wp.quat(*_quat_from_z(axis_w / np.linalg.norm(axis_w))))


def test_rows_match_sensor_contact_with_the_box_on_the_index_pad():
    """Every hand row's object load equals SensorContact's normal force summed over the row's shapes; the box pressed
    into the index pad loads the pad row (and the pad flag), the pad's DP shell is a separate row."""
    from newton.sensors import SensorContact

    scene = Scene(build(2, _box_on_index_pad(), 0.0))

    cs, layout, model = scene.cs, scene.layout, scene.model
    hand_rows = layout.hand_rows
    hand = np.flatnonzero((layout.shape_row >= 0) & (layout.shape_row < hand_rows))
    sensor = SensorContact(model, sensing_shapes=hand.tolist(), counterpart_shapes=scene.shapes(cs.OBJECT).tolist())
    index = torch.as_tensor(model.shape_world.numpy()[hand] * hand_rows + layout.shape_row[hand], device=DEVICE).long()
    pad_row = hand_rows - len(FINGERS) + INDEX
    first = None
    for tick in range(10):
        scene.step()
        scene.sensing.sample()
        sensor.update(scene.state_0, scene.contacts, observables=scene.observables)
        normal = wp.to_torch(sensor.force_matrix) - wp.to_torch(sensor.force_matrix_friction)
        rows = torch.zeros(2 * hand_rows, 3, device=DEVICE).index_add_(0, index, normal.sum(1))
        expected = torch.linalg.vector_norm(rows, dim=-1).reshape(2, hand_rows)
        mine = scene.sensing.hand_force_n[..., cs.OBJECT]
        torch.testing.assert_close(mine, expected, rtol=1e-5, atol=1e-5)
        if tick == 0:
            first = (mine.clone(), scene.sensing.pad_contacts.clone())
    loads, pads = first
    assert bool((loads[:, pad_row] > 0.1).all()), "the box does not load the index pad row"
    assert bool(pads[:, INDEX].all())
    assert all(count == 0.0 for count, _ in scene.sensing.drain().values())


def test_the_layout_needs_a_colliding_object_and_each_pad_on_its_finger_in_every_world():
    """Two worlds: a world whose object colliders are all disabled, or swapped pad ids, are refused at construction."""
    from dataclasses import replace
    from types import SimpleNamespace

    from manipulation.robots.h22_common import H22_DISTAL_PHALANX_BODY_NAMES, H22_HARD_HAND_BODY_NAMES
    from manipulation.tasks.kestrel.core.scene.scene_cfg import HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES

    model = build(2, wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity()), 0.0)
    scene = Scene(model)
    cs, table, layout = scene.cs, scene.solver.shape_table, scene.layout
    hard = len(H22_HARD_HAND_BODY_NAMES)
    names = HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES
    rows = cs.hand_contact_rows(names[:hard], H22_HARD_HAND_BODY_NAMES, names[hard:],
                                H22_DISTAL_PHALANX_BODY_NAMES)
    swapped = np.array(table.pad_ids, copy=True)
    swapped[1, [1, 2]] = swapped[1, [2, 1]]
    with pytest.raises(RuntimeError, match="pad id"):
        cs.build_contact_layout(model, replace(table, pad_ids=swapped), rows, ())
    flags = model.shape_flags.numpy().copy()
    world_1_object = (layout.shape_partner == cs.OBJECT) & (model.shape_world.numpy() == 1)
    flags[world_1_object] &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)
    disabled = SimpleNamespace(world_count=model.world_count, shape_count=model.shape_count,
                               shape_body=model.shape_body, shape_world=model.shape_world,
                               shape_flags=wp.array(flags, dtype=model.shape_flags.dtype), body_label=model.body_label)
    with pytest.raises(RuntimeError, match="colliding object"):
        cs.build_contact_layout(disabled, table, rows, ())


class Synthetic:
    """The reader alone on a hand-written contact buffer (no physics), two worlds. Per world w: shapes 4w (the index
    pad of DP body 2w, reviewed faces: a 20 mm square at z = 0 of the DP frame, outward +z, palmar), 4w + 1 (an
    unbound shell of the same finger), 4w + 2 (the object, body 2w + 1) and 4w + 3 (the static table)."""

    def __init__(self, capacity: int = 8, regions: tuple[int, int] | None = None):
        from types import SimpleNamespace

        from manipulation.tasks.kestrel.core.sensing import contact_sensing as cs
        from manipulation.tasks.kestrel.core.sensing.palmar_contacts import PALMAR

        regions = (PALMAR, PALMAR) if regions is None else regions

        self.cs = cs
        f32 = dict(dtype=torch.float32, device=DEVICE)
        i32 = dict(dtype=torch.int32, device=DEVICE)
        square = [[[-0.01, -0.01, 0.0], [0.01, -0.01, 0.0], [0.01, 0.01, 0.0]],
                  [[-0.01, -0.01, 0.0], [0.01, 0.01, 0.0], [-0.01, 0.01, 0.0]]]
        layout = cs.ContactLayout(
            num_envs=2, hand_rows=2, arm_rows=0,
            shape_row=np.array([0, 1, -1, -1] * 2, np.int32),
            shape_partner=np.array([-1, -1, cs.OBJECT, cs.TABLE] * 2, np.int32),
            shape_finger=np.array([INDEX, -1, -1, -1] * 2, np.int32),
            shape_pad=np.array([INDEX, -1, -1, -1] * 2, np.int32),
            shape_face=np.array([[0, 2], [0, 0], [0, 0], [0, 0]] * 2, np.int32),
            shape_env=np.array([0] * 4 + [1] * 4, np.int32), row_finger=np.array([INDEX, INDEX], np.int32),
            object_body=np.array([1, 3], np.int32),
            triangles=np.array(square, np.float32), normals=np.array([[0.0, 0.0, 1.0]] * 2, np.float32),
            regions=np.array(regions, np.int32))
        self.count = torch.zeros(1, **i32)
        self.shape0 = torch.zeros(capacity, **i32)
        self.shape1 = torch.zeros(capacity, **i32)
        self.point = torch.zeros(capacity, 3, **f32)
        self.normal = torch.zeros(capacity, 3, **f32)
        self.force = torch.zeros(capacity, 6, **f32)
        self.body_q = torch.zeros(4, 7, **f32)
        self.body_q[:, 6] = 1.0
        self.overflow = torch.zeros(3, **i32)
        self.ticks = 0
        vec3 = lambda t: wp.from_torch(t, dtype=wp.vec3)  # noqa: E731
        contacts = SimpleNamespace(
            rigid_contact_max=capacity, rigid_contact_count=wp.from_torch(self.count),
            rigid_contact_shape0=wp.from_torch(self.shape0), rigid_contact_shape1=wp.from_torch(self.shape1),
            rigid_contact_point0=vec3(self.point), rigid_contact_point1=vec3(self.point),
            rigid_contact_offset0=vec3(torch.zeros_like(self.point)),
            rigid_contact_offset1=vec3(torch.zeros_like(self.point)), rigid_contact_normal=vec3(self.normal))
        force = wp.from_torch(self.force, dtype=wp.spatial_vector)
        overflow = wp.from_torch(self.overflow)
        body_q = wp.from_torch(self.body_q, dtype=wp.transform)
        source = cs.NewtonContactSource(contacts=lambda: contacts, contact_f=lambda: force,
                                        overflow=lambda: overflow, body_q=lambda: body_q)
        self.sensing = cs.ContactSensing(layout, source, DEVICE, force_threshold_n=0.1)
        self.sensing.bind_model(SimpleNamespace(
            shape_body=wp.from_torch(torch.tensor([0, 0, 1, -1, 2, 2, 3, -1], **i32))))

    def add(self, shape0: int, shape1: int, normal, load: float) -> int:
        """A row: shape 0 pushed by ``load`` [N] along the unit ``normal`` (0 -> 1); the force on shape 0 is -load n."""
        row = int(self.count[0])
        n = torch.tensor(normal, dtype=torch.float32, device=DEVICE)
        self.shape0[row], self.shape1[row], self.normal[row] = shape0, shape1, n
        self.force[row, :3] = -load * n
        self.count[0] = row + 1
        return row

    def step(self, integrated: torch.Tensor | None = None) -> None:
        """A physics step on the written rows: they were generated at the current poses (the pose snapshot), then the
        integration sets DP body 0's rotation to ``integrated`` (x, y, z, w); then the sample."""
        self.sensing.snapshot_collision_pose()
        if integrated is not None:
            self.body_q[0, 3:] = integrated
        self.sensing.sample()
        self.ticks += 1


def test_invalid_rows_and_overflowed_worlds_fault_their_partner_and_suppress_the_witnesses():
    """A non-finite force, a non-finite point, a normal that is not unit, a row magnitude beyond FP32 or a faulting
    OVERFLOW bit faults (environment, partner): no grasp witness, unknown support, zero published rows, +inf to the
    safety readers (which latch it) and an infinite object-table reaction. MJWarp's iteration-limit bits only count."""
    from manipulation.tasks.kestrel.core.sensing.safety import ContactSafetyState
    from mujoco_warp import OverflowType

    s = Synthetic()
    sensing = s.sensing
    pad0 = s.add(0, 2, (0.0, 0.0, 1.0), 0.5)
    s.add(4, 6, (0.0, 0.0, 1.0), 0.5)
    table1 = s.add(6, 7, (0.0, 0.0, -1.0), 2.0)   # the object pressed down on the table, world 1
    s.step()
    assert sensing.forces_n[:, INDEX].tolist() == [0.5, 0.5]
    assert sensing.pad_contacts[:, INDEX].tolist() == [True, True]
    assert not bool(sensing.contact_fault.any())
    torch.testing.assert_close(sensing.object_table_force_w[1], torch.tensor([0.0, 0.0, 2.0], device=DEVICE))

    def faulted(object_fault, table_fault):
        s.step()
        assert sensing.contact_fault.tolist() == [list(f) for f in zip(object_fault, table_fault)]
        for env in range(2):
            if object_fault[env]:
                assert float(sensing.forces_n[env].abs().sum()) == 0.0
                assert float(sensing.hand_force_n[env, :, s.cs.OBJECT].abs().sum()) == 0.0
                assert not bool(sensing.pad_contacts[env].any()) and not bool(sensing.pad_pair[env])
                assert not bool(sensing.direction_valid[env])
            else:
                assert float(sensing.forces_n[env, INDEX]) == 0.5
            assert bool(sensing.finger_support[env].all()) == (object_fault[env] or table_fault[env])
            assert (float(sensing.object_table_force_n[env]) == math.inf) == table_fault[env]
        safety = sensing.safety_forces_n()
        assert torch.isinf(safety[:, :, s.cs.OBJECT]).all(1).tolist() == list(object_fault)
        assert torch.isinf(safety[:, :, s.cs.TABLE]).all(1).tolist() == list(table_fault)
        assert bool(torch.isfinite(sensing.hand_force_n).all())
        assert bool(torch.isfinite(sensing.forces_n).all()) and bool(torch.isfinite(sensing.object_table_force_w).all())
        return safety

    s.force[pad0, 2] = math.nan
    safety = faulted((True, False), (False, False))
    latch = ContactSafetyState(2, DEVICE, physics_dt=PHYSICS_DT, hand_table_allowance_n=5.0,
                               hand_table_duration_cost_rate=0.1, hand_table_excess_force_cost_rate=0.05,
                               hand_table_max_cost_rate=3.0, hand_table_sustained_limit_n=25.0,
                               sustained_limit_window_steps=5, hand_table_instant_limit_n=45.0,
                               hand_object_instant_limit_n=45.0, hand_object_sustained_limit_n=25.0)
    latch.update(safety[..., s.cs.TABLE], safety[..., s.cs.OBJECT])
    assert latch.excessive_object_contact_latched.tolist() == [True, False]
    s.force[pad0, 2] = -0.5
    s.normal[pad0] = 0.0                         # degenerate
    faulted((True, False), (False, False))
    s.normal[pad0, 2] = 1.2                      # not unit: would scale the load by 1.2
    faulted((True, False), (False, False))
    s.normal[pad0, 2] = 1.0
    s.point[pad0, 0] = math.nan                  # a loaded row's point
    faulted((True, False), (False, False))
    s.point[pad0, 0] = 0.0
    s.force[pad0, 2] = -2.0e19                   # a finite load whose row magnitude overflows FP32
    faulted((True, False), (False, False))
    s.force[pad0, 2] = -0.5
    s.force[table1, 0] = math.inf
    faulted((False, False), (False, True))
    s.force[table1, 0] = 0.0
    s.overflow[0] = 1 << 17                      # SolverMuJoCo.OverflowBits.SOLVER_NCONMAX, world 0
    faulted((True, False), (True, False))
    s.overflow[0] = int(OverflowType.BADQACC)    # an invalid state stays fail-closed
    faulted((True, False), (True, False))
    s.overflow[0] = 0
    s.overflow[2] = 1 << 16                      # the shared entry: every world
    faulted((True, True), (True, True))
    s.overflow[2] = 0
    s.overflow[1] = int(OverflowType.ITERATIONS)          # an iteration limit keeps the contacts: counted only
    s.overflow[2] = int(OverflowType.LS_ITERATIONS)
    faulted((False, False), (False, False))
    s.overflow[1:] = 0
    s.step()
    assert not bool(sensing.contact_fault.any())
    health = sensing.drain()
    assert health["Metrics/contact_sensing/overflow_env_ticks"] == [4.0, 2.0 * s.ticks]
    assert health["Metrics/contact_sensing/nonconverged_env_ticks"] == [2.0, 2.0 * s.ticks]
    assert health["Metrics/contact_sensing/invalid_contacts"] == [6.0, float(s.ticks)]


def test_the_walk_rotates_the_normal_with_the_pose_the_step_collided_with():
    """The body-frame normal of a row comes from the pose snapshot between the step's collision and its integration,
    not from the post-step pose - also on the first step after a reset that moved the body."""
    s = Synthetic()
    sensing = s.sensing
    s.add(0, 2, (0.0, 0.0, 1.0), 0.5)
    turned = torch.tensor([1.0, 0.0, 0.0, 0.0], device=DEVICE)     # the DP turned by pi about x
    upright = torch.tensor([0.0, 0.0, 0.0, 1.0], device=DEVICE)
    s.step(integrated=turned)                   # collided upright, then the integration turned the DP
    assert float(sensing.forces_n[0, INDEX]) == 0.5
    s.step()                                    # collided at the turned pose: outward -z in the DP frame
    assert float(sensing.forces_n[0, INDEX]) == 0.0
    sensing.reset(torch.tensor([0], device=DEVICE))
    s.body_q[0, 3:] = upright                   # the reset moves the DP back before the next step
    s.step(integrated=turned)                   # its first step collides upright and turns the DP again
    assert float(sensing.forces_n[0, INDEX]) == 0.5


def test_opposite_point_loads_of_a_finger_keep_its_support():
    """Two opposite 1 N loads on the pad cancel in the row's vector but not in the finger's support; an unbound link's
    table load supports its finger too."""
    s = Synthetic()
    sensing = s.sensing
    s.add(0, 2, (0.0, 0.0, 1.0), 1.0)
    s.add(0, 2, (0.0, 0.0, -1.0), 1.0)
    s.add(5, 7, (0.0, 0.0, -1.0), 0.3)
    s.step()
    assert float(sensing.hand_force_n[0, 0, s.cs.OBJECT]) < 1e-6
    assert sensing.finger_support[:, INDEX].tolist() == [True, True]
    assert int(sensing.finger_support.sum()) == 2


def _quat_xyzw(axis, degrees: float) -> torch.Tensor:
    half = math.radians(degrees) / 2.0
    return torch.tensor([*(math.sin(half) * np.asarray(axis, np.float64)), math.cos(half)], dtype=torch.float32,
                        device=DEVICE)


def test_the_direction_is_the_best_row_agreement_in_the_object_frame_the_step_collided_with():
    """Per finger the load-weighted best agreement -push . n_r over the finger's reference rows, the push (the hand's
    outward normal) taken in the object frame of the collision pose; unbound rows give no valid direction; an invalid
    object pose faults the Object partner."""
    s = Synthetic()
    sensing = s.sensing
    s.add(0, 2, (0.0, 0.0, 1.0), 0.5)          # the index pad pushes the object along +z
    s.add(4, 6, (0.0, 0.0, 1.0), 0.5)
    s.step()
    assert sensing.direction_valid.tolist() == [False, False]
    assert float(sensing.direction_sums_n.abs().sum()) == 0.0
    # Index rows: outward object normals -y and +x (agreements 0 and 0 with a +z push); a thumb row -z (another finger).
    normals = torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]], device=DEVICE)
    sensing.bind_reference_directions(normals, torch.tensor([[INDEX, INDEX, 0]], device=DEVICE))
    s.step()
    assert sensing.direction_valid.tolist() == [True, True]
    torch.testing.assert_close(sensing.direction_sums_n[:, INDEX], torch.zeros(2, device=DEVICE), atol=1e-7, rtol=0)
    # World 0's object turned by +90 deg about x when the step collided: the push is +y in its frame (agreement 1 with
    # the -y row); turned back by the integration, which the sample must not use.
    s.body_q[1, 3:] = _quat_xyzw((1.0, 0.0, 0.0), 90.0)
    sensing.snapshot_collision_pose()
    s.body_q[1, 3:] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=DEVICE)
    sensing.sample()
    torch.testing.assert_close(sensing.direction_sums_n[:, INDEX], torch.tensor([0.5, 0.0], device=DEVICE),
                               atol=1e-6, rtol=0)
    assert float(sensing.direction_sums_n[:, 0].abs().sum()) == 0.0
    s.body_q[3, 3:] = 0.0                       # world 1's object: no valid rotation
    s.step()
    assert sensing.contact_fault[:, s.cs.OBJECT].tolist() == [False, True]
    assert sensing.direction_valid.tolist() == [True, False] and float(sensing.forces_n[1].abs().sum()) == 0.0
    assert sensing.drain()["Metrics/contact_sensing/invalid_poses"][0] == 1.0


def test_the_side_split_agrees_with_the_numpy_reference_on_random_rows_and_object_poses():
    """An accepted contact of a reference finger is on the wrong side iff it lies more than the offset behind the face
    of the finger's nearest row AND its object normal is outside the cone of every row normal of the finger
    (reference_direction.reference_side_np); the matched load decides side_realized at the force threshold."""
    from scipy.spatial.transform import Rotation

    from manipulation.tasks.kestrel.core.sensing import reference_direction as rd

    s = Synthetic()
    sensing = s.sensing
    row = s.add(0, 2, (0.0, 0.0, 1.0), 0.5)
    rng = np.random.default_rng(3)
    wrong_seen = matched_seen = 0
    for trial in range(48):
        rows_points = rng.uniform(-0.02, 0.02, (1, 4, 3))
        rows_normals = rng.normal(size=(1, 4, 3))
        rows_normals /= np.linalg.norm(rows_normals, axis=-1, keepdims=True)
        fingers = np.array([[INDEX, INDEX, INDEX, 0]])
        sensing.bind_reference_directions(torch.tensor(rows_normals, dtype=torch.float32, device=DEVICE),
                                          torch.tensor(fingers, device=DEVICE))
        sensing.bind_reference_sides(torch.tensor(rows_points, dtype=torch.float32, device=DEVICE),
                                     offset_m=rd.REFERENCE_SIDE_OFFSET_M, cone_rad=rd.REFERENCE_SIDE_CONE_RAD)
        point = np.array([*rng.uniform(-0.008, 0.008, 2), 0.0])
        s.point[row] = torch.tensor(point, dtype=torch.float32, device=DEVICE)
        turn = Rotation.random(random_state=trial)
        s.body_q[1, 3:] = torch.tensor(turn.as_quat(), dtype=torch.float32, device=DEVICE)
        s.step()
        nu = -turn.inv().apply([0.0, 0.0, 1.0])            # the object's outward normal at the contact, object frame
        wrong = bool(rd.reference_side_np([point], [nu], rows_points[0, :3], rows_normals[0, :3])[0])
        best = float((rows_normals[0, :3] @ nu).max())
        assert float(sensing.direction_sums_n[0, INDEX]) == pytest.approx(0.5 * best, abs=1e-5)
        assert float(sensing.wrong_side_forces_n[0, INDEX]) == (0.5 if wrong else 0.0), trial
        assert float(sensing.matched_forces_n[0, INDEX]) == (0.0 if wrong else 0.5), trial
        assert bool(sensing.side_realized[0, INDEX]) == (not wrong)
        wrong_seen += wrong
        matched_seen += not wrong
    assert wrong_seen > 0 and matched_seen > 0
    s.force[row, 2] = -0.05                     # below the threshold: matched load, no realized side
    s.body_q[1, 3:] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=DEVICE)
    sensing.bind_reference_directions(torch.tensor([[[0.0, 0.0, -1.0]]], device=DEVICE),
                                      torch.tensor([[INDEX]], device=DEVICE))
    sensing.bind_reference_sides(torch.zeros(1, 1, 3, device=DEVICE), offset_m=rd.REFERENCE_SIDE_OFFSET_M,
                                 cone_rad=rd.REFERENCE_SIDE_CONE_RAD)
    s.step()
    assert float(sensing.matched_forces_n[0, INDEX]) == pytest.approx(0.05)
    assert not bool(sensing.side_realized[0, INDEX])


def test_back_faces_carry_load_and_support_but_no_grasp_witness():
    """A contact on dorsal faces is no grasp witness (no finger contact, pad, side or direction) but its load reaches
    the row (safety, split teacher) and the finger's support."""
    from manipulation.tasks.kestrel.core.sensing.palmar_contacts import DORSAL

    s = Synthetic(regions=(DORSAL, DORSAL))
    sensing = s.sensing
    s.add(0, 2, (0.0, 0.0, 1.0), 0.5)
    s.step()
    assert float(sensing.forces_n[0, INDEX]) == 0.0 and not bool(sensing.pad_contacts[0].any())
    assert float(sensing.hand_force_n[0, 0, s.cs.OBJECT]) == pytest.approx(0.5)
    assert bool(sensing.finger_support[0, INDEX])

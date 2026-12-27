"""The FR3 + adapter kinematics kernels (CPU Warp) against their references."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import warp as wp

from manipulation.controllers.fr3_joint_delta import (fr3_joint_command_kernel, fr3_joint_drive_kernel,
                                                      reference_joint_command, reference_joint_drive,
                                                      reference_velocity_envelope)
from manipulation.controllers import fr3_kinematics
from manipulation.controllers.fr3_kinematics import (OUTSIDE_TABLE_FLOOR_M, SELF_COLLISION_MARGIN_M,
                                                     FR3PalmKinematics, polytope_arrays, reference_fk,
                                                     reference_solve, self_collision_shapes, table_polytopes)
from manipulation.robots.fr3_h22_cfg import FR3_HOME_JOINT_POS_RAD
from manipulation.robots.fr3_h22_geometry import (FR3_JOINT_LIMITS_RAD, FR3_VELOCITY_ENVELOPE_GAIN_RAD_S2,
                                                     FR3_VELOCITY_ENVELOPE_LOWER_RAD, FR3_VELOCITY_ENVELOPE_OFFSET_RAD_S,
                                                     FR3_VELOCITY_ENVELOPE_TOLERANCE_RAD_S,
                                                     FR3_VELOCITY_ENVELOPE_UPPER_RAD, FR3_VELOCITY_LIMITS_RAD_S,
                                                     bracket_polytopes_link8, fr3_forward_kinematics, mount_transform,
                                                     palm_pose_in_base)
from manipulation.tasks.kestrel.core.mdp.arm_reset import ARM_IK_SEED_BASES, heading_seeds

LIMITS = torch.tensor(FR3_JOINT_LIMITS_RAD, dtype=torch.float32)


def _kinematics() -> FR3PalmKinematics:
    return FR3PalmKinematics("cpu", (0.15, 0.70), (-0.35, 0.35), 0.0)


def _random_q(count: int, spread: float, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    home = torch.tensor(FR3_HOME_JOINT_POS_RAD)
    q = home + (torch.rand(count, 7, generator=generator) * 2 - 1) * spread
    return torch.minimum(torch.maximum(q, LIMITS[:, 0] + 0.11), LIMITS[:, 1] - 0.11)


def test_mount_is_the_s2_bracket():
    """The S2 bracket (sweep_v2.mount(90, "dorsal", 0.045, lateral=-0.04405, palm_offset=0.0315)): palm normal along the
    flange axis, C_MC where the design puts it (alt_L2/mount_transform.json new_link8_mm)."""
    rotation, translation = mount_transform()
    s = math.sqrt(0.5)
    np.testing.assert_allclose(rotation, [[0.0, -s, s], [0.0, -s, -s], [1.0, 0.0, 0.0]], atol=1e-12)
    np.testing.assert_allclose(translation, [0.05342191731864366, -0.053421917318643665, 0.045], atol=1e-12)


def test_home_palm_is_down_with_fingers_forward():
    rotation, position = palm_pose_in_base(FR3_HOME_JOINT_POS_RAD)
    np.testing.assert_allclose(position, [0.3824, 0.0, 0.5453], atol=5e-4)
    np.testing.assert_allclose(rotation[:, 0], [0.0, 0.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(rotation[:, 2], [1.0, 0.0, 0.0], atol=1e-6)


def test_kernel_fk_matches_the_joint_frame_chain():
    q = _random_q(32, 1.0, 0)
    position, quaternion, _ = _kinematics().fk(q)
    for row in range(len(q)):
        rotation, expected = palm_pose_in_base(q[row].double().numpy())
        np.testing.assert_allclose(position[row].numpy(), expected, atol=2e-6)
        x, y, z, w = quaternion[row].double().numpy()
        np.testing.assert_allclose(
            [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
             [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
             [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], rotation, atol=2e-6)


def test_reset_ik_kernel_matches_the_reference_and_solves_reachable_targets():
    kinematics = _kinematics()
    q_goal = _random_q(128, torch.tensor([0.8, 0.6, 0.8, 0.6, 1.0, 0.6, 2.5]), 1)
    position, quaternion, _ = kinematics.fk(q_goal)
    bases = torch.tensor(ARM_IK_SEED_BASES)
    margin = kinematics.settings.joint_margin_rad
    spread = LIMITS[:, 0] + margin + (LIMITS[:, 1] - LIMITS[:, 0] - 2 * margin) * torch.rand(
        16, 7, generator=torch.Generator().manual_seed(2))
    seeds = heading_seeds(quaternion, bases, spread)
    result = kinematics.solve(position, quaternion, seeds)
    assert result.ok.float().mean() >= 0.99
    assert float(result.position_error_m[result.ok].max()) < 1e-4
    # The kernel's iterations against the torch reference on two seeds per problem.
    reference_q, reference_position, _ = reference_solve(position.double(), quaternion.double(), seeds[:, :2].double())
    kernel = kinematics.solve(position, quaternion, seeds[:, :1])
    converged = reference_position[:, 0] < 1e-4
    torch.testing.assert_close(kernel.q[converged].double(), reference_q[converged, 0], atol=2e-3, rtol=0)


def _quat_matrix_xyzw(q: torch.Tensor) -> torch.Tensor:
    x, y, z, w = q.unbind(-1)
    return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1).reshape(*q.shape[:-1], 3, 3)


def _lp_polytope_clearance(planes, vertices, lo, hi, top, floor):
    """Independent reference of convex parts' table clearance (float64, per row its planes (F, 4) n . p <= d and
    vertices (V, 3) in the base frame): the lowest point inside the footprint by linear programming (infeasible: +inf)
    minus the top, and the lowest vertex minus the floor."""
    from scipy.optimize import linprog

    out = np.empty(len(planes))
    for i, (plane, vertex) in enumerate(zip(planes, vertices)):
        result = linprog([0.0, 0.0, 1.0], A_ub=plane[:, :3], b_ub=plane[:, 3],
                         bounds=[(lo[0], hi[0]), (lo[1], hi[1]), (None, None)], method="highs")
        over_top = result.fun - top if result.status == 0 else np.inf
        out[i] = min(over_top, vertex[:, 2].min() - floor)
    return torch.from_numpy(out)


def _placed(vertices, planes, rotation, position):
    """A body-frame polytope (vertices (V, 3), planes (F, 4)) in the base frame for body poses (n, 3, 3), (n, 3)."""
    rotation, position = np.asarray(rotation, dtype=np.float64), np.asarray(position, dtype=np.float64)
    world_vertices = position[:, None] + np.einsum("nij,kj->nki", rotation, vertices)
    normals = np.einsum("nij,kj->nki", rotation, planes[:, :3])
    offsets = planes[None, :, 3] + np.einsum("nki,ni->nk", normals, position)
    return np.concatenate((normals, offsets[..., None]), -1), world_vertices


def _body_frames(q: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The frames link0 .. link7, link8 (rotations (n, 3, 3), positions (n, 3)) of joint vectors, float64 numpy
    (fr3_h22_geometry.fr3_forward_kinematics)."""
    poses = [fr3_forward_kinematics(row) for row in np.asarray(q, dtype=np.float64)]
    frames = [(np.broadcast_to(np.eye(3), (len(poses), 3, 3)), np.zeros((len(poses), 3)))]
    for index in range(7):
        frames.append((np.stack([links[index][0] for links, _ in poses]), np.stack([links[index][1] for links, _ in poses])))
    frames.append((np.stack([flange[0] for _, flange in poses]), np.stack([flange[1] for _, flange in poses])))
    return frames


def lp_table_clearance(q: np.ndarray, lo, hi, top) -> dict[str, torch.Tensor]:
    """Independent table clearance of joint vectors per moving collider (table_polytopes): each convex part's linear
    program at its body frame."""
    frames = _body_frames(q)
    out = {}
    for name, frame, vertices, faces in table_polytopes():
        vertices, _, planes = polytope_arrays(vertices, faces)
        world_planes, world_vertices = _placed(vertices, planes, *frames[frame])
        out[name] = _lp_polytope_clearance(world_planes, world_vertices, lo, hi, top, OUTSIDE_TABLE_FLOOR_M)
    return out


@wp.kernel
def _polytope_clearance_kernel(model: fr3_kinematics.TableClearance, shape: int, position: wp.array(dtype=wp.vec3),
                               rotation: wp.array(dtype=wp.quat), out: wp.array(dtype=wp.float32)):
    i = wp.tid()
    out[i] = fr3_kinematics._polytope_table_clearance(model, shape, position[i], rotation[i], model.table_top)


def test_polytope_table_clearance_is_exact_at_the_table_edges():
    """The adapter's foot, socket crown and collar at random link8 poses around the table's edges and corners: the
    kernel's clearance is the lowest point of the part inside the footprint (a linear program), also where only an
    edge or the table's corner line enters it; the vertex rule alone misses some of those."""
    lo, hi, top, floor = (0.15, -0.35), (0.70, 0.35), 0.0, -0.05
    kinematics = FR3PalmKinematics("cpu", (lo[0], hi[0]), (lo[1], hi[1]), top)
    generator = torch.Generator().manual_seed(11)
    count = 1500
    anchor = torch.tensor([[lo[0], lo[1]], [lo[0], hi[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], 0.0],
                           [hi[0], 0.0], [0.4, lo[1]], [0.4, hi[1]]], dtype=torch.float64)
    position = torch.zeros(count, 3, dtype=torch.float64)
    position[:, :2] = anchor[torch.randint(len(anchor), (count,), generator=generator)] + 0.08 * (
        torch.rand(count, 2, generator=generator, dtype=torch.float64) * 2 - 1)
    position[:, 2] = top + 0.08 * (torch.rand(count, generator=generator, dtype=torch.float64) * 2 - 1)
    quaternion = torch.randn(count, 4, generator=generator, dtype=torch.float64)
    quaternion = quaternion / quaternion.norm(dim=-1, keepdim=True)
    rotation = _quat_matrix_xyzw(quaternion).numpy()
    missed = 0
    for shape, (name, _, vertices, faces) in enumerate(table_polytopes()):
        if name not in ("arm_foot_heads", "socket_crown", "vendor_collar", "fr3_link7"):
            continue
        vertices, _, planes = polytope_arrays(vertices, faces)
        out = torch.zeros(count, dtype=torch.float32)
        wp.launch(_polytope_clearance_kernel, dim=count, device="cpu", inputs=[
            kinematics.clearance_model, shape, wp.from_torch(position.float().contiguous(), dtype=wp.vec3),
            wp.from_torch(quaternion.float().contiguous(), dtype=wp.quat), wp.from_torch(out)])
        world_planes, world_vertices = _placed(vertices, planes, rotation, position.numpy())
        reference = _lp_polytope_clearance(world_planes, world_vertices, lo, hi, top, floor)
        torch.testing.assert_close(out.double(), reference, atol=3e-6, rtol=0)
        inside = ((world_vertices[..., 0] >= lo[0]) & (world_vertices[..., 0] <= hi[0])
                  & (world_vertices[..., 1] >= lo[1]) & (world_vertices[..., 1] <= hi[1]))
        vertex_rule = np.minimum(np.where(inside, world_vertices[..., 2] - top, 1e9).min(-1),
                                 world_vertices[..., 2].min(-1) - floor)
        missed += int(((vertex_rule >= 0) & (reference.numpy() < -1e-3)).sum())
    assert missed > 0


def test_polytope_planes_bound_their_vertices():
    """Every collider's planes hold every vertex inside (n . v <= d) and each plane touches the polytope."""
    for _, _, vertices, faces in table_polytopes():
        vertices, edges, planes = polytope_arrays(vertices, faces)
        values = vertices @ planes[:, :3].T - planes[:, 3]
        assert values.max() < 1e-9 and np.abs(values.max(0)).max() < 1e-9  # 1 nm: float64 rounding of the plane offsets
        assert len(edges) == len(vertices) + len(faces) - 2  # Euler: V - E + F = 2


def _coal_shapes():
    import coal
    from scipy.spatial import ConvexHull

    shapes, pairs = self_collision_shapes()
    convex = []
    for _, frame, vertices in shapes:
        points = coal.StdVec_Vec3s()
        for vertex in vertices:
            points.append(vertex.astype(np.float64))
        triangles = coal.StdVec_Triangle()
        for simplex in ConvexHull(vertices).simplices:
            triangles.append(coal.Triangle(*(int(i) for i in simplex)))
        convex.append((frame, coal.Convex(points, triangles)))
    return convex, pairs


def _coal_self_distance(q: np.ndarray) -> np.ndarray:
    """Independent reference: the smallest coal (hpp-fcl) distance over the colliding pairs per configuration
    (negative inside), float64."""
    import coal

    convex, pairs = _coal_shapes()
    out = np.empty(len(q))
    for row, joints in enumerate(q):
        links, flange = fr3_forward_kinematics(joints)
        frames = [(np.eye(3), np.zeros(3))] + links + [flange]
        transforms = []
        for rotation, position in frames:
            transform = coal.Transform3s()
            transform.setRotation(rotation)
            transform.setTranslation(position)
            transforms.append(transform)
        out[row] = min(coal.distance(convex[a][1], transforms[convex[a][0]], convex[b][1], transforms[convex[b][0]],
                                     coal.DistanceRequest(), coal.DistanceResult()) for a, b in pairs)
    return out


def test_self_collision_pairs_follow_the_srdf_and_the_bracket_rule():
    shapes, pairs = self_collision_shapes()
    names = [name for name, _, _ in shapes]
    arm = {(names[a], names[b]) for a, b in pairs if b < 8}
    assert arm == {(f"fr3_link{a}", f"fr3_link{b}") for a, b in
                   ((0, 5), (0, 6), (0, 7), (1, 5), (1, 6), (1, 7), (2, 5), (2, 7))}
    attached = {names[b] for a, b in pairs if b >= 8}
    assert attached == {name for name, *_ in bracket_polytopes_link8()} | {"palm"}
    assert all(a < 7 for a, b in pairs if b >= 8)
    assert len(pairs) == 8 + 7 * len(attached)


def test_self_collision_distance_matches_coal():
    """fk's clearance without the table part: at random configurations the kernel's GJK bound over the colliding pairs
    never exceeds coal's distance (overlaps read 0) and stays within 0.5 mm of it; accept / reject agree beyond that."""
    kinematics = FR3PalmKinematics("cpu", (0.15, 0.70), (-0.35, 0.35), -10.0)
    kinematics.clearance_model.outside_floor = -10.0
    generator = torch.Generator().manual_seed(13)
    q = LIMITS[:, 0] + 0.1 + (LIMITS[:, 1] - LIMITS[:, 0] - 0.2) * torch.rand(600, 7, generator=generator)
    _, _, clearance = kinematics.fk(q)
    reference = np.maximum(_coal_self_distance(q.double().numpy()), 0.0) - SELF_COLLISION_MARGIN_M
    # The table and the outside floor 10 m below never bind; a far pair is skipped only when it cannot be the minimum.
    kernel = clearance.double().numpy()
    assert (kernel <= reference + 2e-6).all()
    assert (kernel >= reference - 5e-4).all()
    assert float(np.mean(np.abs(kernel - reference) < 2e-5)) > 0.98
    decided = np.abs(reference) > 5e-4
    assert ((kernel >= 0) == (reference >= 0))[decided].all()
    # Random configurations in the limits: a few self-collide.
    assert int((reference < 0).sum()) >= 1


def test_kernel_clearance_matches_the_link_and_adapter_polytopes_and_the_self_distance():
    """fk's clearance at random arm configurations = min(every moving collider's linear program - link1..link7 and the
    adapter pieces -, the self-collision distance minus the margin)."""
    lo, hi, top = (0.15, -0.35), (0.70, 0.35), 0.25
    kinematics = FR3PalmKinematics("cpu", (lo[0], hi[0]), (lo[1], hi[1]), top)
    generator = torch.Generator().manual_seed(12)
    q = (LIMITS[:, 0] + 0.1 + (LIMITS[:, 1] - LIMITS[:, 0] - 0.2) * torch.rand(400, 7, generator=generator))
    _, _, clearance = kinematics.fk(q)
    parts = lp_table_clearance(q.double().numpy(), lo, hi, top)
    links = torch.stack([v for k, v in parts.items() if k.startswith("fr3_link")]).amin(0)
    adapter = torch.stack([v for k, v in parts.items() if not k.startswith("fr3_link")]).amin(0)
    self_distance = torch.from_numpy(np.maximum(_coal_self_distance(q.double().numpy()), 0.0) - SELF_COLLISION_MARGIN_M)
    table = torch.minimum(links, adapter)
    reference = torch.minimum(table, self_distance)
    kernel = clearance.double()
    # Exact where the table binds; the self-collision part is GJK's lower bound (test above).
    torch.testing.assert_close(kernel[table < self_distance], reference[table < self_distance], atol=2e-5, rtol=0)
    assert bool((kernel <= reference + 2e-5).all() and (kernel >= reference - 5e-4).all())
    # The configurations exercise both outcomes, and both the links and the adapter bind.
    assert 0.1 < float((reference >= 0).double().mean()) < 0.9
    assert int((links < adapter).sum()) > 30 and int((adapter < links).sum()) > 30


def _arm_command(actions, readings, held, velocity, lower, upper, speed, windup, step, dt):
    """One launch of fr3_joint_command_kernel on the CPU (the arm joints at reading columns 1..7); in place on held
    and velocity. Returns the step's discard (N, 7)."""
    import warp as wp

    discard = torch.full_like(held, -1.0)
    wp.launch(fr3_joint_command_kernel, dim=actions.shape[0], device="cpu", inputs=[
        wp.from_torch(actions), 0, wp.from_torch(readings), wp.from_torch(torch.arange(1, 8, dtype=torch.int32)),
        wp.from_torch(lower), wp.from_torch(upper), wp.from_torch(speed), wp.from_torch(windup), step, dt,
        wp.from_torch(held), wp.from_torch(velocity), wp.from_torch(discard)])
    return discard


def test_arm_command_kernel_matches_the_reference():
    """The PC side reads the measured arm joints only (here 9 joint columns, the arm's at 1..7) and keeps the held
    target within the windup bound of them; the bounded request (the latent clipped to [-1, 1]) enters the
    acceleration limiter unchanged."""
    generator = torch.Generator().manual_seed(3)
    count = 64
    actions = torch.randn(count, 7, generator=generator) * 2.0
    measured = _random_q(count, 0.5, 4)
    held = measured + torch.randn(count, 7, generator=generator) * 0.05
    velocity = torch.randn(count, 7, generator=generator) * 0.4
    lower, upper = LIMITS[:, 0] + 0.1, LIMITS[:, 1] - 0.1
    speed = torch.tensor([0.8] * 4 + [1.2] * 3)
    band = torch.tensor([20.0, 20, 18, 18, 6, 6, 6]) / torch.tensor([450.0, 450, 450, 450, 225, 225, 112.5])
    windup = band + speed * (14.0 / 240.0)
    dt, step = 1.0 / 60.0, 5.0 / 60.0
    expected = reference_joint_command(actions, measured, held, velocity, lower, upper, speed, windup, step, dt)
    readings = torch.zeros(count, 9)
    readings[:, 1:8] = measured
    out_held, out_velocity = held.clone(), velocity.clone()
    discard = _arm_command(actions, readings, out_held, out_velocity, lower, upper, speed, windup, step, dt)
    for value, reference in zip((out_held, out_velocity, discard), expected):
        torch.testing.assert_close(value, reference, atol=1e-4, rtol=1e-5)
    # The windup bound and the limits hold: the held target stays within the bound of the measured joints.
    assert bool(((out_held - measured).abs() <= windup + 1e-6).all())
    assert bool(((out_held >= lower - 1e-6) & (out_held <= upper + 1e-6)).all())
    assert bool(((held - measured).abs() > windup).any())


def test_controller_drive_kernel_writes_the_ramp_targets_and_the_gravity_effort():
    """The controller's tick (fr3_joint_drive_kernel) against its torch reference over ticks with arrivals at the
    control steps' first ticks, missed and delayed arrivals, and J6 driven toward its lower limit, into articulation-wide
    target buffers: with an arrival on every step's first tick and small steps the position target is the linear
    interpolation from the previous to the new target and the velocity target the step rate; a ramp that has ended
    holds its end with a zero velocity target; every ramp's rate lies within the velocity envelope at its start and
    end; the joint effort is the gravity compensation; only the arm's columns are written."""
    generator = torch.Generator().manual_seed(5)
    count, ticks_per_step, dt = 48, 4, 1.0 / 60.0
    velocity_limit = torch.tensor(FR3_VELOCITY_LIMITS_RAD_S)
    envelope = (torch.tensor(FR3_VELOCITY_ENVELOPE_OFFSET_RAD_S), torch.tensor(FR3_VELOCITY_ENVELOPE_GAIN_RAD_S2),
                torch.tensor(FR3_VELOCITY_ENVELOPE_UPPER_RAD), torch.tensor(FR3_VELOCITY_ENVELOPE_LOWER_RAD),
                FR3_VELOCITY_ENVELOPE_TOLERANCE_RAD_S)
    home = torch.tensor(FR3_HOME_JOINT_POS_RAD)
    index = torch.arange(count)
    toward_limit = index % 4 == 1                # J6 from 0.70 rad toward its lower limit, 0.03 rad per control step
    regular = (index % 3 == 0) & ~toward_limit   # an arrival on every step's first tick, never missed, small steps
    scale = torch.where(regular, 0.005, 0.02).unsqueeze(-1)
    targets = []
    for k in range(12):
        target = home + torch.randn(count, 7, generator=generator) * scale
        target[toward_limit, 5] = 0.70 - 0.03 * k
        targets.append(target)
    start_pose = targets[0].clone()
    state = [start_pose.clone(), start_pose.clone(), torch.zeros(count, 7),
             torch.full((count,), ticks_per_step + 1, dtype=torch.int32)]
    kernel_state = [value.clone() for value in state]
    # Target buffers 4 extra columns wide (the hand's), the arm's at 2..8; the gravity compensation with one leading
    # column. The other columns keep a sentinel.
    joint_ids = torch.arange(2, 9, dtype=torch.int32)
    gravity_ids = torch.arange(1, 8, dtype=torch.int32)
    sentinel = 7.0
    buffers = [torch.full((count, 11), sentinel) for _ in range(3)]
    held = enveloped = 0
    for tick in range(len(targets) * ticks_per_step):
        received = targets[tick // ticks_per_step]
        first = tick % ticks_per_step == 0
        arrived = torch.where(regular | toward_limit, torch.tensor(first),
                              torch.rand(count, generator=generator) < 0.3).to(torch.int32)
        gravity = torch.zeros(count, 9)
        gravity[:, 1:8] = torch.randn(count, 7, generator=generator) * torch.tensor([5.0] * 4 + [2.0] * 3)
        expected = reference_joint_drive(received, arrived, ticks_per_step, dt, velocity_limit, envelope, *state,
                                         gravity[:, 1:8])
        wp.launch(fr3_joint_drive_kernel, dim=count, device="cpu", inputs=[
            wp.from_torch(received), wp.from_torch(arrived), ticks_per_step, dt, wp.from_torch(velocity_limit),
            *(wp.from_torch(value) for value in envelope[:4]), envelope[4],
            *(wp.from_torch(value) for value in kernel_state), wp.from_torch(joint_ids), wp.from_torch(gravity),
            wp.from_torch(gravity_ids), *(wp.from_torch(value) for value in buffers)])
        position, velocity, effort = (value[:, 2:9] for value in buffers)
        for value, reference in zip((*kernel_state, position, velocity, effort), expected):
            torch.testing.assert_close(value, reference, atol=2e-5, rtol=1e-5)
        assert torch.equal(effort, gravity[:, 1:8])
        for value in buffers:
            assert bool((value[:, :2] == sentinel).all() and (value[:, 9:] == sentinel).all())
        state = list(expected[:4])
        new = arrived.bool()
        if bool(new.any()):
            rate, ends = kernel_state[2][new], (kernel_state[0][new], kernel_state[1][new])
            for at in ends:
                up = reference_velocity_envelope(at, True, velocity_limit, *envelope)
                down = reference_velocity_envelope(at, False, velocity_limit, *envelope)
                assert bool(((rate <= up + 1e-5) & (rate >= down - 1e-5)).all())
            enveloped += int((kernel_state[1][new] != received[new]).sum())
        # A ramp that has ended holds its end with no velocity.
        ended = kernel_state[3] > ticks_per_step
        assert torch.equal(position[ended], kernel_state[1][ended])
        assert bool((velocity[ended] == 0.0).all())
        held += int(ended.sum())
        if tick >= ticks_per_step:
            k, i = divmod(tick, ticks_per_step)
            previous, current = targets[k - 1][regular], targets[k][regular]
            weight = (i + 1) / ticks_per_step
            torch.testing.assert_close(position[regular], previous + weight * (current - previous), atol=1e-6, rtol=0)
            torch.testing.assert_close(velocity[regular], (current - previous) / dt, atol=1e-5, rtol=0)
    # J6 driven toward its lower limit stops short of it; the envelope bound and ramps ended somewhere.
    assert bool((kernel_state[1][toward_limit, 5] > FR3_VELOCITY_ENVELOPE_LOWER_RAD[5]).all())
    assert enveloped > 0 and held > 0


@pytest.mark.parametrize("heading", [-2.5, 0.0, 1.0, 3.0])
def test_heading_seed_turns_the_home_hand(heading):
    """The heading seed's J7 turns the palm-down home hand's fingers to the requested azimuth."""
    kinematics = _kinematics()
    home = torch.tensor(FR3_HOME_JOINT_POS_RAD).unsqueeze(0)
    _, quaternion, _ = kinematics.fk(home)
    half = 0.5 * heading
    turn = torch.tensor([[0.0, 0.0, math.sin(half), math.cos(half)]])
    x1, y1, z1, w1 = turn.unbind(-1)
    x2, y2, z2, w2 = quaternion.unbind(-1)
    target = torch.stack((w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                          w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2), -1)
    seeds = heading_seeds(target, home, torch.zeros(0, 7))
    _, seeded, _ = kinematics.fk(seeds[:, 0])
    torch.testing.assert_close(seeded, target, atol=1e-5, rtol=0) if float((seeded * target).sum()) > 0 else \
        torch.testing.assert_close(-seeded, target, atol=1e-5, rtol=0)


def test_lift_kernels_match_the_generators_lift_loop():
    """FR3PalmKinematics.lift_ok (two Warp launches per step, every problem through every step) = the generator's
    loop (solve_seeds + the jump rule + select on the problems still lifting): the same pass / fail per problem, with
    both outcomes present (configurations near the reach limit)."""
    from manipulation.tasks.kestrel.core.mdp import arm_starts as starts

    kinematics = _kinematics()
    generator = torch.Generator().manual_seed(21)
    q = LIMITS[:, 0] + 0.1 + (LIMITS[:, 1] - LIMITS[:, 0] - 0.2) * torch.rand(64, 7, generator=generator)
    position, quaternion, clearance = kinematics.fk(q)
    q, position, quaternion = q[clearance >= 0], position[clearance >= 0], quaternion[clearance >= 0]
    heights, seed_offsets = starts.lift_steps("cpu")
    ok = kinematics.lift_ok(position, quaternion, q, heights, seed_offsets, starts.LIFT_CHECK_MAX_JUMP_RAD)
    alive, current = torch.arange(len(q)), q.clone()
    for step, height in enumerate(heights):
        seeds = current[:, None] + seed_offsets[step][None]
        q_all, pe, re, cl = kinematics.solve_seeds(position[alive] + torch.tensor([0.0, 0.0, height]),
                                                   quaternion[alive], seeds)
        jump = (q_all - current[:, None]).abs().amax(-1)
        cl = torch.where(jump < starts.LIFT_CHECK_MAX_JUMP_RAD, cl, torch.full_like(cl, -1.0))
        lifted = kinematics.select(q_all, pe, re, cl)
        alive, current = alive[lifted.ok], lifted.q[lifted.ok]
    expected = torch.zeros(len(q), dtype=torch.bool)
    expected[alive] = True
    assert torch.equal(ok, expected) and 0 < int(ok.sum()) < len(q)


def test_select_prefers_a_wrist_off_the_singularity_and_the_j6_lower_limit():
    """User 11-26: among successful seeds a J6 >= 8 deg from pi and >= 15 deg above its lower limit wins over a nearer
    one at the singularity or folded back; without such a seed the nearest successful one is kept; failures lose."""
    kinematics = FR3PalmKinematics("cpu", (-1.0, 1.0), (-1.0, 1.0), 0.0)
    home = torch.tensor(FR3_HOME_JOINT_POS_RAD, dtype=torch.float32)
    lower6 = float(FR3_JOINT_LIMITS_RAD[5][0])

    def seeds(*q6):
        q = home.repeat(len(q6), 1)
        q[:, 5] = torch.tensor(q6)
        return q

    def select(q, failed, home_q6):
        position_error = torch.zeros(q.shape[:2])
        position_error[failed] = 1.0
        zeros = torch.zeros(q.shape[:2])
        near = home.clone()
        near[5] = home_q6
        return kinematics.select(q, position_error, zeros, zeros, home=near)

    # Home J6 at pi: (0) the nearest seed singular, a farther preferred one; (1) only non-preferred successes, the
    # nearest wins; (2) the preferred seed fails its pose tolerance, the nearest success wins.
    q = torch.stack((seeds(math.pi - 0.02, math.pi - 0.5, 0.3), seeds(math.pi + 0.05, math.pi - 0.1, 2.0),
                     seeds(math.pi, 2.0, 0.3)))
    result = select(q, (torch.tensor([0, 1, 2, 2]), torch.tensor([2, 2, 1, 2])), math.pi)
    assert result.ok.all()
    assert torch.allclose(result.q[:, 5], torch.tensor([math.pi - 0.5, math.pi + 0.05, math.pi]))
    # Home J6 at pi / 2: the nearest seed folded back near J6's lower limit, a farther preferred one.
    result = select(seeds(lower6 + 0.2, 2.5).unsqueeze(0), (torch.zeros(0, dtype=torch.long),) * 2, math.pi / 2)
    assert bool(result.ok.all()) and math.isclose(float(result.q[0, 5]), 2.5, rel_tol=1e-6)

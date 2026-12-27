"""The reference hand's depth below the table top (task/guidance/reference_depth.py; the native start scan's
reachability since 12-02, the user 11-26: the whole hand including the fingertip pads, no allowance): the shared palm + tool set is the thin-plate
study's point set; the hull file's body frames are the URDF's link frames; the per-grasp reduction keeps the whole hand's
minimum in every direction; the node kernel's D (hand_nodes.hand_node_terms) against the float64 reference on CPU and
CUDA with random object poses, table tops, unknown targets and an invalid pose, and gate_errors' D the live one's; the
cellphone 6080617474 at its rest pose (the study: bracket 214 mm deep, palm 125 mm by the inscribed balls) and three
CLEAR targets at 0. On the real TargetSet newton_pilot100x10_restmodes; nothing here ran in simulation."""
from __future__ import annotations

import functools
import hashlib
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from manipulation.controllers.fr3_kinematics import COLLISION_HULLS_PATH
from manipulation.robots import H22_JOINT_NAMES
from manipulation.tasks.kestrel.task.guidance import reference_depth as rd
from tests.kestrel.task.test_hand_nodes import NODES, _buffers, _own, _Robot, _term, _write_tables

PHONE = 6080617474
CLEAR = (2743457, 2743489, 2745089)
# Reachable at rest (D_rest = 0) with a palm-up reference (approaching from 151 deg at rest).
UNDER = 2972677
# The phone grasp 460074641 at its flat rest: the reference palm parallel above the phone, the reference fingers under
# it (2.34 cm below its lowest point; the palm, bracket and link 7 clear) - the user's thin-plate cases A / B.
PLATE = 14722388513


def _devices():
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


@functools.lru_cache(maxsize=None)
def _target_set():
    from manipulation.tasks.kestrel.core.targets.target_set import load

    return load("newton_pilot100x10_restmodes")


def _targets(ids):
    """The TargetSet's targets ``ids``, sorted by id (the node term's target rows)."""
    return sorted(_target_set().select(sorted(ids)), key=lambda target: int(target.target_id))


def _directions(count=20000, seed=0):
    u = np.random.default_rng(seed).normal(size=(count, 3))
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def _matrix(q):
    return rd._matrices(np.asarray(q, dtype=np.float64)[None] / np.linalg.norm(q))[0]


def test_the_shared_set_keeps_every_directional_minimum():
    """The palm hull + tool pieces' vertices and their joint hull's vertices have the same minimum in every direction."""
    sources = rd.shared_point_sources_palm()
    shared = rd.shared_points_palm()
    assert len(shared) < len(sources)
    u = _directions()
    np.testing.assert_allclose((u @ shared.T).min(1), (u @ sources.T).min(1), rtol=0, atol=1e-15)


def test_the_hull_files_body_frames_are_the_urdf_link_frames():
    """The hull vertices are in the USD bodies' frames; the hull file's joint tree (arm_starts.HandKinematics) poses
    them as the URDF's link frames do (H22HandGeometry, float64), for all 23 hand collision bodies (the pads are
    colliders of the distal phalanges)."""
    from manipulation.robots.h22_hand_geometry import H22HandGeometry
    from manipulation.tasks.kestrel.core.mdp.arm_starts import HandKinematics

    kinematics, geometry = HandKinematics(COLLISION_HULLS_PATH, H22_JOINT_NAMES), H22HandGeometry()
    assert len(kinematics.bodies) == 23 and not any("elastomer" in name for name in kinematics.bodies)
    rng = np.random.default_rng(5)
    for _ in range(8):
        q = rng.uniform(-0.3, 1.3, len(H22_JOINT_NAMES))
        posed, frames = kinematics.body_vertices(q[None]), geometry.link_frames(q)
        for name, local in kinematics.bodies.items():
            rotation, translation = frames[name]
            # 1 um: the hull file's joint frames come from the Newton model's float32 transforms (0.12 um at the thumb DP).
            np.testing.assert_allclose(posed[name][0], local @ rotation.T + translation, rtol=0, atol=1e-6, err_msg=name)


def test_opposite_quaternion_signs_are_one_grasp():
    """A grasp whose records store q and -q (one rotation) takes one FK slot, with the same points as the q record
    alone (the sign canonicalized before grouping; Codex PLAN_D code review 1)."""
    target = _targets([CLEAR[0]])[0]
    flipped = SimpleNamespace(palm_position_object_m=target.palm_position_object_m, hand_q_rad=target.hand_q_rad,
                              palm_quaternion_object_xyzw=[-v for v in target.palm_quaternion_object_xyzw])
    both = rd.reference_hand_points([target, flipped])
    alone = rd.reference_hand_points([target])
    assert both.grasp_count == 1 and both.slot_grasp.tolist() == [0, 0]
    np.testing.assert_array_equal(both.points, alone.points)
    np.testing.assert_array_equal(rd._matrices(both.palm_quaternion[1:]), rd._matrices(alone.palm_quaternion))


def test_the_grasp_points_keep_the_whole_hands_minimum():
    """Per grasp, the shared set at the reference palm pose plus the grasp's kept points have the minimum of every
    hand body's and tool piece's vertices (every hand body's hull and the tool pieces) in every direction; the rest modes of a grasp
    share one grasp's points."""
    from manipulation.tasks.kestrel.core.mdp.arm_starts import HandKinematics

    grasps = _target_set().grasp_ids()
    cases = sorted(t for t, g in grasps.items() if g == grasps[PHONE])
    targets = _targets([*cases, *CLEAR])
    points = rd.reference_hand_points(targets)
    assert points.grasp_count == len({grasps[int(t.target_id)] for t in targets}) == 1 + len(CLEAR)
    assert len(cases) > 1 and len({int(points.slot_grasp[k]) for k, t in enumerate(targets) if int(t.target_id) in cases}) == 1
    kinematics = HandKinematics(COLLISION_HULLS_PATH, H22_JOINT_NAMES)
    sources = rd.shared_point_sources_palm()
    u = _directions(seed=1)
    for k, target in enumerate(targets):
        rotation = _matrix(target.palm_quaternion_object_xyzw)
        position = np.asarray(target.palm_position_object_m)
        posed = kinematics.body_vertices(np.asarray(target.hand_q_rad)[None])
        whole = np.concatenate([posed[name][0] for name in posed] + [sources]) @ rotation.T + position
        g = int(points.slot_grasp[k])
        kept = np.concatenate([points.shared @ rotation.T + position, points.points[points.start[g]:points.start[g + 1]]])
        assert len(kept) < len(whole) / 5  # the hi-fi hulls: 958 hand vertices in all (the earlier colliders: 23154)
        np.testing.assert_allclose((u @ kept.T).min(1), (u @ whole.T).min(1), rtol=0, atol=1e-12)


def _tracker(way, goals, objects, origins, table_height, device):
    n = len(goals)
    buffers = _buffers(n, device)
    buffers["_env"] = SimpleNamespace(scene=SimpleNamespace(env_origins=torch.as_tensor(origins, dtype=torch.float32,
                                                                                         device=device)))
    buffers["cfg"] = SimpleNamespace(table_surface_height_m=table_height)
    bodies = len(way.node_body) + 4
    poses = torch.zeros(n, max(bodies, int(way.node_body.max()) + 1), 7, device=device)
    poses[..., 6] = 1.0
    return SimpleNamespace(
        episode_goal_index=torch.as_tensor(goals, dtype=torch.int64, device=device),
        _robot=SimpleNamespace(data=SimpleNamespace(body_link_pose_w=SimpleNamespace(torch=poses))),
        _asset=SimpleNamespace(data=SimpleNamespace(root_link_pose_w=SimpleNamespace(
            torch=torch.as_tensor(objects, dtype=torch.float32, device=device)))), **buffers)


def _slots(way, goals):
    ids = way.targets.cpu().tolist()
    return torch.tensor([ids.index(g) if g in ids else -1 for g in np.asarray(goals).tolist()])


def _live_depth(tracker):
    """The live depth D = max(0, -h) of the node term's signed height (NaN stays NaN): no tracker buffer since 11-27."""
    height = tracker.target_reference_height_m
    return torch.where(torch.isnan(height), height, (-height).clamp_min(0.0))


def _expected(way, goals, objects, origins, table_height):
    """D in float64 from the float32 inputs the kernel reads (the table top in float32 like the kernel)."""
    slot = _slots(way, goals)
    table = (torch.as_tensor(origins, dtype=torch.float32)[:, 2] + np.float32(table_height)).double()
    return rd.reference_depth_reference(way.depth_points, slot, torch.as_tensor(objects, dtype=torch.float32).double(),
                                        table).numpy()


def _way(tmp_path, targets, device, seed=7):
    rng = np.random.default_rng(seed)
    ids = [int(t.target_id) for t in targets]
    tip_path, _ = _write_tables(tmp_path, ids, rng)
    robot = _Robot(rng)
    return _term(tmp_path, tip_path, targets, _own(targets), robot, device, rng)[0], robot


@pytest.mark.parametrize("device", _devices())
def test_the_kernel_matches_the_float64_reference(tmp_path, device):
    """Random object orientations at heights over random table tops (environment origins and a table surface height):
    the node launch's D equals the float64 reference to float32 rounding, NaN for an unknown target and a non-finite
    object pose; both D > 0 and D = 0 occur; gate_errors gives the live launch's D bit for bit."""
    rng = np.random.default_rng(11)
    pool = sorted(_target_set().target_ids)
    ids = sorted({PHONE, *CLEAR, *rng.choice(pool, 9, replace=False).tolist()})
    way, _ = _way(tmp_path, _targets(ids), device)
    n = 389
    goals = rng.choice(ids + [13, 17], n)
    q = rng.normal(size=(n, 4))
    objects = np.zeros((n, 7))
    objects[:, 3:] = q / np.linalg.norm(q, axis=1, keepdims=True)
    origins = rng.uniform(-0.5, 0.5, (n, 3))
    table_height = 0.03
    objects[:, :2] = origins[:, :2] + rng.normal(0.0, 0.2, (n, 2))
    objects[:, 2] = origins[:, 2] + table_height + rng.uniform(-0.05, 0.4, n)
    goals[0], goals[1] = ids[0], 13
    objects[0, 4] = np.nan
    # Quaternions off unit length within the tracker's validity tolerance (Codex review c368e2f1: the kernel normalizes
    # like the reference) and a degenerate one (NaN).
    objects[2:60, 3:] *= rng.uniform(1.0 - 9e-4, 1.0 + 9e-4, (58, 1))
    goals[60], objects[60, 3:] = ids[0], 0.0
    tracker = _tracker(way, goals, objects, origins, table_height, device)
    way(tracker)
    got = _live_depth(tracker).cpu().double().numpy()
    expected = _expected(way, goals, objects, origins, table_height)
    unknown = ~np.isin(goals, ids)
    assert np.isnan(got[0]) and np.isnan(got[1]) and np.isnan(got[unknown]).all()
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    np.testing.assert_allclose(got, expected, rtol=0, atol=5e-6)
    known = ~np.isnan(expected)
    assert (expected[known] > 0.01).sum() > 50 and (expected[known] == 0.0).sum() > 50
    assert np.isnan(got[60]) and np.isnan(expected[60])
    # The gate per environment: D = 0 exactly where the reference's is, but within float32 rounding of zero.
    differ = known & ((got == 0.0) != (expected == 0.0))
    assert (np.abs(expected[differ]) < 5e-6).all()
    rows = torch.as_tensor(rng.choice(n, 40, replace=False))
    way_max, angle_max, height = way.gate_errors(tracker.episode_goal_index[rows],
                                                tracker._robot.data.body_link_pose_w.torch[rows],
                                                tracker._asset.data.root_link_pose_w.torch[rows],
                                                tracker._env.scene.env_origins[rows], table_height)
    assert torch.equal(height.nan_to_num(-1.0), tracker.target_reference_height_m[rows].nan_to_num(-1.0))
    assert torch.equal(way_max.nan_to_num(-1.0), tracker.target_node_way_max_m[rows].nan_to_num(-1.0))
    # The approach angle (the two-way approach excess's theta, part 8 of 12-02) against its float64 reference (acos is
    # steep at 0 and pi: the cosines to float32 rounding).
    angle = tracker.target_approach_angle_rad.cpu().double().numpy()
    expected_angle = rd.approach_angle_reference(way.depth_points, _slots(way, goals),
                                                 torch.as_tensor(objects, dtype=torch.float32).double()).numpy()
    np.testing.assert_array_equal(np.isnan(angle), np.isnan(expected_angle))
    np.testing.assert_allclose(np.cos(angle), np.cos(expected_angle), rtol=0, atol=2e-6)
    np.testing.assert_allclose(angle, expected_angle, rtol=0, atol=2e-3)


@pytest.mark.parametrize("device", _devices())
def test_the_phone_at_rest_and_clear_targets(tmp_path, device):
    """At its rest pose the cellphone's reference is 253 mm under the table by the S2 bracket and link7 (Rev D: 214 mm,
    the study's census, palm + tool), its palm hull 132.7 mm (the study's 125 mm: the inscribed palm balls, which reach
    6-9 mm less low), the whole
    hand as deep as the bracket; three CLEAR targets at their rest poses give 0, with a 2 mm margin."""
    targets = _targets([PHONE, *CLEAR])
    way, _ = _way(tmp_path, targets, device)
    points = way.depth_points
    n = len(targets)
    objects = np.zeros((n, 7))
    origins = np.zeros((n, 3))
    origins[:, 2] = 0.4
    objects[:, 2] = 0.4 + np.asarray([t.rest_height_m for t in targets])
    objects[:, 3:] = np.asarray([t.rest_quaternion_xyzw for t in targets])
    goals = np.asarray([int(t.target_id) for t in targets])
    slot = torch.arange(n)
    table = torch.full((n,), 0.4, dtype=torch.float64)
    obj = torch.as_tensor(objects)

    def depth(shared, grasp=False):
        part = rd.ReferenceHandPoints(shared, points.points if grasp else np.zeros((0, 3)),
                                      points.start if grasp else np.zeros(points.grasp_count + 1, np.int64),
                                      points.slot_grasp, points.palm_position, points.palm_quaternion,
                                      points.approach)
        return rd.reference_depth_reference(part, slot, obj, table).numpy()

    phone, clear = goals == PHONE, goals != PHONE
    sources = rd.shared_point_sources_palm()
    palm, tool, whole = depth(sources[:len(rd.shared_point_pieces_palm()[0])]), depth(points.shared), depth(points.shared, grasp=True)
    assert palm[phone][0] == pytest.approx(0.1327, abs=5e-4) and tool[phone][0] == pytest.approx(0.2529, abs=5e-4)
    assert whole[phone][0] == pytest.approx(tool[phone][0], abs=1e-12)
    assert clear.sum() == 3 and (whole[clear] == 0.0).all()
    raised = rd.reference_depth_reference(points, slot, obj, table + 0.002).numpy()
    assert (raised[clear] == 0.0).all()
    tracker = _tracker(way, goals, objects, origins, 0.0, device)
    way(tracker)
    got = _live_depth(tracker).cpu().double().numpy()
    np.testing.assert_allclose(got[phone], whole[phone], rtol=0, atol=5e-6)
    assert (got[clear] == 0.0).all()


def test_the_contract_records_the_rule_and_the_sources():
    contract = rd.reference_depth_contract()
    assert contract["shared_points"] == len(rd.shared_points_palm())
    assert len(contract["grasp_bodies"]) == 22 and rd.PALM_BODY not in contract["grasp_bodies"]
    assert contract["hulls_sha256"] == hashlib.sha256(COLLISION_HULLS_PATH.read_bytes()).hexdigest()
    assert "no_allowance" in contract["points"]
    assert contract["approach_cone_rad"] == rd.APPROACH_CONE_RAD == pytest.approx(math.radians(100.0))
    np.testing.assert_allclose(contract["approach_axis_palm"], [1.0, 0.0, 0.0], rtol=0, atol=1e-12)


def _multiply(a, b):
    """The xyzw quaternion product a b (b first, then a)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def _reference_state(targets, rows, objects):
    """(h, D, gap, D_s) float64 of environments on ``targets``' rows ``rows`` (N,) at the object poses ``objects`` (N, 7)
    over a table top at 0 - the torch references (reference_height_reference, live_depth_reference, the catalog hull's
    clearance, seated_depth_reference)."""
    from manipulation.tasks.kestrel.core.sensing.object_clearance import hull_table_clearance

    points = rd.reference_hand_points(targets)
    n = len(rows)
    pose = torch.as_tensor(objects, dtype=torch.float64)
    height = rd.reference_height_reference(points, torch.as_tensor(rows), pose, torch.zeros(n, dtype=torch.float64))
    gap = hull_table_clearance(pose.float(), torch.zeros(n), _catalog(targets, list(rows))).double()
    return height, rd.live_depth_reference(height), gap, rd.seated_depth_reference(gap, height)


def _effective(depth, seated, holding):
    """D* (reference_depth.effective_depth_reference) of the live and seated depths with the palm within the holding
    band (``holding``) or not, float64."""
    from manipulation.tasks.kestrel.task.course import ladder

    return rd.effective_depth_reference(depth, seated, torch.as_tensor(holding), ladder.RESTING_ALLOWANCE_M)


def _far_interval(depth: torch.Tensor) -> torch.Tensor:
    """(N, 5) INTERVAL_COLUMNS-ordered values: the palm and the pads far (test_ladder.FAR), D* ``depth`` (N,), its dtype."""
    from tests.kestrel.task.test_ladder import FAR

    far = torch.tensor(FAR, dtype=depth.dtype).expand(len(depth), len(FAR))
    return torch.cat((far, depth[:, None]), dim=1)


def _reachable(effective):
    """Whether a native start whose effective depth is D* ``effective`` (the palm and the pads far) is reachable by the
    start scan (ladder.start_top: reachable with no B band met the switch, else 0)."""
    from manipulation.tasks.kestrel.task.course import ladder
    from tests.kestrel.task.test_ladder import LAYOUT

    errors = _far_interval(torch.tensor([float(effective)], dtype=torch.float32))
    one = torch.ones(1, dtype=torch.bool)
    return int(ladder.start_top(errors, one, one, LAYOUT.table("cpu"))[0]) == LAYOUT.reach_row


def test_the_users_thin_plate_cases_and_the_palm_up_hand():
    """The user 11-30: the start scan judges the effective depth D* - the live depth D = max(0, -h) where the palm is
    within the holding band 8 (the hand at the reference), else max(D, D_s - 1 mm). The
    phone grasp 460074641 at its flat rest (target 14722388513: the reference palm parallel above the phone, the
    reference fingers under it): (A) the phone lying flat on the table, the palm on top, the fingers not under it - the
    reference fingers 2.3 cm inside the table, D = D_s = 2.3 cm: D* 2.3 cm, not reachable; (B) the same phone resting on
    the reference fingers (held up by them, 2.3 cm off the table): D = 0 although D_s stays 2.3 cm - with the palm at
    the reference D* = 0, reachable; the same raised phone carried by a hand away from the reference (a lift fake): D* =
    D_s - 1 mm, not reachable. A palm-up reference (target 2972677: clear at rest, approaching 151 deg from straight
    down) is reachable at rest - no approach condition in the scan (the two-way approach excess guides it, part 8)."""
    from manipulation.tasks.kestrel.task.course import ladder

    targets = _targets([PLATE, UNDER])
    plate, under = sorted(targets, key=lambda target: int(target.target_id) != PLATE)
    targets, rows = [plate, under], [0, 0, 1]
    objects = np.zeros((3, 7))
    objects[:, 3:] = [plate.rest_quaternion_xyzw, plate.rest_quaternion_xyzw, under.rest_quaternion_xyzw]
    objects[:, 2] = [plate.rest_height_m, plate.rest_height_m, under.rest_height_m]
    _, _, gap, seated = _reference_state(targets, rows, objects)
    objects[1, 2] += float(seated[1]) - float(gap[1]) + 5e-4                    # (B): lifted onto the fingers
    height, depth, gap, seated = _reference_state(targets, rows, objects)
    assert abs(float(gap[0])) < 1e-4 and float(gap[1]) == pytest.approx(0.0234, abs=1e-3)
    assert float(depth[0]) == pytest.approx(0.0234, abs=1e-3) and float(seated[0]) == pytest.approx(float(depth[0]), abs=1e-5)
    assert float(depth[1]) == 0.0 and float(seated[1]) == pytest.approx(float(seated[0]), abs=1e-6)
    assert float(depth[2]) == 0.0 and float(seated[2]) == 0.0
    points = rd.reference_hand_points(targets)
    angle = rd.approach_angle_reference(points, torch.as_tensor(rows), torch.as_tensor(objects))
    assert math.degrees(float(angle[2])) > 140.0
    # The palm at the reference (holding): A blocked, B and the palm-up hand reachable; B carried far away: blocked.
    held = _effective(depth, seated, [True, True, True])
    carried = _effective(depth, seated, [False, False, False])
    assert held[0] == pytest.approx(0.0234, abs=1e-3) and float(held[1]) == 0.0 and float(held[2]) == 0.0
    assert float(carried[1]) == pytest.approx(float(seated[1]) - ladder.RESTING_ALLOWANCE_M, abs=1e-9)
    values = torch.cat((held, carried[1:2]))
    assert ladder.reach_criterion(_far_interval(values)).tolist() == [False, True, True, False]
    assert [_reachable(value) for value in values] == [False, True, True, False]


def test_a_lift_clears_the_live_depth_but_d_star_needs_the_palm_at_the_reference():
    """The live depth is not lift-invariant: the cellphone 6080617474 at its rest pose has D > 10 cm, lifted 60 cm D = 0.
    D* takes the live depth only with the palm in the holding band 8, so an object held up by a hand far from the
    reference (the 11-27 side-pinch lift) reads D* = D_s - 1 mm, not reachable at the start scan; the same lifted pose
    with the palm in band 8 - the hand at the reference grasp holding the object - is reachable."""

    phone = _targets([PHONE])[0]
    objects = np.zeros((2, 7))
    objects[:, 3:] = phone.rest_quaternion_xyzw
    objects[:, 2] = phone.rest_height_m + np.array([0.0, 0.6])
    _, depth, _, seated = _reference_state([phone], [0, 0], objects)
    assert float(depth[0]) > 0.1 and float(depth[1]) == 0.0
    assert float(seated[1]) == pytest.approx(float(seated[0]), abs=1e-6) and float(seated[0]) > 0.1
    far, near = _effective(depth[1:], seated[1:], [False]), _effective(depth[1:], seated[1:], [True])
    assert float(far[0]) == pytest.approx(float(seated[1]) - 0.001, abs=1e-9) and float(near[0]) == 0.0
    assert not _reachable(far[0]) and _reachable(near[0])


def test_the_reachability_margin_is_5_mm():
    """The user 11-30: D* <= 5 mm (REFERENCE_REACH_MARGIN_M; the reference's own few-mm finger-link penetration at the
    object's bottom edge - exp2: 15 % of the completed final grasps below the table, 2.4 % beyond 5 mm). Exactly 5 mm
    passes, the next float above it fails, in float32 (the interval maxima, the kernel's f32 margin) and float64; the
    phone of the thin-plate cases held up at the reference so that its reference fingers are 4 mm / 6 mm below the
    table: reachable / not at the start scan."""
    from manipulation.tasks.kestrel.task.course import ladder

    margin = ladder.REFERENCE_REACH_MARGIN_M
    assert margin == 0.005
    for dtype in (torch.float32, torch.float64):
        at = torch.tensor(margin, dtype=dtype)
        depth = torch.stack((at, torch.nextafter(at, torch.tensor(1.0, dtype=dtype)), torch.zeros((), dtype=dtype),
                             torch.tensor(math.nan, dtype=dtype)))
        assert ladder.reach_criterion(_far_interval(depth)).tolist() == [True, False, True, False]
    plate = _targets([PLATE])[0]
    objects = np.zeros((3, 7))
    objects[:, 3:] = plate.rest_quaternion_xyzw
    objects[:, 2] = plate.rest_height_m
    _, depth, _, _ = _reference_state([plate], [0, 0, 0], objects)
    objects[:, 2] += float(depth[0]) - np.array([0.004, 0.006, 0.0])          # raised onto the reference fingers
    _, depth, _, seated = _reference_state([plate], [0, 0, 0], objects)
    assert depth.numpy() == pytest.approx([0.004, 0.006, 0.0], abs=2e-5)
    held = _effective(depth, seated, [True, True, True])
    assert [_reachable(value) for value in held] == [True, False, True]


def _catalog(targets, slots_of_envs):
    """The ObjectCatalog of ``targets``' objects (the TargetSet's geometry), environment k on target
    slots_of_envs[k]."""
    from manipulation.tasks.kestrel.core.scene.object_catalog import ObjectCatalog, dataset_object_cfgs

    selection = _target_set().select([int(t.target_id) for t in targets])
    object_slots = list(selection.object_slots)
    specs = dataset_object_cfgs(selection.objects)
    slot_of = _target_set().arrays["object_slot"]
    index = [object_slots.index(int(slot_of[int(targets[k].slot)])) for k in slots_of_envs]
    return ObjectCatalog(specs, torch.as_tensor(index), device="cpu")


def test_the_seated_depth_is_the_depth_of_the_object_set_down_as_it_is(tmp_path):
    """D_s = max(0, gap - h) (the user 11-27; gap the object's signed clearance, h the reference hand's signed height):
    on random orientations of seven targets' objects lifted 3 .. 40 cm, D_s equals the live D of the same orientation
    set down on the table (the object moved down by its clearance: a brute-force reference) to float32 rounding; a
    further lift or a translation leaves it; resting on the table it is live D."""
    from manipulation.tasks.kestrel.core.sensing.object_clearance import hull_table_clearance

    rng = np.random.default_rng(23)
    pool = sorted(_target_set().target_ids)
    ids = sorted({PHONE, UNDER, *CLEAR, *rng.choice(pool, 3, replace=False).tolist()})
    targets = _targets(ids)
    way, _ = _way(tmp_path, targets, "cpu")
    n = 240
    rows = rng.integers(0, len(targets), n)
    goals = np.asarray([int(targets[k].target_id) for k in rows])
    catalog = _catalog(targets, rows)
    q = rng.normal(size=(n, 4))
    origins = rng.uniform(-0.5, 0.5, (n, 3))
    table_height = 0.03

    def run(objects):
        tracker = _tracker(way, goals, objects, origins, table_height, "cpu")
        way(tracker)
        pose = torch.as_tensor(objects, dtype=torch.float32)
        top = torch.as_tensor(origins[:, 2], dtype=torch.float32) + np.float32(table_height)
        gap = hull_table_clearance(pose, top, catalog)
        return (tracker.target_reference_height_m.clone(), _live_depth(tracker), gap,
                rd.seated_depth_reference(gap, tracker.target_reference_height_m))

    objects = np.zeros((n, 7))
    objects[:, 3:] = q / np.linalg.norm(q, axis=1, keepdims=True)
    objects[:, :2] = origins[:, :2] + rng.normal(0.0, 0.1, (n, 2))
    objects[:, 2] = origins[:, 2] + table_height
    # Lift every object 3 .. 40 cm clear of the top (its lowest point; the clearance at the provisional height).
    objects[:, 2] += rng.uniform(0.03, 0.40, n) - run(objects)[2].double().numpy()
    height, depth, gap, seated = run(objects)
    assert (gap > 0.0).all() and torch.isfinite(seated).all()
    # Set down: the object moved down by its clearance, its lowest point on the top; there live D is the brute force.
    down = objects.copy()
    down[:, 2] -= gap.double().numpy()
    _, depth_down, gap_down, seated_down = run(down)
    assert gap_down.abs().max() < 1e-5
    torch.testing.assert_close(seated, depth_down, rtol=0, atol=2e-5)
    torch.testing.assert_close(seated_down, depth_down, rtol=0, atol=2e-5)           # on the table D_s is live D
    assert (depth_down > 0.01).sum() > 30 and (depth_down == 0.0).sum() > 30
    # A further lift and a sideways move change h and the gap alike.
    moved = objects.copy()
    moved[:, 2] += 0.25
    moved[:, :2] += 0.07
    height_moved, depth_moved, _, seated_moved = run(moved)
    torch.testing.assert_close(seated_moved, seated, rtol=0, atol=2e-5)
    torch.testing.assert_close(height_moved - height, torch.full_like(height, 0.25), rtol=0, atol=2e-5)
    assert (depth_moved == 0.0).all()


def test_the_seated_depth_is_nan_without_a_finite_pose():
    gap = torch.tensor([0.1, -math.inf, 0.0, math.nan])
    height = torch.tensor([0.05, 0.0, math.nan, 0.0])
    out = rd.seated_depth_reference(gap, height)
    assert out[0] == pytest.approx(0.05) and torch.isnan(out[1:]).all()

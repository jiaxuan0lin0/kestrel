"""exp/way-potential-20261122: the finger-node hand term (task/guidance/hand_nodes.py) - W_k of the five
distal pads, theta_k, the pads' maxima and the finger chains' inputs of the node kernel against an independent NumPy
reference (float64: the node centre from the link pose, the way grid read at wayfield2.lookup's point, the
reference link orientations from the URDF's float64 link frames, H22HandGeometry; the chains' points, references,
object rows, straight distances S_f and the charged C_f = sum (|x - x_ref| + depth) with each point's intrusion depth
on the object's signed-distance grid - rope v3: the roots at their link origins and the rigid fingertips from their link
poses, the thumb's padded point its fingertip -, invalid nodes and episodes without a target, the rope field's nodes and
grasp rows), and the chain values D_f and Xc of the rope field (hand_rope.py, the user 11-26; the best-so-far finger
quantities' inputs since 11-27; the whole-hand field 12-20) against its float64 reference on the kernel's float64 chains
and the drawn noise, on synthetic tables, rope fields and signed-distance files in the builders' formats, CPU and CUDA;
the node angles independent of the positions; every chain at its reference
with no bead inside the object has no value, a bead pressed in charges its chain; a reset redraws its rows' noise and the
restore rows read it; the cases of a grasp read its grids and rope rows; the refusals; the finger part's row weights;
the gate of _target_metrics against a NumPy reference. Nothing here ran in simulation."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

from manipulation.robots import FR3_JOINT_NAMES, H22_JOINT_NAMES, H22_PALM_BODY_NAME
from manipulation.robots.h22_hand_geometry import H22HandGeometry, quaternion_matrix
from manipulation.tasks.kestrel.core.mdp.reference_contact_warp import WAY_BLOCK, way_excess
from manipulation.tasks.kestrel.task.guidance import hand_nodes as hn
from manipulation.tasks.kestrel.task.guidance import hand_rope as hr
from manipulation.tasks.kestrel.task.guidance import object_sdf as osdf
from manipulation.tasks.kestrel.task.guidance.hand_rope import chain_layout
from tests.kestrel.task import rope_helpers

# The way-excess lookup's float64 reference (until 11-23 in test_free_way.py, the free_way_v2 row distance's tests).

def _matrix(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _trilinear(origin, cells, spacing, unit, point):
    """The trilinear read, float64: g = (point - origin) / spacing clamped to [0, n - 1] per axis (inside the box the
    lookup itself; at any point the clamped read free_way_v1 took)."""
    n = np.asarray(cells.shape)
    g = np.clip((point - origin) / spacing, 0.0, n - 1)
    low = np.minimum(np.floor(g).astype(int), n - 2)
    t = g - low
    value = 0.0
    for corner in np.ndindex(2, 2, 2):
        weight = np.prod([t[a] if corner[a] else 1.0 - t[a] for a in range(3)])
        value += weight * cells[tuple(low + np.asarray(corner))]
    return unit * value


def _lookup_point(origin, cells, centre, spacing, local):
    """wayfield2.lookup's read point, float64, transcribed: q = c0 + (x - c0) clip(min over the axes of the ray's exit
    parameter, 0, 1) with the box [origin, origin + (n - 1) spacing]."""
    top = origin + (np.asarray(cells.shape) - 1) * spacing
    d = local - centre
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(d > 0, (top - centre) / d, np.where(d < 0, (origin - centre) / d, np.inf))
    return centre + d * np.clip(s.min(), 0.0, 1.0)


def _numpy_excess(origin, cells, centre, spacing, unit, local):
    """The lookup's reference, float64: the trilinear read at wayfield2.lookup's point."""
    return _trilinear(origin, cells, spacing, unit, _lookup_point(origin, cells, centre, spacing, local))


NODES = hn.load_hand_nodes()
TIPS = [k for k, segment in enumerate(NODES.segments) if segment == "DP"]
CHAIN, POINT = chain_layout(NODES)
# The chains' points that are not nodes (the roots and fingertips): (chain, point) -> (link, offset, radius).
EXTRA = {(c, p): (link, offset, radius) for c, p, link, offset, radius in hr.chain_extra_points()}
# The synthetic signed-distance grids' cell size [m].
SDF_SPACING = 0.008


def _devices():
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


class _Robot:
    """An articulation's names: the FR3 joints first, the hand joints shuffled; bodies with the node links among them."""

    def __init__(self, rng):
        hand = list(H22_JOINT_NAMES)
        self.order = list(FR3_JOINT_NAMES) + [hand[k] for k in rng.permutation(len(hand))]
        bodies = ["fr3_link0", H22_PALM_BODY_NAME, *NODES.links, "right_index_elastomer", "right_thumb_MC"]
        self.body_names = [bodies[k] for k in rng.permutation(len(bodies))]

    def find_joints(self, names, preserve_order=True):
        assert preserve_order
        return [self.order.index(name) for name in names], list(names)


def _write_tables(tmp_path, target_ids, rng, *, spacing=0.006, unit=1.0e-4):
    """The fingertip table of ``target_ids`` with random grids around the origin; returns its path and the dense grids
    {(target index, finger): (origin, cells, centre)}."""
    dense, count, width = {}, len(target_ids), 5
    shapes = rng.integers(3, 8, (count, width, 3))
    origin = rng.uniform(-0.06, -0.01, (count, width, 3)).astype(np.float32)
    top = origin + (shapes - 1) * spacing
    centre = (origin + rng.uniform(0.1, 0.9, (count, width, 3)) * (top - origin)).astype(np.float32)
    offset, data, at = np.zeros((count, width), np.int64), [], 0
    for t in range(count):
        for c in range(width):
            cells = rng.integers(0, 3000, size=tuple(shapes[t, c])).astype(np.uint16)
            offset[t, c] = at
            data.append(cells.ravel())
            dense[t, c] = (origin[t, c].astype(np.float64), cells.astype(np.float64), centre[t, c].astype(np.float64))
            at += cells.size
    np.savez(tmp_path / "tip.npz", target_ids=np.asarray(target_ids, np.int64), has=np.ones((count, width), bool),
             origin=origin, shape=shapes.astype(np.int32), offset=offset, spacing=np.float32(spacing),
             unit=np.float32(unit), data=np.concatenate(data), centre=centre,
             focal_dp=np.float32(NODES.offsets_m[TIPS]),
             dp_links=np.asarray([f"right_{finger}_DP" for finger in hn.FINGERS]))
    return tmp_path / "tip.npz", dense


def _write_sdf(path, objects, rng, radius=None):
    """An object_sdf/v1 file of ``objects`` objects (object_slot 0 .. objects - 1, the synthetic rope fields' ids): each
    a ball's signed distance |x - c| - R (R 8-12 cm, or ``radius``; c within 1 cm of the origin) on an 8 mm grid over
    [-20, 20] cm; returns the dense grids [(origin, cells)] in float64 of the stored float32 values."""
    shape = np.array([51, 51, 51])
    origin = np.full(3, -0.2)
    grid = origin + SDF_SPACING * np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
    dense, data, offsets = [], [], []
    for o in range(objects):
        r = rng.uniform(0.08, 0.12) if radius is None else radius
        cells = (np.linalg.norm(grid - rng.uniform(-0.01, 0.01, 3), axis=-1) - r).astype(np.float32)
        offsets.append(sum(len(piece) for piece in data))
        data.append(cells.ravel())
        dense.append((origin.astype(np.float32).astype(np.float64), cells.astype(np.float64)))
    np.savez(path, format=np.array(osdf.OBJECT_SDF_FORMAT), spacing=np.float64(SDF_SPACING),
             clearance_m=np.float64(0.008), object_slot=np.arange(objects, dtype=np.int64),
             origin=np.tile(origin, (objects, 1)), shape=np.tile(shape, (objects, 1)), offset=np.asarray(offsets),
             data=np.concatenate(data), source=np.array("synthetic"), source_sha256=np.asarray(["0"] * objects))
    return dense


def _depth_reference(dense, o, x, radius):
    """object_sdf.bead_depth in float64: max(0, r - trilinear sd) inside object row o's box, else 0."""
    origin, cells = dense[o]
    g = (x - origin) / SDF_SPACING
    n = np.asarray(cells.shape)
    if not ((g >= 0.0).all() and (g <= n - 1).all()):
        return 0.0
    return max(0.0, radius - _trilinear(origin, cells, SDF_SPACING, 1.0, x))


def _own(targets):
    """Every target its own grasp (a set without case records)."""
    return {int(target.target_id): int(target.target_id) for target in targets}


def _targets(ids, rng):
    out = []
    for target in ids:
        q = rng.normal(size=4)
        out.append(SimpleNamespace(target_id=int(target), hand_q_rad=tuple(rng.uniform(-0.2, 1.2, 22)),
                                   palm_position_object_m=tuple(rng.uniform(-0.05, 0.05, 3)),
                                   palm_quaternion_object_xyzw=tuple(q / np.linalg.norm(q))))
    return out


def _way(tip_path, targets, grasps, robot, device, field, sdf_path, noise_std=1.0, detour_weight=hr.DETOUR_WEIGHT):
    """HandNodeWay with the synthetic fields' digests (the table bound to the synthetic scene first, as a publish
    binds a set's table)."""
    hn.bind_way_table(rope_helpers.SCENE_DIGEST, tip_path)
    return hn.HandNodeWay(NODES, tip_path, targets, grasps, robot, device, field, sdf_path,
                          rope_helpers.SCENE_DIGEST, rope_helpers.GRASP_DIGEST, detour_weight, noise_std=noise_std)


def _term(tmp_path, tip_path, targets, grasps, robot, device, rng, *, objects=2, reference=None,
          bias=0.0, radius=None, noise_std=1.0, detour_weight=hr.DETOUR_WEIGHT):
    """HandNodeWay of ``targets`` (``grasps`` target id -> grasp id) with a synthetic rope field of them
    (rope_helpers.write_field; ``reference`` the grasps' chains in sorted grasp order, ``bias`` each node's excess at
    the reference; the grasps on the objects in turn) and signed-distance grids of its ``objects`` objects; returns the
    term and the dense SDF grids."""
    field = rope_helpers.write_field(tmp_path / "field", grasps, rng, objects=objects, reference=reference, bias=bias,
                                     ob=np.arange(len(set(grasps.values()))) % objects)
    dense = _write_sdf(tmp_path / "sdf.npz", objects, rng, radius)
    return _way(tip_path, targets, grasps, robot, device, field, tmp_path / "sdf.npz", noise_std, detour_weight), dense


def _angle(rotation):
    """The rotation angle of a rotation matrix (atan2 of the axis part and the cosine; exact near 0 and pi)."""
    vee = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]])
    return math.atan2(0.5 * np.linalg.norm(vee), 0.5 * (np.trace(rotation) - 1.0))


def _chain_point(c, p, x, pose_of):
    """Chain c's point p in float64 and its radius: a node's centre ``x[k]`` (the node file's radius), else the chain's
    own link point (EXTRA; ``pose_of(link)`` -> (position, rotation) in the object frame; the root its link origin, the
    fingertip its DP-frame offset) - the kernel's float32 offsets and radii."""
    at = [k for k in range(14) if (CHAIN[k], POINT[k]) == (c, p)]
    if at:
        return x[at[0]], float(np.float32(NODES.radii_m[at[0]]))
    link, offset, radius = EXTRA[c, p]
    position, rotation = pose_of(link)
    return position + rotation @ np.float32(offset).astype(np.float64), float(np.float32(radius))


def _chains(way, dense, slot, x, pose_of):
    """The five chains of one environment in float64 (the node kernel's chain outputs): ``slot`` its target row (-1
    without a target), ``x`` (14, 3) its node centres and ``pose_of`` its link poses (object frame) -> points /
    reference (5, 5, 3) (the padded points repeating the point before them), object row, per point s_k (5, 5) and
    s_k + depth_k (5, 5) (0 for the padding and an invalid chain), ok (5,)."""
    valid = way.rope.chain_valid.cpu().numpy().astype(bool)
    reference = np.zeros((5, 5, 3)) if slot < 0 else way.rope.reference.cpu().double().numpy()[slot]
    obj = 0 if slot < 0 else int(way.rope.target_object[slot])
    points = reference.copy()
    ok = np.full(5, slot >= 0)
    straight, charged = np.zeros((5, 5)), np.zeros((5, 5))
    for c in range(5):
        for p in range(5):
            if slot < 0 or not valid[c, p]:
                continue
            point, radius = _chain_point(c, p, x, pose_of)
            if not np.isfinite(point).all():
                ok[c] = False
                continue
            points[c, p] = point
            s = np.linalg.norm(point - reference[c, p])
            straight[c, p] = s
            charged[c, p] = s + _depth_reference(dense, int(way.rope.object_slot[obj]), point, radius)
        for p in range(1, 5):
            if not valid[c, p]:
                points[c, p] = points[c, p - 1]
    points[~ok] = reference[~ok]
    return points, reference, obj, np.where(ok[:, None], straight, 0.0), np.where(ok[:, None], charged, 0.0), ok


def _expected(way, targets, dense, sdf, run_ids, poses, bodies, obj, goals, spacing):
    """The node term in float64 (module docstring) on a table of cell size ``spacing`` [m]: per environment the
    pads' W (5,), theta (14,), the pads' maxima and the chains (_chains)."""
    geometry = H22HandGeometry()
    table_row = {t: i for i, t in enumerate(run_ids)}
    reference = {}
    for target in targets:
        frames = geometry.link_frames(np.asarray(target.hand_q_rad))
        palm_r = quaternion_matrix(target.palm_quaternion_object_xyzw)
        reference[target.target_id] = [palm_r @ frames[link][0] for link in NODES.links]
    slots = {t: i for i, t in enumerate(way.targets.cpu().tolist())}
    n = len(goals)
    out = dict(way=np.full((n, 5), np.nan), angle=np.full((n, 14), np.nan), way_max=np.full(n, np.nan),
               angle_max=np.full(n, np.nan), points=np.zeros((n, 5, 5, 3)),
               reference=np.zeros((n, 5, 5, 3)), object=np.zeros((n, 5), np.int64), straight=np.zeros((n, 5, 5)),
               charged=np.zeros((n, 5, 5)), ok=np.zeros((n, 5), bool), row=np.zeros(n, np.int64))
    target_row = way.rope.target_row.cpu().numpy()
    for i in range(n):
        g = int(goals[i])
        object_r, object_p = _matrix(obj[i, 3:]), obj[i, :3]
        x = np.full((14, 3), np.nan)
        if g in reference:
            for k, link in enumerate(NODES.links):
                pose = poses[i, bodies.index(link)]
                link_r = _matrix(pose[3:])
                x[k] = object_r.T @ (pose[:3] + link_r @ NODES.offsets_m[k] - object_p)
                if k in TIPS and np.isfinite(x[k]).all():
                    finger = hn.FINGERS.index(NODES.fingers[k])
                    origin, cells, centre = dense[table_row[g], finger]
                    out["way"][i, finger] = (np.linalg.norm(x[k] - centre)
                                             + _numpy_excess(origin, cells, centre, spacing, 1.0e-4, x[k]))
                out["angle"][i, k] = _angle(reference[g][k].T @ (object_r.T @ link_r))
        way_k, angle_k = out["way"][i], out["angle"][i][TIPS]
        if (np.isfinite(way_k) & np.isfinite(angle_k)).all():
            out["way_max"][i], out["angle_max"][i] = way_k.max(), angle_k.max()
        def pose_of(link, i=i, object_r=object_r, object_p=object_p):
            pose = poses[i, bodies.index(link)]
            return object_r.T @ (pose[:3] - object_p), object_r.T @ _matrix(pose[3:])

        slot = slots.get(g, -1)
        chains = _chains(way, sdf, slot, x, pose_of)
        for name, value in zip(("points", "reference", "object", "straight", "charged", "ok"), chains):
            out[name][i] = value
        out["row"][i] = target_row[slot] if slot >= 0 else 0        # the field's grasp row (0 without a target)
    return out


def _rope_expected(way, expected):
    """The rope field's D_f (n, 5) and Xc (n,) on the float64 chains with the term's noise (rope_helpers' float64 field
    and composition)."""
    eps = way.rope.eps.cpu().double().numpy()
    _, value, straight = rope_helpers.reference_values(way.field_path, expected["row"], eps, expected["points"],
                                                       expected["reference"], expected["ok"], expected["charged"])
    pairs = [rope_helpers.compose(value[i], straight[i], expected["ok"][i]) for i in range(len(value))]
    return np.stack([d for d, _ in pairs]), np.array([xc for _, xc in pairs])


def _buffers(n, device):
    """The tracker's node buffers (task_state._init_stage) and the table top the reference depth reads (the environment
    origins at 0, the table surface at 0; test_reference_depth.py tests the depth)."""
    return dict(target_node_way_m=torch.zeros(n, 5, device=device),
                target_node_angle_rad=torch.zeros(n, 14, device=device),
                target_node_way_max_m=torch.zeros(n, device=device), target_node_angle_max_rad=torch.zeros(n, device=device),
                target_chain_value_m=torch.zeros(n, 5, device=device),
                target_node_excess_max_m=torch.zeros(n, device=device),
                target_approach_angle_rad=torch.zeros(n, device=device),
                target_reference_height_m=torch.zeros(n, device=device),
                _env=SimpleNamespace(scene=SimpleNamespace(env_origins=torch.zeros(n, 3, device=device))),
                cfg=SimpleNamespace(table_surface_height_m=0.0), _endpoint_sample=True)


def _setup(tmp_path, device, n=257, seed=3, spacing=0.006, **rope):
    rng = np.random.default_rng(seed)
    run_ids = [7, 9]
    tip_path, dense = _write_tables(tmp_path, run_ids + [11], rng, spacing=spacing)
    targets = _targets(run_ids, rng)
    robot = _Robot(rng)
    way, sdf = _term(tmp_path, tip_path, list(reversed(targets)), _own(targets), robot, device, rng, **rope)
    bodies = robot.body_names
    # Link poses around the grids: the reference grasp's link poses (object frame) plus noise, on a random object pose.
    generator = np.random.default_rng(seed + 1)
    goals = generator.choice([7, 9, 13], n, p=[0.45, 0.45, 0.1])
    obj = np.zeros((n, 7))
    obj[:, :3] = generator.normal(0.0, 0.2, (n, 3))
    q = generator.normal(size=(n, 4))
    obj[:, 3:] = q / np.linalg.norm(q, axis=1, keepdims=True)
    poses = np.zeros((n, len(bodies), 7))
    q = generator.normal(size=(n, len(bodies), 4))
    poses[..., 3:] = q / np.linalg.norm(q, axis=-1, keepdims=True)
    poses[..., :3] = generator.normal(0.0, 0.2, (n, len(bodies), 3))
    reference = way.reference_link_pose.cpu().double().numpy()
    for i in range(n):
        if goals[i] not in run_ids:
            continue
        slot = run_ids.index(goals[i])
        object_r = _matrix(obj[i, 3:])
        for k, link in enumerate(NODES.links):
            local_p = reference[slot, k, :3] + generator.normal(0.0, 0.02, 3)
            turn = generator.normal(size=4) * np.array([0.3, 0.3, 0.3, 1.0])
            turn[3] = abs(turn[3]) + 1.0 if i % 3 else -abs(turn[3]) - 0.2      # both quaternion signs
            local_q = _multiply(reference[slot, k, 3:], turn / np.linalg.norm(turn))
            poses[i, bodies.index(link), :3] = obj[i, :3] + object_r @ local_p
            poses[i, bodies.index(link), 3:] = _multiply(obj[i, 3:], local_q)
    poses[1, bodies.index(NODES.links[3]), 0] = np.nan                     # an invalid simulated state (index MP)
    goals[1] = 7
    poses32, obj32 = poses.astype(np.float32), obj.astype(np.float32)
    expected = _expected(way, targets, dense, sdf, run_ids, poses32.astype(np.float64), bodies,
                         obj32.astype(np.float64), goals, spacing)
    tracker = SimpleNamespace(
        episode_goal_index=torch.as_tensor(goals, device=device),
        _robot=SimpleNamespace(data=SimpleNamespace(body_link_pose_w=SimpleNamespace(
            torch=torch.as_tensor(poses32, device=device)))),
        _asset=SimpleNamespace(data=SimpleNamespace(root_link_pose_w=SimpleNamespace(
            torch=torch.as_tensor(obj32, device=device)))),
        **_buffers(n, device))
    way.reset(None, n)                                                   # the episodes' noise
    return way, tracker, expected, (robot, targets, dense, run_ids, rng)


def _multiply(a, b):
    """Quaternion product a b, xyzw, float64."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


OUTPUTS = (("way", "target_node_way_m"), ("angle", "target_node_angle_rad"), ("way_max", "target_node_way_max_m"),
           ("angle_max", "target_node_angle_max_rad"), ("chain", "target_chain_value_m"),
           ("xc", "target_node_excess_max_m"))


def _chain_outputs(way, count):
    """The node kernel's chain buffers of ``count`` environments as float64 / int arrays shaped like _expected's."""
    b = way.rope.buffers
    return {"points": b["points"].cpu().double().numpy().reshape(count, 5, 5, 3),
            "reference": b["reference"].cpu().double().numpy().reshape(count, 5, 5, 3),
            "object": b["object"].cpu().numpy().reshape(count, 5),
            "straight": b["straight"].cpu().double().numpy().reshape(count, 5, 5),
            "charged": b["charged"].cpu().double().numpy().reshape(count, 5, 5),
            "ok": b["ok"].cpu().numpy().astype(bool), "nodes": b["nodes"].cpu().double().numpy(),
            "row": b["row"].cpu().numpy()}


@pytest.mark.parametrize("spacing", (0.006, 0.003))
@pytest.mark.parametrize("device", _devices())
def test_the_node_kernel_matches_an_independent_numpy_reference(tmp_path, device, spacing):
    """The gate maxima over the five distal pads; the lookup reads the table's own cell size (the 6 mm default table and
    the 3 mm solves' grid); the chains' inputs (points, references, object rows, S_f,
    the charged C_f, validity) against the float64 reference, the invalid index MP of environment 1 and the episodes
    without a target included; the chain values D_f and Xc of the rope value against its float64 reference on those
    chains."""
    way, tracker, expected, _ = _setup(tmp_path, device, spacing=spacing)
    assert way.spacing == pytest.approx(spacing, rel=1e-7)
    assert way.node_pad.tolist() == [-1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4]      # thumb .. pinky DP
    way(tracker)
    n = len(tracker.episode_goal_index)
    got = {name: getattr(tracker, attribute).cpu().double().numpy() for name, attribute in OUTPUTS}
    for name, atol in (("way", 1e-5), ("angle", 5e-5), ("way_max", 1e-5), ("angle_max", 5e-5)):
        np.testing.assert_allclose(got[name], expected[name], rtol=0, atol=atol, err_msg=name)
    chains = _chain_outputs(way, n)
    np.testing.assert_array_equal(chains["ok"], expected["ok"])
    np.testing.assert_array_equal(chains["object"], expected["object"])
    for name in ("points", "reference", "straight", "charged"):
        np.testing.assert_allclose(chains[name], expected[name], rtol=0, atol=2e-6, err_msg=name)
    # The rope field's inputs: the chains' valid points in its node order, the targets' grasp rows (0 without one).
    np.testing.assert_array_equal(chains["nodes"], rope_helpers.to_nodes(chains["points"]))
    np.testing.assert_array_equal(chains["row"], expected["row"])
    assert set(expected["row"].tolist()) == {0, 1}
    # Every regime: an unknown target (all chains invalid, the reference zeros), the invalid index MP (its chain alone),
    # beads inside the objects (C > S) and outside every box (C = S), both object rows.
    goals = tracker.episode_goal_index.cpu().numpy()
    unknown = ~np.isin(goals, [7, 9])
    assert unknown.sum() >= 10 and not chains["ok"][unknown].any() and (chains["reference"][unknown] == 0.0).all()
    assert chains["ok"][1].tolist() == [True, False, True, True, True]
    charged = chains["ok"][..., None] & (expected["charged"] > expected["straight"] + 1e-4)
    assert charged.sum() > 50 and (chains["ok"][..., None] & (chains["charged"] == chains["straight"])).sum() > 50
    assert set(expected["object"][~unknown].ravel().tolist()) == {0, 1}
    # The rope value on these chains: D_f and Xc against the float64 forward and composition.
    d, xc = _rope_expected(way, expected)
    np.testing.assert_allclose(got["chain"], d, rtol=0, atol=2e-5, equal_nan=True)
    np.testing.assert_allclose(got["xc"], xc, rtol=0, atol=2e-5)
    assert (got["xc"] > 0.0).any()
    # The unknown target and the invalid chain: no value (NaN) for them alone; the invalid state's gate reads its five
    # finite pads.
    assert np.isnan(got["chain"][unknown]).all()
    assert np.isnan(got["chain"][1]).tolist() == [False, True, False, False, False]
    assert np.isfinite(got["chain"][~unknown & (np.arange(n) != 1)]).all()
    assert NODES.segments[3] != "DP" and np.isfinite(got["way_max"][1])
    known = np.isfinite(expected["way_max"])
    assert (expected["angle"][known] < math.radians(5)).any() and (expected["angle"][known] > math.radians(30)).any()
    # gate_errors (the start band's rows): the live launch's gate maxima and reference-hand height bit for bit.
    rows = torch.arange(0, n, 3, device=device)
    way_max, angle_max, height = way.gate_errors(tracker.episode_goal_index[rows],
                                                tracker._robot.data.body_link_pose_w.torch[rows],
                                                tracker._asset.data.root_link_pose_w.torch[rows],
                                                tracker._env.scene.env_origins[rows], 0.0)
    for value, live in ((way_max, tracker.target_node_way_max_m), (angle_max, tracker.target_node_angle_max_rad),
                        (height, tracker.target_reference_height_m)):
        assert torch.equal(value.nan_to_num(-1.0), live[rows].nan_to_num(-1.0))


def test_the_finger_part_weights_are_the_settled_ones():
    import math as _math

    from manipulation.tasks.kestrel.task.course.tolerances import (
        CourseToleranceBounds, PAD_FINAL_ROTATION_RAD)
    from manipulation.tasks.kestrel.task.course.ladder import ladder_layout

    # The finger part (plan C 4.3, the user 11-25): the node / shape flags on the rows with the finger part - layout T
    # from B0 (ladder B's contact row) -, off elsewhere; the pad gate from B1, the first row with the pads' bands.
    bounds = CourseToleranceBounds(final_position_m=0.02, final_rotation_rad=_math.radians(10.0))
    assert bounds.final_node_rotation_rad == PAD_FINAL_ROTATION_RAD == _math.radians(25.0)
    layout = ladder_layout("T", bounds)
    table = layout.table("cpu")
    names = [row.name for row in layout.rows]
    b0, b1 = names.index("B0"), names.index("B1")
    assert table.node.tolist() == table.shape.tolist() == [k >= b0 for k in range(layout.K)]
    assert table.pad_gate.tolist() == [k >= b1 for k in range(layout.K)]


def _at(way, robot, points, turn=None):
    """Link poses (n, bodies, 7), the object at the origin: node k's centre at points[i, k] (object frame), each link at
    its reference orientation (``turn`` (n, 14, 4) xyzw composes a rotation after it)."""
    n = len(points)
    poses = np.zeros((n, len(robot.body_names), 7))
    poses[..., 6] = 1.0
    reference = way.reference.cpu().double().numpy()[0]
    for k, link in enumerate(NODES.links):
        b = robot.body_names.index(link)
        for i in range(n):
            q = reference[k] if turn is None else _multiply(reference[k], turn[i, k])
            poses[i, b, :3] = points[i, k] - _matrix(q) @ NODES.offsets_m[k]
            poses[i, b, 3:] = q
    return poses


def _run(way, poses, goal, device):
    n = len(poses)
    obj = np.zeros((n, 7))
    obj[:, 6] = 1.0
    tracker = SimpleNamespace(
        episode_goal_index=torch.full((n,), goal, dtype=torch.int64, device=device),
        _robot=SimpleNamespace(data=SimpleNamespace(body_link_pose_w=SimpleNamespace(
            torch=torch.as_tensor(poses.astype(np.float32), device=device)))),
        _asset=SimpleNamespace(data=SimpleNamespace(root_link_pose_w=SimpleNamespace(
            torch=torch.as_tensor(obj.astype(np.float32), device=device)))),
        **_buffers(n, device))
    way(tracker)
    return tracker


def _reference_points(way):
    """(14, 3) each node's reference chain point of the first target (the rope value's reference chains)."""
    reference = way.rope.reference.cpu().double().numpy()[0]
    return np.stack([reference[CHAIN[k], POINT[k]] for k in range(14)])


def _zeroed(tmp_path, rng, run_ids):
    """The synthetic table with every cell 0 (no pad has a detour excess anywhere: W_k = S_k)."""
    tip_path, dense = _write_tables(tmp_path, run_ids, rng)
    with np.load(tip_path) as stored:
        payload = {key: stored[key] for key in stored.files}
    payload["data"] = np.zeros_like(payload["data"])
    np.savez(tip_path, **payload)
    return tip_path


def _reference_hand(rng):
    """Link poses of a hand in the object frame (link -> (position, xyzw)): every chain link (the nodes' and the thumb
    MC) 9 - 10 cm out, at a random orientation."""
    links = sorted(set(NODES.links) | {hr.chain_link(finger, "root") for finger in hr.CHAIN_FINGERS})
    hand = {}
    for link in links:
        q = rng.normal(size=4)
        hand[link] = (rng.uniform(0.09, 0.1, 3), q / np.linalg.norm(q))
    return hand


def _chains_of_hand(hand):
    """(5, 5, 3) the chain points of the link poses ``hand`` (rope_helpers.chain_points: the roots at their link
    origins, the nodes, the fingertips; the padded points their predecessor), float64 of the float32 offsets."""
    links, offsets, _, valid = rope_helpers.chain_points()
    out = np.zeros((5, 5, 3))
    for c in range(5):
        for p in range(5):
            if valid[c, p]:
                position, q = hand[links[c][p]]
                out[c, p] = position + _matrix(q) @ np.float32(offsets[c, p]).astype(np.float64)
            else:
                out[c, p] = out[c, p - 1]
    return out


def _hand_poses(robot, hands):
    """Link poses (n, bodies, 7) of the hands ``hands`` (a list of _reference_hand dicts), the object at the origin."""
    poses = np.zeros((len(hands), len(robot.body_names), 7))
    poses[..., 6] = 1.0
    for i, hand in enumerate(hands):
        for link, (position, q) in hand.items():
            b = robot.body_names.index(link)
            poses[i, b, :3], poses[i, b, 3:] = position, q
    return poses


@pytest.mark.parametrize("device", _devices())
def test_every_chain_at_its_reference_is_zero_and_a_pressed_bead_charges_its_chain(tmp_path, device):
    """Every chain link at its reference pose (outside the object: a 1 mm ball's grids; the reference chains the
    links' own points - roots, nodes, fingertips): s_k = depth_k = 0, and D = 0 and Xc = 0 where the field's excess is
    0 at the reference; a field with an excess b there gives the excess alone, D_f = sum_k kappa b at the default sum
    (the excess is absolute). Then the index PP link moved so its node lies 1 cm inside a 6 cm ball (the root, its link
    origin, moves with it): its chain alone is charged, C_f = sum_k (s_k + depth_k) > S_f = sum_k s_k with the float64
    depths; D_f >= C_f, Xc >= D_f - S_f > 0 and its chain value above the free chain's."""
    rng = np.random.default_rng(29)
    tip_path = _zeroed(tmp_path, rng, [7])
    robot, targets = _Robot(rng), _targets([7], rng)
    hand = _reference_hand(rng)
    reference = _chains_of_hand(hand)[None]
    points = torch.as_tensor(hr.CHAIN_VALID.sum(-1), dtype=torch.float32, device=device)     # valid points per chain
    for bias in (0.0, 0.004):
        (tmp_path / f"bias{bias}").mkdir()
        way, _ = _term(tmp_path / f"bias{bias}", tip_path, targets, _own(targets), robot, device,
                       np.random.default_rng(30), reference=reference, radius=0.001, bias=bias)
        at_place = _run(way, _hand_poses(robot, [hand]), 7, device)
        # At its reference to float32 rounding of the link pose (|x - x_ref| ~ 1e-7 m): no charge, C = S bit for bit.
        assert float(way.rope.buffers["straight"].max()) < 1e-6
        assert torch.equal(way.rope.buffers["charged"], way.rope.buffers["straight"])
        torch.testing.assert_close(at_place.target_chain_value_m[0], bias * points, rtol=1e-4, atol=2e-6)
        if bias == 0.0:
            assert float(at_place.target_chain_value_m[0].abs().max()) < 2e-6
            assert float(at_place.target_node_excess_max_m[0]) < 2e-6
        else:
            assert float(at_place.target_node_excess_max_m[0]) == pytest.approx(5 * bias, abs=2e-6)
    # A 6 cm ball (radius 3 cm) centred near the origin: the index PP node 1 cm inside its surface.
    (tmp_path / "pressed").mkdir()
    way, dense = _term(tmp_path / "pressed", tip_path, targets, _own(targets), robot, device,
                       np.random.default_rng(31), reference=reference, radius=0.03)
    k = NODES.names.index("index_PP")
    obj = int(way.rope.object_slot[int(way.rope.target_object[0])])     # the SDF file's row (its object ids 0, 1)
    assert way.rope.object_count == 1
    centre = dense[obj][0] + SDF_SPACING * np.asarray(np.unravel_index(dense[obj][1].argmin(), dense[obj][1].shape))
    position, q = hand[NODES.links[k]]
    pressed = dict(hand)
    pressed[NODES.links[k]] = (centre + np.array([0.02, 0.0, 0.0]) - _matrix(q) @ NODES.offsets_m[k], q)
    tracker = _run(way, _hand_poses(robot, [hand, pressed]), 7, device)
    straight = way.rope.buffers["straight"].cpu().double().numpy().reshape(2, 5, 5).sum(-1)    # per chain sums
    charged = way.rope.buffers["charged"].cpu().double().numpy().reshape(2, 5, 5).sum(-1)
    value = tracker.target_chain_value_m.cpu().double().numpy()
    chain = CHAIN[k]
    moved = _chains_of_hand(pressed)[chain]
    _, _, radii, valid = rope_helpers.chain_points()
    s = np.linalg.norm(moved - reference[0, chain], axis=-1)[valid[chain]]
    depth = np.array([_depth_reference(dense, obj, moved[p], float(np.float32(radii[chain, p])))
                      for p in np.flatnonzero(valid[chain])])
    assert depth[1] > 0.01 and (s[2:] < 1e-6).all()                     # the PP node pressed in, MP / DP / TIP still
    assert charged[1, chain] == pytest.approx(float((s + depth).sum()), abs=2e-5)
    assert straight[1, chain] == pytest.approx(float(s.sum()), abs=2e-6)
    others = [c for c in range(5) if c != chain]
    assert (charged[1, others] == straight[1, others]).all() and straight[1, others].max() < 1e-6
    a = 1.0                                                              # the default sum over the points
    assert way.rope.normalisation == "sum" and value[1, chain] >= a * charged[1, chain] * (1.0 - 1e-6)
    xc = float(tracker.target_node_excess_max_m[1])
    assert xc >= value[1, chain] - a * straight[1, chain] - 1e-7 > 0.0
    assert value[1, chain] > value[0, chain]


@pytest.mark.parametrize("device", _devices())
def test_the_node_angles_ignore_the_positions(tmp_path, device):
    """The node angles theta_k (the best-so-far pad angle quantities' input) depend on the orientations only: the same
    link orientations at other positions (other W, other chains) give the same angles, bit for bit."""
    rng = np.random.default_rng(31)
    tip_path, _ = _write_tables(tmp_path, [7], rng)
    robot = _Robot(rng)
    targets = _targets([7], rng)
    way, _ = _term(tmp_path, tip_path, targets, _own(targets), robot, device, rng)
    n = 64
    g = np.random.default_rng(5)
    turn = g.normal(size=(n, 14, 4)) * np.array([0.3, 0.3, 0.3, 1.0])
    turn[..., 3] = np.abs(turn[..., 3]) + 1.0
    turn /= np.linalg.norm(turn, axis=-1, keepdims=True)
    base = _reference_points(way)[None]
    near = _run(way, _at(way, robot, base + g.normal(0.0, 0.01, (n, 14, 3)), turn), 7, device)
    far = _run(way, _at(way, robot, base + g.normal(0.0, 0.1, (n, 14, 3)), turn), 7, device)
    w_near, w_far = (t.target_node_way_m.cpu().double().numpy() for t in (near, far))
    assert (np.abs(w_near - w_far) > 1e-4).mean() > 0.9
    assert torch.equal(near.target_node_angle_rad, far.target_node_angle_rad)
    assert torch.equal(near.target_node_angle_max_rad, far.target_node_angle_max_rad)
    assert not torch.equal(near.target_chain_value_m, far.target_chain_value_m)


@pytest.mark.parametrize("device", _devices())
def test_a_reset_redraws_its_rows_noise_and_the_restore_rows_read_it(tmp_path, device):
    """The rope field's noise (hand_rope.HandRopeField.reset): a reset of some environments redraws their noise alone,
    and only their chain values move (the others' bit for bit); the values follow the float64 reference with the new
    noise; a restore's rows (HandNodeWay.rows) read their own noise and give the full batch's values."""
    way, tracker, expected, _ = _setup(tmp_path, device, n=64)
    way(tracker)
    eps, value = way.rope.eps.clone(), tracker.target_chain_value_m.clone()
    ids = torch.tensor([3, 10, 11, 40], device=device)
    way.reset(ids, 64)
    redrawn = (way.rope.eps != eps).any(1)
    chosen = torch.zeros(64, dtype=torch.bool, device=device)
    chosen[ids] = True
    assert torch.equal(redrawn, chosen)
    way(tracker)
    after = tracker.target_chain_value_m
    assert torch.equal(after[~chosen].nan_to_num(-1.0), value[~chosen].nan_to_num(-1.0))
    finite = torch.isfinite(value[chosen])
    assert bool(finite.any()) and bool((after[chosen][finite] != value[chosen][finite]).all())
    d, xc = _rope_expected(way, expected)
    np.testing.assert_allclose(after.cpu().double().numpy(), d, rtol=0, atol=2e-5, equal_nan=True)
    np.testing.assert_allclose(tracker.target_node_excess_max_m.cpu().double().numpy(), xc, rtol=0, atol=2e-5)
    full = after.clone()
    tracker.target_chain_value_m.fill_(-1.0)
    way.rows(tracker, ids)
    torch.testing.assert_close(tracker.target_chain_value_m[ids], full[ids], rtol=0, atol=1e-6, equal_nan=True)
    assert bool((tracker.target_chain_value_m[~chosen] == -1.0).all())


@pytest.mark.parametrize("device", _devices())
def test_a_zero_noise_std_keeps_eps_zero_through_resets(tmp_path, device):
    """hand_rope_noise_std 0 (the Newton step-0 run): every reset leaves the field's noise exactly 0 and the chain
    values follow the float64 reference at eps = 0; a restore's rows give the full batch's values."""
    way, tracker, expected, _ = _setup(tmp_path, device, n=64, noise_std=0.0)
    ids = torch.tensor([3, 10, 11, 40], device=device)
    way.reset(ids, 64)
    assert way.rope.noise_std == 0.0 and bool((way.rope.eps == 0).all())
    way(tracker)
    d, xc = _rope_expected(way, expected)
    np.testing.assert_allclose(tracker.target_chain_value_m.cpu().double().numpy(), d, rtol=0, atol=2e-5, equal_nan=True)
    np.testing.assert_allclose(tracker.target_node_excess_max_m.cpu().double().numpy(), xc, rtol=0, atol=2e-5)
    full = tracker.target_chain_value_m.clone()
    way.rows(tracker, ids)
    torch.testing.assert_close(tracker.target_chain_value_m[ids], full[ids], rtol=0, atol=1e-6, equal_nan=True)


@pytest.mark.parametrize("device", _devices())
def test_a_zero_detour_weight_leaves_the_straight_distances_and_loads_no_field(tmp_path, device, monkeypatch):
    """hand_rope_detour_weight 0: the field is never loaded, the chain values are the float64 sums of the straight distances
    and the depth charge - at a tick, after a reset and for a restore's rows - and every other output of the term keeps
    the bits it has with the field."""
    for name in ("field", "straight"):
        (tmp_path / name).mkdir()
    with_field, reference, _, _ = _setup(tmp_path / "field", device, n=64, noise_std=0.0)
    with_field(reference)

    def refuse(*args, **kwargs):
        raise AssertionError("the detour field was loaded")

    monkeypatch.setattr(torch.jit, "load", refuse)
    way, tracker, expected, _ = _setup(tmp_path / "straight", device, n=64, noise_std=0.0, detour_weight=0.0)
    way(tracker)
    value = tracker.target_chain_value_m.clone()
    straight = np.where(expected["ok"], rope_helpers.aggregate(expected["charged"], hr.CHAIN_VALID), np.nan)
    np.testing.assert_allclose(value.cpu().double().numpy(), straight, rtol=0, atol=2e-6, equal_nan=True)
    chains = torch.isfinite(value)
    assert bool(chains.any()) and bool((reference.target_chain_value_m[chains] > value[chains] + 1e-3).any())
    for name in ("target_node_way_m", "target_node_angle_rad", "target_node_way_max_m", "target_node_angle_max_rad",
                 "target_approach_angle_rad", "target_reference_height_m"):
        assert torch.equal(getattr(tracker, name).nan_to_num(-1.0), getattr(reference, name).nan_to_num(-1.0)), name
    ids = torch.tensor([3, 10, 11, 40], device=device)
    way.reset(ids, 64)
    tracker._endpoint_sample = False
    way(tracker)
    assert torch.equal(tracker.target_chain_value_m.nan_to_num(-1.0), value.nan_to_num(-1.0))
    tracker.target_chain_value_m.fill_(-1.0)
    way.rows(tracker, ids)
    assert torch.equal(tracker.target_chain_value_m[ids].nan_to_num(-1.0), value[ids].nan_to_num(-1.0))


def _count_field(way):
    """Wrap the rope field's forward: the batch sizes of its calls (list, appended per call)."""
    calls, field = [], way.rope.field

    def counted(nodes, rows, eps):
        calls.append(nodes.shape[0])
        return field(nodes, rows, eps)

    way.rope.field = counted
    return calls


def _moved(tracker, generator, scale=0.01):
    """The tracker's link poses moved by N(0, scale) [m] (a physics substep)."""
    poses = tracker._robot.data.body_link_pose_w.torch
    noise = torch.as_tensor(generator.normal(0.0, scale, tuple(poses.shape[:2]) + (3,)), dtype=poses.dtype,
                            device=poses.device)
    poses[..., :3] += noise


@pytest.mark.parametrize("device", _devices())
def test_the_substep_ticks_hold_the_endpoints_excess_and_recompute_the_rest(tmp_path, device):
    """The field's forward at the control step's last substep only (the user 12-20): a substep tick
    (tracker._endpoint_sample False) after moved links runs no forward, holds the endpoint's e bit for bit and
    composes its own s_k, depth_k and w_k with it - its D_f is the fresh value at the moved links with e replaced by
    the held one (sum: kappa x the per-chain e difference); the next endpoint tick is the float64 reference of the
    moved links."""
    way, tracker, expected, _ = _setup(tmp_path, device, n=64)
    calls = _count_field(way)
    way(tracker)
    held = way.rope.excess.clone()
    straight = way.rope.buffers["straight"].clone()
    assert calls == [64]
    _moved(tracker, np.random.default_rng(8))
    tracker._endpoint_sample = False
    way(tracker)
    assert calls == [64] and torch.equal(way.rope.excess, held)
    assert bool((way.rope.buffers["straight"] != straight).any())
    substep = tracker.target_chain_value_m.clone()
    tracker._endpoint_sample = True
    way(tracker)
    assert calls == [64, 64]
    fresh = tracker.target_chain_value_m
    index = way.rope.node_index.long()
    change = (held - way.rope.excess)[:, index.clamp(min=0)] * (index >= 0)       # (n, 5, 5) e_held - e_fresh
    assert way.rope.normalisation == "sum" and float(change.abs().max()) > 1e-4
    torch.testing.assert_close(substep, fresh + way.rope.detour_weight * change.sum(-1), rtol=0, atol=2e-5,
                               equal_nan=True)


@pytest.mark.parametrize("device", _devices())
def test_the_refresh_reuses_the_excess_and_a_reset_or_restore_recomputes_its_rows(tmp_path, device):
    """The observation refresh after the endpoint tick (nothing moved): no forward, the values bit for bit. A reset's
    rows (new poses, a new noise draw) are pending: the next refresh runs one forward over them alone (padded to
    row_bucket's 16), they get the full recompute's values and the other rows keep theirs bit for bit; the refresh
    after it runs none. A restore's rows (HandNodeWay.rows, 3 rows padded to 16) get the full batch's values and their
    held e."""
    way, tracker, _, _ = _setup(tmp_path, device, n=64)
    calls = _count_field(way)
    way(tracker)
    value = tracker.target_chain_value_m.clone()
    tracker._endpoint_sample = False
    way(tracker)
    assert calls == [64] and torch.equal(tracker.target_chain_value_m.nan_to_num(-1.0), value.nan_to_num(-1.0))
    ids = torch.tensor([3, 10, 11, 40], device=device)
    chosen = torch.zeros(64, dtype=torch.bool, device=device)
    chosen[ids] = True
    poses = tracker._robot.data.body_link_pose_w.torch
    before = poses.clone()
    _moved(tracker, np.random.default_rng(9), scale=0.02)
    poses[~chosen] = before[~chosen]                                     # only the reset rows move
    way.reset(ids, 64)
    way(tracker)
    assert calls == [64, hr.ROW_BUCKET_MIN]
    after = tracker.target_chain_value_m.clone()
    assert torch.equal(after[~chosen].nan_to_num(-1.0), value[~chosen].nan_to_num(-1.0))
    finite = torch.isfinite(after[chosen])
    assert bool(finite.any()) and bool((after[chosen][finite] != value[chosen][finite]).all())
    way(tracker)
    assert len(calls) == 2
    tracker._endpoint_sample = True
    way(tracker)
    torch.testing.assert_close(after, tracker.target_chain_value_m, rtol=0, atol=1e-6, equal_nan=True)
    full, excess = tracker.target_chain_value_m.clone(), way.rope.excess.clone()
    rows = torch.tensor([2, 5, 40], device=device)
    way.rope.excess[rows] = 0.0
    tracker.target_chain_value_m.fill_(-1.0)
    way.rows(tracker, rows)
    assert calls[-1] == hr.ROW_BUCKET_MIN
    torch.testing.assert_close(tracker.target_chain_value_m[rows], full[rows], rtol=0, atol=1e-6, equal_nan=True)
    torch.testing.assert_close(way.rope.excess[rows], excess[rows], rtol=0, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the recordings are CUDA graphs")
def test_the_recorded_field_gives_the_plain_forwards_bits_at_every_batch_size(tmp_path):
    """hand_rope.RecordedField: a replay on new inputs has the bits of the field's own (specialized) forward, whatever batch
    size was replayed in between, and leaves its inputs alone."""
    way, tracker, _, _ = _setup(tmp_path, "cuda:0", n=64)
    way(tracker)
    recorded, b = way.rope.field, way.rope.buffers
    generator = torch.Generator("cuda:0").manual_seed(5)
    for size in (64, 16, 32, 64, 16, 64):
        for _ in range(2):
            rows = torch.randint(64, (size,), device="cuda:0", generator=generator)
            nodes = b["nodes"][rows] + 0.01 * torch.randn(size, *b["nodes"].shape[1:], device="cuda:0", generator=generator)
            eps = torch.randn(size, way.rope.eps.shape[1], device="cuda:0", generator=generator)
            given = (nodes.clone(), b["row"][rows], eps.clone())
            with torch.no_grad():
                replayed = recorded(nodes, given[1], eps).clone()
                for _ in range(4):                  # TorchScript specializes a new batch size in its first calls
                    plain = recorded.field(*given)
            assert torch.equal(replayed, plain) and torch.equal(nodes, given[0]) and torch.equal(eps, given[2])


def test_the_row_buckets_are_powers_of_two_from_the_minimum():
    """row_bucket: ROW_BUCKET_MIN up to it, then the next power of two."""
    assert [hr.row_bucket(m) for m in (1, 16, 17, 32, 33, 100, 1024, 1025)] == [16, 16, 32, 32, 64, 128, 1024, 2048]


@wp.kernel
def _lookup(field: wp.array(dtype=int), local: wp.array(dtype=wp.vec3), origin: wp.array(dtype=wp.vec3),
            centre: wp.array(dtype=wp.vec3), shape: wp.array2d(dtype=int), offset: wp.array(dtype=wp.int64),
            data: wp.array2d(dtype=wp.int16), out: wp.array(dtype=float)):
    n = wp.tid()
    out[n] = way_excess(field[n], local[n], origin, centre, shape, offset, 0.006, 1.0e-4, data)


@pytest.mark.parametrize("device", _devices())
def test_the_grids_read_alike_wherever_their_cells_lie_in_the_rows(device):
    """Three grids of 0.7 M cells in rows of 2^20: the second and the third lie across the ends of a row."""
    rng = np.random.default_rng(11)
    shape, spacing, unit = np.array([91, 88, 90]), 0.006, 1.0e-4
    size = int(shape.prod())
    cells = rng.integers(0, 3000, size=(3, size)).astype(np.int16)
    assert [size * k // WAY_BLOCK for k in (1, 2, 3)] == [0, 1, 2]
    data = np.zeros((3, WAY_BLOCK), dtype=np.int16)
    data.reshape(-1)[:3 * size] = cells.ravel()
    origin = np.float32(rng.uniform(-0.3, -0.25, (3, 3)))
    centre = np.float32(origin + 0.5 * (shape - 1) * spacing)
    # Points on both sides of the row end inside the second grid, and anywhere in and around the grids.
    end = np.stack(np.unravel_index(np.arange(WAY_BLOCK - size - 300, WAY_BLOCK - size + 300), shape), -1)
    field = np.concatenate((np.ones(len(end), dtype=np.int32), np.repeat(np.arange(3, dtype=np.int32), 200)))
    local = np.concatenate((origin[1] + (end + rng.uniform(0.0, 0.9, end.shape)) * spacing,
                            np.repeat(origin, 200, 0) + rng.uniform(-0.1, 1.1, (600, 3)) * (shape - 1) * spacing))
    out = wp.zeros(len(field), dtype=float, device=device)
    wp.launch(_lookup, dim=len(field), device=device, outputs=[out], inputs=[
        wp.array(field, dtype=int, device=device), wp.array(np.float32(local), dtype=wp.vec3, device=device),
        wp.array(origin, dtype=wp.vec3, device=device), wp.array(centre, dtype=wp.vec3, device=device),
        wp.array(np.tile(shape, (3, 1)), dtype=int, device=device),
        wp.array(size * np.arange(3), dtype=wp.int64, device=device), wp.array(data, dtype=wp.int16, device=device)])
    grids = cells.reshape(3, *shape).astype(np.float64)
    expected = [_numpy_excess(origin[f].astype(np.float64), grids[f], centre[f].astype(np.float64), spacing, unit,
                              np.float32(x).astype(np.float64)) for f, x in zip(field, local)]
    np.testing.assert_allclose(out.numpy(), expected, atol=2.0e-5)


@pytest.mark.parametrize("device", _devices())
def test_cases_of_a_grasp_read_its_grids_held_once(tmp_path, device):
    """Targets that are cases of a grasp (another rest pose: the same grasp, other labels, none in the tables) read that
    grasp's grids and rope field row: the way-table field rows and the rope rows are the grasp's, every distinct grid is
    on the device once, and a case's node term is its grasp's bit for bit; a case of a grasp the tables lack, a target
    the rope field lacks or maps to another grasp, and a field of another target set are refused."""
    rng = np.random.default_rng(37)
    tip_path, _ = _write_tables(tmp_path, [7, 9], rng)
    robot = _Robot(rng)
    grasps = _targets([7, 9], rng)
    (tmp_path / "alone").mkdir()
    alone, _ = _term(tmp_path / "alone", tip_path, grasps, _own(grasps), robot, device,
                     np.random.default_rng(1))
    cases = [SimpleNamespace(**{**vars(grasp), "target_id": label}) for grasp, label in ((grasps[0], 2001),
                                                                                         (grasps[1], 2002),
                                                                                         (grasps[0], 2003))]
    ids = {**_own(grasps), 2001: 7, 2002: 9, 2003: 7}
    way, _ = _term(tmp_path, tip_path, grasps + cases, ids, robot, device, np.random.default_rng(1))
    assert way.targets.tolist() == [7, 9, 2001, 2002, 2003] and way.rope_grasps == [7, 9, 7, 9, 7]
    assert way.cells == alone.cells and len(way.origin) == len(alone.origin) == 2 * 5
    field = way.field.cpu().numpy()
    assert (field[2] == field[0]).all() and (field[4] == field[0]).all() and (field[3] == field[1]).all()
    reference = way.rope.reference
    assert torch.equal(reference[2], reference[0]) and torch.equal(reference[3], reference[1])
    assert way.rope.target_row.tolist() == [0, 1, 0, 1, 0]
    poses = _at(way, robot, _reference_points(way)[None] + np.random.default_rng(3).normal(0.0, 0.03, (16, 14, 3)))
    for case, grasp in ((2001, 7), (2002, 9), (2003, 7)):
        a, b = _run(way, poses, case, device), _run(way, poses, grasp, device)
        for _, attribute in OUTPUTS:
            assert torch.equal(getattr(a, attribute), getattr(b, attribute))
    with pytest.raises(ValueError, match="no way grid"):
        _term(tmp_path, tip_path, grasps + cases[:1], {**_own(grasps), 2001: 11}, robot, "cpu",
              np.random.default_rng(1))
    run = grasps + cases[:1]
    short = rope_helpers.write_field(tmp_path / "short", _own(grasps), np.random.default_rng(2))
    with pytest.raises(ValueError, match="has no rows for 1 targets"):
        _way(tip_path, run, {**_own(grasps), 2001: 7}, robot, "cpu", short, tmp_path / "sdf.npz")
    other = rope_helpers.write_field(tmp_path / "other", {**_own(grasps), 2001: 9}, np.random.default_rng(2))
    with pytest.raises(ValueError, match="maps 1 targets of the run to another grasp"):
        _way(tip_path, run, {**_own(grasps), 2001: 7}, robot, "cpu", other, tmp_path / "sdf.npz")
    foreign = rope_helpers.write_field(tmp_path / "foreign", _own(grasps), np.random.default_rng(2),
                                       scene_digest="4" * 64)
    with pytest.raises(ValueError, match="was exported for the target set"):
        _way(tip_path, grasps, _own(grasps), robot, "cpu", foreign, tmp_path / "sdf.npz")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the tick's launches run on CUDA")
def test_the_tick_call_has_no_host_synchronisation(tmp_path):
    """The tick's node term at a small N through the task state's refresh (task_state._refresh_hand_nodes: the node
    kernel, the rope field's forward and composition), a reset's noise draw, a substep tick's forward over the pending
    rows and a restore's (padded) rows, with CUDA's sync debug mode at "error"; the first calls (buffers bound, launches
    packed) before it."""
    from manipulation.tasks.kestrel.task.state.task_state import KestrelTaskState

    way, tracker, _, _ = _setup(tmp_path, "cuda", n=64)
    tracker._node_term = lambda: way
    refresh = KestrelTaskState._refresh_hand_nodes
    ids = torch.tensor([2, 5, 40], device="cuda")
    refresh(tracker)
    refresh(tracker, ids)
    first = tracker.target_chain_value_m.clone()
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        for _ in range(3):
            refresh(tracker)
        tracker._endpoint_sample = False
        way.reset(ids, 64)
        refresh(tracker)
        refresh(tracker)
        refresh(tracker, ids)
        tracker._endpoint_sample = True
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    keep = torch.ones(64, dtype=torch.bool, device="cuda")
    keep[ids] = False
    assert torch.equal(tracker.target_chain_value_m[keep].nan_to_num(-1.0), first[keep].nan_to_num(-1.0))


def test_a_term_that_cannot_be_built_is_recorded_until_the_setup_raises_it(monkeypatch):
    """The node term's first use is the environment's construction (the observation manager's probe, the first
    reset): a failure to build it (here a missing grasp) is recorded there and the node buffers hold NaN; the runner's
    hand_node_way (build_stage_runtime, inside the setup agreement) raises it, at every call; a term that builds is built
    once."""
    from manipulation.tasks.kestrel.task.state.task_state import KestrelTaskState

    monkeypatch.undo()                     # the real _node_term / hand_node_way, not conftest's neutral term
    tracker = KestrelTaskState.__new__(KestrelTaskState)
    tracker.__dict__.update(_buffers(3, "cpu"))
    tracker.hand_nodes, tracker._hand_node_failure = None, None
    calls = []

    def fails():
        calls.append(1)
        raise ValueError("The rope value file r.npz has no chains for 1 grasps of the run: [7].")

    tracker._build_hand_node_way = fails
    KestrelTaskState._refresh_hand_nodes(tracker)
    for name in ("target_node_way_max_m", "target_chain_value_m", "target_node_excess_max_m",
                 "target_approach_angle_rad", "target_reference_height_m"):
        assert bool(getattr(tracker, name).isnan().all()), name
    for _ in range(2):
        with pytest.raises(ValueError, match="has no chains for 1 grasps"):
            KestrelTaskState.hand_node_way(tracker)
    assert len(calls) == 1
    built = KestrelTaskState.__new__(KestrelTaskState)
    built.hand_nodes, built._hand_node_failure = None, None
    built._build_hand_node_way = lambda: calls.append(2) or "term"
    assert KestrelTaskState.hand_node_way(built) == "term" == KestrelTaskState.hand_node_way(built)
    assert calls == [1, 2]


def test_a_table_rope_or_sdf_without_the_runs_rows_refuses(tmp_path):
    rng = np.random.default_rng(8)
    tip_path, _ = _write_tables(tmp_path, [7], rng)
    robot = _Robot(rng)
    targets = _targets([7, 9], rng)
    with pytest.raises(ValueError, match="no way grid"):
        _term(tmp_path, tip_path, targets, _own(targets), robot, "cpu", rng)
    with np.load(tip_path) as stored:
        payload = {key: stored[key] for key in stored.files}
    payload["focal_dp"] = payload["focal_dp"] + np.float32(1e-3)
    np.savez(tmp_path / "moved.npz", **payload)
    with pytest.raises(ValueError, match="offset"):
        targets = _targets([7], rng)
        _term(tmp_path, tmp_path / "moved.npz", targets, _own(targets), robot, "cpu", rng)
    # The signed-distance file: an object it lacks (the field's grasp on pack object 2), a crop below the largest chain
    # point radius.
    targets = _targets([7], rng)
    third = rope_helpers.write_field(tmp_path / "third", _own(targets), rng, objects=3, ob=[2])
    _write_sdf(tmp_path / "two.npz", 2, rng)
    with pytest.raises(ValueError, match="no grid for the objects"):
        _way(tip_path, targets, _own(targets), robot, "cpu", third, tmp_path / "two.npz")
    with np.load(tmp_path / "two.npz") as stored:
        payload = {key: stored[key] for key in stored.files}
    payload["clearance_m"] = np.float64(0.005)
    np.savez(tmp_path / "tight.npz", **payload)
    field = rope_helpers.write_field(tmp_path / "field2", _own(targets), rng, objects=2)
    with pytest.raises(ValueError, match="below the largest chain point radius"):
        _way(tip_path, targets, _own(targets), robot, "cpu", field, tmp_path / "tight.npz")


# -- the gate in the task state ----------------------------------------------------------------------------------------
def test_the_node_file_is_the_agreed_14_nodes_without_the_thumb_metacarpal():
    assert NODES.names == ("thumb_PP", "thumb_DP", "index_PP", "index_MP", "index_DP", "middle_PP", "middle_MP",
                           "middle_DP", "ring_PP", "ring_MP", "ring_DP", "pinky_PP", "pinky_MP", "pinky_DP")
    assert all(link == f"right_{f}_{s}" for link, f, s in zip(NODES.links, NODES.fingers, NODES.segments))


def test_the_node_gate_of_every_band_matches_a_numpy_reference():
    """_target_metrics' eligibilities (torch tail; the fused tail equals it bit for bit, test_target_metrics_kernel.py):
    every band's hand condition is the worst gate node within that band's NODE limits (11-24; the palm's own limits
    bound the palm only) - the episode band at every row (11-23; until then from the first hand tick 8.2; until 12-02
    the lift rows took C0's preparation band) and the final band."""
    from manipulation.tasks.kestrel.task.course.tolerances import (
        DEFAULT_COURSE_TOLERANCE_BOUNDS)
    from tests.kestrel.task.test_target_metrics_kernel import _apply, _inputs, _tracker

    n = 4099
    t = _tracker(n, "cpu", False)
    x = _inputs(n, "cpu", torch.Generator().manual_seed(11))
    _apply(t, x)
    _, _, eligible = t._target_metrics()
    f32 = lambda value: float(np.float32(value))  # noqa: E731
    way, angle = x["node_way"].double().numpy(), x["node_angle"].double().numpy()
    position, rotation = t.target_position_error_m.double().numpy(), t.target_rotation_error_rad.double().numpy()
    poses = np.concatenate((x["object_pose"].numpy(), x["body_pose"][:, 2].numpy()), 1)
    norms = np.stack((np.linalg.norm(x["object_pose"][:, 3:].double().numpy(), axis=1),
                      np.linalg.norm(x["body_pose"][:, 2, 3:].double().numpy(), axis=1)), 1)
    live = (np.isfinite(poses).all(1) & np.isfinite(x["joints"][:, 6:].numpy()).all(1)
            & (np.abs(np.float32(norms) - 1.0) <= np.float32(0.001)).all(1))
    finite = live & np.isfinite(position) & np.isfinite(rotation) & np.isfinite(t.target_hand_abs_error_rad.numpy()).all(1)

    def band(p, r, node_p, node_r):
        return (position <= p) & (rotation <= r) & (way <= node_p) & (angle <= node_r)

    bounds = DEFAULT_COURSE_TOLERANCE_BOUNDS
    final = finite & band(f32(bounds.final_position_m), f32(bounds.final_rotation_rad), f32(bounds.final_node_position_m),
                          f32(bounds.final_node_rotation_rad))
    reference = finite & x["reference_valid"].numpy()
    episode_position, episode_rotation = x["episode_position"].double().numpy(), x["episode_rotation"].double().numpy()
    node_position, node_rotation = (x["episode_node_position"].double().numpy(),
                                    x["episode_node_rotation"].double().numpy())
    palm_gate, pad_gate = x["palm_gate"].numpy(), x["pad_gate"].numpy()
    with np.errstate(invalid="ignore"):
        palm = (position <= episode_position) & (rotation <= episode_rotation)
        pads = (way <= node_position) & (angle <= node_rotation)
        expected = reference & (~palm_gate | palm) & (~pad_gate | pads)
    np.testing.assert_array_equal(t.final_pose_eligible.numpy(), final)
    assert final.any() and not final.all()
    np.testing.assert_array_equal(eligible.numpy(), expected)
    # The pad condition decides where the row gates the pads (plan C): a pad outside its limits fails a palm inside
    # them; a row without the pad gate passes it; a pad inside its limits but beyond the palm's position limit passes.
    palm_inside = reference & (~palm_gate | palm)
    outside = palm_inside & pad_gate & ~pads
    assert outside.any() and not eligible.numpy()[outside].any()
    ungated = palm_inside & ~pad_gate & ~pads
    assert ungated.any() and eligible.numpy()[ungated].all()
    beyond_palm = palm_inside & pad_gate & pads & (way > episode_position)
    assert beyond_palm.any() and eligible.numpy()[beyond_palm].all()

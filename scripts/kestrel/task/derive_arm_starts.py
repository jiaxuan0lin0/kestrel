"""Build the FR3 arm start table of a target set (manipulation/tasks/kestrel/core/mdp/arm_starts.py).

    python scripts/kestrel/task/derive_arm_starts.py \
        --device cuda:0 [--shard 0 --shards 5] [--candidates <dir>] [--generate-only]

Per target one derived-cache component (derived_cache/arm_start_table/<key> in the data directory: the key from the target's content,
its object's settled poses and the generation controls); missing components are generated on the GPU, a batch of
targets at once, then the assembled table is written next to the target set's other derived inputs
(derived/arm_starts.npz and its header). ``--shard i --shards n`` generates every n-th missing target only and
``--generate-only`` skips the assembly (parallel, resumable runs: an interrupted run keeps the finished components);
``--targets`` restricts generation and assembly to a subset of the targets (a subset table for a dry run).

The composite rule (user 11-26). The composite - the object plus the hand at the target's reference palm pose (object
frame) at a level times the grasp hand (arm_starts.START_LEVELS) - is one rigid body. Its orientations:

- KIND_SELF_STABLE: the target's rest pose and the bank poses of its rest mode (target_orientations, in_mode);
- KIND_HAND_SUPPORTED: from each of those, tilts in TILT_STEP_DEG steps toward each other rest mode of the object's
  bank (about the horizontal axis that turns that mode's up axis toward world up, so the object rolls over its support
  edge or vertex on that side; ``tilt_feature``), up to TILT_CAP_DEG and short of the mode itself. A tilt is kept when
  the object alone would not stay (its centre of mass outside the support polygon of its hull points within
  STABLE_SUPPORT_M of the lowest) and when no earlier orientation of the row has its up axis (object frame) within
  TILT_DUPLICATE_DEG - orientations with one up axis differ by a yaw about world z, which the cells' yaw bins cover.
  Tilts beyond the cap duplicate the neighbouring mode's own tilts; ``--beyond-cap`` writes them instead (a separate
  table outside the target set, not committed).

Per (orientation, level) the composite is lowered until its lowest collider point is on the table top: the object
rests there when it is the lower body (lift 0), otherwise the hand sits COMPOSITE_HAND_GAP_M above the top and holds it
(lift > 0; v8: held-up pairs only at levels >= arm_starts.SUSPENDED_START_MIN_LEVEL, the open hands below keep
their on-table pairs only); ``touching`` labels the bodies within COMPOSITE_TOUCH_M of the lowest point. Geometric
checks: the level's hand-object penetration (coal's signed distance over every hand collider block, as the scene
collides them, and object piece, EPA depth where the convex colliders overlap) within HAND_OBJECT_PENETRATION_M; the
rigid tool (adapter pieces, link7) clear of the object; per
cell the reset's IK at the composite's palm pose (arm_starts.centre_palm_targets with the start offset spawn clearance
+ lift in float32, grasp_seeds, solve(home); its clearance: the adapter and links 1..7 against the box table, the
floor beside it, self collision), at the cell centre's solution links 4..7 and the bracket at most PLANE_TOLERANCE_M
below the top's plane everywhere (the box clearance lets them dip below it past an edge; user 11-26) and links 1..6 clear
of the object
(GJK); the object's hull inside the table over the cell's jitter range (footprint_inside). Hover cells: every stable
orientation's on-table cells. No lift requirement, no physics; the physics filter's and the posture rule's reject lists
are folded in afterwards (fold_arm_start_rejects.py).

``--candidates <dir>`` writes per batch the near candidates for the physics filter and the posture labels per near cell
at the cell centre's solution (POSTURE_LABELS; the gallery chooses the thresholds, nothing is filtered on them here).
No simulator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from manipulation.controllers.fr3_kinematics import (COLLISION_HULLS_PATH, OUTSIDE_TABLE_FLOOR_M,  # noqa: E402
                                                     SELF_COLLISION_MARGIN_M, IKSettings, convex_pair_distances,
                                                     self_collision_shapes, table_polytopes)
from manipulation.robots.fr3_h22_cfg import FR3_BASE_POSITION_M  # noqa: E402
from manipulation.robots import H22_JOINT_NAMES  # noqa: E402
from manipulation.robots import fr3_h22_geometry as geometry  # noqa: E402
from manipulation.tasks.kestrel.core.artifacts import content_digest  # noqa: E402
from manipulation.tasks.kestrel.core.data_root import DERIVED_CACHE  # noqa: E402
from manipulation.tasks.kestrel.core.mdp import arm_starts as starts  # noqa: E402
from manipulation.tasks.kestrel.core.scene.object_density import target_set_mass_contract  # noqa: E402
from manipulation.tasks.kestrel.core.mdp.arm_start_posture import (ARM_OBJECT_LINKS, PLANE_LINKS,  # noqa: E402
                                                                    PLANE_TOLERANCE_M)
from manipulation.tasks.kestrel.core.mdp.arm_reset import (ARM_IK_SEED_BASES,  # noqa: E402
                                                            ARM_IK_SPREAD_SEED, ARM_IK_SPREAD_SEEDS)
from manipulation.tasks.kestrel.core.mdp.wrap_starts import REST_POSE_INDEX  # noqa: E402
from manipulation.tasks.kestrel.core.targets.rest_rule import REST_MODE_TOLERANCE_DEG, up_axes  # noqa: E402
from manipulation.tasks.kestrel.core.scene.scene_cfg import (ARM_TABLE_X_BOUNDS_M,  # noqa: E402
                                                              ARM_TABLE_Y_BOUNDS_M)
from manipulation.tasks.kestrel.core.targets.defaults import KESTREL_TARGET_SET  # noqa: E402
from manipulation.tasks.kestrel.core.targets.derived_inputs import (DerivedCache,  # noqa: E402
                                                                     input_digest,
                                                                     write_assembled_header)
from manipulation.tasks.kestrel.core.targets.target_set import load as load_target_set  # noqa: E402

CACHE_ROOT = DERIVED_CACHE
OUTPUT_NAME = "arm_starts.npz"
ENTRYPOINT = "scripts/kestrel/task/derive_arm_starts.py"
# The hand-supported tilts (user 11-26): the step, the cap (beyond it a tilt repeats the neighbouring mode's own), the
# up-axis distance under which two orientations of a row are one (half the step), and the support set's height band of
# the static check.
TILT_STEP_DEG = 10.0
TILT_CAP_DEG = 90.0
TILT_DUPLICATE_DEG = 5.0
STABLE_SUPPORT_M = 1.0e-3
# The support-feature tilts (support edges / vertices no mode's roll pivots on): the least angle between two roll
# directions of one stable pose (a round rim has many short edges).
FEATURE_DIRECTION_MIN_DEG = 15.0
# The plane rule (links PLANE_LINKS and the bracket at most PLANE_TOLERANCE_M below the top's plane) and the arm-object
# rule (links ARM_OBJECT_LINKS clear of the object) at the cell centre's solution: core/mdp/arm_start_posture.py, which
# the reset checks on the joints it writes. The lowest point is a posture label, so a stricter rule folds in later.
# The posture labels of a near cell at the cell centre's solution (degrees, metres, radians; float16 in the files).
POSTURE_LABELS = (
    "wrist_down_deg",        # the approach axis (palm +z, wrist -> fingers) vs world down: 0 from above, 180 below
    "reach_phi_deg",         # the approach's horizontal part vs the outward radial base -> palm (0 away, 180 back)
    "approach_xy",           # |a_xy| of the unit approach axis (reach_phi is meaningless near 0)
    "q1_azimuth_deg",        # |q1 - the palm's azimuth from the base|, wrapped
    "ready_distance_rad",    # |q[2..7] - the FR3 ready posture[2..7]| (joint 1 aligned to the azimuth)
    "j5_dev_rad", "j6_dev_rad", "j7_dev_rad",                    # q - the ready posture
    "j5_margin_rad", "j6_margin_rad", "j7_margin_rad",           # distance to the nearer limit
    "elbow_swivel_deg",      # link4 about the shoulder-wrist line from the vertical plane (0 elbow up, +-180 down)
    "elbow_plane_m",         # link4's signed distance from the vertical plane through the base and the wrist
    "wrist_behind_deg",      # object centre -> wrist (flange) vs object centre -> base, horizontal: 180 = behind
    "wrist_behind_m",        # |wrist_xy| - |object_xy| from the base (positive: beyond the object)
    "elbow_behind_deg", "elbow_behind_m",                        # the same for link4
    "lowest_plane_link_m",   # the lowest point of links 4..7 and the bracket above the top (>= -PLANE_TOLERANCE_M)
    "j7_origin_above_palm_m",   # z(link7 origin: the joint-7 point at link6's 0.088 m knuckle) - z(palm)
    "j6_origin_above_palm_m",   # z(link6 origin) - z(palm)
    "link67_low_above_palm_m",  # min z of the link6 and link7 hulls - z(palm)
)
# The palm, the approach axis and the radial of the labels are the solved ones (link8 and the fixed mount).
# Below-the-top diagnostics: links 1..7 and the bracket, the lowest collider point above the top per IK solution.
BELOW_REPORT = ("link1", "link2", "link3", "link4", "link5", "link6", "link7", "bracket")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def controls(beyond_cap: bool = False) -> dict:
    """Everything a component depends on besides its target: the cell rule, the composite and tilt rule, the IK, the
    seeds, the robot, the cell."""
    rotation, translation = geometry.mount_transform()
    shapes, pairs = self_collision_shapes()
    return {
        **starts.generation_parameters(),
        "tilts": {"step_deg": TILT_STEP_DEG, "cap_deg": TILT_CAP_DEG, "beyond_cap": bool(beyond_cap),
                  "duplicate_up_axis_deg": TILT_DUPLICATE_DEG, "stable_support_m": STABLE_SUPPORT_M,
                  "toward": "every_other_rest_mode_of_the_objects_bank_greedy_up_axis_clusters_then_support_edges_"
                            "and_vertices_no_mode_rolls_over", "feature_direction_min_deg": FEATURE_DIRECTION_MIN_DEG,
                  "kept": "object_alone_not_statically_stable_and_up_axis_new_within_the_row"},
        "plane": {"links": list(PLANE_LINKS), "bracket": True, "tolerance_m": PLANE_TOLERANCE_M,
                  "rule": "every_collider_point_at_most_the_tolerance_below_the_top"},
        "arm_object_links": list(ARM_OBJECT_LINKS),
        "ik": asdict(IKSettings()),
        "seeds": {"bases": [list(b) for b in ARM_IK_SEED_BASES], "spread": ARM_IK_SPREAD_SEEDS,
                  "spread_seed": ARM_IK_SPREAD_SEED, "j7": "base_minus_palm_heading"},
        "robot": {"joint_limits_rad": [list(v) for v in geometry.FR3_JOINT_LIMITS_RAD],
                  "joint_parent_position_m": [list(v) for v in geometry.FR3_JOINT_PARENT_POSITION_M],
                  "joint_parent_rot_wxyz": [list(v) for v in geometry.FR3_JOINT_PARENT_ROT_WXYZ],
                  "child_rot_wxyz": list(geometry.FR3_CHILD_ROT_WXYZ), "flange_m": geometry.FR3_FLANGE_OFFSET_M,
                  "mount": {"name": geometry.HAND_MOUNT.name, "rotation": rotation.round(12).tolist(),
                            "translation_m": translation.round(12).tolist(), "adapter": geometry.HAND_MOUNT.adapter,
                            "adapter_sha256": (None if geometry.HAND_MOUNT.adapter is None else
                                               _sha256(geometry.PROJECT_ROOT / geometry.HAND_MOUNT.adapter))},
                  "boxes": [[name, center.round(12).tolist(), r.round(12).tolist(), size.round(12).tolist()]
                            for name, center, r, size, _ in geometry.bracket_boxes_link8()],
                  "table_colliders": [[name, frame] for name, frame, _, _ in table_polytopes()],
                  "outside_floor_m": OUTSIDE_TABLE_FLOOR_M,
                  "self_collision": {"margin_m": SELF_COLLISION_MARGIN_M, "pairs": [list(p) for p in pairs],
                                     "shapes": [name for name, _, _ in shapes],
                                     "hulls_sha256": _sha256(COLLISION_HULLS_PATH)},
                  "base_position_m": list(FR3_BASE_POSITION_M)},
        "table": {"x_bounds_m": list(ARM_TABLE_X_BOUNDS_M), "y_bounds_m": list(ARM_TABLE_Y_BOUNDS_M)},
        # The wrap table's convention: the entrypoint's digest; the rule, the IK and the robot are explicit above.
        "builder": {"entrypoint": ENTRYPOINT, "sha256": _sha256(ROOT / ENTRYPOINT)},
    }


def target_orientations(target_set, slot, bank, wrap_entries, *, every_settled_pose: bool = False,
                        in_mode: bool = True) -> dict:
    """The target's resting orientations - the wrap table's bank rows (REST_POSE_INDEX: the target's own rest pose), or
    with ``every_settled_pose`` its rest pose and all of its object's bank poses in bank order - with ``in_mode`` (the
    arm start cells) only the bank poses whose up axis lies within REST_MODE_TOLERANCE_DEG of the target's rest pose's (a
    row is one grasp on one rest mode, TargetSet schema 4: its episodes start in that mode; Codex review 11-26); without
    it every one (the grasp-height table, indexed by bank index + 1); their quaternions xyzw (float64) and rest heights
    (the origin's height above the table: -lowest hull point for a bank pose, the target's rest height for the rest
    pose), the object's spawn clearance and hull."""
    content = target_set.target_content(slot)
    obj = content["object"]
    entry = wrap_entries.get(int(content["target_id"]))
    wrapped = np.unique(entry["bank_index"]) if entry is not None else np.zeros(0, dtype=np.int64)
    poses = np.asarray(bank[obj["object_key"]], dtype=np.float64).reshape(-1, 4)
    up = up_axes(poses / np.linalg.norm(poses, axis=1, keepdims=True))
    rest_up = up_axes(np.asarray(content["rest_quaternion_xyzw"], dtype=np.float64))
    kept = (np.flatnonzero(up @ rest_up >= np.cos(np.radians(REST_MODE_TOLERANCE_DEG))) if in_mode
            else np.arange(len(poses)))
    index = (np.concatenate(([REST_POSE_INDEX], kept)) if every_settled_pose
             else wrapped[(wrapped == REST_POSE_INDEX) | np.isin(wrapped, kept)])
    object_slot = int(target_set.arrays["object_slot"][slot])
    with np.load(target_set.resolve_asset(object_slot, "geometry"), allow_pickle=False) as data:
        hull = np.asarray(data["hull_points_m"], dtype=np.float64)
        pieces = np.split(np.asarray(data["piece_points_m"], dtype=np.float64), np.cumsum(data["piece_sizes"])[:-1])
    quaternions, heights = [], []
    for k in index.tolist():
        if k == REST_POSE_INDEX:
            q = np.asarray(content["rest_quaternion_xyzw"], dtype=np.float64)
            height = float(content["rest_height_m"])
        else:
            q = np.asarray(bank[obj["object_key"]][k], dtype=np.float64)
            x, y, z, w = q / np.linalg.norm(q)
            z_row = np.array([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)])
            height = float(-(hull @ z_row).min())
        quaternions.append(q / np.linalg.norm(q))
        heights.append(height)
    return {"target_id": int(content["target_id"]), "bank_index": index.astype(np.int64),
            "wrapped": np.isin(index, wrapped), "hull": hull, "pieces": pieces,
            "quaternion": np.asarray(quaternions, dtype=np.float64).reshape(-1, 4),
            "rest_height_m": np.asarray(heights, dtype=np.float64), "spawn_clearance_m": float(obj["spawn_clearance_m"]),
            "palm_position_object_m": content["palm_position_object_m"],
            "palm_quaternion_object_xyzw": content["palm_quaternion_object_xyzw"], "content": content}


def _rotation(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _quaternion(r: np.ndarray) -> np.ndarray:
    """xyzw of a rotation matrix, w >= 0."""
    from scipy.spatial.transform import Rotation

    q = Rotation.from_matrix(r).as_quat()
    return q if q[3] >= 0.0 else -q


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(axis / np.linalg.norm(axis) * angle).as_matrix()


def _convex(points):
    import coal
    from scipy.spatial import ConvexHull

    values = coal.StdVec_Vec3s()
    for point in points:
        values.append(point)
    triangles = coal.StdVec_Triangle()
    for simplex in ConvexHull(points).simplices:
        triangles.append(coal.Triangle(*(int(i) for i in simplex)))
    return coal.Convex(values, triangles)


def _pair_index(counts_a: np.ndarray, counts_b: np.ndarray):
    """Every (a, b) of each group: per group ``counts_a[g] x counts_b[g]`` pairs, as (group, local a, local b)."""
    sizes = counts_a * counts_b
    group = np.repeat(np.arange(len(sizes)), sizes)
    local = np.arange(sizes.sum()) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    return group, local // counts_b[group], local % counts_b[group]


def object_modes(poses_xyzw: np.ndarray) -> np.ndarray:
    """The object's rest modes as up axes (object frame): its bank poses' up axes clustered greedily in bank order
    within REST_MODE_TOLERANCE_DEG."""
    up = up_axes(poses_xyzw / np.linalg.norm(poses_xyzw, axis=1, keepdims=True))
    cos_tol = math.cos(math.radians(REST_MODE_TOLERANCE_DEG))
    modes: list[np.ndarray] = []
    for axis in up:
        if not any(axis @ m >= cos_tol for m in modes):
            modes.append(axis / np.linalg.norm(axis))
    return np.asarray(modes).reshape(-1, 3)


def _support_polygon(points_xy: np.ndarray):
    """The convex polygon (CCW vertex array) of support points, or None when they span no area."""
    from scipy.spatial import ConvexHull, QhullError

    if len(points_xy) < 3:
        return None
    try:
        hull = ConvexHull(points_xy)
    except QhullError:
        return None
    return points_xy[hull.vertices]


def statically_stable(hull_world: np.ndarray, com_world: np.ndarray) -> bool:
    """Whether the object alone stays: its centre of mass over the support polygon of its hull points within
    STABLE_SUPPORT_M of the lowest (strictly inside; an edge or a vertex support is not stable)."""
    z = hull_world[:, 2]
    polygon = _support_polygon(hull_world[z <= z.min() + STABLE_SUPPORT_M, :2])
    if polygon is None:
        return False
    edges = np.roll(polygon, -1, axis=0) - polygon
    to_point = com_world[:2] - polygon
    return bool((edges[:, 0] * to_point[:, 1] - edges[:, 1] * to_point[:, 0] > 0.0).all())


def support_feature(hull_world: np.ndarray, direction_xy: np.ndarray) -> int:
    """The source pose's support feature a tilt rolling toward ``direction_xy`` pivots on: the support polygon's edge
    (index i: vertex i to i + 1) or, after the edges, vertex (n + i) extreme along the direction; -1 without a
    polygon."""
    z = hull_world[:, 2]
    polygon = _support_polygon(hull_world[z <= z.min() + STABLE_SUPPORT_M, :2])
    if polygon is None:
        return -1
    value = polygon @ direction_xy
    top = np.flatnonzero(value >= value.max() - 1.0e-4)
    n = len(polygon)
    if len(top) == 2 and ((top[1] - top[0]) % n in (1, n - 1)):
        a, b = int(top[0]), int(top[1])
        return a if (b - a) % n == 1 else b
    return n + int(np.argmax(value))


def tilt_directions(hull_source: np.ndarray, q_source, other_modes: np.ndarray) -> list:
    """The tilt directions of a stable pose (its hull in the world frame at yaw 0): (horizontal rotation axis, the
    tilt at which the neighbouring mode is reached, the support feature pivoted on). First one per other rest mode -
    the axis that turns the mode's up axis toward world up (none for an exactly opposite mode); then one per support
    polygon edge (outward normal) and vertex (outward bisector) that no mode's roll pivots on and whose roll direction
    keeps FEATURE_DIRECTION_MIN_DEG from every direction already taken (user 11-26: a bowl or plate with only an
    opposite mode gets hand-supported tilts too), reaching no mode (capped at TILT_CAP_DEG)."""
    up_z = np.array([0.0, 0.0, 1.0])
    r_source = _rotation(q_source)
    out, taken, pivoted = [], [], set()
    for mode_up in other_modes:
        w = r_source @ mode_up
        axis = np.cross(w, up_z)
        if np.linalg.norm(axis) < 1.0e-6:
            continue
        roll = -w[:2] / np.linalg.norm(w[:2])
        feature = support_feature(hull_source, roll)
        out.append((axis, math.degrees(math.acos(float(np.clip(w[2], -1.0, 1.0)))), feature))
        taken.append(roll)
        pivoted.add(feature)
    z = hull_source[:, 2]
    polygon = _support_polygon(hull_source[z <= z.min() + STABLE_SUPPORT_M, :2])
    if polygon is None:
        return out
    edges = np.roll(polygon, -1, axis=0) - polygon
    normals = np.stack((edges[:, 1], -edges[:, 0]), 1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    bisectors = normals + np.roll(normals, 1, axis=0)  # vertex i between edges i - 1 and i
    bisectors /= np.linalg.norm(bisectors, axis=1, keepdims=True).clip(1.0e-12)
    cos_min = math.cos(math.radians(FEATURE_DIRECTION_MIN_DEG))
    for feature, roll in enumerate(np.concatenate((normals, bisectors))):
        if feature in pivoted or any(roll @ t >= cos_min for t in taken):
            continue
        out.append((np.array([-roll[1], roll[0], 0.0]), 180.0, feature))  # z x roll: the roll side goes down
        taken.append(roll)
    return out


def composite_orientations(item: dict, bank_poses: np.ndarray, beyond_cap: bool = False) -> dict:
    """The row's composite orientations (module docstring): its stable ones (``item``: target_orientations, in_mode,
    every_settled_pose) then the kept tilts (up to TILT_CAP_DEG, or with ``beyond_cap`` only those beyond it) -
    bank_index, quaternion xyzw (float64), rest_height_m (-lowest hull point; the target's for the rest pose), kind,
    tilt_from, tilt_feature, tilt_deg."""
    hull = item["hull"]
    com = np.asarray(item["content"]["object"]["center_of_mass_m"], dtype=np.float64)
    stable_q = np.asarray(item["quaternion"], dtype=np.float64)
    rest_up = up_axes(np.asarray(item["content"]["rest_quaternion_xyzw"], dtype=np.float64))
    cos_mode = math.cos(math.radians(REST_MODE_TOLERANCE_DEG))
    modes = object_modes(np.asarray(bank_poses, dtype=np.float64).reshape(-1, 4))
    others = modes[modes @ rest_up < cos_mode]
    directions = [tilt_directions(hull @ _rotation(q).T, q, others) for q in stable_q]
    seen = np.zeros((len(stable_q) + 20 * sum(len(d) for d in directions) + 1, 3))
    seen[:len(stable_q)] = up_axes(stable_q)
    seen_count = len(stable_q)
    cos_dup = math.cos(math.radians(TILT_DUPLICATE_DEG))
    out = {"bank_index": list(item["bank_index"]), "quaternion": list(stable_q),
           "rest_height_m": list(item["rest_height_m"]), "kind": [starts.KIND_SELF_STABLE] * len(stable_q),
           "tilt_from": [-1] * len(stable_q), "tilt_feature": [-1] * len(stable_q), "tilt_deg": [0.0] * len(stable_q)}
    if beyond_cap:
        out = {key: [] for key in out}
    for source, q_source in enumerate(stable_q):
        r_source = _rotation(q_source)
        for axis, full, feature in directions[source]:
            tilt = TILT_STEP_DEG
            while tilt < full - 1.0e-6:
                r = _axis_angle(axis, math.radians(tilt)) @ r_source
                up = r[2]
                in_range = tilt > TILT_CAP_DEG + 1.0e-9 if beyond_cap else tilt <= TILT_CAP_DEG + 1.0e-9
                if not beyond_cap and tilt > TILT_CAP_DEG + 1.0e-9:
                    break
                if not (seen[:seen_count] @ up >= cos_dup).any():
                    world = hull @ r.T
                    if not statically_stable(world, r @ com):
                        seen[seen_count] = up
                        seen_count += 1
                        if in_range:
                            out["bank_index"].append(int(item["bank_index"][source]))
                            out["quaternion"].append(_quaternion(r))
                            out["rest_height_m"].append(float(-world[:, 2].min()))
                            out["kind"].append(starts.KIND_HAND_SUPPORTED)
                            out["tilt_from"].append(source)
                            out["tilt_feature"].append(feature)
                            out["tilt_deg"].append(tilt)
                tilt += TILT_STEP_DEG
    return {"bank_index": np.asarray(out["bank_index"], dtype=np.int64),
            "quaternion": np.asarray(out["quaternion"], dtype=np.float64).reshape(-1, 4),
            "rest_height_m": np.asarray(out["rest_height_m"], dtype=np.float64),
            "kind": np.asarray(out["kind"], dtype=np.int64), "tilt_from": np.asarray(out["tilt_from"], dtype=np.int64),
            "tilt_feature": np.asarray(out["tilt_feature"], dtype=np.int64),
            "tilt_deg": np.asarray(out["tilt_deg"], dtype=np.float64)}


def tool_pieces_palm() -> list[np.ndarray]:
    """The rigid tool's convex pieces in the palm (C_MC) frame: the adapter pieces (with the collar) and link7's
    collider hull - all fixed relative to the palm."""
    rotation, translation = geometry.mount_transform()  # link8 -> C_MC: x8 = R x_palm + t
    pieces = [(vertices - translation) @ rotation for _, vertices, _ in geometry.adapter_pieces()]
    links, (r8, p8) = geometry.fr3_forward_kinematics(np.zeros(7))
    r7, p7 = links[6]
    r78, p78 = r7.T @ r8, r7.T @ (p8 - p7)  # link8 in link7
    with np.load(COLLISION_HULLS_PATH) as data:
        link7 = (np.array(data["fr3_link7_vertices_m"]) - p78) @ r78
    return pieces + [(link7 - translation) @ rotation]


def tool_object_distances(items, tool, device) -> np.ndarray:
    """Per target the distance (GJK's lower bound; 0 when touching or overlapping) between the rigid tool
    (``tool_pieces_palm``) at its palm pose and its object's colliders (the convex pieces), in the object frame - one
    value per target, the tool does not move relative to the palm. One launch over every (target, tool piece, piece)."""
    piece_counts = np.array([len(item["pieces"]) for item in items])
    target, tool_piece, piece = _pair_index(np.full(len(items), len(tool)), piece_counts)
    piece_first = len(tool) + np.cumsum(piece_counts) - piece_counts
    rot = np.stack([np.asarray(item["palm_quaternion_object_xyzw"], dtype=np.float64) for item in items])
    pos = np.stack([np.asarray(item["palm_position_object_m"], dtype=np.float64) for item in items])
    distance = convex_pair_distances(list(tool) + [p for item in items for p in item["pieces"]], tool_piece,
                                     piece_first[target] + piece, rot[target], pos[target], device).cpu().numpy()
    per_target = np.full(len(items), np.inf)
    np.minimum.at(per_target, target, distance)
    return per_target


def tool_penetration_m(item, tool) -> float:
    """The report's penetration depth [m] of a target whose tool touches its object (coal's signed distance, negated;
    only for those few targets)."""
    import coal

    r_op, p_op = _rotation(item["palm_quaternion_object_xyzw"]), np.asarray(item["palm_position_object_m"])
    identity = coal.Transform3s()
    return -min(coal.distance(_convex(p_op + vertices @ r_op.T), identity, _convex(points), identity,
                              coal.DistanceRequest(), coal.DistanceResult())
                for vertices in tool for points in item["pieces"])


def level_hands(items, hand, device) -> list[dict]:
    """Per target its hand at every START_LEVELS frame (level x the grasp joints) in the object frame at the reference
    palm pose: all collider vertices (L, V, 3; one convex hull per hand body) and per level the hand-object signed
    distance [m] (the minimum over every hand collider block - the scene's colliders one by one, HandKinematics.blocks:
    a body's convex hull would bulge past them, the palm's by up to 15 mm - and object piece: GJK's lower bound where
    positive, coal's signed distance (EPA depth, negative) where the convex colliders touch or overlap). One FK and one
    GJK launch over every (target, level, block, piece); coal only for the pairs at 0, once per distinct grasp."""
    levels = np.asarray(starts.START_LEVELS)
    grasp = np.stack([np.asarray(item["content"]["hand_q_rad"], dtype=np.float64) for item in items])
    joints = (levels[None, :, None] * grasp[:, None]).reshape(-1, grasp.shape[1])
    bodies = hand.body_vertices(joints)
    names = list(bodies)
    r_op = np.stack([_rotation(item["palm_quaternion_object_xyzw"]) for item in items])
    p_op = np.stack([np.asarray(item["palm_position_object_m"], dtype=np.float64) for item in items])

    def to_object(vertices):
        return np.einsum("tij,tlvj->tlvi", r_op, vertices.reshape(len(items), len(levels), -1, 3)) + p_op[:, None, None]

    in_object = {name: to_object(bodies[name]) for name in names}
    blocks = [to_object(vertices) for _, vertices in hand.block_vertices(joints)]
    count = len(items) * len(levels)
    # The GJK call's shape list: one (V, 3) view per (target, level, block), no computation per shape.
    hand_shapes = [block[t, f] for t in range(len(items)) for f in range(len(levels)) for block in blocks]
    pieces = [piece for item in items for piece in item["pieces"]]
    piece_counts = np.array([len(item["pieces"]) for item in items])
    piece_first = len(hand_shapes) + np.cumsum(piece_counts) - piece_counts
    frame_group, body, piece = _pair_index(np.full(count, len(blocks)), np.repeat(piece_counts, len(levels)))
    target = frame_group // len(levels)
    pair_a = frame_group * len(blocks) + body
    pair_b = piece_first[target] + piece
    identity = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (len(pair_a), 1))
    distance = convex_pair_distances(hand_shapes + pieces, pair_a, pair_b, identity, np.zeros((len(pair_a), 3)),
                                     device).cpu().numpy().astype(np.float64)
    # The touching / overlapping pairs: coal's signed distance, once per distinct (object, palm pose, hand joints).
    import coal

    contact = np.flatnonzero(distance <= 0.0)
    signed = {}
    request = coal.DistanceRequest()
    identity_tf = coal.Transform3s()
    convex_cache = {}
    for k in contact.tolist():
        t = int(target[k])
        item = items[t]
        key = (item["content"]["object"]["object_key"], tuple(item["palm_position_object_m"]),
               tuple(item["palm_quaternion_object_xyzw"]), tuple(item["content"]["hand_q_rad"]),
               int(frame_group[k] % len(levels)), int(body[k]), int(piece[k]))
        if key not in signed:
            if ("h",) + key[:6] not in convex_cache:
                convex_cache[("h",) + key[:6]] = _convex(hand_shapes[pair_a[k]])
            if ("p", key[0], key[6]) not in convex_cache:
                convex_cache[("p", key[0], key[6])] = _convex(pieces[pair_b[k] - len(hand_shapes)])
            a, b = convex_cache[("h",) + key[:6]], convex_cache[("p", key[0], key[6])]
            signed[key] = min(0.0, float(coal.distance(a, identity_tf, b, identity_tf, request,
                                                       coal.DistanceResult())))
        distance[k] = signed[key]
    per_level = np.full(count, np.inf)
    np.minimum.at(per_level, frame_group, distance)
    per_level = per_level.reshape(len(items), len(levels))
    vertices = np.concatenate([in_object[name] for name in names], axis=2)  # (T, L, V, 3)
    return [{"vertices": vertices[t], "signed_distance_m": per_level[t]} for t in range(len(items))]


def composite_placement(orientations: dict, hull: np.ndarray, hand_vertices: np.ndarray):
    """Per (orientation, level) the composite's lift above the resting placement [m] and the touching bits (arm_starts
    TOUCH_*): the object resting on the top when it is the lower body, else the hand COMPOSITE_HAND_GAP_M above it."""
    z_rows = np.stack([_rotation(q)[2] for q in orientations["quaternion"]])  # (O, 3)
    rest = orientations["rest_height_m"][:, None]
    object_bottom = (hull @ z_rows.T).min(0)[:, None] + rest  # (O, 1): ~0, the rest pose's own height
    hand_bottom = np.einsum("lvi,oi->olv", hand_vertices, z_rows).min(-1) + rest  # (O, L)
    hand_lower = hand_bottom < object_bottom
    lift = np.where(hand_lower, starts.COMPOSITE_HAND_GAP_M - hand_bottom, 0.0)
    lift = np.maximum(lift, 0.0)
    object_z, hand_z = object_bottom + lift, hand_bottom + lift
    lowest = np.minimum(object_z, hand_z)
    touching = (np.where(object_z - lowest < starts.COMPOSITE_TOUCH_M, starts.TOUCH_OBJECT, 0)
                | np.where(hand_z - lowest < starts.COMPOSITE_TOUCH_M, starts.TOUCH_HAND, 0))
    return lift.astype(np.float32), touching.astype(np.uint8)


class ArmGeometry:
    """Batched FR3 link frames (torch, float32: arm_starts' problem precision) and the shapes of the plane and arm-object
    checks."""

    def __init__(self, device):
        f32 = dict(dtype=torch.float32, device=device)
        self.device = device
        self.parent_pos = torch.tensor(geometry.FR3_JOINT_PARENT_POSITION_M, **f32)
        self.parent_rot = torch.tensor(np.stack([geometry.quat_wxyz_to_matrix(q)
                                                 for q in geometry.FR3_JOINT_PARENT_ROT_WXYZ]), **f32)
        self.child_t = torch.tensor(geometry.quat_wxyz_to_matrix(geometry.FR3_CHILD_ROT_WXYZ).T, **f32)
        self.flange = torch.tensor([0.0, 0.0, geometry.FR3_FLANGE_OFFSET_M], **f32)
        with np.load(COLLISION_HULLS_PATH) as hulls:
            self.link_vertices = {index: np.array(hulls[f"fr3_link{index}_vertices_m"]) for index in range(1, 8)}
        bracket = np.concatenate([vertices for _, vertices, _ in geometry.adapter_pieces()])
        self.below_shapes = [torch.tensor(self.link_vertices[i], **f32) for i in range(1, 8)] + \
            [torch.tensor(bracket, **f32)]
        self.limits = torch.tensor(geometry.FR3_JOINT_LIMITS_RAD, **f32)
        self.home = starts.home_joints(device)
        mount_r, mount_t = geometry.mount_transform()
        self.mount_r = torch.tensor(mount_r, **f32)
        self.mount_t = torch.tensor(mount_t, **f32)

    def frames(self, q: torch.Tensor):
        """Link1..7 and link8 frames (n, 8, 3, 3), (n, 8, 3) in the base frame (fr3_forward_kinematics, batched)."""
        n = len(q)
        rotation = torch.eye(3, dtype=q.dtype, device=q.device).expand(n, 3, 3)
        position = torch.zeros(n, 3, dtype=q.dtype, device=q.device)
        rotations, positions = [], []
        for i in range(7):
            position = position + torch.einsum("nij,j->ni", rotation, self.parent_pos[i])
            c, s = torch.cos(q[:, i]), torch.sin(q[:, i])
            rx = torch.zeros(n, 3, 3, dtype=q.dtype, device=q.device)
            rx[:, 0, 0] = 1.0
            rx[:, 1, 1], rx[:, 1, 2], rx[:, 2, 1], rx[:, 2, 2] = c, -s, s, c
            rotation = rotation @ self.parent_rot[i] @ rx @ self.child_t
            rotations.append(rotation)
            positions.append(position)
        rotations.append(rotation)
        positions.append(position + torch.einsum("nij,j->ni", rotation, self.flange))
        return torch.stack(rotations, 1), torch.stack(positions, 1)

    def lowest_points(self, rotations, positions) -> torch.Tensor:
        """(n, 8) the lowest collider point's z of links 1..7 and the bracket (base frame)."""
        out = []
        for k, vertices in enumerate(self.below_shapes):
            frame = k if k < 7 else 7  # link8 (the bracket) shares link7's rotation; its origin is the flange
            out.append((torch.einsum("ni,vi->nv", rotations[:, frame, 2], vertices).amin(-1)
                        + positions[:, frame, 2]))
        return torch.stack(out, -1)

    def posture_labels(self, q, rotations, positions, palm_pos, palm_quat, object_pos_base) -> torch.Tensor:
        """POSTURE_LABELS (n, K) float32 at solutions ``q`` (base frame inputs; the palm of the solution, not the
        target: ``palm_pos`` / ``palm_quat`` are unused)."""
        r8, p8 = rotations[:, 7], positions[:, 7]
        palm_pos = p8 + torch.einsum("nij,j->ni", r8, self.mount_t)
        approach = (r8 @ self.mount_r)[:, :, 2]  # palm +z
        deg = 180.0 / math.pi
        wrist_down = torch.arccos((-approach[:, 2]).clamp(-1.0, 1.0)) * deg
        a_xy = approach[:, :2]
        a_norm = torch.linalg.vector_norm(a_xy, dim=-1)
        radial = palm_pos[:, :2] / torch.linalg.vector_norm(palm_pos[:, :2], dim=-1, keepdim=True).clamp_min(1e-9)
        phi = torch.arccos(((a_xy * radial).sum(-1) / a_norm.clamp_min(1e-9)).clamp(-1.0, 1.0)) * deg
        azimuth = torch.atan2(palm_pos[:, 1], palm_pos[:, 0])
        q1 = torch.remainder(q[:, 0] - azimuth + math.pi, 2 * math.pi) - math.pi
        ready = torch.linalg.vector_norm(q[:, 1:] - self.home[1:], dim=-1)
        dev = q[:, 4:7] - self.home[4:7]
        margin = torch.minimum(q[:, 4:7] - self.limits[4:7, 0], self.limits[4:7, 1] - q[:, 4:7])
        shoulder, elbow, wrist = positions[:, 1], positions[:, 3], positions[:, 7]  # link2, link4, flange
        s = wrist - shoulder
        s = s / torch.linalg.vector_norm(s, dim=-1, keepdim=True).clamp_min(1e-9)
        up = torch.tensor([0.0, 0.0, 1.0], dtype=q.dtype, device=q.device).expand_as(s)
        normal = torch.linalg.cross(s, up)
        normal = normal / torch.linalg.vector_norm(normal, dim=-1, keepdim=True).clamp_min(1e-9)
        in_plane = torch.linalg.cross(normal, s)
        e = elbow - shoulder
        swivel = torch.atan2((e * normal).sum(-1), (e * in_plane).sum(-1)) * deg
        w_dir = wrist[:, :2] / torch.linalg.vector_norm(wrist[:, :2], dim=-1, keepdim=True).clamp_min(1e-9)
        plane = elbow[:, 0] * -w_dir[:, 1] + elbow[:, 1] * w_dir[:, 0]

        def behind(point):
            to_point = point[:, :2] - object_pos_base[:, :2]
            to_base = -object_pos_base[:, :2]
            cos = (to_point * to_base).sum(-1) / (torch.linalg.vector_norm(to_point, dim=-1)
                                                  * torch.linalg.vector_norm(to_base, dim=-1)).clamp_min(1e-9)
            return (torch.arccos(cos.clamp(-1.0, 1.0)) * deg,
                    torch.linalg.vector_norm(point[:, :2], dim=-1) - torch.linalg.vector_norm(object_pos_base[:, :2],
                                                                                              dim=-1))

        wrist_deg, wrist_m = behind(wrist)
        elbow_deg, elbow_m = behind(elbow)
        lows = self.lowest_points(rotations, positions)
        lowest = lows[:, 3:].amin(-1) - (starts.ARM_CELL_TABLE_TOP_M - FR3_BASE_POSITION_M[2])
        palm_z = palm_pos[:, 2]
        return torch.stack((wrist_down, phi, a_norm, q1.abs() * deg, ready, dev[:, 0], dev[:, 1], dev[:, 2],
                            margin[:, 0], margin[:, 1], margin[:, 2], swivel, plane, wrist_deg, wrist_m, elbow_deg,
                            elbow_m, lowest, positions[:, 6, 2] - palm_z, positions[:, 5, 2] - palm_z,
                            lows[:, 5:7].amin(-1) - palm_z), -1)


def arm_object_clear(items, arm, q_link, problems_target, obj_rot, obj_pos, device) -> torch.Tensor:
    """(n,) whether links ARM_OBJECT_LINKS keep > 0 from the object's pieces at the solutions (frames ``q_link`` =
    (rotations, positions) in the base frame; the objects' poses in the base frame): bounding spheres first, GJK for
    the pairs whose spheres meet."""
    rotations, positions = q_link
    n = len(problems_target)
    clear = torch.ones(n, dtype=torch.bool, device=device)
    links = [arm.link_vertices[i] for i in ARM_OBJECT_LINKS]
    link_c = torch.tensor(np.stack([0.5 * (v.min(0) + v.max(0)) for v in links]), dtype=torch.float32, device=device)
    link_r = torch.tensor([float(np.linalg.norm(v - 0.5 * (v.min(0) + v.max(0)), axis=1).max()) for v in links],
                          dtype=torch.float32, device=device)
    piece_counts = [len(item["pieces"]) for item in items]
    width = max(piece_counts)
    pc = np.zeros((len(items), width, 3))
    pr = np.full((len(items), width), -1.0e9)
    for t, item in enumerate(items):
        for k, p in enumerate(item["pieces"]):
            c = 0.5 * (p.min(0) + p.max(0))
            pc[t, k], pr[t, k] = c, np.linalg.norm(p - c, axis=1).max()
    pc, pr = torch.tensor(pc, dtype=torch.float32, device=device), torch.tensor(pr, dtype=torch.float32, device=device)
    frame_index = torch.tensor([i - 1 for i in ARM_OBJECT_LINKS], device=device)
    shapes = links + [p for item in items for p in item["pieces"]]
    piece_first = torch.tensor(len(links) + np.cumsum([0] + piece_counts[:-1]), device=device)
    chunk = 1 << 18
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        rot = rotations[s:e][:, frame_index]  # (m, links, 3, 3)
        centre = torch.einsum("mlij,lj->mli", rot, link_c) + positions[s:e][:, frame_index]  # base frame
        t = problems_target[s:e]
        piece_c = torch.einsum("mij,mkj->mki", obj_rot[s:e], pc[t]) + obj_pos[s:e, None]
        gap = torch.linalg.vector_norm(centre[:, :, None] - piece_c[:, None], dim=-1) - link_r[None, :, None] \
            - pr[t][:, None]
        m, link, piece = (gap <= 0.0).nonzero(as_tuple=True)
        if not len(m):
            continue
        # The link in the object frame: R_o^T R_l, R_o^T (p_l - p_o).
        r_o = obj_rot[s:e][m]
        r_l = rot[m, link]
        p_l = positions[s:e][m, frame_index[link]]
        rel_r = (r_o.transpose(1, 2) @ r_l).cpu().numpy().astype(np.float64)
        rel_p = torch.einsum("mji,mj->mi", r_o, p_l - obj_pos[s:e][m]).cpu().numpy()
        from scipy.spatial.transform import Rotation

        d = convex_pair_distances(shapes, link.cpu().numpy(), (piece_first[t[m]] + piece).cpu().numpy(),
                                  Rotation.from_matrix(rel_r).as_quat(), rel_p, device)
        hit = m[d <= 0.0] + s
        clear[hit] = False
    return clear


def evaluate_batch(items, hand, tool, kin, arm, grid, device, beyond_cap=False):
    """Every near and hover cell of a batch of rows (module docstring). Returns per target its entry (GENERATED_ARRAYS,
    level penetration, counts) and its candidate records."""
    nx, ny = starts.grid_bins(grid)
    per = starts.cells_per_orientation(grid)
    levels = len(starts.START_LEVELS)
    f32 = dict(dtype=torch.float32, device=device)
    tool_d = tool_object_distances(items, tool, device)
    tool_d = np.array([d if d > 0.0 else -tool_penetration_m(item, tool) for item, d in zip(items, tool_d)])
    hands = level_hands(items, hand, device)
    base = starts.base_position(device)
    groups = []  # (target, orientation, lift float32, level mask)
    for t, item in enumerate(items):
        o = item["orientations"]
        lift, touching = composite_placement(o, item["hull"], hands[t]["vertices"])
        item["lift"], item["touching"] = lift, touching
        level_ok = hands[t]["signed_distance_m"] >= -starts.HAND_OBJECT_PENETRATION_M
        item["level_ok"] = level_ok
        if tool_d[t] <= 0.0:
            continue
        # v8 (user 12-18): a held-up pair (lift > 0) only from a closed hand (arm_starts.SUSPENDED_START_MIN_LEVEL).
        closed = np.asarray(starts.START_LEVELS) >= starts.SUSPENDED_START_MIN_LEVEL
        for k in range(len(o["quaternion"])):
            values = {}
            for li in np.flatnonzero(level_ok & ((lift[k] <= 0.0) | closed)).tolist():
                values.setdefault(float(lift[k, li]), []).append(li)
            for value, members in values.items():
                mask = np.zeros(levels, dtype=bool)
                mask[members] = True
                groups.append((t, k, value, mask))
    # Every group's cells: the reset's IK problem at the cell centre.
    g_target = torch.tensor([g[0] for g in groups], dtype=torch.long, device=device)
    g_orient = [g[1] for g in groups]
    quat = torch.tensor(np.array([items[g[0]]["orientations"]["quaternion"][g[1]] for g in groups],
                                 dtype=np.float32).reshape(-1, 4), device=device)
    rest = torch.tensor(np.array([items[g[0]]["orientations"]["rest_height_m"][g[1]] for g in groups],
                                 dtype=np.float32), device=device)
    spawn = torch.tensor(np.array([items[g[0]]["spawn_clearance_m"] for g in groups], dtype=np.float32), device=device)
    lift = torch.tensor(np.array([g[2] for g in groups], dtype=np.float32), device=device)
    offset = spawn + lift  # float32, spawn first (the reset's start offset)
    p_op = torch.tensor(np.array([items[g[0]]["palm_position_object_m"] for g in groups], dtype=np.float32)
                        .reshape(-1, 3), device=device)
    q_op = torch.tensor(np.array([items[g[0]]["palm_quaternion_object_xyzw"] for g in groups], dtype=np.float32)
                        .reshape(-1, 4), device=device)
    count = len(groups) * per
    ok = torch.zeros(count, dtype=torch.bool, device=device)
    reason = torch.zeros(count, dtype=torch.int8, device=device)  # 0 ok, 1 mount, 2 ik, 3 plane, 4 arm-object
    q_all = torch.zeros(count, 7, **f32)
    labels = torch.zeros(count, len(POSTURE_LABELS), **f32)
    below = torch.zeros(len(BELOW_REPORT), dtype=torch.long, device=device)
    obj_pos_all = torch.zeros(count, 3, **f32)
    obj_quat_all = torch.zeros(count, 4, **f32)
    palm_pos_all = torch.zeros(count, 3, **f32)
    palm_quat_all = torch.zeros(count, 4, **f32)
    top_base = starts.ARM_CELL_TABLE_TOP_M - FR3_BASE_POSITION_M[2]
    chunk = 1 << 19
    for s in range(0, count, chunk):
        e = min(count, s + chunk)
        cell = torch.arange(s, e, device=device)
        g, local = cell // per, cell % per
        _, _, obj_pos, obj_quat, _, palm_pos, palm_quat = starts.centre_palm_targets(
            quat[g], rest[g], offset[g], local // (nx * ny), (local // ny) % nx, local % ny, grid, p_op[g], q_op[g],
            base)
        obj_pos_all[s:e], obj_quat_all[s:e], palm_pos_all[s:e], palm_quat_all[s:e] = obj_pos, obj_quat, palm_pos, \
            palm_quat
        mount = kin.mount_clearance(palm_pos, palm_quat) >= 0.0
        r = torch.where(mount, 2, 1).to(torch.int8)
        cand = mount.nonzero().squeeze(1)
        solved = kin.solve(palm_pos[cand], palm_quat[cand], starts.grasp_seeds(palm_quat[cand], kin_seeds(kin)),
                           home=starts.home_joints(device))
        good = cand[solved.ok]
        q = solved.q[solved.ok]
        rot, pos = arm.frames(q)
        lowest = arm.lowest_points(rot, pos) - top_base  # (m, 8)
        below += (lowest < 0.0).sum(0)
        plane_ok = lowest[:, 3:].amin(-1) >= -PLANE_TOLERANCE_M
        obj_pos_base = obj_pos[good] - base
        x, y, z, w = obj_quat[good].unbind(-1)
        obj_rot = torch.stack((torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)), -1),
                               torch.stack((2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)), -1),
                               torch.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1)),
                              1)
        clear = arm_object_clear(items, arm, (rot, pos), g_target[g[good]], obj_rot, obj_pos_base, device)
        r[good] = torch.where(plane_ok, torch.where(clear, 0, 4), 3).to(torch.int8)
        reason[s:e] = r
        ok[s + good] = plane_ok & clear
        q_all[s + good] = q
        labels[s + good] = arm.posture_labels(q, rot, pos, palm_pos[good], palm_quat[good], obj_pos_base)
    # The edge rule per target: every orientation's cells.
    packed = [starts.pack_cells(np.repeat(np.arange(len(item["orientations"]["quaternion"])), per),
                                np.tile(np.arange(per) // (nx * ny), len(item["orientations"]["quaternion"])),
                                np.tile((np.arange(per) // ny) % nx, len(item["orientations"]["quaternion"])),
                                np.tile(np.arange(per) % ny, len(item["orientations"]["quaternion"])), grid)
              for item in items]
    inside = starts.footprint_inside([item["hull"] for item in items],
                                     [item["orientations"]["quaternion"] for item in items], packed, grid,
                                     device=device)
    ok_np, reason_np = ok.cpu().numpy().reshape(-1, per), reason.cpu().numpy().reshape(-1, per)
    q_np = q_all.cpu().numpy().reshape(len(groups), per, 7)
    labels_np = labels.cpu().numpy().reshape(len(groups), per, len(POSTURE_LABELS))
    poses = {name: value.cpu().numpy().reshape(len(groups), per, value.shape[-1]) for name, value in
             (("object_position", obj_pos_all), ("object_quaternion_xyzw", obj_quat_all),
              ("palm_position_base", palm_pos_all), ("palm_quaternion_xyzw", palm_quat_all))}
    results = {}
    group_of = {}
    for gi, (t, k, value, mask) in enumerate(groups):
        group_of.setdefault(t, []).append(gi)
    for t, item in enumerate(items):
        o = item["orientations"]
        count_o = len(o["quaternion"])
        on = inside[t].reshape(count_o, per)
        near = np.zeros((count_o, levels, per), dtype=bool)
        reasons = np.zeros(6, dtype=np.int64)  # mount, ik, plane, arm-object, off-table, near (over group cells)
        records = []
        for gi in group_of.get(t, []):
            _, k, value, mask = groups[gi]
            cells_ok = ok_np[gi] & on[k]
            near[k, mask] = cells_ok
            reasons += [(reason_np[gi] == 1).sum(), (reason_np[gi] == 2).sum(), (reason_np[gi] == 3).sum(),
                        (reason_np[gi] == 4).sum(), (ok_np[gi] & ~on[k]).sum(), cells_ok.sum()]
            records.append((gi, k, mask, np.flatnonzero(cells_ok)))
        stable = o["kind"] == starts.KIND_SELF_STABLE
        hover = on & stable[:, None]
        if not hover.any():
            print(f"[ARM STARTS] WARNING target {item['target_id']} has no hover cell: none of its stable "
                  "orientations fits on the table (the reset needs one per row)", flush=True)
        entry = {"bank_index": o["bank_index"].astype(np.int32),
                 "orientation_xyzw": o["quaternion"].astype(np.float32),
                 "rest_height_m": o["rest_height_m"].astype(np.float32),
                 "orientation_kind": o["kind"].astype(np.int8), "tilt_from": o["tilt_from"].astype(np.int16),
                 "tilt_feature": o["tilt_feature"].astype(np.int16), "tilt_deg": o["tilt_deg"].astype(np.float32),
                 "lift_m": item["lift"], "touching": item["touching"],
                 "near_mask": np.packbits(near, axis=-1), "hover_mask": np.packbits(hover, axis=-1),
                 "level_penetration_m": np.maximum(0.0, -hands[t]["signed_distance_m"]).astype(np.float32)}
        n_near = near.reshape(count_o, levels, per).sum(-1)
        entry["counts"] = np.array([
            int(stable.sum()), int((~stable).sum()), int(item["level_ok"].sum()),
            int(round(min(tool_d[t], 1.0e3) * 1e6)), int(len(group_of.get(t, []))) * per, *reasons.tolist(),
            int(near.sum()), int((n_near > 0).sum()), int((n_near[stable] > 0).sum()), int((n_near[~stable] > 0).sum()),
            int(hover.sum())], dtype=np.int64)
        # The filter's candidates: per (orientation, level) pair with near cells one cell drawn with the target's seed;
        # the per-cell labels of every near cell (per IK group: its levels share the problem).
        rng = np.random.default_rng(int(item["target_id"]) % (2 ** 32))
        grasp = np.asarray(item["content"]["hand_q_rad"], dtype=np.float32)
        pair_rows, cell_rows = [], []
        for gi, k, mask, cells in records:
            cells = cells[on[k][cells]] if len(cells) else cells
            if not len(cells):
                continue
            for li in np.flatnonzero(mask).tolist():
                c = int(rng.choice(cells))
                pair_rows.append((k, li, c, gi))
            cell_rows.append((gi, k, mask, cells))
        results[item["target_id"]] = {"entry": entry, "pairs": pair_rows, "cells": cell_rows, "grasp": grasp}
    return results, {"q": q_np, "labels": labels_np, **poses}, below.cpu().numpy(), groups


_SEEDS = {}


def kin_seeds(kin):
    key = str(kin.device)
    if key not in _SEEDS:
        _SEEDS[key] = starts.seed_tensors(kin.device)
    return _SEEDS[key]


COUNTS_COLUMNS = ("orientations_self_stable", "orientations_hand_supported", "levels_hand_object_ok",
                  "tool_object_distance_um", "cells_checked", "mount_below_table", "no_ik_solution",
                  "link_below_top_plane", "arm_hits_object", "off_the_table", "near_group_cells", "near_cells",
                  "near_pairs", "near_pairs_self_stable", "near_pairs_hand_supported", "hover_cells")


def write_candidates(path: Path, items, results, arrays, groups):
    """The batch's filter candidates (one cell per (orientation, level) pair) and per near cell the posture labels."""
    levels = np.asarray(starts.START_LEVELS, dtype=np.float32)
    pair = {name: [] for name in ("target_id", "orientation", "level", "cell", "kind", "tilt_deg", "lift_m",
                                  "touching", "object_position", "object_quaternion_xyzw", "arm_q", "hand_q",
                                  "palm_position_base", "palm_quaternion_xyzw", "labels")}
    cell = {name: [] for name in ("target_id", "orientation", "level_mask", "cell", "labels", "q")}
    for item in items:
        result = results[item["target_id"]]
        o = item["orientations"]
        for k, li, c, gi in result["pairs"]:
            pair["target_id"].append(item["target_id"])
            pair["orientation"].append(k)
            pair["level"].append(li)
            pair["cell"].append(c)
            pair["kind"].append(int(o["kind"][k]))
            pair["tilt_deg"].append(float(o["tilt_deg"][k]))
            pair["lift_m"].append(float(item["lift"][k, li]))
            pair["touching"].append(int(item["touching"][k, li]))
            pair["object_position"].append(arrays["object_position"][gi, c])
            pair["object_quaternion_xyzw"].append(arrays["object_quaternion_xyzw"][gi, c])
            pair["arm_q"].append(arrays["q"][gi, c])
            pair["hand_q"].append(levels[li] * result["grasp"])
            pair["palm_position_base"].append(arrays["palm_position_base"][gi, c])
            pair["palm_quaternion_xyzw"].append(arrays["palm_quaternion_xyzw"][gi, c])
            pair["labels"].append(arrays["labels"][gi, c])
        for gi, k, mask, cells in result["cells"]:
            cell["target_id"].append(np.full(len(cells), item["target_id"], dtype=np.int64))
            cell["orientation"].append(np.full(len(cells), k, dtype=np.int16))
            cell["level_mask"].append(np.full(len(cells), int(np.packbits(mask, bitorder="little").view("<u2")[0]),
                                              dtype=np.uint16))
            cell["cell"].append(cells.astype(np.int16))
            cell["labels"].append(arrays["labels"][gi, cells].astype(np.float16))
            cell["q"].append(arrays["q"][gi, cells].astype(np.float16))
    out = {}
    dtypes = {"target_id": np.int64, "orientation": np.int16, "level": np.int8, "cell": np.int16, "kind": np.int8,
              "tilt_deg": np.float32, "lift_m": np.float32, "touching": np.uint8}
    widths = {"object_position": 3, "object_quaternion_xyzw": 4, "arm_q": 7, "hand_q": len(H22_JOINT_NAMES),
              "palm_position_base": 3, "palm_quaternion_xyzw": 4, "labels": len(POSTURE_LABELS)}
    for name, values in pair.items():
        shape = (0, widths[name]) if name in widths else (0,)
        out[f"pair_{name}"] = (np.asarray(values, dtype=dtypes.get(name, np.float32)) if values else
                               np.zeros(shape, dtype=dtypes.get(name, np.float32)))
    cell_dtypes = {"target_id": np.int64, "orientation": np.int16, "level_mask": np.uint16, "cell": np.int16,
                   "labels": np.float16, "q": np.float16}
    for name, values in cell.items():
        shape = (0, widths["labels"]) if name == "labels" else (0, 7) if name == "q" else (0,)
        out[f"cell_{name}"] = np.concatenate(values) if values else np.zeros(shape, dtype=cell_dtypes[name])
    out["label_names"] = np.array(POSTURE_LABELS)
    out["levels"] = levels
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--target-set", default=KESTREL_TARGET_SET)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--targets-per-batch", type=int, default=8)
    parser.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--beyond-cap", action="store_true",
                        help="the tilts beyond TILT_CAP_DEG instead (a separate table; --output required)")
    parser.add_argument("--candidates", type=Path, default=None, help="directory of the filter candidates per batch")
    parser.add_argument("--report", type=Path, default=None, help="per-target counts (JSON)")
    parser.add_argument("--output", type=Path, default=None,
                        help="the assembled table (default: the target set's derived/arm_starts.npz)")
    parser.add_argument("--targets", default=None,
                        help="comma-separated target ids: generate and assemble only these (a subset table)")
    args = parser.parse_args()
    if args.beyond_cap and args.output is None:
        parser.error("--beyond-cap writes a separate table: give --output")
    started = time.time()
    device = torch.device(args.device)
    target_set = load_target_set(args.target_set)
    bank_path = target_set.derived_path("derived_input/settled_pose_bank")
    with np.load(bank_path, allow_pickle=False) as data:
        bank = {name.removesuffix("_quaternion_xyzw"): np.array(data[name]) for name in data.files
                if name.endswith("_quaternion_xyzw")}
    parameters = controls(args.beyond_cap)
    grid = {name: parameters[name] for name in ("region_m", "cell_m", "yaw_bins")}
    cache = DerivedCache(args.cache_root)
    pending, keys, entries = [], {}, {}
    selected = (set(range(len(target_set.target_ids))) if args.targets is None else
                {target_set.target_ids.index(int(t)) for t in args.targets.split(",")})
    for slot in sorted(selected):
        content = target_set.target_content(slot)
        key_object = content["object"]["object_key"]
        inputs = {"target": content,
                  "dependencies": {"settled_poses": {"quaternion_xyzw": np.asarray(bank[key_object]).tolist()}}}
        target_id = int(content["target_id"])
        keys[target_id] = input_digest(starts.ARM_START_TABLE_KIND, inputs, parameters)
        if (args.cache_root / "arm_start_table" / keys[target_id]).exists():
            if not args.generate_only:
                entries[target_id] = starts.read_entry(cache.get(starts.ARM_START_TABLE_KIND, keys[target_id]).data)
        else:
            pending.append((slot, inputs))
    # A shard owns the slots shard, shard + shards, ... (fixed, not the missing list's order: shards started at
    # different times would otherwise overlap).
    mine = [(slot, inputs) for slot, inputs in pending if slot % args.shards == args.shard]
    print(f"[ARM STARTS] {target_set.path.name}: {len(selected)} targets, {len(pending)} missing, "
          f"{len(mine)} in shard {args.shard}/{args.shards} on {device}", flush=True)
    kin = starts.cell_kinematics(device)
    arm = ArmGeometry(device)
    hand = starts.HandKinematics(COLLISION_HULLS_PATH, H22_JOINT_NAMES)
    tool = tool_pieces_palm()
    below_total = np.zeros(len(BELOW_REPORT), dtype=np.int64)
    generation_s = 0.0
    orientation_cache = {}
    for first in range(0, len(mine), args.targets_per_batch):
        batch = mine[first:first + args.targets_per_batch]
        t0 = time.time()
        items = []
        for slot, inputs in batch:
            item = target_orientations(target_set, slot, bank, {}, every_settled_pose=True, in_mode=True)
            item["inputs"] = inputs
            content = item["content"]
            key = (content["object"]["object_key"], tuple(content["rest_quaternion_xyzw"]),
                   float(content["rest_height_m"]))
            if key not in orientation_cache:
                orientation_cache[key] = composite_orientations(item, bank[content["object"]["object_key"]],
                                                                args.beyond_cap)
            item["orientations"] = orientation_cache[key]
            if args.beyond_cap:
                # The beyond-cap table keeps the stable orientations (hover cells) ahead of its tilts.
                stable = composite_orientations(item, bank[content["object"]["object_key"]], False)
                keep = stable["kind"] == starts.KIND_SELF_STABLE
                extra = orientation_cache[key]
                item["orientations"] = {name: np.concatenate((stable[name][keep], extra[name])) for name in stable}
            items.append(item)
        results, arrays, below, groups = evaluate_batch(items, hand, tool, kin, arm, grid, device, args.beyond_cap)
        below_total += below
        if args.candidates is not None:
            write_candidates(args.candidates / f"{target_set.path.name}{'_beyondcap' if args.beyond_cap else ''}_"
                             f"{min(item['target_id'] for item in items)}_{len(items)}.npz", items, results, arrays,
                             groups)
        for item in items:
            entry = results[item["target_id"]]["entry"]
            cache.put(starts.ARM_START_TABLE_KIND, inputs=item["inputs"], parameters=parameters,
                      data=starts.entry_bytes(entry), suffix=".npz",
                      provenance=[{"producer": "derive_arm_starts", "parameters": {"device": str(device)}}])
        torch.cuda.synchronize(device) if device.type == "cuda" else None
        generation_s += time.time() - t0
        done = min(first + args.targets_per_batch, len(mine))
        print(f"[ARM STARTS] {done}/{len(mine)} targets, {generation_s:.1f} s; links below the top so far "
              f"{dict(zip(BELOW_REPORT, below_total.tolist()))}", flush=True)
    if args.generate_only:
        print(f"[ARM STARTS] shard done, {json.dumps({'below_top': dict(zip(BELOW_REPORT, below_total.tolist()))})}",
              flush=True)
        return 0
    for slot, inputs in pending:
        target_id = int(target_set.target_content(slot)["target_id"])
        entries[target_id] = starts.read_entry(cache.get(starts.ARM_START_TABLE_KIND, keys[target_id]).data)
    output = args.output or target_set.derived_directory / OUTPUT_NAME
    # The feed-forward columns (table v8): the targets' reference squeeze torques, rung 0 on the table and NO_RUNG on
    # the held-up pairs until folded.
    directions = starts.feedforward_directions(target_set)
    tables = {target_id: starts.assembled_entry(entry, directions[target_id]) for target_id, entry in entries.items()}
    starts.write_arm_start_table(output, tables, {
        **starts.feedforward_metadata(target_set_mass_contract(target_set.has_prop_masses)), "target_set": target_set.digest,
        "controls": parameters,
        "components": {str(t): keys[t] for t in sorted(keys)},
        "counts_columns": COUNTS_COLUMNS,
        "counts": {str(t): entries[t]["counts"].tolist() for t in sorted(entries)}})
    write_assembled_header(output, starts.ARM_START_TABLE_KIND, target_set=target_set.digest,
                           provenance=[{"producer": "derive_arm_starts", "inputs": {"components": list(keys.values())},
                                        "parameters": {"controls_digest": content_digest(parameters)}}])
    counts = np.array([entries[t]["counts"] for t in sorted(entries)]).reshape(-1, len(COUNTS_COLUMNS))
    column = {name: counts[:, i] for i, name in enumerate(COUNTS_COLUMNS)}
    summary = {"targets": len(entries), "targets_near": int((column["near_cells"] > 0).sum()),
               "targets_hover_only": int((column["near_cells"] == 0).sum()),
               "targets_tool_in_object": int((column["tool_object_distance_um"] <= 0).sum()),
               **{name: int(column[name].sum()) for name in COUNTS_COLUMNS if name != "tool_object_distance_um"},
               "generated_targets": len(pending), "total_s": round(time.time() - started, 1), "output": str(output),
               "output_mb": round(output.stat().st_size / 1e6, 2)}
    print(f"[ARM STARTS] {json.dumps(summary)}", flush=True)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({"summary": summary, "counts_columns": COUNTS_COLUMNS,
                                           "per_target": {str(t): entries[t]["counts"].tolist()
                                                          for t in sorted(entries)}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

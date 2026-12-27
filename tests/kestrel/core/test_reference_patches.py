"""N guidance (11-12): the offline hand patches (core/mdp/reference_patches.py), their table (a TargetSet's
derived/reference_contact_patches.npz since 12-20, .json from 11-17, before that core/sensing/data/; v2: fingertip rows
on the elastomer pad's palmar faces, a calibrated facing per row; v3, main0v3: built from the default TargetSet's v3
reference table, a448410; per TargetSet with the merge of the 60 Hz line, each set's own table) and the per-row
patch distance / facing angle - the Warp kernel and the torch path against an independent float64 brute force. CPU
only (the Warp kernel runs on Warp's CPU device)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from manipulation.tasks.kestrel.core.mdp import reference_contact as rc
from manipulation.tasks.kestrel.core.mdp import reference_patches as rp
from manipulation.tasks.kestrel.core.sensing.palmar_contacts import ANNOTATION_PATH
from manipulation.tasks.kestrel.core.targets.defaults import DEFAULT_TARGET_SET
from manipulation.tasks.kestrel.core.targets.reference_contacts import read_reference_table
from manipulation.tasks.kestrel.core.targets.target_set import load, resolve

DISTANCE = rc.ReferenceDistance(ANNOTATION_PATH)
# The default TargetSet's reference table (a448410: the v3 grasp labels) and its header digest, which the patch file is
# bound to; the patch file (v5: the runtime's arrays) and the producer's payload rebuilt (the per-row report fields).
TABLE_PAYLOAD, TABLE_DIGEST = read_reference_table(resolve(DEFAULT_TARGET_SET))
TABLE = rc.ReferenceTable(TABLE_PAYLOAD, DISTANCE.body_names)
METADATA, MEMBERS, PATCHES_DIGEST = rc.read_reference_patches(resolve(DEFAULT_TARGET_SET))
PATCHES = rc.load_reference_patches(TABLE, DISTANCE, TABLE_DIGEST, resolve(DEFAULT_TARGET_SET))
PAYLOAD = rp.build_default()
GEOMETRY = rp.accepted_geometry()


# -- an independent float64 brute force -------------------------------------------------------------------------------
def _segment(p, a, b):
    t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0.0, 1.0)
    return a + t * (b - a)


def _closest(p, tri):
    """Closest point of one triangle: the plane projection if its barycentric coordinates are inside, else the nearest
    of the three clamped segment projections."""
    a, b, c = tri
    n = np.cross(b - a, c - a)
    q = p - np.dot(p - a, n) / np.dot(n, n) * n
    m = np.array([b - a, c - a]).T
    u, v = np.linalg.lstsq(m, q - a, rcond=None)[0]
    if u >= 0 and v >= 0 and u + v <= 1:
        return q
    return min((_segment(p, a, b), _segment(p, b, c), _segment(p, c, a)), key=lambda x: np.linalg.norm(p - x))


def _angle(a, b):
    return float(np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b)))


def _quaternion_matrix(q):
    return rp.quaternion_matrix(np.asarray(q, dtype=np.float64))


def _reference(table, patches, triangles, slots, body_poses, object_poses):
    """(d, theta) of every used row by brute force, in float64: d to the region's patch triangles, theta between the
    body-fixed facing direction (world) and the reversed object normal (world)."""
    out_d = np.full((len(slots), table.points.shape[1]), np.inf)
    out_a = np.zeros_like(out_d)
    for n, s in enumerate(slots.tolist()):
        ro = _quaternion_matrix(object_poses[n, 3:].double().numpy())
        for k in range(table.points.shape[1]):
            if not bool(patches.used[s, k]):
                continue
            b = int(patches.body[s, k])
            start, count = patches.spans[s, k].tolist()
            ids = patches.indices[start:start + count].long().numpy()
            world = ro @ table.points[s, k].double().numpy() + object_poses[n, :3].double().numpy()
            rb = _quaternion_matrix(body_poses[n, b, 3:].double().numpy())
            local = rb.T @ (world - body_poses[n, b, :3].double().numpy())
            out_d[n, k] = min(np.linalg.norm(local - _closest(local, t)) for t in triangles[ids].double().numpy())
            out_a[n, k] = _angle(rb @ patches.facing[s, k].double().numpy(), -(ro @ table.normals[s, k].double().numpy()))
    return out_d, out_a


def _random_poses(n, generator, spread=0.02):
    poses = torch.zeros(n, len(DISTANCE.body_names), 7)
    poses[..., :3] = spread * torch.randn(n, len(DISTANCE.body_names), 3, generator=generator)
    q = torch.randn(n, len(DISTANCE.body_names), 4, generator=generator)
    poses[..., 3:] = q / q.norm(dim=-1, keepdim=True)
    obj = torch.zeros(n, 7)
    obj[:, :3] = 0.02 * torch.randn(n, 3, generator=generator)
    q = torch.randn(n, 4, generator=generator)
    obj[:, 3:] = q / q.norm(dim=-1, keepdim=True)
    return poses, obj


def _axis_angle_xyzw(axis, angle):
    axis = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    return torch.tensor([*(math.sin(angle / 2) * axis), math.cos(angle / 2)], dtype=torch.float32)


# -- a synthetic body ---------------------------------------------------------------------------------------------------
def _grid(size=0.04, step=0.004):
    """A flat square in the z = 0 plane of its body frame, outward normal +z, two triangles per cell."""
    triangles = []
    for i in range(int(round(size / step))):
        for j in range(int(round(size / step))):
            x, y = i * step - size / 2, j * step - size / 2
            a, b, c, d = (np.array(v) for v in ([x, y, 0], [x + step, y, 0], [x + step, y + step, 0], [x, y + step, 0]))
            triangles += [[a, b, c], [a, c, d]]
    return np.asarray(triangles), np.tile([0.0, 0.0, 1.0], (len(triangles), 1))


def test_the_patch_of_a_synthetic_body_is_every_triangle_within_the_radius_of_the_closest_point():
    triangles, _ = _grid()
    point = np.array([0.0013, -0.0021, 0.0035])                          # 3.5 mm above the plane
    x, k, distance, patch = rp.hand_patch(triangles, point)
    np.testing.assert_allclose(x, [0.0013, -0.0021, 0.0], atol=1e-12)
    assert distance == pytest.approx(0.0035, abs=1e-12)
    assert np.linalg.norm(_closest(x, triangles[k]) - x) < 1e-12          # the containing triangle
    expected = [i for i, t in enumerate(triangles) if np.linalg.norm(_closest(x, t) - x) <= rp.PATCH_RADIUS_M]
    assert patch == expected and k in patch
    assert 0 < len(patch) < len(triangles)
    far = [i for i in range(len(triangles)) if i not in patch]
    assert all(np.linalg.norm(_closest(x, triangles[i]) - x) > rp.PATCH_RADIUS_M for i in far)
    # A tiny radius keeps the containing triangle (and only the triangles touching x).
    _, k, _, small = rp.hand_patch(triangles, point, radius=1e-9)
    assert k in small and len(small) <= 2


def test_x_r_lies_on_the_allowed_surface_and_the_patch_still_takes_every_accepted_triangle():
    # Only the half x > 0 may carry x_r (the pad's palmar faces in the real build); the point sits above x < 0.
    triangles, _ = _grid()
    centres = triangles.mean(1)
    allowed = centres[:, 0] > 0
    point = np.array([-0.006, 0.001, 0.002])
    x, k, distance, patch = rp.hand_patch(triangles, point, surface=allowed)
    assert allowed[k] and x[0] == pytest.approx(0.0, abs=1e-12)           # the nearest point of the allowed half
    assert distance == pytest.approx(math.hypot(0.006, 0.002), abs=1e-12)
    assert any(not allowed[i] for i in patch)                             # the patch is not limited to the surface
    with pytest.raises(ValueError):
        rp.hand_patch(triangles, point, surface=np.zeros(len(triangles), dtype=bool))


def test_closest_points_match_the_brute_force_on_faces_edges_and_vertices():
    rng = np.random.default_rng(0)
    triangles = rng.normal(size=(40, 3, 3)) * 0.01
    for point in rng.normal(size=(30, 3)) * 0.02:
        d, q = rp.closest_points(point, triangles)
        expected = [_closest(point, t) for t in triangles]
        np.testing.assert_allclose(q, expected, atol=1e-12)
        np.testing.assert_allclose(d, np.linalg.norm(np.asarray(expected) - point, axis=1), atol=1e-12)


def test_the_reported_mesh_angle_at_a_shared_edge_takes_the_best_facing_of_its_triangles():
    s, c = math.sin(math.radians(30)), math.cos(math.radians(30))
    left = np.array([[-0.01, 0, 0], [0.01, 0, 0], [0.0, -0.01 * c, -0.01 * s]])
    right = np.array([[-0.01, 0, 0], [0.01, 0, 0], [0.0, 0.01 * c, -0.01 * s]])
    normals = np.array([[0.0, -s, c], [0.0, s, c]])
    distances, _ = rp.closest_points(np.array([0.0, 0.0, 0.005]), np.stack((left, right)))
    k, angle = rp.facing_angle(distances, normals, np.array([0.0, s, c]))
    assert k == 1 and angle == pytest.approx(0.0, abs=1e-7)
    k, angle = rp.facing_angle(distances + np.array([0.0, 1e-5]), normals, np.array([0.0, s, c]))
    assert k == 0 and math.degrees(angle) == pytest.approx(60.0)


def test_regions_are_complete_link_on_one_body():
    points = [np.array([0.0, 0, 0]), np.array([0.008, 0, 0]), np.array([0.016, 0, 0]), np.array([0.001, 0, 0])]
    assert rp.complete_link_regions(["a"] * 4, points) == [[0, 1, 3], [2]]
    assert rp.complete_link_regions(["a", "b", "a", "a"], points) == [[0, 3], [1], [2]]


def test_the_region_choice_is_distal_first_then_nearest_the_pad_then_more_rows_then_distance():
    def region(rank, pad, rows, distance):
        return {"rank": rank, "pad_centre_distance_mm": pad, "rows": list(range(rows)), "mean_distance_mm": distance}
    assert rp.choose_region([region(2, 1.0, 3, 0.1), region(0, 30.0, 1, 1.9)]) == 1       # the pad beats a nearer PP
    assert rp.choose_region([region(0, 6.0, 2, 0.1), region(0, 5.0, 1, 1.9)]) == 1       # same level: nearer the pad
    assert rp.choose_region([region(1, 5.0, 1, 0.1), region(1, 5.0, 2, 1.9)]) == 1       # then more rows
    assert rp.choose_region([region(1, 5.0, 2, 0.9), region(1, 5.0, 2, 0.3)]) == 1       # then distance
    ranks = {name: rp.distal_rank(name, next(f for f, finger in enumerate(rc.FINGERS) if f"_{finger}_" in name))
             for name in DISTANCE.body_names}
    assert ranks["right_thumb_DP"] == 0
    assert ranks["right_thumb_PP"] < ranks["right_thumb_MC"]
    assert (ranks["right_index_DP"], ranks["right_index_MP"], ranks["right_index_PP"], ranks["right_index_MCP_VL"]) \
        == (0, 1, 2, 3) and ranks["right_pinky_MC"] == 4


# -- the per-TargetSet tables (the merge with the 60 Hz line, 2026-11-17) ---------------------------------------------
def _patches(metadata, members, table, digest):
    return rc.ReferencePatches(metadata, members, table, DISTANCE.body_names, DISTANCE.ranges,
                               pad_faces=DISTANCE.pad_faces, table_digest=digest)


def test_each_target_set_reads_its_own_patch_table_built_from_its_own_reference_table():
    assert rp.patch_table_path(DEFAULT_TARGET_SET).parent == load(DEFAULT_TARGET_SET).derived_directory
    pilot_path = resolve("newton_pilot100x10_v3mass")
    pilot_metadata, pilot_members, pilot_digest = rc.read_reference_patches(pilot_path)
    pilot_table_payload, pilot_table_digest = read_reference_table(pilot_path)
    assert pilot_digest != PATCHES_DIGEST
    assert pilot_metadata["reference_table_digest"] == pilot_table_digest
    assert pilot_metadata["provenance"]["target_set_digest"] == pilot_table_payload["target_set"]
    assert len(pilot_members["target_ids"]) == len(pilot_table_payload["targets"]) == 1000
    # Its own table loads (every validated finger has its one region) ...
    pilot_table = rc.ReferenceTable(pilot_table_payload, DISTANCE.body_names)
    rc.load_reference_patches(pilot_table, DISTANCE, pilot_table_digest, pilot_path)
    # ... another set's table is refused on either side.
    with pytest.raises(ValueError):
        _patches(pilot_metadata, pilot_members, TABLE, TABLE_DIGEST)
    with pytest.raises(ValueError):
        _patches(METADATA, MEMBERS, pilot_table, pilot_table_digest)


def test_the_contract_records_the_run_target_sets_own_patch_table():
    from isaaclab.managers import RewardTermCfg

    def contract(target_set):
        events = SimpleNamespace(reset_scene=SimpleNamespace(params={"target_set_path": str(resolve(target_set))}))
        term = RewardTermCfg(func=rc.ReferenceContactGuidance, weight=1.0,
                             params={"scope": "practice_through_final"})
        env = SimpleNamespace(cfg=SimpleNamespace(events=events, rewards=SimpleNamespace(
            reference_contact_auxiliary=term)))
        return rc.reference_contact_contract(env)

    default, pilot = contract(DEFAULT_TARGET_SET), contract("newton_pilot100x10_v3mass")
    assert default["kept_endpoint"]["patches_digest"] == PATCHES_DIGEST
    assert pilot["kept_endpoint"]["patches_digest"] == rc.read_reference_patches(resolve("newton_pilot100x10_v3mass"))[2]
    assert pilot["table_digest"] != default["table_digest"]


def test_a_target_set_without_its_own_patch_table_refuses_to_load():
    # The 16-target h22_s011 set has no derived inputs at all (the Kestrel default is h22_s011_contact).
    with pytest.raises(FileNotFoundError, match="reference_contact_patch_arrays"):
        rc.read_reference_patches(resolve("h22_s011"))


# -- the patch table --------------------------------------------------------------------------------------------------
def test_the_patch_table_is_bound_to_the_reference_table_and_the_geometry():
    assert METADATA["schema"] == rc.PATCH_SCHEMA == "reference_contact_patches_v5"
    assert METADATA["patch_radius_m"] == rc.PATCH_RADIUS_M == 0.010
    assert METADATA["reference_table_digest"] == TABLE_DIGEST
    assert METADATA["provenance"]["target_set_digest"] == TABLE_PAYLOAD["target_set"]
    assert METADATA["geometry_sha256"] == rc._sha256(ANNOTATION_PATH)
    for change in ({"patch_radius_m": 0.02}, {"reference_table_digest": "0" * 64},
                   {"schema": "reference_contact_patches_v4"}):
        with pytest.raises(ValueError):
            _patches({**METADATA, **change}, MEMBERS, TABLE, TABLE_DIGEST)
    with pytest.raises(ValueError):                                       # laid on another TargetSet's table
        _patches(METADATA, MEMBERS, TABLE, "0" * 64)

    def changed(name, edit):
        members = {key: np.array(value) for key, value in MEMBERS.items()}
        edit(members[name])
        return members

    def other_finger(finger_id):                                          # a validated finger without its region
        finger_id[0] = (int(finger_id[0]) + 1) % 5

    def skew(facing):                                                     # a facing direction that is not unit
        facing[int(MEMBERS["used_rows"][0])] = [0.0, 0.0, 2.0]

    for name, edit in (("finger_id", other_finger), ("row_facing", skew)):
        with pytest.raises(ValueError):
            _patches(METADATA, changed(name, edit), TABLE, TABLE_DIGEST)
    with pytest.raises(ValueError, match="Unsupported"):                  # a member missing
        _patches(METADATA, {key: value for key, value in MEMBERS.items() if key != "used_rows"}, TABLE, TABLE_DIGEST)


def _reference_frames(target):
    """float64 link frames (object frame) of a target's reference grasp - reference_patches.build_default's."""
    from manipulation.robots.h22_kinematics import H22_ROOT_LINK_NAME, H22_URDF_PATH

    from manipulation.tasks.kestrel.core.targets.target_set import load as load_target_set

    if not H22_URDF_PATH.exists():
        pytest.skip("the h22_wave submodule (deployment URDF) is not checked out")
    target_set = load_target_set(DEFAULT_TARGET_SET)
    s = target_set.arrays["target_id"].tolist().index(target)
    return rp.link_transforms(H22_URDF_PATH, H22_ROOT_LINK_NAME, target_set.arrays["palm_position_object_m"][s],
                              target_set.arrays["palm_quaternion_object_xyzw"][s],
                              dict(zip(target_set.metadata["joint_names"], target_set.arrays["hand_q_rad"][s].tolist())))


def test_fingertip_rows_are_on_the_pad_palmar_faces_and_other_rows_on_their_own_link():
    # v3 rows (a448410) carry no per-body eligibility or accepted distance: a non-fingertip row is on its own link (its
    # only body; under the 11-04 table the same link as its eligible alias), and the pad's whole-surface distance is
    # computed here at the reference grasp.
    for i, entry in enumerate(PAYLOAD["targets"]):
        contacts = TABLE_PAYLOAD["targets"][i]["contacts"]
        frames = _reference_frames(entry["target_id"])
        for row in entry["rows"]:
            contact = contacts[row["row"]]
            triangles, _, palmar, pad = GEOMETRY[row["body"]]
            x = np.asarray(row["point_body_m"])
            on = [k for k in range(len(triangles)) if np.linalg.norm(_closest(x, triangles[k]) - x) < 1e-9]
            assert row["body"] == contact["link"]                         # every row on its own link (the DP carries its pad)
            if contact["link"].endswith("_DP"):
                assert any(palmar[k] and pad[k] for k in on)              # x_r on a palmar face of the pad
                # Never nearer than the pad's whole accepted surface (palmar + side) at the reference grasp.
                frame = frames[row["body"]]
                local = frame[:3, :3].T @ (np.asarray(contact["point_object"]) - frame[:3, 3])
                whole = min(np.linalg.norm(_closest(local, tri) - local) for tri in triangles[pad]) * 1000.0
                assert row["distance_mm"] >= whole - 1e-6
                assert row["rim"] == (row["distance_mm"] > 1000.0 * rp.RIM_DISTANCE_M)
            else:
                assert not row["rim"]
            assert on and row["reference_distance_mm"] <= row["distance_mm"] + 1e-6
            assert np.linalg.norm(row["facing_body"]) == pytest.approx(1.0, abs=1e-9)
    # The rows past the 5 mm rim flag (listed in the notes, still built; 312's thumb row 1 is unused).
    assert [(t["target_id"], r["row"]) for t in PAYLOAD["targets"] for r in t["rows"] if r["rim"]] == [(312, 1), (313, 4)]


def test_every_validated_reference_finger_keeps_one_region_on_one_body():
    for i, target in enumerate(TABLE.target_ids.tolist()):
        entry = next(t for t in PAYLOAD["targets"] if t["target_id"] == target)
        assert {f["finger"] for f in entry["fingers"]} == {f for f in range(5) if TABLE.finger_mask[i, f]}
        assert {int(j) for j in torch.nonzero(PATCHES.used[i]).flatten()} == {j for f in entry["fingers"]
                                                                              for j in f["rows_used"]}
        for finger in entry["fingers"]:
            region = finger["regions"][finger["chosen_region"]]
            assert all(r["rank"] >= region["rank"] for r in finger["regions"])   # the most distal body
            used = [row for row in entry["rows"] if row["row"] in finger["rows_used"]]
            assert all(row["body"] == finger["body"] for row in used)
            for a in used:
                for b in used:
                    assert np.linalg.norm(np.subtract(a["point_body_m"], b["point_body_m"])) <= rc.PATCH_RADIUS_M
            assert set(finger["patch"]) == set().union(*(row["patch"] for row in used))


def test_the_chosen_regions_of_the_current_table():
    regions = {(t["target_id"], rc.FINGERS[f["finger"]]): (f["body"], f["rows_used"], f["rows_unused"])
               for t in PAYLOAD["targets"] for f in t["fingers"]}
    # The v3 rows (a448410; impl_main0v3/NOTES.md lists every finger against the 11-04 table's regions) on the pad of
    # the DP frame (palmar annotation schema 3: a fingertip region is on its DP body, its patch on the pad faces).
    assert regions[(111, "thumb")] == ("right_thumb_DP", [0, 1], [])
    assert regions[(112, "index")] == ("right_index_DP", [1, 2], [])
    assert regions[(112, "middle")] == ("right_middle_DP", [3, 4], [])
    assert regions[(112, "ring")] == ("right_ring_MP", [5, 6], [])           # v3: the ring's MP rows are validated
    assert regions[(113, "thumb")] == ("right_thumb_DP", [0, 1], [])
    assert regions[(113, "ring")] == ("right_ring_MP", [4, 5], [])
    assert regions[(212, "index")] == ("right_index_DP", [1], [])            # v3: 212 is covered
    assert regions[(213, "index")] == ("right_index_DP", [1], [0])           # v3: a DP row, the distal body first
    assert regions[(213, "middle")] == ("right_middle_DP", [4], [2, 3])
    assert regions[(214, "middle")] == ("right_middle_DP", [9], [7, 8])
    assert regions[(312, "thumb")] == ("right_thumb_DP", [2], [1])           # two pad regions: nearest the pad centre
    assert regions[(313, "middle")] == ("right_middle_DP", [2, 3], [])       # schema 3's pad: one region of both rows
    assert regions[(402, "thumb")] == ("right_thumb_DP", [2], [0, 1])
    assert regions[(404, "pinky")] == ("right_pinky_DP", [5], [])
    # Every chosen fingertip region's patch is on its pad (no rigid DP shell face); the only regions off a DP are 112 /
    # 113's ring MP.
    assert all(GEOMETRY[body][3][finger["patch"]].all() for t in PAYLOAD["targets"] for finger in t["fingers"]
               for body in [finger["body"]] if body.endswith("_DP"))
    assert sorted(k for k, (body, _, _) in regions.items() if not body.endswith("_DP")) == [(112, "ring"), (113, "ring")]
    assert sum(len(r[2]) for r in regions.values()) == 28
    assert {t: n for t, n in PATCHES.rows_unused.items() if n} == {114: 2, 213: 3, 214: 10, 311: 7, 312: 1, 313: 1,
                                                                    401: 1, 402: 2, 403: 1}


def test_the_patch_table_rebuilds_from_the_target_set_and_the_urdf():
    """The file is the producer's arrays of the rebuild (patch_arrays of build_for's payload), member for member."""
    from manipulation.robots.h22_kinematics import H22_URDF_PATH

    from manipulation.tasks.kestrel.core.targets.stored_arrays import stored_arrays_equal

    if not H22_URDF_PATH.exists():
        pytest.skip("the h22_wave submodule (deployment URDF) is not checked out")
    assert stored_arrays_equal(rp.patch_table_path(DEFAULT_TARGET_SET), rp.patch_arrays(PAYLOAD))


# -- the per-row kernel -----------------------------------------------------------------------------------------------
def _synthetic(facing=(0.0, 0.0, -1.0)):
    """One target, two rows on one synthetic flat body (the grid), both used, the whole grid as their patch; the rows'
    object normals are +z and their calibrated facing direction is ``facing`` in the body frame (default -z: the
    reversed object normal at the identity body and object poses)."""
    triangles, _ = _grid()
    table = SimpleNamespace(points=torch.tensor([[[0.0, 0.0, 0.0], [0.005, 0.0, 0.0]]]),
                            normals=torch.tensor([[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]]))
    count = len(triangles)
    patches = SimpleNamespace(used=torch.tensor([[True, True]]), body=torch.tensor([[0, 0]]),
                              facing=torch.tensor([[facing, facing]], dtype=torch.float32),
                              spans=torch.tensor([[[0, count], [0, count]]], dtype=torch.int32),
                              indices=torch.arange(count, dtype=torch.int32),
                              padded=torch.arange(count, dtype=torch.int32).expand(1, 2, count).contiguous())
    return table, patches, torch.tensor(triangles, dtype=torch.float32)


PATHS = {"torch": rc.patch_distance_angles_torch, "warp": rc.patch_distance_angles_warp}


@pytest.mark.parametrize("path", sorted(PATHS))
def test_the_facing_angle_is_0_when_calibrated_pi_turned_away_and_the_rotation_angle_in_between(path):
    run = PATHS[path]
    # The object normal is +z, so -n = -z; the calibrated facing h* = -z in the body frame: theta = 0 at the identity.
    table, patches, triangles = _synthetic()
    obj = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    body = torch.zeros(1, 1, 7)
    body[0, 0, :3] = torch.tensor([0.0, 0.0, -0.003])
    body[0, 0, 6] = 1.0
    d, a = run(table, patches, triangles, torch.tensor([0]), body, obj)
    torch.testing.assert_close(d, torch.tensor([[0.003, 0.003]]), atol=1e-7, rtol=0)
    assert a.abs().max().item() < 1e-6
    # Rotating the body by alpha about an axis perpendicular to h* gives theta = alpha (x and y axes; 180 deg = pi).
    for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0)):
        for alpha in (0.1, 0.7, math.pi / 2, 2.5, math.pi):
            body[0, 0, 3:] = _axis_angle_xyzw(axis, alpha)
            _, a = run(table, patches, triangles, torch.tensor([0]), body, obj)
            torch.testing.assert_close(a, torch.full((1, 2), alpha), atol=2e-6, rtol=0)
    # A rotation about h* itself leaves the angle at 0; rotating the object instead tilts -n the same way.
    body[0, 0, 3:] = _axis_angle_xyzw((0.0, 0.0, 1.0), 1.3)
    _, a = run(table, patches, triangles, torch.tensor([0]), body, obj)
    assert a.abs().max().item() < 1e-6
    body[0, 0, 3:] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    obj[0, 3:] = _axis_angle_xyzw((0.0, 1.0, 0.0), 0.4)
    _, a = run(table, patches, triangles, torch.tensor([0]), body, obj)
    torch.testing.assert_close(a, torch.full((1, 2), 0.4), atol=2e-6, rtol=0)
    # An unused row reads +inf / 0.
    patches.used[0, 1] = False
    patches.body[0, 1] = -1
    d, a = run(table, patches, triangles, torch.tensor([0]), body, obj)
    assert torch.isinf(d[0, 1]) and a[0, 1].item() == 0.0


@pytest.mark.parametrize("path", sorted(PATHS))
def test_the_facing_angle_does_not_depend_on_the_patch_triangles(path):
    run = PATHS[path]
    table, patches, triangles = _synthetic(facing=(0.6, 0.0, -0.8))
    rng = torch.Generator().manual_seed(3)
    body = torch.zeros(1, 1, 7)
    body[0, 0, :3] = 0.01 * torch.randn(3, generator=rng)
    q = torch.randn(4, generator=rng)
    body[0, 0, 3:] = q / q.norm()
    obj = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    d0, a0 = run(table, patches, triangles, torch.tensor([0]), body, obj)
    # Other triangles (a shifted, tilted grid) and a smaller patch: the distance changes, the angle does not.
    moved = triangles.clone() @ torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.8, 0.6], [0.0, -0.6, 0.8]]) + 0.004
    patches.spans[0, :, 1] = 7
    patches.padded[0, :, 7:] = -1
    d1, a1 = run(table, patches, moved, torch.tensor([0]), body, obj)
    assert not torch.allclose(d0, d1) and torch.equal(a0, a1)


@pytest.mark.parametrize("path", sorted(PATHS))
def test_the_patch_kernel_matches_the_brute_force_on_the_real_table_at_random_poses(path):
    run = PATHS[path]
    rng = torch.Generator().manual_seed(11)
    targets = (111, 112, 113, 213, 214, 311, 402, 404)
    slots = torch.tensor([TABLE.target_ids.tolist().index(t) for t in targets])
    poses, obj = _random_poses(len(targets), rng)
    d, a = run(TABLE, PATCHES, DISTANCE.triangles, slots, poses, obj)
    ref_d, ref_a = _reference(TABLE, PATCHES, DISTANCE.triangles, slots, poses, obj)
    used = PATCHES.used[slots]
    assert torch.equal(torch.isinf(d), ~used) and used.sum() >= 8
    np.testing.assert_allclose(d[used].numpy(), ref_d[used.numpy()], atol=2e-6, rtol=1e-5)
    np.testing.assert_allclose(a[used].numpy(), ref_a[used.numpy()], atol=2e-5)
    assert (a[used] >= 0).all() and (a[used] <= math.pi).all() and (a[~used] == 0).all()


def test_the_warp_kernel_and_the_torch_path_agree():
    rng = torch.Generator().manual_seed(5)
    slots = torch.randint(0, len(TABLE.target_ids), (64,), generator=rng)
    poses, obj = _random_poses(64, rng, spread=0.01)
    args = (TABLE, PATCHES, DISTANCE.triangles, slots, poses, obj)
    d_t, a_t = rc.patch_distance_angles_torch(*args)
    d_w, a_w = rc.patch_distance_angles_warp(*args)
    used = PATCHES.used[slots]
    assert torch.equal(torch.isinf(d_w), torch.isinf(d_t))
    torch.testing.assert_close(d_w[used], d_t[used], atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(a_w[used], a_t[used], atol=2e-5, rtol=0)
    score = rc.ReferencePatchScore(DISTANCE, PATCHES)                      # CPU -> the torch path
    assert all(torch.equal(x, y) for x, y in zip(score(TABLE, slots, poses, obj), (d_t, a_t)))


def _reference_grasp_poses():
    from manipulation.robots.h22_kinematics import H22_ROOT_LINK_NAME, H22_URDF_PATH

    from manipulation.tasks.kestrel.core.targets.defaults import DEFAULT_TARGET_SET
    from manipulation.tasks.kestrel.core.targets.target_set import load as load_target_set

    if not H22_URDF_PATH.exists():
        pytest.skip("the h22_wave submodule (deployment URDF) is not checked out")
    target_set = load_target_set(DEFAULT_TARGET_SET)
    names = list(target_set.metadata["joint_names"])
    ids = TABLE.target_ids.tolist()
    poses = torch.zeros(len(ids), len(DISTANCE.body_names), 7)
    for i, target in enumerate(ids):
        s = target_set.arrays["target_id"].tolist().index(target)
        frames = rp.link_transforms(H22_URDF_PATH, H22_ROOT_LINK_NAME,
                                    target_set.arrays["palm_position_object_m"][s],
                                    target_set.arrays["palm_quaternion_object_xyzw"][s],
                                    dict(zip(names, target_set.arrays["hand_q_rad"][s].tolist())))
        for b, body in enumerate(DISTANCE.body_names):
            m = frames[body][:3, :3]
            w = math.sqrt(max(0.0, 1 + np.trace(m))) / 2
            q = np.array([math.copysign(math.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2, m[2, 1] - m[1, 2]),
                          math.copysign(math.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2, m[0, 2] - m[2, 0]),
                          math.copysign(math.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2, m[1, 0] - m[0, 1]), w])
            poses[i, b, :3], poses[i, b, 3:] = torch.tensor(frames[body][:3, 3]), torch.tensor(q / np.linalg.norm(q))
    obj = torch.zeros(len(ids), 7)
    obj[:, 6] = 1.0
    return poses, obj


@pytest.mark.parametrize("path", sorted(PATHS))
def test_at_the_reference_grasp_every_used_row_faces_exactly_and_reads_its_built_distance(path):
    poses, obj = _reference_grasp_poses()
    ids = TABLE.target_ids.tolist()
    d, a = PATHS[path](TABLE, PATCHES, DISTANCE.triangles, torch.arange(len(ids)), poses, obj)
    assert a[PATCHES.used].abs().max().item() < 1e-4                    # theta = 0 at the reference grasp, every row
    for i, target in enumerate(PAYLOAD["targets"]):
        for row in target["rows"]:
            if row["used"]:
                assert 1000.0 * d[i, row["row"]].item() == pytest.approx(row["reference_distance_mm"], abs=2e-3)
    h, q, present, d_f, _ = rc.patch_quality(d, a, TABLE.fingers, PATCHES.used, torch.full((len(ids),), 0.01))
    covered = TABLE.covered
    # 4 h at the reference grasp is limited by the patch distances only: q_f = mean over the region of l / (l + d_r).
    index = TABLE.fingers.clamp(0, 4)
    sums = torch.zeros(len(ids), 5).scatter_add_(1, index, torch.where(PATCHES.used, 0.01 / (0.01 + d), 0.0))
    counts = torch.zeros(len(ids), 5).scatter_add_(1, index, PATCHES.used.float())
    torch.testing.assert_close(q, torch.where(present, sums / counts.clamp_min(1.0), 0.0), atol=1e-5, rtol=0)
    assert (h[covered] > 0.635).all() and (h[~covered] == 0).all()       # schema 3: 313 4h = 2.557, 112 2.639

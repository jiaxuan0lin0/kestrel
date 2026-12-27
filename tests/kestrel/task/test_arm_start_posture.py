"""The reset's near-start posture rule (core/mdp/arm_start_posture.py, Warp CPU) is the published table's acceptance rule:
the generator's plane and arm-object clauses (scripts/kestrel/task/derive_arm_starts.py) and the
user's posture clauses r1, r2, r4, r5 as the union of the S2 and the Rev-D-equivalent evaluation
(logs/analysis/fr3_s2mount_20261201/posture.py, posture_revd.py: the generator's float16 labels of the solved arm, the
palm target's flange on both mounts). Checked clause by clause against that reference - the generator's own
ArmGeometry labels and arm_object_clear - on random joints, palm targets near the solved palm, table heights and object
placements with both outcomes of every clause; a case within float rounding of a clause's float16 decision is left
out."""

from __future__ import annotations

import numpy as np
import torch

from manipulation.robots import fr3_h22_geometry as geometry
from manipulation.robots.fr3_h22_cfg import FR3_BASE_POSITION_M
from manipulation.tasks.kestrel.core.mdp import arm_starts as starts
from manipulation.tasks.kestrel.core.mdp.arm_start_posture import (
    PLANE_TOLERANCE_M, R1_REACH_PHI_DEG, R2_APPROACH_XY, R2_REACH_PHI_DEG, R2_WRIST_BEHIND_M, R4_FLANGE_FACING,
    R5_LINK7_BELOW_PALM_M, REVD_MOUNT_ARGS, RULE_BITS, NearStartPosture)


def _box(size, rng):
    corners = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
    return corners * size + rng.uniform(-0.01, 0.01, 3)


def _matrix(q):
    x, y, z, w = (q / q.norm(dim=-1, keepdim=True)).unbind(-1)
    return torch.stack((torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)), -1),
                        torch.stack((2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)), -1),
                        torch.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1)), 1)


def _reference_bits(values, scale=1.0):
    """The published clauses (posture.py and posture_revd.py's union, the reviewer's reset_rules.py form) from the raw
    float32 values, each label value scaled by ``scale`` before its float16 rounding."""
    label = lambda name: (values[name] * scale).half().float()  # noqa: E731
    phi, axy, behind, low, j7 = (label(k) for k in ("phi", "approach_xy", "behind", "low", "j7"))
    behind_revd = behind + values["revd_shift"] * scale
    plane = (values["low"] * scale < -PLANE_TOLERANCE_M) | (low < -PLANE_TOLERANCE_M)
    r1 = phi >= R1_REACH_PHI_DEG
    r2 = (axy >= R2_APPROACH_XY) & (phi >= R2_REACH_PHI_DEG) & ((behind >= R2_WRIST_BEHIND_M)
                                                                 | (behind_revd >= R2_WRIST_BEHIND_M))
    r4 = (values["facing_s2"] * scale > R4_FLANGE_FACING) | (values["facing_revd"] * scale > R4_FLANGE_FACING)
    r5 = (j7 < R5_LINK7_BELOW_PALM_M) | (values["j7_revd"] * scale < R5_LINK7_BELOW_PALM_M)
    return {"plane": plane, "r1": r1, "r2": r2, "r4": r4, "r5": r5}


def test_the_reset_posture_rule_is_the_published_rule(tmp_path):
    from scripts.kestrel.task.derive_arm_starts import (POSTURE_LABELS, ArmGeometry,
                                                         arm_object_clear)

    rng = np.random.default_rng(11)
    torch.manual_seed(11)
    # Two objects: two box pieces and one.
    objects = [[_box(np.array([0.08, 0.05, 0.06]), rng), _box(np.array([0.04, 0.09, 0.05]), rng)],
               [_box(np.array([0.10, 0.07, 0.04]), rng)]]
    paths = []
    for k, pieces in enumerate(objects):
        path = tmp_path / f"object{k}.npz"
        np.savez(path, piece_points_m=np.concatenate(pieces), piece_sizes=np.array([len(p) for p in pieces]))
        paths.append(str(path))
    posture = NearStartPosture(paths, starts.cell_kinematics("cpu").chain, "cpu")
    count = 2048
    limits = torch.tensor(geometry.FR3_JOINT_LIMITS_RAD, dtype=torch.float32)
    q = limits[:, 0] + (limits[:, 1] - limits[:, 0]) * torch.rand(count, 7)
    offset = (torch.rand(count) * 2.0 - 1.0) * 0.01
    slot = torch.randint(0, 2, (count,))
    arm = ArmGeometry("cpu")
    rotations, positions = arm.frames(q)
    # The palm target: the solved palm moved by up to 2 mm and turned by up to 1 deg (the IK's tolerance).
    r8, p8 = rotations[:, 7], positions[:, 7]
    palm_solved = p8 + torch.einsum("nij,j->ni", r8, arm.mount_t)
    turn = torch.randn(count, 3)
    turn = turn / turn.norm(dim=-1, keepdim=True) * torch.rand(count, 1) * np.radians(1.0)
    from isaaclab.utils.math import matrix_from_quat, quat_from_angle_axis, quat_from_matrix, quat_mul

    palm_quaternion_solved = quat_from_matrix(r8 @ arm.mount_r)  # xyzw (this Isaac Lab's convention)
    palm_quaternion = quat_mul(quat_from_angle_axis(turn.norm(dim=-1), turn / turn.norm(dim=-1, keepdim=True)),
                               palm_quaternion_solved)
    palm_position = palm_solved + torch.randn(count, 3) * 0.001
    # Each object near one of links 2..6, turned at random: both outcomes of the arm-object clause.
    object_position = positions[torch.arange(count), torch.randint(1, 6, (count,))] + torch.randn(count, 3) * 0.07
    object_quaternion = torch.randn(count, 4)
    object_quaternion = object_quaternion / object_quaternion.norm(dim=-1, keepdim=True)
    bits = posture.check(q, offset, object_position, object_quaternion, slot, palm_position, palm_quaternion).numpy()
    # The reference values: the generator's labels of the solved arm, the palm target's flange on the two mounts.
    labels = arm.posture_labels(q, rotations, positions, palm_position, palm_quaternion, object_position)
    index = POSTURE_LABELS.index
    rot8 = matrix_from_quat(palm_quaternion) @ arm.mount_r.T
    revd_t = torch.tensor(geometry._tilted_mount(*REVD_MOUNT_ARGS)[1], dtype=torch.float32)
    s2 = palm_position - rot8 @ arm.mount_t
    revd = palm_position - rot8 @ revd_t
    length = lambda a: a[:, :2].norm(dim=1)  # noqa: E731
    facing = lambda a: (rot8[:, :2, 1] * a[:, :2] / length(a).clamp_min(1e-9)[:, None]).sum(1)  # noqa: E731
    values = {"phi": labels[:, index("reach_phi_deg")], "approach_xy": labels[:, index("approach_xy")],
              "behind": labels[:, index("wrist_behind_m")], "low": labels[:, index("lowest_plane_link_m")] - offset,
              "j7": labels[:, index("j7_origin_above_palm_m")], "revd_shift": length(revd) - length(s2),
              "facing_s2": facing(s2), "facing_revd": facing(revd),
              "j7_revd": revd[:, 2] - rot8[:, 2, 2] * geometry.FR3_FLANGE_OFFSET_M - palm_position[:, 2]}
    reference = _reference_bits(values)
    marginal = torch.zeros(count, dtype=torch.bool)
    for scale in (1.0 - 2e-5, 1.0 + 2e-5):
        moved = _reference_bits(values, scale)
        for name in reference:
            marginal |= moved[name] != reference[name]
    keep = ~marginal.numpy()
    assert keep.mean() > 0.99
    for name, decided in reference.items():
        decided = decided.numpy()
        # Both outcomes of every clause.
        assert 0.01 < decided.mean() < 0.99, name
        assert np.array_equal((bits & RULE_BITS[name] != 0)[keep], decided[keep]), name
    # The arm-object clause where every other one holds: the generator's arm_object_clear.
    others = (bits & ~RULE_BITS["arm_object"]) == 0
    rotation = torch.tensor(np.stack([_matrix(v[None])[0].numpy() for v in object_quaternion]))
    clear = arm_object_clear([{"pieces": pieces} for pieces in objects], arm, (rotations, positions), slot, rotation,
                             object_position, "cpu").numpy()
    assert 5 < (others & ~clear).sum() and 5 < (others & clear).sum()
    assert np.array_equal((bits & RULE_BITS["arm_object"] != 0)[others], ~clear[others])
    assert FR3_BASE_POSITION_M[2] - starts.ARM_CELL_TABLE_TOP_M == -posture.top_m

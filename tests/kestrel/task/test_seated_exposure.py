"""The reference hand's seated exposure per finger (task/guidance/seated_exposure.py; arm 3, the user 11-27):
the per-finger labels of the hull file's bodies and of the subsample (each finger's points are its own bodies'
vertices), the fixed subsample sizes, the Warp function against its float32 torch mirror bit for bit (CPU and CUDA),
both against the float64 count away from the threshold, and the lift invariance; on the real hull file and TargetSet
newton_pilot100x10_restmodes (the cellphone 6080617474 and three clear targets)."""
from __future__ import annotations

import numpy as np
import pytest
import torch
import warp as wp

from manipulation.controllers.fr3_kinematics import COLLISION_HULLS_PATH
from manipulation.robots import H22_JOINT_NAMES
from manipulation.tasks.kestrel.core.mdp.arm_starts import HandKinematics
from manipulation.tasks.kestrel.task.guidance import reference_depth as rd
from manipulation.tasks.kestrel.task.guidance import seated_exposure as se
from tests.kestrel.task.test_reference_depth import CLEAR, PHONE, _targets

wp.init()


@wp.kernel
def _shares(slot: wp.array(dtype=int), objects: wp.array2d(dtype=float), table: wp.array(dtype=float),
            clearance: wp.array(dtype=float), palm_position: wp.array(dtype=wp.vec3),
            palm_quaternion: wp.array(dtype=wp.quat), palm_points: wp.array(dtype=wp.vec3),
            palm_weights: wp.array(dtype=int), finger_points: wp.array(dtype=wp.vec3),
            finger_weights: wp.array(dtype=int), slot_grasp: wp.array(dtype=int), per_finger: int,
            out: wp.array2d(dtype=float)):
    n = wp.tid()
    op = wp.vec3(objects[n, 0], objects[n, 1], objects[n, 2])
    oq = wp.quat(objects[n, 3], objects[n, 4], objects[n, 5], objects[n, 6])
    shares = se.seated_exposure(slot[n], op, oq, table[n], clearance[n], palm_position, palm_quaternion, palm_points,
                                palm_weights, finger_points, finger_weights, slot_grasp, per_finger)
    for j in range(6):
        out[n, j] = shares[j]


def _devices():
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def _points():
    targets = _targets([PHONE, *CLEAR])
    points = rd.reference_hand_points(targets)
    return targets, points, se.exposure_points(targets, points)


def _kernel(device, slot, objects, table, clearance, tables):
    palm_position, palm_quaternion, palm_points, palm_weights, finger_points, finger_weights, slot_grasp = (
        torch.as_tensor(np.ascontiguousarray(value), dtype=dtype).to(device) for value, dtype in zip(tables, (
            torch.float32, torch.float32, torch.float32, torch.int32, torch.float32, torch.int32, torch.int32)))
    out = torch.empty(len(slot), 6, device=device)
    args = [slot.to(device, torch.int32), objects.to(device), table.to(device), clearance.to(device), palm_position,
            palm_quaternion, palm_points, palm_weights, finger_points.reshape(-1, 3), finger_weights.reshape(-1),
            slot_grasp, se.FINGER_POINTS, out]
    dtypes = [arg.type.dtype if hasattr(arg.type, "dtype") else None for arg in _shares.adj.args]
    inputs = [wp.from_torch(value.contiguous(), dtype=dtype) if isinstance(value, torch.Tensor) else value
              for value, dtype in zip(args, dtypes)]
    wp.launch(_shares, dim=len(slot), inputs=inputs, device=str(device))
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    mirror = se.seated_exposure_reference(slot.to(device), objects.to(device), table.to(device), clearance.to(device),
                                          palm_position, palm_quaternion, palm_points, palm_weights,
                                          finger_points.reshape(-1, 3), finger_weights.reshape(-1), slot_grasp,
                                          se.FINGER_POINTS)
    return out.cpu(), mirror.cpu()


def test_the_finger_labels_and_the_subsample():
    """Every hand body but the palm names one finger (thumb 5 bodies: CMC_VL, MC, MCP_VL, PP, DP with its pad; index /
    middle / ring 4; pinky 5), each finger's subsample is FINGER_POINTS of its own bodies' vertices (the nearest of every
    finger's exhaustive points is its own, at distance 0), the palm / tool set PALM_POINTS of the 576 sources; the
    farthest-point allocation is proportional and deterministic."""
    kinematics = HandKinematics(COLLISION_HULLS_PATH, H22_JOINT_NAMES)
    bodies = [name for name in kinematics.bodies if name != rd.PALM_BODY]
    counts = [sum(se.finger_of_body(name) == f for name in bodies) for f in range(5)]
    assert counts == [5, 4, 4, 4, 5] and len(bodies) == 22
    named = ("right_thumb_DP", "right_pinky_MC", "right_ring_DP")
    assert [se.finger_of_body(name) for name in named] == [0, 4, 3]
    with pytest.raises(ValueError):
        se.finger_of_body(rd.PALM_BODY)
    subsets = se.finger_body_subsets(kinematics)
    for f in range(5):
        assert sum(len(index) for _, finger, index, _ in subsets if finger == f) == se.FINGER_POINTS
    assert se.proportional_counts([1496, 858, 766, 2110], 64) == [18, 11, 10, 25]
    assert sum(se.proportional_counts([440, 64, 64, 64, 64, 64, 64, 64, 102], se.PALM_POINTS)) == se.PALM_POINTS
    targets, points, exposure = _points()
    palm, exhaustive = se.exposure_points(targets, points, exhaustive=True)
    sources = len(rd.shared_point_sources_palm())
    assert exposure.palm.shape == (se.PALM_POINTS, 3) and palm.shape == (sources, 3)
    assert np.isin(exposure.palm, palm).all(-1).all()
    assert exposure.fingers.shape == (points.grasp_count, 5, se.FINGER_POINTS, 3)
    # The weights: each finger's sum to its exhaustive vertex count, the palm / tool's to the sources.
    assert exposure.finger_weights.sum(-1).tolist() == [len(finger) for finger in exhaustive[0]]
    assert int(exposure.palm_weights.sum()) == sources and (exposure.finger_weights >= 1).all()
    for g in range(points.grasp_count):
        for f in range(5):
            distance = [np.linalg.norm(exposure.fingers[g, f][:, None] - exhaustive[g][k][None], axis=-1).min(-1)
                        for k in range(5)]
            assert (distance[f] < 1e-12).all() and all((distance[k] > 1e-6).all() for k in range(5) if k != f)
    again = se.exposure_points(targets, points)
    assert np.array_equal(again.fingers, exposure.fingers) and np.array_equal(again.palm, exposure.palm)


def _states(points, count, seed):
    """Random states: object orientations (some not unit), positions, table tops, clearances; an unknown target, a
    degenerate quaternion and a NaN clearance."""
    rng = np.random.default_rng(seed)
    slot = torch.as_tensor(rng.integers(0, len(points.slot_grasp), count))
    slot[0] = -1
    objects = torch.zeros(count, 7)
    objects[:, :3] = torch.as_tensor(rng.normal(scale=0.3, size=(count, 3)), dtype=torch.float32)
    objects[:, 3:] = torch.as_tensor(rng.normal(size=(count, 4)) * rng.uniform(0.5, 2.0, (count, 1)),
                                     dtype=torch.float32)
    objects[1, 3:] = 0.0
    table = torch.as_tensor(rng.uniform(0.7, 0.9, count), dtype=torch.float32)
    clearance = torch.as_tensor(objects[:, 2].numpy() - table.numpy() + rng.uniform(-0.15, 0.1, count),
                                dtype=torch.float32)
    clearance[2] = float("nan")
    return slot, objects, table, clearance


@pytest.mark.parametrize("device", _devices())
def test_the_kernel_equals_its_torch_mirror_and_the_float64_count(device):
    """The Warp function and its float32 torch mirror bit for bit (NaN for the unknown target, the degenerate pose, the
    NaN clearance); both count like float64 except for points within 1 um of the threshold."""
    targets, points, exposure = _points()
    count = 400
    slot, objects, table, clearance = _states(points, count, 7)
    tables = (points.palm_position, points.palm_quaternion, exposure.palm, exposure.palm_weights, exposure.fingers,
              exposure.finger_weights, points.slot_grasp)
    kernel, mirror = _kernel(device, slot, objects, table, clearance, tables)
    torch.testing.assert_close(kernel, mirror, atol=0, rtol=0, equal_nan=True)
    assert torch.isnan(kernel[:3]).all() and torch.isfinite(kernel[3:]).all()
    assert ((kernel[3:] > 0) & (kernel[3:] < 1)).any() and (kernel[3:] == 0).any() and (kernel[3:] == 1).any()
    near_total = 0
    for n in range(3, count):
        q = objects[n, 3:].double().numpy()
        lowest = float(clearance[n]) - float(objects[n, 2]) + float(table[n])
        s, g = int(slot[n]), int(points.slot_grasp[int(slot[n])])
        exact = se.exposure_shares_float64(exposure.palm, list(exposure.fingers[g]), points.palm_position[s],
                                           points.palm_quaternion[s], q, lowest, exposure.palm_weights,
                                           exposure.finger_weights)
        up = rd._matrices(q[None] / np.linalg.norm(q))[0][2]
        palm = (exposure.palm @ rd._matrices(points.palm_quaternion[s][None])[0].T + points.palm_position[s]) @ up
        heights = [finger @ up for finger in exposure.fingers[g]] + [palm]
        weights = list(exposure.finger_weights) + [exposure.palm_weights]
        for j, (height, weight) in enumerate(zip(heights, weights)):
            near = int(weight[np.abs(height - lowest) < 1e-6].sum())
            near_total += near
            assert abs(float(kernel[n, j]) - exact[j]) * weight.sum() <= near + 1e-3, (n, j)          # float32
    assert near_total < 100 * count


def test_a_lift_leaves_every_share_and_the_phone_at_rest_buries_the_palm():
    """A pure lift (the object and its lowest point raised alike) leaves the float64 shares exactly and the kernel's to
    rounding at the threshold; the cellphone 6080617474 at its rest pose (D_s 21 cm): the palm / bracket / link7 under
    the table (x_p = 0), its fingers partly exposed, so every finger weight 0.1 (REF_ROW_RULES_v2.md 8.3)."""
    from manipulation.tasks.kestrel.core.sensing.object_clearance import hull_table_clearance
    from tests.kestrel.task.test_reference_depth import _catalog

    targets, points, exposure = _points()
    phone = targets[[int(t.target_id) for t in targets].index(PHONE)]
    rest = torch.as_tensor(np.asarray(phone.rest_quaternion_xyzw), dtype=torch.float32)
    lifts = torch.tensor([0.0, 0.01, 0.05, 0.25, 0.6])
    objects = torch.zeros(len(lifts), 7)
    objects[:, 2] = float(phone.rest_height_m) + lifts
    objects[:, 3:] = rest
    slot = torch.full((len(lifts),), [int(t.target_id) for t in targets].index(PHONE))
    clearance = hull_table_clearance(objects, torch.zeros(len(lifts)), _catalog(targets, [int(slot[0])] * len(lifts)))
    tables = (points.palm_position, points.palm_quaternion, exposure.palm, exposure.palm_weights, exposure.fingers,
              exposure.finger_weights, points.slot_grasp)
    kernel, mirror = _kernel("cpu", slot, objects, torch.zeros(len(lifts)), clearance, tables)
    torch.testing.assert_close(kernel, mirror, atol=0, rtol=0)
    largest = max(float((exposure.finger_weights / exposure.finger_weights.sum(-1, keepdims=True)).max()),
                  float(exposure.palm_weights.max() / exposure.palm_weights.sum()))
    assert (kernel - kernel[0]).abs().max() <= largest + 1e-6
    # The hi-fi hulls: thumb .. pinky 0.42 / 0.44 / 0.44 / 0.42 / 0.29 exposed.
    assert float(kernel[0, 5]) == 0.0 and (kernel[0, :5] > 0.25).all() and (kernel[0, :5] < 0.8).all()

"""The critic's progress and context columns (observations.py), one Warp launch per term: the terms' float32 operations in the
same order without contracted multiply-adds and with PyTorch's row reductions (core/mdp/observation_kernels.py)."""

from __future__ import annotations

import warp as wp

from manipulation.tasks.kestrel.core.kernels.warp_math import torch_clamp_max_t, torch_clamp_min_t, torch_norm3_t, torch_norm4_t
from manipulation.tasks.kestrel.core.mdp.observation_kernels import (
    encode_stage_progress_t,
    hand_stage_progress_t,
    stage_progress_t,
    target_in_palm,
)

from ..state.goal_distance import goal_errors

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.kernel
def reference_progress(object_pose: wp.array2d(dtype=float), palm_pose: wp.array2d(dtype=float),
                       target_position: wp.array2d(dtype=float), target_quaternion: wp.array2d(dtype=float),
                       latched: wp.array(dtype=wp.bool), reference_position: float, inverse_position_span: float,
                       reference_rotation: float, inverse_rotation_span: float, out: wp.array2d(dtype=float)):
    n = wp.tid()
    out[n, 0] = 0.0
    out[n, 1] = 0.0
    if latched[n]:
        way, turn = target_in_palm(object_pose, palm_pose, target_position, target_quaternion, n)
        out[n, 0] = encode_stage_progress_t((reference_position - torch_norm3_t(way)) * inverse_position_span)
        out[n, 1] = encode_stage_progress_t((reference_rotation - torch_norm3_t(turn)) * inverse_rotation_span)


@wp.kernel
def final_band_node_progress(way: wp.array(dtype=float), angle: wp.array(dtype=float), position: float, rotation: float,
                             pending: wp.array(dtype=wp.bool), reset_way: wp.array(dtype=float),
                             reset_angle: wp.array(dtype=float), out: wp.array2d(dtype=float)):
    """hand_nodes.FinalBandNodeReference.observe (a pending episode's first finite errors are kept), then the two columns."""
    n = wp.tid()
    if pending[n] and wp.isfinite(way[n]) and wp.isfinite(angle[n]):
        reset_way[n] = way[n]
        reset_angle[n] = angle[n]
        pending[n] = False
    out[n, 0] = 0.0
    out[n, 1] = 0.0
    if not pending[n]:
        first = hand_stage_progress_t(way[n], position, torch_clamp_min_t(reset_way[n] - position, 0.0))
        second = hand_stage_progress_t(angle[n], rotation, torch_clamp_min_t(reset_angle[n] - rotation, 0.0))
        if wp.isfinite(first):
            out[n, 0] = first
        if wp.isfinite(second):
            out[n, 1] = second


@wp.func
def judged(error: float, limit: float, width: float, gate: wp.bool):
    """The progress of a finite ``error`` toward its row's limit; 0 without the row's gate or where it is not finite."""
    if not gate or not wp.isfinite(error):
        return 0.0
    value = stage_progress_t(error, limit, width)
    if wp.isfinite(value):
        return value
    return 0.0


@wp.kernel
def ladder_context(
    h: wp.array(dtype=wp.int64), d: wp.array(dtype=wp.int64), c_d: wp.array(dtype=wp.int64), h_max: wp.array(dtype=wp.int64),
    supported: wp.array(dtype=wp.bool), rows: int, inverse_rows: float, lift_row: int, reach_row: int, hold_steps: int,
    hold_multiple: wp.array(dtype=wp.int64), limits: wp.array2d(dtype=float), widths: wp.array2d(dtype=float),
    pad_gate: wp.array(dtype=wp.bool), palm_gate: wp.array(dtype=wp.bool), depth_gate: wp.array(dtype=wp.bool),
    depth_limit: wp.array(dtype=float), depth_width: wp.array(dtype=float), position: wp.array(dtype=float),
    rotation: wp.array(dtype=float), way: wp.array(dtype=float), angle: wp.array(dtype=float), depth: wp.array(dtype=float),
    clearance: wp.array(dtype=float), inverse_reach_length: float, clearance_scale: float, inverse_clearance_scale: float,
    out: wp.array2d(dtype=float),
):
    n = wp.tid()
    deepest = int(d[n])
    t = wp.min(deepest + 1, rows)
    r = t - 1
    counted = wp.max(deepest, 1)
    if deepest >= lift_row - 1:
        counted = t
    out[n, 0] = float(h[n]) * inverse_rows
    out[n, 1] = float(deepest) * inverse_rows
    out[n, 2] = float(c_d[n]) / float(wp.int64(hold_steps) * hold_multiple[counted - 1])
    out[n, 3] = judged(position[n], limits[r, 0], widths[r, 0], palm_gate[r])
    out[n, 4] = judged(rotation[n], limits[r, 1], widths[r, 1], palm_gate[r])
    out[n, 5] = wp.where(pad_gate[r], 1.0, 0.0)
    out[n, 6] = judged(way[n], limits[r, 2], widths[r, 2], pad_gate[r])
    out[n, 7] = judged(angle[n], limits[r, 3], widths[r, 3], pad_gate[r])
    out[n, 8] = judged(depth[n], depth_limit[r], depth_width[r], depth_gate[r])
    out[n, 9] = 0.0
    if wp.isfinite(depth[n]):
        out[n, 9] = 1.0 / (1.0 + depth[n] * inverse_reach_length)
    out[n, 10] = 0.0
    if wp.isfinite(clearance[n]):
        out[n, 10] = torch_clamp_max_t(clearance[n], clearance_scale) * inverse_clearance_scale
    out[n, 11] = float(h_max[n]) * inverse_rows
    out[n, 12] = wp.where(h[n] >= wp.int64(reach_row), 1.0, 0.0)
    out[n, 13] = wp.where(supported[n], 1.0, 0.0)


@wp.kernel
def lift_context(
    object_pose: wp.array2d(dtype=float), goal_pose: wp.array2d(dtype=float), slot: wp.array(dtype=wp.int32),
    centroid: wp.array(dtype=wp.vec3), palm_pose: wp.array2d(dtype=float), start_error: wp.array2d(dtype=float),
    inverse_goal_unit: float, carried_share: wp.array(dtype=float), object_off_table: wp.array(dtype=wp.bool),
    active: wp.array(dtype=wp.bool), strict: wp.array(dtype=wp.bool), lifted: wp.array(dtype=wp.bool),
    slip_reference: wp.array2d(dtype=float), slip_referenced: wp.array(dtype=wp.bool), inverse_slip_scale: float,
    h: wp.array(dtype=wp.int64), counts: wp.array2d(dtype=wp.int64), lift_row: int, inverse_hold: float,
    goals_reached: wp.array(dtype=wp.int64), later_goals: int, inverse_later_goals: float, out: wp.array2d(dtype=float),
):
    """lift.LiftState.observation at the object's errors from its goal (goal_distance.goal_errors), the slip in the palm frame
    (lift.LiftState.slip, which keeps its reference at the first observation of a lift), the current lift row's count and the
    goals to come (ladder.LadderState)."""
    n = wp.tid()
    error = goal_errors(object_pose, goal_pose, slot, centroid, n)
    out[n, 0] = start_error[n, 0] * inverse_goal_unit
    out[n, 1] = wp.where(wp.isfinite(error[0]), error[0], 0.0) * inverse_goal_unit
    out[n, 2] = start_error[n, 1]
    out[n, 3] = wp.where(wp.isfinite(error[1]), error[1], 0.0)
    out[n, 4] = carried_share[n]
    out[n, 5] = wp.where(object_off_table[n], 1.0, 0.0)
    count = float(0.0)
    if h[n] >= wp.int64(lift_row - 1):
        count = float(counts[n, wp.min(int(h[n]) + 1, counts.shape[1]) - 1]) * inverse_hold
    out[n, 6] = wp.where(active[n] and not strict[n], count, 0.0)
    out[n, 7] = wp.where(strict[n], count, 0.0)
    out[n, 8] = 0.0
    if active[n]:
        # reference_direction.rotate_inverse_xyzw of the way from the palm to the object
        q = wp.vec4(palm_pose[n, 3], palm_pose[n, 4], palm_pose[n, 5], palm_pose[n, 6])
        norm = torch_clamp_min_t(torch_norm4_t(q), 1.0e-12)
        x = q[0] / norm * -1.0
        y = q[1] / norm * -1.0
        z = q[2] / norm * -1.0
        w = q[3] / norm
        v = wp.vec3(object_pose[n, 0] - palm_pose[n, 0], object_pose[n, 1] - palm_pose[n, 1],
                    object_pose[n, 2] - palm_pose[n, 2])
        tx = 2.0 * (y * v[2] - z * v[1])
        ty = 2.0 * (z * v[0] - x * v[2])
        tz = 2.0 * (x * v[1] - y * v[0])
        place = wp.vec3(v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz),
                        v[2] + w * tz + (x * ty - y * tx))
        if not slip_referenced[n]:
            slip_reference[n, 0] = place[0]
            slip_reference[n, 1] = place[1]
            slip_reference[n, 2] = place[2]
        slip = torch_norm3_t(wp.vec3(place[0] - slip_reference[n, 0], place[1] - slip_reference[n, 1],
                                     place[2] - slip_reference[n, 2])) * inverse_slip_scale
        if wp.isfinite(slip):
            out[n, 8] = slip
    slip_referenced[n] = active[n]
    out[n, 9] = wp.where(lifted[n], 1.0, 0.0)
    out[n, 10] = float(wp.max(later_goals - int(goals_reached[n]), 0)) * inverse_later_goals


__all__ = ["final_band_node_progress", "ladder_context", "lift_context", "reference_progress"]

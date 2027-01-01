"""One control step of the hand's feed-forward fight meter (feedforward_fight.HandFeedforwardFightMeter.sample without the
outside-range fight) in one launch.

The torch steps' float32 operations in the same order: no contracted multiply-adds, the joint sums in the lanes of PyTorch's row
reduction (kernels/warp_math.py; 17 to 32 joints), the hypotenuse the CUDA function torch.hypot calls."""

from __future__ import annotations

import warp as wp

from manipulation.tasks.kestrel.core.kernels.warp_math import (
    lanes16,
    torch_lane_add_t,
    torch_maximum_t,
    torch_minimum_t,
    torch_tree16_t,
)

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    return ::hypotf(x, y);
#else
    return wp::sqrt(x * x + y * y);
#endif
""")
def hypot_t(x: float, y: float) -> float:
    """``torch.hypot``."""
    ...


@wp.func
def huber_t(x: float):
    """pose_metrics.pseudo_huber_cost."""
    a = wp.abs(x)
    return a * (a / (hypot_t(a, 1.0) + 1.0))


@wp.func
def overlap_t(position_torque: float, feedforward: float):
    """feedforward_fight.fight_overlap."""
    if position_torque * feedforward < 0.0:
        return torch_minimum_t(wp.abs(position_torque), wp.abs(feedforward))
    return 0.0


@wp.func
def add_phase_t(total: wp.array2d(dtype=float), n: int, post: float, value: float):
    total[n, 0] = total[n, 0] + (1.0 - post) * value
    total[n, 1] = total[n, 1] + post * value


@wp.kernel
def feedforward_fight(
    joint_pos: wp.array2d(dtype=float), joint_target: wp.array2d(dtype=float), feedforward: wp.array2d(dtype=float),
    lower: wp.array2d(dtype=float), upper: wp.array2d(dtype=float), stiffness: wp.array2d(dtype=float),
    unit_rad: wp.array2d(dtype=float), effort_limit: wp.array2d(dtype=float), postlift: wp.array(dtype=wp.bool), dt: float,
    step_cost: wp.array(dtype=float), cost_s: wp.array2d(dtype=float),
    raw_cost_s: wp.array2d(dtype=float), time_s: wp.array2d(dtype=float),
    fight_steps: wp.array2d(dtype=float), beyond_effort_steps: wp.array2d(dtype=float), outside_steps: wp.array2d(dtype=float),
    overlap_sum: wp.array2d(dtype=float), feedforward_sum: wp.array2d(dtype=float),
):
    n = wp.tid()
    costs = lanes16()
    raw_costs = lanes16()
    overlaps = lanes16()
    magnitudes = lanes16()
    fights = float(0.0)
    beyond_effort = float(0.0)
    outside = float(0.0)
    for j in range(joint_pos.shape[1]):
        q = joint_pos[n, j]
        kp = stiffness[n, j]
        tau = feedforward[n, j]
        target = joint_target[n, j]
        unit = kp * unit_rad[n, j]
        nearest = torch_minimum_t(torch_maximum_t(q, lower[n, j]), upper[n, j])
        w = overlap_t(kp * (target - nearest), tau) / unit
        raw = overlap_t(kp * (target - q), tau) / unit
        costs = torch_lane_add_t(costs, j, huber_t(w))
        raw_costs = torch_lane_add_t(raw_costs, j, huber_t(raw))
        overlaps = torch_lane_add_t(overlaps, j, raw)
        magnitudes = torch_lane_add_t(magnitudes, j, wp.abs(tau) / unit)
        if w > 1.0:
            fights = fights + 1.0
        if wp.abs(tau) > effort_limit[n, j]:
            beyond_effort = beyond_effort + 1.0
        if q < lower[n, j] or q > upper[n, j]:
            outside = outside + 1.0
    total = torch_tree16_t(costs)
    step_cost[n] = total
    post = float(0.0)
    if postlift[n]:
        post = 1.0
    add_phase_t(cost_s, n, post, dt * total)
    add_phase_t(raw_cost_s, n, post, dt * torch_tree16_t(raw_costs))
    add_phase_t(time_s, n, post, dt)
    add_phase_t(fight_steps, n, post, fights)
    add_phase_t(beyond_effort_steps, n, post, beyond_effort)
    add_phase_t(outside_steps, n, post, outside)
    add_phase_t(overlap_sum, n, post, torch_tree16_t(overlaps))
    add_phase_t(feedforward_sum, n, post, torch_tree16_t(magnitudes))


__all__ = ["feedforward_fight"]

"""The ended episodes' log sums, one launch per log (ladder.LadderEpisodeLog, next_goal_log.NextGoalLog, lift.GoalLog,
lift.LiftEventLog, best_progress.ResetSlackLog).

One thread per ended episode adds its values, times its weight (1, or 0 for an episode the solver fault ended), to the log's
float64 sums and counts. Counts and integer sums are exact in any order; the sums of times, distances and payments follow the
order of the threads (their last bits, as with every index_add_ on the device).
"""
from __future__ import annotations

import torch
import warp as wp

from manipulation.tasks.kestrel.core.kernels.launch import KernelLaunch

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


def add_episodes(log, kernel, ids: torch.Tensor, weight: torch.Tensor | None, args: tuple) -> None:
    """``kernel`` over the ended episodes ``ids`` (int64), of weight ``weight`` (len(ids),) float64 (None: all 1)."""
    if weight is None:
        weight = torch.ones(len(ids), dtype=torch.float64, device=ids.device)
    launch = log.__dict__.get("_launch")
    if launch is None:
        launch = log._launch = KernelLaunch(kernel, ids.device)
    launch(len(ids), (ids, weight, *args))


@wp.func
def share_t(flag: wp.bool) -> wp.float64:
    return wp.float64(1.0) if flag else wp.float64(0.0)


@wp.kernel
def ladder_episodes(
    ids: wp.array(dtype=wp.int64), weight: wp.array(dtype=wp.float64),
    call: int, sources: int, step_dt: wp.float64, milestone_rows: wp.array(dtype=wp.int64),
    coupled: wp.array(dtype=wp.bool), h: wp.array(dtype=wp.int64), h0: wp.array(dtype=wp.int64),
    paid_mask: wp.array(dtype=wp.int64), paid: wp.array(dtype=wp.int64), final: wp.array(dtype=wp.bool),
    final_contiguous: wp.array(dtype=wp.bool), source: wp.array(dtype=wp.int64), reach_step: wp.array2d(dtype=wp.int64),
    loaded_seen: wp.array(dtype=wp.bool), contact_run_max: wp.array(dtype=wp.int64), geometry_ready: wp.array(dtype=wp.bool),
    timeout: wp.array(dtype=wp.bool), failed: wp.array(dtype=wp.bool), first_paid_finger: wp.array(dtype=wp.bool),
    first_paid_s2: wp.array(dtype=wp.bool), last_s2: wp.array(dtype=wp.bool), last_s2_full: wp.array(dtype=wp.bool),
    last_call: wp.array(dtype=wp.int32), sums: wp.array(dtype=wp.float64), counts: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    n = int(ids[i])
    w = weight[i]
    rows = coupled.shape[0]
    row = int(h[n])
    for k in range(rows):
        earned = ((paid_mask[n] >> wp.int64(k)) & wp.int64(1)) > wp.int64(0)
        sums[3 * k] += share_t(row >= k + 1) * w
        sums[3 * k + 1] += share_t(earned) * w
        counts[3 * k] += w
        counts[3 * k + 1] += w
        counts[3 * k + 2] += share_t(earned) * w
        if earned:
            sums[3 * k + 2] += wp.float64(reach_step[n, k]) * step_dt * w
    at = 3 * rows
    rows_paid = wp.float64(paid[n]) * w
    succeeded = share_t(final[n]) * w
    sums[at] += wp.float64(h0[n]) * w
    sums[at + 1] += wp.float64(h[n]) * w
    sums[at + 2] += rows_paid
    sums[at + 3] += succeeded
    sums[at + 4] += share_t(row == 0) * w
    for k in range(5):
        counts[at + k] += w
    at += 5
    # The first counted episode of the call counts the call once per source (the funnel's episode count is a sum per call).
    first = w > wp.float64(0.0) and wp.atomic_max(last_call, 0, call) < call
    s = int(source[n])
    known = s >= 0 and s < sources
    for k in range(sources):
        counts[at + 4 * k] += w
    if known:
        sums[at + 4 * s] += w
        sums[at + 4 * s + 1] += w * wp.float64(h[n])
        sums[at + 4 * s + 2] += w * rows_paid
        sums[at + 4 * s + 3] += w * succeeded
        counts[at + 4 * s + 1] += w
        counts[at + 4 * s + 2] += w
        counts[at + 4 * s + 3] += w
    at += 4 * sources
    for k in range(milestone_rows.shape[0]):
        sums[at + k] += share_t(h[n] >= milestone_rows[k]) * w
        counts[at + k] += w
    at += milestone_rows.shape[0]
    above_zero = share_t(row >= 1)
    safe_timeout = timeout[n] and not failed[n]
    if first:
        for k in range(sources):
            counts[at + 8 * k] += wp.float64(1.0)
    if known:
        b = at + 8 * s
        sums[b] += w * w
        sums[b + 1] += w * share_t(loaded_seen[n])
        sums[b + 2] += w * (wp.float64(contact_run_max[n]) * step_dt)
        sums[b + 3] += w * above_zero
        sums[b + 4] += w * share_t(geometry_ready[n] and row == 0)
        sums[b + 5] += w * share_t(safe_timeout)
        sums[b + 6] += w * share_t(failed[n])
        sums[b + 7] += w * (succeeded * above_zero)
        for k in range(1, 7):
            counts[b + k] += w
        counts[b + 7] += w * above_zero
    at += 8 * sources
    if known:
        b = at + 5 * s
        finger = first_paid_finger[n]
        on_coupled = safe_timeout and coupled[wp.min(row + 1, rows) - 1]
        last = last_s2[n]
        sums[b] += w * share_t(finger)
        sums[b + 1] += w * share_t(finger and first_paid_s2[n])
        sums[b + 2] += w * share_t(on_coupled)
        sums[b + 3] += w * share_t(on_coupled and last and not last_s2_full[n])
        sums[b + 4] += w * share_t(on_coupled and not last)
        counts[b] += w * w
        counts[b + 1] += w * share_t(finger)
        counts[b + 2] += w * w
        counts[b + 3] += w * share_t(on_coupled)
        counts[b + 4] += w * share_t(on_coupled)
    at += 5 * sources
    sums[at] += succeeded
    sums[at + 1] += share_t(final_contiguous[n]) * w
    counts[at] += w
    counts[at + 1] += w


@wp.func
def add_pair(sums: wp.array2d(dtype=wp.float64), column: int, value: wp.float64, count: wp.float64, w: wp.float64):
    sums[0, column] += value * w
    sums[1, column] += count * w


@wp.kernel
def next_goal_episodes(
    ids: wp.array(dtype=wp.int64), weight: wp.array(dtype=wp.float64),
    step_dt: wp.float64, position_limit: float, rotation_limit: float, ended_goals: wp.array(dtype=wp.int64),
    ended_given: wp.array(dtype=wp.int64), step_failed: wp.array(dtype=wp.bool), events: wp.array2d(dtype=float),
    goal_error: wp.array2d(dtype=float), first_arrival: wp.array(dtype=wp.int64), latest_arrival: wp.array(dtype=wp.int64),
    clock_offset: wp.array(dtype=wp.int64), drops: wp.array(dtype=float), episode_length: wp.array(dtype=wp.int64),
    sums: wp.array2d(dtype=wp.float64),
):
    i = wp.tid()
    n = int(ids[i])
    w = weight[i]
    zero = wp.int64(0)
    reached, given = ended_goals[n], ended_given[n]
    later = wp.max(reached - wp.int64(1), zero)
    lived = episode_length[n] + clock_offset[n]
    after_first = zero
    if given > zero:
        after_first = lived - first_arrival[n]
    latest = latest_arrival[n]
    if reached > given:
        latest = lived
    to_reach = zero
    if later > zero:
        to_reach = latest - first_arrival[n]
    unreached = given > later
    dropped = unreached and events[n, 2] + events[n, 3] > drops[n]
    failed = unreached and not dropped and step_failed[n]
    timed_out = unreached and not dropped and not failed
    one = wp.float64(1.0)
    add_pair(sums, 0, wp.float64(reached), one, w)
    add_pair(sums, 1, wp.float64(reached), share_t(reached > zero), w)
    add_pair(sums, 2, wp.float64(later), wp.float64(given), w)
    add_pair(sums, 3, wp.float64(to_reach) * step_dt, wp.float64(later), w)
    add_pair(sums, 4, wp.float64(after_first), wp.float64(lived), w)
    add_pair(sums, 5, share_t(dropped), wp.float64(given), w)
    add_pair(sums, 6, share_t(failed), wp.float64(given), w)
    add_pair(sums, 7, share_t(timed_out and goal_error[n, 0] <= position_limit), share_t(timed_out), w)
    add_pair(sums, 8, share_t(timed_out and goal_error[n, 1] <= rotation_limit), share_t(timed_out), w)


@wp.func
def add_group(sums: wp.array2d(dtype=wp.float64), column: int, member: wp.bool, value: wp.float64, w: wp.float64):
    if member and w > wp.float64(0.0):
        sums[0, column] += w * value
        sums[1, column] += w


@wp.kernel
def goal_episodes(
    ids: wp.array(dtype=wp.int64), weight: wp.array(dtype=wp.float64),
    tilt_limits: wp.array(dtype=float), near_limit: float, lift_row: wp.int64, degrees: wp.float64, tilt: wp.array(dtype=float),
    start_distance: wp.array(dtype=float), goal_error: wp.array2d(dtype=float), ended_final: wp.array(dtype=wp.bool),
    ended_h: wp.array(dtype=wp.int64), goal_paid: wp.array2d(dtype=float), sums: wp.array2d(dtype=wp.float64),
):
    i = wp.tid()
    n = int(ids[i])
    w = weight[i]
    success = share_t(ended_final[n])
    classes = tilt_limits.shape[0]
    below = bool(False)
    for k in range(classes):
        within = tilt[n] <= tilt_limits[k]
        add_group(sums, k, within and not below, success, w)
        below = within
    near = start_distance[n] <= near_limit
    add_group(sums, classes, near, success, w)
    add_group(sums, classes + 1, not near, success, w)
    position, turn = goal_error[n, 0], goal_error[n, 1]
    lifted = ended_h[n] >= lift_row and wp.isfinite(position) and wp.isfinite(turn)
    add_group(sums, classes + 2, lifted, wp.float64(100.0) * wp.float64(position), w)
    add_group(sums, classes + 3, lifted, wp.float64(turn) * degrees, w)
    add_group(sums, classes + 4, lifted, wp.float64(goal_paid[n, 0]), w)
    add_group(sums, classes + 5, lifted, wp.float64(goal_paid[n, 1]), w)


@wp.kernel
def lift_event_episodes(
    ids: wp.array(dtype=wp.int64), weight: wp.array(dtype=wp.float64), events: wp.array2d(dtype=float),
    sums: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    n = int(ids[i])
    w = weight[i]
    for k in range(4):
        sums[k] += wp.float64(events[n, k]) * w
    sums[4] += share_t(events[n, 2] + events[n, 3] > 0.0) * w
    sums[5] += w


@wp.kernel
def reset_slack_episodes(
    ids: wp.array(dtype=wp.int64), weight: wp.array(dtype=wp.float64), columns: wp.array(dtype=wp.int64),
    slack: wp.array2d(dtype=float), repaid: wp.array2d(dtype=float), sums: wp.array(dtype=wp.float64),
    count: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    n = int(ids[i])
    w = weight[i]
    terms = columns.shape[0]
    for k in range(terms):
        c = int(columns[k])
        sums[k] += wp.float64(slack[n, c]) * w
        sums[terms + k] += wp.float64(repaid[n, c]) * w
    count[0] += w


__all__ = ["add_episodes", "goal_episodes", "ladder_episodes", "lift_event_episodes", "next_goal_episodes",
           "reset_slack_episodes"]

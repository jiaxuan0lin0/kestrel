"""The lift state's physics tick (task_state._update_lift and lift.LiftState.update) as one CUDA kernel.

One launch over the tracker's buffers replaces the torch steps: ``_lift_tick`` (the episode course snapshot, the clock,
the table support, the carry count, the carried share, the set-down run and its edge's release of the slip reference,
the tilt record, the carry, the lift-off, link8's rise over the grasp height, the object's position and rotation errors from
its goal, the current lift row's qualification - both errors within the row's tolerances, the row's palm and pad bands and
the hand side off the table (no steadiness since the user 12-11) - and its run and interval verdict, the same for each error
alone, the return / drop charge's runs, latches, events and step charge: LiftState.return_drop_tick). The task state's inputs
(running, the final-band and the lift row's window grasp, the end-effector height, the object's goal errors and weight) are evaluated
inside it. One
reduction stays in torch with the expression LiftState uses: the tilt ``2 acos(|<q_ref, q>| clamped)`` (before the
launch: the reference is the one B10's confirmation stored).

Every other value is computed by the same IEEE single-precision operations as the torch steps: no floating-point
contraction or fast math, Python numbers rounded to float32 as PyTorch converts them (a division by a Python number is
the multiplication by its float32 reciprocal, warp_math.reciprocal_f32), maximum / minimum / clamp with CUDA's
NaN and signed-zero rules (warp_math). Until 12-02 two launches, the first deciding C from C0's latch and P's window
(removed with them by the user).
"""

from __future__ import annotations

import torch
import warp as wp

from manipulation.tasks.kestrel.core.kernels.launch import CachedLaunch
from manipulation.tasks.kestrel.core.kernels.warp_math import (
    f32,
    torch_clamp_min_t,
    torch_clamp_t,
    torch_maximum_t,
)

from ..state.goal_distance import goal_errors
from .lift import (
    EVENT_COLUMNS,
    ROBOT_CONTACT_FORCE_N,
    SET_DOWN_HAND_FORCE_N,
)

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.func
def start_goal(n: int, error: wp.vec2, goal_start_error: wp.array2d(dtype=float), hold_ticks: wp.array(dtype=wp.int64),
               interval_hold: wp.array(dtype=wp.bool), goal_ticks: wp.array2d(dtype=wp.int64),
               interval_goal: wp.array2d(dtype=wp.bool)):
    """lift.LiftState.start_goal of the environment ``n`` (but its flag ``goal_started``, which every boundary writes)."""
    hold_ticks[n] = wp.int64(0)
    interval_hold[n] = False
    for k in range(2):
        goal_start_error[n, k] = error[k]
        goal_ticks[n, k] = wp.int64(0)
        interval_goal[n, k] = False


@wp.kernel
def _lift_tick(
    drop_latched: wp.array(dtype=wp.bool),
    severe_table_collision: wp.array(dtype=wp.bool),
    excessive_object_contact: wp.array(dtype=wp.bool),
    possession: wp.array(dtype=wp.bool),
    object_table_contacting: wp.array(dtype=wp.bool),
    table_force: wp.array(dtype=float),
    body_mass: wp.array2d(dtype=float),
    gravity: float,
    body_pose: wp.array3d(dtype=float),
    end_effector: int,
    base_pose: wp.array2d(dtype=float),
    turn: wp.array(dtype=float),
    physics_dt: float,
    carry_ticks: wp.int64,
    control_ticks: wp.int64,
    set_down_force: float,
    set_down_window: wp.int64,
    active: wp.array(dtype=wp.bool),
    goal_tilt: wp.array(dtype=float),
    start_distance: wp.array(dtype=float),
    episode_active: wp.array(dtype=wp.bool),
    episode_goal_tilt: wp.array(dtype=float),
    episode_start_distance: wp.array(dtype=float),
    time_s: wp.array(dtype=float),
    object_off_table: wp.array(dtype=wp.bool),
    off_table_steps: wp.array(dtype=wp.int64),
    carried_share: wp.array(dtype=float),
    hand_object_force: wp.array(dtype=float),
    rest_ticks: wp.array(dtype=wp.int64),
    slip_referenced: wp.array(dtype=wp.bool),
    grasp_height: wp.array(dtype=float),
    object_pose: wp.array2d(dtype=float),
    object_slot: wp.array(dtype=wp.int32),
    object_centroid: wp.array(dtype=wp.vec3),
    goal_pose: wp.array2d(dtype=float),
    max_tilt_rad: wp.array(dtype=float),
    rise_out: wp.array(dtype=float),
    strict_row: wp.array(dtype=wp.bool),
    hold_ticks: wp.array(dtype=wp.int64),
    interval_hold: wp.array(dtype=wp.bool),
    lifted_off: wp.array(dtype=wp.bool),
    best_rise: wp.array(dtype=float),
    goal_error: wp.array2d(dtype=float),
    goal_ticks: wp.array2d(dtype=wp.int64),
    interval_goal: wp.array2d(dtype=wp.bool),
    course_level: wp.array(dtype=wp.int64),
    window_position: wp.array(dtype=float),
    window_rotation: wp.array(dtype=float),
    window_goal_position: wp.array(dtype=float),
    window_goal_rotation: wp.array(dtype=float),
    window_pad_way: wp.array(dtype=float),
    window_pad_angle: wp.array(dtype=float),
    metrics_valid: wp.array(dtype=wp.bool),
    position_error: wp.array(dtype=float),
    rotation_error: wp.array(dtype=float),
    node_way: wp.array(dtype=float),
    node_angle: wp.array(dtype=float),
    final_pose_eligible: wp.array(dtype=wp.bool),
    reference_valid: wp.array(dtype=wp.bool),
    hand_table_contacting: wp.array(dtype=wp.bool),
    arm_object_force: wp.array(dtype=float),
    robot_contact_force: float,
    event_ticks: wp.int64,
    first: int,
    lifted: wp.array(dtype=wp.bool),
    drop_charged: wp.array(dtype=wp.bool),
    lift_ticks: wp.array(dtype=wp.int64),
    return_ticks: wp.array(dtype=wp.int64),
    drop_ticks: wp.array(dtype=wp.int64),
    events: wp.array2d(dtype=float),
    step_charge: wp.array(dtype=float),
):
    n = wp.tid()
    running = not (drop_latched[n] or severe_table_collision[n] or excessive_object_contact[n])
    episode_active[n] = active[n]
    episode_goal_tilt[n] = goal_tilt[n]
    episode_start_distance[n] = start_distance[n]
    time_s[n] = time_s[n] + physics_dt
    # Table support and the carry count, every episode (physical S2 and running).
    held = possession[n]
    off_table = not object_table_contacting[n]
    object_off_table[n] = off_table
    steps = wp.int64(0)
    if off_table and held and running:
        steps = off_table_steps[n] + wp.int64(1)
    off_table_steps[n] = steps
    weight = body_mass[n, 0] * gravity
    share = torch_clamp_t(1.0 - table_force[n] / torch_clamp_min_t(weight, 1.0e-6), 0.0, 1.0)
    if not (held and running):
        share = 0.0
    carried_share[n] = share
    # The lift (B10 confirmed: a lift row bound) of a running episode: the set-down run (saturating at its window; the
    # tick it reaches the window releases the slip's reference), the tilt from B10's reference.
    lifting = active[n] and running
    resting = lifting and object_table_contacting[n] and hand_object_force[n] <= set_down_force
    previous_rest = rest_ticks[n]
    rest = wp.int64(0)
    if resting:
        rest = wp.min(previous_rest + wp.int64(1), set_down_window)
    if rest >= set_down_window and previous_rest < set_down_window:
        slip_referenced[n] = False
    rest_ticks[n] = rest
    if lifting:
        max_tilt_rad[n] = torch_maximum_t(max_tilt_rad[n], turn[n])
    # The carry (the held object off the table through the carry window, every row), the lift-off latch and the rise
    # of the end effector's height above the base over the episode's grasp height.
    carried_step = steps >= carry_ticks
    # The end-effector height: fr3_link8 over the robot base fr3_link0 (task_state.end_effector_height_m).
    height = body_pose[n, end_effector, 2] - base_pose[n, 2]
    lifted_off[n] = lifted_off[n] or carried_step
    rise = height - grasp_height[n]
    rise_out[n] = rise
    # The qualification: the hand side off the table, the current lift row's airborne palm and pad bands
    # (task_state.lift_window_grasp_now; row 12's the canonical final bands, task_state.final_grasp_now) and both the
    # object's errors from its goal within the row's tolerances, no steadiness (the user 12-11); its run and the interval's
    # verdict (every tick of the control step), and each error's own.
    error = goal_errors(object_pose, goal_pose, object_slot, object_centroid, n)
    row = wp.min(wp.max(int(course_level[n]) - 1, 0), window_position.shape[0] - 1)
    band = wp.vec2(window_goal_position[row], window_goal_rotation[row])
    window_grasp = (metrics_valid[n] and position_error[n] <= window_position[row]
                    and rotation_error[n] <= window_rotation[row]
                    and node_way[n] <= window_pad_way[row] and node_angle[n] <= window_pad_angle[row])
    final_grasp = final_pose_eligible[n] and reference_valid[n]
    grasp = window_grasp
    if strict_row[n]:
        grasp = final_grasp
    hand_off_table = not hand_table_contacting[n]
    qualifying = wp.int64(0)
    if lifting and hand_off_table and grasp and error[0] <= band[0] and error[1] <= band[1]:
        qualifying = hold_ticks[n] + wp.int64(1)
    hold_ticks[n] = qualifying
    interval_hold[n] = qualifying >= control_ticks
    for k in range(2):
        goal_error[n, k] = error[k]
        within = wp.int64(0)
        if lifting and error[k] <= band[k]:
            within = goal_ticks[n, k] + wp.int64(1)
        goal_ticks[n, k] = within
        interval_goal[n, k] = within >= control_ticks
    # The best carried rise.
    lifted_rise = float(0.0)
    if carried_step:
        lifted_rise = rise
    best_rise[n] = torch_maximum_t(best_rise[n], lifted_rise)
    # The return / drop charge (LiftState.return_drop_tick): the runs while LIFTED, the charged RETURN / DROP, the
    # events by phase (the row bound at this tick), the step's charge, the drop bit, the latch's run and the latch.
    on_table = object_table_contacting[n]
    contact = hand_object_force[n] > robot_contact_force or arm_object_force[n] > robot_contact_force
    was_lifted = lifted[n]
    back = wp.int64(0)
    if was_lifted and on_table:
        back = return_ticks[n] + wp.int64(1)
    fall = wp.int64(0)
    if was_lifted and (not on_table) and (not contact):
        fall = drop_ticks[n] + wp.int64(1)
    dropped = was_lifted and (not drop_charged[n]) and fall >= event_ticks
    returned = was_lifted and back >= event_ticks
    phase = int(0)
    if active[n]:
        phase = 1
    if returned:
        events[n, phase] = events[n, phase] + 1.0
    if dropped:
        events[n, 2 + phase] = events[n, 2 + phase] + 1.0
    charge = float(0.0)
    if returned:
        charge = 1.0
    if dropped:
        charge = charge + 1.0
    if first != 0:
        step_charge[n] = charge
    else:
        step_charge[n] = step_charge[n] + charge
    drop_charged[n] = (drop_charged[n] or dropped) and not returned
    if returned:
        back = wp.int64(0)
        fall = wp.int64(0)
    return_ticks[n] = back
    drop_ticks[n] = fall
    lift_run = wp.int64(0)
    if (not on_table) and contact:
        lift_run = lift_ticks[n] + wp.int64(1)
    lift_ticks[n] = lift_run
    lifted[n] = (was_lifted and not returned) or lift_run >= event_ticks


class LiftTickKernel:
    """``KestrelTaskState._update_lift`` on CUDA (one launch and the tilt's torch reduction). ``applies`` names
    the layouts it reads; anything else takes the torch steps."""

    def __init__(self, tracker) -> None:
        self._tracker = tracker
        lift = tracker.lift
        self.device = lift.active.device
        self._tick = CachedLaunch(_lift_tick, self.device)
        self._gravity = f32(abs(tracker._env.cfg.sim.gravity[2]))
        self._constants = (f32(lift.physics_dt), int(lift.carry_ticks), int(lift.control_ticks),
                           f32(SET_DOWN_HAND_FORCE_N), int(lift.set_down_window))
        self._events = (f32(ROBOT_CONTACT_FORCE_N), int(lift.event_ticks))

    def applies(self, possession) -> bool:
        t = self._tracker
        lift, lifecycle, safety = t.lift, t.lifecycle, t.safety
        count = lift.active.shape[0]

        def ok(value, dtype, *shape):
            return (isinstance(value, torch.Tensor) and value.dtype == dtype and value.device == self.device
                    and tuple(value.shape) == (count, *shape))

        flags = (lifecycle.drop_latched, safety.severe_table_collision_latched, safety.excessive_object_contact_latched,
                 possession, t.object_table_contacting, t.final_pose_eligible, t._reference_valid, lift.active,
                 lift.episode_active, lift.object_off_table, lift.lifted_off, lift.strict, lift.slip_referenced,
                 lift.interval_hold, t.target_metrics_valid, safety.current_table_contacting, lift.lifted,
                 lift.drop_charged)
        floats = (t.object_table_contact_force_n, lift.goal_tilt_rad, lift.start_distance, lift.episode_goal_tilt_rad,
                  lift.episode_start_distance, lift.time_s, lift.carried_share, lift.grasp_height, lift.max_tilt_rad,
                  lift.rise, lift.best_rise, t.target_position_error_m,
                  t.target_rotation_error_rad, t.target_node_way_max_m, t.target_node_angle_max_rad,
                  safety.hand_object_peak_n, t.arm_contacts.object_total, lift.step_charge)
        counts = (lift.off_table_steps, lift.rest_ticks, lift.hold_ticks, t.episode_course_level,
                  lift.lift_ticks, lift.return_ticks, lift.drop_ticks)
        body_pose = t._robot.data.body_link_pose_w.torch
        base_pose = t._robot.data.root_link_pose_w.torch
        mass = t._asset.data.body_mass.torch
        return (all(ok(value, torch.bool) for value in flags) and all(ok(value, torch.float32) for value in floats)
                and all(ok(value, torch.int64) for value in counts)
                and ok(lift.reference_quat, torch.float32, 4) and ok(lift.goal_pose_w, torch.float32, 7)
                and ok(lift.goal_error, torch.float32, 2) and ok(lift.goal_ticks, torch.int64, 2)
                and ok(lift.interval_goal, torch.bool, 2)
                and ok(lift.events, torch.float32, len(EVENT_COLUMNS)) and lift.events.is_contiguous()
                and isinstance(body_pose, torch.Tensor) and body_pose.dtype == torch.float32 and body_pose.ndim == 3
                and body_pose.shape[0] == count and body_pose.shape[2] == 7 and body_pose.device == self.device
                and isinstance(mass, torch.Tensor) and mass.dtype == torch.float32 and mass.ndim == 2
                and mass.shape[0] == count and mass.device == self.device
                and ok(base_pose, torch.float32, 7) and ok(t._asset.data.root_link_pose_w.torch, torch.float32, 7))

    def __call__(self, possession) -> None:
        t = self._tracker
        lift, lifecycle, safety = t.lift, t.lifecycle, t.safety
        body_pose = t._robot.data.body_link_pose_w.torch
        palm = int(t._grasp_palm_body_id)
        count = lift.active.shape[0]
        table = t._ladder_table
        # The tilt from B10's reference (LiftState.update's expression).
        base_quat = body_pose[:, palm, 3:7]
        turn = 2.0 * torch.acos((lift.reference_quat * base_quat.to(lift.reference_quat.dtype)).sum(-1).abs().clamp(max=1.0))
        self._tick(count, (
            lifecycle.drop_latched, safety.severe_table_collision_latched, safety.excessive_object_contact_latched,
            possession, t.object_table_contacting, t.object_table_contact_force_n, t._asset.data.body_mass.torch,
            self._gravity, body_pose, int(t._end_effector_body_id), t._robot.data.root_link_pose_w.torch, turn,
            *self._constants,
            lift.active, lift.goal_tilt_rad, lift.start_distance, lift.episode_active, lift.episode_goal_tilt_rad,
            lift.episode_start_distance, lift.time_s,
            lift.object_off_table, lift.off_table_steps, lift.carried_share, safety.hand_object_peak_n,
            lift.rest_ticks, lift.slip_referenced, lift.grasp_height, t._asset.data.root_link_pose_w.torch,
            t.goal_errors.slot, t.goal_errors.centroid_m, lift.goal_pose_w,
            lift.max_tilt_rad, lift.rise, lift.strict,
            lift.hold_ticks, lift.interval_hold, lift.lifted_off,
            lift.best_rise, lift.goal_error, lift.goal_ticks, lift.interval_goal, t.episode_course_level,
            table.window_position_m, table.window_rotation_rad, table.window_goal_position_m, table.window_goal_rotation_rad,
            table.window_pad_way_m, table.window_pad_angle_rad, t.target_metrics_valid,
            t.target_position_error_m, t.target_rotation_error_rad, t.target_node_way_max_m, t.target_node_angle_max_rad,
            t.final_pose_eligible, t._reference_valid, safety.current_table_contacting, t.arm_contacts.object_total,
            *self._events, int(lift._step_first), lift.lifted, lift.drop_charged, lift.lift_ticks, lift.return_ticks,
            lift.drop_ticks, lift.events, lift.step_charge))
        lift._step_first = False


__all__ = ["LiftTickKernel"]

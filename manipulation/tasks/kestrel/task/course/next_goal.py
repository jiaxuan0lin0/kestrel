"""The goals after an episode's first one: where the object has reached its goal pose (row 12 confirmed) and goals are left
(ladder.GOALS_PER_EPISODE), the goal is exchanged and the episode goes on; the grasp stays the same.

The exchange (``NextGoal``, the command term mdp/commands.py) runs after the rewards and the resets of a control step and before
its observations (the user 12-27: "注意切换目标的时候input记得也要相应切换"): the step is paid by the goal it was made for, and the next
observation of the actor and of the critic shows the new one everywhere. In the environments ``ladder.LadderState.switch_due``
(one that was reset in this step has none) it

* draws the next goal (goal_pose.GoalSampler.draw_next) in the frame of the robot base and in the world;
* takes row 12 back: h is the row before it and row 12's count starts again; the rows below stay confirmed and paid;
* starts the records of the way to the goal anew at the object's present errors from it: the errors at the start that the critic
  sees, the running verdicts of the interval, the best, the cap and the clear of both progress quantities and the critic's
  columns of them (best_progress.next_goal_records). The exchange itself is neither paid nor charged;
* sets the episode's clock (env.episode_length_buf) to its last NEXT_GOAL_TIME_S, whatever was left.

Everything else goes on: the bound row is row 12 before and after, the slip, the carry, the drop charge and the memory of the
policy are not touched.

The statistics of an episode are those of its first goal, however it ends (the ladder's snapshot). ``NextGoals`` keeps the ones
that live elsewhere as they were at the first arrival and gives them back at the episode's end, and the steps the episode has
lived, which its clock no longer tells."""

from __future__ import annotations

import torch
import warp as wp

from manipulation.tasks.kestrel.core.kernels.launch import KernelLaunch
from manipulation.tensor_rows import row_index
from ..guidance.best_progress import TERMS, next_goal_records
from ..state.goal_distance import goal_errors
from .lift import EVENT_COLUMNS
from .lift_kernel import start_goal

wp.set_module_options({"enable_backward": False, "fuse_fp": False})

# The time an episode has for each later goal [s], from the exchange on.
NEXT_GOAL_TIME_S = 3.0

_EVENTS = wp.constant(len(EVENT_COLUMNS))
_DROPS_TABLE = wp.constant(EVENT_COLUMNS.index("drops_table"))
_DROPS_LIFT = wp.constant(EVENT_COLUMNS.index("drops_lift"))
_TERMS = wp.constant(len(TERMS))
# The kept columns: the charged events, the object's errors from its goal (p, r), the payments of their progress, and per reward
# term the reopened and the repaid money of the record resets.
_ERROR = wp.constant(len(EVENT_COLUMNS))
_PAID = wp.constant(len(EVENT_COLUMNS) + 2)
_SLACK = wp.constant(len(EVENT_COLUMNS) + 4)
_REPAID = wp.constant(len(EVENT_COLUMNS) + 4 + len(TERMS))
KEPT_COLUMNS = len(EVENT_COLUMNS) + 4 + 2 * len(TERMS)


@wp.kernel
def _exchange_goal(
    due: wp.array(dtype=wp.bool), rows: int, clock: wp.int64, episode_step: wp.array(dtype=wp.int64),
    goals_reached: wp.array(dtype=wp.int64), h: wp.array(dtype=wp.int64), confirmed_mask: wp.array(dtype=wp.int64),
    counts: wp.array2d(dtype=wp.int64), hold_best: wp.array2d(dtype=wp.int64), lift_streak: wp.array(dtype=wp.int64),
    d: wp.array(dtype=wp.int64), c_d: wp.array(dtype=wp.int64),
    object_pose: wp.array2d(dtype=float), goal_pose: wp.array2d(dtype=float), object_slot: wp.array(dtype=wp.int32),
    object_centroid: wp.array(dtype=wp.vec3), held: wp.array(dtype=wp.bool),
    goal_start_error: wp.array2d(dtype=float), hold_ticks: wp.array(dtype=wp.int64), interval_hold: wp.array(dtype=wp.bool),
    goal_ticks: wp.array2d(dtype=wp.int64), interval_goal: wp.array2d(dtype=wp.bool),
    events: wp.array2d(dtype=float), goal_error: wp.array2d(dtype=float),
    best: wp.array2d(dtype=float), shadow: wp.array2d(dtype=float), gap: wp.array2d(dtype=float),
    goal_origin: wp.array2d(dtype=float), goal_armed: wp.array2d(dtype=wp.bool), goal_funded: wp.array2d(dtype=float),
    critic: wp.array2d(dtype=float), goal_paid: wp.array2d(dtype=float), slack: wp.array2d(dtype=float),
    repaid: wp.array2d(dtype=float),
    clock_offset: wp.array(dtype=wp.int64), first_arrival: wp.array(dtype=wp.int64),
    latest_arrival: wp.array(dtype=wp.int64), drops: wp.array(dtype=float), kept: wp.array2d(dtype=float),
):
    n = wp.tid()
    if not due[n]:
        return
    lived = episode_step[n] + clock_offset[n]
    if goals_reached[n] == wp.int64(1):
        first_arrival[n] = lived
        for k in range(_EVENTS):
            kept[n, k] = events[n, k]
        for k in range(2):
            kept[n, _ERROR + k] = goal_error[n, k]
            kept[n, _PAID + k] = goal_paid[n, k]
        for k in range(_TERMS):
            kept[n, _SLACK + k] = slack[n, k]
            kept[n, _REPAID + k] = repaid[n, k]
    latest_arrival[n] = lived
    drops[n] = events[n, _DROPS_TABLE] + events[n, _DROPS_LIFT]
    clock_offset[n] = lived - clock
    episode_step[n] = clock
    # Row 12 taken back.
    last = rows - 1
    below = wp.int64(last)
    h[n] = below
    confirmed_mask[n] = (wp.int64(1) << below) - wp.int64(1)
    counts[n, last] = wp.int64(0)
    hold_best[n, last] = wp.int64(0)
    lift_streak[n] = wp.int64(0)
    d[n] = below
    c_d[n] = wp.int64(0)
    # The way to the new goal starts here.
    error = goal_errors(object_pose, goal_pose, object_slot, object_centroid, n)
    start_goal(n, error, goal_start_error, hold_ticks, interval_hold, goal_ticks, interval_goal)
    next_goal_records(n, error, held[n], best, shadow, gap, goal_origin, goal_armed, goal_funded, critic)


@wp.kernel
def _give_back(
    ids: wp.array(dtype=wp.int64), given: wp.array(dtype=wp.int64), kept: wp.array2d(dtype=float),
    events: wp.array2d(dtype=float), goal_error: wp.array2d(dtype=float), goal_paid: wp.array2d(dtype=float),
    slack: wp.array2d(dtype=float), repaid: wp.array2d(dtype=float),
):
    n = ids[wp.tid()]
    if given[n] == wp.int64(0):
        return
    for k in range(_EVENTS):
        events[n, k] = kept[n, k]
    for k in range(2):
        goal_error[n, k] = kept[n, _ERROR + k]
        goal_paid[n, k] = kept[n, _PAID + k]
    for k in range(_TERMS):
        slack[n, k] = kept[n, _SLACK + k]
        repaid[n, k] = kept[n, _REPAID + k]


class NextGoals:
    """The task state's bookkeeping of the later goals, per environment.

    Attributes:
        clock_offset: (N,) int64, the control steps the episode has lived beyond its clock: lived = env.episode_length_buf +
            clock_offset.
        first_arrival, latest_arrival: (N,) int64, the steps lived at the first and at the latest goal that another one
            followed.
        drops: (N,) float32, the drops charged up to the latest exchange (lift.LiftState.events, both phases).
    """

    def __init__(self, num_envs: int, device) -> None:
        self.clock_offset = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.first_arrival = torch.zeros_like(self.clock_offset)
        self.latest_arrival = torch.zeros_like(self.clock_offset)
        self.drops = torch.zeros(num_envs, device=device)
        self._kept = torch.zeros(num_envs, KEPT_COLUMNS, device=device)
        self._everyone = torch.arange(num_envs, device=device)
        self._exchange, self._back = KernelLaunch(_exchange_goal, device), KernelLaunch(_give_back, device)

    def reset_rows(self) -> list:
        """The (buffer, value) row fills of a reset."""
        return [(self.clock_offset, 0), (self.first_arrival, 0), (self.latest_arrival, 0), (self.drops, 0.0)]

    def exchange(self, tracker, sampler) -> None:
        """The exchange of the control step (the module docstring): two launches over every environment, masked by
        ``ladder.switch_due``. ``sampler`` draws the goals (goal_pose.GoalSampler)."""
        ladder, lift, ledger, env = tracker.ladder, tracker.lift, tracker.best_progress, tracker._env
        robot, object_pose = tracker._robot.data, tracker._asset.data.root_link_pose_w.torch
        sampler.draw_next(ladder.switch_due, robot.joint_pos.torch, robot.root_link_pose_w.torch, object_pose,
                          tracker.final_target_palm_position_object, tracker.final_target_palm_quaternion_object,
                          lift.goal_pose, lift.goal_pose_w)
        clock = env.max_episode_length - round(NEXT_GOAL_TIME_S / env.step_dt)
        self._exchange(len(ladder.switch_due), (
            ladder.switch_due, ladder.K, clock, env.episode_length_buf, ladder.goals_reached, ladder.h, ladder.confirmed_mask,
            ladder.c, ladder.hold_best, ladder.lift_streak, ladder.d, ladder.c_d, object_pose, lift.goal_pose_w,
            tracker.goal_errors.slot, tracker.goal_errors.centroid_m, tracker.current_possession, lift.goal_start_error,
            lift.hold_ticks, lift.interval_hold, lift.goal_ticks, lift.interval_goal, lift.events, lift.goal_error, ledger.best,
            ledger.shadow, ledger.gap, ledger.goal_origin, ledger.goal_armed, ledger.goal_funded, ledger.critic,
            ledger.goal_paid, ledger.reset_slack, ledger.reset_repaid, self.clock_offset, self.first_arrival,
            self.latest_arrival, self.drops, self._kept))

    def give_back(self, ids, tracker) -> None:
        """Before the statistics of the ending episodes ``ids`` (None, a slice or indices): the values of the first arrival
        where a later goal followed it."""
        lift, ledger, ids = tracker.lift, tracker.best_progress, row_index(ids)
        if isinstance(ids, slice):
            ids = self._everyone[ids]
        self._back(len(ids), (ids, tracker.ladder.ended_given, self._kept, lift.events, lift.goal_error, ledger.goal_paid,
                              ledger.reset_slack, ledger.reset_repaid))


def next_goal_contract() -> dict:
    """The checkpoint's record of the exchange (the draw: goal_pose.goal_pose_contract)."""
    from .ladder import GOALS_PER_EPISODE, STRICT_ROW_TOTAL

    return {"goals_per_episode": GOALS_PER_EPISODE, "payment_per_goal": STRICT_ROW_TOTAL,
            "rule": "after_the_rewards_and_resets_of_the_step_that_confirms_row_12_and_before_its_observations_row_12_alone_is_"
                    "taken_back_and_the_records_of_the_way_to_the_goal_start_at_the_new_errors_unpaid",
            "time_per_later_goal_s": NEXT_GOAL_TIME_S, "statistics": "those_of_the_first_goal"}


__all__ = ["KEPT_COLUMNS", "NEXT_GOAL_TIME_S", "NextGoals", "next_goal_contract"]

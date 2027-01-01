"""The log of the goals after the first one (``Metrics/next_goal/``, log only)."""

from __future__ import annotations

import torch

from . import episode_log_kernels as kernels
from .tolerances import GOAL_FINAL_POSITION_M, GOAL_FINAL_ROTATION_RAD


class NextGoalLog:
    """How the ended training episodes went on after their first goal. An episode that reached ``g`` goals and was ``given``
    later ones reached max(g - 1, 0) of these; the one given last can be left unreached.

    - ``goals_reached``, ``goals_reached_after_first``: g per episode, over all of them and over those with g >= 1.
    - ``reached_share``: the later goals reached over those given; ``time_s``: the time to reach one, over those reached.
    - ``step_share``: the environment steps lived after the first arrival over all steps lived.
    - ``dropped_share``, ``failed_share``: over the later goals given, those left unreached after a drop since the switch to
      them, and those without a drop where the episode ended in a failure.
    - ``position_within_share``, ``rotation_within_share``: over the unreached ones left, which ran out of time, those whose
      error at the end is within the final tolerance (an error that is not finite is not).

    Device sums and counts, [sum, count] pairs with the same tags every update, one host transfer per drain (pooled over the
    ranks by the logger)."""

    TAGS = tuple(f"Metrics/next_goal/{name}" for name in (
        "goals_reached", "goals_reached_after_first", "reached_share", "time_s", "step_share", "dropped_share",
        "failed_share", "position_within_share", "rotation_within_share"))

    def __init__(self, tracker) -> None:
        self.tracker = tracker
        # Per tag the sum and the count.
        self.sums = torch.zeros(2, len(self.TAGS), dtype=torch.float64, device=tracker.ladder.ended_goals.device)

    def add(self, ids: torch.Tensor, weight: torch.Tensor | None = None) -> None:
        """The ended episodes of ``ids``, before anything of them is overwritten; ``weight`` (len(ids),) float64 1 for a
        counted episode, 0 for one the solver fault ended (None: all counted); no host synchronization."""
        tracker = self.tracker
        ladder, lift, goals, env = tracker.ladder, tracker.lift, tracker.next_goals, tracker._env
        kernels.add_episodes(self, kernels.next_goal_episodes, ids, weight, (
            env.step_dt, GOAL_FINAL_POSITION_M, GOAL_FINAL_ROTATION_RAD, ladder.ended_goals, ladder.ended_given,
            ladder.step_failed, lift.events, lift.goal_error, goals.first_arrival, goals.latest_arrival, goals.clock_offset,
            goals.drops, env.episode_length_buf, self.sums))

    def clear(self) -> None:
        self.sums.zero_()

    def drain(self) -> dict[str, list[float]]:
        """{tag: [sum, count]} since the last drain (one host transfer)."""
        sums, counts = self.sums.cpu().tolist()
        self.clear()
        return {tag: [total, count] for tag, total, count in zip(self.TAGS, sums, counts, strict=True)}


__all__ = ["NextGoalLog"]

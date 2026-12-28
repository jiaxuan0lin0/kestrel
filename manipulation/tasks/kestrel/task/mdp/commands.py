"""The object's goal pose as the environment's command: the next one where the object has reached it (course/next_goal.py)."""

from __future__ import annotations

import torch
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils.configclass import configclass

from ...core.task_state.tracker import get_task_state


class ObjectGoal(CommandTerm):
    """The goal pose of the object in the frame of the robot base, (N, 7) (position, xyzw; lift.LiftState.goal_pose).

    The start of an episode draws the first one (mdp/reset.KestrelReset.goals). The environment calls ``compute`` after the
    rewards and the resets of a control step and before its observations: there the next one is given where the object has
    reached the present one, never by time (no resampling)."""

    @property
    def command(self) -> torch.Tensor:
        return get_task_state(self._env).lift.goal_pose

    def reset(self, env_ids=None) -> dict[str, torch.Tensor]:
        return {}

    def compute(self, dt: float) -> None:
        self._update_command()

    def _update_command(self) -> None:
        env = self._env
        get_task_state(env).exchange_goals(env.event_manager.get_term_cfg("reset_scene").func.goals)

    def _update_metrics(self) -> None:
        pass

    def _resample_command(self, env_ids) -> None:
        pass


@configclass
class KestrelCommandsCfg:
    object_goal = CommandTermCfg(class_type=ObjectGoal, resampling_time_range=(0.0, 0.0))

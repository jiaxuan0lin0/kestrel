"""The Kestrel actor's inputs (the user 12-08): the delivered object pose's age and the reference progress are not
actor inputs; the critic reads each once - the age as a column of its sensing context, the progress (of the simulated
state) as its own group."""
from __future__ import annotations

from manipulation.tasks.kestrel.core.mdp.observations import (
    ARM_STATE_OBSERVATION_DIM, GOAL_PROGRESS_KEY, POLICY_TAIL_DIM)
from manipulation.tasks.kestrel.core.sensing.sensor_model import SENSOR_CONTEXT_COLUMNS, SENSOR_CONTEXT_KEY
from manipulation.tasks.kestrel.task.mdp.observations import (
    KestrelObservationsCfg, ReferenceProgressObservation)
from manipulation.tasks.kestrel.task.runner_cfg import KestrelRunnerCfg


def _terms(group) -> dict:
    return {name: value for name, value in vars(group).items() if hasattr(value, "func")}


def _groups(observations) -> dict:
    return {name: group for name, group in vars(observations).items() if group is not None and _terms(group)}


def test_the_actor_reads_no_pose_age_and_the_critic_reads_it_once():
    """The actor's policy group (and the critic's simulated copy of it) holds no age column. The age is the sensing
    context's column 15, the only observation term column of that name, and the critic reads the sensing context once,
    the actor not at all."""
    observations = KestrelObservationsCfg()
    runner = KestrelRunnerCfg()
    policy = list(_terms(observations.policy))
    assert policy == ["proprioception", "object_pose_in_palm", "object_pose_in_base", "goal_error", "target_condition",
                      "goal_error_magnitude"]
    assert list(_terms(observations.policy_true)) == policy
    holders = [(group_name, term_name) for group_name, group in _groups(observations).items()
               for term_name, term in _terms(group).items()
               if "object_pose_age_s" in getattr(term.func, "COLUMNS", ())]
    assert holders == [(SENSOR_CONTEXT_KEY, "context")]
    assert SENSOR_CONTEXT_COLUMNS.count("object_pose_age_s") == 1
    assert SENSOR_CONTEXT_COLUMNS.index("object_pose_age_s") == 15
    assert SENSOR_CONTEXT_KEY not in runner.obs_groups["actor"]
    assert runner.obs_groups["critic"].count(SENSOR_CONTEXT_KEY) == 1


def test_the_actor_reads_no_reference_progress_and_the_critic_reads_it_once():
    """The policy group ends with the goal error magnitude: 192 columns on the FR3-mounted hand (127 state + 31 goal
    error + 32 target condition + 2 magnitudes). The reference progress is the critic's goal_progress group alone, of
    the simulated state, read once and running-normalized; no other group holds the term."""
    observations = KestrelObservationsCfg()
    runner = KestrelRunnerCfg()
    assert (ARM_STATE_OBSERVATION_DIM, POLICY_TAIL_DIM) == (127, 65)
    holders = [(group_name, term_name, dict(term.params)) for group_name, group in _groups(observations).items()
               for term_name, term in _terms(group).items() if term.func is ReferenceProgressObservation]
    assert holders == [(GOAL_PROGRESS_KEY, "progress", {"measured": False})]
    assert GOAL_PROGRESS_KEY not in runner.obs_groups["actor"]
    assert runner.obs_groups["critic"].count(GOAL_PROGRESS_KEY) == 1
    assert runner.critic.normalized_columns[GOAL_PROGRESS_KEY] == [[0, 2]]
    assert GOAL_PROGRESS_KEY not in runner.actor.normalized_columns

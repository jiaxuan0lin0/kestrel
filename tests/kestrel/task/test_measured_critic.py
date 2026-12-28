"""The Kestrel critic reads the actor's sensing-dependent inputs exactly as the actor reads them
(core/rl/runner_cfg.configure_measured_critic), next to the simulated copies and encoded like them."""
from __future__ import annotations

import torch
from tensordict import TensorDict

from manipulation.tasks.kestrel.core.mdp.observations import (
    ARM_EXECUTED_VELOCITY_COLUMNS, ARM_STATE_OBSERVATION_DIM, FINAL_GRASP_TARGET_DIM, GOAL_ERROR_DIM, OBJECT_INDEX_DIM,
    POLICY_TAIL_DIM)
from manipulation.tasks.kestrel.core.rl.model import model as model_module
from manipulation.tasks.kestrel.core.scene.physics_context import PHYSICS_CONTEXT_DIM
from manipulation.tasks.kestrel.core.sensing.sensor_model import SENSOR_CONTEXT_DIM
from manipulation.tasks.kestrel.task.runner_cfg import KestrelRunnerCfg

N = 6
# The FR3-mounted hand's policy group (observations.ArmPolicyObservationCfg): 192 columns, the object index at 158, the
# final target to 190, the goal error magnitude last, the executed arm velocity (a command) at [36, 43).
POLICY_WIDTH = ARM_STATE_OBSERVATION_DIM + POLICY_TAIL_DIM
OBJECT_INDEX_COLUMN = ARM_STATE_OBSERVATION_DIM + GOAL_ERROR_DIM
FINAL_TARGET_END = OBJECT_INDEX_COLUMN + OBJECT_INDEX_DIM + FINAL_GRASP_TARGET_DIM
COMMAND_START, COMMAND_END = ARM_EXECUTED_VELOCITY_COLUMNS


def _measured(policy):
    """The actor's sensing-dependent columns: all but the executed arm velocity and the target condition."""
    return torch.cat((policy[:, :COMMAND_START], policy[:, COMMAND_END:OBJECT_INDEX_COLUMN],
                      policy[:, FINAL_TARGET_END:]), dim=-1)


def test_the_critic_reads_the_actors_measured_inputs_bit_for_bit():
    """At several steps whose actor reading differs from the simulated state (noise, delay, held frames): the critic's
    measured block before normalization is the actor's policy group without its target condition and its executed arm
    velocity, and the goal columns as the actor reads them (from its measured object pose), bit for bit; the
    target condition and the executed arm velocity enter once, through policy_true. The measured policy columns follow
    policy_true's and pass the critic's running normalizer with their own statistics, the hand joint reading too as plain
    columns; the measured goal columns enter raw like object_goal_true."""
    cfg = KestrelRunnerCfg()
    # The runner inserts the held feed-forward command after the policy group
    # (apply_hand_feedforward_observation_groups).
    groups = cfg.obs_groups["critic"][:1] + ["feedforward_command"] + cfg.obs_groups["critic"][1:]
    assert groups[groups.index("final_band_hand_progress") + 1:] == ["object_shape", "policy",
                                                                   "object_goal",
                                                                   "hand_joint_reading", "sensor_context",
                                                                   "physics_context", "object_velocity",
                                                                   "hand_object_geometry_true",
                                                                   "policy_block"]
    widths = {"policy": POLICY_WIDTH, "policy_true": POLICY_WIDTH, "goal_progress": 2, "feedforward_command": 22,
              "grasp_critic_context": 3,
              "lift_context": 10, "object_goal": 18, "object_goal_true": 18, "sensor_context": SENSOR_CONTEXT_DIM,
              "ladder_context": 20, "contact_stage_context": 1, "best_progress_gap": 50,
              "physics_context": PHYSICS_CONTEXT_DIM, "object_velocity": 6, "object_shape": 30, "hand_joint_reading": 22, "policy_block": 1}
    generator = torch.Generator().manual_seed(11)

    def step_observation():
        obs = {group: torch.randn(N, widths.get(group, 3), generator=generator) for group in groups}
        obs["policy_block"] = torch.randint(0, cfg.critic.policy_blocks, (N, 1), generator=generator).float()
        # The actor's reading: the simulated state with the sensing model's errors; the target condition, the executed
        # arm velocity and the commanded rise are the same in both.
        obs["policy"] = obs["policy_true"] + 0.01 * torch.randn(N, POLICY_WIDTH, generator=generator)
        obs["policy"][:, OBJECT_INDEX_COLUMN:FINAL_TARGET_END] = obs["policy_true"][:, OBJECT_INDEX_COLUMN:FINAL_TARGET_END]
        obs["policy"][:, COMMAND_START:COMMAND_END] = obs["policy_true"][:, COMMAND_START:COMMAND_END]
        obs["object_goal"] = obs["object_goal_true"] + 0.003
        return TensorDict(obs, [N])

    obs = step_observation()
    critic = model_module.GoalConditionedPointNetModel(
        obs=obs, obs_groups={"critic": groups}, obs_set="critic", output_dim=1, hidden_dims=[16],
        obs_normalization=True, policy_group="policy_true", column_selections=cfg.critic.column_selections,
        normalized_selections=cfg.critic.normalized_selections, normalized_columns=cfg.critic.normalized_columns,
        policy_block_group=cfg.critic.policy_block_group, policy_blocks=cfg.critic.policy_blocks,
        policy_block_embedding_dim=cfg.critic.policy_block_embedding_dim)
    measured = OBJECT_INDEX_COLUMN + POLICY_WIDTH - FINAL_TARGET_END - (COMMAND_END - COMMAND_START)
    true_width = POLICY_WIDTH - 1
    assert (POLICY_WIDTH, measured) == (192, 153)
    assert critic.group_columns["policy"] == (true_width, true_width + measured)
    plain = [block for block in critic.fused_blocks if block.normalization == "plain"]
    assert plain[0].start == true_width + measured and plain[-1].end == critic.normalized_non_point_dim
    raw = {block.group: block.ranges for block in critic.fused_blocks if block.normalization == "raw"}
    assert raw["object_goal"] == raw["object_goal_true"] == ((0, 18),)
    for _ in range(3):
        non_point = critic._compact_observations(obs)
        start, end = critic.group_columns["policy"]
        actor = _measured(obs["policy"])
        assert end - start == measured and torch.equal(non_point[:, start:end], actor)
        # The critic's own statistics: the measured segment's running mean is its own data's.
        normalizer = critic.obs_normalizer
        previous_mean = normalizer._mean[:, start:end].clone()
        count = int(normalizer.count)
        critic.update_normalization(obs)
        expected_mean = previous_mean + N / (count + N) * (actor.mean(0, keepdim=True) - previous_mean)
        torch.testing.assert_close(normalizer._mean[:, start:end], expected_mean, rtol=1e-6, atol=1e-6)
        fused = critic._fused_features(obs)
        torch.testing.assert_close(fused[:, start:end], (actor - normalizer._mean[:, start:end])
                                   / (normalizer._std[:, start:end] + normalizer.eps), rtol=0, atol=0)
        true = _measured(obs["policy_true"])
        assert not torch.equal(non_point[:, start:end], true)
        start, end = critic.group_columns["object_goal"]
        assert end - start == 18 and torch.equal(non_point[:, start:end], obs["object_goal"])
        assert torch.equal(fused[:, start:end], obs["object_goal"])
        # The unclamped hand joint reading of the actor's hand-object geometry enters whole, raw.
        start, end = critic.group_columns["hand_joint_reading"]
        assert end - start == 22 and torch.equal(non_point[:, start:end], obs["hand_joint_reading"])
        assert critic.raw_observation_dim == sum(value.shape[-1] for value in obs.values()) - 1 - (
            POLICY_WIDTH - measured)
        critic(obs)
        obs = step_observation()

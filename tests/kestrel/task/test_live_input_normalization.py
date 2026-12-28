"""The Kestrel models' inputs live from the episode's first step pass the running normalizer with their own running
statistics (runner_cfg.normalized_columns: the critic's reference progress, the held feed-forward command, the object
shape, the critic's remaining time, hand joint reading, sensing and physics draws); what is left to the object's goal and the
columns a band or a latch gates enter raw, and the goal's input weights start like any other column's."""
from __future__ import annotations

import copy

import torch
from tensordict import TensorDict

from manipulation.tasks.kestrel.core.mdp.observations import ARM_STATE_OBSERVATION_DIM, POLICY_TAIL_DIM
from manipulation.tasks.kestrel.core.rl.model.model import GoalConditionedPointNetModel
from manipulation.tasks.kestrel.core.scene.physics_context import PHYSICS_CONTEXT_DIM
from manipulation.tasks.kestrel.core.sensing.sensor_model import SENSOR_CONTEXT_DIM
from manipulation.tasks.kestrel.task.runner_cfg import KestrelRunnerCfg

N = 4096
POLICY_WIDTH = ARM_STATE_OBSERVATION_DIM + POLICY_TAIL_DIM
WIDTHS = {"policy": POLICY_WIDTH, "policy_true": POLICY_WIDTH, "goal_progress": 2, "feedforward_command": 22,
          "object_goal": 18,
          "object_goal_true": 18, "object_shape": 41, "ladder_context": 20,
          "grasp_critic_context": 3, "contact_stage_context": 2, "contact_memory_context": 4, "lift_context": 10,
          "final_band_pose_progress": 2, "final_band_hand_progress": 2,
          "hand_joint_reading": 22, "sensor_context": SENSOR_CONTEXT_DIM, "physics_context": PHYSICS_CONTEXT_DIM,
          "object_velocity": 6, "policy_block": 1}
# The (A) columns of each role (group -> its normalized columns) and the (B) columns that stay raw.
LIVE = {"actor": {"feedforward_command": ((0, 22),), "object_shape": ((0, 41),)},
        "critic": {"goal_progress": ((0, 2),), "feedforward_command": ((0, 22),),
                   "grasp_critic_context": ((0, 1),), "object_shape": ((0, 41),), "hand_joint_reading": ((0, 22),),
                   "sensor_context": ((0, SENSOR_CONTEXT_DIM),), "physics_context": ((0, PHYSICS_CONTEXT_DIM),)}}
RAW = {"actor": {"object_goal": ((0, 18),)},
       "critic": {"object_goal": ((0, 18),), "object_goal_true": ((0, 18),), "lift_context": ((0, 10),),
                  "ladder_context": ((0, 20),), "grasp_critic_context": ((1, 3),),
                  "contact_stage_context": ((0, 2),), "contact_memory_context": ((0, 4),),
                  "final_band_pose_progress": ((0, 2),),
                  "final_band_hand_progress": ((0, 2),), "object_velocity": ((0, 6),)}}
# The (A) columns' data: uncentred (mean 2 + column / 10, std 0.3); a shift moves every one of them.
MEAN, STD = 2.0, 0.3


def _groups(cfg, role):
    """The role's groups as the runner builds them: the held feed-forward command after the policy group."""
    groups = list(cfg.obs_groups[role])
    return groups[:1] + ["feedforward_command"] + groups[1:]


def _observation(cfg, seed, shift=0.0):
    generator = torch.Generator().manual_seed(seed)
    groups = dict.fromkeys(_groups(cfg, "actor") + _groups(cfg, "critic"))
    obs = {group: MEAN + torch.arange(WIDTHS.get(group, 3)) / 10 + STD * torch.randn(N, WIDTHS.get(group, 3),
                                                                                  generator=generator)
           for group in groups}
    obs["policy_block"] = torch.randint(0, cfg.critic.policy_blocks, (N, 1), generator=generator).float()
    for group, ranges in {**LIVE["actor"], **LIVE["critic"]}.items():
        for start, end in ranges:
            obs[group][:, start:end] += shift
    return TensorDict(obs, [N])


def _model(cfg, obs, role):
    model_cfg = getattr(cfg, role)
    return GoalConditionedPointNetModel(
        obs=obs, obs_groups={role: _groups(cfg, role)}, obs_set=role, output_dim=1, hidden_dims=[16],
        obs_normalization=True, policy_group=model_cfg.policy_group, column_selections=model_cfg.column_selections,
        normalized_selections=model_cfg.normalized_selections, normalized_columns=model_cfg.normalized_columns,
        policy_block_group=model_cfg.policy_block_group, policy_blocks=model_cfg.policy_blocks,
        policy_block_embedding_dim=model_cfg.policy_block_embedding_dim)


def test_the_live_inputs_are_running_normalized_and_the_gated_ones_stay_raw():
    """(A) After normalizer updates on batches of uncentred columns, every live column of the actor and the critic is
    centred with unit scale (up to the normalizer's eps) by running statistics that follow the data; shifting all of
    them by 0.5 moves only their running means (every other statistic and every other fused column bit for bit; their
    own fused values stay the same). (B) The columns a band or a latch gates - the band thermometer, the final-band
    progress, the contact contexts, the critic context's contact forces, lift_context's carried share, object-off-table,
    row counts and slip - and what is left to the object's goal, in the actor's reading and the simulated state (0 at the
    goal; the user 12-27) enter raw, bit for bit; the input weights of the goal's columns are drawn like the others',
    none of them zeroed."""
    cfg = KestrelRunnerCfg()
    for role in ("actor", "critic"):
        model = _model(cfg, _observation(cfg, 0), role)
        plain = {block.group: block.ranges for block in model.fused_blocks if block.normalization == "plain"}
        assert plain == LIVE[role]
        shifted_model = copy.deepcopy(model)
        for seed in range(4):
            model.update_normalization(_observation(cfg, seed))
            shifted_model.update_normalization(_observation(cfg, seed, shift=0.5))
        normalizer, shifted_normalizer = model.obs_normalizer, shifted_model.obs_normalizer
        assert int(normalizer.count) == 4 * N
        test = _observation(cfg, 9)
        fused = model._fused_features(test)
        live = torch.zeros(fused.shape[-1], dtype=torch.bool)
        for block in model.fused_blocks:
            columns = [column for start, end in block.ranges or () for column in range(start, end)]
            if block.normalization == "plain":
                start, end = block.start, block.end
                assert end <= model.normalized_non_point_dim
                live[start:end] = True
                raw = test[block.group][:, columns]
                mean = MEAN + torch.tensor(columns, dtype=torch.float32) / 10
                torch.testing.assert_close(normalizer.mean[start:end], mean, atol=2e-2, rtol=0)
                torch.testing.assert_close(normalizer.std[start:end], torch.full((end - start,), STD), atol=0,
                                           rtol=3e-2)
                torch.testing.assert_close(fused[:, start:end], (raw - normalizer._mean[:, start:end])
                                           / (normalizer._std[:, start:end] + normalizer.eps), rtol=0, atol=0)
                torch.testing.assert_close(fused[:, start:end].mean(0), torch.zeros(end - start), atol=8e-2, rtol=0)
                torch.testing.assert_close(fused[:, start:end].std(0),
                                           torch.full((end - start,), STD / (STD + normalizer.eps)), atol=0, rtol=5e-2)
                torch.testing.assert_close(shifted_normalizer.mean[start:end] - normalizer.mean[start:end],
                                           torch.full((end - start,), 0.5), atol=1e-5, rtol=0)
            elif block.normalization == "raw":
                assert block.start >= model.normalized_non_point_dim
                assert torch.equal(fused[:, block.start:block.end], test[block.group][:, columns])
        statistics = live[:normalizer.mean.numel()]
        assert torch.equal(shifted_normalizer.mean[~statistics], normalizer.mean[~statistics])
        assert torch.equal(shifted_normalizer.std[~statistics], normalizer.std[~statistics])
        shifted_fused = shifted_model._fused_features(_observation(cfg, 9, shift=0.5))
        assert torch.equal(shifted_fused[:, ~live], fused[:, ~live])
        torch.testing.assert_close(shifted_fused[:, live], fused[:, live], atol=1e-4, rtol=0)
        raw = {block.group: block for block in model.fused_blocks if block.normalization == "raw"}
        assert {group: raw[group].ranges for group in RAW[role]} == RAW[role]
        for block in (raw[group] for group in ("object_goal", "object_goal_true", "lift_context") if group in raw):
            assert model._fused_input_weight()[:, block.start:block.end].ne(0).all()

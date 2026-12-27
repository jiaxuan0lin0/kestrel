from __future__ import annotations

import torch
from rsl_rl.utils import resolve_callable
from tensordict import TensorDict
from torch import nn

from manipulation.tasks.kestrel.core.mdp.observations import (
    POLICY_OBSERVATION_DIM,
)
from manipulation.tasks.kestrel.core.rl.model.model import (
    NON_POINT_DIM,
    OBJECT_INDEX_COLUMN,
    GoalConditionedPointNetModel,
)
from manipulation.tasks.kestrel.core.rl.runner_cfg import (
    PointNetPlusPlusModelCfg,
    RunnerCfg,
    SqrtGaussianDistributionCfg,
)

SHAPE = 30


def _obs(batch: int, seed: int) -> TensorDict:
    generator = torch.Generator().manual_seed(seed)
    observation = torch.randn(batch, POLICY_OBSERVATION_DIM, generator=generator)
    observation[:, OBJECT_INDEX_COLUMN] = 3.0
    return TensorDict({"policy": observation, "object_shape": torch.randn(batch, SHAPE, generator=generator)},
                      batch_size=[batch])


def test_goal_conditioned_model_fuses_the_normalized_policy_columns_and_the_raw_object_shape() -> None:
    batch_size = 2
    obs = _obs(batch_size, 7)
    actor = GoalConditionedPointNetModel(
        obs=obs,
        obs_groups={"actor": ["policy", "object_shape"]},
        obs_set="actor",
        output_dim=50,
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=SqrtGaussianDistributionCfg().to_dict(),
    )

    actor.update_normalization(obs)
    latent = actor.get_latent(obs)
    actions = actor(obs)

    # The 172 policy inputs (every stage's layout without the object index) and the 30 frozen object-shape columns.
    assert NON_POINT_DIM == 172
    assert latent.shape == (batch_size, 172 + SHAPE)
    assert actions.shape == (batch_size, 50)
    assert actor.obs_normalizer.mean.shape == (NON_POINT_DIM,)
    assert actor.obs_normalizer.count.item() == batch_size
    assert torch.isfinite(latent).all() and torch.isfinite(actions).all()
    torch.testing.assert_close(latent[:, 172:], obs["object_shape"], rtol=0, atol=0)


def test_the_object_index_is_never_an_input_and_no_point_encoder_is_left() -> None:
    obs = _obs(5, 3)
    actor = GoalConditionedPointNetModel(
        obs=obs, obs_groups={"actor": ["policy", "object_shape"]}, obs_set="actor", output_dim=50,
        hidden_dims=[32], distribution_cfg=SqrtGaussianDistributionCfg().to_dict(),
    ).eval()
    changed = obs.clone()
    changed["policy"][:, OBJECT_INDEX_COLUMN] = 7.0
    torch.testing.assert_close(actor.get_latent(obs), actor.get_latent(changed), rtol=0, atol=0)
    policy = obs["policy"]
    expected = torch.cat((policy[:, :OBJECT_INDEX_COLUMN], policy[:, OBJECT_INDEX_COLUMN + 1:], obs["object_shape"]), -1)
    torch.testing.assert_close(actor.get_latent(obs), expected)
    names = list(actor.state_dict())
    assert not [name for name in names if "point" in name.lower()]
    assert not [module for module in actor.modules() if isinstance(module, nn.modules.batchnorm._BatchNorm)]


def test_runner_uses_goal_conditioned_model_without_point_features() -> None:

    cfg = RunnerCfg()
    cfg_dict = cfg.to_dict()
    assert isinstance(cfg.actor, PointNetPlusPlusModelCfg)
    assert isinstance(cfg.critic, PointNetPlusPlusModelCfg)
    assert "point_feature_dim" not in cfg_dict["actor"] and "point_feature_dim" not in cfg_dict["critic"]
    assert cfg.clip_actions is None
    assert isinstance(cfg.actor.distribution_cfg, SqrtGaussianDistributionCfg)
    assert resolve_callable(cfg_dict['actor']['class_name']) is GoalConditionedPointNetModel

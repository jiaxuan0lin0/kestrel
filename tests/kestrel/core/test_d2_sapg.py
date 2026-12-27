"""The D2 actor with SAPG blocks: one std head per block (11-08) over the 28 sampled latents. The block identity after
the recurrence and the split head's latent are tested in test_sapg_identity.py."""
from __future__ import annotations

import math

import pytest
import torch
from tensordict import TensorDict

import manipulation.tasks.kestrel.core.rl.model.model as models
from manipulation.tasks.kestrel.core.mdp.observations import POLICY_OBSERVATION_DIM
from manipulation.tasks.kestrel.core.rl.model.d2 import (
    D2_ACTION_DIM,
    D2_GAUSSIAN_DIM,
    SPLIT_GROUP,
    TEACHER_GROUP,
    D2RecurrentPointNetModel,
)
from manipulation.tasks.kestrel.core.rl.model.model import OBJECT_INDEX_COLUMN
from manipulation.tasks.kestrel.core.rl.runner_cfg import D2NetSqrtGaussianDistributionCfg
from manipulation.tasks.kestrel.core.rl.sapg import POLICY_BLOCK_GROUP as KEY
from tests.kestrel.core.test_d2_actor import _split_state

LANES = 8


def _obs(count, blocks, generator=None):
    policy = torch.randn(count, POLICY_OBSERVATION_DIM, generator=generator)
    policy[:, OBJECT_INDEX_COLUMN] = 0.0
    load = torch.rand(count, 22, generator=generator) * (torch.rand(count, 22, generator=generator) < 0.3)
    return TensorDict({"policy": policy, SPLIT_GROUP: _split_state(count, generator), TEACHER_GROUP: load,
                       KEY: blocks.float()[:, None].clone()}, batch_size=[count])


def _actor():
    torch.manual_seed(0)
    obs = _obs(4, torch.zeros(4, dtype=torch.long))
    groups = {"actor": ["policy", SPLIT_GROUP, KEY], "critic": ["policy", KEY]}
    actor = D2RecurrentPointNetModel(obs, groups, "actor", D2_ACTION_DIM, hidden_dims=[32, 16], distribution_cfg=D2NetSqrtGaussianDistributionCfg().to_dict(),
                                     recurrent_hidden_size=24, split_head={"hidden_dims": [16]},
                                     policy_block_group=KEY, policy_blocks=4, policy_block_embedding_dim=8)
    return actor


def test_the_d2_actor_has_a_28_wide_std_vector_per_block():
    """Every block's own state-independent vector holds the 28 sampled latents' log stds (palm 6, net drives 22); the
    22 load estimates stay deterministic."""
    actor = _actor()
    assert actor.block_log_std.shape == (4, D2_GAUSSIAN_DIM) and not hasattr(actor, "std_mlp")
    # The initial std is the recipe's on every block and dimension: 0.6 (user 12-11).
    obs = _obs(LANES, torch.tensor([0, 1, 2, 3] * 2), torch.Generator().manual_seed(3))
    actor.ensure_memory(LANES)
    with torch.no_grad():
        actor(obs, stochastic_output=True)
    torch.testing.assert_close(actor.distribution.std, torch.full((LANES, D2_GAUSSIAN_DIM), 0.6))
    assert math.isclose(D2NetSqrtGaussianDistributionCfg().init_std, 0.6)
    assert math.isclose(D2NetSqrtGaussianDistributionCfg().net_init_std, 0.6)


import copy
import types

import pytest
import torch
from tensordict import TensorDict

from manipulation.tasks.kestrel.core.rl.model import model as models


def original_inputs(self, obs):
    raw = self._concatenate_observations(obs)
    column = models.OBJECT_INDEX_COLUMN
    return torch.cat((raw[:, :column], raw[:, column + 1:]), dim=-1)


@pytest.mark.parametrize("layout", ["actor", "critic", "hand_critic", "split_groups"])
@pytest.mark.parametrize("objects", [1, 2])
def test_compact_inputs_match_original_model(monkeypatch, layout, objects):
    torch.manual_seed(982)
    width = models.MAGNITUDE_END
    raw = torch.randn(9, width)
    raw[:, models.OBJECT_INDEX_COLUMN] = (torch.arange(9) % objects).float()
    observations = {"policy": raw}
    groups = ["policy"]
    if layout in ("critic", "hand_critic"):
        observations["stage_progress"] = torch.randn(9, 2)
        groups.append("stage_progress")
        if layout == "hand_critic":
            observations["hand_stage_progress"] = torch.randn(9, 3)
            groups.append("hand_stage_progress")
    obs = TensorDict(observations, [9])
    model = models.GoalConditionedPointNetModel(
        obs=obs, obs_groups={"critic": groups}, obs_set="critic", output_dim=1,
        hidden_dims=[16], obs_normalization=True,
    )
    if layout == "split_groups":
        # Constructor layout is now policy + bypass groups. Exercise the same extraction
        # kernel across a split at the index column after building that valid model.
        split = models.OBJECT_INDEX_COLUMN + 1
        obs = TensorDict({"left": raw[:, :split], "right": raw[:, split:]}, [9])
        policy, *rest = model.fused_blocks
        model.fused_blocks = (policy._replace(group="left"), models.FusedBlock("right", None, policy.end, policy.end,
                                                                                 "raw"))
    baseline = copy.deepcopy(model)
    baseline._compact_observations = types.MethodType(original_inputs, baseline)
    model.update_normalization(obs)
    baseline.update_normalization(obs)
    for key, value in model.obs_normalizer.state_dict().items():
        torch.testing.assert_close(value, baseline.obs_normalizer.state_dict()[key], rtol=0, atol=0)
    result, expected = model(obs), baseline(obs)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    result.square().sum().backward()
    expected.square().sum().backward()
    for actual, old in zip(model.parameters(), baseline.parameters()):
        torch.testing.assert_close(actual.grad, old.grad, rtol=0, atol=0)
    nonpoint = model._compact_observations(obs)
    assert nonpoint.shape == (9, model.non_point_dim)
    # The object index column never reaches the network.
    changed = obs.clone()
    raw_changed = changed["left" if layout == "split_groups" else "policy"]
    raw_changed[:, models.OBJECT_INDEX_COLUMN] += 5.0
    torch.testing.assert_close(model._compact_observations(changed), nonpoint, rtol=0, atol=0)

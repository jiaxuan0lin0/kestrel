"""Playback's inference policy executes the actor's mean environment actions (D2: env_actions of the actor)."""
import torch

from manipulation.tasks.kestrel.core.rl.playback import EnvActionPolicy, PlaybackRunner


class _D2Actor(torch.nn.Module):
    """Stored actions [mean, load]; the environment format differs (stands in for the D2 split)."""

    def __init__(self):
        super().__init__()
        self.resets = []

    def forward(self, obs):
        return torch.cat((obs["policy"], torch.sigmoid(obs["policy"])), dim=-1)

    def env_actions(self, actions, obs):
        return actions * 2.0 + obs["policy"].sum(dim=-1, keepdim=True)

    def reset(self, dones=None, hidden_state=None):
        self.resets.append((dones, hidden_state))


class _PlainActor(torch.nn.Module):
    def forward(self, obs):
        return obs["policy"]


class _Algorithm:
    def __init__(self, actor):
        self.actor = actor
        self.eval_calls = 0

    def eval_mode(self):
        self.eval_calls += 1

    def get_policy(self):
        return self.actor


def _runner(actor):
    runner = PlaybackRunner.__new__(PlaybackRunner)
    runner.alg = _Algorithm(actor)
    return runner


def test_a_d2_actor_plays_its_env_actions_not_the_stored_action():
    actor = _D2Actor()
    runner = _runner(actor)
    policy = runner.get_inference_policy(device="cpu")
    assert isinstance(policy, EnvActionPolicy)
    assert runner.alg.eval_calls == 1
    obs = {"policy": torch.tensor([[0.5, -1.0], [2.0, 0.25]])}
    stored = actor(obs)
    executed = policy(obs)
    assert torch.equal(executed, actor.env_actions(stored, obs))
    assert not torch.equal(executed, stored)
    dones = torch.tensor([True, False])
    policy.reset(dones)
    assert len(actor.resets) == 1 and actor.resets[0][0] is dones


def test_an_actor_without_env_actions_is_returned_unchanged():
    actor = _PlainActor()
    policy = _runner(actor).get_inference_policy(device="cpu")
    assert policy is actor

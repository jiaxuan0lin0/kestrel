"""The actor's exploration std without SAPG (Grasp's and PoseSearch's actor): one state-independent log std vector, the
parameter itself (no head, no bound); the critic has none. The std form is no option."""
import copy
from types import SimpleNamespace

import pytest
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict
from torch import nn

from manipulation.tasks.kestrel.core.rl.model import model as model_module
from manipulation.tasks.kestrel.core.rl.model.model import STD_CONTRACT, STD_VECTOR_KEY
from manipulation.tasks.kestrel.core.rl.ppo import (
    KestrelPPO,
    _ConditionalStdActor,
)
from manipulation.tasks.kestrel.core.rl.runner import (
    check_conditional_std_load,
)
from manipulation.tasks.kestrel.core.rl.runner_cfg import RunnerCfg


def _models(monkeypatch, *, hand=True, contact=False):
    # Representative bypass-group widths are fixture data; no concrete stage import is needed.
    CONTACT_CRITIC_CONTEXT_DIM, GRASP_CRITIC_CONTEXT_DIM, GRASP_CRITIC_CONTEXT_KEY = 5, 3, "critic_context"
    obs = TensorDict({"policy": torch.randn(8, model_module.POLICY_OBSERVATION_DIM),
                      "stage_progress": torch.randn(8, 2), "hand_stage_progress": torch.randn(8, 2 if contact else 3),
                      "contact_critic_context": torch.rand(8, CONTACT_CRITIC_CONTEXT_DIM),
                      GRASP_CRITIC_CONTEXT_KEY: torch.rand(8, GRASP_CRITIC_CONTEXT_DIM)}, [8])
    obs["policy"][:, model_module.OBJECT_INDEX_COLUMN] = 0.
    # Grasp's critic with the hand progress also reads its context.
    critic = (["policy", "stage_progress", "hand_stage_progress", "contact_critic_context"] if contact
              else ["policy", "stage_progress"] + (["hand_stage_progress", GRASP_CRITIC_CONTEXT_KEY] if hand else []))
    groups = {"actor": ["policy"], "critic": critic}
    kwargs = dict(obs=obs, obs_groups=groups, hidden_dims=[16, 12, 8], obs_normalization=True)
    actor = model_module.GoalConditionedPointNetModel(**kwargs, obs_set="actor", output_dim=50,
        distribution_cfg={"class_name": "manipulation.tasks.kestrel.core.rl.model.action_distribution:SqrtGaussianDistribution",
                          "init_std": .35})
    critic = model_module.GoalConditionedPointNetModel(**kwargs, obs_set="critic", output_dim=1)
    actor, critic
    return SimpleNamespace(actor=actor, critic=critic,
                           optimizer=torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=.001)), obs


def test_the_std_is_one_state_independent_vector_and_the_form_no_option(monkeypatch):
    alg, obs = _models(monkeypatch)
    actor = alg.actor
    assert actor.block_log_std.shape == (1, 50) and alg.critic.block_log_std is None
    assert not hasattr(actor, "std_mlp") and not hasattr(actor, "std_form")
    assert dict(actor.named_parameters())[STD_VECTOR_KEY] is actor.block_log_std
    assert "distribution.log_std_param" not in dict(actor.named_parameters())
    assert not hasattr(RunnerCfg().actor, "std_form"), "agent.actor.std_form is no override"
    with pytest.raises(TypeError, match="std_form"):
        model_module.GoalConditionedPointNetModel(obs, {"actor": ["policy"]}, "actor", 50, std_form="block_head",
                                                  distribution_cfg={"class_name": "manipulation.tasks.functional_"
                                                                    "grasping.core.rl.model.action_distribution:"
                                                                    "SqrtGaussianDistribution"})
    with pytest.raises(ModuleNotFoundError):
        __import__("manipulation.tasks.kestrel.core.rl.model.conditional_std")
    assert STD_CONTRACT["log_std_bounds"] == {"upper": 0.0, "lower": None} and STD_CONTRACT["input"] == "none"


def test_the_std_reads_no_state_and_trains_no_encoder_or_mean(monkeypatch):
    alg, obs = _models(monkeypatch)
    actor = alg.actor
    actor(obs, stochastic_output=True)
    torch.testing.assert_close(actor.output_std, torch.full((8, 50), .35))
    with torch.no_grad():
        actor.block_log_std.normal_(std=.2)
    mean, log_std = actor.policy_stats(obs)
    assert torch.equal(log_std, actor.block_log_std.detach().expand(8, -1)), "the same std on every row"
    other = obs.clone()
    other["policy"] = torch.randn_like(other["policy"])
    other["policy"][:, model_module.OBJECT_INDEX_COLUMN] = 0.
    assert torch.equal(actor.policy_stats(other)[1], log_std), "whatever the observation"
    log_std.square().mean().backward()
    assert all(p.grad is None for p in actor.mlp.parameters())
    assert float(actor.block_log_std.grad.abs().sum()) > 0
    actor(obs, stochastic_output=True)
    torch.testing.assert_close(actor.output_mean, mean)
    torch.testing.assert_close(actor.output_std.log(), log_std)
    actions = torch.randn_like(mean)
    expected = (torch.distributions.Normal(mean, log_std.exp()).log_prob(actions).sum(-1)
                - actor.distribution.log_abs_det_jacobian(actions).sum(-1))
    torch.testing.assert_close(actor.get_output_log_prob(actions), expected)
    torch.testing.assert_close(actor.get_kl_divergence((mean, log_std.exp()), actor.output_distribution_params), torch.zeros(8))


def test_an_actor_with_std_vectors_loads_only_a_checkpoint_with_them(monkeypatch):
    new, _ = _models(monkeypatch)
    other = SimpleNamespace(actor=nn.Linear(1, 1))
    native = {"actor_state_dict": copy.deepcopy(new.actor.state_dict())}
    without = {"actor_state_dict": {name: value for name, value in native["actor_state_dict"].items()
                                    if name != STD_VECTOR_KEY}}
    head = {"actor_state_dict": {**without["actor_state_dict"], "std_mlp.0.weight": torch.zeros(16, 430)}}
    # The entry as the checkpoint contract records it (core/checkpoint/shared_contract.py): with the initial std.
    declared = {"shared": {"exploration": {**STD_CONTRACT, "initial_std": {"init_std": 0.6, "net_init_std": 0.6}}}}
    undeclared = {"shared": {"exploration": {}}}
    old_head = {"shared": {"exploration": {"kind": "conditional_std_sqrt_log", "form": "block_head",
                                           "log_std_bounds": [-6.0, 0.0]}}}
    assert check_conditional_std_load(native, new, declared) is native
    assert check_conditional_std_load(without, other, undeclared) is without
    with pytest.raises(ValueError, match="contract disagree"):
        check_conditional_std_load(without, new, declared)
    with pytest.raises(ValueError, match="contract disagree"):
        check_conditional_std_load(native, new, undeclared)
    with pytest.raises(ValueError, match="loads only a checkpoint with std vectors"):
        check_conditional_std_load(head, new, old_head)
    with pytest.raises(ValueError, match="requires an actor with std vectors"):
        check_conditional_std_load(native, other, declared)


def test_failed_update_restores_actual_actor_and_kl_override(monkeypatch):
    alg, obs = _models(monkeypatch)
    algorithm = KestrelPPO(alg.actor, alg.critic, RolloutStorage("rl", 8, 4, obs, [50], "cpu"),
                                 num_learning_epochs=1, num_mini_batches=2, learning_rate=3e-4, desired_kl=.02)
    actor = algorithm.actor
    original = actor.get_kl_divergence

    def fail(self):
        assert self.actor is not actor, "the update runs on the std-recording proxy"
        raise RuntimeError("intentional update failure")

    monkeypatch.setattr(PPO, "update", fail)
    with pytest.raises(RuntimeError, match="intentional"):
        algorithm.update()
    assert algorithm.actor is actor and actor.get_kl_divergence == original
    assert "get_kl_divergence" not in vars(actor)


def test_the_update_proxy_records_the_acting_std_and_passes_the_entropy_through():
    std = torch.cat((torch.full((4, 6), .2), torch.full((4, 44), .5)), dim=-1)
    actor = SimpleNamespace(distribution=SimpleNamespace(std=std), output_entropy=torch.zeros(4))
    measurements = []
    assert _ConditionalStdActor(actor, measurements).output_entropy is actor.output_entropy
    torch.testing.assert_close(measurements, [torch.tensor([.2, .5])])

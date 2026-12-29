"""agent.attention_project_square_decay / attention_output_projection_square_decay (user 12-23): both roles' hand-object
attention project and output_projection weights shrink by kappa * (rate / r0)^2 before every optimizer step, in place and
in their role's main group; a checkpoint without the decay resumes with it through the attention_square_decay amendment."""
from __future__ import annotations

import copy

import pytest
import torch

from manipulation.tasks.kestrel.core.checkpoint.schema import IncompatibleCheckpoint
from manipulation.tasks.kestrel.core.checkpoint.store import require_equal
from manipulation.tasks.kestrel.core.rl.model.hand_object_attention import HandObjectAttention
from manipulation.tasks.kestrel.task import runner as stage
from tests.kestrel.core.test_head_square_decay import _alg as _head_alg

KAPPA = {"project": 0.04, "output_projection": 0.4}


def _alg():
    alg, _ = _head_alg()
    alg.configure_head_square_decay(actor=0.04, critic=0.04)
    groups = {group["name"]: group for group in alg.optimizer.param_groups}
    for role, model in (("actor", alg.actor), ("critic", alg.critic)):
        model.hand_object_attention = HandObjectAttention(activation_checkpoint=False)
        groups[role]["params"].extend(model.hand_object_attention.parameters())
    return alg


def test_the_two_weights_of_both_roles_shrink_at_their_roles_rate_and_nothing_else_of_the_module_moves():
    alg = _alg()
    layout = [(group["name"], len(group["params"])) for group in alg.optimizer.param_groups]
    alg.configure_attention_square_decay(**KAPPA)
    assert [(group["name"], len(group["params"])) for group in alg.optimizer.param_groups] == layout
    assert len(alg.attention_square_decay_contract()["tensors"]) == 4
    alg.critic_learning_rate = 3e-3                                   # high rates: one step's shrink is applied at once
    for rate in (2e-3, 4e-3):
        for group in alg.optimizer.param_groups:
            group["lr"] = rate                                        # the hook resets the critic's fixed groups
        before = {}
        for role, model in (("actor", alg.actor), ("critic", alg.critic)):
            for p in model.parameters():
                p.grad = torch.zeros_like(p)                          # Adam's own step is 0: the decay alone acts
            before[role] = {name: p.detach().clone() for name, p in model.hand_object_attention.named_parameters()}
        alg.optimizer.step()
        for role, model in (("actor", alg.actor), ("critic", alg.critic)):
            lr = rate if role == "actor" else alg.critic_learning_rate
            for name, p in model.hand_object_attention.named_parameters():
                kappa = KAPPA.get(name.removesuffix(".weight"), 0.0)
                shrink = kappa * lr ** 2 * 3.0 * p.shape[-1]
                torch.testing.assert_close(p, before[role][name] * (1.0 - shrink), rtol=1e-6, atol=0)
                assert p.requires_grad and p.is_leaf


def test_the_amendment_lets_a_checkpoint_without_the_decay_resume_and_a_relaunch_with_the_same_one():
    alg = _alg()
    alg.configure_attention_square_decay(**KAPPA)
    entry = alg.attention_square_decay_contract()
    old = {"shared": {}, "stage": {}, "training": {"other": 1}}
    new = copy.deepcopy(old)
    new["training"]["attention_square_decay"] = entry
    with pytest.raises(IncompatibleCheckpoint):
        require_equal(old, new, {}, what="contract")
    require_equal(old, new, {}, what="contract", skip=(stage.ATTENTION_DECAY_PATH,))
    stage._require_attention_decay_set(old, new)
    stage._require_attention_decay_set(new, new)
    changed = copy.deepcopy(new)
    changed["training"]["attention_square_decay"]["tensors"]["actor.hand_object_attention.project.weight"]["kappa"] = 1.0
    for saved, live in ((changed, new), (new, old), (old, old)):
        with pytest.raises(ValueError, match="attention_square_decay"):
            stage._require_attention_decay_set(saved, live)
    assert stage._attention_decay_set("set") == "set"
    with pytest.raises(ValueError):
        stage._attention_decay_set("changed")


def test_zero_changes_nothing_and_bad_values_are_refused():
    alg = _alg()
    alg.configure_attention_square_decay(project=0.0, output_projection=0.0)
    assert alg.attention_square_decay_contract() is None and not alg.attention_square_decay_tensors
    with pytest.raises(ValueError, match="attention_project_square_decay"):
        alg.configure_attention_square_decay(project=-1.0, output_projection=0.0)

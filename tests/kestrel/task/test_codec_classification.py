"""The continuation-pool codec's classification of the task state's per-environment tensors, checked on CPU.

ContinuationStateCodec refuses to start when a per-environment tensor of the tracker, its lifecycle or its safety
state is in none of its lists (STATE_COLUMNS stored, REBASED zeroed, EXCLUDED rebound / recomputed) - until 11-12 that
was first seen in a GPU resume smoke (H10's hold bands). The codec itself needs the live env (scene, action and reward
managers); its classification rule (state_codec.unclassified_tensors) runs here on the CPU tracker. The action-term and
reward-term groups are only checkable with the live env. K11 / N add no tracker tensor; their reward-term state lives
in plain objects the walk never sees (test_n11.py checks the term, its patch tables included)."""
import torch

from manipulation.tasks.kestrel.task.pool import state_codec
from tests.kestrel.task.test_contract import tracker

N = 7   # no shape of a non-per-environment tensor of the tracker starts with 7


def _groups(t):
    return {"tracker": t, "lifecycle": t.lifecycle, "safety": t.safety}


def test_every_per_environment_tensor_of_the_task_state_is_classified_for_the_continuation_pool():
    t = tracker(N)
    assert state_codec.unclassified_tensors(_groups(t), N) == []


def test_the_rule_catches_a_new_unclassified_field():
    t = tracker(N)
    t.unlisted_per_env_field = torch.zeros(N)
    assert state_codec.unclassified_tensors(_groups(t), N) == ["tracker.unlisted_per_env_field"]
    # A tensor already bound under another name (``seen``) is classified; the stored direction data are stored columns.
    assert state_codec.unclassified_tensors(_groups(t), N, seen={id(t.unlisted_per_env_field)}) == []
    assert "tracker.current_direction_score" in state_codec.CLASSIFIED



"""The lift contract's continuation pool under the SAPG actor's one memory stream per lane (the block identity enters
after the LSTM; the 60 Hz baseline deleted the all-block memory bank): one frame holds the lift contract's physical
columns (pool.state_codec, the airborne-hold bindings and main0's stage-0 flag and horizon rebound at a
restore and never stored) and the lane's actor and critic memory (pool.paired_memory); the pool runtime
reaches the lift state through the paired codec (state_codec.tracker.lift). H10N11: N's ledgers, hold and diagnostics
live in plain objects of the reference-contact term, which the codec's walk never sees, so no frame carries them.
Ported from main's test_lift_pool_bank_codec.py (the bank's every-block streams became the one stream); the memory is
the burn-in window's start memory and length since 11-21 (its restore into a lane of another block: test_pool_burn_in.py)."""
from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.task.pool import state_codec
from manipulation.tasks.kestrel.task.pool.paired_memory import PairedMemoryCodec
from tests.kestrel.task.pool_fakes import paired_frames
from tests.kestrel.task.test_codec_classification import _groups
from tests.kestrel.task.test_contract import tracker
from tests.kestrel.core.test_sapg_identity import BLOCKS, CONFIG, HIDDEN, sapg_models


class LiftPhysical:
    """The lift contract's physical codec as ContinuationStateCodec lays it out (STATE_COLUMNS in order, flattened) on the
    CPU Kestrel tracker; a capture writes a lane-distinct row, a restore records what it received."""

    def __init__(self, count):
        self.tracker = tracker(count)
        self.layout, start = [], 0
        for key, shape in state_codec.STATE_COLUMNS:
            end = start + math.prod(shape)
            self.layout.append((key, list(shape), start, end))
            start = end
        self.width = start
        self.columns = {key: slice(begin, end) for key, _, begin, end in self.layout}
        self.restored = []

    def attach_memory(self, width):
        self.memory_width = width

    def capture(self, ids, memory=None, into=None):
        return paired_frames(1000.0 * ids.float()[:, None] + torch.arange(self.width, dtype=torch.float32), memory,
                             self.memory_width)

    def restore(self, ids, packed):
        self.restored.append((ids.clone(), packed.clone()))

    def stored_possession(self, states, targets, level):
        return ("possession", states.shape, targets.tolist())

    def state_dict(self):
        return {"kind": "lift_physical"}


def _codec():
    actor, critic = sapg_models(CONFIG)
    count = len(BLOCKS)
    critic.ensure_memory(count)
    alg = SimpleNamespace(actor=actor, critic=critic, transition=SimpleNamespace(hidden_states=None))
    physical = LiftPhysical(count)
    return PairedMemoryCodec(physical, alg, count), physical, alg


def test_one_frame_holds_the_lift_columns_and_the_lanes_one_memory_stream():
    codec, physical, alg = _codec()
    # Every stored lift column keeps its place; the memory follows: one actor stream and the critic's.
    for key, _, begin, end in physical.layout:
        assert codec.columns[key] == slice(begin, end)
    assert "tracker.episode_goal_index" not in codec.columns            # the exact pool target carries the identity
    # The burn-in window's start memory (burn_in.py) and its length.
    widths = {name: shape for name, shape, _, _ in codec.layout if name.startswith("memory.")}
    assert widths == {"memory.actor.h": [1, HIDDEN], "memory.actor.c": [1, HIDDEN],
                      "memory.critic.h": [1, HIDDEN], "memory.critic.c": [1, HIDDEN], "memory.window_length": []}
    assert codec.width == physical.width + 4 * HIDDEN + 1
    # Every tensor is classified; the ladder (restarted from the restored state's geometry) is never part of the frame.
    lift_tracker = physical.tracker
    assert state_codec.unclassified_tensors(_groups(lift_tracker), len(BLOCKS)) == []
    assert not any(name.startswith(("tracker.ladder", "ladder.")) for name in codec.columns)
    # The pool runtime reads the lift state and the stored-state gates through the paired codec.
    assert codec.tracker is lift_tracker and codec.tracker.lift.lifted_off.shape == (len(BLOCKS),)
    targets = torch.tensor([111, 630093014])
    assert codec.stored_possession(torch.zeros(2, codec.width), targets, None) == (
        "possession", (2, codec.width), [111, 630093014])


def test_a_saved_memory_loads_under_another_closed_gate_loss_and_under_no_other_model():
    codec, physical, _ = _codec()
    physical.state_dict = lambda: {"kind": "physical"}
    codec.burn_in = SimpleNamespace(contract=lambda: {"kind": "burn_in"})
    saved = copy.deepcopy(codec.state_dict())
    for model in saved["models"]:
        model["closed_gate_loss"]["coef"] += 1e-4
    codec.validate_state_dict(saved)
    for change in (lambda record: record["models"][1].update(hidden_size=HIDDEN + 1),
                   lambda record: record["models"].pop(), lambda record: record.update(models=None)):
        other = copy.deepcopy(saved)
        change(other)
        with pytest.raises(ValueError, match="paired-memory"):
            codec.validate_state_dict(other)

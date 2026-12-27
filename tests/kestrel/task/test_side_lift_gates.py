"""exp/side-lift-20261115 change 2 (logs/analysis/grasp_certificate_20261114/MERGE_SPEC.md; user 11-20 "我觉得8.1得启用，但是0不能
启用"): the gates' witnesses per frozen course level (task_state.side_witness_levels) under the three possession
semantics, at every gate site the lift line has - band 10's completion, the lift rows' success hold, the pool's
stored-state gates (the stored side-realized bits) - on the ladder's bands (11-23: the default gates the side at the
final stage only; until 12-02 also the band >= 11 direction condition, removed with C0).
CPU only; the palmar walk's side test itself is core/test_side_witness.py's."""
import math
import sys
from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.core.mdp import reference_contact as rc
from manipulation.tasks.kestrel.core.sensing.reference_direction import SIDE_WITNESS_CONTRACT
from manipulation.tasks.kestrel.task import contract
from manipulation.tasks.kestrel.task.pool.state_codec import (
    STATE_COLUMNS, ContinuationStateCodec)
from manipulation.tasks.kestrel.task.course.ladder import (
    FINAL_STAGE_TICK, TICKS_PER_LEVEL)
from manipulation.tasks.kestrel.task.state.task_state import (
    POSSESSION_SEMANTICS, POSSESSION_SEMANTICS_VALUES, SIDE_REALIZED_POSSESSION_SEMANTICS,
    SIDE_REALIZED_FINAL_POSSESSION_SEMANTICS, KestrelTaskStateCfg, side_witness_levels,
    validate_kestrel_task_state_cfg)
from tests.kestrel.task.test_contract import tracker as cpu_tracker

CTL, M0, M81 = (POSSESSION_SEMANTICS, SIDE_REALIZED_POSSESSION_SEMANTICS, SIDE_REALIZED_FINAL_POSSESSION_SEMANTICS)
TICKS = {"stage 5": 4096, "stage 1": 0, "stage 9": 8192, "stage 8": 7168,
         "stage 10": TICKS_PER_LEVEL, "stage 11": FINAL_STAGE_TICK, "13": FINAL_STAGE_TICK}   # "13": another final ep.
SIDE_AT = {CTL: set(), M0: set(TICKS), M81: {"stage 11", "13"}}
I, M = 1, 2                                     # 213's reference fingers: index and middle (the reference clamp)


def _level(name, dtype=torch.float64):
    return torch.tensor([TICKS[name] / TICKS_PER_LEVEL], dtype=dtype)


def test_one_mask_over_the_frozen_level_per_semantics():
    names = list(TICKS)
    level = torch.tensor([TICKS[name] / TICKS_PER_LEVEL for name in names], dtype=torch.float64)
    for semantics in POSSESSION_SEMANTICS_VALUES:
        assert side_witness_levels(semantics, level).tolist() == [name in SIDE_AT[semantics] for name in names], semantics
        # The same on float32 levels (the pool's candidate ticks) and on (rows, candidates) shapes.
        assert side_witness_levels(semantics, level.float().expand(3, -1)).tolist() == [
            [name in SIDE_AT[semantics] for name in names]] * 3
    with pytest.raises(ValueError, match="possession_semantics"):
        side_witness_levels("reference_side_realized_gates_v2", level)
    assert POSSESSION_SEMANTICS_VALUES == (CTL, M0, M81) and CTL == "reference_finger_identity_gates_v2"


def _pair_tracker(levels, semantics):
    """One environment per frozen level, target 213 with index and middle loaded and only the index side-realized (the
    middle on the wrong side): identity possession holds, the side-realized count is one."""
    n = len(levels)
    t = cpu_tracker(n)
    t.cfg.possession_semantics = semantics
    t.episode_goal_index[:] = 213
    t.episode_course_lambda[:] = torch.tensor([TICKS[name] / TICKS_PER_LEVEL for name in levels],
                                              dtype=t.episode_course_lambda.dtype)
    t.current_contact_signature[:] = False
    t.current_contact_signature[:, [I, M]] = True
    t.current_side_realized[:] = False
    t.current_side_realized[:, I] = True
    t.current_possession[:] = True
    return t


@pytest.mark.parametrize("semantics", POSSESSION_SEMANTICS_VALUES)
def test_a_wrong_side_pair_passes_or_is_refused_exactly_at_the_levels_the_semantics_gates_on_the_side(semantics):
    levels = list(TICKS)
    t = _pair_tracker(levels, semantics)
    side = [name in SIDE_AT[semantics] for name in levels]
    # (i) reference possession: stage 0's certificate, the completion's support / hold, the fixed final success.
    assert t.current_reference_possession.tolist() == [not s for s in side]
    # Two side-realized witnesses pass everywhere, under every semantics.
    t.current_side_realized[:, M] = True
    assert t.current_reference_possession.all()


def test_the_default_refuses_a_loaded_wrong_side_witness_from_stage_11_only():
    """Under the default semantics (11-23: the levels of user 11-20's "我觉得8.1得启用，但是0不能启用" that remain on the
    10-stage course) a loaded reference finger on the wrong side is no witness from the frozen stage 11 on, and still is
    at every stage 1-10 (stage 10's S2 completion included)."""
    assert KestrelTaskStateCfg().possession_semantics == M81
    levels = ["stage 5", "stage 1", "stage 9", "stage 8", "stage 10", "stage 11", "13"]
    t = _pair_tracker(levels, KestrelTaskStateCfg().possession_semantics)
    expected = [True, True, True, True, True, False, False]
    assert t.current_reference_possession.tolist() == expected
    # A next-tick preview into the final stage takes its witnesses, one into stage 10 the loaded ones.
    assert t.reference_possession_at(torch.tensor([TICKS["stage 11"] / TICKS_PER_LEVEL] * len(levels),
                                                  dtype=t.episode_course_lambda.dtype)).tolist() == [False] * len(levels)
    assert t.reference_possession_at(torch.tensor([TICKS["stage 10"] / TICKS_PER_LEVEL] * len(levels),
                                                  dtype=t.episode_course_lambda.dtype)).all()
    # Two side-realized witnesses pass at every level.
    t.current_side_realized[:, M] = True
    assert t.current_reference_possession.all()


def test_a_live_tick_copies_the_walks_side_realized_fingers():
    t = _pair_tracker(["stage 11", "stage 11"], M0)
    loads = torch.zeros(2, 5)
    loads[:, [I, M]] = 0.5
    side = torch.zeros(2, 5, dtype=torch.bool)
    side[0, [I, M]] = True                                                   # env 0: two witnesses, env 1: one
    side[1, I] = True
    # The contact sensing's palmar walk of the tick (core/sensing/contact_sensing.py).
    vars(t.contact_sensing).update(
        forces_n=loads, direction_sums_n=0.4 * (loads > 0), direction_valid=torch.ones(2, dtype=torch.bool),
        side_realized=side, matched_forces_n=0.5 * side, wrong_side_forces_n=0.5 * ((loads > 0) & ~side),
        pad_pair=torch.zeros(2, dtype=torch.bool))
    t._sample_contact_directions()
    assert torch.equal(t.current_side_realized, side)
    realized, wrong = t.current_reference_side_loads
    assert torch.equal(realized, side) and wrong.tolist() == [[False] * 5, [False, False, True, False, False]]
    # The per-target episode metrics at every ending report them.
    t._episode_metrics_goal_index[:] = 213
    t.reset()
    log = {name: value for name, value in t._env.extras["log"].items() if "/213/" in name and "side_" in name}
    two = next(v for k, v in log.items() if k.endswith("side_two_witness_rate"))
    wrong_rate = next(v for k, v in log.items() if k.endswith("side_wrong_side_loaded_rate"))
    assert float(two) == pytest.approx(0.5) and float(wrong_rate) == pytest.approx(0.5)
    assert any(k.endswith("side_realized_index_rate") for k in log)


# -- the continuation pool ---------------------------------------------------------------------------------------------
def _codec(t):
    """ContinuationStateCodec's stored-state readers on a fake layout over the real tracker."""
    # Codec v7 (the merge with the 60 Hz baseline): no target column - the readers take each row's exact int64 target.
    names = (("tracker.current_contact_signature", 5), ("tracker.current_side_realized", 5),
             ("tracker.current_direction_score", 5), ("tracker.current_direction_valid", 5),
             ("tracker.current_possession", 1), ("object_pose", 7))
    columns, start = {}, 0
    for name, width in names:
        columns[name] = slice(start, start + width)
        start += width
    return SimpleNamespace(columns=columns, width=start, tracker=t)


def _stored(codec, loaded, side, score=0.8):
    row = torch.zeros(codec.width)
    row[codec.columns["tracker.current_contact_signature"]] = torch.tensor(loaded, dtype=torch.float32)
    row[codec.columns["tracker.current_side_realized"]] = torch.tensor(side, dtype=torch.float32)
    row[codec.columns["tracker.current_direction_score"]] = score * torch.tensor(loaded, dtype=torch.float32)
    row[codec.columns["tracker.current_direction_valid"]] = torch.tensor(loaded, dtype=torch.float32)
    row[codec.columns["tracker.current_possession"]] = 1.0
    row[codec.columns["object_pose"]] = torch.tensor([0.0, 0, 0, 0, 0, 0, 1])
    return row


@pytest.mark.parametrize("semantics", POSSESSION_SEMANTICS_VALUES)
def test_the_pools_stored_gates_judge_each_level_with_its_own_witnesses_from_the_stored_bits(semantics):
    t = _pair_tracker(["stage 10"], semantics)
    codec = _codec(t)
    pair = [0.0, 1, 1, 0, 0]
    states = torch.stack((_stored(codec, pair, [0.0, 1, 0, 0, 0]),         # the middle stored on the wrong side
                          _stored(codec, pair, pair)))                       # both side-realized
    names = ["stage 1", "stage 9", "stage 8", "stage 10", "stage 11"]
    level = torch.tensor([TICKS[name] / TICKS_PER_LEVEL for name in names], dtype=torch.float32).expand(2, -1)
    targets = torch.full((2,), 213, dtype=torch.long)
    possession = ContinuationStateCodec.stored_possession(codec, states, targets, level)
    assert possession.shape == (2, len(names))
    assert possession[0].tolist() == [name not in SIDE_AT[semantics] for name in names]
    assert possession[1].all()
    # Per row (the failure_unretained count: each episode's own level).
    own = torch.tensor([TICKS["stage 9"], TICKS["stage 8"]], dtype=torch.float64) / TICKS_PER_LEVEL
    assert ContinuationStateCodec.stored_possession(codec, states[:1].expand(2, -1), targets, own).tolist() == [
        "stage 9" not in SIDE_AT[semantics], "stage 8" not in SIDE_AT[semantics]]


def test_the_codec_stores_the_side_bits_next_to_the_direction_data():
    names = [name for name, _ in STATE_COLUMNS]
    assert names[names.index("tracker.current_direction_valid") + 1] == "tracker.current_side_realized"
    assert dict(STATE_COLUMNS)["tracker.current_side_realized"] == (5,)


def test_the_task_state_refuses_unknown_semantics():
    cfg = KestrelTaskStateCfg()
    cfg.possession_semantics = "reference_side_realized_practice_final_gates_v1"     # the 8.1 practice's, removed
    with pytest.raises(ValueError, match="possession_semantics"):
        validate_kestrel_task_state_cfg(cfg)

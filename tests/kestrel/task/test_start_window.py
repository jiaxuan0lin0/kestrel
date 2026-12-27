"""The start-window log (start_window.py) on synthetic ticks: per start kind the share of native episodes whose first
window had a summed table force above the allowance, a hand/object force above the kind's limit, a fall, an overload
latch; an early ending counts the open window once; restores are not counted; drain empties."""
from __future__ import annotations

import math

import pytest
import torch

from manipulation.tasks.kestrel.core.mdp.arm_starts import (KIND_HAND_SUPPORTED as HAND_SUPPORTED,
                                                             KIND_HOVER as HOVER,
                                                             KIND_SELF_STABLE as SELF_STABLE)
from manipulation.tasks.kestrel.task.state.start_window import StartWindowLog

N, HAND, ARM, WINDOW, G = 8, 3, 2, 4, 10.0
HELD = dict(check_ticks=3, run_ticks=2, bins=2, blocks=1)
TOUCH_N = 1.0


def _no_held(n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """No held-up start, every environment in bin 0 and block 0."""
    zero = torch.zeros(n, dtype=torch.int64)
    return zero.bool(), zero, zero


def _no_support(n: int) -> tuple[torch.Tensor, torch.Tensor, float]:
    """No object-table force and no arm-object force."""
    return torch.zeros(n), torch.zeros(n), TOUCH_N


def test_start_window_counts_per_start_kind():
    log = StartWindowLog(N, "cpu", window_ticks=WINDOW, table_limit_n=5.0, gravity=-G, **HELD)
    mass = torch.full((N, 1), 0.2)  # weight 2 N
    pose = torch.zeros(N, 7)
    pose[:, 6] = 1.0
    start_kind = torch.tensor([SELF_STABLE, HAND_SUPPORTED, HOVER, SELF_STABLE, HAND_SUPPORTED, HOVER, HOVER,
                               HAND_SUPPORTED], dtype=torch.int64)
    pool_kind = torch.zeros(N, dtype=torch.int64)
    pool_kind[6:] = 1  # continuation-pool restores
    no = torch.zeros(N, dtype=torch.bool)
    log.reset(slice(None), start_kind, pool_kind, pose, mass, no, no, *_no_held(N))

    table = torch.zeros(N, HAND + ARM)
    obj = torch.zeros(N, HAND + ARM)
    # env 1 (hand-supported): 4.9 N on the table over a hand and an arm body, weight + 4 N on the object: clean.
    table[1, 0], table[1, HAND] = 2.45, 2.45
    obj[1, 0], obj[1, 1] = 3.0, 3.0
    # env 2 (hover): 3 N + 3 N on the table, each below 5 N, their sum above.
    table[2, 1], table[2, HAND + 1] = 3.0, 3.0
    # env 3 (self-stable): 0.6 N + 0.6 N on the object, above 1 N together; it ends after two ticks.
    obj[3, 0], obj[3, 2] = 0.6, 0.6
    # env 4 (hand-supported): 6 N on the object (below 2 + 5 N), the object slides 11 mm.
    obj[4, 0] = 6.0
    # env 5 (hover): the object turns 11 degrees about z and the object overload latches.
    # envs 6 and 7 (restored) would count everything.
    table[6:, 0] = 50.0
    obj[6:, 0] = 50.0
    severe = no.clone()
    excessive = no.clone()
    for tick in range(WINDOW + 1):
        moved = pose.clone()
        if tick == 1:
            moved[4, 0] = 0.011
            half = math.radians(11.0) / 2.0
            moved[5, 5], moved[5, 6] = math.sin(half), math.cos(half)
            excessive[5] = True
        if tick == 2:
            log.reset(torch.tensor([3]), start_kind, pool_kind, pose, mass, severe, excessive, *_no_held(N))
        log.tick(table, obj, moved, mass, severe, excessive, *_no_support(N))
    # The closed windows add nothing at their reset; env 3's new episode is still in its window.
    log.reset(torch.tensor([0, 1, 2, 4, 5]), start_kind, pool_kind, pose, mass, severe, excessive, *_no_held(N))
    metrics = log.drain()
    prefix = "Reset/start_window/"
    # No held-up start: the fixed held-up tags count the native episodes only (6 + env 3's second + 5 new ones).
    assert metrics[prefix + "held_up/bin0/share"] == [0.0, 12.0] and metrics[prefix + "held_up/bin1/share"] == [0.0, 0.0]
    assert metrics[prefix + "held_up/block0/not_held_rate"] == [0.0, 0.0]
    assert metrics[prefix + "self_stable/episode_share"] == [2.0, 6.0]
    assert metrics[prefix + "hand_supported/episode_share"] == [2.0, 6.0]
    assert metrics[prefix + "hover/episode_share"] == [2.0, 6.0]
    expected = {  # [sum, count] per kind
        "self_stable": dict(table_over_5N_rate=0, object_force_rate=1, object_fell_rate=0, overload_latch_rate=0,
                            bad_rate=1, ended_in_window_rate=1),
        "hand_supported": dict(table_over_5N_rate=0, object_force_rate=0, object_fell_rate=1, overload_latch_rate=0,
                               bad_rate=1, ended_in_window_rate=0),
        "hover": dict(table_over_5N_rate=1, object_force_rate=0, object_fell_rate=1, overload_latch_rate=1,
                      bad_rate=2, ended_in_window_rate=0),
    }
    for kind, values in expected.items():
        for tag, value in values.items():
            assert metrics[prefix + f"{kind}/{tag}"] == [float(value), 2.0], (kind, tag)
    # The episode means of the windows' largest per-body forces.
    assert metrics[prefix + "hand_supported/table_body_peak_N"] == pytest.approx([2.45, 2.0])
    assert metrics[prefix + "hand_supported/object_body_peak_N"] == pytest.approx([9.0, 2.0])
    assert metrics[prefix + "hover/table_body_peak_N"] == pytest.approx([3.0, 2.0])
    assert metrics[prefix + "self_stable/object_body_peak_N"] == pytest.approx([0.6, 2.0])
    # Drained; env 3's second window closes at the next tick: one self-stable episode (its object force) only.
    log.tick(table, obj, pose, mass, severe, excessive, *_no_support(N))
    later = log.drain()
    assert later[prefix + "self_stable/episode_share"] == [1.0, 1.0]
    assert later[prefix + "self_stable/object_force_rate"] == [1.0, 1.0]
    assert later[prefix + "self_stable/ended_in_window_rate"] == [0.0, 1.0]
    assert later[prefix + "hover/episode_share"] == [0.0, 1.0]
    assert not any(key.startswith(prefix + "hover/") and not key.endswith("episode_share") for key in later)
    assert all(key.startswith(prefix + "held_up/") and pair[0] == 0.0 for key, pair in log.drain().items())


def test_held_up_starts_counted_per_bin_and_block_with_the_short_window_rule():
    """Held-up native starts per physics bin: not held at the check tick when the table carried at least 0.2 W on every
    tick of the last run, or no robot row touched on every one of them and the object sank more than 10 mm; a robot
    contact (a hand row or the arm) keeps a sinking object held; an episode ending before the check counts as such;
    restores are not counted."""
    log = StartWindowLog(N, "cpu", window_ticks=WINDOW, table_limit_n=5.0, gravity=-G, **HELD)
    mass = torch.full((N, 1), 0.2)  # weight 2 N: the support threshold 0.4 N
    pose = torch.zeros(N, 7)
    pose[:, 6] = 1.0
    kind = torch.full((N,), SELF_STABLE, dtype=torch.int64)
    pool = torch.zeros(N, dtype=torch.int64)
    pool[6:] = 1  # restores
    no = torch.zeros(N, dtype=torch.bool)
    held_up = torch.tensor([True, True, True, True, True, False, True, True])
    bins = torch.tensor([1, 1, 0, 0, 1, 0, 1, 1])
    blocks = torch.zeros(N, dtype=torch.int64)
    log.reset(slice(None), kind, pool, pose, mass, no, no, held_up, bins, blocks)
    table = torch.zeros(N, HAND + ARM)
    obj = torch.zeros(N, HAND + ARM)
    obj[2, 0] = 2.0  # env 2: a hand row touches
    object_table = torch.zeros(N)
    object_table[[0, 5, 6, 7]] = 0.5  # env 0: the table carries the object
    arm_object = torch.zeros(N)
    arm_object[3] = 2.0  # env 3: the arm touches
    for tick in range(HELD["check_ticks"]):
        moved = pose.clone()
        if tick >= 1:
            moved[[1, 2, 3, 6, 7], 2] = -0.011  # sinking 11 mm
        if tick == 1:
            log.reset(torch.tensor([4]), kind, pool, pose, mass, no, no, held_up, bins, blocks)
        log.tick(table, obj, moved, mass, no, no, object_table, arm_object, TOUCH_N)
    metrics = log.drain()
    prefix = "Reset/start_window/held_up/"
    # bin 1: envs 0, 1, 4 (twice); envs 0 (supported) and 1 (sank free) not held; env 4's first episode ended early.
    assert metrics[prefix + "bin1/share"] == [4.0, 4.0]
    assert metrics[prefix + "bin1/not_held_rate"] == [2.0, 4.0]
    assert metrics[prefix + "bin1/ended_before_check_rate"] == [1.0, 4.0]
    # bin 0: envs 2 and 3 held up and held (hand and arm contact), env 5 a native episode not held up.
    assert metrics[prefix + "bin0/share"] == [2.0, 3.0]
    assert metrics[prefix + "bin0/not_held_rate"] == [0.0, 2.0]
    assert metrics[prefix + "block0/share"] == [6.0, 7.0]
    assert metrics[prefix + "block0/not_held_rate"] == [2.0, 6.0]


def test_the_task_state_resolves_the_reset_term_once_at_construction():
    """The task state takes the reset term's start kinds at construction - a term without them is refused there - and
    a reset never reaches into the event manager."""
    from types import SimpleNamespace

    from manipulation.tasks.kestrel.task.state.task_state import (KestrelTaskState,
                                                                   KestrelTaskStateCfg)
    from tests.kestrel.task.test_contract import tracker
    from tests.kestrel.fakes import logging_tracker

    with pytest.raises(ValueError, match="start_kind"):
        logging_tracker(2, task_class=KestrelTaskState, cfg_class=KestrelTaskStateCfg,
                        reset_term=SimpleNamespace(continuation_pool=None), dtype=torch.float32)
    t = tracker(2)
    t._start_window_term.start_kind[:] = torch.tensor([SELF_STABLE, HAND_SUPPORTED])
    del t._env.event_manager
    t.reset()
    assert t.start_window.kind.tolist() == [SELF_STABLE, HAND_SUPPORTED] and t.start_window.ticks.tolist() == [0, 0]


def test_a_faulted_sample_is_no_measurement():
    """A non-finite contact sample (a contact fault) is left out of the window's forces; the window counts as faulted
    and stays out of the per-body force means, whose denominator is the unfaulted windows."""
    log = StartWindowLog(2, "cpu", window_ticks=WINDOW, table_limit_n=5.0, gravity=-G, **HELD)
    mass = torch.full((2, 1), 0.2)
    pose = torch.zeros(2, 7)
    pose[:, 6] = 1.0
    kind = torch.tensor([SELF_STABLE, SELF_STABLE], dtype=torch.int64)
    no = torch.zeros(2, dtype=torch.bool)
    log.reset(slice(None), kind, None, pose, mass, no, no, *_no_held(2))
    table = torch.zeros(2, HAND + ARM)
    obj = torch.zeros(2, HAND + ARM)
    table[:, 0], obj[:, 0] = 2.0, 0.5
    for tick in range(WINDOW):
        faulted_table, faulted_obj = table.clone(), obj.clone()
        if tick == 1:
            faulted_table[0, 1], faulted_obj[0, 2] = math.inf, math.inf
        log.tick(faulted_table, faulted_obj, pose, mass, no, no, *_no_support(2))
    metrics = log.drain()
    prefix = "Reset/start_window/self_stable/"
    assert metrics[prefix + "contact_fault_rate"] == [1.0, 2.0]
    assert metrics[prefix + "table_over_5N_rate"] == [0.0, 2.0] and metrics[prefix + "object_force_rate"] == [0.0, 2.0]
    assert metrics[prefix + "table_body_peak_N"] == pytest.approx([2.0, 1.0])
    assert metrics[prefix + "object_body_peak_N"] == pytest.approx([0.5, 1.0])
    assert all(math.isfinite(value) for pair in metrics.values() for value in pair)


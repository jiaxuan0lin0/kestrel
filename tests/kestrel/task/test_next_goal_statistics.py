"""The outcome statistics of an episode that goes on after its first goal: the reset's outcome monitors count the first goal
(task/mdp/reset.KestrelReset._episode_success), the later goals have their own log (course/next_goal_log.py)."""

from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.core.mdp.reset import LadderTargetSampling, ResetScene
from manipulation.tasks.kestrel.core.mdp.settled_wrap import SettledWrapReset
from manipulation.tasks.kestrel.task.course.next_goal_log import NextGoalLog
from manipulation.tasks.kestrel.task.course.tolerances import GOAL_FINAL_POSITION_M, GOAL_FINAL_ROTATION_RAD
from manipulation.tasks.kestrel.task.mdp.reset import KestrelReset
from tests.kestrel.core.test_dataset_objects import _dataset_env
from tests.kestrel.task.pool_fakes import LAYOUTS


def test_the_reset_counts_the_first_goal_as_the_success_and_none_of_its_later_ends_as_a_failure(monkeypatch, tmp_path):
    """Six ended episodes: 0 reached every goal, 1 dropped the object and 2 timed out on the way to a later goal, 3 dropped
    it and 4 timed out before the first goal, 5 is a continuation-pool restore."""

    class _Reset(LadderTargetSampling, SettledWrapReset):
        _monitor_counts, _episode_success = KestrelReset._monitor_counts, KestrelReset._episode_success

        def _ladder_row_labels(self, env):
            return LAYOUTS["T"].labels()

        def _near_capable_slots(self):
            return torch.ones(len(self._selected_target_ids), dtype=torch.bool)

    env, cfg, _, tracker = _dataset_env(monkeypatch, tmp_path, [0, 1] * 3)
    env.extras, env.common_step_counter = {"log": {}}, 0
    n, ids = 6, torch.arange(6)
    tracker.ladder = SimpleNamespace(ended_target=torch.zeros(n, dtype=torch.long), ended_h=torch.zeros(n, dtype=torch.long),
                                     ended_source=torch.tensor([0, 0, 1, 0, 1, 2]),
                                     ended_final=torch.tensor([True, True, True, False, False, True]))
    term = _Reset(SimpleNamespace(params=dict(cfg.events.reset_scene.params)), env)
    term._episode_target_slot[:] = torch.tensor([0, 2, 1, 3, 0, 2])
    term._target_outcome_ready[:] = True
    term.contact_start[:] = tracker.ladder.ended_source == 1
    tracker.ladder.ended_target[:] = term._target_ids[term._episode_target_slot]
    env.reset_buf, env.episode_length_buf = torch.ones(n, dtype=torch.bool), torch.full((n,), 9)
    flags = {"success": torch.tensor([True, False, False, False, False, True]),
             "object_out_of_bounds": torch.tensor([False, True, False, True, False, False]),
             "time_out": torch.tensor([False, False, True, False, True, False])}
    env.termination_manager = SimpleNamespace(get_term=flags.__getitem__, active_terms=list(flags),
                                              dones=torch.ones(n, dtype=torch.bool))
    # By default the success termination says it.
    assert ResetScene._episode_success(term, env, ids).tolist() == flags["success"].tolist()
    seen = {}
    term._record_block_outcomes(env, ids, SimpleNamespace(record_outcomes=lambda ids, success, terms, mask: seen.update(
        terms, success=success, mask=mask)))
    assert {name: value.tolist() for name, value in seen.items()} == {
        "success": [True, True, True, False, False, True], "mask": [True] * 5 + [False],
        "object_out_of_bounds": [False, False, False, True, False, False],
        "time_out": [False, False, False, False, True, False]}
    before = term._start_monitor.clone()
    term._record_target_outcomes(env, ids)
    counted = (term._start_monitor - before * term._start_monitor_decay).sum(-1)
    # Per start kind (near, hover) the episodes and the successes: 2 and 4 near, 0, 1 and 3 hover.
    torch.testing.assert_close(counted, torch.tensor([[2.0, 1.0], [3.0, 2.0]], dtype=torch.float64))


def test_the_next_goal_log_counts_the_later_goals_of_hand_made_episodes():
    # Per episode: the goals reached and the later ones given before the last boundary, the clock and its offset (their sum:
    # the steps lived), the steps lived at the first arrival and at the latest one another goal followed (garbage before
    # one), the drops at the latest switch, the drops at the end by phase, whether the last step failed, the errors from
    # the goal at the end, the weight.
    position, rotation, nan = GOAL_FINAL_POSITION_M, GOAL_FINAL_ROTATION_RAD, float("nan")
    episodes = [
        # Never reached the first goal; its drop and failure are none of a later goal's.
        (0, 0, 300, 0, -7, 900, 0.0, (1.0, 0.0), True, (nan, nan), 1.0),
        # Reached the first goal as the time ran out.
        (1, 0, 900, 0, -7, 990, 0.0, (0.0, 0.0), False, (0.0, 0.0), 1.0),
        # Reached all 11, the last one at its end.
        (11, 10, 800, 1000, 600, 1650, 1.0, (1.0, 0.0), False, (0.0, 0.0), 1.0),
        # Three later goals given, two reached, the third dropped; the drop also ended the episode.
        (3, 3, 850, 250, 500, 800, 1.0, (1.0, 1.0), True, (9.0, 3.0), 1.0),
        # A failure without a drop since the switch (one before it).
        (1, 1, 800, 0, 400, 400, 1.0, (0.0, 1.0), True, (0.0, 0.0), 1.0),
        # Out of time: within the position only, the rotation only, both, and with a state that was lost.
        (1, 1, 900, 0, 720, 720, 0.0, (0.0, 0.0), False, (0.5 * position, 1.1 * rotation), 1.0),
        (2, 2, 900, 100, 700, 820, 0.0, (0.0, 0.0), False, (1.1 * position, 0.5 * rotation), 1.0),
        (1, 1, 900, 0, 720, 720, 0.0, (0.0, 0.0), False, (0.5 * position, 0.5 * rotation), 1.0),
        (1, 1, 900, 0, 720, 720, 0.0, (0.0, 0.0), False, (nan, float("inf")), 1.0),
        # Ended by the solver fault: counted nowhere.
        (4, 4, 850, 900, 500, 900, 0.0, (2.0, 0.0), True, (nan, nan), 0.0),
    ]
    reached, given, clock, offset, first, latest, drops_before, drops, failed, error, weight = zip(*episodes)
    # Every other environment's episode goes on: the log reads the rows of the ended ones alone.
    n = 2 * len(episodes)
    ids = torch.arange(1, n, 2)

    def rows(values, dtype=torch.int64):
        values = torch.tensor(values, dtype=dtype)
        out = torch.full((n, *values.shape[1:]), 5, dtype=torch.int64).to(dtype)
        out[ids] = values
        return out

    tracker = SimpleNamespace(
        _env=SimpleNamespace(step_dt=1.0 / 60.0, episode_length_buf=None),
        ladder=SimpleNamespace(ended_goals=rows(reached), ended_given=rows(given), step_failed=rows(failed, torch.bool)),
        next_goals=SimpleNamespace(clock_offset=rows(offset), first_arrival=rows(first), latest_arrival=rows(latest),
                                   drops=rows(drops_before, torch.float32)),
        lift=SimpleNamespace(events=rows([(4.0, 4.0, *pair) for pair in drops], torch.float32),
                             goal_error=rows(error, torch.float32)))
    log = NextGoalLog(tracker)
    # The environment's clock is read at the call, not kept.
    tracker._env.episode_length_buf = rows(clock)
    log.add(ids, torch.tensor(weight, dtype=torch.float64))
    lived_after_first = (1800 - 600) + (1100 - 500) + (800 - 400) + 180 + (1000 - 700) + 180 + 180
    lived = 300 + 900 + 1800 + 1100 + 800 + 900 + 1000 + 900 + 900
    expected = {
        "goals_reached": [21, 9], "goals_reached_after_first": [21, 8],
        "reached_share": [10 + 2 + 1, 10 + 3 + 1 + 1 + 2 + 1 + 1],
        "time_s": [(1200 + 300 + 120) / 60, 13], "step_share": [lived_after_first, lived], "dropped_share": [1, 19],
        "failed_share": [1, 19], "position_within_share": [2, 4], "rotation_within_share": [2, 4]}
    drained = log.drain()
    assert tuple(drained) == log.TAGS == tuple(f"Metrics/next_goal/{name}" for name in expected)
    for name, pair in expected.items():
        assert drained[f"Metrics/next_goal/{name}"] == pytest.approx(pair, rel=1e-12), name
    assert all(pair == [0.0, 0.0] for pair in log.drain().values())
    # Without a weight every episode counts; clear drops what was added.
    log.add(ids)
    assert log.sums[:, 0].tolist() == [25.0, 10.0]
    log.clear()
    assert not log.sums.any()

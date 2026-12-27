"""Above the per-target limit the console shows aggregates only, as TensorBoard does (core/rl/episode_metrics.console_view,
read by Kestrel's log_console): no entry naming a target reaches the console's sections or the pool lines; the
per-target values stay in the target_metrics files. At or below the limit the console's view is the full mapping."""
from __future__ import annotations

import inspect
import random
from types import SimpleNamespace

from manipulation.tasks.kestrel.core.rl.episode_metrics import (PER_TARGET_TENSORBOARD_LIMIT,
                                                                 console_view)
from manipulation.tasks.kestrel.task import metrics

# Ids unlike any count or percentage the console prints.
MANY = [str(7000001 + k) for k in range(PER_TARGET_TENSORBOARD_LIMIT + 1)]


def _values(targets):
    rng = random.Random(4)
    values = {"Metrics/contact_ready_rate": 0.25, "Metrics/grasp_established_rate": 0.5,
              "Metrics/object_table_contact_force_n": 1.5, "Curriculum/course/stage": 3.0,
              "continuation_pool_pool_states": 1.0, "continuation_pool_source_original": 0.75,
              "continuation_pool_source_pool": 0.25}
    for target in targets:
        values[f"Targets/{target}/Position_cm/episode_end"] = rng.random()
        values[f"Targets/{target}/Success/course_rate"] = rng.random()
        values[f"Curriculum/course/target_{target}/stage"] = rng.random()
        values[f"continuation_pool_pool/{target}/states"] = 3.0
    return values


def test_above_the_limit_the_console_keeps_the_aggregates_and_no_target():
    logger = SimpleNamespace(target_ids=MANY)
    values = _values(MANY)
    view = console_view(logger, values)
    kept = {key for key in values if not any(target in key for target in MANY)}
    assert set(view) == kept | {"Console/sum/Targets/*/Position_cm/episode_end", "Console/sum/Targets/*/Success/course_rate",
                                "Console/sum/Curriculum/course/*/stage", "Console/sum/continuation_pool_pool/*/states"}
    assert view["Console/sum/continuation_pool_pool/*/states"] == 3.0 * len(MANY)
    # Only the target field is the wildcard: a tick equal to some target id stays its own family.
    ticks = console_view(logger, {f"ContinuationPool/{MANY[0]}/{MANY[1]}/pool/episodes": 1.0,
                                  f"ContinuationPool/{MANY[0]}/0/pool/episodes": 2.0})
    assert ticks == {f"Console/sum/ContinuationPool/*/{MANY[1]}/pool/episodes": 1.0,
                     "Console/sum/ContinuationPool/*/0/pool/episodes": 2.0}
    assert view["Metrics/contact_ready_rate"] == 0.25 and view["continuation_pool_source_pool"] == 0.25
    text = metrics.format_console_details(view)
    assert "Tabletop adjustment (all targets)" in text and not any(target in text for target in MANY)
    # The same answers again from the logger's memo.
    assert console_view(logger, values) == view


def test_at_the_limit_the_console_view_is_the_full_mapping():
    few = MANY[:PER_TARGET_TENSORBOARD_LIMIT]
    values = _values(few)
    assert console_view(SimpleNamespace(target_ids=few), values) is values


def test_the_stage_console_reads_the_view():
    source = inspect.getsource(metrics.log_console)
    assert "console_view(logger, metrics)" in source and "format_console_details(view)" in source


def _log(monkeypatch, capsys, ids, with_groups):
    """Kestrel's log_console on populated MetricTables (the pool's per-target table and, with ``with_groups``, the
    episode groups), its writers stubbed; returns the printed text."""
    import numpy as np

    from manipulation.tasks.kestrel.core.rl.episode_metrics import MetricTable

    tails = ("states", "mean_age", "best_next_stage", "bind_current", "bind_next", "bind_beyond", "mean_band",
             "best_band", "lift_bound")
    loss = {"continuation_pool_pool_states": 1.0, "continuation_pool_source_original": 0.75,
            "continuation_pool_source_pool": 0.25,
            "pool": MetricTable(rows=np.asarray(ids), heads=("continuation_pool_pool",) * len(tails), tails=tails,
                                values=np.ones((len(ids), len(tails))))}
    values = {"Metrics/contact_ready_rate": 0.25, "Targets/" + ids[0] + "/Success/course_rate": 0.5}
    if with_groups:
        values["ContinuationPool/updated"] = 1.0
        values["groups"] = MetricTable(rows=np.asarray([f"{t}/0/original" for t in ids]), heads=("ContinuationPool",) * 2,
                                       tails=("episodes", "successes"), values=np.full((len(ids), 2), 2.0))
    monkeypatch.setattr(metrics, "console_metrics", lambda logger, loss_dict: dict(values))
    monkeypatch.setattr(metrics, "write_scalar_metrics", lambda *args, **kwargs: None)
    monkeypatch.setattr(metrics.Logger, "log", lambda *args, **kwargs: None)
    logger = SimpleNamespace(target_ids=ids, writer=SimpleNamespace(), logger_type="none", _target_layout_written=True,
                             rewbuffer=[1.0], ep_extras=[])
    metrics.log_console(logger, 3, 0, 10, 1.0, 0.5, loss, 1e-4, None, None)
    return capsys.readouterr().out


def test_log_console_prints_no_target_above_the_limit_and_every_target_at_it(monkeypatch, capsys):
    text = _log(monkeypatch, capsys, MANY, with_groups=True)
    assert "Replay pool | steps original/pool 75%/25%" in text and not any(target in text for target in MANY)
    # 65 groups of 2 episodes each.
    assert "Completed episodes this rollout: 130 (per target: the target_metrics files)" in text
    few = MANY[:PER_TARGET_TENSORBOARD_LIMIT]
    text = _log(monkeypatch, capsys, few, with_groups=False)
    assert all(f"{target}: 1 states" in text for target in few)


def test_above_the_limit_the_tables_reduce_to_their_family_sums_without_expanding_their_cells():
    """Codex r11 (P2): the aggregate console expanded every pool-table cell into a key (20,120 keys over 5,030 targets
    for four sums). console_tables reduces each MetricTable column to the families console_view gives its expanded cells
    - the same sums - without one key per cell; within the limit it expands them as before."""
    import numpy as np

    from manipulation.tasks.kestrel.core.rl.episode_metrics import MetricTable, console_tables, expand_tables

    rng = np.random.default_rng(3)
    ids = np.asarray(MANY, dtype=np.str_)
    pool = MetricTable(rows=ids, heads=("continuation_pool_pool", "continuation_pool_pool", "continuation_pool_yield"),
                       tails=("states", "mean_band", "original/admitted"), values=rng.random((len(ids), 3)))
    group_rows = np.asarray([f"{t}/{h}/{s}" for t in MANY[:20] for h in (0, 3) for s in ("original", "pool")])
    groups = MetricTable(rows=group_rows, heads=("ContinuationPool",) * 2, tails=("episodes", "pos"),
                         values=rng.random((len(group_rows), 2)))
    metrics_in = {"continuation_pool_targets": pool, "ContinuationPool/groups": groups,
                  "continuation_pool_pool_states": 5.0}
    logger = SimpleNamespace(target_ids=MANY)
    reduced = console_tables(logger, metrics_in)
    expected = console_view(SimpleNamespace(target_ids=MANY), expand_tables(metrics_in))
    assert set(reduced) == set(expected) and len(reduced) == 3 + 2 * 4 + 1
    for key, value in expected.items():
        assert abs(reduced[key] - value) <= 1e-12 * max(1.0, abs(value)), key
    small = SimpleNamespace(target_ids=MANY[:3])
    assert console_tables(small, metrics_in) == expand_tables(metrics_in)


def test_the_console_totals_count_a_ladder_row_equal_to_a_target_id(monkeypatch, capsys):
    """Codex r13 (P2; regression of 1d6eba81a): with the selected ids 1 .. 65, console_view scanned console_tables'
    already reduced Console/sum/ContinuationPool/*/3/original/episodes again, took the row 3 for a target field and
    filed it under a doubled prefix: two groups of four and three endings printed 7 before and 0 after. A family sum
    passes through unchanged; the totals equal the expanded path's."""
    import numpy as np

    from manipulation.tasks.kestrel.core.rl.episode_metrics import (MetricTable, console_tables,
                                                                     expand_tables)

    ids = [str(k) for k in range(1, PER_TARGET_TENSORBOARD_LIMIT + 2)]
    groups = MetricTable(rows=np.asarray(["1/3/original", "2/3/original", "5/0/pool"]), heads=("ContinuationPool",) * 2,
                         tails=("episodes", "successes"), values=np.array([[4.0, 1.0], [3.0, 2.0], [2.0, 0.0]]))
    logger = SimpleNamespace(target_ids=ids)
    view = console_view(logger, console_tables(logger, {"groups": groups, "Metrics/contact_ready_rate": 0.25}))
    assert view == console_view(SimpleNamespace(target_ids=ids),
                                expand_tables({"groups": groups, "Metrics/contact_ready_rate": 0.25}))
    assert view["Console/sum/ContinuationPool/*/3/original/episodes"] == 7.0
    assert "Completed episodes this rollout: 9 " in metrics.format_replay_episode_groups(view)

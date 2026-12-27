"""The Kestrel console's fast paths print the same text: the ASCII width of a table cell and the per-target check
of log_console (at 1000 targets each scanned ~70k names per log call); the ladder's section reads its summaries (the
rows of layout T, by name)."""
from __future__ import annotations

import random
import re
import unicodedata

from manipulation.tasks.kestrel.core.rl import metrics_console
from manipulation.tasks.kestrel.task import metrics


def reference_width(value: str) -> int:
    return sum(2 if unicodedata.east_asian_width(char) in "WF" else 1 for char in value)


def test_cell_widths_equal_the_east_asian_count():
    rng = random.Random(0)
    alphabet = [chr(c) for c in range(0, 128)] + list("宽度表格％　ｱｲ한글é€→✓")
    for _ in range(2000):
        cell = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12)))
        assert metrics_console._width(cell) == reference_width(cell)


def _layout(name):
    import math

    from manipulation.tasks.kestrel.task.course.tolerances import CourseToleranceBounds
    from manipulation.tasks.kestrel.task.course.ladder import ladder_layout

    return ladder_layout(name, CourseToleranceBounds(final_position_m=0.02, final_rotation_rad=math.radians(10.0)))


def _metrics(rng, targets, arm="T"):
    from manipulation.tasks.kestrel.task.course.ladder import LadderEpisodeLog, LadderState

    values = {"Metrics/contact_ready_rate": 0.5, "Metrics/object_table_contact_force_n": 1.5}
    log = LadderEpisodeLog(LadderState(1, "cpu", 12, _layout(arm)), 1 / 60)
    values.update({tag: rng.random() for tag in log.tags})
    for target in targets:
        values[f"Targets/{target}/Position_cm/episode_end"] = rng.random()
        values[f"Targets/{target}/Success/course_rate"] = rng.random()
    return values


def test_the_console_tables_and_checks_equal_the_reference_forms(monkeypatch):
    rng = random.Random(1)
    for count in (0, 3, 120):
        values = _metrics(rng, rng.sample(range(1, 900000), count))
        text = _check(values, monkeypatch)
    # The ladder's section: every row's column (by its name, in ladder order), every start source and the milestones.
    lines = text.splitlines()
    assert text.startswith("Ladder (") and "Curriculum" not in text
    assert [cell.strip() for cell in lines[4].split("|")][1:] == [row.name for row in _layout("T").rows]
    assert all(name in text for name in ("native_hover", "native_near", "pool", "contact_entry", "final_hold"))
    assert "lift_off" not in text and "lift" in text


def _check(values, monkeypatch) -> str:
    """The fast paths' text equals the reference forms' for ``values``; returns the console text."""
    assert metrics.has_target_ids(values) == bool(metrics.target_ids(values))
    pool = {**values, "ContinuationPool/updated": 1.0}
    assert metrics.has_target_ids(pool) == bool(metrics.target_ids(pool))
    no_targets = {key: value for key, value in pool.items() if not key.startswith("Targets/")}
    assert metrics.has_target_ids(no_targets) == bool(metrics.target_ids(no_targets))
    text = metrics.format_console_details(values)
    with monkeypatch.context() as patched:
        patched.setattr(metrics, "_width", reference_width)
        assert metrics.format_console_details(values) == text
    return text

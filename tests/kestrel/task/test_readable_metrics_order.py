"""readable_metrics' natural sort key is memoized per name: the same keys, values and order as the key computed anew
for every name (at 1000 targets the same ~150k names at every log call)."""
from __future__ import annotations

import random
import re

from manipulation.tasks.kestrel.task import metrics


def _uncached_key(value: str) -> tuple:
    return tuple(int(part) if part.isdigit() else part for part in re.split('(\\d+)', value))


def _raw(rng, targets):
    raw = {}
    for target in targets:
        raw[f"Metrics/target/{target}/position_error_m"] = rng.random()
        raw[f"Metrics/target/{target}/curriculum_lambda"] = rng.random()
        raw[f"Curriculum/course/target_{target}/stage"] = rng.random()
        raw[f"Curriculum/target_sampling/{target}/success_ema"] = rng.random()
        raw[f"ContinuationPool/{target}/{rng.choice((0, 1024, 7270, 10240))}/pool/episodes"] = rng.random()
    raw.update({"Metrics/grasp/target_position_error_m": 0.5, "Metrics/contact_ready_rate": 0.25, "x10y2": 1.0,
                "x2y10": 2.0, "Loss/a9/b": 3.0})
    return dict(sorted(raw.items(), key=lambda _: rng.random()))


def test_memoized_natural_order_equals_the_computed_one():
    rng = random.Random(3)
    for count in (3, 70, 400):
        raw = _raw(rng, rng.sample(range(1, 700000), count))
        result = metrics.readable_metrics(raw)
        again = metrics.readable_metrics(raw)
        expected = sorted(result, key=_uncached_key)
        assert list(result) == expected == list(again)
        assert all(metrics._natural_key(name) == _uncached_key(name) for name in result)

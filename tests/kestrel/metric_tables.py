"""Test helpers for the per-target metric tables (core/rl/episode_metrics.py)."""


def table_pairs(totals: dict) -> dict:
    """``totals`` with every PairTable entry replaced by its pairs ``{f"{head}/{id}/{tail}": [sum, count]}`` (the
    scalar pairs the table stands for)."""
    from manipulation.tasks.kestrel.core.rl.episode_metrics import PairTable

    pairs = {}
    for key, value in totals.items():
        if not isinstance(value, PairTable):
            pairs[key] = value
            continue
        for target, sums, counts in zip(value.ids.tolist(), value.sums.tolist(), value.counts.tolist(), strict=True):
            for tail, total, count in zip(value.tails, sums, counts, strict=True):
                pairs[f"{value.head}/{target}/{tail}"] = [total, count]
    return pairs

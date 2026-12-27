"""The task's metric producers and readable tables share the recorded vocabulary."""

from pathlib import Path
import re


from tests.kestrel.test_term_order import _items, _task_cfg

GOLDEN = Path(__file__).with_name("golden")


def _keys():
    rows = (GOLDEN / "metric_keys_kestrel.txt").read_text().splitlines()
    assert rows == sorted(set(rows)) and rows
    return set(rows)


def _canonical(key):
    return re.sub(r"(?<=/)[0-9]+(?=/|$)", "<id>", key)


def test_reward_and_termination_keys_match_configured_terms():
    cfg = _task_cfg()
    keys = _keys()
    for section, prefix in (("rewards", "Episode_Reward/"), ("terminations", "Episode_Termination/")):
        observed = {"extras/log/" + prefix + name for name, _ in _items(getattr(cfg, section))}
        expected = {key for key in keys if key.startswith("extras/log/" + prefix)}
        assert observed == expected


def test_actual_reset_metric_keys_belong_to_the_golden():
    from tests.kestrel.task.test_contract import tracker as make_tracker

    tracker = make_tracker(4)
    tracker._episode_metrics_goal_index[:] = 113
    tracker.reset()
    actual = {_canonical("extras/log/" + name) for name in tracker._env.extras["log"]}
    assert actual and any("/target/<id>/" in name for name in actual)
    # The golden's short reference rollout has no raw per-target rows.
    keys = _keys()
    assert not any("/Metrics/target/" in name for name in keys)
    assert {name for name in actual if "/Metrics/target/" not in name} <= keys

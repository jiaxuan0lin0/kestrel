"""Manager declaration order against an independently recorded golden."""

import importlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).with_name("golden")


def _task_cfg():
    from manipulation.tasks.kestrel.registry import ENV_CFG_ENTRY_POINT

    module, symbol = ENV_CFG_ENTRY_POINT.split(":")
    return getattr(importlib.import_module(module), symbol)(target_set="h22_s011_contact")


def _items(cfg):
    if cfg is None:
        return []
    return [(name, value) for name, value in (cfg.items() if isinstance(cfg, dict) else vars(cfg).items())
            if value is not None]


def _orders(cfg):
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import SensorBaseCfg

    scene = [(name, value) for name, value in _items(cfg.scene)
             if name not in InteractiveSceneCfg.__dataclass_fields__]
    result = {"scene": [[name, f"{type(value).__module__}:{type(value).__qualname__}"] for name, value in scene],
              "scene_build": [name for name, value in scene if not isinstance(value, SensorBaseCfg)]
                             + [name for name, value in scene if isinstance(value, SensorBaseCfg)]}
    for section in ("actions", "rewards", "terminations", "commands", "curriculum"):
        result[section] = [name for name, _ in _items(getattr(cfg, section, None))]
    settings = {"enable_corruption", "concatenate_terms", "history_length", "history_order",
                "flatten_history_dim", "concatenate_dim"}
    result["observations"] = [[group, [name for name, _ in _items(terms) if name not in settings]]
                              for group, terms in _items(cfg.observations)]
    modes = {}
    for name, term in _items(cfg.events):
        modes.setdefault(term.mode, []).append(name)
    result["events"] = [[mode, names] for mode, names in modes.items()]
    return result


def test_manager_order_matches_the_independent_golden():
    expected = json.loads((GOLDEN / "term_order_kestrel.json").read_text())
    assert _orders(_task_cfg()) == expected

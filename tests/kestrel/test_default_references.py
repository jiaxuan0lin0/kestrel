"""The task's and the command line's default target set."""
import importlib

from manipulation.tasks.kestrel.core.targets.defaults import KESTREL_TARGET_SET, BASIC_DIGESTS
from manipulation.tasks.kestrel.core.targets.target_set import load
from manipulation.tasks.kestrel.registry import ENV_CFG_ENTRY_POINT, TASK_ID


def test_task_and_cli_default_references():
    from train.train import _parser, _target_arguments

    module, name = ENV_CFG_ENTRY_POINT.split(":")
    cfg = getattr(importlib.import_module(module), name)()
    assert cfg.target_set == KESTREL_TARGET_SET
    args = _parser().parse_args(["--task", TASK_ID])
    selected, ids = _target_arguments(args, [])
    assert selected.digest == load(cfg.target_set).digest
    assert _parser().parse_args([]).task == TASK_ID
    assert selected.digest == BASIC_DIGESTS["h22_basic_restmodes"]
    assert len(ids) == 18640
    assert set(selected.grasp_ids().values()) == set(range(900000001, 900004001))

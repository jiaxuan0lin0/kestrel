"""Merging arm start tables: what counts as a difference in the rules."""

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/kestrel/task"))
from merge_arm_tables import merge_start_tables  # noqa: E402

RULES = {"target_ids": [1], "components": {"1": "a"}, "counts": {"1": 3},
         "controls": {"builder": "x", "depth_m": 0.01, "robot": {"mount": {"adapter": "assets/old/adapter.npz", "offset_m": 0.1}}}}


def _update(**mount):
    metadata = copy.deepcopy(RULES) | {"target_ids": [2], "components": {"2": "b"}, "counts": {"2": 4}}
    metadata["controls"]["robot"]["mount"].update(mount)
    return metadata


def test_a_merged_table_takes_another_update_from_a_moved_folder():
    base = {**RULES, "sources": {"base": {"table": "earlier.npz"}}}
    update = _update(adapter="assets/new/adapter.npz")
    entries, metadata = merge_start_tables((base, {1: "one"}), (update, {2: "two"}), {"1": "c", "2": "b"}, [2],
                                           "set", {"base": {}, "update": {}})
    assert entries == {1: "one", 2: "two"} and metadata["counts"] == {"1": 3, "2": 4}
    assert metadata["components"] == {"1": "c", "2": "b"}  # the keys of the present rules
    assert base["controls"]["robot"]["mount"]["adapter"] == "assets/old/adapter.npz"


@pytest.mark.parametrize("mount", [{"adapter": "assets/old/other.npz"}, {"offset_m": 0.2}])
def test_another_mount_is_another_rule(mount):
    with pytest.raises(ValueError, match="different rules"):
        merge_start_tables((RULES, {1: "one"}), (_update(**mount), {2: "two"}), {"1": "a", "2": "b"}, [2], "set",
                           {"base": {}, "update": {}})

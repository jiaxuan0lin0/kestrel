"""The partial update of a target set's arm start, grasp height and way tables (merge_arm_tables.py,
way/way_tables.py): the plan marks exactly the targets / grasps whose inputs changed (and the new ones), and the merged
tables hold the unchanged ones' rows byte for byte as the old tables had them and the changed ones' as the update run
wrote them."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts" / "kestrel" / "task"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "way"))
import merge_arm_tables as mat  # noqa: E402
import way_tables as wt  # noqa: E402

from manipulation.tasks.kestrel.core.mdp import arm_grasp_heights as heights  # noqa: E402
from manipulation.tasks.kestrel.core.mdp import arm_starts as starts  # noqa: E402


def _start_entry(rng):
    orientations = int(rng.integers(1, 4))
    return {**{name: rng.integers(0, 256, size=(orientations, 3)).astype(np.uint8) for name in starts.ORIENTATION_ARRAYS},
            "feedforward_direction_nm": rng.random(22).astype(np.float32)}


def _start_table(path, ids, seed, target_set):
    rng = np.random.default_rng(seed)
    entries = {t: _start_entry(rng) for t in ids}
    starts.write_arm_start_table(path, entries, {
        "feedforward_ladder": [0.0, 0.5], "start_bins": {"bins": 9}, "controls": {"batch": 12},
        "target_set": target_set, "components": {str(t): f"key{t}_{seed}" for t in ids},
        "counts": {str(t): [seed, t] for t in ids}, "rejects": {"physics": {"path": f"run{seed}"}}})
    return starts.read_entries(path)


def _height_table(path, ids, seed):
    rng = np.random.default_rng(seed)
    heights.write_arm_grasp_height_table(path, {t: rng.random(3).astype(np.float32) for t in ids},
                                         {t: rng.random(3).astype(np.float32) for t in ids},
                                         {"target_set": f"set{seed}", "settled_pose_bank_sha256": f"bank{seed}",
                                          "arm_start_table_sha256": f"table{seed}"})
    return heights.read_rows(path)


def _columns(table, target):
    """A target's rows in a start table (per column) or a height table (link8 height, raise): dtype, shape, bytes."""
    rows = table[1][target]
    rows = [rows[name] for name in starts.TABLE_ARRAYS] if isinstance(rows, dict) else list(rows)
    return [(a.dtype, a.shape, a.tobytes()) for a in rows]


def test_stale_targets_are_the_changed_and_new_ones():
    base = {"components": {"1": "a", "2": "b", "3": "c"}}
    direction = np.arange(22, dtype=np.float32)
    base_directions = {1: direction, 2: direction, 3: direction}
    keys = {1: "a", 2: "b2", 3: "c", 4: "d"}
    directions = {1: direction, 2: direction, 3: direction + 1e-3, 4: direction}
    assert mat.stale_targets([1, 2, 3, 4], keys, directions, base, base_directions) == [2, 3, 4]


def test_arm_merge_keeps_reused_rows_and_takes_stale_rows_from_the_update(tmp_path):
    base = _start_table(tmp_path / "base.npz", [1, 2, 3, 5], 0, "old")
    update = _start_table(tmp_path / "update.npz", [2, 4], 1, "new")
    sources = {"base": {"table": "base.npz"}, "update": {"table": "update.npz"}}
    keys = {"1": "key1_0", "2": "key2_1", "3": "key3_0", "4": "key4_1"}
    entries, metadata = mat.merge_start_tables(base, update, keys, [2, 4], "new", sources)
    starts.write_arm_start_table(tmp_path / "merged.npz", entries, metadata)
    merged = starts.read_entries(tmp_path / "merged.npz")
    assert merged[0]["target_ids"] == [1, 2, 3, 4] and merged[0]["target_set"] == "new"
    for target, source in ((1, base), (2, update), (3, base), (4, update)):
        assert _columns(merged, target) == _columns(source, target)
        for key in mat.PER_TARGET_KEYS:
            assert merged[0][key][str(target)] == source[0][key][str(target)]
    assert merged[0]["sources"]["base"]["rejects"] == {"physics": {"path": "run0"}}
    assert merged[0]["sources"]["update"]["rejects"] == {"physics": {"path": "run1"}}
    assert 5 not in merged[1]

    base_h = _height_table(tmp_path / "base_h.npz", [1, 2, 3, 5], 0)
    update_h = _height_table(tmp_path / "update_h.npz", [2, 4], 1)
    link8, raised = mat.merge_height_tables(base_h, update_h, [1, 2, 3, 4], [2, 4])
    heights.write_arm_grasp_height_table(tmp_path / "merged_h.npz", link8, raised, {
        "target_set": "new", "settled_pose_bank_sha256": "bank", "arm_start_table_sha256": "merged"})
    merged_h = heights.read_rows(tmp_path / "merged_h.npz")
    assert merged_h[0]["target_ids"] == [1, 2, 3, 4]
    for target, source in ((1, base_h), (2, update_h), (3, base_h), (4, update_h)):
        assert _columns(merged_h, target) == _columns(source, target)


def _way_records(grasps, seed):
    rng = np.random.default_rng(seed)
    out = []
    for grasp in grasps:
        for slot in range(len(wt.fingertips())):
            shape = rng.integers(2, 4, size=3).astype(np.int32)
            out.append({"grasp": grasp, "slot": slot, "shape": shape, "origin": rng.normal(size=3).astype(np.float32),
                        "centre": rng.normal(size=3).astype(np.float32),
                        "data": rng.integers(0, 60000, size=int(shape.prod())).astype(np.uint16),
                        "stats": rng.random(3).tolist()})
    return out


def _way_fields(path, grasp):
    with np.load(path) as z:
        i = [int(t) for t in z["target_ids"]].index(grasp)
        stats = {(int(s[0]), int(s[1])): s[2:].tobytes() for s in z["stats"]}
        assert z["has"][i].all()
        return [(z["origin"][i, a].tobytes(), z["shape"][i, a].tobytes(), z["centre"][i, a].tobytes(),
                 z["data"][z["offset"][i, a]:z["offset"][i, a] + int(np.prod(z["shape"][i, a]))].tobytes(),
                 stats[(grasp, a)]) for a in range(z["has"].shape[1])]


def test_way_merge_keeps_reused_fields_and_takes_stale_fields_from_the_update(tmp_path):
    old, update, merged = (tmp_path / f"{name}.npz" for name in ("old", "update", "merged"))
    wt.write_table(_way_records([1, 2, 3], 0), [1, 2, 3], old)
    wt.write_table(_way_records([2, 4], 1), [2, 4], update)
    wt.write_table(wt.merged_records([1], [2, 4], old, update), [1, 2, 4], merged)
    with np.load(merged) as z:
        assert [int(t) for t in z["target_ids"]] == [1, 2, 4]
    assert _way_fields(merged, 1) == _way_fields(old, 1)
    assert _way_fields(merged, 2) == _way_fields(update, 2)
    assert _way_fields(merged, 4) == _way_fields(update, 4)


def _grasp_set(palm, hand, scale, sha):
    """A grasp set's fields grasp_inputs reads: grasps 10, 11, 12 on objects 0, 0, 1."""
    return SimpleNamespace(
        target_ids=[10, 11, 12],
        metadata={"joint_names": ["j0", "j1"], "objects": [{"scale": 0.1}, {"scale": scale}]},
        arrays={"object_slot": np.array([0, 0, 1]), "palm_position_object_m": palm,
                "palm_quaternion_object_xyzw": np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (3, 1)), "hand_q_rad": hand},
        object_content=lambda o: {"geometry": {"root": "derived", "path": f"g{o}.npz", "sha256": sha[o]}})


def test_way_plan_marks_grasps_whose_builder_inputs_changed():
    palm, hand = np.zeros((3, 3)), np.zeros((3, 2), np.float32)
    old = wt.grasp_inputs(_grasp_set(palm, hand, 0.2, ["a", "b"]))
    moved = palm.copy(); moved[0, 2] = 1e-6
    turned = hand.copy(); turned[1, 1] = 1e-4
    assert wt.grasp_inputs(_grasp_set(palm, hand, 0.2, ["a", "b"])) == old
    new = wt.grasp_inputs(_grasp_set(moved, turned, 0.2, ["a", "b2"]))
    assert wt.stale_grasps(old, new) == [10, 11, 12]
    rescaled = wt.grasp_inputs(_grasp_set(palm, hand, 0.25, ["a", "b"]))
    assert wt.stale_grasps(old, rescaled) == [12]

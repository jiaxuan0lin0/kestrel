"""A target set's FR3 arm start table and grasp height table after some of its targets changed: the changed targets
regenerated (regen.sh with BASE_TABLE / BASE_HEIGHTS: a subset run on the new set), every other target's rows taken
from the tables of the set it replaces.

    python scripts/kestrel/task/merge_arm_tables.py plan --target-set <new set> \\
        --base-table <old arm_start_columns.npz> --output <plan.json> [--workers N]
    python scripts/kestrel/task/merge_arm_tables.py merge --target-set <new set> --plan <plan.json> \\
        --base-table <old arm_start_columns.npz> --base-heights <old arm_grasp_height_columns.npz> \\
        [--update-table <subset arm_start_columns.npz> --update-heights <subset arm_grasp_height_columns.npz>] \\
        --output <arm_start_columns.npz> --output-heights <arm_grasp_height_columns.npz>

``plan``: a target's rows depend only on its own inputs, so a target of the new set keeps the old table's rows when
- its generation cache key is in the old table (``components``; the key covers the target's content, its object's
  settled poses and the generator controls: regen/gen.target_keys);
- and its feed-forward direction (the dataset's squeeze torque, which the key does not cover) equals the old table's.

Every other target, new or changed, is stale. The plan lists the stale targets (the update run's TARGETS) and the
reused ones.

``merge``: the new set's tables, one target's rows from one source: the stale targets' from the update run, the reused
targets' from the old tables, arrays unchanged. The tables' rule fields must agree between the two sources. The
``counts`` are joined and ``components`` are the plan's keys; each source's run records (its folded rejects, keeps and
rung lists) are kept under ``sources``. The height table binds to the merged start table and to the new set's settled
pose bank. A reused target's heights hold: they are computed from its content, its object's settled poses (both in the
key) and its own start rows, which are carried over with it. The merged tables are then loaded with the training's
loaders.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent / "regen"))

import numpy as np  # noqa: E402

from manipulation.tasks.kestrel.core.data_root import stored  # noqa: E402
from manipulation.tasks.kestrel.core.mdp import arm_grasp_heights as heights  # noqa: E402
from manipulation.tasks.kestrel.core.mdp import arm_starts as starts  # noqa: E402
from manipulation.tasks.kestrel.core.targets.stored_arrays import map_stored_npz  # noqa: E402
from manipulation.tasks.kestrel.core.targets.target_set import sha256_file  # noqa: E402

# The start table's per-target maps, each source's run records, and the keys its writer derives itself.
PER_TARGET_KEYS = ("components", "counts")
RUN_KEYS = ("rejects", "keeps", "feedforward")
WRITER_KEYS = ("target_ids", "near_cell_counts", "hover_cell_counts", "layout")
HEIGHT_BINDINGS = ("target_set", "settled_pose_bank_sha256", "arm_start_table_sha256")
BANK_KIND = "derived_input/settled_pose_bank"


def base_directions(path) -> tuple[dict, dict]:
    """(metadata, per target id its feed-forward direction) of a start table, without copying its other columns."""
    metadata = starts.read_metadata(path)
    directions = np.asarray(map_stored_npz(path)["feedforward_direction_nm"])
    return metadata, dict(zip((int(t) for t in metadata["target_ids"]), directions))


def stale_targets(target_ids, keys: dict, directions: dict, base_metadata: dict, base_directions: dict) -> list[int]:
    """The targets of the new set whose rows cannot come from the old table (module docstring)."""
    components = base_metadata["components"]
    return [int(t) for t in target_ids
            if components.get(str(int(t))) != keys[int(t)]
            or not np.array_equal(base_directions.get(int(t)), np.asarray(directions[int(t)], dtype=np.float32))]


def _rules(metadata: dict, skip) -> dict:
    """The rule fields. Not rules: the generator's file name and digest (its parameters are in the other controls), the
    tables an earlier merge took its rows from (``sources``), and the folder of the adapter's file."""
    rules = {key: value for key, value in metadata.items() if key not in skip and key != "sources"}
    if "controls" in rules:
        controls = rules["controls"] = {key: value for key, value in rules["controls"].items() if key != "builder"}
        mount = controls.get("robot", {}).get("mount", {})
        if "adapter" in mount:
            adapter = PurePosixPath(mount["adapter"]).name
            controls["robot"] = {**controls["robot"], "mount": {**mount, "adapter": adapter}}
    return rules


def _sources(base, update, stale) -> dict:
    """(metadata, per-target rows) per target id: the update's for the stale targets, the base's for the rest."""
    stale = {int(t) for t in stale}
    held = set() if update is None else {int(t) for t in update[0]["target_ids"]}
    if held != stale:
        raise ValueError("The update tables must hold exactly the stale targets.")
    return {t: update if t in stale else base for t in held | {int(t) for t in base[0]["target_ids"]}}


def merge_start_tables(base: tuple[dict, dict], update: tuple[dict, dict] | None, keys: dict, stale,
                       target_set: str, sources: dict) -> tuple[dict, dict]:
    """(entries, metadata) of the merged start table for write_arm_start_table: per target of ``keys`` (target id, as
    text: its generation cache key) its TABLE_ARRAYS from the update (``stale``) or the base table."""
    skip = PER_TARGET_KEYS + RUN_KEYS + WRITER_KEYS + ("target_set",)
    if update is not None and _rules(base[0], skip) != _rules(update[0], skip):
        raise ValueError("The base and the update start tables were made under different rules.")
    source = _sources(base, update, stale)
    entries, counts = {}, {}
    for t in (int(t) for t in keys):
        meta, arrays = source[t]
        entries[t] = arrays[t]
        counts[str(t)] = meta["counts"][str(t)]
    runs = {"base": base[0]} if update is None else {"base": base[0], "update": update[0]}
    metadata = {**{key: value for key, value in base[0].items() if key not in skip},
                "components": dict(keys), "counts": counts, "target_set": target_set,
                "sources": {name: {**sources[name], **{key: meta[key] for key in RUN_KEYS if key in meta}}
                            for name, meta in runs.items()}}
    return entries, metadata


def merge_height_tables(base: tuple[dict, dict], update: tuple[dict, dict] | None, target_ids,
                        stale) -> tuple[dict, dict]:
    """(heights, raised) of the merged height table for write_arm_grasp_height_table: per target its rows from the
    update (``stale``) or the base table."""
    skip = HEIGHT_BINDINGS + ("target_ids",)
    if update is not None and _rules(base[0], skip) != _rules(update[0], skip):
        raise ValueError("The base and the update height tables were made under different rules.")
    source = _sources(base, update, stale)
    link8, raised = {}, {}
    for t in (int(t) for t in target_ids):
        link8[t], raised[t] = source[t][1][t]
    return link8, raised


def load_check(target_set, start_path, heights_path, bank_path) -> dict:
    """The merged tables through the training's loaders (every target, on the CPU)."""
    ids = [int(t) for t in target_set.target_ids]
    near_top = np.zeros((starts.stored_orientation_rows(start_path, ids), len(starts.START_LEVELS)), bool)
    table = starts.ArmStartTable(start_path, ids, "cpu", target_set=target_set.digest,
                                 rest_quaternion_xyzw=np.asarray(target_set.arrays["rest_quaternion_xyzw"]),
                                 near_top=near_top)
    rows = heights.ArmGraspHeightTable(heights_path, ids, "cpu", target_set=target_set.digest,
                                       arm_start_table_path=start_path, settled_pose_bank_path=bank_path)
    return {"targets": len(ids), "hover_cells_min": int(table.slot_hover_count.min()),
            "height_rows": int(len(rows.height_m))}


def plan(args) -> int:
    from gen import target_keys
    from parallel import cpu_workers

    from manipulation.tasks.kestrel.core.targets.target_set import load as load_target_set

    target_set = load_target_set(args.target_set)
    ids = [int(t) for t in target_set.target_ids]
    keys = {target: key for _, target, key in target_keys(args.target_set, list(range(len(ids))),
                                                          cpu_workers(args.workers))}
    directions = starts.feedforward_directions(target_set)
    base_meta, base_ff = base_directions(args.base_table)
    stale = stale_targets(ids, keys, directions, base_meta, base_ff)
    stale_set = set(stale)
    document = {"target_set": target_set.digest, "base_table": str(args.base_table),
                "base_table_sha256": sha256_file(args.base_table), "base_target_set": base_meta["target_set"],
                "keys": {str(t): keys[t] for t in ids}, "stale": stale,
                "reused": [t for t in ids if t not in stale_set],
                "new": [t for t in stale if str(t) not in base_meta["components"]],
                "removed": sorted(set(int(t) for t in base_meta["target_ids"]) - set(ids))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document) + "\n")
    counted = {k: len(v) if isinstance(v, (list, dict)) else v for k, v in document.items()}
    print(f"[MERGE PLAN] {json.dumps(counted)}", flush=True)
    return 0


def merge(args) -> int:
    from manipulation.tasks.kestrel.core.artifacts import content_digest
    from manipulation.tasks.kestrel.core.targets.derived_inputs import write_assembled_header
    from manipulation.tasks.kestrel.core.targets.target_set import load as load_target_set

    target_set = load_target_set(args.target_set)
    document = json.loads(args.plan.read_text())
    if document["target_set"] != target_set.digest or document["base_table_sha256"] != sha256_file(args.base_table):
        raise SystemExit(f"{args.plan} plans another set or another base table")
    if (args.update_table is None) != (args.update_heights is None) or (args.update_table is None) != (
            not document["stale"]):
        raise SystemExit("give the update tables exactly when the plan has stale targets")
    ids, stale = [int(t) for t in target_set.target_ids], document["stale"]
    bank_path = target_set.verified_derived_path(BANK_KIND)
    bank_sha256 = sha256_file(bank_path)
    update = None if args.update_table is None else starts.read_entries(args.update_table)
    update_heights = None if args.update_heights is None else heights.read_rows(args.update_heights)
    if update_heights is not None and update_heights[0]["settled_pose_bank_sha256"] != bank_sha256:
        raise SystemExit("the update heights were derived from another settled pose bank than the set's")
    sources = {"base": {"table": stored(args.base_table), "sha256": document["base_table_sha256"],
                        "target_set": document["base_target_set"], "targets": len(document["reused"])}}
    if update is not None:
        sources["update"] = {"table": stored(args.update_table), "sha256": sha256_file(args.update_table),
                             "target_set": target_set.digest, "targets": len(stale)}
    base = starts.read_entries(args.base_table, document["reused"])
    entries, metadata = merge_start_tables(base, update, document["keys"], stale, target_set.digest, sources)
    del base, update
    args.output.parent.mkdir(parents=True, exist_ok=True)
    starts.write_arm_start_table(args.output, entries, metadata)
    counts = {"reused": len(document["reused"]), "stale": len(stale)}
    write_assembled_header(args.output, starts.ARM_START_COLUMNS_KIND, target_set=target_set.digest,
                           provenance=[{"producer": "merge_arm_tables",
                                        "inputs": {name: info["sha256"] for name, info in sources.items()},
                                        "parameters": {**counts,
                                                       "controls_digest": content_digest(metadata["controls"])}}])
    del entries
    link8, raised = merge_height_tables(heights.read_rows(args.base_heights), update_heights, ids, stale)
    bindings = {"target_set": target_set.digest, "settled_pose_bank_sha256": bank_sha256,
                "arm_start_table_sha256": sha256_file(args.output)}
    heights.write_arm_grasp_height_table(args.output_heights, link8, raised, bindings)
    inputs = {"base": sha256_file(args.base_heights), "settled_pose_bank_sha256": bank_sha256,
              "arm_start_table_sha256": bindings["arm_start_table_sha256"]}
    if args.update_heights is not None:
        inputs["update"] = sha256_file(args.update_heights)
    write_assembled_header(args.output_heights, heights.ARM_GRASP_HEIGHT_KIND, target_set=target_set.digest,
                           provenance=[{"producer": "merge_arm_tables", "inputs": inputs, "parameters": counts}])
    loaded = load_check(target_set, args.output, args.output_heights, bank_path)
    paths = {"output": str(args.output), "output_heights": str(args.output_heights)}
    print(f"[MERGE] {json.dumps({**counts, 'loaded': loaded, **paths})}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--target-set", required=True)
    p.add_argument("--base-table", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=None)
    m = sub.add_parser("merge")
    m.add_argument("--target-set", required=True)
    m.add_argument("--plan", type=Path, required=True)
    for name in ("base-table", "base-heights", "output", "output-heights"):
        m.add_argument(f"--{name}", type=Path, required=True)
    for name in ("update-table", "update-heights"):
        m.add_argument(f"--{name}", type=Path, default=None)
    args = parser.parse_args()
    return plan(args) if args.command == "plan" else merge(args)


if __name__ == "__main__":
    raise SystemExit(main())

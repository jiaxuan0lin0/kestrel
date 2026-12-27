"""Assemble the arm start table from the generator's cache entries (derive_arm_starts.py without --generate-only, every
entry cached), the keys and the entries read and verified by a CPU process pool.

    python scripts/kestrel/task/regen/assemble.py --target-set <set> --cache-root <dir> \\
        --output <table npz> [--report <json>] [--targets <ids>] [--workers N]

The same table and report as derive_arm_starts.py's assembly (its code for the keys, the entries - DerivedCache.get
re-verifies each entry's input and content digests - and the writers), the header of the column table's kind; only
the per-target reads run in parallel (12-16: 276 of the 290 s, the digests of the entries' JSON trees and the reads).
Every selected target must have its entry.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parallel import cpu_workers, process_pool, selected_slots, split  # noqa: E402

import numpy as np  # noqa: E402

# The assembled table's default name in a set's derived dir (arm_starts.ARM_START_COLUMNS_KIND; derive_arm_starts.py
# keeps its bytes - they key the generation cache - and its own standalone assembly).
OUTPUT_NAME = "arm_start_columns.npz"
_STATE = {}


def _init(cache_root: str) -> None:
    from manipulation.tasks.kestrel.core.targets.derived_inputs import DerivedCache

    _STATE["cache"] = DerivedCache(Path(cache_root))


def _entries(keys: list[tuple[int, str]]) -> list[tuple[int, dict]]:
    from manipulation.tasks.kestrel.core.mdp import arm_starts as starts

    return [(target, starts.read_entry(_STATE["cache"].get(starts.ARM_START_TABLE_KIND, key).data))
            for target, key in keys]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--target-set", required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--targets", default=None)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    started = time.time()
    from derive_arm_starts import COUNTS_COLUMNS, controls
    from gen import target_keys
    from manipulation.tasks.kestrel.core.artifacts import content_digest
    from manipulation.tasks.kestrel.core.mdp import arm_starts as starts
    from manipulation.tasks.kestrel.core.scene.object_density import target_set_mass_contract
    from manipulation.tasks.kestrel.core.targets.derived_inputs import write_assembled_header
    from manipulation.tasks.kestrel.core.targets.target_set import load as load_target_set

    target_set = load_target_set(args.target_set)
    parameters = controls(False)
    selected = selected_slots(target_set, args.targets)
    workers = cpu_workers(args.workers)
    rows = target_keys(args.target_set, selected, workers)
    keys = {target: key for _, target, key in rows}
    missing = [target for target, key in keys.items() if not (args.cache_root / "arm_start_table" / key).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} targets have no cache entry (e.g. {missing[:5]}): generate them first")
    with process_pool(workers, _init, (str(args.cache_root),)) as pool:
        entries = dict(item for part in pool.map(_entries, split(list(keys.items()), 4 * workers)) for item in part)
    read_s = time.time() - started
    output = args.output or target_set.derived_directory / OUTPUT_NAME
    # The feed-forward columns (table v8): the targets' reference squeeze torques, rung 0 on the table and NO_RUNG on
    # the held-up pairs until folded.
    directions = starts.feedforward_directions(target_set)
    tables = {target_id: starts.assembled_entry(entry, directions[target_id]) for target_id, entry in entries.items()}
    starts.write_arm_start_table(output, tables, {
        **starts.feedforward_metadata(target_set_mass_contract(target_set.has_prop_masses)), "target_set": target_set.digest,
        "controls": parameters,
        "components": {str(t): keys[t] for t in sorted(keys)},
        "counts_columns": COUNTS_COLUMNS,
        "counts": {str(t): entries[t]["counts"].tolist() for t in sorted(entries)}})
    write_assembled_header(output, starts.ARM_START_COLUMNS_KIND, target_set=target_set.digest,
                           provenance=[{"producer": "derive_arm_starts", "inputs": {"components": list(keys.values())},
                                        "parameters": {"controls_digest": content_digest(parameters)}}])
    counts = np.array([entries[t]["counts"] for t in sorted(entries)]).reshape(-1, len(COUNTS_COLUMNS))
    column = {name: counts[:, i] for i, name in enumerate(COUNTS_COLUMNS)}
    summary = {"targets": len(entries), "targets_near": int((column["near_cells"] > 0).sum()),
               "targets_hover_only": int((column["near_cells"] == 0).sum()),
               "targets_tool_in_object": int((column["tool_object_distance_um"] <= 0).sum()),
               **{name: int(column[name].sum()) for name in COUNTS_COLUMNS if name != "tool_object_distance_um"},
               "generated_targets": 0, "total_s": round(time.time() - started, 1), "output": str(output),
               "output_mb": round(output.stat().st_size / 1e6, 2)}
    print(f"[ARM STARTS] {json.dumps(summary)} (keys and entries read in {read_s:.1f} s by {workers} processes)",
          flush=True)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({"summary": summary, "counts_columns": COUNTS_COLUMNS,
                                           "per_target": {str(t): entries[t]["counts"].tolist()
                                                          for t in sorted(entries)}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

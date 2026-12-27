"""The sibling cells of the near-start filter (review 12-01; task/tools/near_hold_check.py
sibling_cells): for every target the physics fold would leave without a near cell, up to ``--per-group`` further cells
of each of its dropped (orientation, level) pairs, to hold with near_hold_check.py like the representatives.

    python scripts/kestrel/task/near_siblings.py --target-set <set> --pairs <RUN>/pairs.npz \\
        --hold <RUN>/physics/all_hold.npz --reject <RUN>/physics/physics_rejects.npz \\
        --reject <RUN>/physics/ik_rejects.npz --output <cells.npz>

``--pairs`` the held representatives (regen/pairs.py), ``--hold`` their merged holds (near_start_filter.py merge's
all_hold.npz, pair-file rows, with the active-rule ``closeness`` that orders the siblings), ``--reject`` the reject
lists the fold will apply (fold_arm_start_rejects.py's row format: cell -1 a whole pair, else the cell), ``--table``
the table they were drawn from (default: the target set's, before the physics fold). Writes target_id, orientation,
level, cell and representative (int64) - the rows regen/pairs.py takes as its cells - and prints a JSON summary (the
would-be hover-only targets, their dropped groups, the siblings). A table of a subset of the set (a dry run) uses the
lists' rows of its own targets only (the summary counts the others).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from manipulation.tasks.kestrel.core.mdp import arm_starts as starts  # noqa: E402
from manipulation.tasks.kestrel.core.targets.target_set import load as load_target_set  # noqa: E402
from manipulation.tasks.kestrel.task.tools.near_hold_check import (  # noqa: E402
    SIBLINGS_EXHAUSTIVE_GROUPS, SIBLINGS_PER_GROUP, sibling_cells)
from scripts.kestrel.task.fold_arm_start_rejects import fold_near, read_list  # noqa: E402

KEYS = ("target_id", "orientation", "level", "cell")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--target-set", required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--hold", type=Path, required=True)
    parser.add_argument("--reject", type=Path, action="append", required=True)
    parser.add_argument("--table", type=Path, default=None)
    parser.add_argument("--per-group", type=int, default=SIBLINGS_PER_GROUP)
    parser.add_argument("--exhaustive-groups", type=int, default=SIBLINGS_EXHAUSTIVE_GROUPS,
                        help="per target, the groups closest to passing whose every sibling is held")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None, help="also write the JSON summary here")
    args = parser.parse_args()
    path = args.table or load_target_set(args.target_set).verified_derived_path(starts.ARM_START_COLUMNS_KIND)
    metadata, columns = starts.table_columns(path)
    grid = {name: metadata[name] for name in ("region_m", "cell_m", "yaw_bins")}
    per = starts.cells_per_orientation(grid)
    with np.load(args.pairs, allow_pickle=False) as data:
        pairs = {key: np.asarray(data[key], dtype=np.int64) for key in KEYS}
    with np.load(args.hold, allow_pickle=False) as data:
        hold = {key: np.asarray(data[key]) for key in ("row", "closeness")}
    if not np.array_equal(hold["row"], np.arange(len(pairs["target_id"]))):
        raise SystemExit(f"{args.hold} does not hold every row of {args.pairs}.")
    # The representatives' order: how close each came to passing under the rule that judged it (the Newton filter's
    # active-rule closeness at its representative rung, near_start_filter.active_closeness; Codex p3b2 Medium 9).
    pairs["closeness"] = np.asarray(hold["closeness"], np.float64)
    ids, first = np.asarray(columns["target_ids"]), np.asarray(columns["orientation_first"])
    lists = [(file.stem, file, read_list(file)) for file in args.reject]
    inside = [np.isin(rows["target_id"], ids) for *_, rows in lists]
    lists = [(name, file, {key: value[own] for key, value in rows.items()})
             for (name, file, rows), own in zip(lists, inside)]
    # The targets that the fold would leave without a near cell; only their cells are unpacked.
    folded, *_ = fold_near(columns, per, lists)
    before, after = (starts.target_sums(starts.set_cells_per_row(mask), first)
                     for mask in (columns["near_mask"], folded))
    hover = np.flatnonzero((before > 0) & (after == 0))
    near = {int(ids[k]): np.unpackbits(columns["near_mask"][first[k]:first[k + 1]], axis=-1)[..., :per].astype(bool)
            for k in hover}
    rows = {key: np.concatenate([rows[key] for *_, rows in lists]) for key in KEYS}
    rows = {key: value[np.isin(rows["target_id"], ids[hover])] for key, value in rows.items()}
    whole = {key: rows[key][rows["cell"] == -1] for key in KEYS[:3]}
    cells = {key: rows[key][rows["cell"] >= 0] for key in KEYS}
    representatives = {key: value[np.isin(pairs["target_id"], ids[hover])] for key, value in pairs.items()}
    nx, ny = starts.grid_bins(grid)
    siblings = sibling_cells(near, representatives, whole, cells, (int(grid["yaw_bins"]), nx, ny), args.per_group,
                             args.exhaustive_groups)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **siblings)
    groups = len({(t, o, l) for t, o, l in zip(siblings["target_id"].tolist(), siblings["orientation"].tolist(),
                                               siblings["level"].tolist())})
    report = {"table": str(path), "per_group": args.per_group, "hover_only_targets": len(near),
              "targets_with_siblings": len(np.unique(siblings["target_id"])), "groups_with_siblings": groups,
              "siblings": int(len(siblings["cell"])),
              "reject_rows_outside_the_table": int(sum((~own).sum() for own in inside)), "targets": list(near)}
    if args.report is not None:
        args.report.write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

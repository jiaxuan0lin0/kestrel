"""Fold reject lists and feed-forward rungs into an assembled v8 FR3 arm start table (derive_arm_starts.py's output).

    python scripts/kestrel/task/fold_arm_start_rejects.py --target-set newton_pilot100x10_v3mass \
        --reject physics=<filter rejects .npz> [--reject posture=<gallery rule rejects .npz>] [--keep siblings=<.npz>] \
        [--feedforward ladder=<rungs .npz>]

A reject list (.npz) names near starts to drop: ``target_id`` (int64), ``orientation`` (the orientation's index within
the target), ``level`` (index into arm_starts.START_LEVELS) and ``cell`` (index within the orientation; -1 drops every
cell of that (orientation, level) pair): the physics filter's (the reset plus zero actions under the FR3 hold). Or it is
one mask of the table's near_mask's shape, row for row (``REJECT_MASK`` in a file of store.write_arrays): the posture
rule's (the gallery's thresholds over derive_arm_starts' labels). Their bits are cleared in ``near_mask``; the
hover masks and everything else stay.

A keep list (``--keep``, review 12-01; the same row format, every ``cell`` >= 0) names cells that keep their own
verdict against a whole-pair reject of the same call: the physics filter holds one representative per (orientation,
level) pair and drops the pair when it fails; a sibling cell of such a pair held by itself and accepted
(near_hold_check.sibling_cells) stays near. A keep answers only the whole-pair rejects of the same call: a cell rejected
by itself (a per-cell row or a mask bit) stays rejected, a cell the table does not store stays absent.

A feed-forward rung list (``--feedforward``, table v8, user 12-18) sets held-up near starts' initial hand feed-forward
rungs: ``target_id``, ``orientation``, ``level`` (int64) and ``rung`` ((pairs, START_BINS) uint8) per (orientation,
level) pair - per physics cell (core/mdp/start_bins.py) the smallest rung of the near hold check's ladder that held the
pair's start(s) at the cell's middle point (start_bins.test_points), NO_RUNG where none did (arm starts module
docstring) - with the list's ``ladder`` (float32) and ``start_bins`` (JSON, the physics cells it was held at).
The lists of one call publish the rungs (Codex p3b2 High 2 / 4): together they name every (orientation, level) pair
that keeps a near cell after this call's rejects and keeps exactly once, and no other pair; a pair without any
rung, a rung other than 0 on a pair the table has on the top (lift 0), a rung outside the ladder or an index outside
the table is refused; the lists (and any folded before into the table) share one ladder and one physics-cell record,
written into the table's metadata (``feedforward_ladder``, ``start_bins``). A call without rung lists leaves the rungs
as they are.

The table is rewritten in place (or to ``--output``) with each reject list's name, sha256 and counts, each keep list's
name and counts and each feed-forward list's name, sha256 and counts in its metadata (``rejects``, ``keeps``,
``feedforward``) and header; a reject list naming a cell the table does not store is refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from manipulation.tasks.kestrel.core.artifacts import content_digest  # noqa: E402
from manipulation.tasks.kestrel.core.checkpoint import store  # noqa: E402
from manipulation.tasks.kestrel.core.mdp import arm_starts as starts  # noqa: E402
from manipulation.tasks.kestrel.core.targets.derived_inputs import write_assembled_header  # noqa: E402
from manipulation.tasks.kestrel.core.targets.target_set import load as load_target_set  # noqa: E402

GENERATED_KEYS = ("target_ids", "near_cell_counts", "hover_cell_counts", "layout")
ROW_KEYS = ("target_id", "orientation", "level", "cell")
REJECT_MASK = "reject_mask"


def read_list(file):
    """A list file: its packed mask, or the ROW_KEYS arrays of a list of rows."""
    if Path(file).suffix != ".npz":
        return store.read_arrays(file)[REJECT_MASK].numpy()
    with np.load(file, allow_pickle=False) as data:
        return {key: np.asarray(data[key], dtype=np.int64) for key in ROW_KEYS}


class TableRows:
    """Where the pairs that a list names stand in a table's columns: (row, level) of (target, orientation, level)."""

    def __init__(self, columns: dict) -> None:
        self.ids, self.first = np.asarray(columns["target_ids"]), np.asarray(columns["orientation_first"])
        self.levels = columns["near_mask"].shape[1]

    def __call__(self, file, rows: dict) -> tuple[np.ndarray, np.ndarray]:
        target, orientation, level = (rows[key] for key in ROW_KEYS[:3])
        index = np.searchsorted(self.ids, target).clip(max=len(self.ids) - 1)
        if (self.ids[index] != target).any():
            raise ValueError(f"{file}: target {target[self.ids[index] != target][0]} is not in the table")
        row = self.first[index] + orientation
        outside = (orientation < 0) | (row >= self.first[index + 1]) | (level < 0) | (level >= self.levels)
        if outside.any():
            raise ValueError(f"{file}: target {target[outside][0]} names an index outside its table")
        return row, level

    def target(self, row: int) -> int:
        return int(self.ids[np.searchsorted(self.first, row, side="right") - 1])


def _bits(cell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the byte, the bit in it) of each cell in a packed mask (np.packbits order)."""
    return cell >> 3, (0x80 >> (cell & 7)).astype(np.uint8)


def fold_near(columns: dict, cells: int, rejects: list, keeps: list = ()) -> tuple[np.ndarray, dict, dict]:
    """The packed near cells (R, L, bytes) after the lists: ``columns`` a table's (arm_starts.table_columns) with
    ``cells`` cells per orientation, ``rejects`` and ``keeps`` lists of (name, file, list) as read_list gives them. Returns (near
    after, {name: reject entry}, {name: keep entry}); every list is checked against the table (a cell two lists name is
    fine)."""
    near, at = columns["near_mask"], TableRows(columns)
    stored = np.concatenate(starts.over_rows(lambda s: near[s].any(-1), len(near)))  # (R, L): the pair has a near cell
    # The cells rejected by themselves (masks, per-cell rows) and the pairs dropped whole (cell -1): a keep list
    # answers the latter only.
    by_cell, by_pair, kept = np.zeros_like(near), np.zeros(near.shape[:2], bool), np.zeros_like(near)

    def gone(s: slice) -> np.ndarray:
        return near[s] & (by_cell[s] | np.where(by_pair[s][..., None], ~kept[s], np.uint8(0)))

    def count() -> int:
        return sum(starts.over_rows(lambda s: int(np.bitwise_count(gone(s)).sum(dtype=np.int64)), len(near)))

    def rows_of(file, rows: dict, low: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        row, level = at(file, rows)
        if ((rows["cell"] < low) | (rows["cell"] >= cells)).any():
            raise ValueError(f"{file}: a row names a cell outside the table")
        return row, level, rows["cell"]

    entries, keep_entries, before = {}, {}, 0
    for name, file, listed in rejects:
        if isinstance(listed, dict):
            row, level, cell = rows_of(file, listed, -1)
            whole = cell == -1
            byte, bit = _bits(cell[~whole])
            if not stored[row[whole], level[whole]].all() or not (near[row[~whole], level[~whole], byte] & bit).all():
                raise ValueError(f"{file} names a near start its table does not store")
            by_pair[row[whole], level[whole]] = True
            np.bitwise_or.at(by_cell, (row[~whole], level[~whole], byte), bit)
            entry = {"format": "rows", "rows": len(row), "whole_pairs": int(whole.sum())}
        else:
            def add(s: slice) -> np.ndarray:
                if (listed[s] & ~near[s]).any():
                    raise ValueError(f"{file} rejects a near start its table does not store")
                by_cell[s] |= listed[s]
                return listed[s].any((1, 2))

            rows_with = np.concatenate(starts.over_rows(add, len(near)))
            entry = {"format": "masks", "targets": int((starts.target_sums(rows_with, at.first) > 0).sum())}
        after = count()
        entries[name], before = {"path": str(file), **entry, "newly_cleared_cells": after - before}, after
    for name, file, listed in keeps:
        named = {key: value[listed["cell"] >= 0] for key, value in listed.items()}  # cells, not whole pairs
        row, level, cell = rows_of(file, named, 0)
        byte, bit = _bits(cell)
        np.bitwise_or.at(kept, (row, level, byte), bit)
        after = count()
        keep_entries[name] = {"path": str(file), "format": "rows", "rows": len(listed["cell"]),
                              "kept_cells": before - after}
        before = after
    left = np.empty_like(near)

    def write(s: slice) -> None:
        left[s] = near[s] & ~gone(s)

    starts.over_rows(write, len(near))
    return left, entries, keep_entries


def read_feedforward(file) -> dict:
    """A rung list (module docstring): its ROW_KEYS[:3] (int64) and ``rung`` (pairs, START_BINS) uint8 arrays, each
    pair once with at least one rung, its ``ladder`` (float32) and ``start_bins`` (the physics cells' record)."""
    from manipulation.tasks.kestrel.core.mdp.start_bins import NO_RUNG, START_BINS

    with np.load(file, allow_pickle=False) as data:
        rows = {key: np.asarray(data[key], dtype=np.int64) for key in ROW_KEYS[:3]}
        rows["rung"] = np.asarray(data["rung"])
        rows["ladder"] = np.asarray(data["ladder"], dtype=np.float32)
        rows["start_bins"] = json.loads(str(data["start_bins"]))
    rung = rows["rung"]
    if (rung.dtype != np.uint8 or rung.shape != (len(rows["target_id"]), START_BINS)
            or not ((rung < len(rows["ladder"])) | (rung == NO_RUNG)).all() or (rung == NO_RUNG).all(1).any()):
        raise ValueError(f"{file}: every pair needs one uint8 rung per physics cell into the list's ladder or NO_RUNG, "
                         "at least one of them a rung")
    starts.feedforward_metadata(rows["start_bins"]["mass_range"], rows["ladder"])  # a valid ladder and mass model
    return rows


def check_rung_coverage(lists: list, columns: dict) -> None:
    """The rung lists of one call (``lists``: (file, rows) as read_feedforward gives them) against the folded table
    (Codex p3b2 High 2 / 4): every (orientation, level) pair that keeps a near cell gets exactly one rung row over all
    the lists (no pair twice - within a list or across lists - and no surviving pair left at the assembly's NO_RUNG), and no
    list names a pair that keeps no near cell (a stale or unreconciled list)."""
    near, at = columns["near_mask"], TableRows(columns)
    surviving = np.concatenate(starts.over_rows(lambda s: near[s].any(-1), len(near)))
    pairs = [np.ravel_multi_index(at(file, rows), surviving.shape) for file, rows in lists]
    named = np.bincount(np.concatenate(pairs), minlength=surviving.size).reshape(surviving.shape)
    for wrong, what in ((named > 1, "a pair has more than one feed-forward rung row"),
                        ((named > 0) & ~surviving, "a feed-forward rung row names a pair left without near cells"),
                        (surviving & (named == 0), "a pair keeps near cells but has no feed-forward rung row")):
        if wrong.any():
            raise ValueError(f"target {at.target(int(np.flatnonzero(wrong.any(1))[0]))}: {what}")


def fold_feedforward(columns: dict, file, rows: dict) -> dict:
    """Set the feed-forward rungs of one rung list (``rows`` as read_feedforward gives them) in a table's column
    ``feedforward_rung``, in place; returns its entry (path, pairs, held-up pairs, usable (pair, cell) entries)."""
    from manipulation.tasks.kestrel.core.mdp.start_bins import NO_RUNG

    rung = rows["rung"]
    row, level = TableRows(columns)(file, rows)
    lifted = columns["lift_m"][row, level] > 0.0
    if (~lifted & (rung != 0).any(1)).any():
        raise ValueError(f"{file} gives a start on the table (lift 0) a rung other than 0")
    columns["feedforward_rung"][row, level] = rung
    return {"path": str(file), "pairs": len(rung), "held_up_pairs": int(lifted.sum()),
            "usable_entries": int((rung != NO_RUNG).sum())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--target-set", required=True)
    parser.add_argument("--reject", action="append", default=[], help="name=path of a reject list (.npz)")
    parser.add_argument("--keep", action="append", default=[],
                        help="name=path of a keep list (.npz): cells kept against this call's whole-pair rejects")
    parser.add_argument("--feedforward", action="append", default=[],
                        help="name=path of a feed-forward rung list (.npz): the near hold check's ladder")
    parser.add_argument("--table", type=Path, default=None, help="the assembled table (default: the target set's)")
    parser.add_argument("--output", type=Path, default=None, help="default: overwrite --table")
    args = parser.parse_args()
    if not args.reject and not args.feedforward:
        parser.error("give a --reject or a --feedforward list")
    target_set = load_target_set(args.target_set)
    path = args.table or target_set.verified_derived_path(starts.ARM_START_COLUMNS_KIND)
    output = args.output or path
    metadata, columns = starts.table_columns(path)
    per = starts.cells_per_orientation({name: metadata[name] for name in ("region_m", "cell_m", "yaw_bins")})
    stored = int(starts.set_cells_per_row(columns["near_mask"]).sum())
    folded, keeps = dict(metadata.get("rejects", {})), dict(metadata.get("keeps", {}))
    feedforward = dict(metadata.get("feedforward", {}))
    lists = {"reject": [], "keep": []}
    names = set(folded) | set(keeps) | set(feedforward)
    for kind, specs in (("reject", args.reject), ("keep", args.keep), ("feedforward", args.feedforward)):
        for spec in specs:
            name, _, file = spec.partition("=")
            if not file or name in names:
                raise ValueError(f"--{kind} {spec}: give a new name=path")
            names.add(name)
            if kind != "feedforward":
                lists[kind].append((name, file, read_list(file)))
    near, entries, keep_entries = fold_near(columns, per, lists["reject"], lists["keep"])
    for name, entry in entries.items():
        folded[name] = {**entry, "sha256": hashlib.sha256(Path(entry["path"]).read_bytes()).hexdigest()}
        print(f"[FOLD] {name}: {json.dumps(folded[name])}", flush=True)
    for name, entry in keep_entries.items():
        keeps[name] = entry
        print(f"[FOLD] keep {name}: {json.dumps(keeps[name])}", flush=True)
    columns = {**columns, "near_mask": near, "feedforward_rung": np.array(columns["feedforward_rung"])}
    rung_lists = [(spec.partition("=")[2], read_feedforward(spec.partition("=")[2])) for spec in args.feedforward]
    # One ladder and one physics-cell record per table: every list of the call and any list folded before agree.
    records = {(tuple(rows["ladder"].tolist()), json.dumps(rows["start_bins"], sort_keys=True))
               for _, rows in rung_lists}
    if feedforward and rung_lists:
        records.add((tuple(np.float32(metadata["feedforward_ladder"]).tolist()),
                     json.dumps(metadata["start_bins"], sort_keys=True)))
    if len(records) > 1:
        raise ValueError("The rung lists (and the table's folded rungs) disagree on the ladder or the physics cells.")
    if rung_lists:
        check_rung_coverage(rung_lists, columns)
    for spec, (file, rows) in zip(args.feedforward, rung_lists):
        name = spec.partition("=")[0]
        feedforward[name] = {**fold_feedforward(columns, file, rows),
                             "sha256": hashlib.sha256(Path(file).read_bytes()).hexdigest()}
        print(f"[FOLD] feedforward {name}: {json.dumps(feedforward[name])}", flush=True)
    kept = {key: value for key, value in metadata.items() if key not in GENERATED_KEYS
            and key not in starts.generation_parameters()}
    kept["rejects"] = folded
    if keeps:
        kept["keeps"] = keeps
    if feedforward:
        kept["feedforward"] = feedforward
    if rung_lists:
        kept["feedforward_ladder"] = [float(v) for v in rung_lists[0][1]["ladder"]]
        kept["start_bins"] = rung_lists[0][1]["start_bins"]
    kept["counts_scope"] = "generation, before the folded rejects (near_cell_counts are after them)"
    starts.write_table_columns(output, columns, kept)
    parameters = {"rejects": {n: v["newly_cleared_cells"] for n, v in folded.items()}}
    if keeps:
        parameters["keeps"] = {n: v["kept_cells"] for n, v in keeps.items()}
    if feedforward:
        parameters["feedforward"] = {n: v["usable_entries"] for n, v in feedforward.items()}
    inputs = {name: value["sha256"] for name, value in {**folded, **feedforward}.items()}
    write_assembled_header(output, starts.ARM_START_COLUMNS_KIND, target_set=target_set.digest,
                           provenance=[{"producer": "derive_arm_starts",
                                        "inputs": {"components": list(metadata["components"].values())},
                                        "parameters": {"controls_digest": content_digest(metadata["controls"])}},
                                       {"producer": "fold_arm_start_rejects", "inputs": inputs,
                                        "parameters": parameters}])
    left = int(starts.set_cells_per_row(near).sum())
    print(f"[FOLD] {output}: {left} near cells kept, {stored - left} cleared", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Fold reject lists and feed-forward rungs into an assembled v8 FR3 arm start table (derive_arm_starts.py's output).

    python scripts/kestrel/task/fold_arm_start_rejects.py --target-set newton_pilot100x10_v3mass \
        --reject physics=<filter rejects .npz> [--reject posture=<gallery rule rejects .npz>] [--keep siblings=<.npz>] \
        [--feedforward ladder=<rungs .npz>]

A reject list (.npz) names near starts to drop: ``target_id`` (int64), ``orientation`` (the orientation's index within
the target), ``level`` (index into arm_starts.START_LEVELS) and ``cell`` (index within the orientation; -1 drops every
cell of that (orientation, level) pair) - or, with ``format`` = "masks", per target ``t<id>_reject_mask`` packed like the
table's near_mask - the physics filter's (the reset plus zero actions under the FR3 hold) and the
posture rule's (the gallery's thresholds over derive_arm_starts' labels). Their bits are cleared in ``near_mask``; the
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
from manipulation.tasks.kestrel.core.mdp import arm_starts as starts  # noqa: E402
from manipulation.tasks.kestrel.core.targets.derived_inputs import write_assembled_header  # noqa: E402
from manipulation.tasks.kestrel.core.targets.target_set import load as load_target_set  # noqa: E402

GENERATED_KEYS = ("target_ids", "near_cell_counts", "hover_cell_counts", "layout")
ROW_KEYS = ("target_id", "orientation", "level", "cell")


def read_list(file) -> tuple[dict[int, np.ndarray] | None, dict[str, np.ndarray] | None]:
    """A list file: (packed masks per target, None) for ``format`` = "masks", else (None, the ROW_KEYS arrays)."""
    with np.load(file, allow_pickle=False) as data:
        if "format" in data.files and str(data["format"]) == "masks":
            return ({int(key[1:].removesuffix("_reject_mask")): np.array(data[key]) for key in data.files
                     if key.endswith("_reject_mask")}, None)
        return None, {key: np.asarray(data[key], dtype=np.int64) for key in ROW_KEYS}


def _check_rows(near: np.ndarray, o, level, cell, file, target) -> None:
    if ((o < 0) | (o >= near.shape[0]) | (level < 0) | (level >= near.shape[1]) | (cell < -1)
            | (cell >= near.shape[2])).any():
        raise ValueError(f"{file}: target {target} names an index outside its table")


def fold_near(original: dict[int, np.ndarray], rejects: list, keeps: list = ()) -> tuple[dict, dict, dict]:
    """The near cells after the lists: ``original`` {target: (O, L, C) bool} the table's near cells, ``rejects`` and
    ``keeps`` lists of (name, file, (masks, rows)) as read_list gives them. Returns ({target: near after}, {name: reject
    entry}, {name: keep entry}); every list is checked against ``original`` (a cell two lists name is fine)."""
    per = next(iter(original.values())).shape[-1] if original else 0
    # The cells rejected by themselves (masks, per-cell rows) and the pairs dropped whole (cell -1): a keep list
    # answers the latter only.
    by_cell = {t: np.zeros_like(near) for t, near in original.items()}
    by_pair = {t: np.zeros_like(near) for t, near in original.items()}
    cleared = lambda: sum(int((by_cell[t] | by_pair[t]).sum()) for t in original)  # noqa: E731
    entries, keep_entries = {}, {}
    for name, file, (masks, rows) in rejects:
        before = cleared()
        if rows is None:
            for target, packed in masks.items():
                reject = np.unpackbits(packed, axis=-1)[..., :per].astype(bool)
                if target not in original or reject.shape != original[target].shape or (
                        reject & ~original[target]).any():
                    raise ValueError(f"{file}: target {target} rejects a near start its table does not store")
                by_cell[target] |= reject
            entry = {"format": "masks", "targets": len(masks)}
        else:
            whole_pairs = 0
            for target in np.unique(rows["target_id"]).tolist():
                if target not in original:
                    raise ValueError(f"{file}: target {target} is not in the table")
                near = original[target]
                mine = rows["target_id"] == target
                o, level, cell = rows["orientation"][mine], rows["level"][mine], rows["cell"][mine]
                _check_rows(near, o, level, cell, file, target)
                whole = cell == -1
                if not near[o[whole], level[whole]].any(-1).all() or not near[o[~whole], level[~whole],
                                                                                 cell[~whole]].all():
                    raise ValueError(f"{file}: target {target} names a near start its table does not store")
                by_pair[target][o[whole], level[whole]] |= near[o[whole], level[whole]]
                by_cell[target][o[~whole], level[~whole], cell[~whole]] = True
                whole_pairs += int(whole.sum())
            entry = {"format": "rows", "rows": int(len(rows["target_id"])), "whole_pairs": whole_pairs}
        entries[name] = {"path": str(file), **entry, "newly_cleared_cells": cleared() - before}
    kept = {t: np.zeros_like(near) for t, near in original.items()}
    removed = lambda: sum(int((by_cell[t] | (by_pair[t] & ~kept[t])).sum()) for t in original)  # noqa: E731
    for name, file, (masks, rows) in keeps:
        before = removed()
        for target in np.unique(rows["target_id"]).tolist():
            mine = (rows["target_id"] == target) & (rows["cell"] >= 0)  # a keep names cells, not whole pairs
            o, level, cell = rows["orientation"][mine], rows["level"][mine], rows["cell"][mine]
            _check_rows(original[target], o, level, cell, file, target)
            kept[target][o, level, cell] = True
        keep_entries[name] = {"path": str(file), "format": "rows", "rows": int(len(rows["target_id"])),
                              "kept_cells": before - removed()}
    after = {t: near & ~(by_cell[t] | (by_pair[t] & ~kept[t])) for t, near in original.items()}
    return after, entries, keep_entries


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


def check_rung_coverage(lists: list, after: dict[int, np.ndarray]) -> None:
    """The rung lists of one call (``lists``: (file, rows) as read_feedforward gives them) against the folded near
    cells ``after`` ({target: (O, L, C) bool}; Codex p3b2 High 2 / 4): every (orientation, level) pair that keeps a near
    cell gets exactly one rung row over all the lists (no pair twice - within a list or across lists - and no surviving
    pair left at the assembly's NO_RUNG), and no list names a pair that keeps no near cell (a stale or unreconciled
    list)."""
    named = {t: np.zeros(near.shape[:2], np.int64) for t, near in after.items()}
    for file, rows in lists:
        for target in np.unique(rows["target_id"]).tolist():
            if target not in after:
                raise ValueError(f"{file}: target {target} is not in the table")
            mine = rows["target_id"] == target
            o, level = rows["orientation"][mine], rows["level"][mine]
            count, levels = named[target].shape
            if ((o < 0) | (o >= count) | (level < 0) | (level >= levels)).any():
                raise ValueError(f"{file}: target {target} names an index outside its table")
            np.add.at(named[target], (o, level), 1)
    for target, near in after.items():
        surviving = near.any(-1)
        if (named[target] > 1).any():
            raise ValueError(f"target {target}: a pair has more than one feed-forward rung row")
        if (named[target].astype(bool) & ~surviving).any():
            raise ValueError(f"target {target}: a feed-forward rung row names a pair left without near cells")
        if (surviving & (named[target] == 0)).any():
            raise ValueError(f"target {target}: a pair keeps near cells but has no feed-forward rung row")


def fold_feedforward(tables: dict[int, dict], file, rows: dict) -> dict:
    """Set the feed-forward rungs of one rung list (``rows`` as read_feedforward gives them) in ``tables`` ({target:
    TABLE_ARRAYS}, in place); returns its entry (path, pairs, held-up pairs, usable (pair, cell) entries)."""
    from manipulation.tasks.kestrel.core.mdp.start_bins import NO_RUNG

    rung = rows["rung"]
    held = 0
    for target in np.unique(rows["target_id"]).tolist():
        if target not in tables:
            raise ValueError(f"{file}: target {target} is not in the table")
        mine = rows["target_id"] == target
        o, level, value = rows["orientation"][mine], rows["level"][mine], rung[mine]
        table = tables[target]
        count, levels = table["feedforward_rung"].shape[:2]
        if ((o < 0) | (o >= count) | (level < 0) | (level >= levels)).any():
            raise ValueError(f"{file}: target {target} names an index outside its table")
        lifted = table["lift_m"][o, level] > 0.0
        if (~lifted & (value != 0).any(1)).any():
            raise ValueError(f"{file}: target {target} gives a start on the table (lift 0) a rung other than 0")
        table["feedforward_rung"][o, level] = value
        held += int(lifted.sum())
    return {"path": str(file), "pairs": int(len(rung)), "held_up_pairs": held,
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
    metadata, tables = starts.read_entries(path)
    per = starts.cells_per_orientation({name: metadata[name] for name in ("region_m", "cell_m", "yaw_bins")})
    original = {t: np.unpackbits(table["near_mask"], axis=-1)[..., :per].astype(bool) for t, table in tables.items()}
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
    after, entries, keep_entries = fold_near(original, lists["reject"], lists["keep"])
    for name, entry in entries.items():
        folded[name] = {**entry, "sha256": hashlib.sha256(Path(entry["path"]).read_bytes()).hexdigest()}
        print(f"[FOLD] {name}: {json.dumps(folded[name])}", flush=True)
    for name, entry in keep_entries.items():
        keeps[name] = entry
        print(f"[FOLD] keep {name}: {json.dumps(keeps[name])}", flush=True)
    for target, table in tables.items():
        table["near_mask"] = np.packbits(after[target], axis=-1)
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
        check_rung_coverage(rung_lists, after)
    for spec, (file, rows) in zip(args.feedforward, rung_lists):
        name = spec.partition("=")[0]
        feedforward[name] = {**fold_feedforward(tables, file, rows),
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
    starts.write_arm_start_table(output, tables, kept)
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
    near = sum(int(np.unpackbits(t["near_mask"]).sum()) for t in tables.values())
    removed = sum(int((original[t] & ~after[t]).sum()) for t in tables)
    print(f"[FOLD] {output}: {near} near cells kept, {removed} cleared", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

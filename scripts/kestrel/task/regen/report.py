"""Per set: depth distributions per level, survivors per (level, kind), cell funnel, rows without hover / near.

    python scripts/kestrel/task/regen/report.py <cache root> <output json> \\
        <set>[=<arm start table>] [...] [--workers N]

The 12-01 script logs/analysis/fr3_s2mount_20261201/report.py, its output unchanged: the per-target reads (the
generator's cache payload and the table's arrays) run in a CPU process pool over contiguous target chunks; the
per-target values are concatenated in the table's target order and the sums taken over them (integers).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parallel import cpu_workers, process_pool, split  # noqa: E402

import numpy as np  # noqa: E402


def _chunk(path: str, cache: str, components: dict, per: int, targets: list) -> dict:
    from manipulation.tasks.kestrel.core.mdp import arm_starts as s

    L = len(s.START_LEVELS)
    pen, counts = [], []
    pairs = np.zeros((2, L), dtype=np.int64)
    cells = np.zeros((2, L), dtype=np.int64)
    orients = np.zeros(2, dtype=np.int64)
    orients_near = np.zeros(2, dtype=np.int64)
    touch = np.zeros((2, 4), dtype=np.int64)
    no_hover, no_near = [], []
    entries = s.read_entries(path, targets)[1]
    for t in targets:
        d = entries[int(t)]
        e = s.read_entry((Path(cache) / components[str(t)] / "payload.npz").read_bytes())
        pen.append(e["level_penetration_m"])
        counts.append(e["counts"])
        kind = d["orientation_kind"].astype(int)
        near = np.unpackbits(d["near_mask"], axis=-1)[..., :per]
        n = near.sum(-1).astype(np.int64)  # (O, L)
        for k in (0, 1):
            m = kind == k
            pairs[k] += (n[m] > 0).sum(0)
            cells[k] += n[m].sum(0)
            orients[k] += m.sum()
            orients_near[k] += (n[m].sum(-1) > 0).sum()
            tch = d["touching"][m][n[m] > 0]
            touch[k] += np.bincount(tch.astype(int), minlength=4)[:4]
        if np.unpackbits(d["hover_mask"]).sum() == 0:
            no_hover.append(t)
        if near.sum() == 0:
            no_near.append(t)
    return dict(pen=pen, counts=counts, pairs=pairs, cells=cells, orients=orients, orients_near=orients_near,
                touch=touch, no_hover=no_hover, no_near=no_near)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sets", nargs="+")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    from manipulation.tasks.kestrel.core.mdp import arm_starts as s
    from manipulation.tasks.kestrel.core.targets.target_set import load

    workers = cpu_workers(args.workers)
    out = {}
    for given in args.sets:
        name, _, table = given.partition("=")
        ts = load(name)
        path = Path(table) if table else ts.verified_derived_path(s.ARM_START_COLUMNS_KIND)
        meta = s.read_metadata(path)
        per = s.cells_per_orientation({k: meta[k] for k in ("region_m", "cell_m", "yaw_bins")})
        chunks = split(meta["target_ids"], 4 * workers)
        with process_pool(workers) as pool:
            parts = list(pool.map(_chunk, [str(path)] * len(chunks), [str(args.cache / "arm_start_table")]
                                  * len(chunks), [meta["components"]] * len(chunks), [per] * len(chunks), chunks))
        pen = np.array([p for part in parts for p in part["pen"]]) * 1e3  # mm (T, L)
        counts = np.array([c for part in parts for c in part["counts"]])
        pairs, cells, orients, orients_near, touch = (sum(part[k] for part in parts) for k in (
            "pairs", "cells", "orients", "orients_near", "touch"))
        no_hover = [t for part in parts for t in part["no_hover"]]
        no_near = [t for part in parts for t in part["no_near"]]
        cols = meta["counts_columns"]
        q = lambda a: {p: round(float(np.percentile(a, p)), 2) for p in (10, 50, 75, 90, 95, 99)}  # noqa: E731
        rep = {"rows": len(meta["target_ids"]),
               "depth_mm_level1": {"percentiles": q(pen[:, -1]),
                                   **{f"<= {c} mm": round(float((pen[:, -1] <= c).mean()), 3)
                                      for c in (1, 2, 3, 4, 5)}},
               "depth_mm_partial_levels_0.0-0.95": {"percentiles": q(pen[:, :-1].ravel()),
                                                    **{f"<= {c} mm": round(float((pen[:, :-1] <= c).mean()), 3)
                                                       for c in (1, 2, 3, 4, 5)}},
               "levels_ok_share_per_level": dict(zip([str(v) for v in s.START_LEVELS],
                                                     (pen <= 5.0).mean(0).round(3).tolist())),
               "orientations": {"self_stable": int(orients[0]), "hand_supported": int(orients[1]),
                                "with_near_ss": int(orients_near[0]), "with_near_hs": int(orients_near[1])},
               "near_pairs_per_level": {"self_stable": dict(zip([str(v) for v in s.START_LEVELS],
                                                                pairs[0].tolist())),
                                        "hand_supported": dict(zip([str(v) for v in s.START_LEVELS],
                                                                   pairs[1].tolist()))},
               "near_cells_per_level": {"self_stable": cells[0].tolist(), "hand_supported": cells[1].tolist()},
               "near_pairs_total": {"self_stable": int(pairs[0].sum()), "hand_supported": int(pairs[1].sum()),
                                    "all": int(pairs.sum())},
               "near_cells_total": int(cells.sum()),
               "touching_of_near_pairs (none,object,hand,both)": {"self_stable": touch[0].tolist(),
                                                                  "hand_supported": touch[1].tolist()},
               "funnel": {c: int(counts[:, i].sum()) for i, c in enumerate(cols) if c != "tool_object_distance_um"},
               "rows_tool_in_object": int((counts[:, cols.index("tool_object_distance_um")] <= 0).sum()),
               "rows_without_near": len(no_near), "rows_with_near": len(meta["target_ids"]) - len(no_near),
               "rows_without_hover": no_hover,
               "table_mb": round(path.stat().st_size / 1e6, 1)}
        out[name] = rep
        print(name, json.dumps(rep, indent=1), flush=True)
    args.output.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

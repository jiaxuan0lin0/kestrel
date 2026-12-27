"""The regenerated start table vs the 11-26 one (the old mount) on the same targets, stage by stage.

    python scripts/kestrel/task/regen/compare_old.py <set> <run dir> <old table npz> \\
        <old candidate dir> <old pair file> <output json> [<new table npz>]

The 12-01 script logs/analysis/fr3_s2mount_20261201/compare_old.py, its output unchanged (the candidate files read in
threads). Near pairs ((orientation, level) pairs with a near cell) per kind after each stage: generated (the
generator's candidate files: one pair row per pair), after the posture fold (the physics filter's pair file), after
the physics fold (the final table); rows with near pairs, rows without a hover cell; the pair file's centre IK failures
and the filter's IK fallbacks. Old: logs/analysis/table_near_gen_20261126 (cand/, cand_post/) and the committed table;
new: the run dir (cand/, pairs.npz, physics/summary.json) and the given (default the set's) table.
"""
import glob
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parallel  # noqa: E402,F401  (the repository on sys.path)

import numpy as np  # noqa: E402

from manipulation.tasks.kestrel.core.mdp import arm_starts as s  # noqa: E402
from manipulation.tasks.kestrel.core.targets.target_set import load  # noqa: E402

SET, RUN, OLD_TABLE, OLD_CAND, OLD_PAIRS, OUTPUT = sys.argv[1:7]
NEW_TABLE = sys.argv[7] if len(sys.argv) > 7 else None
ts = load(SET)
new_table = NEW_TABLE or ts.verified_derived_path(s.ARM_START_COLUMNS_KIND)
targets = [int(t) for t in s.read_metadata(new_table)["target_ids"]]
wanted = set(targets)


def generated(directory):
    """Per kind, the generator's pair rows of the wanted targets (the newest file per target)."""
    files = sorted((f for f in glob.glob(f"{directory}/{ts.path.name}_*.npz") if not f.endswith(".tmp.npz")),
                   key=lambda f: Path(f).stat().st_mtime)

    def read(f):
        with np.load(f) as z:
            return f, np.asarray(z["pair_target_id"]), np.asarray(z["pair_kind"])

    with ThreadPoolExecutor(16) as pool:
        rows_of = {f: (tid, kind) for f, tid, kind in pool.map(read, files)}
    newest = {}
    for f in files:
        for t in np.unique(rows_of[f][0]).tolist():
            newest[int(t)] = f
    counts, rows = np.zeros(2, dtype=np.int64), set()
    for f in sorted(set(v for t, v in newest.items() if t in wanted)):
        tid, kind = rows_of[f]
        keep = np.array([newest.get(int(t)) == f and int(t) in wanted for t in tid], dtype=bool)
        counts += np.bincount(kind[keep].astype(np.int64), minlength=2)[:2]
        rows |= set(tid[keep].tolist())
    return {"self_stable": int(counts[0]), "hand_supported": int(counts[1]), "all": int(counts.sum()),
            "rows_with_near": len(rows)}


def pair_file(path):
    with np.load(path) as z:
        keep = np.isin(z["target_id"], targets)
        kind = z["kind"][keep].astype(np.int64)
        counts = np.bincount(kind, minlength=2)[:2]
        return {"self_stable": int(counts[0]), "hand_supported": int(counts[1]), "all": int(keep.sum()),
                "rows_with_near": len(np.unique(z["target_id"][keep])),
                "centre_ik_failures": int((~z["ik_ok"][keep].astype(bool)).sum())}


def table(path):
    meta = s.read_metadata(path)
    per = s.cells_per_orientation({k: meta[k] for k in ("region_m", "cell_m", "yaw_bins")})
    counts, rows, no_hover, cells = np.zeros(2, dtype=np.int64), 0, 0, 0
    entries = s.read_entries(path, targets)[1]
    for t in targets:
        d = entries[int(t)]
        near = np.unpackbits(d["near_mask"], axis=-1)[..., :per]  # (O, L, C)
        kind = d["orientation_kind"].astype(np.int64)
        has = near.any(-1)  # (O, L)
        counts += np.bincount(np.repeat(kind, has.shape[1])[has.reshape(-1)], minlength=2)[:2]
        rows += int(has.any())
        cells += int(near.sum())
        no_hover += int(np.unpackbits(d["hover_mask"]).sum() == 0)
    return {"self_stable": int(counts[0]), "hand_supported": int(counts[1]), "all": int(counts.sum()),
            "rows_with_near": rows, "rows_without_hover": no_hover, "near_cells": cells}


run = Path(RUN)
result = {"targets": len(targets),
          "old": {"generated": generated(OLD_CAND), "after_posture": pair_file(OLD_PAIRS), "final": table(OLD_TABLE)},
          "new": {"generated": generated(run / "cand"), "after_posture": pair_file(run / "pairs.npz"),
                  "final": table(new_table)}}
summary = run / "physics" / "summary.json"
if summary.exists():
    check = json.loads(summary.read_text())["pinned_reset_check"]
    result["new"]["physics_ik_fallbacks"] = check["ik_fallbacks"]
    result["new"]["pinned_reset_check_ok"] = check["ok"]
Path(OUTPUT).write_text(json.dumps(result, indent=1))
print(json.dumps(result, indent=1))

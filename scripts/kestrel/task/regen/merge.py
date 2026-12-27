"""Merge one set's physics-filter units into the reject lists, a summary and the pinned-reset check.

    python scripts/kestrel/task/regen/merge.py <pairs npz> <units dir> <output dir> [<target set>]

The 12-01 merge (logs/analysis/fr3_s2mount_20261201/merge.py), its outputs unchanged except that ``all_hold.npz`` is
stored without compression (the same arrays; 12-16: compressing it took 98 of the merge's 150 s): the units are read
in threads and the summary's groups computed in forked processes (each group's block is computed from its own
candidates only, so it equals the single-process value).

Writes <output dir>/physics_rejects.npz (whole pairs, cell -1) and ik_rejects.npz (the tested cell) in
fold_arm_start_rejects.py's format, summary.json (task/tools/near_hold_check.summary over every unit,
per kind and per touching class), all_hold.npz (every per-pair array in pair-file row order), force_1126_rejects.npz
(the accepted pairs the tool's force_rule_1126 rejects: whole pairs) and keep_cells.npz (the held cells accepted and
not force-rejected, cell by cell: a sibling run's keep list, fold_arm_start_rejects.py --keep), and checks that the
pinned real reset wrote the pair file's starts: every pair held, IK fallbacks where the pair file's IK solved at most
IK_FLIP_SHARE of the held pairs plus IK_FLIP_SLACK (rejected as ik_rejects like every fallback), the written object
position the cell centre placement; it counts the starts whose written arm joints are another IK
solution than the generator's (counted, not a failure: the reset checks the written joints against the published
posture rule). With <target set>: lane_prior.json too, per object key the holds per pair (a next run's --lane_prior).
"""

from __future__ import annotations

import glob
import json
import multiprocessing
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parallel import cpu_workers, read_npz  # noqa: E402

import numpy as np  # noqa: E402

from manipulation.tasks.kestrel.core.mdp.arm_starts import KIND_HOVER  # noqa: E402
from manipulation.tasks.kestrel.task.tools.near_hold_check import (  # noqa: E402
    force_rule_1126, summary)

TOUCH = np.array(["none", "object", "hand", "object+hand"])
ARM_TOL_RAD = 1.0e-3
OBJECT_TOL_M = 1.0e-4
# The env's reset IK runs TorchScript-fused, pairs.py's eagerly (parallel.py: 1-2 ulp apart), so an iterative solve
# that ends near its tolerance can converge in one and fall back in the other: 12-16 production (high-fidelity hand),
# 21 of 2,662,032 held pairs, spread over 21 units and 14 workers, and 1 of the 5,229 sibling cells (12-01, both
# fused: 0). A systematic mismatch shows as far more; the fallen-back tested cells are rejected (ik_rejects) either way.
IK_FLIP_SHARE = 1.0e-4
IK_FLIP_SLACK = 3
_OUT = {}


def _block(mask: np.ndarray) -> dict:
    """summary()'s block of the candidates ``mask`` (computed on those candidates alone: every value of a block is a
    count or a percentile over its own candidates)."""
    sub = {}
    for key, value in _OUT.items():
        if key == "reject_causes":
            sub[key] = value
        elif isinstance(value, np.ndarray) and value.shape[-1:] == mask.shape and value.ndim == 1:
            sub[key] = value[mask]
        elif isinstance(value, np.ndarray) and value.ndim >= 2 and value.shape[1] == mask.shape[0]:
            sub[key] = value[:, mask]
        else:
            sub[key] = value
    return summary(sub)["all"]


def main() -> int:
    pairs_path, units_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    set_name = sys.argv[4] if len(sys.argv) > 4 else None
    units = sorted(glob.glob(str(units_dir / "u*")))
    with np.load(pairs_path) as data:
        pairs = {k: np.asarray(data[k]) for k in data.files}
    count = len(pairs["target_id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    threads = min(16, cpu_workers())
    for name in ("physics_rejects", "ik_rejects"):
        with ThreadPoolExecutor(threads) as pool:
            parts = list(pool.map(lambda u: dict(np.load(f"{u}/{name}.npz")), units))
        merged = {k: np.concatenate([p[k] for p in parts]).astype(np.int64) for k in ("target_id", "orientation",
                                                                                        "level", "cell")}
        np.savez(out_dir / f"{name}.npz", **merged)
    with ThreadPoolExecutor(max(1, threads // 4)) as pool:
        holds = list(pool.map(lambda u: read_npz(f"{u}/hold.npz", threads=4), units))
    out, rows = {}, []
    causes = None
    for z in holds:
        rows.append(z.pop("row"))
        causes = z.pop("reject_causes")
        for k, v in z.items():
            out.setdefault(k, []).append(v)
    del holds
    rows = np.concatenate(rows)
    out = {k: np.concatenate(v, axis=0 if v[0].ndim == 1 else 1) for k, v in out.items()}
    if len(np.unique(rows)) != len(rows):
        raise SystemExit("A pair was held by two units.")
    tested = np.zeros(count, bool)
    tested[rows] = True
    kind = pairs["kind"][rows]
    touch = TOUCH[pairs["touching"][rows].astype(np.int64) & 3]
    groups = {"self-stable": kind == 0, "hand-supported": kind == 1,
              **{f"{n}_touch_{t}": (kind == k) & (touch == t) for k, n in ((0, "self-stable"), (1, "hand-supported"))
                 for t in np.unique(touch)}}
    out["reject_causes"] = causes
    # summary(out, groups): "all" and every non-empty group, each block in a forked process.
    _OUT.update(out)
    names = ["all"] + [name for name, mask in groups.items() if mask.any()]
    masks = [np.ones(out["accepted"].shape, dtype=bool)] + [groups[name] for name in names[1:]]
    with multiprocessing.get_context("fork").Pool(min(len(masks), cpu_workers())) as pool:
        report = dict(zip(names, pool.map(_block, masks)))
    _OUT.clear()
    held = out["reject"] != list(causes).index("not_stored")
    solved = pairs["ik_ok"][rows].astype(bool)
    fallback = (out["start_kind"] == KIND_HOVER).any(0)
    native = held & ~fallback
    arm_error = (np.nanmax(np.abs(out["start_arm_q"][:, native] - pairs["arm_q"][rows][native][None]))
                 if native.any() else 0.0)
    object_error = (np.nanmax(np.abs(out["start_object_position"][:, native]
                                     - pairs["object_position"][rows][native][None])) if native.any() else 0.0)
    differs = (np.abs(out["start_arm_q"] - pairs["arm_q"][rows][None]).max(-1) > ARM_TOL_RAD).any(0) & native
    check = {"pairs_in_file": count, "pairs_held": int(held.sum()), "not_stored": int((~held).sum()),
             "ik_fallbacks": int((held & fallback).sum()),
             "ik_fallbacks_where_the_file_solved": int((held & fallback & solved).sum()),
             "arm_q_other_than_the_generators": int(differs.sum()),
             "arm_q_other_than_the_generators_accepted": int((differs & out["accepted"]).sum()),
             "arm_q_max_difference_rad": float(arm_error), "object_position_max_error_m": float(object_error),
             "ik_flips_allowed": IK_FLIP_SHARE * int(held.sum()) + IK_FLIP_SLACK,
             "ok": bool(tested.all() and (held & fallback & solved).sum() <= IK_FLIP_SHARE * held.sum() + IK_FLIP_SLACK
                        and object_error <= OBJECT_TOL_M)}
    force_1126 = out["accepted"] & force_rule_1126(out)
    np.savez(out_dir / "force_1126_rejects.npz", **{k: pairs[k][rows][force_1126].astype(np.int64)
                                                   for k in ("target_id", "orientation", "level")},
             cell=np.full(int(force_1126.sum()), -1, dtype=np.int64))
    passed = out["accepted"] & ~force_1126
    np.savez(out_dir / "keep_cells.npz", **{k: pairs[k][rows][passed].astype(np.int64)
                                            for k in ("target_id", "orientation", "level", "cell")})
    report.update(units=len(units), pairs=count, pairs_tested=int(tested.sum()), pinned_reset_check=check,
                  accepted_that_the_1126_force_rule_would_reject=int(force_1126.sum()),
                  accepted_and_force_rule_passed=int(passed.sum()))
    (out_dir / "summary.json").write_text(json.dumps(report, indent=1))
    if set_name is not None and "held" in out:
        from manipulation.tasks.kestrel.core.targets.target_set import load

        target_set = load(set_name)
        key_of_slot = {int(t): target_set.object(int(o)).object_key
                       for t, o in zip(target_set.arrays["target_id"], target_set.arrays["object_slot"])}
        keys = np.array([key_of_slot[int(t)] for t in pairs["target_id"][rows]])
        holds_per = out["held"].sum(0)
        prior = {str(k): round(float(holds_per[keys == k].mean()), 4) for k in np.unique(keys[held])}
        (out_dir / "lane_prior.json").write_text(json.dumps(prior, indent=0))
    order = np.argsort(rows)
    np.savez(out_dir / "all_hold.npz", row=rows[order], reject_causes=causes,
             **{k: (v[order] if v.ndim == 1 else v[:, order]) for k, v in out.items() if k != "reject_causes"})
    print(f"{len(units)} units, {int(tested.sum())}/{count} pairs held; pinned reset check {json.dumps(check)}")
    for g, b in report.items():
        if isinstance(b, dict) and "candidates" in b:
            print(f"  {g}: {b['candidates']} accepted {b['accepted']} {b['rejected_by_cause']}")
    print(" ", {n: int(len(np.load(out_dir / f"{n}.npz")["target_id"])) for n in ("physics_rejects", "ik_rejects")})
    if not check["ok"]:
        raise SystemExit("The pinned reset did not reproduce the pair file's starts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

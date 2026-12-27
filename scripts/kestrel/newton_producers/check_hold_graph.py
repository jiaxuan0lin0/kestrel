"""Graph vs eager check of the near-start filter's holds, across model writes (AGENTS.md: CUDA graph in the physics step).

Two hold scenes over the units' objects, one with the captured physics step and one eager, with the same solver
settings (production's: ``--run-to-run`` switches both to deterministic contacts and solver). Both run the filter's own
unit holds (near_start_filter.run_unit: its expansion over the ladder and points, its seeded point draws, its judge)
on the sequence of units A, B, A: A and B are disjoint candidate sets of real regen pairs (suspended and on-table
starts), so between them every lane's object variant, mass, friction class factors, joints, pose and feed-forward are
rewritten in place. Compared per unit, graph vs eager and A after B vs the first A on each scene: the judge's
decisions (accepted, reject cause, smallest scale, the per-rung stable / reject / old-rule verdicts, the review flags),
its closeness, and every hold output with the friction factors and mass actually written.

With ``--run-to-run`` (the gate: a stale captured buffer or a graph-only difference shows up as a decision or a
non-rounding difference) the decisions and NaN masks must be equal and every hold output within RUN_TO_RUN_RTOL of its
magnitude plus RUN_TO_RUN_ATOL: Warp's deterministic mode orders the contact pipeline's atomics, but something outside it
(the solver's own atomics or the judge's torch reductions) is not bit-reproducible: float32 rounding is left (12-18:
<= 6e-5 on forces of tens of N, every decision equal). In production's mode the contact pipeline and the judge's force
reductions use float atomics, so holds may differ more and a decision on a threshold may flip; the check then reports
the counts of differing decisions and the largest output differences, and fails only on differing written inputs
(mass, friction).

    python check_hold_graph.py --pairs RUN/pairs.npz --target-set SET --targets 0 7 14 [--candidates 24] [--run-to-run]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

# The judge's decisions (exact in both modes' reports) and its float outputs.
DECISIONS = ("accepted", "reject", "rung", "best_rung", "avail", "point_pass", "point_reject", "table_reject",
             "force_rule_1126", "review", "review_kind", "review_side", "review_point", "review_row", "review_tick",
             "low_margin")
FLOATS = ("closeness", "review_value", "ema_peak")
INPUTS = ("hold_mass_kg", "hold_friction")


def make_units(pairs: dict, rows: np.ndarray, candidates: int) -> tuple[dict, dict]:
    """Two disjoint units of ``candidates`` rows each (every column of the pair file), suspended and on-table starts
    interleaved, A's and B's rows of different targets where the rows allow."""
    from near_start_filter import COLUMNS

    rows = rows[pairs["ik_ok"][rows].astype(bool)]
    lifted = rows[pairs["lift_m"][rows] > 0]
    table = rows[pairs["lift_m"][rows] <= 0]
    half = candidates // 2
    if len(lifted) < 2 * half or len(table) < 2 * (candidates - half):
        raise SystemExit("not enough suspended / on-table rows with an arm solution for two units")

    def spread(r, n):  # n rows spread over r (the pair file is ordered by target)
        return r[np.linspace(0, len(r) - 1, n).astype(np.int64)]
    a_rows = np.sort(np.concatenate((spread(lifted[: len(lifted) // 2], half),
                                     spread(table[: len(table) // 2], candidates - half))))
    b_rows = np.sort(np.concatenate((spread(lifted[len(lifted) // 2:], half),
                                     spread(table[len(table) // 2:], candidates - half))))
    unit = lambda r: {"row": r, **{k: np.asarray(pairs[k])[r] for k in COLUMNS}}  # noqa: E731
    return unit(a_rows), unit(b_rows)


RUN_TO_RUN_RTOL, RUN_TO_RUN_ATOL = 1e-5, 1e-4


def compare(a: dict, b: dict) -> tuple[dict, dict, list, list]:
    """Per key: the count of differing entries (decisions, written inputs) and the largest difference (floats, hold
    outputs); keys whose NaN masks differ; float keys beyond the run-to-run tolerance."""
    counts, worst, nan_masks, loose = {}, {}, [], []
    for k in DECISIONS + INPUTS:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        counts[k] = int((x != y).sum())
    floats = FLOATS + tuple(k for k in a if k.startswith("hold_") and k not in INPUTS)
    for k in floats:
        x, y = np.asarray(a[k], np.float64), np.asarray(b[k], np.float64)
        if not np.array_equal(np.isnan(x), np.isnan(y)):
            nan_masks.append(k)
            continue
        finite = np.isfinite(x) & np.isfinite(y)
        worst[k] = float(np.abs(x - y)[finite].max(initial=0.0))
        if not np.allclose(x[finite], y[finite], rtol=RUN_TO_RUN_RTOL, atol=RUN_TO_RUN_ATOL):
            loose.append(k)
        if not np.array_equal(x[~finite], y[~finite], equal_nan=True):
            nan_masks.append(k)
    return counts, worst, nan_masks, loose


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--target-set", type=Path, required=True)
    p.add_argument("--targets", type=int, nargs="+", required=True, help="positions among the pair file's target ids")
    p.add_argument("--candidates", type=int, default=24, help="rows per unit (half suspended)")
    p.add_argument("--worlds", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-to-run", action="store_true", help="deterministic contacts: equal decisions, outputs within rounding")
    args = p.parse_args()
    if args.candidates < 2 or args.worlds <= 0:
        p.error("--candidates >= 2 and --worlds > 0")

    import warp as wp

    import producer_scene as ps
    from near_start_filter import hand_effort_bound, run_unit, start_bins, target_inputs
    from start_hold_scene import HoldScene

    from manipulation.tasks.kestrel.core.targets.target_set import load

    wp.config.quiet = True
    ts = load(args.target_set)
    tin = target_inputs(ts, None)
    slot_of = np.argsort(tin["target_id"], kind="stable")
    with np.load(args.pairs, allow_pickle=False) as data:
        pairs = {k: np.asarray(data[k]) for k in data.files}
    targets = np.unique(pairs["target_id"])[args.targets]
    unit_a, unit_b = make_units(pairs, np.flatnonzero(np.isin(pairs["target_id"], targets)), args.candidates)
    # Only the object variants of the units' targets (the deterministic contact sort's workspace grows with the model's
    # shapes): the target inputs' variant indices remapped onto them.
    slot = np.searchsorted(tin["target_id"][slot_of], np.concatenate((unit_a["target_id"], unit_b["target_id"])))
    used = np.unique(tin["variant"][slot_of[slot]])
    if len(used) < 2:
        raise SystemExit("the check needs at least two object variants (the writes swap them)")
    remap = np.zeros(int(tin["variant"].max()) + 1, np.int64)
    remap[used] = np.arange(len(used))
    tin = dict(tin, variant=remap[tin["variant"]])
    specs_all = ps.target_specs([ts.object(s) for s in range(len(ts.metadata["objects"]))])
    specs = [specs_all[v] for v in used]
    lib = ps.ObjectLibrary()
    det = wp.DeterministicMode.RUN_TO_RUN if args.run_to_run else None
    scenes = {"graph": HoldScene(specs, lib, args.worlds, eager=False, deterministic=det),
              "eager": HoldScene(specs, lib, args.worlds, eager=True, deterministic=det)}
    effort = hand_effort_bound(scenes["graph"])
    run_args = argparse.Namespace(ladder=start_bins.FEEDFORWARD_LADDER, probe=False)
    out = {name: [] for name in scenes}
    for name, scene in scenes.items():
        for unit in (unit_a, unit_b, unit_a):
            out[name].append(run_unit(scene, unit, tin, slot_of, effort, run_args, lambda line: None, seed=args.seed))
    J = int(out["graph"][0]["holds"]), int(out["graph"][1]["holds"])
    print(f"[CHECK] {args.worlds} worlds, {len(specs)} object variants, units A / B of {args.candidates} candidates "
          f"({J[0]} / {J[1]} holds), sequence A, B, A; deterministic {'RUN_TO_RUN' if args.run_to_run else 'off'}")
    failures = []

    def report(label: str, a: dict, b: dict) -> None:
        counts, worst, nan_masks, loose = compare(a, b)
        diff = {k: v for k, v in counts.items() if v}
        big = max(worst.values(), default=0.0)
        top = sorted(worst.items(), key=lambda kv: -kv[1])[:4]
        print(f"[CHECK] {label}: differing decisions / inputs {diff or 'none'}; NaN masks {nan_masks or 'equal'}; "
              f"largest float difference {big:.3g} ({', '.join(f'{k} {v:.3g}' for k, v in top)})")
        if any(counts[k] for k in INPUTS) or (nan_masks and args.run_to_run):
            failures.append(f"{label}: inputs {[k for k in INPUTS if counts[k]]}, NaN masks {nan_masks}")
        if args.run_to_run and (diff or loose):
            failures.append(f"{label}: decisions {diff or {}}, beyond the tolerance {loose}")

    for i, kind in enumerate(("A", "B", "A")):
        g = out["graph"][i]
        report(f"unit {i} ({kind}) graph vs eager", g, out["eager"][i])
        print(f"[CHECK]   accepted {int(g['accepted'].sum())} of {len(g['accepted'])}, suspended accepted "
              f"{int((g['accepted'] & g['suspended']).sum())} of {int(g['suspended'].sum())}; friction factors written "
              f"{np.unique(np.round(g['hold_friction'], 3), axis=0).shape[0]} distinct rows, mass "
              f"{float(g['hold_mass_kg'].min()):.3f}-{float(g['hold_mass_kg'].max()):.3f} kg")
    for name in scenes:
        report(f"{name}: A after B vs the first A", out[name][0], out[name][2])
    if failures:
        raise SystemExit("[CHECK] FAILED: " + " | ".join(failures))
    print("[CHECK] PASSED" + ("" if args.run_to_run else " (production mode: decision differences reported above)"))


if __name__ == "__main__":
    main()

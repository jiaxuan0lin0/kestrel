"""Merge lenient-rule rest validation runs (validate_dataset_rest_poses.py of the physx branch, one npz per
dataset scale, later re-check runs of single objects replacing their rows) into the rest-pose table of the
authored-mass dataset (h22_grasp_rows_v3_mass/rest_poses.npz), and compare it with v2's.

Table (object order and scales of v2's rest_poses.npz; K mode slots: the 13 seed slots, then new modes):

* per (object, scale, mode) [N, S, K]: ``present``, ``usable`` (admitted by the re-placement checks), the start pose
  ``start_quat_xyzw`` / ``start_height_m`` (the stored settled sample, XY at the origin), ``top_height_m``,
  ``bottom_m``, ``footprint_radius_m``, the defining release ``mode_source_seed`` / ``mode_source_release`` and the
  re-placements' worst final shift / turn and excursion;
* per (object, scale, seed, release) [N, S, 13, 2]: the mode the release settled into (-1: no rest), its stop time and
  its anomaly flag;
* ``default_rest_index`` [N, S]: PINNED - v2's selected (first usable) rest index wherever v2 had one and the new rule
  admits that mode; otherwise the first usable mode (``default_rest_changed`` marks those); -1 without a usable mode;
* ``v2_usable`` [N, S, K]: the old rule's admitted seed slots (v2's ``usable``), for pinning selections made under it;
* ``in_dataset`` [N, S]: v2's ``train_scale`` and a usable mode (the pairs a TargetSet build may take);
* ``spawn_clearance_m`` (0: objects are placed exactly at their stored rest pose), the rule (json) and the scales.

    python scripts/kestrel/targets/finalize_rest_poses.py --runs DIR [--recheck DIR] \
        --v2 .../h22_grasp_rows_v2 --output .../h22_grasp_rows_v3_mass/rest_poses.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from manipulation.object_names import scale_text
from manipulation.tasks.kestrel.core.targets.rest_rule import admitted

SEEDS = 13


def pinned_default(v2_usable: np.ndarray, usable: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The default rest index per pair (..., K masks): v2's first usable index wherever v2 had one and the lenient rule
    admits it, otherwise the first usable mode (-1 without one); and where that changed v2's default."""
    v2_first = np.where(v2_usable.any(-1), np.argmax(v2_usable, -1), -1)
    new_first = np.where(usable.any(-1), np.argmax(usable, -1), -1)
    keep = (v2_first >= 0) & np.take_along_axis(usable, np.maximum(v2_first, 0)[..., None], -1)[..., 0]
    default = np.where(keep, v2_first, new_first).astype(np.int16)
    return default, (v2_first >= 0) & (default != v2_first)


def load_runs(paths):
    """Per scale token (2 decimals): object name -> (run file, row); later paths replace earlier rows."""
    rows = {}
    for path in paths:
        with np.load(path) as run:
            tag = scale_text(float(run["scale"]))
            for i, name in enumerate(run["object_name"].tolist()):
                rows.setdefault(tag, {})[name] = (path, i)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="Whole-scale run npz files.")
    parser.add_argument("--recheck", type=Path, nargs="*", default=[], help="Small-scene re-check runs (replace).")
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    v2_rest = np.load(args.v2 / "rest_poses.npz")
    v2_objects = np.load(args.v2 / "objects.npz")
    names = v2_rest["object_name"].tolist()
    scales = np.asarray(v2_rest["scales"], dtype=np.float64)
    tags = [scale_text(s) for s in scales]
    index = {n: i for i, n in enumerate(names)}
    obj_index = {n: i for i, n in enumerate(v2_objects["object_name"].tolist())}
    train = np.zeros((len(names), len(scales)), dtype=bool)
    for n, i in index.items():
        if n in obj_index:
            train[i] = v2_objects["train_scale"][obj_index[n]] & ~v2_objects["excluded"][obj_index[n]]
    rows = load_runs(list(args.runs) + list(args.recheck))
    cache = {}

    def run(path):
        """A run's arrays, its modes' admission recomputed with rest_rule.admitted (the rule as of this table)."""
        if path not in cache:
            r = dict(np.load(path))
            rule = json.loads(str(r["rule"]))
            replace = {key: r[f"replace_{key}"] for key in
                       ("stopped", "supported", "anomaly", "final_shift_m", "final_turn_rad", "early_m", "early_rad")}
            exact = r["replacements_m"].tolist().index(0.0)
            r["mode_usable"] = admitted(replace, rule["task_tolerance_m"], rule["task_tolerance_rad"])[..., exact] & (
                r["mode_id"] >= 0)
            cache[path] = r
        return cache[path]

    width = SEEDS
    for tag in rows:
        for path, i in rows[tag].values():
            ids = run(path)["mode_id"][i]
            width = max(width, int(ids.max()) + 1)
    N, S, K = len(names), len(scales), width
    out = {"present": np.zeros((N, S, K), bool), "usable": np.zeros((N, S, K), bool),
           "start_quat_xyzw": np.full((N, S, K, 4), np.nan, np.float32),
           "start_height_m": np.full((N, S, K), np.nan, np.float32),
           "top_height_m": np.full((N, S, K), np.nan, np.float32), "bottom_m": np.full((N, S, K), np.nan, np.float32),
           "footprint_radius_m": np.full((N, S, K), np.nan, np.float32),
           "mode_source_seed": np.full((N, S, K), -1, np.int16), "mode_source_release": np.full((N, S, K), -1, np.int16),
           "replace_final_shift_mm": np.full((N, S, K), np.nan, np.float32),
           "replace_final_turn_deg": np.full((N, S, K), np.nan, np.float32),
           "replace_excursion_mm": np.full((N, S, K), np.nan, np.float32),
           "replace_excursion_deg": np.full((N, S, K), np.nan, np.float32),
           "seed_mode": np.full((N, S, SEEDS, 2), -1, np.int16),
           "seed_stop_s": np.full((N, S, SEEDS, 2), np.nan, np.float32),
           "seed_anomaly": np.zeros((N, S, SEEDS, 2), bool), "validated": np.zeros((N, S), bool)}
    # The rule: the whole-scale runs' parameters, the re-checks' longer watch and the admission recomputed here.
    rule = json.loads(str(run(args.runs[0])["rule"]))
    rule["recheck_max_s"] = max([json.loads(str(run(p)["rule"]))["max_s"] for p in args.recheck] or [rule["max_s"]])
    rule["admission"] = ("rest_rule.admitted at the training placement (0 mm): stopped, supported, no anomaly, the final"
                         " pose and the first window's motion within the task tolerance")
    rule["placement_m"] = 0.0
    rule = json.dumps(rule)
    for j, tag in enumerate(tags):
        for name, (path, i) in rows.get(tag, {}).items():
            n = index[name]
            r = run(path)
            out["validated"][n, j] = True
            for m, mode in enumerate(r["mode_id"][i].tolist()):
                if mode < 0:
                    continue
                out["present"][n, j, mode] = True
                out["usable"][n, j, mode] = bool(r["mode_usable"][i, m])
                out["start_quat_xyzw"][n, j, mode] = r["mode_quat_xyzw"][i, m]
                out["start_height_m"][n, j, mode] = r["mode_height_m"][i, m]
                out["top_height_m"][n, j, mode] = r["mode_height_m"][i, m] + r["mode_top_m"][i, m]
                out["bottom_m"][n, j, mode] = r["mode_bottom_m"][i, m]
                out["footprint_radius_m"][n, j, mode] = r["mode_footprint_radius_m"][i, m]
                out["mode_source_seed"][n, j, mode], out["mode_source_release"][n, j, mode] = r["mode_source"][i, m]
                out["replace_final_shift_mm"][n, j, mode] = 1e3 * np.nanmax(r["replace_final_shift_m"][i, m])
                out["replace_final_turn_deg"][n, j, mode] = np.degrees(np.nanmax(r["replace_final_turn_rad"][i, m]))
                out["replace_excursion_mm"][n, j, mode] = 1e3 * np.nanmax(r["replace_excursion_m"][i, m])
                out["replace_excursion_deg"][n, j, mode] = np.degrees(np.nanmax(r["replace_excursion_rad"][i, m]))
            seeds = r["mode_of_release"][i].shape[0]
            out["seed_mode"][n, j, :seeds] = r["mode_of_release"][i]
            out["seed_stop_s"][n, j, :seeds] = r["settle_stopped_at_s"][i]
            out["seed_anomaly"][n, j, :seeds] = r["settle_anomaly"][i] > 0.5
    # The old rule's admitted seed slots (v2), kept for pinning selections made under it, and the pinned default.
    v2_usable = np.asarray(v2_rest["usable"], bool)
    v2_first = np.where(v2_usable.any(-1), np.argmax(v2_usable, -1), -1)
    out["v2_usable"] = np.zeros_like(out["usable"])
    out["v2_usable"][..., :v2_usable.shape[-1]] = v2_usable
    out["default_rest_index"], out["default_rest_changed"] = pinned_default(out["v2_usable"], out["usable"])
    out["in_dataset"] = train & out["usable"].any(-1)
    out.update(object_name=np.asarray(names), scales=scales, spawn_clearance_m=np.float32(0.0),
               rule=np.asarray(rule), train_scale=train)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **out)

    # Comparison with v2 per scale (trainable pairs).
    summary = {"rule": json.loads(rule), "scales": {}}
    for j, tag in enumerate(tags):
        t = train[:, j] & out["validated"][:, j]
        v2_poses = int(v2_usable[t, j].sum())
        v2_pairs = int(v2_usable[t, j].any(-1).sum())
        new_modes = int(out["usable"][t, j].sum())
        new_seed_slots = int(out["usable"][t, j, :SEEDS].sum())
        new_pairs = int(out["usable"][t, j].any(-1).sum())
        recovered = [names[i] for i in np.flatnonzero(t & ~v2_usable[:, j].any(-1) & out["usable"][:, j].any(-1))]
        lost = [names[i] for i in np.flatnonzero(t & v2_usable[:, j].any(-1) & ~out["usable"][:, j].any(-1))]
        summary["scales"][tag] = {
            "trainable_pairs_validated": int(t.sum()), "unvalidated_trainable_pairs": int((train[:, j] & ~out["validated"][:, j]).sum()),
            "v2_usable_poses": v2_poses, "v2_pairs_with_usable": v2_pairs,
            "v3_usable_modes": new_modes, "v3_usable_seed_slot_modes": new_seed_slots,
            "v3_new_face_modes": new_modes - new_seed_slots, "v3_pairs_with_usable": new_pairs,
            "v3_present_modes": int(out["present"][t, j].sum()),
            "recovered_pairs": recovered, "lost_pairs": lost,
            "pinned_default_kept": int((t & (v2_first[:, j] >= 0) & ~out["default_rest_changed"][:, j]).sum()),
            "pinned_default_changed": int((t & out["default_rest_changed"][:, j]).sum()),
            "seed_releases_with_anomaly": int(out["seed_anomaly"][t, j].sum())}
    args.output.with_name("rest_poses_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({tag: {k: v for k, v in s.items() if k not in ("recovered_pairs", "lost_pairs")} | {
        "recovered": len(s["recovered_pairs"]), "lost": len(s["lost_pairs"])} for tag, s in summary["scales"].items()},
        indent=1))


if __name__ == "__main__":
    main()

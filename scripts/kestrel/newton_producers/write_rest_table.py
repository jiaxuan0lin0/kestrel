"""The rest table (``rest_poses.npz``) that the target-set build reads, from the parts of a validate_rest_poses.py run.

Layout: (object, scale, mode) arrays over the objects and scales of the earlier table that the run read. Every training
entry takes its modes from the run; its default rest index is its first usable mode.

    python scripts/kestrel/newton_producers/write_rest_table.py \
        --earlier .../earlier/rest_poses.npz --run rest_run.npz --output .../assets/rest_poses.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SEEDS = 13
EMPTY = {"b": False, "f": np.nan, "i": -1}


def join(parts: list[dict]) -> dict:
    """The entries of all parts; a part with fewer mode columns than another gets empty ones."""
    out = {"rule": parts[0]["rule"]}
    for key, first in parts[0].items():
        if first.ndim == 0 or len(first) != len(parts[0]["object_name"]):
            continue  # settings of the run, not one row per entry
        rows = [part[key] for part in parts]
        if first.ndim > 1:
            width = max(row.shape[1] for row in rows)
            rows = [np.concatenate([row, np.full((len(row), width - row.shape[1]) + row.shape[2:],
                                                 EMPTY[row.dtype.kind], row.dtype)], 1) for row in rows]
        out[key] = np.concatenate(rows)
    return out


def rest_table(earlier: dict, run: dict) -> dict:
    """The table: the earlier table's layout, objects, scales, train flags and ``v2_usable``; the run's modes."""
    names, scales = earlier["object_name"].tolist(), np.asarray(earlier["scales"], np.float32)
    n_of = {name: i for i, name in enumerate(names)}
    n = np.asarray([n_of[name] for name in run["object_name"].tolist()])  # name lookup (setup)
    s = np.argmax(np.isclose(scales[None], np.asarray(run["scale"], np.float32)[:, None], rtol=0, atol=1e-6), 1)
    if not earlier["train_scale"][n, s].all() or earlier["train_scale"].sum() != len(n):
        raise ValueError("The run's entries differ from the earlier table's train entries.")
    mode_id = run["mode_id"]
    present = mode_id >= 0
    K = max(earlier["usable"].shape[-1], int(mode_id.max()) + 1)
    N, S = earlier["train_scale"].shape
    e, c = np.nonzero(present)
    m = mode_id[e, c]
    ne, se = n[e], s[e]

    def table(shape, dtype, fill):
        return np.full((N, S, K) + shape, fill, dtype)

    out = {"present": table((), bool, False), "usable": table((), bool, False),
           "start_quat_xyzw": table((4,), np.float32, np.nan), "start_height_m": table((), np.float32, np.nan),
           "top_height_m": table((), np.float32, np.nan), "bottom_m": table((), np.float32, np.nan),
           "footprint_radius_m": table((), np.float32, np.nan), "mode_source_seed": table((), np.int16, -1),
           "mode_source_release": table((), np.int16, -1), "replace_final_shift_mm": table((), np.float32, np.nan),
           "replace_final_turn_deg": table((), np.float32, np.nan), "replace_excursion_mm": table((), np.float32, np.nan),
           "replace_excursion_deg": table((), np.float32, np.nan), "v2_usable": table((), bool, False)}
    out["present"][ne, se, m] = True
    out["usable"][ne, se, m] = run["mode_usable"][e, c]
    out["start_quat_xyzw"][ne, se, m] = run["mode_quat_xyzw"][e, c]
    out["start_height_m"][ne, se, m] = run["mode_height_m"][e, c]
    out["top_height_m"][ne, se, m] = run["mode_height_m"][e, c] + run["mode_top_m"][e, c]
    out["bottom_m"][ne, se, m] = run["mode_bottom_m"][e, c]
    out["footprint_radius_m"][ne, se, m] = run["mode_footprint_radius_m"][e, c]
    out["mode_source_seed"][ne, se, m] = run["mode_source"][e, c, 0]
    out["mode_source_release"][ne, se, m] = run["mode_source"][e, c, 1]
    out["replace_final_shift_mm"][ne, se, m] = 1e3 * run["replace_final_shift_m"][e, c, 0]
    out["replace_final_turn_deg"][ne, se, m] = np.degrees(run["replace_final_turn_rad"][e, c, 0])
    out["replace_excursion_mm"][ne, se, m] = 1e3 * run["replace_excursion_m"][e, c, 0]
    out["replace_excursion_deg"][ne, se, m] = np.degrees(run["replace_excursion_rad"][e, c, 0])
    width = earlier["v2_usable"].shape[-1]
    out["v2_usable"][..., :width] = earlier["v2_usable"]
    usable = out["usable"]
    out["validated"] = earlier["train_scale"].copy()
    out["default_rest_index"] = np.where(usable.any(-1), np.argmax(usable, -1), -1).astype(np.int16)
    out["default_rest_changed"] = earlier["train_scale"] & (out["default_rest_index"] != earlier["default_rest_index"])
    out["train_scale"] = earlier["train_scale"].copy()
    seeds = run["mode_of_release"].shape[1]
    out["seed_mode"] = np.full((N, S, SEEDS, 2), -1, np.int16)
    out["seed_stop_s"] = np.full((N, S, SEEDS, 2), np.nan, np.float32)
    out["seed_anomaly"] = np.zeros((N, S, SEEDS, 2), bool)
    out["seed_mode"][n, s, :seeds] = run["mode_of_release"]
    out["seed_stop_s"][n, s, :seeds] = run["settle_stopped_at_s"]
    out["seed_anomaly"][n, s, :seeds] = run["settle_anomaly"] > 0.5
    out["rest_source"] = np.where(earlier["train_scale"], "newton", "").astype("<U8")
    out["in_dataset"] = out["train_scale"] & usable.any(-1)
    rule = json.loads(str(run["rule"]))
    rule["engine"] = "Newton (MuJoCo Warp), manipulation.physics.newton (P1); validate_rest_poses.py"
    out.update(object_name=earlier["object_name"], scales=earlier["scales"], spawn_clearance_m=np.float32(0.0),
               rule=np.asarray(json.dumps(rule)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--earlier", type=Path, required=True, help="The rest table given to validate_rest_poses.py.")
    parser.add_argument("--run", type=Path, nargs="+", required=True, help="The outputs of validate_rest_poses.py.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"{args.output} exists; the rest table is written once.")
    earlier = dict(np.load(args.earlier))
    out = rest_table(earlier, join([dict(np.load(path)) for path in args.run]))
    train = out["train_scale"]
    missing = int((train & ~out["in_dataset"]).sum())
    if missing:
        raise RuntimeError(f"{missing} entries have no usable rest pose.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **out)
    summary = {"engine": "Newton", "entries": int(train.sum()), "usable_modes": int(out["usable"][train].sum()),
               "present_modes": int(out["present"][train].sum()),
               "default_rest_changed": int(out["default_rest_changed"].sum()),
               "earlier_usable_modes": int(earlier["usable"][train].sum()),
               "modes_per_entry": np.bincount(out["usable"][train].sum(-1)).tolist()}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

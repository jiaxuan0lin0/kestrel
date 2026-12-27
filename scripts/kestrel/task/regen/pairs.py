"""The physics filter's candidates after the posture fold: per (target, orientation, level) pair that keeps near cells
in the table, one of its cells drawn with the target's seed; the cell centre's object pose, palm pose and arm solution
recomputed with the reset's computation (centre_palm_targets, cell_kinematics, grasp_seeds, solve(home)), the hand at
the level times the grasp hand.

    python scripts/kestrel/task/regen/pairs.py <set> <output npz> [<cells npz | -> \\
        [<table npz>]] [--workers N]

The 12-01 script logs/analysis/fr3_s2mount_20261201/pairs_post.py, its output unchanged: the per-target draws (each
target its own generator, seeded by its id) run in a CPU process pool over contiguous target chunks, concatenated in
the table's target order; the reset IK runs as before (one device, the same 1 << 18 chunks). With <cells npz>
(target_id, orientation, level, cell, representative: near_siblings.py's sibling cells) those cells instead of one
drawn per pair, in its order per target (each must be a near cell of the table; the representative column carried
over); <table npz> another table of the set (a subset's dry run) for the set's own.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parallel import cpu_workers, process_pool, split  # noqa: E402

import numpy as np  # noqa: E402

COLUMNS = ("target_id", "orientation", "level", "cell", "kind", "tilt_deg", "lift_m", "touching")
PROBLEM = ("quat", "rest", "offset", "p_op", "q_op", "hand_q")
_STATE = {}


def _init(name: str, path: str, given_path: str | None) -> None:
    from manipulation.tasks.kestrel.core.mdp import arm_starts as s
    from manipulation.tasks.kestrel.core.targets.target_set import load

    ts = load(name)
    meta = s.read_metadata(path)
    _STATE.update(ts=ts, path=path, per=s.cells_per_orientation({k: meta[k] for k in ("region_m", "cell_m",
                                                                                     "yaw_bins")}),
                  levels=np.asarray(s.START_LEVELS, dtype=np.float32),
                  slot_of={int(t): i for i, t in enumerate(ts.target_ids)},
                  given=dict(np.load(given_path)) if given_path else None)


def _targets(targets: list[int]) -> list[tuple]:
    """pairs_post.py's per-target body for ``targets`` (in order): (cols, prob, representative) per target that has
    rows."""
    from manipulation.tasks.kestrel.core.mdp import arm_starts as s

    ts, path, per, levels, slot_of, given = (_STATE[k] for k in ("ts", "path", "per", "levels", "slot_of", "given"))
    out = []
    entries = s.read_entries(path, targets)[1]
    if given is not None:  # the rows of each target, in their order
        order = np.argsort(given["target_id"], kind="stable")
        ids, first = np.unique(given["target_id"][order], return_index=True)
        rows_of = dict(zip(ids.tolist(), np.split(order, first[1:])))
    for t in targets:
        d = entries[int(t)]
        near = np.unpackbits(d["near_mask"], axis=-1)[..., :per].astype(bool)
        representative = None
        if given is None:
            o, l = np.nonzero(near.any(-1))
            if not len(o):
                continue
            rng = np.random.default_rng(int(t) % (2 ** 32))
            cells = np.array([rng.choice(np.flatnonzero(near[a, b])) for a, b in zip(o, l)])
        else:
            mine = rows_of.get(int(t))
            if mine is None:
                continue
            o, l, cells = (given[k][mine].astype(np.int64) for k in ("orientation", "level", "cell"))
            if ((o < 0) | (o >= near.shape[0]) | (l < 0) | (l >= near.shape[1]) | (cells < 0)
                    | (cells >= per)).any():
                raise SystemExit(f"target {t}: a given orientation, level or cell is outside its table {path}")
            if not near[o, l, cells].all():
                raise SystemExit(f"target {t}: a given cell is not a near cell of {path}")
            representative = given["representative"][mine].astype(np.int64)
        content = ts.target_content(slot_of[int(t)])
        lift = d["lift_m"][o, l]
        cols = (np.full(len(o), int(t)), o, l, cells, d["orientation_kind"][o], d["tilt_deg"][o],
                lift, d["touching"][o, l])
        prob = (d["orientation_xyzw"][o], d["rest_height_m"][o],
                np.float32(content["object"]["spawn_clearance_m"]) + lift.astype(np.float32),
                np.repeat(np.asarray([content["palm_position_object_m"]], np.float32), len(o), 0),
                np.repeat(np.asarray([content["palm_quaternion_object_xyzw"]], np.float32), len(o), 0),
                levels[l, None] * np.asarray(content["hand_q_rad"], np.float32)[None])
        out.append((cols, prob, representative))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("target_set")
    parser.add_argument("output", type=Path)
    parser.add_argument("cells", nargs="?", default="-")
    parser.add_argument("table", nargs="?", default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    started = time.time()
    import torch

    from manipulation.tasks.kestrel.core.mdp import arm_starts as s
    from manipulation.tasks.kestrel.core.targets.target_set import load

    given = dict(np.load(args.cells)) if args.cells != "-" else None
    # The given cells: integer columns of one length (review 12-01 round 3: a negative cell was read from the end of a
    # row and solved as a valid cell), checked against each target's table below.
    if given is not None:
        keys = ("target_id", "orientation", "level", "cell", "representative")
        if (any(key not in given or given[key].dtype.kind not in "iu" or given[key].ndim != 1 for key in keys)
                or len({len(given[key]) for key in keys}) != 1):
            raise SystemExit(f"{args.cells}: needs integer columns {keys} of one length")
    dev = torch.device(args.device)
    ts = load(args.target_set)
    path = args.table or str(ts.verified_derived_path(s.ARM_START_COLUMNS_KIND))
    meta = s.read_metadata(path)
    grid = {k: meta[k] for k in ("region_m", "cell_m", "yaw_bins")}
    nx, ny = s.grid_bins(grid)
    levels = np.asarray(s.START_LEVELS, dtype=np.float32)
    workers = cpu_workers(args.workers)
    with process_pool(workers, _init, (args.target_set, path, None if given is None else args.cells)) as pool:
        rows = [row for part in pool.map(_targets, split([int(t) for t in meta["target_ids"]], 4 * workers))
                for row in part]
    draw_s = time.time() - started
    out = {k: np.concatenate([row[0][i] for row in rows]) for i, k in enumerate(COLUMNS)}
    if given is not None:
        out["representative"] = np.concatenate([row[2] for row in rows])
        if len(out["target_id"]) != len(given["target_id"]):
            raise SystemExit(f"{args.cells} names targets {path} does not hold.")
    prob = {k: np.concatenate([row[1][i] for row in rows]) for i, k in enumerate(PROBLEM)}
    P = {k: torch.tensor(v, device=dev) for k, v in prob.items() if k != "hand_q"}
    cell = torch.tensor(out["cell"], device=dev)
    kin = s.cell_kinematics(dev)
    seeds = s.seed_tensors(dev)
    home = s.home_joints(dev)
    base = s.base_position(dev)
    res = {k: [] for k in ("object_position", "object_quaternion_xyzw", "palm_position_base", "palm_quaternion_xyzw",
                           "arm_q", "ik_ok")}
    for a in range(0, len(cell), 1 << 18):
        b = min(len(cell), a + (1 << 18))
        c = cell[a:b]
        _, _, op, oq, _, pp, pq = s.centre_palm_targets(P["quat"][a:b], P["rest"][a:b], P["offset"][a:b],
                                                         c // (nx * ny), (c // ny) % nx, c % ny, grid,
                                                         P["p_op"][a:b], P["q_op"][a:b], base)
        r = kin.solve(pp, pq, s.grasp_seeds(pq, seeds), home=home)
        for k, v in (("object_position", op), ("object_quaternion_xyzw", oq), ("palm_position_base", pp),
                     ("palm_quaternion_xyzw", pq), ("arm_q", r.q), ("ik_ok", r.ok)):
            res[k].append(v.cpu().numpy())
    out.update({k: np.concatenate(v) for k, v in res.items()})
    out["hand_q"] = prob["hand_q"]
    out["levels"] = levels
    np.savez_compressed(args.output, **out)
    print(json.dumps({"set": args.target_set, "pairs": int(len(cell)), "ik_ok": int(out["ik_ok"].sum()),
                      "self_stable": int((out["kind"] == 0).sum()), "hand_supported": int((out["kind"] == 1).sum()),
                      "rows": int(len(np.unique(out["target_id"]))), "draw_s": round(draw_s, 1),
                      "total_s": round(time.time() - started, 1), "workers": workers}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""The gate-need log's files, <run>/gate_need/it_<update>.npz (core/rl/gate_need.py measures them), and their reader:

    python manipulation/tasks/kestrel/core/rl/gate_need_files.py RUN [--pool 10]

A file holds, over the first minibatch of that update on every rank, per role ("actor", "critic") arrays (3, units) in the
order of GATES, and the role's valid steps. With q the gate's value, D = dL/dq the gradient of the training loss at it (over
the rest of its 16-step window) and d the sum of a lane's D over its valid steps with q < SHUT:

    <role>_lanes                      lanes with at least one such step
    <role>_need_sum, _need_square     the sums of d and of d^2 over those lanes
    <role>_shut, _deep, _open         valid steps with q < 0.05, q < 0.01, q > 0.10
    <role>_mean                       the mean q over the valid steps
    <role>_valid_steps                valid steps (one number)

A unit is "up" (opening it lowers the loss) when d's mean lies more than T_BOUND standard errors below 0, "down" when it lies
as far above, and neither with fewer than MIN_LANES lanes: a t from a few lanes exceeds the bound by chance.

The reader pools ``--pool`` consecutive files and prints per role and gate: the units up and down, the share of the valid steps
that are shut, and of the units up in the previous pool the share whose shut share fell, the share still up, and the share
still up whose shut share did not fall.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

FOLDER = "gate_need"
ROLES = ("actor", "critic")
GATES = ("input", "forget", "output")
COUNTS = ("lanes", "shut", "deep", "open")
SHUT, DEEP, OPEN = 0.05, 0.01, 0.10
T_BOUND = 3.0
MIN_LANES = 30


def directions(lanes, need_sum, need_square) -> np.ndarray:
    """+1 for a unit "up", -1 for "down", else 0."""
    lanes, need_sum, need_square = (np.asarray(value, dtype=np.float64) for value in (lanes, need_sum, need_square))
    n = np.maximum(lanes, 2.0)
    mean = need_sum / n
    error = np.sqrt(np.maximum(need_square / n - mean * mean, 0.0) / (n - 1.0))
    enough = lanes >= MIN_LANES
    return (enough & (mean < -T_BOUND * error)).astype(np.int64) - (enough & (mean > T_BOUND * error))


def scalars(arrays: dict) -> dict[str, float]:
    """One log's TensorBoard values: per role and gate the units up and down and the share of the shut steps in each."""
    out = {}
    for role in ROLES:
        if f"{role}_lanes" not in arrays:
            continue
        side = directions(*(arrays[f"{role}_{name}"] for name in ("lanes", "need_sum", "need_square")))
        for row, gate in enumerate(GATES):
            shut = np.asarray(arrays[f"{role}_shut"][row], dtype=np.float64)
            for name, sign in (("up", 1), ("down", -1)):
                chosen = side[row] == sign
                out[f"GateNeed/units_{name}/{role}_{gate}"] = float(chosen.sum())
                out[f"GateNeed/shut_share_{name}/{role}_{gate}"] = float(shut[chosen].sum() / max(shut.sum(), 1.0))
    return out


def read_pools(run, size: int) -> list[dict]:
    """The run's files in runs of ``size`` consecutive ones (an incomplete last run is left out), summed; "updates": first
    and last."""
    files = sorted((Path(run) / FOLDER).glob("it_*.npz"), key=lambda path: int(path.stem[3:]))
    pools = []
    for start in range(0, len(files) - size + 1, size):
        chosen, total = files[start:start + size], {}
        for path in chosen:
            with np.load(path) as data:
                for key in data.files:
                    value = data[key].astype(np.float64)
                    if key.endswith("_mean"):
                        value = value * float(data[key.removesuffix("mean") + "valid_steps"])
                    total[key] = total.get(key, 0.0) + value
        for key in [key for key in total if key.endswith("_mean")]:
            total[key] /= max(float(total[key.removesuffix("mean") + "valid_steps"]), 1.0)
        pools.append({**total, "updates": tuple(int(path.stem[3:]) for path in (chosen[0], chosen[-1]))})
    return pools


def compare(pool: dict, previous: dict | None, role: str, row: int) -> dict[str, float]:
    """One line of the reader: the shares are of the units up in ``previous`` (nan without any)."""
    def of(values):
        side = directions(*(values[f"{role}_{name}"][row] for name in ("lanes", "need_sum", "need_square")))
        return side, values[f"{role}_shut"][row] / max(float(values[f"{role}_valid_steps"]), 1.0)

    side, shut = of(pool)
    out = {"up": int((side == 1).sum()), "down": int((side == -1).sum()), "shut": float(shut.mean()),
           "fell": float("nan"), "still_up": float("nan"), "still_up_not_fallen": float("nan")}
    if previous is not None:
        old_side, old_shut = of(previous)
        up = old_side == 1
        if up.any():
            fell, still = shut[up] < old_shut[up], side[up] == 1
            out.update(fell=float(fell.mean()), still_up=float(still.mean()),
                       still_up_not_fallen=float((still & ~fell).mean()))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--pool", type=int, default=10, help="consecutive files per pool")
    args = parser.parse_args()
    if args.pool < 1:
        parser.error("--pool must be positive")
    pools = read_pools(args.run, args.pool)
    if not pools:
        raise SystemExit(f"{args.run / FOLDER} has fewer than {args.pool} files")
    for role in ROLES:
        for row, gate in enumerate(GATES):
            if f"{role}_lanes" not in pools[0]:
                continue
            print(f"\n{role} {gate}\n{'updates':>13s} {'up':>5s} {'down':>5s} {'shut %':>7s} | of the previous pool's up: "
                  f"{'fell %':>7s} {'still up %':>11s} {'still up, not fallen %':>23s}")
            for index, pool in enumerate(pools):
                line = compare(pool, pools[index - 1] if index else None, role, row)
                first, last = pool["updates"]
                print(f"{f'{first}-{last}':>13s} {line['up']:5d} {line['down']:5d} {100 * line['shut']:7.2f} | "
                      f"{'':26s} {100 * line['fell']:7.1f} {100 * line['still_up']:11.1f} "
                      f"{100 * line['still_up_not_fallen']:23.1f}")


if __name__ == "__main__":
    main()

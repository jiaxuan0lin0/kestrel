"""The FR3 grasp height table of a target set, derive_arm_grasp_heights.py's output computed by a CPU process pool.

    python scripts/kestrel/task/regen/heights.py --target-set <set> --arm-start-table <table> \\
        --output <heights npz> [--targets <ids>] [--workers N]

The same table as ``derive_arm_grasp_heights.py`` (its functions; arrays, metadata and header equal): the per-target
work - the orientation rows and z_ref (target_orientations, grasp_link8_heights) and the z_ref exemption
(_grasp_or_start_rows: per target its zero-lift self-stable near cells' centres, the running adapter's mount clearance)
- runs per contiguous chunk of targets, and table_clearing_raise per contiguous chunk of rows; each value is computed
per target / per row (the chunking does not enter any value: the clearance is one Warp evaluation per row, the
torch ops before it elementwise), and the chunks are concatenated in the script's order. 12-16: the single-process
script spent 230 of 282 s in single-threaded Warp CPU launches of the mount clearance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parallel import cpu_workers, process_pool, selected_slots, split  # noqa: E402

import numpy as np  # noqa: E402

_STATE = {}


def _init(target_set_name: str, bank_path: str) -> None:
    from manipulation.tasks.kestrel.core.targets.target_set import load as load_target_set

    _STATE["target_set"] = load_target_set(target_set_name)
    with np.load(bank_path, allow_pickle=False) as data:
        _STATE["bank"] = {name.removesuffix("_quaternion_xyzw"): np.array(data[name]) for name in data.files
                          if name.endswith("_quaternion_xyzw")}


def _rows(slots: list[int]) -> list[dict]:
    """derive_arm_grasp_heights.main's per-target items (the fields it uses) and z_ref."""
    from derive_arm_starts import target_orientations
    from manipulation.tasks.kestrel.core.mdp import arm_grasp_heights as heights

    out = []
    for slot in slots:
        item = target_orientations(_STATE["target_set"], slot, _STATE["bank"], {}, every_settled_pose=True,
                                   in_mode=False)
        out.append({key: item[key] for key in ("target_id", "quaternion", "rest_height_m", "palm_position_object_m",
                                                "palm_quaternion_object_xyzw")}
                   | {"z_ref": heights.grasp_link8_heights(item["quaternion"], item["rest_height_m"],
                                                           item["palm_position_object_m"],
                                                           item["palm_quaternion_object_xyzw"])})
    return out


def _exemption(path: str, rows: list[dict], device: str):
    from derive_arm_grasp_heights import _grasp_or_start_rows

    count = [len(item["rest_height_m"]) for item in rows]
    return _grasp_or_start_rows(path, rows, count, _STATE["target_set"], device)


def _raise(quaternion, rest_height, palm_position, palm_quaternion, device: str):
    from manipulation.tasks.kestrel.core.mdp import arm_grasp_heights as heights

    return heights.table_clearing_raise(quaternion, rest_height, palm_position, palm_quaternion, device=device)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--target-set", required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--arm-start-table", type=Path, default=None)
    parser.add_argument("--targets", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--infeasible-cells", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    started = time.time()
    from derive_arm_grasp_heights import OUTPUT_NAME
    from manipulation.tasks.kestrel.core.artifacts import content_digest
    from manipulation.tasks.kestrel.core.mdp import arm_grasp_heights as heights
    from manipulation.tasks.kestrel.core.mdp.arm_starts import ARM_START_COLUMNS_KIND
    from manipulation.tasks.kestrel.core.targets.derived_inputs import (verify_assembled,
                                                                         write_assembled_header)
    from manipulation.tasks.kestrel.core.targets.target_set import load as load_target_set

    target_set = load_target_set(args.target_set)
    arm_start_path = args.arm_start_table or target_set.derived_path(ARM_START_COLUMNS_KIND)
    start_sha256 = verify_assembled(arm_start_path, ARM_START_COLUMNS_KIND, target_set=target_set.digest).digest
    bank_path = target_set.verified_derived_path("derived_input/settled_pose_bank")
    slots = selected_slots(target_set, args.targets)
    workers = cpu_workers(args.workers)
    with process_pool(workers, _init, (args.target_set, str(bank_path)), gpu=args.device != "cpu") as pool:
        rows = [item for part in pool.map(_rows, split(slots, 4 * workers)) for item in part]
        table = {item["target_id"]: item.pop("z_ref") for item in rows}
        count = [len(item["rest_height_m"]) for item in rows]
        # The exemption per chunk of targets (each target's centres are one evaluation in the script too).
        parts = split(range(len(rows)), 2 * workers)
        results = list(pool.map(_exemption, [str(arm_start_path)] * len(parts), [[rows[i] for i in p] for p in parts],
                                [args.device] * len(parts)))
        verified = np.concatenate([used for used, _ in results])
        exemption = {"counts": {key: sum(info["counts"][key] for _, info in results)
                                for key in results[0][1]["counts"]},
                     "cells": {key: np.concatenate([info["cells"][key] for _, info in results]).astype(np.int64)
                               for key in results[0][1]["cells"]}}
        if args.infeasible_cells is not None:
            args.infeasible_cells.parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.infeasible_cells, **exemption["cells"])
        quaternion = np.concatenate([item["quaternion"] for item in rows])
        rest_height = np.concatenate([item["rest_height_m"] for item in rows])
        palm_position = np.repeat(np.asarray([item["palm_position_object_m"] for item in rows], dtype=np.float64),
                                  count, axis=0)
        palm_quaternion = np.repeat(np.asarray([item["palm_quaternion_object_xyzw"] for item in rows],
                                               dtype=np.float64), count, axis=0)
        chunks = split(range(len(rest_height)), 2 * workers)
        cut = lambda array: [array[c[0]:c[-1] + 1] for c in chunks]  # noqa: E731
        raise_all = np.concatenate(list(pool.map(_raise, cut(quaternion), cut(rest_height), cut(palm_position),
                                                 cut(palm_quaternion), [args.device] * len(chunks))))
    raise_all = np.where(verified, 0.0, raise_all)
    raised = dict(zip(table, np.split(raise_all, np.cumsum(count)[:-1])))
    table = {target: value + raised[target] for target, value in table.items()}
    output = args.output or target_set.derived_directory / OUTPUT_NAME
    parameters = heights.generation_parameters()
    bank_sha256 = hashlib.sha256(Path(bank_path).read_bytes()).hexdigest()
    heights.write_arm_grasp_height_table(output, table, raised, {"target_set": target_set.digest,
                                                                 "settled_pose_bank_sha256": bank_sha256,
                                                                 "arm_start_table_sha256": start_sha256})
    write_assembled_header(output, heights.ARM_GRASP_HEIGHT_KIND, target_set=target_set.digest,
                           provenance=[{"producer": "derive_arm_grasp_heights",
                                        "inputs": {"settled_pose_bank_sha256": bank_sha256,
                                                   "arm_start_table_sha256": start_sha256},
                                        "parameters": {"controls_digest": content_digest(parameters)}}])
    values = np.concatenate(list(table.values()))
    print(f"[ARM GRASP HEIGHTS] {json.dumps({'targets': len(table), 'rows': int(len(values)), 'raised_rows': int((raise_all > 0).sum()), 'exemption': exemption['counts'], 'cells_not_cleared': len(exemption['cells']['cell']), 'min_m': round(float(values.min()), 4), 'max_m': round(float(values.max()), 4), 'total_s': round(time.time() - started, 1), 'output': str(output), 'workers': workers})}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Build the FR3 grasp height table of a target set (manipulation/tasks/kestrel/core/mdp/arm_grasp_heights.py).

    python scripts/kestrel/task/derive_arm_grasp_heights.py

Per target, over the dataset rest pose and every settled pose of its object's bank (the arm start table generator's
orientations, derive_arm_starts.target_orientations), fr3_link8's height above the FR3 base at the target's final palm
pose with the object resting on the table at dh = 0, float64, raised where that pose puts the parts rigid with the palm
into the table (arm_grasp_heights.table_clearing_raise: one batched mount-clearance evaluation per pass over every row of
every target) - except the rows a self-stable zero-lift near cell of the arm start table uses whose centre the running
adapter clears on the bounded table (_grasp_or_start_rows). Written next to the target set's other derived inputs
(derived/arm_grasp_height_columns.npz and its header). No simulator.

The running adapter (FR3_ADAPTER, fr3_h22_geometry.HAND_MOUNT) decides both the raise and the exemption, so a start
table generated for another adapter of the same mount gets heights for the running one. ``--infeasible-cells`` lists
the zero-lift self-stable near cells the running adapter does not clear (the reset's IK clearance and posture rule
refuse them too and start those episodes from a hover cell).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np  # noqa: E402

from derive_arm_starts import target_orientations  # noqa: E402
from manipulation.tasks.kestrel.core.artifacts import content_digest  # noqa: E402
from manipulation.tasks.kestrel.core.mdp import arm_grasp_heights as heights  # noqa: E402
from manipulation.tasks.kestrel.core.mdp.arm_starts import ARM_START_COLUMNS_KIND  # noqa: E402
from manipulation.tasks.kestrel.core.targets.defaults import KESTREL_TARGET_SET  # noqa: E402
from manipulation.tasks.kestrel.core.targets.derived_inputs import (verify_assembled,  # noqa: E402
                                                                     write_assembled_header)
from manipulation.tasks.kestrel.core.targets.target_set import load as load_target_set  # noqa: E402

OUTPUT_NAME = "arm_grasp_height_columns.npz"


def _grasp_or_start_rows(path, rows, count, target_set, device) -> tuple[np.ndarray, dict]:
    """(sum(count),) bool: the rows (ROW_ORDER: bank index + 1) that keep z_ref - a self-stable orientation of the arm
    start table ``path`` with a near cell at a level whose composite rests on the object (lift 0) whose
    centre the RUNNING robot's rigid tool (the adapter pieces and link7) clears on the bounded table: the generator's
    mount clearance (cell_kinematics().mount_clearance >= 0, derive_arm_starts.evaluate_batch) at the cell centre's
    palm pose (centre_palm_targets with the spawn clearance + lift 0). The generator verified the reference grasp in
    exactly that pose and height (Codex review 11-26: a lifted composite verifies a raised grasp, not the resting one),
    some cells with the tool past a table edge; a start table shared by several adapters of one mount holds cells
    verified for the adapter it was generated with, so the clearance is decided again for the running one (review 12-01
    round 3: 27 rows of 5 targets kept z_ref under the FINAL2 Cylinder adapter with every such centre in the table). A
    hand-supported (tilted) orientation reads its source pose's row (its bank index) as a stand-in: its own height is
    not that row's (PLAN_D lifts by the object centre's height), so it verifies nothing. Also returns the zero-lift
    self-stable near cells whose centre the running tool does not clear (``cells``: target_id, orientation, level,
    cell; the reset's IK refuses them too - its clearance holds the same tool - and falls back to a hover start) and the
    counts."""
    import torch

    from manipulation.tasks.kestrel.core.mdp import arm_starts as starts

    used = np.zeros(int(sum(count)), dtype=bool)
    first = np.cumsum([0] + count[:-1])
    metadata, entries = starts.read_entries(path, [item["target_id"] for item in rows])
    grid = {name: metadata[name] for name in ("region_m", "cell_m", "yaw_bins")}
    per = starts.cells_per_orientation(grid)
    nx, ny = starts.grid_bins(grid)
    kinematics, base = starts.cell_kinematics(device), starts.base_position(device)
    slot_of = {int(t): k for k, t in enumerate(target_set.target_ids)}
    infeasible = {key: [] for key in ("target_id", "orientation", "level", "cell")}
    counts = dict(candidate_rows=0, exempt_rows=0, centres=0, centres_not_cleared=0)
    f32 = lambda value: torch.as_tensor(np.asarray(value, dtype=np.float32), device=device)  # noqa: E731
    for start, item in zip(first, rows):
        target = item["target_id"]
        data = entries[int(target)]
        bank = data["bank_index"]
        stable = data["orientation_kind"] == starts.KIND_SELF_STABLE
        zero = (data["lift_m"] == 0.0) & stable[:, None]  # (O, L)
        near = np.unpackbits(data["near_mask"], axis=-1)[..., :per].astype(bool) & zero[..., None]
        orientation, level, cell = np.nonzero(near)
        if not len(cell):
            continue
        # One centre per (orientation, cell): every zero-lift level of an orientation places the object alike.
        centre, inverse = np.unique(np.stack((orientation, cell), 1), axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        content = target_set.target_content(slot_of[int(target)])
        o, c = centre[:, 0], torch.as_tensor(centre[:, 1], device=device)
        *_, palm_position, palm_quaternion = starts.centre_palm_targets(
            f32(data["orientation_xyzw"][o]), f32(data["rest_height_m"][o]),
            torch.full((len(o),), float(np.float32(content["object"]["spawn_clearance_m"])), device=device),
            c // (nx * ny), (c // ny) % nx, c % ny, grid,
            f32(np.repeat([content["palm_position_object_m"]], len(o), 0)),
            f32(np.repeat([content["palm_quaternion_object_xyzw"]], len(o), 0)), base)
        clear = (kinematics.mount_clearance(palm_position, palm_quaternion) >= 0.0).cpu().numpy()
        rows_candidate = np.unique(bank[o])
        used[start + bank[o[clear]] + 1] = True
        counts["candidate_rows"] += len(rows_candidate)
        counts["exempt_rows"] += len(np.unique(bank[o[clear]]))
        counts["centres"] += len(o)
        counts["centres_not_cleared"] += int((~clear).sum())
        lost = ~clear[inverse]
        for key, value in (("target_id", np.full(int(lost.sum()), target)), ("orientation", orientation[lost]),
                           ("level", level[lost]), ("cell", cell[lost])):
            infeasible[key].append(value)
    cells = {key: (np.concatenate(value) if value else np.zeros(0)).astype(np.int64) for key, value in infeasible.items()}
    return used, {"counts": counts, "cells": cells}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--target-set", default=KESTREL_TARGET_SET)
    parser.add_argument("--output", type=Path, default=None,
                        help="the assembled table (default: the target set's derived/arm_grasp_height_columns.npz)")
    parser.add_argument("--arm-start-table", type=Path, default=None,
                        help="the assembled arm start table the heights are derived from and bound to (its cells and "
                             "sha256; default: the target set's)")
    parser.add_argument("--targets", default=None,
                        help="comma-separated target ids: only these (the subset of a subset arm start table)")
    parser.add_argument("--device", default="cpu", help="the device of the mount-clearance evaluations (cpu or cuda:N)")
    parser.add_argument("--infeasible-cells", type=Path, default=None,
                        help="write the zero-lift self-stable near cells the running adapter does not clear (rows: "
                             "target_id, orientation, level, cell)")
    args = parser.parse_args()
    started = time.time()
    target_set = load_target_set(args.target_set)
    arm_start_path = args.arm_start_table or target_set.derived_path(ARM_START_COLUMNS_KIND)
    start_sha256 = verify_assembled(arm_start_path, ARM_START_COLUMNS_KIND, target_set=target_set.digest).digest
    bank_path = target_set.verified_derived_path("derived_input/settled_pose_bank")
    with np.load(bank_path, allow_pickle=False) as data:
        bank = {name.removesuffix("_quaternion_xyzw"): np.array(data[name]) for name in data.files
                if name.endswith("_quaternion_xyzw")}
    table, rows = {}, []
    slots = (range(len(target_set.target_ids)) if args.targets is None else
             sorted(target_set.target_ids.index(int(t)) for t in args.targets.split(",")))
    for slot in slots:
        # Every bank pose in bank order (the table is indexed by bank index + 1), not only the arm cells' in-mode ones.
        item = target_orientations(target_set, slot, bank, {}, every_settled_pose=True, in_mode=False)
        table[item["target_id"]] = heights.grasp_link8_heights(item["quaternion"], item["rest_height_m"],
                                                               item["palm_position_object_m"],
                                                               item["palm_quaternion_object_xyzw"])
        rows.append(item)
    # z_grasp = max(z_ref, z_legal): every row of every target in one batch; the rows a self-stable zero-lift near cell
    # of the arm start table uses keep z_ref where the running adapter clears that cell's centre on the box table (the
    # generator verified the reference grasp there - some with the rigid tool past a table edge; _grasp_or_start_rows).
    count = [len(item["rest_height_m"]) for item in rows]
    verified, exemption = _grasp_or_start_rows(arm_start_path, rows, count, target_set, args.device)
    if args.infeasible_cells is not None:
        args.infeasible_cells.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.infeasible_cells, **exemption["cells"])
    raise_all = heights.table_clearing_raise(
        np.concatenate([item["quaternion"] for item in rows]), np.concatenate([item["rest_height_m"] for item in rows]),
        np.repeat(np.asarray([item["palm_position_object_m"] for item in rows], dtype=np.float64), count, axis=0),
        np.repeat(np.asarray([item["palm_quaternion_object_xyzw"] for item in rows], dtype=np.float64), count, axis=0),
        device=args.device)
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
    print(f"[ARM GRASP HEIGHTS] {json.dumps({'targets': len(table), 'rows': int(len(values)), 'raised_rows': int((raise_all > 0).sum()), 'exemption': exemption['counts'], 'cells_not_cleared': len(exemption['cells']['cell']), 'min_m': round(float(values.min()), 4), 'max_m': round(float(values.max()), 4), 'total_s': round(time.time() - started, 1), 'output': str(output)})}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

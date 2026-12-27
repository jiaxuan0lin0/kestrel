"""The posture rules over an assembled table's near cells: the user's posture rule (11-26) and its Rev-D-equivalent
evaluation (12-01), one pass over the generator's candidate files.

    python scripts/kestrel/task/regen/posture.py work    <set> <assembled table> <candidate dir> <work dir>
    python scripts/kestrel/task/regen/posture.py collect <set> <assembled table> <candidate dir> <work dir> \\
        <posture rejects> <posture_revd rejects> [--report-posture <json>] [--report-revd <json>]

``work``: any number of processes, on any number of machines, share the files (scripts/kestrel/claims.py) and leave one
result per file in the work directory; a file with a result is done. ``collect`` puts the results into two reject masks
of the table's shape (fold_arm_start_rejects.py's REJECT_MASK). A target's rows sit in one file (the generation plan
writes one file per batch) and a file's result does not depend on what its process evaluated before (TorchScript off,
parallel.py). The Rev-D list holds only cells that the posture list keeps, so both fold in one call.

posture.py: reject a near cell if ANY of
  (1) reach_phi >= 135 deg (the horizontal approach vs the outward radial from the base);
  (2') wrist_behind >= 20 mm and |a_xy| >= 0.5 and reach_phi >= 80 deg (the finger axis sideways or back);
  (3) links 4-7 + bracket > 10 mm below the top (the generator's own check: 0 here by construction);
  (4) flange_y . r_hat > 0.78 (the flange / link7 frame's +y axis vs the unit outward horizontal radial base -> wrist);
  (5) z(link7 origin, the joint-7 point at link6's 0.088 m knuckle) - z(palm) < -0.090 m (the stored label).
(4) at the cell centre's solution (the reset's centre_palm_targets, float32), checked against the full FK of the
exported pair solutions of the first 40 files.
posture_revd.py: reject a near cell if r1-r5 fires on the Rev D mount at the same palm pose (r1, r3 the same; r2
shifted by |p8_revd,xy| - |p8_s2,xy|; r4, r5 with the Rev D flange).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parallel  # noqa: E402, F401  (first: TorchScript off)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from manipulation.tasks.kestrel.core.checkpoint import store  # noqa: E402
from scripts.kestrel.claims import claim  # noqa: E402
from scripts.kestrel.task.fold_arm_start_rejects import REJECT_MASK  # noqa: E402

RULES = ("r1", "r2", "r3", "r4", "r5", "total")
_W = {}


def _init(name: str, table_path: str) -> None:
    from derive_arm_starts import ArmGeometry
    from manipulation.robots import fr3_h22_geometry as geometry
    from manipulation.tasks.kestrel.core.mdp import arm_starts as s
    from manipulation.tasks.kestrel.core.targets.target_set import load

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ts = load(name)
    meta = s.read_metadata(table_path)
    grid = {k: meta[k] for k in ("region_m", "cell_m", "yaw_bins")}
    f32 = dict(dtype=torch.float32, device=dev)
    arm = ArmGeometry(dev)
    mount_r, mount_t = geometry.mount_transform()
    revd_r, revd_t = (torch.tensor(v, **f32) for v in geometry._tilted_mount(135.0, 90.0, 0.045, 0.04, 0.0315))
    w = dict(dev=dev, f32=f32, ts=ts, grid=grid, per=s.cells_per_orientation(grid), nxny=s.grid_bins(grid),
             L=len(s.START_LEVELS), table_path=table_path,
             slot_of={int(t): i for i, t in enumerate(ts.target_ids)}, arm=arm,
             mount_r=torch.tensor(mount_r, **f32), mount_t=torch.tensor(mount_t, **f32),
             revd_r=revd_r, revd_t=revd_t, home7=float(s.home_joints("cpu")[6]),
             child=torch.tensor(geometry.quat_wxyz_to_matrix(geometry.FR3_CHILD_ROT_WXYZ), **f32),
             parent6=torch.tensor(geometry.quat_wxyz_to_matrix(geometry.FR3_JOINT_PARENT_ROT_WXYZ[6]), **f32),
             offset6=torch.tensor(geometry.FR3_JOINT_PARENT_POSITION_M[6], **f32),
             v6=torch.tensor(arm.link_vertices[6], **f32), v7=torch.tensor(arm.link_vertices[7], **f32),
             base=s.base_position(dev), s=s, geometry=geometry)
    if not torch.allclose(w["mount_r"], revd_r, atol=1e-6):
        raise SystemExit("The mounts' rotations differ: the palm-fixed evaluation assumes one rotation.")
    _W.update(w)


def _entries(targets) -> dict:
    """The given targets' table columns (arm_starts.read_entries: only their rows are copied)."""
    return _W["s"].read_entries(_W["table_path"], targets)[1]


def _quat_matrix(q):
    x, y, z, w = q.unbind(-1)
    return torch.stack((torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)), -1),
                        torch.stack((2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)), -1),
                        torch.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1)), 1)


def _wrist_clauses(palm_pos, palm_quat, q7):
    """posture.py's (flange_y . r_hat, lowest wrist point - palm z) from the palm pose (base frame) and q7."""
    f32, g = _W["f32"], _W["geometry"]
    r8 = _quat_matrix(palm_quat) @ _W["mount_r"].T  # palm = link8 x mount
    p8 = palm_pos - torch.einsum("nij,j->ni", r8, _W["mount_t"])
    radial = p8[:, :2] / torch.linalg.vector_norm(p8[:, :2], dim=-1, keepdim=True).clamp_min(1e-9)
    facing = (r8[:, :2, 1] * radial).sum(-1)
    p7 = p8 - r8[:, :, 2] * g.FR3_FLANGE_OFFSET_M
    c, sn = torch.cos(q7), torch.sin(q7)
    rx_t = torch.zeros(len(q7), 3, 3, **f32)
    rx_t[:, 0, 0] = 1.0
    rx_t[:, 1, 1], rx_t[:, 1, 2], rx_t[:, 2, 1], rx_t[:, 2, 2] = c, sn, -sn, c  # Rx(q7)^T
    r6 = r8 @ _W["child"] @ rx_t @ _W["parent6"].T  # r7 = r6 P6 Rx(q7) C^T
    p6 = p7 - torch.einsum("nij,j->ni", r6, _W["offset6"])
    z7 = torch.einsum("ni,vi->nv", r8[:, 2], _W["v7"]).amin(-1) + p7[:, 2]
    z6 = torch.einsum("ni,vi->nv", r6[:, 2], _W["v6"]).amin(-1) + p6[:, 2]
    low = torch.minimum(torch.minimum(z6, z7), p8[:, 2]) - palm_pos[:, 2]
    return facing, low


def _flange(palm_pos, r8, t):
    return palm_pos - torch.einsum("nij,j->ni", r8, t)


def _facing(p8, r8):
    radial = p8[:, :2] / torch.linalg.vector_norm(p8[:, :2], dim=-1, keepdim=True).clamp_min(1e-9)
    return (r8[:, :2, 1] * radial).sum(-1)


def _problem(tid, o, first, cell):
    """The cell IK problems' inputs per target (posture.py / posture_revd.py's loop): numpy lists in target order."""
    ts, slot_of = _W["ts"], _W["slot_of"]
    quat, rest, offset, p_op, q_op = [], [], [], [], []
    targets = np.unique(tid).tolist()
    table = _entries(targets)
    for t in targets:
        rows = tid == t
        content = ts.target_content(slot_of[t])
        quat.append(table[t]["orientation_xyzw"][o[rows]])
        rest.append(table[t]["rest_height_m"][o[rows]])
        lift = table[t]["lift_m"][o[rows], first[rows]]
        offset.append(np.float32(content["object"]["spawn_clearance_m"]) + lift.astype(np.float32))
        p_op.append(np.repeat(np.asarray([content["palm_position_object_m"]], dtype=np.float32), rows.sum(), 0))
        q_op.append(np.repeat(np.asarray([content["palm_quaternion_object_xyzw"]], dtype=np.float32), rows.sum(), 0))
    return quat, rest, offset, p_op, q_op


def _posture(arrays: dict, name: str):
    """posture.py's body for one file (its rows ``arrays``): per target its reject
    mask (O, L, C) bool, the clause counts and the FK check (or None without pairs)."""
    dev, f32, s, L, per = _W["dev"], _W["f32"], _W["s"], _W["L"], _W["per"]
    nx, ny = _W["nxny"]
    tid, o, cell, mask = arrays["tid"], arrays["o"], arrays["cell"], arrays["mask"]
    lab = torch.tensor(arrays["labels"], device=dev)
    bits = np.unpackbits(mask.view(np.uint8).reshape(-1, 2), axis=1, bitorder="little")[:, :L].astype(bool)
    first_level = bits.argmax(1)
    lab_of = {n: lab[:, i] for i, n in enumerate(arrays["names"])}
    quat, rest, offset, p_op, q_op = _problem(tid, o, first_level, cell)
    order = np.concatenate([np.flatnonzero(tid == t) for t in np.unique(tid).tolist()])
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    cat = lambda v: torch.tensor(np.concatenate(v), device=dev)[torch.tensor(inv, device=dev)]  # noqa: E731
    cell_t = torch.tensor(cell, device=dev)
    *_, palm_pos, palm_quat = s.centre_palm_targets(cat(quat), cat(rest), cat(offset), cell_t // (nx * ny),
                                                    (cell_t // ny) % nx, cell_t % ny, _W["grid"], cat(p_op),
                                                    cat(q_op), _W["base"])
    q7 = lab_of["j7_dev_rad"] + _W["home7"]
    facing, low = _wrist_clauses(palm_pos, palm_quat, q7)
    r1 = lab_of["reach_phi_deg"] >= 135.0
    r2 = (lab_of["wrist_behind_m"] >= 0.020) & (lab_of["approach_xy"] >= 0.5) & (lab_of["reach_phi_deg"] >= 80.0)
    r3 = lab_of["lowest_plane_link_m"] < -0.010
    r4 = facing > 0.78
    r5 = lab_of["j7_origin_above_palm_m"] < -0.090
    rej = r1 | r2 | r3 | r4 | r5
    w = torch.tensor(bits.sum(1), device=dev)
    counts = {"near": int(w.sum())}
    for k, m in (("r1", r1), ("r2", r2), ("r3", r3), ("r4", r4), ("r5", r5), ("total", rej),
                 ("r1_vertical", r1 & (lab_of["approach_xy"] < 0.3))):
        counts[k] = int(w[m].sum())
    rej_np = rej.cpu().numpy()
    masks = {}
    targets = np.unique(tid).tolist()
    table = _entries(targets)
    for t in targets:
        mask_t = np.zeros((len(table[t]["bank_index"]), L, per), dtype=bool)
        rows = np.flatnonzero((tid == t) & rej_np)
        oo, ll = np.nonzero(bits[rows])
        mask_t[o[rows][oo], ll, cell[rows][oo]] = True
        near_t = np.unpackbits(table[t]["near_mask"], axis=-1)[..., :per].astype(bool)
        if (mask_t & ~near_t).any():
            raise ValueError(f"{name}: target {t} rejects a cell its table does not store")
        masks[t] = (mask_t, near_t)
    check = None
    pair = arrays["pair"]
    if len(pair["target_id"]):
        arm = _W["arm"]
        q = torch.tensor(pair["arm_q"], **f32)
        rot, pos = arm.frames(q)
        r8, p8 = rot[:, 7], pos[:, 7]
        radial = p8[:, :2] / torch.linalg.vector_norm(p8[:, :2], dim=-1, keepdim=True)
        facing_fk = (r8[:, :2, 1] * radial).sum(-1)
        z7 = torch.einsum("ni,vi->nv", rot[:, 6, 2], _W["v7"]).amin(-1) + pos[:, 6, 2]
        z6 = torch.einsum("ni,vi->nv", rot[:, 5, 2], _W["v6"]).amin(-1) + pos[:, 5, 2]
        palm_z = torch.tensor(pair["palm_position_base"][:, 2], **f32)
        low_fk = torch.minimum(torch.minimum(z6, z7), p8[:, 2]) - palm_z
        f2, l2 = _wrist_clauses(torch.tensor(pair["palm_position_base"], **f32),
                                torch.tensor(pair["palm_quaternion_xyzw"], **f32), q[:, 6])
        check = (float((f2 - facing_fk).abs().max()), float((l2 - low_fk).abs().max()))
    return masks, counts, check


def _revd(arrays: dict):
    """posture_revd.py's body for one file (its rows): per target the
    Rev-D reject mask before the posture-folded table's near cells, and the per-mount rule counts."""
    dev, s, L, per, g = _W["dev"], _W["s"], _W["L"], _W["per"], _W["geometry"]
    nx, ny = _W["nxny"]
    tid, o, cell, mask = arrays["tid"], arrays["o"], arrays["cell"], arrays["mask"]
    lab = torch.tensor(arrays["labels"], device=dev)
    order = np.argsort(tid, kind="stable")
    tid, o, cell, mask, lab = tid[order], o[order], cell[order], mask[order], lab[torch.tensor(order, device=dev)]
    bits = np.unpackbits(mask.view(np.uint8).reshape(-1, 2), axis=1, bitorder="little")[:, :L].astype(bool)
    first = bits.argmax(1)
    li = {n: lab[:, i] for i, n in enumerate(arrays["names"])}
    quat, rest, offset, p_op, q_op = _problem(tid, o, first, cell)
    T = lambda v: torch.tensor(np.concatenate(v).astype(np.float32), device=dev)  # noqa: E731
    ct = torch.tensor(cell, device=dev)
    *_, palm, palm_q = s.centre_palm_targets(T(quat), T(rest), T(offset), ct // (nx * ny), (ct // ny) % nx, ct % ny,
                                             _W["grid"], T(p_op), T(q_op), _W["base"])
    r8 = _quat_matrix(palm_q) @ _W["mount_r"].T
    p8_s2, p8_rd = _flange(palm, r8, _W["mount_t"]), _flange(palm, r8, _W["revd_t"])
    r1 = li["reach_phi_deg"] >= 135.0
    r3 = li["lowest_plane_link_m"] < -0.010
    side = (li["approach_xy"] >= 0.5) & (li["reach_phi_deg"] >= 80.0)
    r2_s2 = (li["wrist_behind_m"] >= 0.020) & side
    behind_rd = li["wrist_behind_m"] + (torch.linalg.vector_norm(p8_rd[:, :2], dim=-1)
                                        - torch.linalg.vector_norm(p8_s2[:, :2], dim=-1))
    r2_rd = (behind_rd >= 0.020) & side
    r4_s2, r4_rd = _facing(p8_s2, r8) > 0.78, _facing(p8_rd, r8) > 0.78
    r5_s2 = li["j7_origin_above_palm_m"] < -0.090
    r5_rd = (p8_rd[:, 2] - r8[:, 2, 2] * g.FR3_FLANGE_OFFSET_M - palm[:, 2]) < -0.090
    rules = {"s2": (r1, r2_s2, r3, r4_s2, r5_s2), "revd": (r1, r2_rd, r3, r4_rd, r5_rd)}
    rules["union"] = tuple(a | b for a, b in zip(rules["s2"], rules["revd"]))
    w = torch.tensor(bits.sum(1), device=dev)
    counts = {"near": int(w.sum())}
    for m, rs in rules.items():
        total = rs[0] | rs[1] | rs[2] | rs[3] | rs[4]
        for rule, r in zip(RULES, rs + (total,)):
            counts[f"{m}_{rule}"] = int(w[r].sum())
    revd_any = (r1 | r2_rd | r3 | r4_rd | r5_rd).cpu().numpy()
    masks = {}
    targets = np.unique(tid).tolist()
    table = _entries(targets)
    for t in targets:
        rows = np.flatnonzero((tid == t) & revd_any)
        if not len(rows):
            continue
        mask_t = np.zeros((len(table[t]["bank_index"]), L, per), dtype=bool)
        oo, ll = np.nonzero(bits[rows])
        mask_t[o[rows][oo], ll, cell[rows][oo]] = True
        masks[t] = mask_t
    return masks, counts


def _file(path: Path) -> dict:
    """Both evaluations of one file (store.write_arrays): the targets that lose cells, their packed reject masks one
    after another, the counts of the reports and, per target, its near cells before and after the posture rule."""
    with np.load(path) as z:
        arrays = {"tid": z["cell_target_id"].astype(np.int64), "o": z["cell_orientation"].astype(np.int64),
                  "cell": z["cell_cell"].astype(np.int64), "mask": z["cell_level_mask"].astype("<u2"),
                  "labels": z["cell_labels"].astype(np.float32), "names": list(z["label_names"]),
                  "pair": {k: z[f"pair_{k}"] for k in ("target_id", "arm_q", "palm_position_base",
                                                       "palm_quaternion_xyzw")}}
    out = {"posture": None, "revd": None, "targets": {}}
    if not len(arrays["tid"]):
        return out
    masks, counts, check = _posture(arrays, path.name)
    revd, revd_counts = _revd(arrays)
    for t, (mask, near) in masks.items():
        out["targets"][t] = {"near": int(near.sum()), "kept": int((near & ~mask).sum())}
        if t in revd:  # only the cells that the table keeps after the posture rule
            revd[t] = revd[t] & near & ~mask
    rejects = {"posture": {t: mask for t, (mask, _) in masks.items()}, "revd": revd}
    for which, found in rejects.items():
        found = {t: np.packbits(mask, axis=-1) for t, mask in found.items() if mask.any()}
        out[which] = {"counts": {"posture": counts, "revd": revd_counts}[which], "targets": list(found),
                      "check": check if which == "posture" else None}
        if found:
            out[f"{which}_mask"] = torch.from_numpy(np.concatenate(list(found.values())))
    return out


def _files(args) -> list[Path]:
    from manipulation.tasks.kestrel.core.targets.target_set import load

    return sorted(args.candidates.glob(f"{load(args.target_set).path.name}_*[0-9].npz"))


def work(args) -> None:
    started, done = time.time(), 0
    _init(args.target_set, str(args.table))
    args.work.mkdir(parents=True, exist_ok=True)
    for path in _files(args):
        result = args.work / f"{path.stem}.arrays"
        if not result.exists() and claim(args.work, path.stem):
            store.write_arrays(_file(path), result)
            done += 1
    print(f"posture: {done} files in {time.time() - started:.0f} s", flush=True)


def collect(args) -> None:
    from manipulation.tasks.kestrel.core.mdp import arm_starts as s

    columns = s.table_columns(args.table)[1]
    ids, first, near = np.asarray(columns["target_ids"]), np.asarray(columns["orientation_first"]), columns["near_mask"]
    files = _files(args)
    counts = {"posture": dict.fromkeys(("near", "r1", "r2", "r3", "r4", "r5", "total", "r1_vertical"), 0),
              "revd": dict.fromkeys(("near", *(f"{m}_{r}" for m in ("s2", "revd", "union") for r in RULES)), 0)}
    masks = {which: np.zeros_like(near) for which in counts}
    before = s.target_sums(s.set_cells_per_row(near), first)
    after = before.copy()  # a target with near cells but no candidate row keeps them (none expected)

    def add(path: Path) -> dict:
        found = store.read_arrays(args.work / f"{path.stem}.arrays")
        for which, mask in masks.items():
            if f"{which}_mask" in found:
                rows, start = found[f"{which}_mask"].numpy(), 0
                for k in np.searchsorted(ids, found[which]["targets"]):
                    count = first[k + 1] - first[k]
                    mask[first[k]:first[k + 1]] = rows[start:start + count]
                    start += count
        if found["targets"]:
            after[np.searchsorted(ids, list(found["targets"]))] = [v["kept"] for v in found["targets"].values()]
        return {which: found[which] for which in masks}

    with ThreadPoolExecutor(16) as pool:
        results = [r for r in pool.map(add, files) if r["posture"] is not None]
    for result in results:
        for which, total in counts.items():
            for key, value in result[which]["counts"].items():
                total[key] += value
    for which, path in (("posture", args.posture_output), ("revd", args.revd_output)):
        store.write_arrays({REJECT_MASK: torch.from_numpy(masks[which])}, path)
    check = [r["posture"]["check"] for r in results if r["posture"]["check"] is not None][:40]
    cells, total = counts["posture"], max(counts["posture"]["near"], 1)
    posture_report = {"set": args.target_set, "files": len(files), "near_cells": cells["near"],
                      **{f"share_{k}": round(cells[k] / total, 4) for k in ("r1", "r2", "r3", "r4", "r5", "total")},
                      "share_r1_with_approach_xy_below_0.3": round(cells["r1_vertical"] / total, 4),
                      "cells": cells, "rows": len(ids), "rows_with_near_before": int((before > 0).sum()),
                      "rows_with_near_after_posture": int((after > 0).sum()),
                      "max_abs_err_vs_fk (facing, low_m)": np.max(check, 0).round(5).tolist() if check else None}
    # What both lists leave: the pairs by their orientations' kind, and the targets whose last near cell goes.
    left = np.concatenate(s.over_rows(
        lambda r: (near[r] & ~masks["posture"][r] & ~masks["revd"][r]).any(-1), len(near)))
    kind = np.asarray(columns["orientation_kind"])
    pairs = [int(left[kind == k].sum()) for k in (0, 1)]
    lost = ids[(after > 0) & (s.target_sums(left.any(-1), first) == 0)]
    cells, total = counts["revd"], max(counts["revd"]["near"], 1)
    revd_report = {"near_cells_generated": cells["near"],
                   "shares": {m: {r: round(cells[f"{m}_{r}"] / total, 4) for r in RULES}
                              for m in ("s2", "revd", "union")},
                   "cells_newly_cleared_in_the_current_table": int(s.set_cells_per_row(masks["revd"]).sum()),
                   "rows_with_near_before": int((after > 0).sum()), "rows_losing_their_last_near_cell": lost.tolist(),
                   "near_pairs_after": {"self_stable": pairs[0], "hand_supported": pairs[1], "all": sum(pairs)}}
    for report, path in ((posture_report, args.report_posture), (revd_report, args.report_revd)):
        if path is not None:
            path.write_text(json.dumps(report, indent=1))
    print(json.dumps({"posture": posture_report, "posture_revd": revd_report}, indent=1), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("work", "collect"):
        command = sub.add_parser(name)
        command.add_argument("target_set")
        for argument in ("table", "candidates", "work"):
            command.add_argument(argument, type=Path)
    command.add_argument("posture_output", type=Path)
    command.add_argument("revd_output", type=Path)
    command.add_argument("--report-posture", type=Path)
    command.add_argument("--report-revd", type=Path)
    args = parser.parse_args()
    {"work": work, "collect": collect}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

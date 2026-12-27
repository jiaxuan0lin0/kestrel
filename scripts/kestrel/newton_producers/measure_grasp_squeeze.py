"""Measure the hand joints of every grasp of a dataset shard under Dexonomy's squeeze, on the Newton hi-fi hand
(user 12-18, D6: re-measure ``hand_qpos_grasp_rad`` of basic on the hand the Newton training uses).

The procedure of the PhysX re-measure (f60ffb86 ``scripts/tabletop_task/targets/measure_grasp_squeeze.py``), on
Newton: one world per grasp, all at once (``--batch`` worlds per model). The floating hand (P1's Newton asset, its PD
actuators = the MIT law with the firmware's total-torque clamp; the palm on the official virtual base's drives, so it
deflects under the squeeze - ``palm_shift_mm``) starts at the pregrasp joints q around the object, which is kinematic
(a kinematic root at palm_home o inv(palm_in_object), MuJoCo mocap); gravity off, 240 Hz. The target holds q for ``--hold-s``, ramps to
q + tau / kp over ``--ramp-s`` (tau = squeeze_joint_torque_nm, the goal clipped to the soft range) and holds
``--squeeze-s``; the joints are then read. The target sent every physics step has each side (AA) joint clamped to the
firmware coupled range at its partner's measured position (``CoupledSoftLimits.clamp_sides``), as before.

Output npz (the selected rows of the shard, in order; ``rows`` gives them): ``hand_qpos_grasp_rad`` (N, 22) measured,
``command_rad`` the last sent target, ``applied_torque_nm`` the actuators' torque of the last step, ``palm_shift_mm``,
``contact_force_n`` (N, L) the net contact force of the object on each hand link of ``contact_links`` (a DP's pad is a
shape of the DP body here), ``pad_contact_force_n`` (N, 5), ``contact_present`` (N, L) a touching contact (separation <= 0
or a force), ``min_separation_m`` the deepest hand-object separation (0 without penetration), ``done``.

    python scripts/kestrel/newton_producers/measure_grasp_squeeze.py --shard .../shard_000.npz \
        --mass-root .../object_library --output OUT.npz [--unit 0/4] [--per-cell 2] [--batch 1000] [--eager]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import producer_scene as ps  # noqa: E402

import newton  # noqa: E402

from manipulation.h22_coupled_limits import CoupledSoftLimits  # noqa: E402
from manipulation.h22_hand import H22_JOINT_NAMES  # noqa: E402
from manipulation.h22_joint_limits import h22_joint_limits_rad  # noqa: E402

SHARD_KEYS = ("object_name", "object_index", "obj_scale", "palm_position_object_m", "palm_quaternion_object_xyzw",
              "hand_qpos_pregrasp_rad", "squeeze_joint_torque_nm", "joint_names")


def select_rows(data: dict, per_cell: int | None, unit: tuple[int, int]) -> np.ndarray:
    """Rows of this work unit: every grasp (or each (object, scale) cell's first ``per_cell``), split into ``n`` units."""
    rows = np.arange(len(data["object_index"]))
    if per_cell is not None:
        cell = cell_ids(data)
        order = np.argsort(cell, kind="stable")
        first = np.r_[0, np.flatnonzero(np.diff(cell[order])) + 1]
        rank = np.empty_like(rows)
        rank[order] = np.arange(len(rows)) - np.repeat(first, np.diff(np.r_[first, len(rows)]))
        rows = rows[rank < per_cell]
    k, n = unit
    return np.array_split(rows, n)[k]


def cell_ids(data: dict) -> np.ndarray:
    """(object, scale) cell of every row."""
    key = np.stack([data["object_index"].astype(np.float64), np.round(data["obj_scale"].astype(np.float64), 4)], 1)
    return np.unique(key, axis=0, return_inverse=True)[1].reshape(-1)


def actuator_dof_array(model, attribute: str) -> np.ndarray:
    """Per-DOF value of a hand PD actuator parameter (``kp``) over the model's DOFs (NaN where no actuator)."""
    out = np.full(model.joint_dof_count, np.nan, np.float64)
    for actuator in model.actuators:
        out[actuator.indices.numpy().reshape(-1)] = getattr(actuator.control, attribute).numpy().reshape(-1)
    return out


def run_batch(rows, data, library, args, contact_links) -> dict:
    """One model of ``len(rows)`` worlds: the template (floating hand + kinematic object with one variant per
    (object, scale) cell of these rows) replicated, each world's variant and object pose written as tensors."""
    t0 = time.time()
    dev = torch.device("cuda:0")
    cells = cell_ids(data)[rows]
    unique, variant_of_row = np.unique(cells, return_inverse=True)
    first_row = rows[np.unique(cells, return_index=True)[1]]
    names = data["object_name"][data["object_index"][first_row]]
    specs = ps.manifest_specs(args.mass_root, list(zip(names.tolist(), data["obj_scale"][first_row].astype(np.float64).tolist())))
    template = ps.new_builder(0.0)
    ps.add_hand(template, floating=True)
    ps.add_object(template, library.variants(specs), kinematic=True)
    model = ps.replicate(template, len(rows), gravity=0.0)
    layout = ps.Layout(template, model, contact_links)
    ps.select_variants(model, layout, torch.as_tensor(variant_of_row, device=dev))
    stepper = ps.Stepper(model, eager=args.eager, kinematic_root_mode="mocap",
                         deterministic=wp.DeterministicMode.RUN_TO_RUN if args.run_to_run else None)
    reader = ps.ContactReader(stepper, layout, len(contact_links))
    built = time.time() - t0

    kp = torch.as_tensor(actuator_dof_array(model, "kp")[layout.hand_qd_local], dtype=torch.float32, device=dev)
    if not torch.isfinite(kp).all():
        raise RuntimeError("A hand joint has no PD actuator.")
    names_t = tuple(H22_JOINT_NAMES)
    soft = torch.tensor(h22_joint_limits_rad(names_t, kind="soft"), dtype=torch.float32, device=dev)
    coupled = CoupledSoftLimits(names_t, soft)
    to_t = lambda key: torch.as_tensor(data[key][rows], dtype=torch.float32, device=dev)  # noqa: E731
    q, tau = to_t("hand_qpos_pregrasp_rad"), to_t("squeeze_joint_torque_nm")
    goal = torch.minimum(torch.maximum(q + tau / kp, soft[:, 0]), soft[:, 1])

    # Object pose = palm_home o inv(palm_in_object), all worlds at once.
    joint_q = wp.to_torch(stepper.state_0.joint_q)
    body_q = wp.to_torch(stepper.state_0.body_q)
    palm = body_q[layout.palm]
    r_home, p_home = ps.quat_matrix(palm[:, 3:7]), palm[:, :3]
    r_po, p_po = ps.quat_matrix(to_t("palm_quaternion_object_xyzw")), to_t("palm_position_object_m")
    r_obj = r_home @ r_po.transpose(-1, -2)
    p_obj = p_home - (r_obj @ p_po.unsqueeze(-1)).squeeze(-1)
    q0 = joint_q.clone()
    q0[layout.hand_q] = q
    q0[layout.object_q] = torch.cat([p_obj, ps.matrix_quat_t(r_obj)], -1)
    stepper.write_joint_state(q0, torch.zeros_like(wp.to_torch(stepper.state_0.joint_qd)))
    palm_t0 = body_q[layout.palm, :3].clone()
    target_q = wp.to_torch(stepper.control.joint_target_q)
    joint_f = wp.to_torch(stepper.control.joint_f)
    target_q[layout.hand_q] = q
    hold, ramp, squeeze = (max(1, round(s / ps.DT)) for s in (args.hold_s, args.ramp_s, args.squeeze_s))
    steps = hold + ramp + squeeze
    sent = q
    torch.cuda.synchronize()
    t1 = time.time()
    for i in range(steps):
        alpha = min(1.0, max(0.0, (i - hold + 1) / ramp))
        target = q + alpha * (goal - q)
        sent = target if args.no_coupled else coupled.clamp_sides(target, joint_q[layout.hand_q])
        target_q[layout.hand_q] = sent
        stepper.step()
    torch.cuda.synchronize()
    sim = time.time() - t1
    contacts = reader.read()
    hand_q = joint_q[layout.hand_q]
    out = {  # one device-to-host transfer per field after the run
        "hand_qpos_grasp_rad": hand_q.cpu().numpy(),
        "command_rad": sent.cpu().numpy(),
        "applied_torque_nm": joint_f[layout.hand_qd].cpu().numpy(),
        "palm_shift_mm": (1000.0 * torch.linalg.vector_norm(body_q[layout.palm, :3] - palm_t0, dim=-1)).cpu().numpy(),
        "contact_force_n": torch.linalg.vector_norm(contacts["link_force"], dim=-1).cpu().numpy(),
        "pad_contact_force_n": torch.linalg.vector_norm(contacts["pad_force"], dim=-1).cpu().numpy(),
        "contact_present": contacts["link_present"].cpu().numpy(),
        "min_separation_m": contacts["min_separation"].cpu().numpy(),
        "object_drift_mm": (1000.0 * torch.linalg.vector_norm(joint_q[layout.object_q][:, :3] - p_obj, dim=-1)).cpu().numpy(),
        "kp": kp.cpu().numpy(),
        "solver_overflow": wp.to_torch(stepper.overflow_seen)[: len(rows)].cpu().numpy(),  # OverflowBits per world
    }
    out["done"] = np.isfinite(out["hand_qpos_grasp_rad"]).all(1)
    print(f"[squeeze] {len(rows)} worlds ({len(unique)} objects): build {built:.1f} s, {steps} steps in {sim:.1f} s = "
          f"{len(rows) * steps / sim:,.0f} world-steps/s, non-finite {int((~out['done']).sum())}, "
          f"solver overflow {int((out['solver_overflow'] != 0).sum())}, "
          f"GPU peak {ps.gpu_peak_mib():.0f} MiB (Warp pool + torch)", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--mass-root", type=Path, required=True, help="basic mass dataset (manifest.json + usd/).")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-cell", type=int, default=None, help="Only each cell's first N grasps (a pilot).")
    parser.add_argument("--unit", default="0/1", help="Work unit k/n of the selected rows.")
    parser.add_argument("--batch", type=int, default=1000, help="Worlds per model.")
    parser.add_argument("--hold-s", type=float, default=0.1)
    parser.add_argument("--ramp-s", type=float, default=0.25)
    parser.add_argument("--squeeze-s", type=float, default=0.5)
    parser.add_argument("--no-coupled", action="store_true", help="Scalar soft clip only (diagnostic).")
    parser.add_argument("--eager", action="store_true", help="No CUDA graph (graph-vs-eager reference).")
    parser.add_argument("--run-to-run", action="store_true",
                        help="Deterministic Newton and MuJoCo Warp kernels (graph-vs-eager checks; slow, under 256 worlds).")
    args = parser.parse_args()
    if args.output.exists():
        print(f"[squeeze] {args.output} exists; skipping", flush=True)
        return
    started = time.time()
    wp.init()
    with np.load(args.shard, allow_pickle=False) as npz:
        data = {key: np.asarray(npz[key]) for key in SHARD_KEYS}
    if [str(n) for n in data["joint_names"]] != list(H22_JOINT_NAMES):
        raise ValueError("The shard's joint order differs from H22_JOINT_NAMES.")
    contact_links = json.loads((args.shard.parent / "meta.json").read_text())["contact_links"]
    k, n = (int(x) for x in args.unit.split("/"))
    rows = select_rows(data, args.per_cell, (k, n))
    library = ps.ObjectLibrary()
    parts = [run_batch(rows[a:a + args.batch], data, library, args, contact_links)
             for a in range(0, len(rows), args.batch)]
    out = {key: np.concatenate([p[key] for p in parts]) for key in parts[0] if key != "kp"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(".partial.npz")
    np.savez_compressed(partial, **out, rows=rows, joint_names=np.asarray(H22_JOINT_NAMES),
                        contact_links=np.asarray(contact_links), kp=parts[0]["kp"], coupled=not args.no_coupled,
                        hold_s=args.hold_s, ramp_s=args.ramp_s, squeeze_s=args.squeeze_s, eager=args.eager, run_to_run=args.run_to_run,
                        physics="manipulation.physics.newton (P1)", pad_ke=ps.ContactMaterialCfg().pad_ke, pad_kd=ps.ContactMaterialCfg().pad_kd, hand_usd=str(ps.HAND_USD))
    partial.replace(args.output)
    print(f"[squeeze] wrote {args.output}: {int(out['done'].sum())}/{len(rows)} grasps in {time.time() - started:.0f} s",
          flush=True)


if __name__ == "__main__":
    main()

"""Rest-pose validation of the basic entries on Newton, every entry, seed and release batched in one model.

The lenient rest rule (core/targets/rest_rule.py) with the entries and rule parameters of an earlier rest table, the
PhysX one (``rest_poses.npz``: ``train_scale``, ``rule``), on the production table size (top at z = 0) with P1's contact materials
and pair friction (object-table 0.35), at 240 Hz, objects at their authored basic mass properties, with
deterministic (run-to-run) kernels: a rerun reproduces the modes. One model holds
``SLOTS`` (26) worlds per (object, scale) entry; each world selects its entry's object variant. The phases reuse the
worlds:

1. settle: world (entry, seed k, release r) releases seed k (``rest_quat_xyzw``, ``rest_height`` x scale) from the
   discovery drop (r = 0) or exactly at its height (r = 1), at rest; watched at 60 Hz until its last two 0.5 s windows
   agree (``rest_rule.window_motion`` / ``stopped``, decisions from ``settle_s`` to ``max_s``); support, launch, sink
   and floating flags as the PhysX tool;
2. modes (host, batched over entries): ``rest_modes.assign_modes`` / ``mode_table``; a mode's stored pose is its
   defining settled sample, recentred in XY;
3. re-placement of the Newton modes: world (entry, column c) places mode column c exactly where it is stored and
   watches it; ``rest_rule.admitted`` gives ``mode_usable``;
4. re-placement of the PhysX table's present modes (world (entry, mode ID)): which of the stored starts the training
   uses stay admitted on Newton.

After each watching phase the run stops if any world lost contacts or constraint rows to a full buffer: a resting
object can fill far more rows than a grasp, so this step sets its own number of them (``--constraint-rows``).

Host syncs: one per stop decision (the early stop when every world has stopped, at most 5 per watch) and one
transfer per phase of its results.

    python scripts/kestrel/newton_producers/validate_rest_poses.py \
        --rest-table .../object_library/rest_poses.npz --mass-root .../object_library \
        --seeds .../shard_000.npz --output OUT.npz [--geometry .../geometry]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import producer_scene as ps  # noqa: E402
import rest_modes  # noqa: E402

from manipulation.object_names import object_key  # noqa: E402
from manipulation.tasks.kestrel.core.targets.rest_rule import (  # noqa: E402
    admitted, rotation_angle, stopped, up_axes, window_motion)

CONTROL_HZ = 60
SLOTS = 26  # 13 seed slots x 2 releases; also the widest mode table
GRAVITY = -9.81
TOPPLE_RAD = math.radians(10.0)
REPLACE_KEYS = ("stopped", "supported", "anomaly", "sink", "bottom_gap_m", "table_separation_m", "excursion_m",
                "excursion_rad", "early_m", "early_rad", "final_shift_m", "final_turn_rad", "stopped_at_s")
SETTLE_KEYS = ("stopped", "stopped_at_s", "supported", "anomaly", "launch", "sink", "floating", "bottom_gap_m",
               "table_separation_m", "rise_m", "turn_rad")


class RestScene:
    """E entries x SLOTS worlds on the table, the object of each world its entry's variant."""

    def __init__(self, specs: list[ps.ObjectSpec], table_size: tuple[float, float], rule: dict, device: str,
                 constraint_rows: int):
        t0 = time.time()
        self.E, self.device, self.rule = len(specs), device, rule
        self.W = self.E * SLOTS
        template = ps.new_builder(GRAVITY)
        ps.add_table(template, top_z=0.0, size=table_size)
        library = ps.ObjectLibrary()
        ps.add_object(template, library.variants(specs), kinematic=False)
        self.model = ps.replicate(template, self.W, GRAVITY, device)
        self.layout = ps.Layout(template, self.model)
        self.variant = torch.arange(self.E, device=device).repeat_interleave(SLOTS)
        ps.select_variants(self.model, self.layout, self.variant)
        self.stepper = ps.Stepper(self.model, njmax=constraint_rows, contact_forces=False,
                                  deterministic=wp.DeterministicMode.RUN_TO_RUN)
        self.separation = ps.PairSeparation(self.stepper, self.layout.shape_object, self.layout.shape_table)
        self.points_np = library.hull_points(specs, "cpu").numpy().astype(np.float64)  # (E, P, 3) collider vertices
        self.points = torch.as_tensor(self.points_np, dtype=torch.float32, device=device)[self.variant]
        self.half = torch.tensor([0.5 * table_size[0], 0.5 * table_size[1]], device=device)
        self.joint_q = wp.to_torch(self.stepper.state_0.joint_q)
        self.joint_qd = wp.to_torch(self.stepper.state_0.joint_qd)
        self.build_s = time.time() - t0
        self.world_steps, self.sim_s = 0, 0.0
        self.overflow = {}

    def check_overflow(self, phase: str) -> None:
        """Keep the phase's overflow bits per world, clear the counter, and stop when a buffer was too small."""
        bits = self.stepper.overflow_seen.numpy().copy()
        self.stepper.overflow_seen.zero_()
        self.overflow[f"{phase}_overflow_bits"] = bits
        bad = int(((bits & ps.UNTRUSTED_OVERFLOW) != 0).sum())
        if bad:
            raise RuntimeError(f"{phase}: {bad} of {self.W} worlds lost contacts or constraint rows or were not finite; "
                               "raise --constraint-rows.")

    def lowest_point(self, position: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
        rotated = torch.einsum("wij,wpj->wpi", ps.quat_matrix(quat), self.points)
        return position[:, 2] + rotated[..., 2].amin(1)

    def watch(self, position: torch.Tensor, quat: torch.Tensor, active: torch.Tensor,
              reference: tuple[torch.Tensor, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
        """validate_dataset_rest_poses.py's ``run`` for every world: release at rest, watch until each active world
        stops or ``max_s``."""
        rule, dev, W = self.rule, self.device, self.W
        ticks = round(1.0 / (CONTROL_HZ * ps.DT))
        window = round(rule["window_s"] * CONTROL_HZ)
        first, last = round(rule["settle_s"] * CONTROL_HZ), round(rule["max_s"] * CONTROL_HZ)
        decisions = set(range(first, last + 1, window))
        q0 = self.joint_q.clone()
        q0[self.layout.object_q] = torch.cat([position, quat], -1)
        self.stepper.write_joint_state(q0, torch.zeros_like(self.joint_qd))
        history_p = torch.zeros(W, last, 3, device=dev)
        history_q = torch.zeros(W, last, 4, device=dev)
        done = ~active
        stopped_at = torch.full((W,), math.nan, device=dev)
        final = torch.full((W, 7), math.nan, device=dev)
        rise, excursion_m, excursion_rad, early_m, early_rad = (torch.zeros(W, device=dev) for _ in range(5))
        t0 = time.time()
        for sample in range(last):
            self.stepper.step(ticks)
            pose = self.joint_q[self.layout.object_q]
            p = pose[:, :3]
            q = pose[:, 3:] * torch.where(pose[:, 6:7] < 0.0, -1.0, 1.0)
            history_p[:, sample], history_q[:, sample] = p, q
            live = ~done
            rise = torch.where(live, torch.maximum(rise, p[:, 2] - position[:, 2]), rise)
            if reference is not None:
                shift = torch.linalg.vector_norm(p - reference[0], dim=-1)
                turn = rotation_angle(q, reference[1])
                excursion_m = torch.where(live, torch.maximum(excursion_m, shift), excursion_m)
                excursion_rad = torch.where(live, torch.maximum(excursion_rad, turn), excursion_rad)
                if sample < window:
                    early_m, early_rad = torch.maximum(early_m, shift), torch.maximum(early_rad, turn)
            if sample + 1 in decisions:
                motion = window_motion(history_p[:, sample + 1 - 2 * window:sample + 1],
                                       history_q[:, sample + 1 - 2 * window:sample + 1], window)
                now = ~done & stopped(motion, rule["stop"])
                stopped_at = torch.where(now, (sample + 1) / CONTROL_HZ, stopped_at)
                final = torch.where(now[:, None], torch.cat((p, q), -1), final)
                done |= now
                if bool(done.all()):  # host sync: at a stop decision only
                    break
        wp.synchronize_device(self.model.device)
        self.sim_s += time.time() - t0
        self.world_steps += W * ticks * (sample + 1)
        never = active & torch.isnan(stopped_at)
        final = torch.where(never[:, None], torch.cat((history_p[:, sample], history_q[:, sample]), -1), final)
        separation = self.separation.read()
        gap = self.lowest_point(final[:, :3], final[:, 3:])
        tilt = rotation_angle(final[:, 3:], quat)
        over_table = (final[:, :2].abs() <= self.half).all(-1)
        supported = over_table & (gap <= rule["support_gap_m"]) & torch.isfinite(separation)
        launch = (rise > rule["launch_m"]) & (tilt <= TOPPLE_RAD)
        sink = over_table & (gap < -rule["sink_m"])
        floating = over_table & ~never & ((gap > rule["support_gap_m"]) | ~torch.isfinite(separation))
        return {"stopped": active & ~never, "stopped_at_s": stopped_at, "final": final, "supported": supported,
                "anomaly": active & (launch | sink | floating), "launch": active & launch, "sink": active & sink,
                "floating": active & floating, "bottom_gap_m": gap, "table_separation_m": separation, "rise_m": rise,
                "turn_rad": tilt, "excursion_m": excursion_m, "excursion_rad": excursion_rad, "early_m": early_m,
                "early_rad": early_rad}

    def replace(self, pose: np.ndarray, active: np.ndarray) -> dict[str, np.ndarray]:
        """Place stored poses (E, SLOTS, 7) exactly where they are stored and watch them; (E, SLOTS) host results."""
        dev = self.device
        pose_t = torch.as_tensor(np.nan_to_num(pose, nan=0.0).reshape(-1, 7), dtype=torch.float32, device=dev)
        active_t = torch.as_tensor(active.reshape(-1), device=dev)
        pose_t[~active_t, 2], pose_t[~active_t, 3:] = 0.5, torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev)
        result = self.watch(pose_t[:, :3], pose_t[:, 3:], active_t, reference=(pose_t[:, :3], pose_t[:, 3:]))
        result["final_shift_m"] = torch.linalg.vector_norm(result["final"][:, :3] - pose_t[:, :3], dim=-1)
        result["final_turn_rad"] = rotation_angle(result["final"][:, 3:], pose_t[:, 3:])
        host = {key: result[key].float().cpu().numpy().reshape(self.E, SLOTS) for key in REPLACE_KEYS}
        host = {key: np.where(active, value, np.nan) for key, value in host.items()}
        host["usable"] = admitted(host, self.rule["task_tolerance_m"], self.rule["task_tolerance_rad"]) & active
        return host


def support_heights(names, quats: np.ndarray, heights: np.ndarray, geometry: Path) -> np.ndarray:
    """The seeds' heights at unit scale, computed again from the objects' collision pieces (``<object>.npz``
    ``piece_points``): needed when the pieces changed after the seeds were made."""
    out = heights.copy()
    for i, name in enumerate(names):
        with np.load(geometry / f"{name}.npz") as arrays:
            points = arrays["piece_points"].astype(np.float64)
        valid = np.isfinite(heights[i])
        out[i, valid] = -(Rotation.from_quat(quats[i, valid]).as_matrix()[:, 2, :] @ points.T).min(axis=1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rest-table", type=Path, required=True, help="The PhysX rest table (rest_poses.npz).")
    parser.add_argument("--mass-root", type=Path, required=True, help="basic mass dataset (manifest.json + usd/).")
    parser.add_argument("--seeds", type=Path, required=True, help="A shard with object_name / rest_quat_xyzw / rest_height.")
    parser.add_argument("--geometry", type=Path, help="Compute rest_height again from these collision pieces "
                        "(<object>.npz of the asset build).")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--constraint-rows", type=int, default=3072, help="Constraint rows per world (njmax).")
    parser.add_argument("--entries", type=int, default=None, help="Only the first N entries (a pilot).")
    parser.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("I", "N"),
                        help="Every N-th entry from the I-th: a card holds some 250; write_rest_table.py joins the parts.")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    started = time.time()
    wp.init()
    table = dict(np.load(args.rest_table))
    rule = json.loads(str(table["rule"]))
    n_idx, s_idx = np.nonzero(table["train_scale"])
    if args.entries is not None:
        n_idx, s_idx = n_idx[:args.entries], s_idx[:args.entries]
    n_idx, s_idx = n_idx[args.part[0]::args.part[1]], s_idx[args.part[0]::args.part[1]]
    names = table["object_name"][n_idx]
    scales = table["scales"][s_idx]
    with np.load(args.seeds, allow_pickle=False) as shard:
        seed_names = shard["object_name"].tolist()
        rows = np.asarray([seed_names.index(n) for n in names.tolist()])  # name lookup (setup)
        rest_q, rest_h = shard["rest_quat_xyzw"][rows], shard["rest_height"][rows]
    if args.geometry is not None:
        rest_h = support_heights(names.tolist(), rest_q, rest_h, args.geometry)
    rest_q, rest_h = rest_q.astype(np.float64), rest_h.astype(np.float64)
    E, K, R = len(names), rest_q.shape[1], 2
    valid = ~np.isnan(rest_h)
    rest_q[valid] /= np.linalg.norm(rest_q[valid], axis=-1, keepdims=True)
    specs = ps.manifest_specs(args.mass_root, list(zip(names.tolist(), scales.tolist())))
    scene = RestScene(specs, tuple(rule["table_size_m"][:2]), rule, args.device, args.constraint_rows)
    print(f"[rest] {E} entries x {SLOTS} worlds = {scene.W}: build {scene.build_s:.1f} s", flush=True)
    dev = args.device

    # 1. settle: world (e, k, r), k = seed slot, r = release.
    releases = np.asarray([rule["clearance_m"], 0.0])
    q_seed = np.where(valid[..., None], rest_q, [0.0, 0.0, 0.0, 1.0])
    z = scales[:, None, None] * np.nan_to_num(rest_h)[..., None] + releases
    active = np.repeat(valid[..., None], R, -1)
    position = np.zeros((E, K, R, 3))
    position[..., 2] = np.where(active, z, 0.5)
    to_t = lambda a: torch.as_tensor(a.reshape(-1, a.shape[-1]), dtype=torch.float32, device=dev)  # noqa: E731
    result = scene.watch(to_t(position), to_t(np.repeat(q_seed[:, :, None], R, 2)),
                         torch.as_tensor(active.reshape(-1), device=dev))
    scene.check_overflow("discovery")
    settle = {key: result[key].float().cpu().numpy().reshape(E, K, R) for key in SETTLE_KEYS}
    settle["final"] = result["final"].cpu().numpy().reshape(E, K, R, 7)
    print(f"[rest] settle: {int(active.sum())} releases, stopped {int((settle['stopped'] > 0.5).sum())}, supported "
          f"{int(((settle['stopped'] > 0.5) & (settle['supported'] > 0.5)).sum())}, anomalies "
          f"{int((settle['anomaly'] > 0.5).sum())}", flush=True)

    # 2. modes (batched over entries).
    ok = (settle["stopped"] > 0.5) & (settle["supported"] > 0.5) & (settle["anomaly"] < 0.5)
    ids = rest_modes.assign_modes(up_axes(q_seed), valid, np.nan_to_num(up_axes(settle["final"][..., 3:7])), ok,
                                  math.radians(rule["mode_tolerance_deg"]))
    mode_id, mode_source = rest_modes.mode_table(ids)
    present = mode_id >= 0
    e_idx = np.arange(E)[:, None]
    stored = np.where(present[..., None], settle["final"][e_idx, np.maximum(mode_source[..., 0], 0),
                                                          np.maximum(mode_source[..., 1], 0)], np.nan).astype(np.float64)
    stored[..., :2] = np.where(present[..., None], 0.0, np.nan)
    stored[..., 3:] /= np.linalg.norm(stored[..., 3:], axis=-1, keepdims=True)
    geometry = np.where(present[..., None], rest_modes.pose_geometry(scene.points_np, np.nan_to_num(stored[..., 3:])),
                        np.nan)

    # 3. re-place the Newton modes; 4. re-place the PhysX table's present modes.
    width = mode_id.shape[1]
    pad = lambda a, fill: np.concatenate([a, np.full((E, SLOTS - a.shape[1]) + a.shape[2:], fill)], 1)  # noqa: E731
    newton = scene.replace(pad(stored, np.nan), pad(present, False))
    scene.check_overflow("replacement")
    physx_present = table["present"][n_idx, s_idx]
    physx_usable = table["usable"][n_idx, s_idx]
    physx_pose = np.concatenate([np.zeros(physx_present.shape + (2,)), table["start_height_m"][n_idx, s_idx][..., None],
                                 table["start_quat_xyzw"][n_idx, s_idx]], -1)
    physx = scene.replace(pad(physx_pose, np.nan), pad(physx_present, False))
    scene.check_overflow("archive_comparison")
    newton = {key: value[:, :width] for key, value in newton.items()}
    physx = {key: value[:, :physx_present.shape[1]] for key, value in physx.items()}

    # Mode-ID sets: Newton-usable vs the PhysX table's usable modes (IDs are seed slots, then new modes).
    top = max(physx_usable.shape[1], int(mode_id.max()) + 1)
    newton_set = np.zeros((E, top), bool)
    e_rows, columns = np.nonzero(newton["usable"] & present)
    newton_set[e_rows, mode_id[e_rows, columns]] = True
    physx_set = np.zeros((E, top), bool)
    physx_set[:, :physx_usable.shape[1]] = physx_usable
    labels = np.asarray([object_key(name, scale) for name, scale in zip(names.tolist(), scales.tolist())])
    lost = np.nonzero(physx_usable & ~physx["usable"])
    summary = {
        "entries": E, "seeds": int(valid.sum()), "physics": "Newton (MuJoCo Warp), manipulation.physics.newton (P1)",
        "newton_modes": int(present.sum()), "newton_usable_modes": int(newton["usable"].sum()),
        "entries_with_newton_usable_mode": int(newton["usable"].any(1).sum()),
        "settle_anomalies": int((settle["anomaly"] > 0.5).sum()),
        "physx_table_present_modes": int(physx_present.sum()), "physx_table_usable_modes": int(physx_usable.sum()),
        "physx_usable_modes_admitted_on_newton": int((physx_usable & physx["usable"]).sum()),
        "physx_usable_modes_rejected_on_newton": [f"{labels[e]} mode {m}" for e, m in zip(*lost)],
        "entries_without_admitted_physx_mode": labels[~(physx_usable & physx["usable"]).any(1)].tolist(),
        "usable_mode_ids_both": int((newton_set & physx_set).sum()),
        "usable_mode_ids_physx_only": int((physx_set & ~newton_set).sum()),
        "usable_mode_ids_newton_only": int((newton_set & ~physx_set).sum()),
        "entries_with_same_usable_mode_ids": int((newton_set == physx_set).all(1).sum()),
        "build_s": round(scene.build_s, 1), "world_steps": scene.world_steps, "sim_s": round(scene.sim_s, 1),
        "world_steps_per_s": round(scene.world_steps / scene.sim_s), "gpu_peak_mib": round(ps.gpu_peak_mib(dev)),
        "wall_s": round(time.time() - started, 1)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out = {"object_name": names, "scale": scales, "seed_valid": valid, "seed_quat_xyzw": rest_q, "seed_height": rest_h,
           "releases_m": releases, "replacements_m": np.asarray([0.0]), "mode_of_release": ids, "mode_id": mode_id,
           "mode_source": mode_source, "mode_quat_xyzw": stored[..., 3:], "mode_height_m": stored[..., 2],
           "mode_bottom_m": geometry[..., 0], "mode_top_m": geometry[..., 1], "mode_footprint_radius_m": geometry[..., 2],
           "mode_usable": newton["usable"], "rule": np.asarray(json.dumps(rule)),
           **{f"settle_{key}": value for key, value in settle.items()},
           **{f"replace_{key}": value[..., None] for key, value in newton.items() if key != "usable"},
           "physx_present": physx_present, "physx_usable": physx_usable, "physx_usable_on_newton": physx["usable"],
           **{f"physx_replace_{key}": value for key, value in physx.items() if key != "usable"}, **scene.overflow}
    partial = args.output.with_suffix(".partial.npz")
    np.savez_compressed(partial, **out)
    partial.replace(args.output)
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, list)}, indent=1), flush=True)


if __name__ == "__main__":
    main()

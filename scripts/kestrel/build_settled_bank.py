"""Settled-pose bank on Newton: random drops on the table and reset-pose verification, every object and lane batched.

The derive tool of ``derived_input/settled_pose_bank`` (``derive_backend.TOOL_PATHS``), kit-less: one Newton model
holds ``lanes`` worlds per requested object (``num_envs // objects``), each with the 0.9 x 1.2 m table (static, top at
z = 0) and the object body, whose variant (convex collider pieces and authored mass properties) the world selects.
The contact materials and pair friction (object-table 0.35) and solver settings apply; the physics step is one CUDA
graph, with deterministic (run-to-run) Newton and MuJoCo Warp kernels: a rerun reproduces the bank. Per round, every lane:

1. drops a uniformly random orientation from ``drop_height_m`` + ``spawn_clearance_m`` above its hull's lowest point
   (the target's geometry hull) and settles for ``settle_s``; the settled orientation is the candidate;
2. is re-placed at the table centre at the consumer's reset height (lowest hull point + the object's
   ``spawn_clearance_m``) at rest, and verified for ``verify_s``: peak speed and spin, shift and rotation from the
   reset pose, final bottom gap and margin to the table edges;
3. is judged by ``derive_settled.accepted_measurement``'s limits (vectorized here) and recorded in lane order while
   its object still needs poses (``minimum_accepted``) and has attempts left (``max_attempts_per_object``).

Rounds repeat until every object is done. Host syncs: one per round (the per-object counts: the loop's stop test and
progress line) and one transfer of all rounds' measurements at the end.

    python scripts/kestrel/build_settled_bank.py --derive-request REQUEST.json --derive-result RESULT.json \
        [--device cuda:0]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

SOURCE = OVERLAY = Path(__file__).resolve().parents[2]
for path in (SOURCE, SOURCE / "scripts/kestrel/newton_producers"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

import producer_scene as ps  # noqa: E402

GRAVITY = -9.81
TABLE_HALF_XY = (0.45, 0.6)
CONSTRAINT_ROWS = 3072  # per world (njmax); objects of many pieces overflow the solver's default
METRICS = ("max_speed_m_s", "max_spin_rad_s", "verify_shift_m", "verify_rotation_rad", "bottom_gap_m", "table_margin_m")


def hull_extents(points: torch.Tensor, quat_xyzw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Lowest and highest rotated hull point per world: (W, 3) each, from (W, P, 3) points in the object frame."""
    rotated = torch.einsum("wij,wpj->wpi", ps.quat_matrix(quat_xyzw), points)
    return rotated.amin(1), rotated.amax(1)


def accepted(quat: torch.Tensor, metrics: torch.Tensor, controls: dict) -> torch.Tensor:
    """``derive_settled.accepted_measurement`` for all lanes at once (metrics in ``METRICS`` order)."""
    speed, spin, shift, rotation, gap, margin = metrics.unbind(-1)
    unit = (torch.linalg.vector_norm(quat.double(), dim=-1) - 1.0).abs() <= 1e-3
    finite = torch.isfinite(quat).all(-1) & torch.isfinite(metrics).all(-1)
    return (unit & finite
            & (speed >= 0) & (speed <= controls["max_speed_m_s"])
            & (spin >= 0) & (spin <= controls["max_spin_rad_s"])
            & (shift >= 0) & (shift <= controls["max_verify_shift_m"])
            & (rotation >= 0) & (rotation <= controls["max_verify_rotation_rad"])
            & (gap >= -controls["max_penetration_m"]) & (gap <= controls["max_bottom_gap_m"])
            & (margin >= 0))


def settle_bank(specs: list[ps.ObjectSpec], hulls: torch.Tensor, clearance: torch.Tensor, controls: dict, lanes: int,
                device: str = "cuda:0") -> dict:
    """Drop, settle and verify every object's lanes in rounds until each has ``minimum_accepted`` poses or used its
    attempts. Returns per round (stacked, host arrays): settled quaternions (R, V, L, 4), metrics (R, V, L, 6),
    accepted / recorded (R, V, L) and attempt indices (R, V, L), plus timing."""
    V, L = len(specs), lanes
    W = V * L
    dt = ps.DT
    t0 = time.time()
    template = ps.new_builder(GRAVITY)
    ps.add_table(template, top_z=0.0)
    ps.add_object(template, ps.ObjectLibrary().variants(specs), kinematic=False)
    model = ps.replicate(template, W, GRAVITY, device)
    layout = ps.Layout(template, model)
    variant = torch.arange(V, device=device).repeat_interleave(L)
    ps.select_variants(model, layout, variant)
    stepper = ps.Stepper(model, njmax=CONSTRAINT_ROWS, contact_forces=False, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    built = time.time() - t0

    points = hulls[variant]  # (W, P, 3)
    lane_clearance = clearance[variant]
    joint_q = wp.to_torch(stepper.state_0.joint_q)
    joint_qd = wp.to_torch(stepper.state_0.joint_qd)
    body_qd = wp.to_torch(stepper.state_0.body_qd)
    half = torch.tensor(TABLE_HALF_XY, device=device)
    rank = torch.arange(L, device=device).expand(V, L)
    attempts = torch.zeros(V, dtype=torch.int64, device=device)
    n_accepted = torch.zeros(V, dtype=torch.int64, device=device)
    rng = torch.Generator(device="cpu").manual_seed(int(controls["seed"]))
    settle_steps = max(1, round(controls["settle_s"] / dt))
    verify_steps = max(1, round(controls["verify_s"] / dt))

    def place(position: torch.Tensor, quat: torch.Tensor) -> None:
        q = joint_q.clone()
        q[layout.object_q] = torch.cat([position, quat], -1)
        stepper.write_joint_state(q, torch.zeros_like(joint_qd))

    rounds = []
    sim = 0.0
    while True:
        quat = torch.randn(W, 4, generator=rng)
        quat = (quat / torch.linalg.vector_norm(quat, dim=-1, keepdim=True)).to(device)
        low, _ = hull_extents(points, quat)
        drop = -low[:, 2] + controls["drop_height_m"] + controls["spawn_clearance_m"]
        place(torch.stack([torch.zeros_like(drop), torch.zeros_like(drop), drop], -1), quat)
        t1 = time.time()
        stepper.step(settle_steps)
        settled = joint_q[layout.object_q].clone()
        quat = settled[:, 3:]
        low, _ = hull_extents(points, quat)
        reset = torch.stack([torch.zeros_like(low[:, 2]), torch.zeros_like(low[:, 2]), -low[:, 2] + lane_clearance], -1)
        place(reset, quat)
        peak = torch.zeros(4, W, device=device)  # speed, spin, shift, rotation
        for _ in range(verify_steps):
            stepper.step()
            pose = joint_q[layout.object_q]
            velocity = body_qd[layout.object]
            angle = 2 * torch.acos(torch.abs((pose[:, 3:] * quat).sum(-1)).clamp(0, 1))
            now = torch.stack([torch.linalg.vector_norm(velocity[:, :3], dim=-1),
                               torch.linalg.vector_norm(velocity[:, 3:], dim=-1),
                               torch.linalg.vector_norm(pose[:, :3] - reset, dim=-1), angle])
            torch.maximum(peak, now, out=peak)
        final = joint_q[layout.object_q].clone()
        low, high = hull_extents(points, final[:, 3:])
        gap = final[:, 2] + low[:, 2]
        delta = final[:, :2]
        margin = torch.minimum(half - delta - high[:, :2], half + delta + low[:, :2]).amin(-1)
        metrics = torch.cat([peak.T, gap[:, None], margin[:, None]], -1)
        ok = accepted(quat, metrics, controls).view(V, L)
        # Lane order within an object: a lane is recorded while its object has attempts left and needs poses; both
        # tests are monotone along the lanes, so the earlier lanes' accepted count is the recorded ones'.
        before = torch.cumsum(ok, 1) - ok.long()
        recorded = (rank < (controls["max_attempts_per_object"] - attempts)[:, None]) & (
            (n_accepted[:, None] + before) < controls["minimum_accepted"])
        attempt = attempts[:, None] + rank
        attempts += recorded.sum(1)
        n_accepted += (ok & recorded).sum(1)
        sim += time.time() - t1
        rounds.append((quat.view(V, L, 4), metrics.view(V, L, 6), ok, recorded, attempt))
        counts = torch.stack([n_accepted, attempts]).cpu().numpy()  # host sync: once per round (stop test, progress)
        done = (counts[0] >= controls["minimum_accepted"]) | (counts[1] >= controls["max_attempts_per_object"])
        print(f"[settled] round {len(rounds)}: objects done {int(done.sum())}/{V}, accepted min {int(counts[0].min())} "
              f"median {int(np.median(counts[0]))}, attempts max {int(counts[1].max())}, "
              f"{W * (settle_steps + verify_steps) / max(sim / len(rounds), 1e-9):,.0f} world-steps/s", flush=True)
        if done.all():
            break
    seen = stepper.overflow_seen.numpy()
    if untrusted := int(((seen & ps.UNTRUSTED_OVERFLOW) != 0).sum()):
        raise RuntimeError(f"A contact or constraint buffer was too small in {untrusted} worlds.")
    print(f"[settled] worlds that reached a solver iteration limit: {int((seen != 0).sum())}/{W}", flush=True)
    host = [torch.stack(column).cpu().numpy() for column in zip(*rounds)]  # one transfer of every round
    return {"quaternion_xyzw": host[0], "metrics": host[1], "accepted": host[2], "recorded": host[3],
            "attempt": host[4], "worlds": W, "build_s": built, "sim_s": sim,
            "world_steps": W * (settle_steps + verify_steps) * len(rounds), "gpu_peak_mib": ps.gpu_peak_mib(device)}


def member_results(jobs, bank: dict, controls: dict, digest: str, minimum: int) -> dict:
    """The derive protocol's per-member JSON results: recorded attempts in attempt order (serialization only)."""
    quat, metrics = bank["quaternion_xyzw"].astype(np.float64), bank["metrics"].astype(np.float64)
    recorded, ok, attempt = bank["recorded"], bank["accepted"], bank["attempt"]
    out = {}
    for v, job in enumerate(jobs):  # serialization of the per-member JSON documents the protocol requires
        r, lane = np.nonzero(recorded[:, v])
        order = np.argsort(attempt[r, v, lane], kind="stable")
        r, lane = r[order], lane[order]
        q, m, a = quat[r, v, lane], metrics[r, v, lane], ok[r, v, lane]
        rows = [{"attempt": int(n), "quaternion_xyzw": qi.tolist(), **dict(zip(METRICS, mi.tolist())), "accepted": bool(ai)}
                for n, qi, mi, ai in zip(attempt[r, v, lane], q, m, a)]
        out[job.member] = {"controls_digest": digest, "quaternion_xyzw": q[a].tolist(), "measurements": rows,
                           "evidence": {"backend": "newton_mjwarp_random_drop_and_reset_verify",
                                        "attempted": len(rows), "accepted": int(a.sum()), "failed": int((~a).sum()),
                                        "physics_dt_s": ps.DT, "num_envs": bank["worlds"], "consumer_minimum": minimum,
                                        "physics": "manipulation.physics.newton: point contacts, pair friction"}}
    return out


def main():
    from manipulation.tasks.kestrel.core.artifacts import content_digest
    from manipulation.tasks.kestrel.core.mdp.settled_poses import SETTLED_POSE_BANK_MIN_POSES
    from manipulation.tasks.kestrel.core.targets.derive_backend import read_request, write_results
    from manipulation.tasks.kestrel.core.targets.derive_settled import validate_sampling_controls

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--derive-request", type=Path, required=True)
    parser.add_argument("--derive-result", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--headless", action="store_true", help="Passed by the derive backend; this tool has no viewer.")
    args = parser.parse_args()
    request, target, jobs = read_request(args.derive_request, source_root=SOURCE, overlay_root=OVERLAY,
                                         kind="derived_input/settled_pose_bank")
    controls = validate_sampling_controls(jobs[0].parameters)
    if controls["consumer_minimum_poses"] != SETTLED_POSE_BANK_MIN_POSES:
        raise ValueError("Settled request differs from the current consumer minimum")
    if abs(controls["physics_dt_s"] - ps.DT) > 1e-12:
        raise ValueError("Settled physics step differs from the Newton physics step")
    wp.init()
    slot = {obj["object_key"]: i for i, obj in enumerate(target.metadata["objects"])}
    objects = [target.object(slot[job.member]) for job in jobs]
    hulls = []
    for obj in objects:
        with np.load(obj.geometry_path, allow_pickle=False) as geometry:
            hulls.append(np.asarray(geometry["hull_points_m"], np.float32))
    width = max(len(h) for h in hulls)
    hulls = torch.as_tensor(np.stack([np.concatenate([h, np.repeat(h[:1], width - len(h), 0)]) for h in hulls]),
                            device=args.device)
    clearance = torch.tensor([obj.spawn_clearance_m for obj in objects], dtype=torch.float32, device=args.device)
    lanes = max(1, request["num_envs"] // len(jobs))
    bank = settle_bank(ps.target_specs(objects), hulls, clearance, controls, lanes, args.device)
    accepted_count = bank["accepted"] & bank["recorded"]
    print(f"[settled] {len(jobs)} objects x {lanes} lanes = {bank['worlds']} worlds: build {bank['build_s']:.1f} s, "
          f"{bank['world_steps']:,} world-steps in {bank['sim_s']:.1f} s = {bank['world_steps'] / bank['sim_s']:,.0f} "
          f"world-steps/s, GPU peak {bank['gpu_peak_mib']:.0f} MiB; accepted {int(accepted_count.sum())} of "
          f"{int(bank['recorded'].sum())} recorded", flush=True)
    write_results(args.derive_result, request, jobs,
                  member_results(jobs, bank, controls, content_digest(controls), SETTLED_POSE_BANK_MIN_POSES))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

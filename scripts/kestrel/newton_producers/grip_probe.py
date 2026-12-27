"""How hard do suspended near starts grip? A measuring tool for the ladder's force question (P3-B, 12-18).

    python grip_probe.py --target-set SET --units QUEUE/units --output-dir OUT [--worlds 2048] [--dataset DIR]

Runs the near-start filter's own holds (near_start_filter.run_unit: the same reset, ladder, points and judge) for
the suspended candidates (lift > 0) of every unit file, with a scene that also records per physics tick and world
(GRIP_CHANNELS), on the training's contact rows (contact_sensing: the hand's hard bodies, the fingertip pads apart
from their distal shells): the hand-object normal force (the sum over contacts of |f_n|, in total and per finger
group), the largest per-row force magnitude (the training safety's object column), the force-weighted pair friction
coefficient of the hand-object contacts (the solver's own per-contact mu, randomization factors included), the
tangential force, each contact's cone use |f_t| / (mu |f_n|), the object-table force and the hand's vertical force on
the object; and at the first tick the deepest hand-object penetration of the spawn (MuJoCo Warp's contact distance).

Writes OUT/<unit>/grip.npz: the filter's judge output (rung_reject, stable, ...), the hold order (job_*), per hold the
window and transient summaries (GRIP_SUMMARY, computed from one host transfer per batch) and the per-control-step
maxima of the total and per-body hand-object force.
"""

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
GROUPS = FINGERS + ("palm",)
GRIP_CHANNELS = ("normal_sum", "body_max") + tuple(f"normal_{g}" for g in GROUPS) + (
    "normal_mu_sum", "tangential_sum", "cone_use_max", "normal_cone_use_sum", "object_table", "hand_fz_on_object")
_C = {name: k for k, name in enumerate(GRIP_CHANNELS)}
CONE_MIN_NORMAL_N = 0.2  # rows below this normal force are left out of the cone use maximum
EARLY_TICKS = 24  # the spawn transient window: the first 0.1 s (= the end window's length)
INSTANT_N, SUSTAINED_N = 45.0, 25.0  # force_rule_1126's per-body limits (read from near_hold_check below)


def build(worlds: int, specs, library, eager: bool):
    import torch
    import warp as wp

    from manipulation.physics.newton.pair_friction import vec5
    from manipulation.tasks.kestrel.core.sensing.contact_sensing import OBJECT
    from start_hold_scene import DECIMATION, END_STEPS, HOLD_TICKS, HoldScene

    NCH = len(GRIP_CHANNELS)

    @wp.kernel
    def grip_contact_kernel(
        tick: int,
        count: wp.array(dtype=wp.int32),
        shape0: wp.array(dtype=wp.int32),
        shape1: wp.array(dtype=wp.int32),
        normal: wp.array(dtype=wp.vec3),
        force: wp.array(dtype=wp.spatial_vector),
        tid_to_cid: wp.array(dtype=wp.int32),
        nacon: wp.array(dtype=wp.int32),
        contact_friction: wp.array(dtype=vec5),
        contact_dist: wp.array(dtype=wp.float32),
        shape_world: wp.array(dtype=wp.int32),
        shape_row: wp.array(dtype=wp.int32),
        shape_partner: wp.array(dtype=wp.int32),
        row_group: wp.array(dtype=wp.int32),
        series: wp.array3d(dtype=wp.float32),
        spawn_pen: wp.array(dtype=wp.float32),
    ):
        i = wp.tid()
        if i >= count[0]:
            return
        a = shape0[i]
        b = shape1[i]
        if a < 0 or b < 0:
            return
        # The training's rows (contact_sensing.build_contact_layout): a hand row against an OBJECT shape.
        sign = float(0.0)  # +1: shape a is the object (the row's force is on it), -1: shape a is the hand row's shape
        r = int(-1)
        if shape_row[a] >= 0 and shape_partner[b] == OBJECT:
            r = shape_row[a]
            sign = -1.0
        elif shape_row[b] >= 0 and shape_partner[a] == OBJECT:
            r = shape_row[b]
            sign = 1.0
        if r < 0:
            return
        g = row_group[r]
        if g < 0:
            return
        w = shape_world[a]
        if w < 0:
            w = shape_world[b]
        n = normal[i]
        f = wp.spatial_top(force[i])
        if not (wp.isfinite(f[0]) and wp.isfinite(f[1]) and wp.isfinite(f[2])):
            return  # the scene's validity kernel marks the world invalid
        fn = wp.abs(wp.dot(f, n))
        ft = wp.length(f - wp.dot(f, n) * n)
        mu = float(0.0)
        cid = tid_to_cid[i]
        if cid >= 0 and cid < nacon[0] and cid < contact_friction.shape[0]:
            mu = contact_friction[cid][0]
            if tick == 0:
                wp.atomic_max(spawn_pen, w, -contact_dist[cid])
        wp.atomic_add(series, w, tick, 0, fn)
        wp.atomic_add(series, w, tick, 2 + g, fn)
        wp.atomic_add(series, w, tick, 8, fn * mu)
        wp.atomic_add(series, w, tick, 9, ft)
        if mu > 0.0 and fn >= CONE_MIN_NORMAL_N:
            use = ft / (mu * fn)
            wp.atomic_max(series, w, tick, 10, use)
            wp.atomic_add(series, w, tick, 11, fn * use)
        wp.atomic_add(series, w, tick, 13, sign * f[2])

    @wp.kernel
    def grip_world_kernel(tick: int, hand_rows: int, object_rows: wp.array2d(dtype=wp.float32),
                          object_table: wp.array(dtype=wp.float32), series: wp.array3d(dtype=wp.float32)):
        w = wp.tid()
        top = float(0.0)
        for r in range(hand_rows):
            top = wp.max(top, object_rows[w, r])
        series[w, tick, 1] = top
        series[w, tick, 12] = object_table[w]

    class GripScene(HoldScene):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            layout = self.sensing.layout
            # The finger groups of the training's hand rows (row_finger; the palm rows -1 -> the palm group, the
            # arm/bracket rows left out).
            group = np.where(layout.row_finger >= 0, layout.row_finger, len(FINGERS)).astype(np.int32)
            group[layout.hand_rows:] = -1
            self.row_group = wp.array(group, dtype=wp.int32, device=self.device)
            self.shape_row = wp.array(layout.shape_row, dtype=wp.int32, device=self.device)
            self.shape_partner = wp.array(layout.shape_partner, dtype=wp.int32, device=self.device)
            self.series = wp.zeros((self.worlds, HOLD_TICKS, NCH), dtype=wp.float32, device=self.device)
            self.spawn_pen = wp.zeros(self.worlds, dtype=wp.float32, device=self.device)
            self._object_rows_wp = wp.from_torch(self._object_rows)
            self._object_table_wp = wp.from_torch(self.sensing.object_table_force_n)
            self.grip = []

        def after_contacts(self, tick: int) -> None:
            s, mj, c, dev = self.solver, self.solver.mjw_data, self.contacts, self.device
            wp.launch(grip_contact_kernel, dim=min(c.rigid_contact_max, s._contact_tid_to_cid.shape[0]),
                      inputs=[tick, c.rigid_contact_count, c.rigid_contact_shape0, c.rigid_contact_shape1,
                              c.rigid_contact_normal, self.observables.contact_f, s._contact_tid_to_cid, mj.nacon,
                              mj.contact.friction, mj.contact.dist, self.shape_world, self.shape_row,
                              self.shape_partner, self.row_group],
                      outputs=[self.series, self.spawn_pen], device=dev)
            wp.launch(grip_world_kernel, dim=self.worlds,
                      inputs=[tick, self.hand_rows, self._object_rows_wp, self._object_table_wp],
                      outputs=[self.series], device=dev)

        def hold(self, ticks: int = HOLD_TICKS):
            self.series.zero_()
            self.spawn_pen.zero_()
            out = super().hold(ticks)
            W = self.worlds
            packed = torch.cat((wp.to_torch(self.spawn_pen)[:, None], wp.to_torch(self.series).reshape(W, -1)),
                               1).cpu().numpy()  # the probe's own transfer
            self.grip.append(summarize(packed[:, 1:].reshape(W, ticks, NCH), packed[:, 0], ticks,
                                       END_STEPS * DECIMATION, DECIMATION))
            return out

    return GripScene(specs, library, worlds, device="cuda:0", eager=eager)


def summarize(series: np.ndarray, pen: np.ndarray, ticks: int, window: int, decimation: int) -> dict:
    """Per world: the end window's means / maxima, the transient's peaks and times, the spawn penetration [mm]."""
    win = series[:, ticks - window:]
    total = win[..., _C["normal_sum"]].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu_eff = win[..., _C["normal_mu_sum"]].sum(1) / total
        cone_mean = win[..., _C["normal_cone_use_sum"]].sum(1) / total
    body = series[..., _C["body_max"]]
    nsum = series[..., _C["normal_sum"]]
    T = np.arange(ticks)

    def first_last(mask):
        any_ = mask.any(1)
        first = np.where(any_, mask.argmax(1), -1)
        last = np.where(any_, ticks - 1 - mask[:, ::-1].argmax(1), -1)
        return first, last

    # force_rule_1126's sustained quantity: the smallest per-body maximum over the last 5 ticks (from tick 4 on).
    roll = np.lib.stride_tricks.sliding_window_view(body, 5, axis=1).min(-1)
    sustained = np.concatenate([np.zeros((len(body), 4), body.dtype), roll], 1)
    inst_first, inst_last = first_last(body >= INSTANT_N)
    sus_first, sus_last = first_last(sustained >= SUSTAINED_N)
    steps = ticks // decimation
    per_step = series[:, : steps * decimation].reshape(len(series), steps, decimation, series.shape[-1]).max(2)
    out = {
        "win_normal_mean": win[..., _C["normal_sum"]].mean(1), "win_normal_max": win[..., _C["normal_sum"]].max(1),
        "win_group_mean": win[..., [_C[f"normal_{g}"] for g in GROUPS]].mean(1),
        "win_mu_eff": mu_eff, "win_tangential_mean": win[..., _C["tangential_sum"]].mean(1),
        "win_cone_use_max": win[..., _C["cone_use_max"]].max(1), "win_cone_use_mean": cone_mean,
        "win_hand_fz_mean": win[..., _C["hand_fz_on_object"]].mean(1),
        "win_object_table_max": win[..., _C["object_table"]].max(1),
        "win_body_max": win[..., _C["body_max"]].max(1), "win_body_mean": win[..., _C["body_max"]].mean(1),
        "early_body_max": body[:, :EARLY_TICKS].max(1), "early_normal_max": nsum[:, :EARLY_TICKS].max(1),
        "peak_body": body.max(1), "peak_body_tick": T[body.argmax(1)],
        "peak_normal": nsum.max(1), "peak_normal_tick": T[nsum.argmax(1)],
        "instant_first_tick": inst_first, "instant_last_tick": inst_last,
        "sustained_first_tick": sus_first, "sustained_last_tick": sus_last,
        "sustained_max": sustained.max(1), "spawn_penetration_mm": 1e3 * np.maximum(pen, 0.0),
        "step_normal_max": per_step[..., _C["normal_sum"]].astype(np.float32),
        "step_body_max": per_step[..., _C["body_max"]].astype(np.float32),
    }
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--target-set", required=True)
    p.add_argument("--units", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--worlds", type=int, default=2048)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eager", action="store_true")
    args = p.parse_args()
    import warp as wp

    from manipulation.tasks.kestrel.core.targets.target_set import load
    from manipulation.tasks.kestrel.task.tools import near_hold_check as nhc

    import near_start_filter as nsf
    from start_hold_scene import DECIMATION, END_STEPS, HOLD_TICKS
    import producer_scene as ps

    if (nhc.FORCE_RULE_1126_INSTANT_N, nhc.FORCE_RULE_1126_SUSTAINED_N) != (INSTANT_N, SUSTAINED_N):
        raise SystemExit("force_rule_1126's limits changed: update INSTANT_N / SUSTAINED_N")
    wp.config.quiet = True
    ts = load(args.target_set)
    tin = nsf.target_inputs(ts, args.dataset)
    slot_of = np.argsort(tin["target_id"], kind="stable")
    t0 = time.time()
    specs = ps.target_specs([ts.object(slot) for slot in range(len(ts.metadata["objects"]))])
    scene = build(args.worlds, specs, ps.ObjectLibrary(), args.eager)
    effort = nsf.hand_effort_bound(scene)
    print(f"[GRIP] model of {args.worlds} worlds built in {time.time() - t0:.0f} s", flush=True)
    run_args = SimpleNamespace(ladder=nsf.start_bins.FEEDFORWARD_LADDER, probe=False)
    for path in sorted(args.units.glob("u*.npz")):
        with np.load(path, allow_pickle=False) as data:
            unit = {k: np.asarray(data[k]) for k in data.files}
        keep = unit["lift_m"] > 0
        unit = {k: v[keep] for k, v in unit.items()}
        scene.grip.clear()
        t1 = time.time()
        out = nsf.run_unit(scene, unit, tin, slot_of, effort, run_args, lambda line: None,
                           seed=args.seed * 100003 + int(path.stem[1:]))
        J = int(out["holds"])
        # A unit without a held suspended start (none, or none with an arm solution) gives empty summaries.
        parts = scene.grip or [summarize(np.zeros((0, HOLD_TICKS, len(GRIP_CHANNELS)), np.float32), np.zeros(0),
                                         HOLD_TICKS, END_STEPS * DECIMATION, DECIMATION)]
        grip = {k: np.concatenate([g[k] for g in parts])[:J] for k in parts[0]}
        d = args.output_dir / path.stem
        d.mkdir(parents=True, exist_ok=True)
        arrays = {k: v for k, v in out.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(d / "grip.npz", row=unit["row"],
                            **{k: unit[k] for k in nsf.GROUP_KEYS + ("kind", "lift_m")},
                            **arrays, **{f"grip_{k}": v for k, v in grip.items()})
        print(f"[GRIP] {path.stem}: {len(unit['row'])} suspended candidates, {J} holds in {time.time() - t1:.0f} s",
              flush=True)


if __name__ == "__main__":
    main()

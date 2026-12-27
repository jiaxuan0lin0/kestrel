"""Near-start physics filter on Newton with the held-up start's feed-forward ladder per physics cell (user 12-18; arm
start table v8, logs/analysis/start_choice_design_20261218/DESIGN.md).

The candidates are the regen pair file's rows (``regen/pairs.py``: one representative cell per (target, orientation,
level) group, the cell centre's object pose and reset-IK arm joints, the hand at level x the grasp hand). Each is held
from its written start for HOLD_S under gravity, the FR3 PD holding the written joints with gravity compensation and
the hand PD holding the written hand joints (start_hold_scene.py, the PhysX tool's judge), once per (rung, point):

* rungs: a start whose object the hand holds up (``lift_m`` > 0, held up; only closed hands, the generator's
  arm_starts.SUSPENDED_START_MIN_LEVEL) holds at every ladder scale s (``--ladder``, default
  start_bins.FEEDFORWARD_LADDER, ascending) with the reset path's initial feed-forward
  (H22MITAction.set_reset_feedforward): tau_ff_j = clamp(float32 s x float32 d_j, -E_j, +E_j), d the target's
  reference squeeze torque (dataset ``squeeze_joint_torque_nm`` of its build row), E the held feed-forward's bound,
  constant from the first tick. An on-table start holds at s = 0 only;
* points: a held-up start holds at one point per physics cell, the cell's middle (core/mdp/start_bins.py
  ``test_points``; user 12-18: the median mass place of the cell's mass bin in the object's own range and the median
  hand-object friction g of its friction bin, the pad, shell and object factors at that g, the table factor at its
  range's median) - with ``--probe`` (a trial) also at edge probes, recorded only (``hold_points``). An on-table start:
  two draws of the training's randomization (the PhysX tool's two passes, which share the lane's startup draws; user
  12-18), its points 0 and 1.

A held-up start passes a point when it stays held there (user 12-18; the table-support line dropped the same day: a
start that sinks a few mm and settles on the table is a valid near start): no failure term (the training's two
per-tick EMAs, alpha 0.1, >= 100 N, from tick 0, nothing skipped; out of bounds), no invalid state, and its motion
within LIFTED_LIMITS (shift 10 mm, rotation 10 deg, the hand-supported end speeds). A physics cell's rung is the
smallest rung passed at its point, NO_RUNG without one (no bisection, no monotonicity assumed). An on-table start: the
PhysX tool's per-pass rule (no failure term, the object within its kind's FALL_LIMITS_BY_KIND) at both passes and the
grip rule - the 11-26 per-body force rule (``grip_rejects``, the one place it is decided) rejects on-table starts only;
it is rung 0 in every cell or rejected.
A held-up start's forces are flagged for review, never rejected (``review_flags``, user 12-18, codex_answer.md 1-4):
one tick with a per-body peak >= REVIEW_INSTANT_N, or SUSTAIN_TICKS consecutive ticks >= REVIEW_SUSTAINED_N, on the
object side (hand rows) or the table side (hand and arm/bracket rows; the training's contact rows, the pads apart from
their distal shells), kept with its side, point, row and tick; an EMA peak >= LOW_MARGIN_EMA_N marks a low margin;
the old rule's verdict stays in the outputs (``force_rule_1126``) for comparison. A candidate without any usable cell
is rejected (its whole (orientation, level) group, as before).
Every (candidate, rung, point) is one world of a batch: the batches are consecutive chunks of ``--worlds`` holds of
any objects (body variants), so no lane layout per object is needed.

    split: python near_start_filter.py split --pairs RUN/pairs.npz --queue RUN/queue [--rows-per-unit 8000]
    work:  python near_start_filter.py work --target-set <set> --queue RUN/queue --output-dir RUN/physics/units
    merge: python near_start_filter.py merge --queue RUN/queue --output-dir RUN/physics/units --merged RUN/physics

``split`` writes the work units (``units/u<k>.npz``: the pair rows with row % U == k, every column) and the queue
(todo / running / done, ``u<k>_of_<U>.txt``); ``work`` claims units until none is left (any number of workers on any
GPU; a unit is renamed to done/ only after its outputs exist, so a rerun after a crash moves running/ back to todo and
resumes); per unit ``<output-dir>/u<k>/``: ``hold.npz`` (every hold's verdict inputs and the class factors and mass of
its point; per candidate ``accepted``, ``reject`` into CAUSES, ``rung`` per cell, ``avail`` per (cell, rung),
``point_pass`` per (point, rung), ``closeness``; the queued unit's columns as held, the points, the contact row names
and the run settings), ``summary.json``. ``merge`` (after checking every output against its queued unit, the queue
against the pair file and one set of settings) writes the fold's lists: ``physics_rejects.npz`` (whole groups),
``ik_rejects.npz``, ``keep_cells.npz`` (the kept cells: a sibling run's keep list), ``feedforward_rungs.npz``
(target_id, orientation, level, rung per cell per kept pair, the ladder and the physics-cell record:
fold_arm_start_rejects.py --feedforward ladder=<file>), plus ``all_hold.npz`` (per row; the active-rule closeness,
near_siblings.py's input), ``review_flags.npz`` (every kept cell at its group's largest rung: the review flag with its
side, point, contact row and tick, the low-margin flag and the old rule's verdict; never read by the fold) and
``summary.json``.

Until P2's real reset lands this runs on the minimal scene; E is read from the hi-fi asset's hand actuators (the
official MIT effort limits, the reset path's bound per the next-version agent).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

COLUMNS = ("target_id", "orientation", "level", "cell", "kind", "tilt_deg", "lift_m", "touching", "object_position",
           "object_quaternion_xyzw", "arm_q", "ik_ok", "hand_q")
GROUP_KEYS = ("target_id", "orientation", "level", "cell")

from manipulation.tasks.kestrel.core.mdp import start_bins  # noqa: E402
from manipulation.tasks.kestrel.task.tools.near_hold_check import (  # noqa: E402
    FALL_LIMITS_BY_KIND, REJECT_CAUSES)

# Held-up starts stay held (user 12-18): the self-stable kind's shift and rotation limits, the hand-supported kind's
# end-speed limits (the table-support line dropped the same day).
LIFTED_LIMITS = tuple(FALL_LIMITS_BY_KIND[0][:2]) + tuple(FALL_LIMITS_BY_KIND[1][2:])
FALL_LIMITS_KINDS = tuple(FALL_LIMITS_BY_KIND)
# The filter's reject causes: the PhysX tool's, then the 11-26 force rule (on-table starts only), a hold the judge
# cannot read (a non-finite object state, quaternion norm or measurement on a held point, a non-positive weight, a
# capacity overflow), and a cell usable by itself but not at its group's shared rungs (merge).
CAUSES = tuple(REJECT_CAUSES) + ("force_rule_1126", "invalid_state", "group_rung")
# The training's backstop limits (the env config's table EMA limit, the task state's hand/object backstop): the
# active rule's closeness ratios.
from manipulation.tasks.kestrel.core.constants import TABLE_FORCE_EMA_LIMIT_N  # noqa: E402
from manipulation.tasks.kestrel.task.state.task_state import (  # noqa: E402
    KestrelTaskStateCfg)

OBJECT_EMA_LIMIT_N = float(KestrelTaskStateCfg().hand_object_backstop_force_n)
# The review flags of the user's grip rule (12-18; codex_answer.md 3-4: engineering proposals, not hardware ratings): a
# per-body peak at or above REVIEW_INSTANT_N in one tick, or at or above REVIEW_SUSTAINED_N for SUSTAIN_TICKS consecutive
# ticks (the peak's body may change), per side; an EMA peak at or above LOW_MARGIN_EMA_N (the limit 100 N).
REVIEW_INSTANT_N = 90.0
REVIEW_SUSTAINED_N = 45.0
LOW_MARGIN_EMA_N = 90.0
# review_kind / review_side values.
REVIEW_KINDS = ("instant", "sustained")
REVIEW_SIDES = ("table", "object")
FLAG_KEYS = ("review", "review_kind", "review_side", "review_point", "review_row", "review_tick", "review_value",
             "ema_peak", "low_margin")
# hold_points kinds: the cell points decide; the edge probes (a trial's --probe) are recorded only.
POINT_KINDS = ("cell", "edge")


# ------------------------------------------------------------------------------------------------------------ split


def split(args) -> None:
    with np.load(args.pairs, allow_pickle=False) as data:
        target = np.asarray(data["target_id"])
        chosen = args.targets
        if args.target_stride:
            chosen = np.unique(target)[::args.target_stride][: args.target_count]
        keep = np.isin(target, np.asarray(chosen, dtype=target.dtype)) if chosen is not None else np.ones(len(target), bool)
        rows = np.flatnonzero(keep)
        if not len(rows):
            raise SystemExit("no pair rows selected")
        columns = {k: np.asarray(data[k])[rows] for k in COLUMNS}
    q = args.queue
    for d in ("todo", "running", "done", "units"):
        (q / d).mkdir(parents=True, exist_ok=True)
    if (q / ".made").exists():
        raise SystemExit(f"{q} already holds a queue")
    U = max(1, -(-len(rows) // args.rows_per_unit))
    for k in range(U):
        sel = np.arange(k, len(rows), U)
        np.savez(q / "units" / f"u{k:04d}.npz", row=rows[sel], **{c: v[sel] for c, v in columns.items()})
        (q / "todo" / f"u{k:04d}_of_{U}.txt").touch()
    (q / ".made").write_text(json.dumps({"pairs": str(args.pairs.resolve()), "rows": int(len(rows)), "units": U,
                                         "targets": int(len(np.unique(columns["target_id"])))}))
    print(json.dumps({"split": str(q), "rows": int(len(rows)), "units": U}), flush=True)


def claim(queue: Path) -> Path | None:
    for path in sorted((queue / "todo").glob("u*_of_*.txt")):
        target = queue / "running" / path.name
        try:
            os.rename(path, target)
            return target
        except OSError:
            continue
    return None


# ------------------------------------------------------------------------------------------------------------ inputs


def object_mass_model(ts) -> tuple[dict, np.ndarray, np.ndarray]:
    """The training's object mass model on ``ts`` (object_density.target_set_mass_contract: a published basic set's
    prop-mass rule, log-uniform in [m / 2, min(2 m, 0.5 kg)]; any other set's volume rule, uniform) as its record
    (mass_model_record, the table's and the units' record) and per object slot its range [kg] (contract_mass_ranges on
    the set's object masses and volumes, float32 as the randomization holds them)."""
    import torch

    from manipulation.tasks.kestrel.core.scene.object_density import (contract_mass_ranges,
                                                                       mass_model_record,
                                                                       target_set_mass_contract)

    contract = target_set_mass_contract(ts.has_prop_masses)
    objects = ts.metadata["objects"]
    lo, hi = contract_mass_ranges(contract, torch.tensor([float(o["mass_kg"]) for o in objects], dtype=torch.float32),
                                  torch.tensor([float(o["volume_m3"]) for o in objects], dtype=torch.float32))
    return mass_model_record(contract), lo.numpy(), hi.numpy()


def target_inputs(ts, dataset: Path | None) -> dict:
    """Per target slot of ``ts``: its object's variant index, mass range (``object_mass_model``; its record
    ``mass_model``) and the feed-forward
    direction (the training's own source, core/mdp/arm_starts.feedforward_directions: the dataset's
    squeeze_joint_torque_nm of the target's build row, verified against the target; ``dataset``: the build's recorded
    dataset by default); the objects (usd stem, scale) in variant order."""
    from manipulation.h22_hand import H22_JOINT_NAMES
    from manipulation.tasks.kestrel.core.mdp.arm_starts import feedforward_directions

    if tuple(ts.metadata["joint_names"]) != tuple(H22_JOINT_NAMES):
        raise SystemExit("the target set's joint order differs from H22_JOINT_NAMES")
    target_ids = ts.arrays["target_id"].astype(np.int64)
    direction = feedforward_directions(ts, None if dataset is None else str(dataset))
    objects = ts.metadata["objects"]
    object_slot = ts.arrays["object_slot"].astype(np.int64)
    mass_model, lo, hi = object_mass_model(ts)
    return {"target_id": target_ids, "variant": object_slot,
            "squeeze": np.stack([direction[int(t)] for t in target_ids]).astype(np.float32),
            "mass_lo": lo[object_slot], "mass_hi": hi[object_slot], "mass_model": mass_model,
            "objects": [(Path(o["usd"]["path"]).stem, float(o["scale"])) for o in objects]}


def hand_effort_bound(scene) -> np.ndarray:
    """E [N m] per hand joint (H22_JOINT_NAMES order): the hand PD actuators' total-torque clamp of world 0."""
    m = scene.model
    out = np.full(m.joint_dof_count, np.nan)
    for actuator in m.actuators:
        idx = actuator.indices.numpy().reshape(-1)
        out[idx] = actuator.clamping[0].max_effort.numpy().reshape(-1) if hasattr(actuator, "clamping") else np.nan
    e = out[scene._hand_qd[0].cpu().numpy()]
    if not np.isfinite(e).all():
        raise RuntimeError("A hand joint has no effort bound.")
    return e


def hold_points(probe: bool) -> dict:
    """The physics points a held-up candidate holds at, in order: the cells' middles (start_bins.test_points, one per
    cell in bin order; they decide the rungs) and, with ``probe`` (a trial), probes recorded only - the mass at every
    mass bin edge (0 and 1 included) times g at every friction bin edge (the factor range's ends included), the table
    factor at its range's median. Returns ``mass_u`` (P,), ``surface`` (P, surfaces) float32 in
    TRAINING_FRICTION_RANGES order, ``kind`` (P,) into POINT_KINDS and ``cells`` (the count of cell points)."""
    from manipulation.tasks.kestrel.core.scene.friction import CLASS_SURFACE, TRAINING_FRICTION_RANGES
    from manipulation.tasks.kestrel.core.scene.object_density import mass_at_place

    ranges, surfaces = TRAINING_FRICTION_RANGES, list(TRAINING_FRICTION_RANGES)
    u, factors = start_bins.test_points(ranges, CLASS_SURFACE)
    kind = [0] * len(u)
    if probe:
        used = {CLASS_SURFACE[c] for pair in start_bins.G_PAIRS for c in pair}
        low, top = min(ranges[s][0] for s in used), max(ranges[s][1] for s in used)
        for mass in (0.0,) + tuple(start_bins.MASS_EDGES_U) + (1.0,):
            for g in (low,) + tuple(start_bins.FRICTION_EDGES_G) + (top,):
                u.append(mass)
                factors.append({s: (g if s in used else 0.5 * (r[0] + r[1])) for s, r in ranges.items()})
                kind.append(1)
    return {"mass_u": np.asarray(u, np.float64), "kind": np.asarray(kind, np.int64),
            "surface": np.asarray([[f[s] for s in surfaces] for f in factors], np.float32),
            "cells": int(sum(k == 0 for k in kind))}


# ------------------------------------------------------------------------------------------------------------ work


def expand(unit: dict, ladder, points: int) -> dict:
    """The holds of a unit's candidates: (candidate, rung, point) with its scale (module docstring). A held-up
    candidate holds at every rung and each of ``points`` points, an on-table one at s = 0 at its two draws."""
    ladder = np.asarray(ladder, np.float32)
    suspended = unit["lift_m"] > 0
    C, K = len(suspended), len(ladder)
    scales = np.broadcast_to(ladder, (C, K))
    # A row without an arm solution (the training's hover fallback) is not held: its group is rejected (merge).
    valid = np.where(suspended[:, None], True, ladder[None] == 0.0) & unit["ik_ok"].astype(bool)[:, None]
    c, k = np.nonzero(valid)
    per = np.where(suspended[c], points, 2)
    first = np.cumsum(per) - per
    c, k = np.repeat(c, per), np.repeat(k, per)
    point = np.arange(len(c)) - np.repeat(first, per)
    return {"suspended": suspended, "scales": scales, "valid": valid, "job_cand": c, "job_rung": k,
            "job_point": point, "job_scale": scales[c, k]}


def point_draws(jobs: dict, cslot, tin: dict, seed: int, points: dict):
    """Per hold: the object mass [kg] and the friction class factors (J, NUM_SURFACE_CLASSES) of its point, the
    training's friction randomization per surface (core/scene/friction.py: TRAINING_FRICTION_RANGES, CLASS_SURFACE; a
    class without a surface, the arm, keeps factor 1). The mass: the training's, in the object's range [m_lo, m_hi] (the
    set's mass model, ``object_mass_model``): a mass place u (its quantile, the start bins' equal-probability
    coordinate) is the mass object_density.mass_at_place gives it. Held-up holds: their point's place u and surface
    factors (``points``, hold_points). On-table holds (user 12-18: the PhysX tool's two passes, which share the lane's
    startup draws - the object mass and the friction factors -): one training draw per candidate (u uniform, each
    surface's factor uniform in its range; a generator seeded per unit), the same on both points."""
    import torch

    from manipulation.physics.newton.contact_materials import NUM_SURFACE_CLASSES, SurfaceClass
    from manipulation.tasks.kestrel.core.scene.friction import CLASS_SURFACE, TRAINING_FRICTION_RANGES
    from manipulation.tasks.kestrel.core.scene.object_density import mass_at_place

    dev = cslot.device
    lo = torch.as_tensor(tin["mass_lo"], dtype=torch.float64, device=dev)[cslot]
    hi = torch.as_tensor(tin["mass_hi"], dtype=torch.float64, device=dev)[cslot]
    surfaces = list(TRAINING_FRICTION_RANGES)
    f_lo = torch.tensor([r[0] for r in TRAINING_FRICTION_RANGES.values()], device=dev)
    f_hi = torch.tensor([r[1] for r in TRAINING_FRICTION_RANGES.values()], device=dev)
    # (NUM_SURFACE_CLASSES,) surface index of each class, -1: factor 1.
    of_class = torch.tensor([surfaces.index(CLASS_SURFACE[SurfaceClass(c)]) if CLASS_SURFACE[SurfaceClass(c)] else -1
                             for c in range(NUM_SURFACE_CLASSES)], device=dev)

    def factors(per_surface):  # (n, surfaces) -> (n, NUM_SURFACE_CLASSES)
        gathered = per_surface[:, of_class.clamp(min=0)]
        return torch.where(of_class[None] >= 0, gathered, torch.ones_like(gathered))

    def at_place(u):  # place u -> float32 mass [kg], as the randomization's refresh: float64, rounded, clamped
        mass = mass_at_place(u, lo, hi, tin["mass_model"]["distribution"]).float()
        return torch.minimum(torch.maximum(mass, lo.float()), hi.float())

    cand = torch.as_tensor(jobs["job_cand"], device=dev)
    point = torch.as_tensor(jobs["job_point"], device=dev)
    table = ~torch.as_tensor(jobs["suspended"], device=dev)[cand]
    mass = at_place(torch.as_tensor(points["mass_u"], dtype=torch.float64, device=dev)[point])
    surface = torch.as_tensor(points["surface"], device=dev)[point]
    # One draw per candidate (both points of an on-table candidate read their candidate's draw).
    C = len(jobs["suspended"])
    gen = torch.Generator(device=dev).manual_seed(seed)
    drawn = at_place(torch.rand(C, generator=gen, device=dev, dtype=torch.float64)[cand])
    per_surface = f_lo + (f_hi - f_lo) * torch.rand((C, len(surfaces)), generator=gen, device=dev)
    mass = torch.where(table, drawn, mass)
    surface = torch.where(table[:, None], per_surface[cand], surface)
    return mass, factors(surface)


# A held object's start quaternion must be a unit quaternion within this (float32 storage of a normalized quaternion).
START_QUATERNION_TOLERANCE = 1.0e-4


def check_unit(unit: dict) -> None:
    """A unit's held inputs before any write (Codex p3b2 High 3): on every row with an arm solution (the held rows)
    finite object poses, joints and lifts and a unit start quaternion (xyzw)."""
    held = np.asarray(unit["ik_ok"]).astype(bool)
    finite = all(np.isfinite(np.asarray(unit[k], np.float64)[held]).all()
                 for k in ("object_position", "object_quaternion_xyzw", "arm_q", "hand_q", "lift_m"))
    norm = np.linalg.norm(np.asarray(unit["object_quaternion_xyzw"], np.float64)[held], axis=-1)
    if not finite or not (np.abs(norm - 1.0) <= START_QUATERNION_TOLERANCE).all():
        raise SystemExit("the unit holds a non-finite start or a start quaternion that is not a unit quaternion")


def run_unit(scene, unit: dict, tin: dict, slot_of, effort, args, log, seed: int) -> dict:
    import torch

    from start_hold_scene import HoldBatch

    check_unit(unit)
    dev = scene.device
    points = hold_points(args.probe)
    jobs = expand(unit, args.ladder, len(points["mass_u"]))
    J, W = len(jobs["job_cand"]), scene.worlds
    t = lambda a, dtype=torch.float32: torch.as_tensor(np.asarray(a), dtype=dtype, device=dev)  # noqa: E731
    ordered = tin["target_id"][slot_of]
    pos = np.minimum(np.searchsorted(ordered, unit["target_id"]), len(ordered) - 1)
    if not np.array_equal(ordered[pos], unit["target_id"]):
        raise SystemExit("the unit names targets the target set does not hold")
    slot = t(slot_of[pos], torch.long)
    cand = t(jobs["job_cand"], torch.long)
    cslot = slot[cand]
    variant = t(tin["variant"], torch.long)[cslot]
    mass, friction = point_draws(jobs, cslot, tin, seed, points)
    # The reset path's feed-forward (H22MITAction.set_reset_feedforward): clamp(float32 s x float32 direction, +-E).
    bound = t(effort)
    tau = torch.maximum(torch.minimum(t(jobs["job_scale"])[:, None] * t(tin["squeeze"])[cslot], bound), -bound)
    arm_q, hand_q = t(unit["arm_q"])[cand], t(unit["hand_q"])[cand]
    pose = torch.cat((t(unit["object_position"]), t(unit["object_quaternion_xyzw"])), 1)[cand]
    results = []
    t0 = time.time()
    for a in range(0, J, W):
        idx = torch.arange(a, a + W, device=dev).clamp(max=J - 1)  # the last batch padded with its last hold
        batch = HoldBatch(variant=variant[idx], mass=mass[idx], friction=friction[idx], arm_q=arm_q[idx],
                          hand_q=hand_q[idx], object_pose=pose[idx], feedforward=tau[idx])
        scene.write(batch)
        out = scene.hold()
        n = min(W, J - a)
        results.append({k: v[:n] for k, v in out.items()})
        log(f"[FILTER] batch {a // W + 1}/{-(-J // W)}: {n} holds, {time.time() - t0:.1f} s")
    if results:
        holds = {k: np.concatenate([r[k] for r in results]) for k in results[0]}
    else:  # every row of the unit without an arm solution: nothing to hold
        from manipulation.tasks.kestrel.task.tools.near_hold_check import MOTION
        from start_hold_scene import STATS

        holds = {k: np.zeros(0, np.int64 if k in ("cause", "step") else np.float32)
                 for k in ("cause", "step") + tuple(MOTION) + tuple(STATS) + ("invalid_state",)}
    holds["mass_kg"] = mass.cpu().numpy()
    holds["friction"] = friction.cpu().numpy()  # the class factors of every hold (graph checks, causality)
    elapsed = time.time() - t0
    return judge(unit, jobs, holds, points) | {"elapsed_s": elapsed, "holds": J}


def grip_rejects(out: dict, lifted: np.ndarray) -> np.ndarray:
    """The grip rule (the one place it is decided): (N,) whether a (candidate, rung) is rejected for its forces on top
    of the hold rule. ``out``: the per-pass arrays (passes, N); ``lifted`` (N,) the held-up starts. User 12-18
    (codex_answer.md 1-2): the 11-26 per-body rule rejects on-table starts only; a held-up start's forces are judged by
    the training's EMA terminations in the hold rule and flagged for review (review_flags), never rejected."""
    from manipulation.tasks.kestrel.task.tools.near_hold_check import force_rule_1126

    return force_rule_1126(out) & ~lifted


def review_flags(out: dict) -> dict:
    """Per (candidate, rung), over its held passes (``out``: the per-pass arrays (passes, N), nan where not held): the
    review flag (an instant per-body peak >= REVIEW_INSTANT_N or a sustained level >= REVIEW_SUSTAINED_N, table side or
    object side) and its worst event - the largest value / limit over the four (kind, side) events and the passes -
    with its kind (REVIEW_KINDS), side (REVIEW_SIDES), pass (point), contact row (HoldScene.row_names), physics tick
    and value (-1 / nan without a flag); the largest EMA peak of the passes and the low-margin flag (>=
    LOW_MARGIN_EMA_N)."""
    nz = lambda name: np.nan_to_num(np.asarray(out[name], np.float64), nan=0.0)  # noqa: E731
    # Events kind x 2 + side: instant table / object, sustained table / object; (4, passes, N).
    value = np.stack((np.maximum(nz("hand_table_body_max"), nz("arm_table_body_max")), nz("hand_object_body_max"),
                      nz("table_sustained_max"), nz("object_sustained_max")))
    passes = value.shape[1]
    row = np.stack([np.asarray(out[n]) for n in ("table_peak_row", "object_peak_row", "table_sustained_row",
                                                   "object_sustained_row")])
    tick = np.stack([np.asarray(out[n]) for n in ("table_peak_tick", "object_peak_tick", "table_sustained_tick",
                                                    "object_sustained_tick")])
    limit = np.array([REVIEW_INSTANT_N, REVIEW_INSTANT_N, REVIEW_SUSTAINED_N, REVIEW_SUSTAINED_N])[:, None, None]
    ratio = (value / limit).reshape(4 * passes, -1)
    worst = ratio.argmax(0)
    columns = np.arange(ratio.shape[1])
    flag = ratio[worst, columns] >= 1.0
    event, point = worst // passes, worst % passes
    at = lambda a, fill: np.where(flag, np.nan_to_num(  # noqa: E731
        a.reshape(4 * passes, -1)[worst, columns], nan=fill), fill)
    ema = np.maximum(nz("table_force_ema_max"), nz("object_force_ema_max")).max(0)
    return {"review": flag, "review_kind": np.where(flag, event // 2, -1), "review_side": np.where(flag, event % 2, -1),
            "review_point": np.where(flag, point, -1), "review_row": at(row, -1).astype(np.int64),
            "review_tick": at(tick, -1).astype(np.int64), "review_value": np.where(flag, value.reshape(
                4 * passes, -1)[worst, columns], np.nan), "ema_peak": ema, "low_margin": ema >= LOW_MARGIN_EMA_N}


def active_closeness(out: dict, lifted: np.ndarray, limits: np.ndarray) -> np.ndarray:
    """(N,) how far a (candidate, rung) was from passing under the rule that judges it (lower is closer; Codex p3b2
    Medium 9: the siblings' order and the representative rung): the largest ratio, over its held passes, of its
    motion to ``limits`` (4, N) (LIFTED_LIMITS for held-up starts, the kind's fall limits on the table) and of its EMA
    peaks to the training's backstop limits; an on-table start adds force_rule_1126's per-body ratios; plus 100 for a
    failure term."""
    from manipulation.tasks.kestrel.task.tools.near_hold_check import (
        FORCE_RULE_1126_INSTANT_N, FORCE_RULE_1126_SUSTAINED_N, MOTION)

    peak = lambda name: np.nan_to_num(np.asarray(out[name], np.float64), nan=0.0).max(0)  # noqa: E731
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = [np.nan_to_num(peak(name) / limits[k], nan=0.0, posinf=np.inf) for k, name in enumerate(MOTION)]
        ratios += [peak("table_force_ema_max") / TABLE_FORCE_EMA_LIMIT_N,
                   peak("object_force_ema_max") / OBJECT_EMA_LIMIT_N]
    force = np.max([peak("hand_object_body_max") / FORCE_RULE_1126_INSTANT_N,
                    peak("hand_table_body_max") / FORCE_RULE_1126_INSTANT_N,
                    peak("arm_table_body_max") / FORCE_RULE_1126_INSTANT_N,
                    peak("object_sustained_max") / FORCE_RULE_1126_SUSTAINED_N,
                    peak("table_sustained_max") / FORCE_RULE_1126_SUSTAINED_N], axis=0)
    ratios.append(np.where(lifted, 0.0, force))
    failed = (np.asarray(out["cause"]) >= 0).any(0)
    return 100.0 * failed + np.max(ratios, axis=0)


def judge(unit: dict, jobs: dict, holds: dict, points: dict) -> dict:
    """Per candidate: the usable rungs per physics cell, its rung per cell, the reject cause (module docstring).
    On-table candidates: the PhysX tool's per-pass rule over their two points with their kind's fall limits
    (near_hold_check.verdict) and the grip rule (grip_rejects). Held-up candidates, per point (user 12-18: they stay
    held): no failure term and their motion within LIFTED_LIMITS; a cell's rungs those passed at its point. Both: a
    written arm solution and a readable hold (every held point without a failure term: no invalid latch, a positive
    weight and finite motion and EMA peaks). The old 11-26 rule's verdict and the review flags are
    kept per rung over the cell points. The representative rung of a rejected candidate is its closest
    (active_closeness; a held-up one: its closest cell point)."""
    from manipulation.tasks.kestrel.task.tools.near_hold_check import (
        MOTION, force_rule_1126, verdict)

    C, K = jobs["valid"].shape
    N, B = C * K, start_bins.START_BINS
    P = len(points["mass_u"])
    if points["cells"] != B:
        raise ValueError("the hold points must start with one point per physics cell")
    rows = max(P, 2)
    c, k, p = jobs["job_cand"], jobs["job_rung"], jobs["job_point"]
    flat = c * K + k

    def grid(name, fill):
        out = np.full((rows, N), fill, dtype=np.float64 if name not in ("cause", "step") else np.int64)
        out[p, flat] = holds[name]
        return out
    names = ("cause", "step") + MOTION + tuple(n for n in holds if n not in ("cause", "step") + MOTION
                                                and np.asarray(holds[n]).ndim == 1)
    out = {name: grid(name, -1 if name in ("cause", "step") else np.nan) for name in names}
    held = np.zeros((rows, N), bool)
    held[p, flat] = True
    kind = np.repeat(unit["kind"], K)
    out.update(held=held, start_kind=np.where(held, kind[None], -1))
    lifted = np.repeat(jobs["suspended"], K)
    ik_ok = np.repeat(unit["ik_ok"].astype(bool), K)
    valid = jobs["valid"].reshape(-1)
    invalid_cause, ik_cause = CAUSES.index("invalid_state"), CAUSES.index("ik_fallback")
    # Unreadable holds: the scene's invalid latch, or a held point without a failure term whose decision inputs are not
    # finite or whose weight is not positive (near_hold_check reads NaN as 0 for missing PhysX samples; here a live lane
    # always has them).
    decision = MOTION + ("table_force_ema_max", "object_force_ema_max", "object_weight_n")
    with np.errstate(invalid="ignore"):
        readable = np.isfinite(np.stack([out[n] for n in decision])).all(0) & (out["object_weight_n"] > 0.0)
    invalid = held & (out["cause"] < 0) & ((out["invalid_state"] != 0) | ~readable)  # (rows, N)
    # On-table candidates: the PhysX tool's rule over their two passes.
    two = {n: v[:2] for n, v in out.items()}
    v_table = verdict(dict(two))
    table_reject = np.where((v_table["reject"] < 0) & grip_rejects(two, lifted), CAUSES.index("force_rule_1126"),
                            v_table["reject"])
    table_reject = np.where(invalid[:2].any(0), invalid_cause, table_reject)
    table_reject = np.where(~ik_ok, ik_cause, table_reject)
    # Held-up candidates: every point by itself (one verdict column per (point, candidate, rung)).
    each = {n: v.reshape(1, rows * N) for n, v in out.items()}
    v_lift = verdict(dict(each), {kind_: LIFTED_LIMITS for kind_ in FALL_LIMITS_KINDS})
    point_reject = np.where(invalid, invalid_cause, v_lift["reject"].reshape(rows, N))
    point_reject = np.where(~ik_ok[None], ik_cause, point_reject)
    point_pass = (point_reject < 0) & held
    # The cells: their points (held-up; point b is cell b's), the on-table verdict in every cell (rung 0 only, the
    # valid holds).
    cell_ok = point_pass[:B]  # (B, N)
    avail = (np.where(lifted[None], cell_ok, (table_reject < 0)[None]) & valid[None]).reshape(B, C, K)
    avail = avail.transpose(1, 0, 2)  # (C, B, K)
    has = avail.any(-1)
    rung = np.where(has, avail.argmax(-1), start_bins.NO_RUNG).astype(np.uint8)  # the ladder ascends (main checks it)
    accepted = has.any(1)
    # Closeness: per point by the held-up rule, over the two passes by the on-table rule.
    with np.errstate(invalid="ignore"):
        close_point = active_closeness(each, np.repeat(lifted[None], rows, 0).reshape(-1),
                                       v_lift["fall_limits"]).reshape(rows, N)
        close_point = np.where(held, close_point + 100.0 * (invalid | ~ik_ok[None]), np.inf)
        cell_close = close_point[:B].min(0)
        table_close = active_closeness(two, lifted, v_table["fall_limits"]) + 100.0 * (invalid[:2].any(0) | ~ik_ok)
    score = np.where(valid, np.where(lifted, cell_close, table_close), np.inf).reshape(C, K)
    lowest = np.where(accepted, rung.min(1), 0).astype(np.int64)  # the smallest rung of any cell
    best = np.where(accepted, lowest, score.argmin(1))
    # A rejected held-up candidate's cause: its nearest miss among the cell points at its best rung.
    cell_reject = point_reject[:B].reshape(B, C, K)[:, np.arange(C), best]
    cell_miss = np.where(cell_reject >= 0, close_point[:B].reshape(B, C, K)[:, np.arange(C), best], np.inf)
    near_miss = cell_reject[np.argmin(cell_miss, 0), np.arange(C)]
    cand_reject = np.where(accepted, -1, np.where(jobs["suspended"], near_miss,
                                                  table_reject.reshape(C, K)[np.arange(C), best]))
    first = {n: v[:max(B, 2)] for n, v in out.items()}
    flags = review_flags(first)
    force = force_rule_1126(first)  # the old 11-26 rule's verdict, kept per rung for comparison
    return {"accepted": accepted, "reject": cand_reject, "reject_causes": np.array(CAUSES),
            "suspended": jobs["suspended"], "rung": rung, "avail": avail, "best_rung": best,
            "closeness": score[np.arange(C), best], "scales": jobs["scales"], "valid": jobs["valid"],
            "point_pass": point_pass[:P].reshape(P, C, K).transpose(1, 0, 2),
            "point_reject": point_reject[:P].reshape(P, C, K).transpose(1, 0, 2),
            "table_reject": table_reject.reshape(C, K), "force_rule_1126": force.reshape(C, K),
            **{n: a.reshape(C, K) for n, a in flags.items()},
            "point_mass_u": points["mass_u"], "point_surface": points["surface"], "point_kind": points["kind"],
            **{f"job_{n}": jobs[f"job_{n}"] for n in ("cand", "rung", "point", "scale")},
            **{f"hold_{n}": holds[n] for n in holds}}


def run_settings(args, mass_model: dict) -> dict:
    """The settings that decide a unit's results (recorded with every unit; merge requires one set): the target set,
    the torque dataset, the ladder, the points (probes or not), the base seed, the physics step's capture and the
    object mass model's record (``mass_model``, target_inputs: the table's start_bins record is built from it)."""
    target_set = Path(args.target_set)
    return {"target_set": str(target_set.resolve()) if target_set.exists() else str(args.target_set),
            "dataset": None if args.dataset is None else str(Path(args.dataset).resolve()),
            "ladder": [float(np.float32(s)) for s in args.ladder], "probe": bool(args.probe), "seed": int(args.seed),
            "eager": bool(args.eager), "mass_model": mass_model}


def work(args) -> None:
    import torch
    import warp as wp

    from manipulation.tasks.kestrel.core.targets.target_set import load

    import producer_scene as ps
    from start_hold_scene import HoldScene

    wp.config.quiet = True
    ts = load(args.target_set)
    tin = target_inputs(ts, args.dataset)
    slot_of = np.argsort(tin["target_id"], kind="stable")
    # Every object of the target set is a variant (the model is the same for every unit and worker).
    t0 = time.time()
    specs = ps.target_specs([ts.object(slot) for slot in range(len(ts.metadata["objects"]))])
    scene = HoldScene(specs, ps.ObjectLibrary(), args.worlds, device="cuda:0", eager=args.eager)
    effort = hand_effort_bound(scene)
    print(f"[FILTER] model of {args.worlds} worlds, {len(specs)} object variants built in {time.time() - t0:.0f} s; "
          f"effort bound {np.round(effort, 3).tolist()}", flush=True)
    settings = run_settings(args, tin["mass_model"])
    q = args.queue
    done_units = 0
    while args.max_units is None or done_units < args.max_units:
        done_units += 1
        unit_path = claim(q)
        if unit_path is None:
            break
        name = unit_path.stem.split("_of_")[0]
        with np.load(q / "units" / f"{name}.npz", allow_pickle=False) as data:
            unit = {k: np.asarray(data[k]) for k in data.files}
        out = run_unit(scene, unit, tin, slot_of, effort, args, lambda line: print(line, flush=True),
                       seed=args.seed * 100003 + int(name[1:]))
        d = args.output_dir / name
        d.mkdir(parents=True, exist_ok=True)
        arrays = {k: v for k, v in out.items() if isinstance(v, np.ndarray)}
        # Bound to its inputs (Codex p3b2 High 4): every column of the queued unit as held and the settings that
        # decide the results; merge compares them with the queue and the pair file.
        np.savez_compressed(d / "hold.npz", row=unit["row"], row_names=np.array(scene.row_names),
                            settings=np.array(json.dumps(settings, sort_keys=True)),
                            **{f"queued_{k}": v for k, v in unit.items()},
                            **{k: unit[k] for k in GROUP_KEYS + ("kind", "lift_m")},
                            **arrays)
        report = summary(unit, out)
        report.update(unit=name, worlds=args.worlds, settings=settings,
                      elapsed_s=round(out["elapsed_s"], 1), holds=int(out["holds"]),
                      holds_per_s=round(out["holds"] / max(out["elapsed_s"], 1e-9), 1),
                      candidates_per_s=round(len(unit["row"]) / max(out["elapsed_s"], 1e-9), 1))
        if done_units == 1:
            import subprocess

            used = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                                  capture_output=True, text=True).stdout
            mine = [line for line in used.splitlines() if line.split(",")[0].strip() == str(os.getpid())]
            report["gpu_memory"] = mine[0].split(",")[1].strip() if mine else "?"
            print(f"[FILTER] GPU memory of this worker: {report['gpu_memory']}", flush=True)
        (d / "summary.json").write_text(json.dumps(report, indent=1))
        os.rename(unit_path, q / "done" / unit_path.name)
        print(f"[FILTER] {name}: {report['accepted']}/{report['candidates']} accepted, {out['holds']} holds in "
              f"{out['elapsed_s']:.0f} s ({report['holds_per_s']} holds/s)", flush=True)
    torch.cuda.synchronize()


def summary(unit: dict, out: dict) -> dict:
    causes = list(out["reject_causes"])
    sus = out["suspended"]
    acc = out["accepted"]
    usable = out["rung"] != start_bins.NO_RUNG
    return {"candidates": int(len(acc)), "accepted": int(acc.sum()),
            "rejected_by_cause": {c: int((out["reject"] == j).sum()) for j, c in enumerate(causes)},
            "suspended": int(sus.sum()), "suspended_accepted": int((sus & acc).sum()),
            "suspended_usable_per_cell": usable[sus].sum(0).tolist(),
            "on_table_accepted": int((~sus & acc).sum()), "on_table": int((~sus).sum())}


# ------------------------------------------------------------------------------------------------------------ merge


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype.kind != b.dtype.kind:
        return False
    return bool(np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))


def read_units(q: Path, output_dir: Path) -> tuple[list[dict], list[dict], list[str], dict]:
    """Every unit of the queue's manifest, each output exactly once and bound to its inputs (Codex p3b2 High 4): its
    queued columns as held equal to the queued unit's, the queued units equal to the manifest's pair file at their
    rows and together exactly the manifest's rows, one set of settings (run_settings) and one contact row list over all
    units; no output without a queued unit (a stale or foreign output refuses the merge). Returns the parts, the unit
    reports, the row names and the settings."""
    left = list((q / "todo").glob("*.txt")) + list((q / "running").glob("*.txt"))
    if left:
        raise SystemExit(f"{len(left)} units not done")
    made = json.loads((q / ".made").read_text())
    names = [f"u{k:04d}" for k in range(int(made["units"]))]
    found = sorted(p.name for p in output_dir.glob("u*") if p.is_dir())
    if found != names:
        raise SystemExit(f"outputs {found[:3]}... do not match the queue's {len(names)} units {names[:3]}...")
    keys = GROUP_KEYS + ("kind", "lift_m", "accepted", "reject", "suspended", "row", "rung", "avail", "scales",
                         "best_rung", "closeness", "force_rule_1126") + FLAG_KEYS
    with np.load(made["pairs"], allow_pickle=False) as data:
        pairs = {k: np.asarray(data[k]) for k in COLUMNS}
    parts, reports, row_names, settings = [], [], set(), set()
    for name in names:
        with np.load(q / "units" / f"{name}.npz", allow_pickle=False) as data:
            queued = {k: np.asarray(data[k]) for k in data.files}
        if set(queued) != {"row", *COLUMNS} or not all(_same(queued[k], pairs[k][queued["row"]]) for k in COLUMNS):
            raise SystemExit(f"{name}: the queued unit is not the manifest's pair file at its rows")
        with np.load(output_dir / name / "hold.npz", allow_pickle=False) as data:
            held = {k[len("queued_"):]: np.asarray(data[k]) for k in data.files if k.startswith("queued_")}
            part = {k: np.asarray(data[k]) for k in keys}
            row_names.add(tuple(str(b) for b in data["row_names"]))
            settings.add(str(data["settings"]))
        if set(held) != set(queued) or not all(_same(held[k], queued[k]) for k in queued):
            raise SystemExit(f"{name}: the output was held on other inputs than the queued unit")
        if not np.array_equal(part["row"], queued["row"]):
            raise SystemExit(f"{name}: the output's rows are not the queued unit's")
        parts.append(part)
        reports.append(json.loads((output_dir / name / "summary.json").read_text()))
    if len(settings) != 1:
        raise SystemExit(f"the units were held with different settings: {sorted(settings)}")
    if len(row_names) != 1:
        raise SystemExit("the units were held on different contact row lists")
    rows = np.concatenate([p["row"] for p in parts])
    if len(np.unique(rows)) != len(rows):
        raise SystemExit("a pair row is in two units")
    if len(rows) != int(made["rows"]):
        raise SystemExit(f"the units hold {len(rows)} rows, the manifest {made['rows']}")
    return parts, reports, list(row_names.pop()), json.loads(settings.pop())


def group_rungs(gid: np.ndarray, G: int, avail: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The (target, orientation, level) groups' shared rungs (G, B) (NO_RUNG: none) and the kept held cells (n,), from
    the held cells' usable (cell, rung) entries ``avail`` (n, B, K). Per physics cell the rung at which the most of the
    group's held cells are usable, the smallest such (Codex p3b2 Medium 9); a held cell is kept when it is usable at its
    group's rung in every physics cell where the group has one. A group with rungs but no kept cell drops the rung of
    its physics cell with the fewest usable held cells (the smallest cell index on a tie) and is checked again (at most
    B rounds). With one held cell per group (the representatives) the rungs are the cell's own smallest ones."""
    n, B, K = avail.shape
    counts = np.zeros((G, B, K), np.int64)
    np.add.at(counts, gid, avail.astype(np.int64))
    rung = np.where(counts.max(-1) > 0, counts.argmax(-1), start_bins.NO_RUNG)
    for _ in range(B):  # the physics cells: a fixed small count
        has = rung != start_bins.NO_RUNG
        at = np.minimum(rung, K - 1)[gid]  # (n, B)
        usable = avail[np.arange(n)[:, None], np.arange(B)[None], at] | ~has[gid]
        kept = usable.all(1) & has[gid].any(1)
        group_kept = np.zeros(G, bool)
        np.logical_or.at(group_kept, gid, kept)
        stuck = np.flatnonzero(has.any(1) & ~group_kept)
        if not len(stuck):
            break
        support = np.take_along_axis(counts[stuck], np.minimum(rung[stuck], K - 1)[..., None], -1)[..., 0]
        support = np.where(has[stuck], support, np.iinfo(np.int64).max)
        rung[stuck, support.argmin(1)] = start_bins.NO_RUNG
    return rung.astype(np.uint8), kept


def merge(args) -> None:
    """The fold's inputs from the units (module docstring). A (target, orientation, level) group's held cells share one
    rung per physics cell (group_rungs); a held cell is kept when usable at them, an accepted cell that is not is
    dropped with the cause group_rung. A group without a kept cell is rejected whole (``cell`` -1), the IK list when
    none of its cells had an arm solution; a held cell that is not kept in a kept group is rejected by itself.
    ``--siblings``: the units hold sibling cells of dropped groups (near_siblings.py): the kept cells are the keep list.
    Every kept group gets one rung row (0 in every cell on the table, at least one rung when held up)."""
    from manipulation.tasks.kestrel.core.mdp.arm_starts import feedforward_metadata

    q = args.queue
    parts, reports, row_names, settings = read_units(q, args.output_dir)
    allh = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.argsort(allh["row"], kind="stable")
    allh = {k: v[order] for k, v in allh.items()}
    n = len(allh["row"])
    group = np.stack([allh[k].astype(np.int64) for k in GROUP_KEYS[:3]], 1)
    keys, gid = np.unique(group, axis=0, return_inverse=True)
    gid = gid.reshape(-1)
    G = len(keys)
    rung, kept = group_rungs(gid, G, allh["avail"])
    group_kept = np.zeros(G, bool)
    np.logical_or.at(group_kept, gid, kept)
    reject = np.where(kept, -1, np.where(allh["accepted"], CAUSES.index("group_rung"), allh["reject"]))
    ik_row = reject == CAUSES.index("ik_fallback")
    group_all_ik = np.ones(G, bool)
    np.logical_and.at(group_all_ik, gid, ik_row)
    lift = np.zeros(G)
    np.maximum.at(lift, gid, allh["lift_m"])
    usable = rung != start_bins.NO_RUNG
    if not (usable[group_kept].any(1).all() and (rung[group_kept & (lift <= 0)] == 0).all()
            and not usable[~group_kept].any()):
        raise SystemExit("a kept group without its rungs (0 on the table, one held up) or a dropped one with one")
    m = args.merged
    m.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(m / "all_hold.npz", **allh, accepted_shared=kept, rung_shared=rung[gid],
                        reject_shared=reject, reject_causes=np.array(CAUSES))
    cols = {k: allh[k].astype(np.int64) for k in GROUP_KEYS}
    whole = ~group_kept
    cell_reject = group_kept[gid] & ~kept
    for name, groups, cells in (("physics_rejects.npz", whole & ~group_all_ik, cell_reject & ~ik_row),
                                ("ik_rejects.npz", whole & group_all_ik, cell_reject & ik_row)):
        np.savez(m / name, target_id=np.concatenate([keys[groups, 0], cols["target_id"][cells]]),
                 orientation=np.concatenate([keys[groups, 1], cols["orientation"][cells]]),
                 level=np.concatenate([keys[groups, 2], cols["level"][cells]]),
                 cell=np.concatenate([np.full(int(groups.sum()), -1, np.int64), cols["cell"][cells]]))
    np.savez(m / "keep_cells.npz", **{k: cols[k][kept] for k in GROUP_KEYS})
    # fold_arm_start_rejects.py --feedforward ladder=<this>: one rung row per kept (target, orientation, level) group,
    # with the ladder and the physics cells it was held at.
    ff = feedforward_metadata(settings["mass_model"], settings["ladder"])
    np.savez(m / "feedforward_rungs.npz", target_id=keys[group_kept, 0], orientation=keys[group_kept, 1],
             level=keys[group_kept, 2], rung=rung[group_kept], ladder=np.asarray(ff["feedforward_ladder"], np.float32),
             start_bins=np.array(json.dumps(ff["start_bins"], sort_keys=True)))
    # The review flags of every kept cell at its group's largest rung (user 12-18: recheck the flagged rows after the
    # Newton references land); never read by the fold.
    rows = np.flatnonzero(kept)
    top = np.where(usable, rung, 0).max(1)[gid[rows]].astype(np.int64)
    flag = {k: allh[k][rows, top] for k in FLAG_KEYS + ("force_rule_1126",)}
    row = flag["review_row"]
    np.savez(m / "review_flags.npz", **{k: cols[k][kept] for k in GROUP_KEYS}, row=allh["row"][kept],
             suspended=allh["suspended"][kept], rung=top, **flag,
             review_row_name=np.where(row >= 0, np.asarray(row_names, dtype=str)[np.maximum(row, 0)], ""),
             review_kinds=np.array(REVIEW_KINDS), review_sides=np.array(REVIEW_SIDES))
    sus = allh["suspended"]
    held_up = group_kept & (lift > 0)
    report = {"candidates": int(n), "groups": int(G), "kept_groups": int(group_kept.sum()),
              "kept_cells": int(kept.sum()),
              "rejected_groups": int(whole.sum()), "ik_rejected_groups": int((whole & group_all_ik).sum()),
              "rejected_cells_in_kept_groups": int(cell_reject.sum()),
              "rejected_by_cause": {c: int((reject == j).sum()) for j, c in enumerate(CAUSES)},
              "suspended": int(sus.sum()), "suspended_kept": int((sus & kept).sum()),
              "held_up_groups": int((lift > 0).sum()), "held_up_groups_kept": int(held_up.sum()),
              "held_up_groups_usable_per_cell": usable[lift > 0].sum(0).tolist(),
              "held_up_rung_counts_per_cell": [{str(float(settings["ladder"][r])): int(c) for r, c in zip(
                  *np.unique(rung[held_up & usable[:, b], b], return_counts=True))} for b in range(rung.shape[1])],
              "suspended_kept_review": int((flag["review"] & allh["suspended"][kept]).sum()),
              "suspended_kept_low_margin": int((flag["low_margin"] & allh["suspended"][kept]).sum()),
              "suspended_kept_old_rule_reject": int((flag["force_rule_1126"] & allh["suspended"][kept]).sum()),
              "settings": settings}
    report["holds"] = int(sum(u["holds"] for u in reports))
    report["unit_elapsed_s"] = round(sum(u["elapsed_s"] for u in reports), 1)
    (m / "summary.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("split")
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--queue", type=Path, required=True)
    p.add_argument("--rows-per-unit", type=int, default=8000,
                   help="pair rows per work unit (a held-up row holds rungs x points, an on-table row 2: several full batches)")
    p.add_argument("--targets", type=int, nargs="*", default=None)
    p.add_argument("--target-stride", type=int, default=0, help="every k-th target id of the pair file (a dry run)")
    p.add_argument("--target-count", type=int, default=None)
    p = sub.add_parser("work")
    p.add_argument("--target-set", required=True)
    p.add_argument("--queue", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dataset", type=Path, default=None)
    p.add_argument("--worlds", type=int, default=4096)
    p.add_argument("--ladder", type=float, nargs="+", default=list(start_bins.FEEDFORWARD_LADDER))
    p.add_argument("--probe", action="store_true", help="also hold the probe points (a trial; recorded only)")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--max-units", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("merge")
    p.add_argument("--queue", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--merged", type=Path, required=True)
    p.add_argument("--siblings", action="store_true", help="the units hold sibling cells (one rung row per group)")
    args = parser.parse_args()
    if args.cmd == "work":
        # The ladder as held (float32, the reset path's scale): distinct, ascending from 0, finite, rungs below NO_RUNG.
        ladder = np.asarray(args.ladder, np.float32)
        if not (np.isfinite(ladder).all() and ladder[0] == 0.0 and (np.diff(ladder) > 0.0).all()
                and len(ladder) <= start_bins.NO_RUNG):
            parser.error("--ladder: distinct finite float32 scales in ascending order from 0 (the on-table starts hold "
                         "at 0)")
        if args.worlds <= 0:
            parser.error("--worlds must be positive")
    if args.cmd == "split" and args.rows_per_unit <= 0:
        parser.error("--rows-per-unit must be positive")
    {"split": split, "work": work, "merge": merge}[args.cmd](args)


if __name__ == "__main__":
    main()

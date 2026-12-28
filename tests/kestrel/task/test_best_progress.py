"""The best-so-far shaping of Kestrel (task/guidance/best_progress.py; the user 11-27): the Warp kernel
against its torch reference bit for bit, the bookkeeping (pending first values, new bests only, no refund, gate close
and reopen, the new-high rebase and its settlement, the install, NaN and halted values, the memory coupling, the
two-way levels - the contact hold and the approach excess -), the arms' gates on the real
layouts, the guidance window, ladder B's install at A0's confirmation, and the hand/object safety kernel (object_safety.py) against its reference with the backstop and the soft
cost. Warp's CPU device, and CUDA where present for the kernel-reference test."""

import math
from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.core.kernels.warp_math import f32, reciprocal_f32
from manipulation.tasks.kestrel.task.guidance import best_progress as bp
from manipulation.tasks.kestrel.task.safety import object_safety as osafe
from manipulation.tasks.kestrel.task.guidance.contact_memory import BACKGROUND
from manipulation.tasks.kestrel.task.guidance.hand_nodes import NODE_COUNT
from manipulation.tasks.kestrel.task.course.ladder import ladder_layout
from manipulation.tasks.kestrel.task.course.tolerances import GOAL_FINAL_POSITION_M
from manipulation.tasks.kestrel.task.metrics import PROGRESS_TERMS
from manipulation.tasks.kestrel.task.guidance.reference_guidance import (DISTAL_NODE_COLUMNS,
                                                                          KernelLaunch, RECALL_LENGTH_M)
from manipulation.tasks.kestrel.task.state.task_state import (KestrelTaskStateCfg,
                                                               course_tolerance_bounds)

Q, T = len(bp.QUANTITIES), len(bp.TERMS)
DT = 1.0 / 60.0
# The ladder-B rates of arm T (the user 12-21: every one twice its earlier value, the ladder-A rates unchanged).
B_RATE = {q.name: bp.rates_of(q, "T")[1] for q in bp.QUANTITIES}
INV_DT = reciprocal_f32(DT)
INV_HOLD = reciprocal_f32(48)
GRAVITY = f32(9.81)
ALLOWANCE = f32(5.0)
LENGTH = f32(RECALL_LENGTH_M)
TARGETS = torch.tensor([11, 22, 33, 44], dtype=torch.int64)
# The recall table: per target 7 rows (finger, validated); 33 has one validated finger only (uncovered).
ROW_FINGERS = torch.tensor([[0, 0, 1, -1, 2, 2, 4], [0, 1, 2, 3, 4, 1, 3], [0, 0, 0, 1, -1, 1, 2],
                            [1, 3, 3, 1, 4, 0, -1]], dtype=torch.int32)
ROW_VALID = torch.tensor([[1, 1, 1, 0, 0, 1, 0], [1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0, 0],
                          [1, 1, 0, 1, 0, 0, 0]], dtype=torch.bool)
COVERED = torch.tensor([True, True, False, True])
# The validated reference fingers per target (reference_finger_table: a finger with a validated row): 11 {0, 1, 2},
# 22 every finger, 33 {0} (uncovered: every finger counts), 44 {1, 3}.
REFERENCE_FINGERS = torch.stack([((ROW_FINGERS[t][ROW_VALID[t]][:, None] == torch.arange(5)).any(0))
                                 for t in range(len(TARGETS))])
# _best_progress_step's argument positions.
NAMES = ("install", "include", "level", "confirmed", "delta_h", "row_gates", "coupled_rows", "drop", "severe",
         "excessive", "failed", "valid", "palm", "rotation", "goals", "target_ids", "covered", "recall_active",
         "recall_d", "recall_dn", "row_fingers", "row_valid", "signature", "score", "score_valid", "length", "angle",
         "distal", "chain", "start", "joint_rms", "joint_max", "clearance", "on_table_limit", "approach_angle", "cone",
         "reference_height", "goal_pose", "object_pose", "object_slot", "object_centroid", "origins", "table_height", "exposure_targets",
         "palm_position_ref", "palm_quaternion_ref", "exposure_palm", "palm_weights", "exposure_fingers",
         "finger_weights", "slot_grasp", "per_finger",
         "object_distance", "lift_started", "goal_started", "held", "qualified", "s2_run",
         "inverse_hold", "pad_best", "goal_armed", "clear_position", "clear_rotation", "goal_origin", "goal_funded", "goal_paid",
         "a0_run",
         "a0_row",
         "a0_hold", "inverse_a0_hold",
         "table_force", "body_mass",
         "gravity", "allowance", "kept_value", "kept_active",
         "rates", "lower", "terms", "coupled_q", "frozen_q", "while_depth_q", "resets_q", "two_way_q", "frontier_q", "frontier_row",
         "frontier_entered", "interval_max", "final_position", "final_rotation", "final_way", "final_angle",
         "start_q", "family_q", "switch_row", "switch_q", "supported", "new_high", "row_hold", "history", "history_count",
         "region_rows", "support_rows", "region_rate", "inverse_region_x", "inverse_region_y",
         "set_column",
         "background", "inverse_dt", "best", "gap", "rate", "episode", "slack", "shadow", "repaid",
         "critic")
I = {name: i for i, name in enumerate(NAMES)}
OUTPUTS = tuple(I[name] for name in ("best", "gap", "rate", "episode", "slack", "shadow", "repaid", "critic", "start",
                                      "pad_best", "goal_armed", "goal_origin", "goal_funded", "goal_paid",
                                      "history", "history_count", "frontier_entered"))
# The critic's set column of each quantity (BestProgress.set_column; -1 for a family member) and its family (-1 scalar).
SCALARS = [q.name for q in bp.QUANTITIES if not q.family]
SET = torch.tensor([2 * Q + SCALARS.index(q.name) if not q.family else -1 for q in bp.QUANTITIES], dtype=torch.int32)
FAMILY = torch.tensor([bp.FAMILIES.index(q.family) if q.family else -1 for q in bp.QUANTITIES], dtype=torch.int32)
C = len(bp.CRITIC_COLUMNS)
# The final hold's palm and pad limits (B10's row of layout T): 2 cm, 10 deg, 2 cm, 25 deg.
FINAL = tuple(f32(value) for value in (0.02, math.radians(10.0), 0.02, math.radians(25.0)))
# Interval maxima inside and outside the final tolerance.
INSIDE = torch.tensor([[0.01, 0.1, 0.01, 0.2]])
OUTSIDE = torch.tensor([[0.03, 0.1, 0.01, 0.2]])
# The exposure tables of _state: targets 11, 22, 44 (33 unknown: NaN exposure), two grasps, P points per finger.
P, S = 8, 6


def _layout(name):
    return ladder_layout(name, course_tolerance_bounds(KestrelTaskStateCfg()))


def _tables(arm):
    layout = _layout(bp.ARMS[arm]["layout"])
    return layout, bp.guidance_rows(layout, arm, "cpu")


def _clearances(n, rng):
    """(n,) object clearances [m]: about half on the table (-1 .. 1 cm), the rest lifted (to 20 cm)."""
    return torch.where(torch.rand(n, generator=rng) < 0.5, 0.02 * torch.rand(n, generator=rng) - 0.01,
                       0.2 * torch.rand(n, generator=rng))


def _goals(pose, rng):
    """Goal poses up to 20 cm from the object poses ``pose`` per axis, half of them not turned."""
    n = len(pose)
    turned = torch.nn.functional.normalize(torch.randn(n, 4, generator=rng), dim=-1)
    straight = torch.rand(n, 1, generator=rng) < 0.5
    return torch.cat((pose[:, :3] + 0.4 * torch.rand(n, 3, generator=rng) - 0.2, torch.where(straight, pose[:, 3:], turned)), -1)


def _state(n, rng, arm="T"):
    """A full argument list of _best_progress_step (step mode) with random finite values, every row of the arm's
    layout and pending / finite bests."""
    layout, rows = _tables(arm)
    K = len(layout.rows)
    goals = TARGETS[torch.randint(0, 4, (n,), generator=rng)]
    goals[0] = 99
    angle = math.pi * torch.rand(n, NODE_COUNT, generator=rng)
    pose = torch.zeros(n, 7)
    pose[:, :3] = 0.1 * torch.rand(n, 3, generator=rng)
    # Random orientations (not all unit: the exposure normalizes), one degenerate.
    pose[:, 3:] = torch.randn(n, 4, generator=rng) * (0.5 + torch.rand(n, 1, generator=rng))
    pose[1:2, 3:] = 0.0
    start = 0.2 * torch.rand(n, 10, generator=rng)
    start[torch.rand(n, generator=rng) < 0.3, :5] = float("nan")
    start[torch.rand(n, generator=rng) < 0.3, 5:] = float("nan")
    best = torch.rand(n, Q, generator=rng)
    best[torch.rand(n, Q, generator=rng) < 0.2] = float("nan")
    level = torch.randint(1, K + 1, (n,), generator=rng)

    def bits(p):
        return torch.rand(n, generator=rng) < p

    values = {
        "install": 0, "include": torch.zeros(n, dtype=torch.bool), "level": level, "confirmed": level - 1,
        "delta_h": torch.minimum(torch.randint(0, 3, (n,), generator=rng), level - 1),
        "row_gates": rows["row_gates"], "coupled_rows": rows["coupled_rows"],
        "drop": bits(0.05), "severe": torch.zeros(n, dtype=torch.bool), "excessive": torch.zeros(n, dtype=torch.bool),
        "failed": bits(0.05), "valid": ~bits(0.05), "palm": 0.3 * torch.rand(n, generator=rng),
        "rotation": math.pi * torch.rand(n, generator=rng),
        "goals": goals, "target_ids": TARGETS, "covered": COVERED,
        "recall_active": bits(0.8).to(torch.int32),
        "recall_d": 0.05 * torch.rand(n, ROW_FINGERS.shape[1], generator=rng),
        "recall_dn": 0.05 * torch.rand(n, ROW_FINGERS.shape[1], generator=rng), "row_fingers": ROW_FINGERS,
        "row_valid": ROW_VALID, "signature": torch.rand(n, 5, generator=rng) < 0.5,
        "score": 2.0 * torch.rand(n, 5, generator=rng) - 1.0, "score_valid": torch.rand(n, 5, generator=rng) < 0.8,
        "length": LENGTH, "angle": angle,
        "distal": torch.tensor(DISTAL_NODE_COLUMNS, dtype=torch.int32),
        "chain": 0.2 * torch.rand(n, 5, generator=rng), "start": start,
        "joint_rms": torch.rand(n, generator=rng), "joint_max": torch.rand(n, generator=rng),

        # The clearance: about half on the table, the rest lifted.
        "clearance": _clearances(n, rng), "goal_pose": _goals(pose, rng),
        "object_pose": pose, "object_slot": (torch.arange(n) % 5).int(), "object_centroid": torch.zeros(5, 3), "origins": 0.02 * torch.randn(n, 3, generator=rng), "table_height": f32(0.01),
        "exposure_targets": torch.tensor([11, 22, 44], dtype=torch.int64),
        "palm_position_ref": 0.05 * torch.randn(3, 3, generator=rng),
        "palm_quaternion_ref": torch.nn.functional.normalize(torch.randn(3, 4, generator=rng), dim=-1),
        "exposure_palm": 0.1 * torch.randn(S, 3, generator=rng),
        "palm_weights": torch.randint(1, 9, (S,), generator=rng, dtype=torch.int32),
        "exposure_fingers": 0.1 * torch.randn(2 * 5 * P, 3, generator=rng),
        "finger_weights": torch.randint(1, 9, (5 * P,), generator=rng, dtype=torch.int32),
        "slot_grasp": torch.tensor([0, 1, 0], dtype=torch.int32), "per_finger": P,
        "object_distance": 0.3 * torch.rand(n, 5, generator=rng),
        "lift_started": bits(0.5), "goal_started": torch.zeros(n, dtype=torch.bool), "held": bits(0.8), "qualified": bits(0.5),
        "s2_run": torch.randint(0, 49, (n,), generator=rng), "inverse_hold": INV_HOLD,
        "table_force": 6.0 * torch.rand(n, generator=rng), "body_mass": 0.1 + torch.rand(n, 3, generator=rng),
        "gravity": GRAVITY, "allowance": ALLOWANCE,
        "kept_value": torch.rand(n, generator=rng), "kept_active": bits(0.5).to(torch.int32),
        "rates": rows["rates"], "lower": torch.tensor([q.lower for q in bp.QUANTITIES]),
        "terms": torch.tensor([bp.TERMS.index(q.term) for q in bp.QUANTITIES], dtype=torch.int32),
        "coupled_q": torch.tensor([q.coupled for q in bp.QUANTITIES]),
        "frozen_q": torch.tensor([q.frozen_off_table for q in bp.QUANTITIES]),
        "while_depth_q": torch.tensor([q.while_live_depth for q in bp.QUANTITIES]),
        "resets_q": torch.tensor([q.resets for q in bp.QUANTITIES]),
        "two_way_q": torch.tensor([q.two_way for q in bp.QUANTITIES]),
        "frontier_q": torch.tensor([q.frontier_two_way for q in bp.QUANTITIES]),
        "frontier_row": int(layout.final_hold_row) - 1, "start_q": rows["start_gates"],
        # The frontier's first entry (the user 12-07): B10's palm and pad limits.
        **dict(zip(("final_position", "final_rotation", "final_way", "final_angle"), FINAL)),
        "family_q": FAMILY, "switch_row": layout.reach_row, "switch_q": rows["switch_q"],
        "set_column": SET, "background": f32(BACKGROUND), "inverse_dt": INV_DT, "best": best,
        "gap": torch.zeros(n, Q), "rate": torch.zeros(n, T), "episode": torch.zeros(n, T), "slack": torch.zeros(n, T),
        "repaid": torch.zeros(n, T), "critic": torch.zeros(n, C)}
    # The shadow records: the real ones, a third of them apart (a reset's history), drawn after the bests.
    shadow = best.clone()
    apart = torch.rand(n, Q, generator=rng) < 0.3
    shadow[apart] = shadow[apart] + 0.05
    values["shadow"] = shadow
    # Layout R (the user 11-29): the support, a new episode high with its hold window over the value ring.
    history = torch.rand(n, 60, Q, generator=rng)
    history[torch.rand(n, 60, Q, generator=rng) < 0.1] = float("nan")
    row_hold = torch.full((K,), 12, dtype=torch.int64)
    values.update(supported=bits(0.85), new_high=bits(0.25), row_hold=row_hold, history=history,
                  history_count=torch.randint(0, 200, (n,), generator=rng))
    values["object_distance"][bits(0.05), 2] = float("nan")
    values["object_distance"][bits(0.2), 0] = 0.0                       # a loaded pad
    # A0's pad reach records (-1 pending) and A0's run (the contact hold's A0 valuation), drawn last.
    pad_best = 0.2 * torch.rand(n, 2, generator=rng)
    pad_best[torch.rand(n, 2, generator=rng) < 0.3] = -1.0
    values.update(pad_best=pad_best, a0_run=torch.randint(0, 15, (n,), generator=rng), a0_row=0, a0_hold=12,
                  inverse_a0_hold=reciprocal_f32(12))
    # The table region level (the user 11-30): the object's xy over the whole table and beyond (drawn last).
    # The table region level over the guidance window (layout T's arm).
    values.update(region_rows=torch.tensor([k < layout.guidance_window_end for k in range(K)]),
                  support_rows=torch.tensor([k < layout.lift_row - 1 for k in range(K)]),
                  region_rate=f32(bp.TABLE_REGION_RATE),
                  inverse_region_x=reciprocal_f32(bp.TABLE_REGION_HALF_AXES_M[0]),
                  inverse_region_y=reciprocal_f32(bp.TABLE_REGION_HALF_AXES_M[1]))
    values["object_pose"][:, :2] = 0.8 * torch.rand(n, 2, generator=rng) - 0.4
    # The hold-break claw-backs of the goal's two errors (drawn last): their arming, origins and funded levels; a tenth of the
    # lanes start the goal's records now.
    unit = torch.tensor([0.4, math.pi])
    values.update(goal_armed=torch.rand(n, 2, generator=rng) < 0.5, clear_position=f32(bp.GOAL_CLEAR_M),
                  clear_rotation=f32(bp.GOAL_CLEAR_RAD), goal_started=bits(0.1),
                  goal_origin=torch.where(torch.rand(n, 2, generator=rng) < 0.5, unit * torch.rand(n, 2, generator=rng),
                                          float("nan")),
                  goal_funded=0.5 * unit * torch.rand(n, 2, generator=rng), goal_paid=10.0 * torch.rand(n, 2, generator=rng))
    # The approach angle theta (link8's +z from straight down; the two-way approach excess beyond the 90 deg cone, the
    # user 12-02): 0 .. 180 deg, a few at the cone exactly and non-finite (drawn last).
    approach = math.pi * torch.rand(n, generator=rng)
    approach[bits(0.03)] = f32(bp.APPROACH_CONE_RAD)
    approach[bits(0.03)] = float("nan")
    values.update(on_table_limit=bp.ON_TABLE_CLEARANCE_F32, approach_angle=approach, cone=f32(bp.APPROACH_CONE_RAD))
    # The reference hand's lowest point h over the table top (the two-way live depth max(0, -h), the user 12-03): -5 ..
    # +5 cm, a few exactly 0 and non-finite (drawn last).
    height = 0.1 * (torch.rand(n, generator=rng) - 0.5)
    height[bits(0.03)] = 0.0
    height[bits(0.03)] = float("nan")
    values.update(reference_height=height)
    # The step's interval maxima: about 40 % of the lanes inside the final tolerance, the rest up to 2.5 times it, a few
    # NaN; the frontier's latch set on a third (drawn last).
    limits = torch.tensor(FINAL)
    inside = bits(0.4)[:, None]
    interval = limits * torch.where(inside, torch.rand(n, 4, generator=rng), 2.5 * torch.rand(n, 4, generator=rng))
    interval[torch.rand(n, 4, generator=rng) < 0.02] = float("nan")
    values.update(interval_max=interval, frontier_entered=bits(0.3))
    # The live depth's level L on the depth's own scale (0 .. 5 cm) on half the lanes, so burying is charged somewhere
    # (drawn last).
    live = bp.QUANTITY_NAMES.index("live_depth")
    values["best"][:, live] = torch.where(bits(0.5), 0.05 * torch.rand(n, generator=rng), values["best"][:, live])
    assert len(NAMES) == 117
    return [values[name] for name in NAMES]


def _run(args, kernel=True, device="cpu"):
    a = [x.clone().to(device) if isinstance(x, torch.Tensor) else x for x in args]
    if kernel:
        KernelLaunch(bp._best_progress_step, device)(a[I["level"]].shape[0], a)
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize()
    else:
        bp.best_progress_reference(*a)
    return a


def test_the_quantity_table_and_the_reader_terms_agree():
    """Layout T (the user 11-30 / 12-02): 25 quantities, each with one rate per phase (ladder A: A0; ladder B after
    it). Every ladder-B rate doubled 12-21 (the user, with the B rows' payments). The finger families pay only in
    ladder B - 4.8 / m per finger and 48 / m the worst record (the chains), 0.96 / rad and 4.8 / rad (the pads), higher
    better, coupled, on the finger rows -, the joints 0.2; the palm toward the reference 37.5 / m (A) and 75 / m (B) and
    its rotation 4 / 8 / rad in both ladders (the user 11-30: arm R-noobj's palm guidance,
    "A档是不带手指的好一点，别用直线"), A0's two pad-reach records 7.5 / m each (the user 11-30); A0's confirmation
    installs exactly the ladder-B terms (rate 0 in A, positive on a ladder-B table row); no plain recall; the object's
    position and rotation errors from its goal, best-so-far on the lift rows, at ladder B's palm rates; of the reachability
    guidance only the approach angle, as a two-way level beyond 90 deg at 20 / rad in both ladders (the user 12-02); no lift
    certificate (C removed, 12-02); the critic 78 columns: the six seated exposures, then the two goal claw-backs' state."""
    fingers = ("thumb", "index", "middle", "ring", "pinky")
    assert len(bp.QUANTITIES) == 25 and bp.TERMS == PROGRESS_TERMS and bp.SHAPING_ARMS == ("T",)
    assert bp.TERMS[-1] == bp.TABLE_REGION_TERM and "lift_certificate" not in bp.TERMS
    assert not hasattr(bp, "LIFT_CERTIFICATE_TERM") and not hasattr(bp, "LIFT_CERTIFICATE_PAYMENT")
    assert "lift_height_level" not in bp.TERMS and "lift_success_bonus" not in bp.TERMS
    for family, first, rate, worst in (("chain", bp.CHAIN_QUANTITY, 4.8, 48.0), ("pad_angle", bp.PAD_QUANTITY, 0.96,
                                                                                   4.8)):
        members = bp.QUANTITIES[first:first + 6]
        assert [q.family for q in members] == [family] * 6
        assert [tuple(bp.rates_of(q, "T")) for q in members] == ([(0.0, pytest.approx(rate))] * 5
                                                                + [(0.0, pytest.approx(worst))])
        assert not any(q.lower for q in members) and all(q.coupled and q.gate == "finger_rows" for q in members)
    for name in ("rms", "max"):
        q = bp.QUANTITIES[bp.QUANTITY_NAMES.index(f"joint_error_{name}")]
        assert (bp.rates_of(q, "T"), q.lower) == ((0.0, 0.2), True)
    reach = [(q.name, bp.rates_of(q, "T"), q.term, q.gate, q.resets, q.lower) for q in bp.QUANTITIES if q.object_reach]
    assert reach == [(f"{pad}_pad_object_distance", (7.5, 0.0), "object_reach_progress", "a0_row", False, True)
                     for pad in ("thumb", "other")]
    assert bp.pays_object_reach("T") and "a0_row" in bp.GATE_START_RULES
    palm, rotation = bp.QUANTITIES[0], bp.QUANTITIES[1]
    assert bp.rates_of(palm, "T") == (37.5, 75.0) and bp.rates_of(rotation, "T") == (4.0, 8.0)
    for name in ("reference_recall_plain", "chain_progress_worst_reference",
                 "joint_error_rms_reference", "table_unloading"):
        assert name not in bp.QUANTITY_NAMES
    direction = bp.QUANTITIES[bp.QUANTITY_NAMES.index("reference_recall_direction")]
    assert (bp.rates_of(direction, "T"), direction.gate) == ((0.0, 8.0), "recall_rows")
    installed = [q.name for q, on in zip(bp.QUANTITIES, bp.guidance_rows(_layout("T"), "T", "cpu")["switch_q"]) if on]
    assert installed == ["reference_recall_direction",
                         *(q.name for q in bp.QUANTITIES if q.family), "joint_error_rms", "joint_error_max"]
    assert len(bp.CRITIC_COLUMNS) == 78 and bp.CRITIC_COLUMNS[-13:-7] == tuple(
        f"exposure_{name}" for name in (*fingers, "palm"))
    assert bp.CRITIC_COLUMNS[-7:] == (
        "claw_origin_object_goal_position", "claw_armed_object_goal_position", "claw_funded_object_goal_position",
        "claw_origin_object_goal_rotation", "claw_armed_object_goal_rotation", "claw_funded_object_goal_rotation",
        "frontier_entered")
    assert bp.CLAW_COLUMN == 71 and bp.ENTERED_COLUMN == 77
    assert all(q.gate in bp.GATE_RULES for q in bp.QUANTITIES)
    for name in ("seated_depth", "reach_duration", "reference_hold"):
        assert name not in bp.QUANTITY_NAMES
    assert not any(name.startswith(("seated_depth", "reach_duration", "reference_hold")) for name in bp.TERMS)
    rates = {q.name: bp.rates_of(q, "T") for q in bp.QUANTITIES}
    assert rates["contact_hold"] == (4.0, 8.0)
    assert bp.QUANTITY_NAMES[bp.GOAL_QUANTITIES] == ("object_goal_position", "object_goal_rotation")
    for name, rate, unit in (("object_goal_position", 75.0, "m"), ("object_goal_rotation", 8.0, "rad")):
        q = bp.QUANTITIES[bp.QUANTITY_NAMES.index(name)]
        assert (rates[name], q.term, q.gate, q.lower, q.resets, q.coupled, q.unit) == (
            (0.0, rate), "object_goal_progress", "from_lift_row", True, False, False, unit)
    assert [q.name for q in bp.QUANTITIES if q.two_way] == ["contact_hold"]
    depth = bp.QUANTITIES[bp.DEPTH_QUANTITY]
    assert (depth.name, rates["live_depth"], depth.term, depth.gate, depth.lower, depth.resets, depth.coupled,
            depth.unit) == ("live_depth", (80.0, 160.0), "depth_progress", "guidance_window", True, False, False, "m")
    assert "live_depth" not in installed and "seated_depth" not in bp.QUANTITY_NAMES
    approach = bp.QUANTITIES[bp.APPROACH_QUANTITY]
    assert (approach.name, rates["approach_excess"], approach.term, approach.gate, approach.lower, approach.resets,
            approach.coupled, approach.unit) == ("approach_excess", (20.0, 40.0), "approach_progress",
                                                 "guidance_window", True, True, False, "rad")
    assert bp.APPROACH_CONE_RAD == pytest.approx(math.radians(100.0)) and "approach_excess" not in installed


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA"))]


def test_a_failure_step_pays_nothing():
    """The user 11-30 (the out-of-bounds drop at a 5 mm centre and every failure: the failure step pays nothing; 81d5d2346
    of the sibling line): a fully failed random batch pays exactly 0 in every ledger term - the coupled finger payments
    included - kernel and torch reference alike."""
    for kernel in (True, False):
        args = _state(512, torch.Generator().manual_seed(9), "T")
        args[I["failed"]] = torch.ones(512, dtype=torch.bool)
        out = _run(args, kernel=kernel)
        assert torch.equal(out[I["rate"]], torch.zeros_like(out[I["rate"]])), kernel


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("arm,install", [("T", 0), ("T", 1)])
def test_the_kernel_equals_its_torch_reference_bit_for_bit(arm, install, device):
    rng = torch.Generator().manual_seed(3)
    args = _state(512, rng, arm)
    args[I["install"]] = install
    args[I["include"]] = torch.rand(512, generator=rng) < 0.5
    # NaN / infinite values: a recall row, a chain, a clearance, Xc, a score, a window, a force; an invalid pose's -inf
    # clearance.
    for name in ("recall_d", "recall_dn", "chain", "angle", "clearance", "score", "table_force", "object_distance"):
        args[I[name]][torch.rand(args[I[name]].shape, generator=rng) < 0.05] = float("nan")
    args[I["table_force"]][:3] = float("inf")
    args[I["clearance"]][3:6] = -float("inf")
    args[I["object_pose"]][6:9, 0] = float("nan")
    args[I["object_centroid"]] = 0.06 * torch.rand(5, 3, generator=rng) - 0.03
    fused, reference = _run(args, device=device), _run(args, kernel=False, device=device)
    for i in OUTPUTS:
        torch.testing.assert_close(fused[i], reference[i], atol=0, rtol=0, equal_nan=True)
    if not install:
        assert (fused[I["rate"]] > 0).any() and (fused[I["gap"]] > 0).any()
        # The table region level pays in the window and not beyond it, over the whole range of its quality.
        region = fused[I["rate"]][:, bp.TERMS.index(bp.TABLE_REGION_TERM)].cpu() * DT
        paid = region > 0
        assert paid.any() and (~paid).any() and (region[paid].max() > 0.9 * bp.TABLE_REGION_RATE)
        assert (region[paid].min() < 0.2 * bp.TABLE_REGION_RATE) and not paid[6:9].any()
        # The goal's errors pay somewhere and not everywhere; the approach excess and the live depth (records) pay
        # somewhere, the never-reset depth never charges.
        lift = fused[I["rate"]][:, bp.TERMS.index("object_goal_progress")].cpu()
        assert (lift > 0).any() and (lift == 0).any()
        approach = fused[I["rate"]][:, bp.TERMS.index("approach_progress")].cpu()
        assert (approach > 0).any() and (approach == 0).any()
        depth = fused[I["rate"]][:, bp.TERMS.index("depth_progress")].cpu()
        assert (depth > 0).any() and (depth == 0).any() and (depth >= 0).all()
        # A0's confirmation (the step-start h below A0, the confirmed rows at or beyond it) installs ladder B somewhere.
        start = args[I["confirmed"]] - args[I["delta_h"]]
        switching = (start < args[I["switch_row"]]) & (args[I["confirmed"]] >= args[I["switch_row"]]) & ~args[I["failed"]]
        assert switching.any()
    # The CPU's float32 result on the device is the CPU reference's too (the same operations, no contraction).
    if device != "cpu":
        cpu = _run(args, kernel=False)
        for i in OUTPUTS:
            torch.testing.assert_close(fused[i].cpu(), cpu[i], atol=0, rtol=0, equal_nan=True)


def _one(arm="T", row_name="A0"):
    """One environment at the named row of the arm's layout, every value finite and valid, nothing halted or failed,
    the covered target 22, every best pending."""
    layout, rows = _tables(arm)
    k = [row.name for row in layout.rows].index(row_name) + 1
    args = _state(1, torch.Generator().manual_seed(0), arm)
    args[I["level"]] = torch.tensor([k])
    args[I["confirmed"]], args[I["delta_h"]] = torch.tensor([k - 1]), torch.tensor([0])
    args[I["clearance"]] = torch.tensor([0.0])
    for name in ("drop", "failed", "lift_started", "qualified"):
        args[I[name]] = torch.zeros(1, dtype=torch.bool)
    args[I["valid"]] = torch.ones(1, dtype=torch.bool)
    args[I["held"]] = torch.ones(1, dtype=torch.bool)
    args[I["goals"]] = torch.tensor([22])
    # The approach within the 90 deg cone (no excess) and the reference hand above the table top (no depth).
    args[I["approach_angle"]] = torch.tensor([0.5])
    args[I["reference_height"]] = torch.tensor([0.01])
    args[I["best"]] = torch.full((1, Q), float("nan"))
    args[I["shadow"]] = torch.full((1, Q), float("nan"))
    args[I["start"]] = torch.full((1, 10), float("nan"))
    args[I["supported"]] = torch.ones(1, dtype=torch.bool)
    args[I["new_high"]] = torch.zeros(1, dtype=torch.bool)
    args[I["object_distance"]] = torch.full((1, 5), float("nan"))
    args[I["pad_best"]] = torch.full((1, 2), -1.0)
    args[I["goal_started"]] = torch.zeros(1, dtype=torch.bool)
    args[I["goal_armed"]] = torch.zeros(1, 2, dtype=torch.bool)
    args[I["goal_origin"]] = torch.full((1, 2), float("nan"))
    args[I["goal_funded"]], args[I["goal_paid"]] = torch.zeros(1, 2), torch.zeros(1, 2)
    args[I["a0_run"]] = torch.zeros(1, dtype=torch.long)
    # Outside the final tolerance, the frontier not entered (the first-entry tests set them).
    args[I["interval_max"]] = OUTSIDE.clone()
    args[I["frontier_entered"]] = torch.zeros(1, dtype=torch.bool)
    # The table region level pays every supported step (test_the_table_region_level): off here, so a step's total is
    # its quantities' payments.
    args[I["region_rate"]] = 0.0
    return args


def _step(args, **values):
    """Set the named inputs (palm=, rotation=, clearance=, height_target=, ...), run one kernel step in place, return
    the step's payment per term; a ``level`` without ``confirmed`` is the bound row of a step without a confirmation."""
    if "level" in values and "confirmed" not in values:
        values.update(confirmed=values["level"] - 1, delta_h=0)
    for name, value in values.items():
        args[I[name]] = torch.as_tensor([value], dtype=args[I[name]].dtype)
    KernelLaunch(bp._best_progress_step, "cpu")(1, args)
    return args[I["rate"]][0] * DT


def test_new_bests_pay_once_and_a_regress_pays_nothing():
    args = _one("T", "B0")
    palm = bp.TERMS.index("palm_progress")
    k = bp.rates_of(bp.QUANTITIES[0], "T")[1]
    assert _step(args, palm=0.30, rotation=1.0)[palm] == 0.0                   # pending: the first value, unpaid
    assert _step(args, palm=0.20, rotation=1.0)[palm] == pytest.approx(k * 0.10, rel=1e-5)    # row 1: no coupling
    assert _step(args, palm=0.25, rotation=1.0)[palm] == 0.0                   # a regress: nothing, no refund
    critic = args[I["critic"]][0]
    assert critic[0] == pytest.approx(0.05, rel=1e-4) and critic[Q] == pytest.approx(0.20) and critic[2 * Q] == 1.0
    assert _step(args, palm=0.22, rotation=1.0)[palm] == 0.0                   # back, still behind the best
    assert _step(args, palm=0.18, rotation=1.0)[palm] == pytest.approx(k * 0.02, rel=1e-4)
    assert args[I["episode"]][0, palm] == pytest.approx(k * 0.12, rel=1e-4)    # the episode's sum


def test_a_halt_a_nan_an_invalid_state_and_a_failure_pay_nothing():
    args = _one()
    _step(args, palm=0.30)
    best = args[I["best"]][0, 0].item()
    assert _step(args, palm=float("nan")).sum() == 0.0 and args[I["best"]][0, 0] == best
    assert _step(args, palm=0.10, drop=True).sum() == 0.0 and args[I["best"]][0, 0] == best
    assert _step(args, palm=0.10, drop=False, valid=False).sum() == 0.0 and args[I["best"]][0, 0] == best
    assert _step(args, palm=0.10, valid=True, failed=True).sum() == 0.0
    # An infinite force (a fault) is no hold value.
    hold = bp.QUANTITY_NAMES.index("contact_hold")
    args[I["best"]][0, hold] = float("nan")
    _step(args, failed=False, table_force=float("inf"))
    assert torch.isnan(args[I["best"]][0, hold])


def test_the_coupling_factor_scales_the_payment_on_the_coupled_rows_only():
    """The contact memory's coupling on the finger rows 8.2 .. 10.0 (layout A's coupled rows): without the memory's q
    the palm pays BACKGROUND of its rate (37.5 / m from 8.2 on), with it in full; the uncoupled rows before 8.1 pay in
    full either way."""
    args = _one("T", "B2")
    palm = bp.TERMS.index("palm_progress")
    k = bp.rates_of(bp.QUANTITIES[0], "T")[1]
    _step(args, palm=0.30, qualified=False)
    assert _step(args, palm=0.20, qualified=False)[palm] == pytest.approx(BACKGROUND * k * 0.10, rel=1e-4)
    assert _step(args, palm=0.10, qualified=True)[palm] == pytest.approx(k * 0.10, rel=1e-4)
    # The best moved in full at q = 0: the progress made without contact is not paid again.
    assert _step(args, palm=0.25, qualified=True)[palm] == 0.0
    args = _one("T", "B0")
    _step(args, palm=0.30, qualified=False)
    assert _step(args, palm=0.20, qualified=False)[palm] == pytest.approx(bp.rates_of(bp.QUANTITIES[0], "T")[1] * 0.10,
                                                                         rel=1e-4)


def _recall(args, d, dn=None, loaded=False, score=1.0):
    """Every recall row of the environment at plain distance ``d`` and point-normal distance ``dn`` (``d`` if None),
    evaluated this step; every finger ``loaded`` with the valid direction score ``score``."""
    width = ROW_FINGERS.shape[1]
    args[I["recall_active"]] = torch.ones(1, dtype=torch.int32)
    args[I["recall_d"]] = torch.full((1, width), d)
    args[I["recall_dn"]] = torch.full((1, width), d if dn is None else dn)
    args[I["signature"]] = torch.full((1, 5), loaded)
    args[I["score"]] = torch.full((1, 5), score)
    args[I["score_valid"]] = torch.ones(1, 5, dtype=torch.bool)


def test_a_closed_gate_follows_the_best_unpaid_so_a_reopening_pays_only_beyond_it():
    """The direction-aware recall pays from ladder B on (its rate 0 at A0 closes the gate); while closed its best follows
    unpaid, so the opening at B1 pays only beyond the best reached before it."""
    layout, _ = _tables("T")
    names = [row.name for row in layout.rows]
    direction = bp.QUANTITY_NAMES.index("reference_recall_direction")
    term = bp.TERMS.index("reference_recall_progress")
    args = _one("T", "A0")
    _recall(args, 0.01)                                     # 5 unloaded fingers at 1 cm: Q = 0.5 * 0.5
    assert _step(args, palm=0.30)[term] == 0.0
    assert args[I["best"]][0, direction] == pytest.approx(0.25)
    _recall(args, 0.0)                                      # closed: the better value moves the best unpaid
    assert _step(args, palm=0.30)[term] == 0.0 and args[I["best"]][0, direction] == pytest.approx(0.5)
    # Worse before the opening at 8.2, then back - nothing until beyond the best.
    _recall(args, 0.01)
    assert _step(args, level=names.index("B1") + 1, palm=0.30)[term] == 0.0
    assert args[I["gap"]][0, direction] == pytest.approx(0.25, rel=1e-5)
    _recall(args, 0.0)
    assert _step(args, palm=0.30)[term] == 0.0
    # Loaded fingers with agreeing directions: 0.5 + 0.25 * 1 * (1 + 1) = 1 at D = 0, paid at the ladder-B rate.
    _recall(args, 0.0, loaded=True, score=1.0)
    assert _step(args, palm=0.30)[term] == pytest.approx(B_RATE["reference_recall_direction"] * 0.5, rel=1e-5)


def test_the_recall_value_is_b3s_direction_aware_recall():
    """The kernel's Q (read as the installed best) equals B3's torch function (core/mdp/reference_contact.py:
    direction_reference_recall) on random rows, loads and direction scores, to float32 rounding (|diff| <= 1e-6; the
    kernel sums in finger order); an uncovered target, an inactive environment and a NaN row (either distance) have no
    value, a covered one below two present fingers none either (the table: 33 uncovered)."""
    from manipulation.tasks.kestrel.core.mdp.reference_contact import direction_reference_recall

    rng = torch.Generator().manual_seed(17)
    n = 256
    args = _state(n, rng, "T")
    args[I["install"]], args[I["include"]] = 1, torch.ones(n, dtype=torch.bool)
    args[I["drop"]] = torch.zeros(n, dtype=torch.bool)
    args[I["score"]][torch.rand(n, 5, generator=rng) < 0.1] = float("nan")
    args[I["recall_dn"]][5, 1] = float("nan")
    args[I["recall_d"]][6, 2] = float("nan")
    fused = _run(args)
    reference = _run(args, kernel=False)
    torch.testing.assert_close(fused[I["best"]], reference[I["best"]], atol=0, rtol=0, equal_nan=True)
    best = fused[I["best"]]
    slots = torch.searchsorted(TARGETS, args[I["goals"]]).clamp(max=3)
    known = TARGETS[slots] == args[I["goals"]]
    rows = slots.clamp(max=3)
    lengths = torch.full((n,), LENGTH)
    fingers, valid = ROW_FINGERS[rows].long(), ROW_VALID[rows]
    q = direction_reference_recall(args[I["recall_dn"]], fingers, valid, args[I["signature"]], args[I["score"]],
                                   args[I["score_valid"]], lengths)
    ok = known & COVERED[rows] & (args[I["recall_active"]] != 0)
    present = valid & (fingers >= 0)
    ok[5] = False
    ok[6] = ok[6] & ~bool(present[6, 2])
    column = bp.QUANTITY_NAMES.index("reference_recall_direction")
    torch.testing.assert_close(best[ok, column], q[ok], atol=1e-6, rtol=0)
    assert torch.isnan(best[~ok, column]).all() and ok.sum() > 100


def test_the_finger_quantities_track_before_their_rows_so_an_opened_hand_is_not_paid_back():
    """The finger rows from B0: before them (A0) the families' records follow the episode's best unpaid (the start values
    latched at the first step), so an opening before ladder B and the way back pay nothing; beyond the best pays."""
    layout, _ = _tables("T")
    names = [row.name for row in layout.rows]
    args = _one("T", "A0")
    column = bp.CHAIN_QUANTITY
    chain = bp.TERMS.index("finger_progress")
    args[I["chain"]][0] = 0.10
    _step(args, palm=0.30)
    assert args[I["start"]][0, :5].tolist() == pytest.approx([0.10] * 5) and args[I["best"]][0, column] == 0.0
    args[I["chain"]][0] = 0.05                                                    # closed before 8.2: unpaid
    assert _step(args, palm=0.30)[chain] == 0.0
    args[I["chain"]][0] = 0.15                                                    # opened: unpaid, B stays
    assert _step(args, palm=0.30)[chain] == 0.0
    assert args[I["best"]][0, column] == pytest.approx(0.05)
    args[I["chain"]][0] = 0.05                                                    # back after the opening: nothing
    assert _step(args, level=names.index("B1") + 1, palm=0.30)[chain] == 0.0
    args[I["chain"]][0] = 0.04                                                    # beyond the best: paid
    assert _step(args, palm=0.30)[chain] > 0.0


def _expose(args, fingers, palm=1.0, count=10, target=22):
    """One environment's exposure tables for the shares ``fingers`` (5) and ``palm`` (multiples of 1 / ``count``): the
    object at the origin in the identity orientation over a table top at 0, target ``target``, so a point is exposed
    where its z is at least the clearance - per finger round(x count) points at z = +0.5, the rest at -0.5."""
    def points(share):
        k = round(share * count)
        z = torch.tensor([0.5] * k + [-0.5] * (count - k))
        return torch.stack((torch.zeros(count), torch.zeros(count), z), -1)

    args[I["object_pose"]] = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    args[I["origins"]], args[I["table_height"]] = torch.zeros(1, 3), 0.0
    args[I["exposure_targets"]] = torch.tensor([target], dtype=torch.int64)
    args[I["goals"]] = torch.tensor([target])
    args[I["palm_position_ref"]] = torch.zeros(1, 3)
    args[I["palm_quaternion_ref"]] = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    args[I["exposure_palm"]] = points(palm)
    args[I["exposure_fingers"]] = torch.cat([points(x) for x in fingers])
    args[I["palm_weights"]] = torch.ones(count, dtype=torch.int32)
    args[I["finger_weights"]] = torch.ones(5 * count, dtype=torch.int32)
    args[I["slot_grasp"]] = torch.tensor([0], dtype=torch.int32)
    args[I["per_finger"]] = count


FINGER_TERM = bp.TERMS.index("finger_progress")
# Layout R's chain rates from 8.2 on (the user 11-29; rope v3's summed D_f).
CHAIN_RATE, CHAIN_WORST_RATE = B_RATE["chain_progress_thumb"], B_RATE["chain_progress_worst"]


def _fingers(args, chains, angles=0.5, **values):
    """One step with the five chain values ``chains`` (a number: all five) and the pads' angles; the finger payment."""
    args[I["chain"]] = torch.as_tensor(chains, dtype=torch.float32).expand(1, 5).clone()
    args[I["angle"]] = torch.full((1, NODE_COUNT), float(angles))
    return float(_step(args, palm=0.30, rotation=1.0, **values)[FINGER_TERM])


def test_the_finger_families_are_start_relative_progress_without_an_exposure_weight():
    """Layout R (the user 11-29): the start latched unpaid at the first step (B 0), P_f = D_f,0 - D_f at 2.4 / m per
    finger, the worst-finger record max_f D_f,0 - max_f (D_f,0 - P_f) at 24 / m, whatever the seated exposure (the
    critic's last six columns still read it); one set bit per family."""
    args = _one("T", "11")
    _expose(args, (1.0, 0.5, 0.0, 1.0, 1.0), palm=0.0)
    assert _fingers(args, 0.10) == 0.0
    critic = args[I["critic"]][0]
    assert critic[bp.EXPOSURE_COLUMN:bp.EXPOSURE_COLUMN + 6].tolist() == pytest.approx([1.0, 0.5, 0.0, 1.0, 1.0, 0.0])
    assert args[I["start"]][0, :5].tolist() == pytest.approx([0.10] * 5)
    family = bp.CRITIC_COLUMNS.index("set_chain_family")
    assert critic[family] == 1.0 and (args[I["best"]][0, bp.CHAIN_QUANTITY:bp.CHAIN_QUANTITY + 6] == 0.0).all()
    # Every finger 2 cm closer at any exposure: P = 0.02 each, the worst record 0.02.
    assert _fingers(args, 0.08) == pytest.approx((5 * CHAIN_RATE + CHAIN_WORST_RATE) * 0.02, rel=1e-4)
    args = _one("T", "11")
    _expose(args, (1.0,) * 5)
    _fingers(args, [0.10, 0.12, 0.14, 0.16, 0.18])
    paid = _fingers(args, [0.05, 0.07, 0.09, 0.11, 0.13])
    assert paid == pytest.approx(5 * CHAIN_RATE * 0.05 + CHAIN_WORST_RATE * 0.05, rel=1e-4)


def test_an_exposure_change_alone_pays_nothing():
    """A flip that only changes the seated exposure at the start pose: P_f = D_f,0 - D_f = 0 - no money."""
    args = _one("T", "11")
    _expose(args, (0.0,) * 5, palm=0.0)
    assert _fingers(args, 0.10) == 0.0
    for fingers, palm in (((0.5,) * 5, 0.5), ((1.0,) * 5, 1.0)):
        _expose(args, fingers, palm=palm)
        assert _fingers(args, 0.10) == 0.0
    assert (args[I["best"]][0, bp.CHAIN_QUANTITY:bp.CHAIN_QUANTITY + 6] == 0.0).all()


def test_the_episode_total_is_the_rate_times_each_records_best_progress():
    """A random walk of the chains, the pads and the exposure: the episode's finger money is the sum over the family
    quantities of rate x max_t P(t) (B starts at 0, pays only beyond itself) - no double payment, nothing back."""
    rng = torch.Generator().manual_seed(23)
    args = _one("T", "11")
    _expose(args, (1.0,) * 5)
    history = []
    for step in range(40):
        x = (torch.randint(0, 11, (5,), generator=rng) / 10.0).tolist()
        _expose(args, x, palm=float(torch.randint(0, 11, (1,), generator=rng)) / 10.0)
        _fingers(args, (0.05 + 0.1 * torch.rand(5, generator=rng)).tolist(),
                 angles=float(0.2 + 0.5 * torch.rand(1, generator=rng)))
        history.append(args[I["best"]][0].clone())
    family = [q for q in range(Q) if bp.QUANTITIES[q].family]
    rates = torch.tensor([bp.rates_of(bp.QUANTITIES[q], "T")[1] for q in family])
    expected = float((rates * torch.stack(history)[:, family].amax(0)).sum())
    assert expected > 0.0
    assert float(args[I["episode"]][0, FINGER_TERM]) == pytest.approx(expected, rel=1e-4)


def test_a_pure_lift_changes_no_exposure_and_pays_no_finger_money():
    """A lift translates the object and its lowest point alike (op_z and the clearance by the same amount): the seated
    shares stay, so with the hand unchanged nothing is paid, from the table into the air and back."""
    args = _one("T", "11")
    _expose(args, (0.3, 0.6, 1.0, 0.0, 0.5), palm=0.7)
    _fingers(args, 0.10)
    _fingers(args, 0.08)
    shares = args[I["critic"]][0, bp.EXPOSURE_COLUMN:].clone()
    for lift in (0.0078125, 0.25, 0.125, 0.0):
        args[I["object_pose"]][0, 2] = lift
        assert _fingers(args, 0.08, clearance=lift) == 0.0
        assert torch.equal(args[I["critic"]][0, bp.EXPOSURE_COLUMN:], shares)


def test_the_install_latches_the_start_values_and_records_unpaid():
    """A seed / restore: the start values are the state's (NaN for a family with a non-finite member), every family
    record 0, nothing paid; a pending family latches at the first finite step."""
    args = _one("T", "11")
    _expose(args, (1.0,) * 5)
    args[I["install"]], args[I["include"]] = 1, torch.tensor([True])
    args[I["chain"]] = torch.tensor([[0.1, 0.2, 0.3, 0.4, math.nan]])
    args[I["angle"]] = torch.full((1, NODE_COUNT), 0.5)
    KernelLaunch(bp._best_progress_step, "cpu")(1, args)
    assert torch.isnan(args[I["start"]][0, :5]).all() and args[I["start"]][0, 5:].tolist() == pytest.approx([0.5] * 5)
    assert torch.isnan(args[I["best"]][0, bp.CHAIN_QUANTITY:bp.CHAIN_QUANTITY + 6]).all()
    assert (args[I["best"]][0, bp.PAD_QUANTITY:bp.PAD_QUANTITY + 6] == 0.0).all() and (args[I["rate"]] == 0.0).all()
    args[I["install"]] = 0
    assert _fingers(args, 0.10) == 0.0 and args[I["start"]][0, :5].tolist() == pytest.approx([0.10] * 5)
    assert _fingers(args, 0.09) > 0.0


def test_the_guidance_window_and_the_phase_rates():
    """The guidance window (guidance_window_end_row None: through the final-hold row) is judged at the step-start row:
    the start-gated quantities are A0's pad reach, the live depth, the approach excess and the contact hold; a moved window end moves the contact hold's
    gate rows; a lift row cannot end it."""
    import dataclasses

    layout = _layout("T")
    assert layout.guidance_window_end_row is None and layout.guidance_window_end == layout.final_hold_row
    assert bp.guidance_rows(layout, "T", "cpu")["start_gates"].tolist() == [
        q.name in ("thumb_pad_object_distance", "other_pad_object_distance", "live_depth", "approach_excess",
                   "contact_hold")
        for q in bp.QUANTITIES]
    names = [row.name for row in layout.rows]
    moved = dataclasses.replace(layout, guidance_window_end_row="B3")
    gates = bp.gate_record(moved, "T")
    assert [label.split("_", 1)[1] for label in gates["contact_hold"]] == names[:names.index("B3") + 1]
    for bad in ("11", "12", "nope"):
        with pytest.raises(ValueError):
            dataclasses.replace(layout, guidance_window_end_row=bad)


def test_the_install_sets_the_values_unpaid():
    args = _one("T", "A0")
    args[I["install"]], args[I["include"]] = 1, torch.tensor([True])
    args[I["rate"]][:] = 7.0
    KernelLaunch(bp._best_progress_step, "cpu")(1, args)
    assert (args[I["rate"]] == 7.0).all() and args[I["best"]][0, 0] == pytest.approx(float(args[I["palm"]][0]))
    args[I["install"]] = 0
    assert _step(args, palm=float(args[I["palm"]][0]))[0] == 0.0


def test_the_arms_gates_on_layout_t():
    """The gates of arm T (bp.gate_record: the rows a quantity's gate - its rule and its phase rate - opens): the palm's
    position and rotation on every row (both ladders, the user 11-30); the object reach on A0; the contact hold A0 ..
    B10; the finger quantities from B0 (ladder B's guidance forms its contact) through 12 and the direction-aware recall B0 .. B10; K
    the lift rows and 12."""
    layout = _layout("T")
    labels = [label.split("_", 1)[1] for label in layout.labels()]
    named = {q: [label.split("_", 1)[1] for label in rows] for q, rows in bp.gate_record(layout, "T").items()}
    b0, final = labels.index("B0"), labels.index("B10")
    assert named["palm_position_error"] == named["palm_rotation_error"] == labels
    assert all(named[q.name] == ["A0"] for q in bp.QUANTITIES if q.object_reach)
    assert named["contact_hold"] == named["approach_excess"] == labels[:final + 1]
    finger = named["chain_progress_thumb"]
    assert finger == labels[b0:] and all(named[q.name] == finger for q in bp.QUANTITIES if q.family)
    assert named["reference_recall_direction"] == labels[b0:final + 1]
    assert named["reference_kept"] == labels[final + 1:] == ["11", *(f"11.{k}" for k in range(1, 9)), "12"]
    assert named["object_goal_position"] == named["object_goal_rotation"] == labels[final + 1:]
    # The recall rows are evaluated up to the direction quantity's last opening (its closed-gate tracking).
    evaluated = bp.guidance_rows(layout, "T", "cpu")["recall_rows"].tolist()
    assert evaluated == [k <= final for k in range(len(labels))]
    # Layout T's arm pays the table region level over the guidance window, A0 .. B10 (the region-guidance arm's rule; the
    # user 11-30, "以后在区域引导基础上"), and keeps the support rule without the claw-back.
    assert bp.guidance_rows(layout, "T", "cpu")["region_rows"].tolist() == [k <= final for k in range(len(labels))]
    assert bp.ARMS["T"]["support_rule"] and bp.ARMS["T"]["table_region"] and not bp.ARMS["T"]["fall_clawback"]
    with pytest.raises(ValueError):
        bp.guidance_rows(layout, "R", "cpu")


# -- the hand/object safety ------------------------------------------------------------------------------------------
SAFETY_OUTPUTS = tuple(range(16, 27))


def test_reference_kept_pays_through_a_support_loss_on_the_lift_rows():
    """The user 11-30 ("两组都去掉以后统统去掉！"): no support rule in the lift phase - on a lift row an unsupported interval
    leaves K's gate open (it pays its new bests and keeps its record as on a supported one); where its own gate is
    closed (kept_active 0) it is pending, as before. Kernel and torch reference alike."""
    K = bp.QUANTITY_NAMES.index("reference_kept")
    term = bp.TERMS.index("kept_progress")
    for kernel in (True, False):
        args = _one(row_name="11")
        args[I["kept_active"]] = torch.ones(1, dtype=torch.int32)

        def kept(value, **values):
            for name, v in dict(kept_value=value, **values).items():
                args[I[name]] = torch.as_tensor([v], dtype=args[I[name]].dtype)
            if kernel:
                KernelLaunch(bp._best_progress_step, "cpu")(1, args)
            else:
                bp.best_progress_reference(*args)
            return float(args[I["rate"]][0, term] * DT)

        assert kept(0.2) == 0.0                                                    # pending: the first value, unpaid
        assert kept(0.8) == pytest.approx(4.0 * 0.6, rel=1e-5)
        assert kept(0.2, supported=False) == 0.0 and float(args[I["best"]][0, K]) == pytest.approx(0.8)
        assert kept(0.85, supported=False) == pytest.approx(4.0 * 0.05, rel=1e-4)
        assert kept(0.2, supported=True) == 0.0 and kept(0.85) == 0.0               # the same rise again: nothing
        assert kept(0.9) == pytest.approx(4.0 * 0.05, rel=1e-4)
        assert kept(0.5, kept_active=0) == 0.0 and math.isnan(float(args[I["best"]][0, K]))
        assert kept(0.5, supported=False) == 0.0 and math.isnan(float(args[I["best"]][0, K]))   # still inactive


KEEPS = ("thumb_pad_object_distance", "other_pad_object_distance", "live_depth", "contact_hold", "object_goal_position",
         "object_goal_rotation")


def _reset_step(args, kernel, k, palm):
    """One new-high step (the bound row k + 1, k confirmed now) where every value is worse than its record: the palm at
    ``palm``, the thumb pad 12 cm, the other pads 8 cm off (the hand opened), the holds' runs broken."""
    args[I["object_distance"]] = torch.tensor([[0.12] + [0.08] * 4])
    for name, value in dict(palm=palm, table_force=0.0, qualified=False, s2_run=0, new_high=True,
                            level=k + 1, confirmed=k, delta_h=1).items():
        args[I[name]] = torch.as_tensor([value], dtype=args[I[name]].dtype)
    if kernel:
        KernelLaunch(bp._best_progress_step, "cpu")(1, args)
    else:
        bp.best_progress_reference(*args)


def test_a_new_high_keeps_the_once_per_episode_records_and_rebases_the_others():
    """The loophole review 11-29 (#1) and the user's 11-29 / 11-30 / 12-02 decisions: at a new-high reset the contact
    hold, the live depth, A0's two pad-reach records and the height keep their records (resets False), while a
    resetting quantity - the palm's error toward the reference - rebases to its hold-window best, and the slack its
    rebase opens (the gate row's rate x |B before - B after|) accrues to its term. Kernel and torch reference alike."""
    assert tuple(q.name for q in bp.QUANTITIES if not q.resets) == KEEPS
    names = [row.name for row in _layout("T").rows]
    k = names.index("B5") + 1
    palm, reach = bp.QUANTITY_NAMES.index("palm_position_error"), bp.THUMB_PAD_QUANTITY
    other, hold = bp.QUANTITY_NAMES.index("other_pad_object_distance"), bp.QUANTITY_NAMES.index("contact_hold")
    for kernel in (True, False):
        args = _one("T", "B5")
        args[I["history"]] = torch.full_like(args[I["history"]], float("nan"))
        args[I["history_count"]] = torch.tensor([100])
        # The records: the palm 5 cm, the thumb pad 2 cm, the other pad 1 cm, the contact hold full; the hold window's
        # earlier samples: the palm 9 cm, the thumb pad 6 cm.
        best = args[I["best"]]
        best[0, palm], best[0, reach] = 0.05, 0.02
        best[0, other], best[0, hold] = 0.01, 1.0
        args[I["history"]][0, 39, palm], args[I["history"]][0, 39, reach] = 0.09, 0.06
        _reset_step(args, kernel, k, 0.12)
        assert float(best[0, palm]) == pytest.approx(0.09)
        # The contact hold is a two-way level: its broken run settles L = 0 (charged), no rebase.
        assert best[0, [reach, other, hold]].tolist() == pytest.approx([0.02, 0.01, 0.0])
        slack = args[I["slack"]][0]
        palm_term = bp.TERMS.index("palm_progress")
        assert float(slack[palm_term]) == pytest.approx(B_RATE["palm_position_error"] * 0.04, rel=1e-5)
        assert float(slack.sum()) == pytest.approx(B_RATE["palm_position_error"] * 0.04, rel=1e-5)


def test_the_reset_slack_sums_over_the_episodes_resets_and_logs_per_ended_training_episode():
    """LadderReset/ (log only): the ledger's reset_slack adds every reset's slack over the episode (two resets of the
    palm's 5 -> 9 cm here: 2 x 1.5); ResetSlackLog sums the ended episodes' (every lane a training lane) per term
    with a resetting quantity - not the contact hold's, the object reach's or the lift level's - as
    [sum, count] pairs and clears on drain."""
    names = [row.name for row in _layout("T").rows]
    k = names.index("B5") + 1
    palm = bp.QUANTITY_NAMES.index("palm_position_error")
    palm_term = bp.TERMS.index("palm_progress")
    args = _one("T", "B5")
    args[I["history"]] = torch.full_like(args[I["history"]], float("nan"))
    args[I["history_count"]] = torch.tensor([100])
    for step in range(2):
        args[I["best"]][0, palm] = 0.05                                    # the record before each reset
        args[I["history"]][0, 39, palm] = 0.09
        _reset_step(args, True, k + step, 0.12)
    assert float(args[I["slack"]][0, palm_term]) == pytest.approx(2 * B_RATE["palm_position_error"] * 0.04, rel=1e-5)
    slack = torch.zeros(3, len(bp.TERMS))
    slack[:, palm_term] = torch.tensor([1.5, 0.25, 9.0])
    slack[:, bp.TERMS.index("contact_hold_progress")] = 4.0
    repaid = torch.zeros(3, len(bp.TERMS))
    repaid[:, palm_term] = torch.tensor([0.5, 0.25, 7.0])
    ledger = SimpleNamespace(best=torch.zeros(3, Q), reset_slack=slack, reset_repaid=repaid)
    log = bp.ResetSlackLog(ledger)
    assert {"LadderReset/palm_progress/slack_per_episode", "LadderReset/palm_progress/repaid_per_episode"} <= set(
        log.tags)
    assert "LadderReset/approach_progress/slack_per_episode" in log.tags                  # T5's rebased approach
    for term in ("contact_hold_progress", "depth_progress", "object_reach_progress", "object_goal_progress"):
        assert f"LadderReset/{term}/slack_per_episode" not in log.tags
        assert f"LadderReset/{term}/repaid_per_episode" not in log.tags
    log.add(torch.tensor([0, 2]))
    log.add(torch.tensor([1]))
    out = log.drain()
    assert tuple(out) == log.tags
    assert out["LadderReset/palm_progress/slack_per_episode"] == pytest.approx([10.75, 3.0])
    assert out["LadderReset/palm_progress/repaid_per_episode"] == pytest.approx([7.75, 3.0])
    assert all(value == [0.0, 0.0] for value in log.drain().values())


@pytest.mark.parametrize("anchor", ["B0", "B4"])
def test_the_rates_switch_phase_at_the_switch_and_the_switch_installs_ladder_b_unpaid(anchor):
    """Two phases by the gate's row (the user 11-30; ladder A restored 12-07): ladder A through the switch A10, ladder B
    from B0 - the guidance table's rate of every quantity per row. Through the ledger: at A0 the palm toward the
    reference and A0's pad reach pay, no finger term; A0's confirmation (anchored at A3, the depth rows its interval met)
    installs nothing - on the depth rows the palm pays, the pad reach is closed and the joints and chains pay nothing -;
    the boundary that confirms the switch - anchored at B0 or at the B rows its interval met (here B4), its bound row
    past them - still pays the palm's progress and rebases it as any new high, and installs ladder B's finger part at its
    current values - the joints, the finger families' start values (latched there: P_f = 0) - unpaid and without a
    rebase; the next boundary pays ladder B's progress from the installed values. Kernel and torch reference alike."""
    layout, rows = _tables("T")
    names = [row.name for row in layout.rows]
    for name, phase in (("A0", 0), ("A5", 0), ("A10", 0), ("B0", 1), ("B5", 1), ("B10", 1), ("11", 1), ("12", 1)):
        assert bp.phase_of_row(names.index(name) + 1, layout) == phase, name
        expected = [bp.rates_of(q, "T")[phase] for q in bp.QUANTITIES]
        assert rows["rates"][names.index(name)].tolist() == pytest.approx(expected), name
    palm, reach, joint = 0, bp.THUMB_PAD_QUANTITY, bp.QUANTITY_NAMES.index("joint_error_rms")
    b0 = layout.b0_row - 1
    # The user 12-21: every ladder-B rate twice its ladder-A value where both pay (the palm), A unchanged.
    assert float(rows["rates"][0, palm]) == 37.5 and float(rows["rates"][b0, palm]) == 75.0
    assert float(rows["rates"][0, reach]) == 7.5 and float(rows["rates"][b0, reach]) == 0.0
    assert float(rows["rates"][0, joint]) == 0.0 and float(rows["rates"][b0, joint]) == pytest.approx(0.2)
    assert not rows["row_gates"][: layout.reach_row, joint].any() and rows["row_gates"][b0:, joint].all()
    assert int(rows["switch_q"][joint]) and not int(rows["switch_q"][palm])
    palm_term, reach_term = bp.TERMS.index("palm_progress"), bp.TERMS.index("object_reach_progress")
    joint_term = bp.TERMS.index("finger_progress")
    a3, switch, h = names.index("A3") + 1, layout.reach_row, names.index(anchor) + 1
    for kernel in (True, False):
        args = _one("T", "A0")
        args[I["history"]] = torch.full_like(args[I["history"]], float("nan"))
        args[I["history_count"]] = torch.tensor([100])

        def step(**values):
            values.update(rotation=1.0, qualified=True)                      # the memory's q: no coupling factor
            for name, value in values.items():
                args[I[name]] = torch.as_tensor([value], dtype=args[I[name]].dtype)
            if kernel:
                KernelLaunch(bp._best_progress_step, "cpu")(1, args)
            else:
                bp.best_progress_reference(*args)
            return args[I["rate"]][0] * DT

        args[I["object_distance"]] = torch.full((1, 5), 0.10)
        args[I["chain"]] = torch.full((1, 5), 0.10)
        step(joint_rms=0.5, palm=0.40)
        args[I["object_distance"]] = torch.full((1, 5), 0.08)
        paid = step(joint_rms=0.45, palm=0.35)
        assert float(paid[palm_term]) == pytest.approx(37.5 * 0.05, rel=1e-4)
        assert float(paid[reach_term]) == pytest.approx(7.5 * 0.04, rel=1e-4) and float(paid[joint_term]) == 0.0
        # A0 confirmed from h = 0, anchored at A3 (A4 bound next): still ladder A, nothing installed.
        args[I["object_distance"]] = torch.full((1, 5), 0.06)
        args[I["chain"]] = torch.full((1, 5), 0.08)
        confirming = step(joint_rms=0.4, palm=0.30, level=a3 + 1, confirmed=a3, delta_h=a3, new_high=True)
        assert float(confirming[palm_term]) == pytest.approx(37.5 * 0.05, rel=1e-4)
        assert float(confirming[joint_term]) == 0.0
        # The depth rows: the palm pays, the pad reach (A0 only) and the finger part nothing.
        args[I["object_distance"]] = torch.full((1, 5), 0.04)
        args[I["chain"]] = torch.full((1, 5), 0.07)
        depth_row = step(joint_rms=0.35, palm=0.25, delta_h=0, new_high=False)
        assert float(depth_row[palm_term]) == pytest.approx(37.5 * 0.05, rel=1e-4)
        assert float(depth_row[reach_term]) == 0.0 and float(depth_row[joint_term]) == 0.0
        # The switch from A3 (ladder B: the row after the anchor bound next): the palm 20 cm, the joints 0.3, the
        # chains 0.06.
        args[I["chain"]] = torch.full((1, 5), 0.06)
        confirming = step(joint_rms=0.3, palm=0.20, level=h + 1, confirmed=h, delta_h=h - a3, new_high=True)
        assert switch < h
        assert float(confirming[palm_term]) == pytest.approx(B_RATE["palm_position_error"] * 0.05, rel=1e-4)
        assert float(confirming[joint_term]) == 0.0 and float(confirming[reach_term]) == 0.0
        assert float(args[I["best"]][0, palm]) == pytest.approx(0.20)
        assert float(args[I["best"]][0, joint]) == pytest.approx(0.3)
        assert args[I["start"]][0, :5].tolist() == pytest.approx([0.06] * 5)
        assert args[I["best"]][0, bp.CHAIN_QUANTITY:bp.CHAIN_QUANTITY + 6].tolist() == [0.0] * 6
        # Ladder B from the installed values.
        args[I["chain"]] = torch.full((1, 5), 0.05)
        after = step(joint_rms=0.2, palm=0.15, delta_h=0, new_high=False)
        assert float(after[palm_term]) == pytest.approx(B_RATE["palm_position_error"] * 0.05, rel=1e-4)
        assert float(after[joint_term]) == pytest.approx(B_RATE["joint_error_rms"] * 0.1 + 5 * CHAIN_RATE * 0.01
                                                         + CHAIN_WORST_RATE * 0.01, rel=1e-3)
        assert float(after[reach_term]) == 0.0


PAD_TERM = bp.TERMS.index("object_reach_progress")
HOLD_TERM = bp.TERMS.index("contact_hold_progress")


def _a0_step(args, kernel, distances=None, **values):
    """One step at A0 (``distances`` (5,) the pads' hull distances); returns the step's payment per term."""
    if distances is not None:
        args[I["object_distance"]] = torch.tensor([distances])
    for name, value in values.items():
        old = args[I[name]]
        args[I[name]] = torch.as_tensor([value], dtype=old.dtype) if isinstance(old, torch.Tensor) else value
    if kernel:
        KernelLaunch(bp._best_progress_step, "cpu")(1, args)
    else:
        bp.best_progress_reference(*args)
    return args[I["rate"]][0] * DT


def test_a0s_pad_reach_pays_new_lows_while_a0_is_the_step_start_row():
    """The user 11-30 ("A0 的专门引导 没问题"): while A0 is the step-start row the thumb pad's and the nearest other pad's
    hull distances pay 7.5 / m each of a new low - the first value unpaid, a regress or a return nothing, a loaded pad
    (distance 0) its full approach - also on the boundary that confirms A0 (a new high: never rebased), and nothing
    once A0 is confirmed; the pool column mirrors both records (-1 pending). Kernel and torch reference alike."""
    names = [row.name for row in _layout("T").rows]
    thumb, other = bp.THUMB_PAD_QUANTITY, bp.OTHER_PAD_QUANTITY
    for kernel in (True, False):
        args = _one("T", "A0")
        args[I["history"]] = torch.full_like(args[I["history"]], float("nan"))
        args[I["history_count"]] = torch.tensor([100])
        assert _a0_step(args, kernel, [0.10, 0.08, 0.12, 0.2, 0.2])[PAD_TERM] == 0.0          # first values
        assert args[I["pad_best"]][0].tolist() == pytest.approx([0.10, 0.08])
        paid = _a0_step(args, kernel, [0.06, 0.2, 0.05, 0.2, 0.2])[PAD_TERM]
        assert float(paid) == pytest.approx(7.5 * (0.04 + 0.03), rel=1e-5)
        assert float(_a0_step(args, kernel, [0.09, 0.07, 0.2, 0.2, 0.2])[PAD_TERM]) == 0.0      # regress
        assert float(_a0_step(args, kernel, [0.06, 0.05, 0.2, 0.2, 0.2])[PAD_TERM]) == 0.0      # return
        paid = _a0_step(args, kernel, [0.0, 0.2, 0.2, 0.05, 0.2])[PAD_TERM]                     # the thumb pad loaded
        assert float(paid) == pytest.approx(7.5 * 0.06, rel=1e-5)
        # The boundary confirming A0 (a new high, A0 confirmed and anchored at B2): still A0's step-start row, no
        # rebase.
        k = names.index("B2") + 1
        args[I["history"]][0, :, other] = 0.5
        paid = _a0_step(args, kernel, [0.0, 0.0, 0.2, 0.2, 0.2], level=k + 1, confirmed=k, delta_h=k,
                        new_high=True)[PAD_TERM]
        assert float(paid) == pytest.approx(7.5 * 0.05, rel=1e-5)
        assert args[I["best"]][0, [thumb, other]].tolist() == [0.0, 0.0]
        # After A0: closed (no payment, the records follow unpaid).
        args[I["best"]][0, [thumb, other]] = torch.tensor([0.05, 0.05])
        assert float(_a0_step(args, kernel, [0.01, 0.01, 0.2, 0.2, 0.2], level=k + 1, confirmed=k, delta_h=0,
                              new_high=False)[PAD_TERM]) == 0.0


def test_a_restore_at_a0_installs_the_donors_pad_records():
    """A continuation restore at A0 installs the donor's pad records (tracker.pad_reach_best) as B - no payment for an
    approach the donor's episode already made - and, where the donor had none (-1), the restored state's distances
    unpaid. Kernel and torch reference alike."""
    thumb, other = bp.THUMB_PAD_QUANTITY, bp.OTHER_PAD_QUANTITY
    for kernel in (True, False):
        args = _one("T", "A0")
        args[I["pad_best"]] = torch.tensor([[0.03, 0.02]])
        assert float(_a0_step(args, kernel, [0.10, 0.10, 0.10, 0.10, 0.10], install=1, include=True)[PAD_TERM]) == 0.0
        assert args[I["best"]][0, [thumb, other]].tolist() == pytest.approx([0.03, 0.02])
        args[I["install"]] = 0
        assert float(_a0_step(args, kernel, [0.05, 0.04, 0.2, 0.2, 0.2])[PAD_TERM]) == 0.0
        paid = _a0_step(args, kernel, [0.02, 0.01, 0.2, 0.2, 0.2])[PAD_TERM]
        assert float(paid) == pytest.approx(7.5 * (0.01 + 0.01), rel=1e-4)
        fresh = _one("T", "A0")
        assert float(_a0_step(fresh, kernel, [0.10, 0.09, 0.2, 0.2, 0.2], install=1, include=True)[PAD_TERM]) == 0.0
        assert fresh[I["best"]][0, [thumb, other]].tolist() == pytest.approx([0.10, 0.09])
        assert fresh[I["pad_best"]][0].tolist() == pytest.approx([0.10, 0.09])


def test_a0s_contact_hold_follows_a0s_own_run():
    """The user 11-30 with Codex round 4: while A0 is the step-start row the two-way contact hold's value is A0's own
    run over its 0.2 s (the thumb pad and another pad held; a break clears it), whatever the S2 memory - 4 x the change;
    the boundary confirming A0 (anchored at B0) reads its 12th interval; from B0 on the S2 memory again. Kernel and
    torch reference alike."""
    names = [row.name for row in _layout("T").rows]
    for kernel in (True, False):
        args = _one("T", "A0")
        values = dict(table_force=0.0, qualified=False, s2_run=48)                           # the S2 memory full
        assert float(_a0_step(args, kernel, a0_run=3, **values)[HOLD_TERM]) == 0.0           # its first value
        assert float(_a0_step(args, kernel, a0_run=6, **values)[HOLD_TERM]) == pytest.approx(4.0 * 0.25, rel=1e-5)
        assert float(_a0_step(args, kernel, a0_run=0, **values)[HOLD_TERM]) == pytest.approx(-4.0 * 0.5, rel=1e-5)
        k = names.index("B0") + 1
        paid = _a0_step(args, kernel, a0_run=12, level=k + 1, confirmed=k, delta_h=k, **values)[HOLD_TERM]
        assert float(paid) == pytest.approx(4.0, rel=1e-5)
        # B0 on: the S2 memory's 48 / 48 = 1, nothing to settle.
        assert float(_a0_step(args, kernel, a0_run=0, level=k + 1, confirmed=k, delta_h=0,
                              **values)[HOLD_TERM]) == 0.0


def test_the_contact_hold_is_a_two_way_level():
    """The user 11-29 (B3-style): Phi = G_A x the contact memory's value (q ? 1 : s2_run / hold), each step pays
    k (Phi - L) and sets L = Phi - a rise pays k, a fall after the grace charges k, a re-rise pays again (a cycle nets
    0), a partial run pays its share -; unsupported the settlement waits (no pay, L kept) and the re-supported step
    settles at once; on the lift rows (outside the guidance window) it neither pays nor charges and keeps L; an install
    sets L = Phi unpaid. The critic's gap column shows the unsettled Phi - L. Kernel and torch reference alike. k the
    phase's rate (ladder B here: 8 since 12-21)."""
    names = [row.name for row in _layout("T").rows]
    term, hold = bp.TERMS.index("contact_hold_progress"), bp.QUANTITY_NAMES.index("contact_hold")
    HOLD_RATE = B_RATE["contact_hold"]                                       # B5: ladder B
    lift = names.index("11") + 1
    for kernel in (True, False):
        args = _one("T", "B5")
        args[I["best"]][0, hold] = 0.0                                      # the seed's L (no memory at the start)

        def step(**values):
            for name, value in dict(dict(table_force=0.0, qualified=False, s2_run=0, supported=True),
                                    **values).items():
                args[I[name]] = torch.as_tensor([value], dtype=args[I[name]].dtype)
            if kernel:
                KernelLaunch(bp._best_progress_step, "cpu")(1, args)
            else:
                bp.best_progress_reference(*args)
            return float(args[I["rate"]][0, term] * DT)

        assert step(qualified=True) == pytest.approx(HOLD_RATE, rel=1e-6)          # qualified: Phi 1
        assert step(qualified=True) == 0.0                                    # held: nothing more
        assert step() == pytest.approx(-HOLD_RATE, rel=1e-6)                         # the grace expired: charged back
        assert step(s2_run=24) == pytest.approx(HOLD_RATE * 24 * INV_HOLD, rel=1e-5)   # a partial run: its share
        assert step(qualified=True) == pytest.approx(HOLD_RATE * (1.0 - 24 * INV_HOLD), rel=1e-5)  # re-risen: all
        assert float(args[I["episode"]][0, term]) == pytest.approx(HOLD_RATE, rel=1e-5)  # net: rate x the last Phi
        # Unsupported: deferred, L kept, the unsettled difference in the critic's gap; settled on re-support.
        assert step(supported=False) == 0.0 and float(args[I["best"]][0, hold]) == 1.0
        assert float(args[I["gap"]][0, hold]) == pytest.approx(-1.0)
        assert step(supported=True) == pytest.approx(-HOLD_RATE, rel=1e-6) and float(args[I["gap"]][0, hold]) == 0.0
        # The lift rows: closed, L kept.
        assert step(qualified=True, level=lift, confirmed=lift - 1) == 0.0 and float(args[I["best"]][0, hold]) == 0.0
        # An install: L = Phi, unpaid.
        args[I["install"]], args[I["include"]] = 1, torch.ones(1, dtype=torch.bool)
        rate = args[I["rate"]].clone()
        step(qualified=True)
        assert float(args[I["best"]][0, hold]) == 1.0 and torch.equal(args[I["rate"]], rate)


@pytest.mark.parametrize("kernel", [False, True])
def test_the_finger_quantities_are_two_way_at_the_frontier(kernel):
    """The user 12-03 ("可以把手指做成双向量，手掌是配合他的就不做了"; 12-07: once the episode entered the final tolerance there,
    test_the_frontier_is_a_record_until_the_first_entry): with the step-start row the final hold (h at B9, B10's
    counting intervals) every finger quantity settles as a two-way level, uncoupled - a regress of the joint error RMS
    is charged at its ladder-B rate, its return paid back (a cycle nets 0) - and outside the shadow ledger; the palm
    stays a best-so-far record there; one row earlier (h at B8) the finger quantities are records too (a regress free,
    the return beyond the record paid at the coupling factor). Kernel and torch reference alike."""
    layout, rows = _tables("T")
    names = [row.name for row in layout.rows]
    term, q = bp.TERMS.index("finger_progress"), bp.QUANTITY_NAMES.index("joint_error_rms")
    palm_term = bp.TERMS.index("palm_progress")

    def run(row_name):
        args = _one("T", row_name)
        args[I["frontier_entered"]] = torch.ones(1, dtype=torch.bool)
        paid, palm_paid = [], []
        for rms, palm in ((0.5, 0.10), (0.7, 0.12), (0.4, 0.08)):
            args[I["joint_rms"]], args[I["palm"]] = torch.tensor([rms]), torch.tensor([palm])
            if kernel:
                KernelLaunch(bp._best_progress_step, "cpu")(1, args)
            else:
                bp.best_progress_reference(*args)
            paid.append(float(args[I["rate"]][0, term] * DT))
            palm_paid.append(float(args[I["rate"]][0, palm_term] * DT))
        return args, paid, palm_paid

    def factor(row_name):
        return BACKGROUND if bool(rows["coupled_rows"][names.index(row_name)]) else 1.0

    palm_rate = bp.rates_of(bp.QUANTITIES[bp.QUANTITY_NAMES.index("palm_position_error")], "T")[1]
    args, paid, palm_paid = run("B10")                     # bound row B10: h at B9, the frontier
    joint_rate = B_RATE["joint_error_rms"]
    assert paid == pytest.approx([0.0, -joint_rate * 0.2, joint_rate * 0.3], abs=1e-6)
    assert float(args[I["best"]][0, q]) == pytest.approx(0.4) and float(args[I["gap"]][0, q]) == 0.0
    assert float(args[I["repaid"]][0, term]) == 0.0 and float(args[I["shadow"]][0, q]) == pytest.approx(0.4)
    assert palm_paid == pytest.approx([0.0, 0.0, palm_rate * 0.02 * factor("B10")], rel=1e-4, abs=1e-7)
    args, paid, palm_paid = run("B9")                      # h at B8: records
    assert paid == pytest.approx([0.0, 0.0, joint_rate * 0.1 * factor("B9")], abs=1e-6)
    assert float(args[I["best"]][0, q]) == pytest.approx(0.4)


@pytest.mark.parametrize("kernel", [False, True])
def test_the_live_depth_and_the_approach_excess_are_t5s_records_frozen_off_the_table(kernel):
    """The user 12-07 (T5's seated depth and approach semantics on the live depth, main 9822fc597; "接近角也和T5nt对齐"):
    the live depth D = max(0, -h) at 80 / m and the approach excess e = max(0, theta - 100 deg) at 20 / rad are
    best-so-far records - an on-table improvement pays, a regress pays nothing and keeps the record -, frozen off the
    table (clearance above 1 cm: no payment, records unchanged, pending stays pending), back on the table paid only
    beyond the record. The approach is open only while the depth's record before the step is above 0 (T5's seated
    depth's): closed while the depth is pending, the step that brings the depth to 0 still pays its approach, after it
    closed for good (B follows the best unpaid). An install sets both unpaid. Kernel and torch reference alike."""
    names = [row.name for row in _layout("T").rows]
    depth_term, approach_term = bp.TERMS.index("depth_progress"), bp.TERMS.index("approach_progress")
    d, a = bp.DEPTH_QUANTITY, bp.APPROACH_QUANTITY
    for q in (d, a):
        assert (bp.QUANTITIES[q].frozen_off_table, bp.QUANTITIES[q].two_way) == (True, False)
    assert (bp.QUANTITIES[d].resets, bp.QUANTITIES[a].resets) == (False, True)
    assert (bp.QUANTITIES[d].while_live_depth, bp.QUANTITIES[a].while_live_depth) == (False, True)
    rad = math.radians
    args = _one("T", "B5")

    def step(depth, theta_deg, **values):
        values = dict(dict(clearance=0.0, supported=True), **values)
        values["reference_height"] = -depth
        values["approach_angle"] = rad(theta_deg)
        for name, value in values.items():
            args[I[name]] = torch.as_tensor([value], dtype=args[I[name]].dtype)
        if kernel:
            KernelLaunch(bp._best_progress_step, "cpu")(1, args)
        else:
            bp.best_progress_reference(*args)
        return float(args[I["rate"]][0, depth_term] * DT), float(args[I["rate"]][0, approach_term] * DT)

    def records():
        return float(args[I["best"]][0, d]), float(args[I["best"]][0, a])

    # The first values register unpaid (the approach closed while the depth is pending: it follows unpaid).
    assert step(0.03, 120.0) == (0.0, 0.0) and records() == pytest.approx((0.03, rad(20.0)), rel=1e-5)
    # On the table: improvements pay, a regress pays nothing and keeps the records.
    DEPTH_RATE, APPROACH_RATE = B_RATE["live_depth"], B_RATE["approach_excess"]   # B5: ladder B (160, 40 since 12-21)
    assert step(0.02, 110.0) == pytest.approx((DEPTH_RATE * 0.01, APPROACH_RATE * rad(10.0)), rel=1e-4)
    assert step(0.025, 115.0) == (0.0, 0.0) and records() == pytest.approx((0.02, rad(10.0)), rel=1e-5)
    assert float(args[I["gap"]][0, d]) == pytest.approx(0.005, rel=1e-4)
    # Off the table: frozen - nothing paid, the records unchanged.
    assert step(0.0, 100.0, clearance=0.05) == (0.0, 0.0) and records() == pytest.approx((0.02, rad(10.0)), rel=1e-5)
    assert step(0.005, 130.0, clearance=0.05) == (0.0, 0.0) and records() == pytest.approx((0.02, rad(10.0)), rel=1e-5)
    # Back on the table: paid only beyond the records.
    assert step(0.01, 105.0) == pytest.approx((DEPTH_RATE * 0.01, APPROACH_RATE * rad(5.0)), rel=1e-4)
    # The depth reaching 0 still pays its approach on that step; then the approach is closed for good.
    assert step(0.0, 103.0) == pytest.approx((DEPTH_RATE * 0.01, APPROACH_RATE * rad(2.0)), rel=1e-4)
    assert step(0.0, 100.0) == (0.0, 0.0) and records() == pytest.approx((0.0, 0.0), abs=1e-7)
    assert step(0.01, 120.0) == (0.0, 0.0)
    episode = args[I["episode"]][0]
    assert float(episode[depth_term]) == pytest.approx(DEPTH_RATE * 0.03, rel=1e-4)
    assert float(episode[approach_term]) == pytest.approx(APPROACH_RATE * rad(17.0), rel=1e-4)
    # An install: both B = the values, unpaid.
    args[I["install"]], args[I["include"]] = 1, torch.ones(1, dtype=torch.bool)
    rate = args[I["rate"]].clone()
    step(0.04, 120.0, level=names.index("B5") + 1, confirmed=names.index("B5"))
    assert records() == pytest.approx((0.04, rad(20.0)), rel=1e-5) and torch.equal(args[I["rate"]], rate)


def test_the_shadow_record_measures_the_reset_dependent_payment():
    """LadderReset/<term>/repaid (log only, the user 11-29): the shadow record follows the real one on the same samples
    but never rebases; repaid = the actual payment (net of the rebase's charge, part 7 of 12-02) - the shadow's. A reset
    (the palm's record 5 -> 9 cm, charged 37.5 x 4 cm on its tick) followed by re-earning down to 4 cm: the real record
    pays 37.5 x 5 cm, the shadow 37.5 x 1 cm - net of the charge the repaid sums to 0 (until 12-02, unsettled, it was
    37.5 x 4 cm, the re-earned amount); steps without a reset leave it 0. Kernel and torch reference alike."""
    names = [row.name for row in _layout("T").rows]
    k = names.index("B5") + 1
    palm, palm_term = bp.QUANTITY_NAMES.index("palm_position_error"), bp.TERMS.index("palm_progress")
    for kernel in (True, False):
        def run(args, **values):
            for name, value in values.items():
                args[I[name]] = torch.as_tensor([value], dtype=args[I[name]].dtype)
            if kernel:
                KernelLaunch(bp._best_progress_step, "cpu")(1, args)
            else:
                bp.best_progress_reference(*args)

        # Without a reset: the shadow is the record, nothing depends on resets.
        args = _one("T", "B5")
        args[I["coupled_rows"]] = torch.zeros_like(args[I["coupled_rows"]])   # the reset alone
        for value in (0.30, 0.20, 0.25, 0.10):
            run(args, palm=value, rotation=1.0)
        assert torch.equal(args[I["shadow"]][0, palm], args[I["best"]][0, palm])
        assert float(args[I["repaid"]].abs().sum()) == 0.0
        # A reset, then re-earning.
        args = _one("T", "B5")
        args[I["coupled_rows"]] = torch.zeros_like(args[I["coupled_rows"]])   # the reset alone
        args[I["history"]] = torch.full_like(args[I["history"]], float("nan"))
        args[I["history_count"]] = torch.tensor([100])
        args[I["best"]][0, palm] = args[I["shadow"]][0, palm] = 0.05
        args[I["history"]][0, 39, palm] = 0.09
        _reset_step(args, kernel, k, 0.12)
        assert float(args[I["best"]][0, palm]) == pytest.approx(0.09)
        assert float(args[I["shadow"]][0, palm]) == pytest.approx(0.05)
        assert float(args[I["repaid"]][0, palm_term]) == pytest.approx(-B_RATE["palm_position_error"] * 0.04, rel=1e-4)
        run(args, palm=0.06, new_high=False, delta_h=0)
        run(args, palm=0.04)
        assert float(args[I["shadow"]][0, palm]) == pytest.approx(0.04)
        assert float(args[I["repaid"]][0, palm_term]) == pytest.approx(0.0, abs=1e-5)
        assert float(args[I["repaid"]].abs().sum()) == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("kernel", [False, True])
def test_a_worse_new_high_rebase_is_charged_on_its_tick_so_the_walk_back_nets_zero(kernel):
    """Part 7 (the user 12-02, settle the new-high rebase): the palm improves to r = 5 cm (paid), regresses to q = 9 cm
    (unpaid) through the confirmed row's hold window; the new high rebases B to q and charges the bound row's rate x
    (q - r) into palm_progress on the same tick; walking back to r re-earns exactly that. The episode's palm total
    equals the shadow record's (37.5 x (30 cm - r)), the repaid 0. A better rebase is not charged."""
    names = [row.name for row in _layout("T").rows]
    k = names.index("B5") + 1
    palm, palm_term = bp.QUANTITY_NAMES.index("palm_position_error"), bp.TERMS.index("palm_progress")
    rate = bp.rates_of(bp.QUANTITIES[palm], "T")[1]
    args = _one("T", "B5")
    args[I["coupled_rows"]] = torch.zeros_like(args[I["coupled_rows"]])       # uncoupled: the factor 1
    args[I["history"]] = torch.full_like(args[I["history"]], float("nan"))
    args[I["history_count"]] = torch.tensor([100])

    def run(**values):
        for name, value in dict(dict(new_high=False, delta_h=0), **values).items():
            args[I[name]] = torch.as_tensor([value], dtype=args[I[name]].dtype)
        if kernel:
            KernelLaunch(bp._best_progress_step, "cpu")(1, args)
        else:
            bp.best_progress_reference(*args)
        return float(args[I["rate"]][0, palm_term] * DT)

    assert run(palm=0.30, rotation=1.0) == 0.0                              # the first value: unpaid
    assert run(palm=0.05) == pytest.approx(rate * 0.25, rel=1e-5)           # improved to r
    assert run(palm=0.09) == 0.0                                            # regressed to q: nothing
    args[I["history"]][0, :, palm] = 0.09                                   # q through the hold window
    charged = run(palm=0.09, new_high=True, level=k + 1, confirmed=k, delta_h=1)
    assert charged == pytest.approx(-rate * 0.04, rel=1e-4)                 # the rebase to q, settled now
    assert float(args[I["best"]][0, palm]) == pytest.approx(0.09)
    assert float(args[I["slack"]][0, palm_term]) == pytest.approx(rate * 0.04, rel=1e-4)    # the slack log as before
    assert run(palm=0.07) == pytest.approx(rate * 0.02, rel=1e-4)
    assert run(palm=0.05) == pytest.approx(rate * 0.02, rel=1e-4)           # back at r
    assert float(args[I["episode"]][0, palm_term]) == pytest.approx(rate * 0.25, rel=1e-4)
    assert float(args[I["shadow"]][0, palm]) == pytest.approx(0.05)
    assert float(args[I["repaid"]][0, palm_term]) == pytest.approx(0.0, abs=1e-5)
    # A better rebase (the hold window's best below the record) is not charged.
    args[I["history"]][0, :, palm] = 0.03
    assert run(palm=0.04, new_high=True, level=k + 2, confirmed=k + 1, delta_h=1) == pytest.approx(rate * 0.01, rel=1e-4)
    assert float(args[I["best"]][0, palm]) == pytest.approx(0.03)


def _safety_args(n, rng, hand=5, table=7):
    hand_object = 40.0 * torch.rand(n, hand, generator=rng)
    table_forces = 40.0 * torch.rand(n, table, generator=rng)
    return [hand_object, torch.rand(n, generator=rng) < 0.02, 30.0 * torch.rand(n, generator=rng), table_forces,
            table_forces.amax(-1), f32(0.1), f32(100.0), f32(25.0), f32(0.05), f32(3.0), f32(1.0 / 240.0), f32(45.0),
            f32(25.0), 5, f32(45.0), torch.rand(n, generator=rng) < 0.3, torch.rand(n, generator=rng) < 0.3,
            100.0 * torch.rand(n, generator=rng), torch.rand(n, generator=rng) < 0.1, torch.rand(n, generator=rng),
            torch.randint(0, 6, (n,), generator=rng), torch.rand(n, generator=rng) < 0.3,
            torch.zeros(2, dtype=torch.float64), torch.zeros(hand, dtype=torch.float64),
            torch.zeros(2, dtype=torch.float64), torch.zeros(table, dtype=torch.float64), torch.zeros(n)]


def test_the_safety_kernel_equals_its_torch_reference():
    rng = torch.Generator().manual_seed(5)
    args = _safety_args(256, rng)
    copies = []
    for run in (lambda a: KernelLaunch(osafe._object_safety_tick, "cpu")(256, a),
                lambda a: osafe.object_safety_reference(*a)):
        a = [x.clone() if isinstance(x, torch.Tensor) else x for x in args]
        run(a)
        copies.append(a)
    for i in SAFETY_OUTPUTS:
        torch.testing.assert_close(copies[0][i], copies[1][i], atol=0, rtol=0)
    assert copies[0][22].sum() > 0 and copies[0][24].sum() > 0
    assert copies[0][23].sum() == copies[0][22].sum() and copies[0][25].sum() == copies[0][24].sum()


def test_the_backstop_and_the_soft_cost():
    args = _safety_args(1, torch.Generator().manual_seed(0), hand=3, table=3)
    args[0] = torch.tensor([[60.0, 30.0, 0.0]])        # one body far above the old 45 N instant limit
    args[1] = torch.zeros(1, dtype=torch.bool)
    args[2] = torch.tensor([0.0])
    args[15] = torch.zeros(1, dtype=torch.bool)
    args[17], args[18], args[19] = torch.zeros(1), torch.zeros(1, dtype=torch.bool), torch.zeros(1)
    args[20], args[21] = torch.zeros(1, dtype=torch.int64), torch.zeros(1, dtype=torch.bool)
    launch = KernelLaunch(osafe._object_safety_tick, "cpu")
    for _ in range(3):
        launch(1, args)
    assert not bool(args[18][0])                                     # 90 N total, the EMA far below 100 N: no ending
    assert args[19][0] == pytest.approx(3 * min(0.05 * (35.0 + 5.0), 3.0) / 240.0, rel=1e-5)
    assert args[22].tolist() == [1.0, 0.0] and args[23].tolist() == [1.0, 0.0, 0.0]    # the old rule's instant trigger
    args[2] = torch.tensor([50.0])                                 # the arm joins: 140 N total
    for _ in range(40):
        launch(1, args)
    assert bool(args[18][0]) and args[17][0] >= 100.0


def test_a_new_episode_high_resets_every_record_to_its_hold_window_best_unpaid():
    """The user 11-29: at a new episode high every open (or tracked) quantity's B becomes its best of the
    confirmed row's hold window - the ring's last row_hold values, this step's included -, unpaid beyond the step's own
    payment, which is settled first: the same as without the reset (Codex review of 7e296ca9, #8) where the rebase is
    better (a worse one is charged since 12-02: test_a_worse_new_high_rebase_is_charged_on_its_tick...)."""
    rng = torch.Generator().manual_seed(11)
    args = _state(64, rng, "T")
    args[I["supported"]] = torch.ones(64, dtype=torch.bool)
    args[I["failed"]] = torch.zeros(64, dtype=torch.bool)
    args[I["drop"]] = torch.zeros(64, dtype=torch.bool)
    args[I["valid"]] = torch.ones(64, dtype=torch.bool)                  # every palm value a sample
    args[I["level"]] = torch.full((64,), 4, dtype=torch.long)            # bound row B2: confirmed B1 (id 3)
    args[I["confirmed"]] = torch.full((64,), 3, dtype=torch.long)
    args[I["delta_h"]] = torch.ones(64, dtype=torch.long)
    args[I["history_count"]] = torch.full((64,), 100, dtype=torch.long)
    palm = bp.QUANTITY_NAMES.index("palm_position_error")
    args[I["history"]][:, :, palm] = 0.5
    slot = 100 % 60
    args[I["history"]][:, (slot - 5) % 60, palm] = 0.01                  # inside the 12-interval window
    args[I["history"]][:, (slot - 20) % 60, palm] = 0.001                # outside it
    args[I["best"]][:, palm] = 0.3
    args[I["history"]][:, :, palm + 1] = 0.0                              # the rotation's rebase better too: no charge
    args[I["new_high"]] = torch.ones(64, dtype=torch.bool)
    reset = _run(args, kernel=False)
    values_now = torch.isfinite(args[I["palm"]])
    expected = torch.minimum(torch.full((64,), 0.01), args[I["palm"]]).where(values_now, torch.full((64,), 0.01))
    torch.testing.assert_close(reset[I["best"]][:, palm], expected)
    args[I["new_high"]] = torch.zeros(64, dtype=torch.bool)
    ordinary = _run(args, kernel=False)
    term = bp.TERMS.index("palm_progress")
    assert (ordinary[I["rate"]][:, term] > 0.0).any()
    assert torch.equal(reset[I["rate"]][:, term], ordinary[I["rate"]][:, term])


GOAL_TERM = bp.TERMS.index("object_goal_progress")
P_RATE, R_RATE = (bp.rates_of(q, "T")[1] for q in bp.QUANTITIES[bp.GOAL_QUANTITIES])          # 75 per m, 8 per rad


def _lift_one(row="11", started=True):
    """One environment at the named row, held, supported, nothing failed or halted, the goal at 0.40 m straight above the
    object and not turned, the lift started (B10 confirmed) where ``started``, the goal's records pending and unarmed."""
    args = _one("T", row)
    for name in ("failed", "drop", "severe", "excessive"):
        args[I[name]] = torch.zeros(1, dtype=torch.bool)
    args[I["lift_started"]] = torch.tensor([started])
    args[I["object_pose"]][0, 3:] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    args[I["goal_pose"]] = args[I["object_pose"]].clone()
    args[I["goal_pose"]][0, 2] = 0.4
    args[I["history"]] = torch.full_like(args[I["history"]], float("nan"))
    args[I["history_count"]] = torch.tensor([100])
    return args


def _lift_step(args, z, kernel, turn=0.0, **values):
    """One step with the object at the height ``z`` [m], turned by ``turn`` [rad] from its goal; returns the goal term's
    payment."""
    args[I["object_pose"]][0, 2:] = torch.tensor([z, math.sin(0.5 * turn), 0.0, 0.0, math.cos(0.5 * turn)])
    for name, value in values.items():
        old = args[I[name]]
        args[I[name]] = torch.as_tensor([value], dtype=old.dtype) if isinstance(old, torch.Tensor) else value
    if kernel:
        KernelLaunch(bp._best_progress_step, "cpu")(1, args)
    else:
        bp.best_progress_reference(*args)
    return float(args[I["rate"]][0, GOAL_TERM]) * DT


def _goal_state(args):
    """Of the position's and the rotation's record: B, the armed bit, the origin and the funded level, as lists of two."""
    return SimpleNamespace(best=args[I["best"]][0, bp.GOAL_QUANTITIES].tolist(), armed=args[I["goal_armed"]][0].tolist(),
                           origin=args[I["goal_origin"]][0].tolist(), funded=args[I["goal_funded"]][0].tolist(),
                           paid=args[I["goal_paid"]][0].tolist())


@pytest.mark.parametrize("kernel", [False, True])
def test_a_clear_returns_only_the_funded_part_of_the_way(kernel):
    """Codex round 2 on f1b9b3e87 (the goal at 0.40 m): 0.20 (B10's confirmation, registered) -> 0.24 (+3) -> 0.30 held, unsupported
    (+4.5: no support rule in the lift phase, the user 11-30) -> 0.20: the clear returns the funded 7.5 - the cycle
    nets 0; F = 0 after it. The funded level stays the safeguard: a failure step's advance of B is unpaid and unfunded,
    and the next clear returns the paid 3 alone (not 7.5)."""
    args = _lift_one()
    assert _lift_step(args, 0.20, kernel) == 0.0
    assert _lift_step(args, 0.24, kernel) == pytest.approx(3.0, abs=1e-4)
    assert _goal_state(args).funded == pytest.approx([0.04, 0.0], abs=1e-6)
    assert args[I["critic"]][0, bp.CLAW_COLUMN + 2].item() == pytest.approx(0.04, abs=1e-6)
    assert _lift_step(args, 0.30, kernel, supported=False) == pytest.approx(4.5, abs=1e-4)
    assert _goal_state(args).best[0] == pytest.approx(0.10, abs=1e-6)
    assert _goal_state(args).funded[0] == pytest.approx(0.10, abs=1e-6)
    assert _lift_step(args, 0.20, kernel, supported=True) == pytest.approx(-7.5, abs=1e-4)
    assert _goal_state(args).funded == pytest.approx([0.0, 0.0], abs=1e-6) and _goal_state(args).armed == [False, False]
    assert float(args[I["episode"]][0, GOAL_TERM]) == pytest.approx(0.0, abs=1e-4)
    # A failure step's progress is unpaid and unfunded: the next clear returns the paid part only.
    args = _lift_one()
    _lift_step(args, 0.20, kernel)
    assert _lift_step(args, 0.24, kernel) == pytest.approx(3.0, abs=1e-4)
    assert _lift_step(args, 0.30, kernel, failed=True) == 0.0
    assert _goal_state(args).funded[0] == pytest.approx(0.04, abs=1e-6)
    assert _lift_step(args, 0.20, kernel, failed=False) == pytest.approx(-3.0, abs=1e-4)


@pytest.mark.parametrize("kernel", [False, True])
def test_a_non_finite_error_pays_nothing_and_an_install_registers_uncapped(kernel):
    """Codex round 7, #4: after 12 of funded progress a z of +inf is no value (no clear, no payment, B kept) - never
    capped into a finite one; an install registers the raw value, not one capped at the lane's previous origin."""
    args = _lift_one()
    _lift_step(args, 0.20, kernel)
    assert _lift_step(args, 0.36, kernel) == pytest.approx(12.0, abs=1e-4)
    assert _lift_step(args, float("inf"), kernel) == 0.0
    state = _goal_state(args)
    assert state.best[0] == pytest.approx(0.04, abs=1e-6)
    assert state.armed[0] and state.funded[0] == pytest.approx(0.16, abs=1e-6)
    args = _lift_one()
    args[I["goal_origin"]] = torch.tensor([[0.05, 0.1]])
    args[I["install"]], args[I["include"]] = 1, torch.ones(1, dtype=torch.bool)
    _lift_step(args, 0.25, kernel, turn=0.5)
    state = _goal_state(args)
    assert state.best == pytest.approx([0.15, 0.5], abs=1e-6) and state.origin == pytest.approx([0.15, 0.5], abs=1e-6)


@pytest.mark.parametrize("kernel", [False, True])
def test_the_lift_row_guidance_pays_only_while_held(kernel):
    """The user 11-30 ("可以"), as bb91ec194 of the sibling line: on the lift rows the palm (and every guidance quantity
    but the goal's errors) pays only while the object is held - unheld, its gate is closed and B follows unpaid; the table
    phase is not affected."""
    palm, palm_term = bp.QUANTITY_NAMES.index("palm_position_error"), bp.TERMS.index("palm_progress")
    for row, paid in (("11", False), ("B3", True)):
        lane = _one("T", row)
        lane[I["palm"]] = torch.tensor([0.05])
        _lift_step(lane, 0.20, kernel)
        lane[I["palm"]] = torch.tensor([0.03])
        _lift_step(lane, 0.20, kernel, held=False)
        assert (float(lane[I["rate"]][0, palm_term]) > 0.0) == paid, row
        assert float(lane[I["best"]][0, palm]) == pytest.approx(0.03)


@pytest.mark.parametrize("kernel", [False, True])
def test_new_best_errors_pay_75_per_m_and_8_per_rad_from_b10s_confirmation_only(kernel):
    """The user 11-30 (the lift's best-so-far shaping) and 12-27 (the goal pose, one ruler for every goal): the position error
    pays 75 per m and the rotation error 8 per rad of a NEW best only, whatever they were at the start, on the lift rows once
    the lift started - pending before B10's confirmation, the first values at the confirming boundary unpaid, a way right
    after paid, a regress short of the clear or a return nothing; nothing farther off than the start, nothing on a table row,
    nothing for a pose that is no number."""
    layout, _ = _tables("T")
    start = 1.0
    # At B10, counting its hold (the lift not started): pending at every pose.
    args = _lift_one("B10", started=False)
    for z in (0.30, 0.35):
        assert _lift_step(args, z, kernel, turn=0.5) == 0.0 and all(map(math.isnan, _goal_state(args).best))
    # The boundary that confirms B10 (row 11 bound, the lift started): unpaid first values.
    assert _lift_step(args, 0.20, kernel, turn=start, level=layout.lift_row, confirmed=layout.final_hold_row, delta_h=1,
                      lift_started=True, goal_started=True) == 0.0
    assert _goal_state(args).best == pytest.approx([0.20, start]) == _goal_state(args).origin
    # A way or a turn right after pays; a regress and a return nothing; a new best again.
    paid = [_lift_step(args, z, kernel, turn=turn, delta_h=0, goal_started=False)
            for z, turn in ((0.30, 1.0), (0.30, 0.9), (0.29, 1.0), (0.30, 0.9), (0.32, 0.6))]
    assert paid == pytest.approx([P_RATE * 0.10, R_RATE * 0.1, 0.0, 0.0, P_RATE * 0.02 + R_RATE * 0.3], abs=1e-4)
    assert _goal_state(args).best == pytest.approx([0.08, 0.6])
    assert _goal_state(args).paid == pytest.approx([P_RATE * 0.12, R_RATE * 0.4], abs=1e-3)
    # The same way pays the same from a start farther off.
    far = _lift_one()
    assert [_lift_step(far, z, kernel, turn=turn) for z, turn in ((-0.20, 2.5), (-0.10, 2.4))] == pytest.approx(
        [0.0, P_RATE * 0.10 + R_RATE * 0.1], abs=1e-4)
    table = _lift_one("B10")
    assert _lift_step(table, 0.30, kernel, turn=0.5) == 0.0 and _lift_step(table, 0.40, kernel) == 0.0
    lane = _lift_one()
    lane[I["goal_pose"]][0, 0] = math.nan
    assert _lift_step(lane, 0.20, kernel) == 0.0 and _lift_step(lane, 0.40, kernel) == 0.0
    assert math.isnan(_goal_state(lane).best[0])


def test_the_goal_clear_returns_the_regress_once_and_the_re_lift_pays_again():
    """The hold-break claw-back (the user 11-30, "你举高之后突然退步也只在那一步扣分回来"): armed by a paid new best, the first
    regress of 2.5 cm from the record returns in one lump the record's payment above the value (75 x (v - B), v not
    above the record's origin - its value at B10's confirmation (C's until 12-02), 36d195caf: never more than the
    record paid since) and resets B to the
    value; disarmed, a further regress is free; a re-lift pays again from there and re-arms (a break / re-lift cycle
    nets 0); a set-down's small regress clears nothing (the put-back's "any regress" trigger removed 12-11), only
    2.5 cm do; an unheld drop clears (settled before the freeze); a failure step
    clears nothing (Codex round 3 on d070e7bcd, #2: B, F and the armed bit stay together); the switch installs no
    goal error. Kernel and torch reference alike."""
    layout, rows = _tables("T")
    assert not rows["switch_q"][bp.GOAL_QUANTITIES].any()
    for kernel in (True, False):
        args = _lift_one()
        assert [_lift_step(args, z, kernel) for z in (0.20, 0.35)] == pytest.approx([0.0, P_RATE * 0.15], abs=1e-4)
        assert _goal_state(args).armed == [True, False]
        assert _lift_step(args, 0.33, kernel) == 0.0                              # 2 cm: no clear
        assert _lift_step(args, 0.32, kernel) == pytest.approx(-P_RATE * 0.03, abs=1e-4)   # 3 cm: one lump
        assert _goal_state(args).best[0] == pytest.approx(0.08) and not _goal_state(args).armed[0]
        assert _lift_step(args, 0.25, kernel) == 0.0                              # disarmed: free
        assert _lift_step(args, 0.36, kernel) == pytest.approx(P_RATE * 0.04, abs=1e-4)    # re-lifted: paid again
        assert _goal_state(args).armed[0]
        # The episode's net: 75 x 16 cm - the best reached, no centimetre twice.
        assert float(args[I["episode"]][0, GOAL_TERM]) == pytest.approx(P_RATE * 0.16, rel=1e-4)
        assert _goal_state(args).paid == pytest.approx([P_RATE * 0.16, 0.0], rel=1e-4)
        # A set-down (the hand off the object: unheld) 1 cm below the record clears nothing: armed, B kept.
        assert _lift_step(args, 0.35, kernel, held=False) == 0.0 and _goal_state(args).armed[0]
        assert _goal_state(args).best[0] == pytest.approx(0.04)
        # Held again: 2.4 cm below the record nothing, 2.6 cm the 2.5 cm trigger's one lump.
        assert _lift_step(args, 0.336, kernel, held=True) == 0.0 and _goal_state(args).armed[0]
        assert _lift_step(args, 0.334, kernel) == pytest.approx(-P_RATE * 0.026, abs=1e-4)
        assert not _goal_state(args).armed[0]
        # An unheld drop below the starting height after a re-lift: back to the starting height only (the cap).
        assert _lift_step(args, 0.38, kernel) == pytest.approx(P_RATE * 0.046, abs=1e-4)
        assert _lift_step(args, 0.05, kernel, held=False) == pytest.approx(-P_RATE * 0.18, abs=1e-4)
        assert _goal_state(args).best[0] == pytest.approx(0.20)
        assert float(args[I["episode"]][0, GOAL_TERM]) == pytest.approx(0.0, abs=1e-4)
        assert _goal_state(args).origin[0] == pytest.approx(0.20)                   # the value at B10
        assert args[I["critic"]][0, bp.CLAW_COLUMN].item() == pytest.approx(0.20)
        # A failure step clears nothing: B, F and the armed bit stay together.
        lane = _lift_one()
        _lift_step(lane, 0.20, kernel)
        _lift_step(lane, 0.36, kernel)
        assert _lift_step(lane, 0.30, kernel, failed=True) == 0.0 and _goal_state(lane).armed[0]
        assert _goal_state(lane).best[0] == pytest.approx(0.04) and _goal_state(lane).funded[0] == pytest.approx(0.16)


@pytest.mark.parametrize("kernel", [False, True])
def test_the_position_and_the_rotation_have_their_own_cap_freeze_and_clear(kernel):
    """The spec 12-27: the two errors are two records. Each is capped at its own start - turned beyond the start while coming
    closer, the way pays and the turn back up to the start does not -; each has its own clear, 2.5 cm and 12.5 deg, which
    returns its own payment alone and leaves the other's record, arming and funding; while the object is not held neither
    pays, and both keep their records."""
    args, clear = _lift_one(), math.radians(12.5)
    assert _lift_step(args, 0.20, kernel, turn=1.0) == 0.0
    assert _lift_step(args, 0.25, kernel, turn=1.5) == pytest.approx(P_RATE * 0.05, abs=1e-4)
    assert _goal_state(args).best == pytest.approx([0.15, 1.0]) and _goal_state(args).armed == [True, False]
    assert _lift_step(args, 0.25, kernel, turn=1.0) == 0.0
    assert _lift_step(args, 0.25, kernel, turn=0.5) == pytest.approx(R_RATE * 0.5, abs=1e-4)
    before = _goal_state(args)
    assert before.armed == [True, True] and before.funded == pytest.approx([0.05, 0.5], abs=1e-6)
    # The turn's clear alone, just beyond 12.5 deg.
    assert _lift_step(args, 0.25, kernel, turn=0.5 + clear - 0.01) == 0.0
    assert _lift_step(args, 0.25, kernel, turn=0.5 + clear + 0.01) == pytest.approx(-R_RATE * (clear + 0.01), abs=1e-4)
    state = _goal_state(args)
    assert state.armed == [True, False] and state.best == pytest.approx([0.15, 0.5 + clear + 0.01], abs=1e-6)
    assert state.funded == pytest.approx([0.05, 0.5 - clear - 0.01], abs=1e-6)
    # The way's clear alone, with the turn at a new best.
    assert _lift_step(args, 0.22, kernel, turn=0.6) == pytest.approx(
        -P_RATE * 0.03 + R_RATE * (clear + 0.01 - 0.1), abs=1e-4)
    state = _goal_state(args)
    assert state.armed == [False, True] and state.best == pytest.approx([0.18, 0.6], abs=1e-6)
    # Not held: nothing for either, both records kept; held again only what is beyond them.
    assert _lift_step(args, 0.30, kernel, turn=0.3, held=False) == 0.0
    assert _goal_state(args).best == pytest.approx([0.18, 0.6], abs=1e-6)
    assert _lift_step(args, 0.23, kernel, turn=0.55, held=True) == pytest.approx(P_RATE * 0.01 + R_RATE * 0.05, abs=1e-4)
    assert _goal_state(args).paid == pytest.approx([P_RATE * 0.03, R_RATE * 0.45], abs=1e-3)
    claw = args[I["critic"]][0, bp.CLAW_COLUMNS].tolist()
    state = _goal_state(args)
    assert claw == pytest.approx([state.origin[0], 1.0, state.funded[0], state.origin[1], 1.0, state.funded[1]], abs=1e-6)


@pytest.mark.parametrize("kernel", [False, True])
def test_the_goals_records_start_again_within_an_episode(kernel):
    """goal_started in the middle of a lift: the step's errors become the records unpaid - also where they are far better or
    worse than the records before, no clear of the way lost -, the new caps, unarmed and unfunded; the next progress pays from
    there; what was paid before stays paid."""
    for z, turn in ((0.38, 0.1), (0.10, 2.0)):
        args = _lift_one()
        _lift_step(args, 0.20, kernel, turn=1.0)
        first = _lift_step(args, 0.30, kernel, turn=0.5)
        assert first == pytest.approx(P_RATE * 0.10 + R_RATE * 0.5, abs=1e-4)
        assert _lift_step(args, z, kernel, turn=turn, goal_started=True) == 0.0
        state = _goal_state(args)
        assert state.best == pytest.approx([0.40 - z, turn], abs=1e-6) and state.origin == pytest.approx(state.best, abs=1e-6)
        assert state.armed == [False, False] and state.funded == [0.0, 0.0]
        assert state.paid == pytest.approx([P_RATE * 0.10, R_RATE * 0.5], abs=1e-3)
        assert _lift_step(args, z - 0.10, kernel, turn=turn + 0.5, goal_started=False) == 0.0       # beyond the new caps
        assert _lift_step(args, z + 0.01, kernel, turn=turn - 0.05) == pytest.approx(P_RATE * 0.01 + R_RATE * 0.05, abs=1e-4)


def test_a_restore_installs_the_goals_errors_unarmed_and_pending_before_b10():
    """A continuation-pool install takes the two records at the restored state's values, their clears unarmed - nothing
    for a way the episode did not make; a restore before B10's confirmation (the pool's only donors since 12-02) leaves them
    pending, the first values after the confirmation unpaid; later new bests pay from there. Kernel and torch reference
    alike."""
    for kernel in (True, False):
        args = _lift_one(started=True)
        args[I["goal_armed"]] = torch.tensor([[True, True]])
        assert _lift_step(args, 0.35, kernel, turn=0.4, install=1, include=True) == 0.0
        assert _goal_state(args).best == pytest.approx([0.05, 0.4]) and _goal_state(args).armed == [False, False]
        args[I["install"]] = 0
        assert _lift_step(args, 0.36, kernel, turn=0.4) == pytest.approx(P_RATE * 0.01, abs=1e-4)
        fresh = _lift_one(started=False)
        assert _lift_step(fresh, 0.35, kernel, install=1, include=True) == 0.0
        assert all(map(math.isnan, _goal_state(fresh).best))
        fresh[I["install"]] = 0
        assert _lift_step(fresh, 0.35, kernel) == 0.0                           # before B10's confirmation: pending
        fresh[I["lift_started"]] = torch.tensor([True])
        assert _lift_step(fresh, 0.36, kernel, goal_started=True) == 0.0        # at the confirmation: unpaid
        assert _lift_step(fresh, 0.37, kernel, goal_started=False) == pytest.approx(P_RATE * 0.01, abs=1e-4)


def test_the_table_region_level():
    """The user 11-30: TABLE_REGION_RATE / (1 + (x / 0.195)^6 + (y / 0.29)^6) per control step of the object's root
    relative to the environment origin - the full rate at the origin, half on the axes' ends, a nearly flat core over
    the native starts (>= 0.96 at x +-10, y +-15 cm), small at the edges -, in the guidance window judged at the
    step-start row (the interval confirming 10.0 pays, a lift row does not), only supported, running, without a failure
    and with a finite position (layout T's arm over its guidance window A0 .. B10: test_the_arms_gates_on_layout_t).
    Kernel and torch reference alike."""
    layout, _ = _tables("T")
    names = [row.name for row in layout.rows]
    window, lift = names.index("B1") + 1, names.index("11") + 1
    offsets = [(0.0, 0.0), (0.195, 0.0), (0.0, -0.29), (-0.25, 0.0), (0.10, 0.15), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0),
               (0.0, 0.0), (0.0, 0.0), (float("nan"), 0.0), (0.30, 0.35), (0.195, 0.29)]
    n = len(offsets)
    args = _state(n, torch.Generator().manual_seed(21), "T")
    for name in ("drop", "failed", "severe", "excessive"):
        args[I[name]] = torch.zeros(n, dtype=torch.bool)
    args[I["supported"]] = torch.ones(n, dtype=torch.bool)
    args[I["origins"]] = torch.tensor([[0.3, -0.1, 0.0]]).expand(n, 3).clone()
    args[I["object_pose"]][:, :2] = args[I["origins"]][:, :2] + torch.tensor(offsets)
    level = torch.full((n,), window)
    level[8:10] = lift
    args[I["level"]], args[I["confirmed"]] = level, level - 1
    args[I["delta_h"]] = torch.zeros(n, dtype=torch.int64)
    args[I["delta_h"]][9] = 1                                   # this interval confirmed 10.0 (and so entered 11)
    args[I["supported"]][5] = False
    args[I["failed"]][6] = True
    args[I["drop"]][7] = True
    ax, ay = bp.TABLE_REGION_HALF_AXES_M
    quality = [1.0 / (1.0 + (x / ax) ** 6 + (y / ay) ** 6) for x, y in offsets]
    expected = torch.tensor([q if i not in (5, 6, 7, 8, 10) else 0.0 for i, q in enumerate(quality)])
    expected = expected * bp.TABLE_REGION_RATE
    for kernel in (True, False):
        out = _run(args, kernel=kernel)
        paid = out[I["rate"]][:, bp.TERMS.index(bp.TABLE_REGION_TERM)] * DT
        torch.testing.assert_close(paid, expected, rtol=1e-5, atol=1e-9)
    assert expected[1] == pytest.approx(0.5 * bp.TABLE_REGION_RATE) and expected[4] > 0.96 * bp.TABLE_REGION_RATE
    assert expected[0] == pytest.approx(0.015) and expected[12] == pytest.approx(0.005)
    assert 0.1 * bp.TABLE_REGION_RATE < expected[3] < 0.2 * bp.TABLE_REGION_RATE
    # Nothing at an install (the seed or a restore pays no step).
    args[I["install"]], args[I["include"]] = 1, torch.ones(n, dtype=torch.bool)
    args[I["rate"]] = torch.zeros(n, T)
    assert not _run(args)[I["rate"]].any()


def test_the_step_start_row_is_h_minus_the_boundarys_change_of_h():
    """Codex round 5: the ledger's step-start row is h minus the boundary's change of h (ladder.LadderState
    .step_h_delta): the boundary confirming row 11 starts at B10 - the table region level open there. Kernel and torch
    reference alike (until 12-11 also a put-back's negative change, removed with it)."""
    layout = _layout("T")
    names = [row.name for row in layout.rows]
    region = bp.TERMS.index(bp.TABLE_REGION_TERM)
    for kernel in (True, False):
        for delta, paid in ((1, True),):
            args = _one("T", "11")
            args[I["region_rate"]] = f32(bp.TABLE_REGION_RATE)
            args[I["object_pose"]][0, :2] = args[I["origins"]][0, :2]
            args[I["confirmed"]] = torch.tensor([names.index("11")])          # h at the final hold
            args[I["delta_h"]] = torch.tensor([delta])
            if kernel:
                KernelLaunch(bp._best_progress_step, "cpu")(1, args)
            else:
                bp.best_progress_reference(*args)
            assert (float(args[I["rate"]][0, region]) > 0.0) == paid, (kernel, delta)


def _freeze_step(args, kernel, interval, **values):
    """One step with the interval maxima ``interval`` (INSIDE / OUTSIDE) and the named inputs; returns the step's
    payment per term."""
    args[I["interval_max"]] = interval.clone()
    for name, value in values.items():
        old = args[I[name]]
        args[I[name]] = torch.as_tensor([value], dtype=old.dtype) if isinstance(old, torch.Tensor) else value
    if kernel:
        KernelLaunch(bp._best_progress_step, "cpu")(1, args)
    else:
        bp.best_progress_reference(*args)
    return args[I["rate"]][0] * DT


@pytest.mark.parametrize("kernel", [False, True])
def test_inside_the_final_tolerance_the_hand_quantities_keep_paying(kernel):
    """The user 12-07 (the freeze of the same day removed: the guidance must not saturate at B10's gate): with every
    tick of the step within the final hold's palm and pad limits the palm and the joint errors pay new bests and keep
    their records exactly as outside. Kernel and torch reference alike."""
    palm_term, finger_term = bp.TERMS.index("palm_progress"), bp.TERMS.index("finger_progress")
    joint = bp.QUANTITY_NAMES.index("joint_error_rms")
    palm_rate, joint_rate = B_RATE["palm_position_error"], B_RATE["joint_error_rms"]
    args = _one("T", "B5")
    args[I["qualified"]] = torch.ones(1, dtype=torch.bool)       # the coupling factor 1

    def step(palm, rms, interval):
        paid = _freeze_step(args, kernel, interval, palm=palm, joint_rms=rms)
        return float(paid[palm_term]), float(paid[finger_term])

    assert step(0.10, 0.50, OUTSIDE) == (0.0, 0.0)
    assert step(0.08, 0.45, OUTSIDE) == pytest.approx((palm_rate * 0.02, joint_rate * 0.05), rel=1e-4)
    assert step(0.05, 0.30, INSIDE) == pytest.approx((palm_rate * 0.03, joint_rate * 0.15), rel=1e-4)
    assert step(0.09, 0.50, INSIDE) == (0.0, 0.0)                      # a record: the regress is free
    assert float(args[I["best"]][0, 0]) == pytest.approx(0.05) and float(args[I["best"]][0, joint]) == pytest.approx(0.30)
    assert float(args[I["gap"]][0, 0]) == pytest.approx(0.04, abs=1e-6)
    assert step(0.04, 0.20, INSIDE) == pytest.approx((palm_rate * 0.01, joint_rate * 0.10), rel=1e-4)
    assert float(args[I["episode"]][0, palm_term]) == pytest.approx(palm_rate * 0.06, rel=1e-4)


@pytest.mark.parametrize("kernel", [False, True])
def test_the_frontier_is_a_record_until_the_first_entry_then_two_way_and_a_cycle_nets_zero(kernel):
    """The user 12-07: at the frontier (h at B9) the finger quantities are best-so-far records until the episode's
    first step inside the final tolerance there (the latch, the critic's frontier_entered); from that step on they are
    two-way levels from the record, inside and outside alike - leaving charges, returning pays it back (the cycle nets
    0), a regress inside is charged and a progress inside paid; the palm stays a record. One row earlier (h at B8) an
    inside step does not latch: the records go on."""
    palm_term, finger_term = bp.TERMS.index("palm_progress"), bp.TERMS.index("finger_progress")
    joint = bp.QUANTITY_NAMES.index("joint_error_rms")
    palm_rate, joint_rate = B_RATE["palm_position_error"], B_RATE["joint_error_rms"]
    args = _one("T", "B10")
    args[I["qualified"]] = torch.ones(1, dtype=torch.bool)

    def step(rms, interval, palm=0.10):
        paid = _freeze_step(args, kernel, interval, palm=palm, joint_rms=rms)
        return float(paid[finger_term]), float(paid[palm_term])

    def entered():
        return bool(args[I["frontier_entered"]][0]), float(args[I["critic"]][0, bp.ENTERED_COLUMN])

    assert step(0.5, OUTSIDE) == (0.0, 0.0)
    assert step(0.7, OUTSIDE) == (0.0, 0.0)                        # a record: the regress is free
    assert step(0.4, OUTSIDE)[0] == pytest.approx(joint_rate * 0.1, rel=1e-4)
    assert entered() == (False, 0.0)
    # The first entry latches; two-way from the record 0.4 on this step already; the palm a record.
    assert step(0.3, INSIDE, palm=0.06) == pytest.approx((joint_rate * 0.1, palm_rate * 0.04), rel=1e-4)
    assert entered() == (True, 1.0)
    assert float(args[I["best"]][0, joint]) == pytest.approx(0.3)
    assert step(0.6, OUTSIDE, palm=0.08) == pytest.approx((-joint_rate * 0.3, 0.0), abs=1e-6)     # leaving charges
    assert step(0.3, INSIDE, palm=0.06) == pytest.approx((joint_rate * 0.3, 0.0), abs=1e-6)       # returning: nets 0
    assert step(0.35, INSIDE, palm=0.06)[0] == pytest.approx(-joint_rate * 0.05, rel=1e-4)      # a regress inside
    assert step(0.25, INSIDE, palm=0.06)[0] == pytest.approx(joint_rate * 0.1, rel=1e-4)        # a progress inside
    assert float(args[I["episode"]][0, finger_term]) == pytest.approx(joint_rate * 0.25, rel=1e-3, abs=1e-6)
    # h at B8: inside does not latch, the records go on.
    args = _one("T", "B9")
    args[I["qualified"]] = torch.ones(1, dtype=torch.bool)
    assert step(0.5, OUTSIDE) == (0.0, 0.0)
    assert step(0.3, INSIDE)[0] == pytest.approx(joint_rate * 0.2, rel=1e-4)
    assert step(0.6, INSIDE) == (0.0, 0.0) and entered() == (False, 0.0)


@pytest.mark.parametrize("kernel", [False, True])
def test_the_errors_pay_inside_row_12s_band_and_a_b10_at_the_goal_registers_its_origin(kernel):
    """The user 12-07 (the goal at 0.40 m): within row 12's 2 cm of the goal the way pays its new bests as anywhere (no
    freeze); its 2.5 cm clear is unchanged. B10 confirmed in the air at the goal (0.1 mm from it, the outlier of
    aot_fr3_nextrun_20261207 under the freeze, which left the record pending into an uncapped origin): its boundary registers
    0.1 mm, every later value is capped there and the episode's payment stays within it."""
    assert GOAL_FINAL_POSITION_M == 0.02
    args = _lift_one()
    assert _lift_step(args, 0.20, kernel) == 0.0                   # B10's value registers
    assert _lift_step(args, 0.30, kernel) == pytest.approx(7.5, abs=1e-4)
    assert _lift_step(args, 0.39, kernel) == pytest.approx(P_RATE * 0.09, abs=1e-3)   # 1 cm from the goal: paid
    assert _lift_step(args, 0.40, kernel) == pytest.approx(P_RATE * 0.01, abs=1e-3)
    assert _lift_step(args, 0.41, kernel) == 0.0                   # a regress short of the clear
    assert float(args[I["episode"]][0, GOAL_TERM]) == pytest.approx(P_RATE * 0.20, abs=1e-3)
    assert _lift_step(args, 0.37, kernel) == pytest.approx(-P_RATE * 0.03, abs=1e-3)   # the 2.5 cm clear
    args = _lift_one()
    assert _lift_step(args, 0.3999, kernel) == 0.0
    state = _goal_state(args)
    assert state.best[0] == pytest.approx(1e-4, abs=1e-7) and state.origin[0] == state.best[0]
    assert [_lift_step(args, z, kernel) for z in (0.37, 0.384, 0.3999)] == pytest.approx([0.0, 0.0, 0.0], abs=1e-5)
    assert _lift_step(args, 0.40, kernel) == pytest.approx(P_RATE * 1e-4, abs=1e-5)
    assert float(args[I["episode"]][0, GOAL_TERM]) <= P_RATE * 1e-4 + 1e-5

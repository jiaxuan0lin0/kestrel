"""The near-hold check's verdict with pass 2 held for pass 1's survivors only (12-01, task/tools/
near_hold_check.py HoldStream): the same accepts as the rule over every pass of every candidate (the tool before 12-01),
on random per-pass outcomes around the fall limits."""
from __future__ import annotations

import math

import numpy as np

from manipulation.tasks.kestrel.core.mdp.arm_starts import KIND_HOVER
from manipulation.tasks.kestrel.task.tools.near_hold_check import (
    FALL_LIMITS_BY_KIND, MOTION, REJECT_CAUSES, STATS, fall_limits_of, pass_rejects, summary, verdict)

PASSES = 2


def _before_1201(out: dict, held: np.ndarray) -> np.ndarray:
    """The reject rule of the tool before 12-01 (every pass held), verbatim but for ``held`` = stored."""
    count = out["cause"].shape[1]
    failed = out["cause"] >= 0
    first = np.where(failed.any(0), out["cause"][failed.argmax(0), np.arange(count)], -1)
    kind = out["start_kind"][0]
    limits = np.array([FALL_LIMITS_BY_KIND.get(int(k), FALL_LIMITS_BY_KIND[0]) for k in kind], dtype=float).T
    with np.errstate(invalid="ignore"):
        moved = ((np.nan_to_num(out["shift_mm"]) > limits[0]) | (np.nan_to_num(out["rotation_deg"]) > limits[1])
                 | (np.nan_to_num(out["end_speed_mm_s"]) > limits[2])
                 | (np.nan_to_num(out["end_angular_speed_deg_s"]) > limits[3])).any(0)
    fallback = (out["start_kind"] == KIND_HOVER).any(0)
    return np.where(~held, REJECT_CAUSES.index("not_stored"), np.where(
        fallback, REJECT_CAUSES.index("ik_fallback"),
        np.where(first >= 0, first, np.where(moved, REJECT_CAUSES.index("object_moved"), -1))))


def _outcomes(count: int, seed: int) -> tuple[dict, np.ndarray]:
    rng = np.random.default_rng(seed)
    stored = rng.random(count) > 0.02
    kind = rng.integers(0, 2, count)
    # The reset IK is deterministic for a pinned start (jitter and dh pinned): a fallback falls back in every pass.
    fallback = rng.random(count) < 0.01
    out = {"held": np.repeat(stored[None], PASSES, 0),
           "start_kind": np.where(fallback, KIND_HOVER, kind)[None].repeat(PASSES, 0),
           "cause": np.where(rng.random((PASSES, count)) < 0.03, rng.integers(0, 3, (PASSES, count)), -1),
           "shift_mm": rng.uniform(0.0, 60.0, (PASSES, count)), "rotation_deg": rng.uniform(0.0, 35.0, (PASSES, count)),
           "end_speed_mm_s": rng.uniform(0.0, 25.0, (PASSES, count)),
           "end_angular_speed_deg_s": rng.uniform(0.0, 15.0, (PASSES, count))}
    # A lane that ended early has no motion (nan), as the tool records.
    for name in MOTION:
        out[name] = np.where(out["cause"] >= 0, math.nan, out[name])
    for name in ("cause", "start_kind"):
        out[name] = np.where(stored[None], out[name], -1)
    for name in MOTION:
        out[name] = np.where(stored[None], out[name], math.nan)
    return out, stored


def _survivors_only(out: dict) -> dict:
    """``out`` as HoldStream records it: pass 2 not held where pass 1 rejects."""
    first = {name: value[:1] for name, value in out.items()}
    rejected = pass_rejects(first)[0]
    blank = {"held": False, "cause": -1, "start_kind": -1, **{name: math.nan for name in MOTION}}
    return {name: np.concatenate((value[:1], np.where(rejected[None], blank[name], value[1:])))
            for name, value in out.items()}


def test_pass_two_on_survivors_keeps_every_accept_and_reject():
    for seed in range(5):
        out, stored = _outcomes(20_000, seed)
        before = _before_1201(out, stored)
        streamed = verdict(_survivors_only(out))
        assert np.array_equal(streamed["accepted"], before < 0)
        # The reject list each one lands in (fold_arm_start_rejects: physics = whole pair, ik = the tested cell, not
        # stored = none) is the same; only the named cause of a pass-1 reject can differ (pass 2's failure term over
        # pass 1's object_moved before).
        category = lambda r: np.select([r < 0, r == REJECT_CAUSES.index("not_stored"),  # noqa: E731
                                        r == REJECT_CAUSES.index("ik_fallback")], [0, 1, 2], 3)
        assert np.array_equal(category(streamed["reject"]), category(before))
        survived = stored & ~pass_rejects({name: value[:1] for name, value in out.items()})[0]
        assert np.array_equal(streamed["reject"][survived], before[survived])


def test_fall_limits_of_matches_the_per_candidate_lookup():
    kind = np.array([-1, 0, 1, 2, 1, 0, 7])
    expected = np.array([FALL_LIMITS_BY_KIND.get(int(k), FALL_LIMITS_BY_KIND[0]) for k in kind], dtype=float).T
    assert np.array_equal(fall_limits_of(kind), expected)
    custom = fall_limits_of(kind, {1: (1.0, 2.0, 3.0, 4.0)})
    assert np.array_equal(custom[:, kind == 1], np.array([[1.0, 2.0, 3.0, 4.0]] * 2).T)


def test_summary_counts_the_passes_held():
    out, _ = _outcomes(5_000, 7)
    held = _survivors_only(out)
    report = summary(verdict({**held, **{name: np.zeros(held["cause"].shape) for name in STATS}}))["all"]
    rejects = pass_rejects(held)
    assert report["pass1_rejects"] == int(rejects[0].sum())
    assert report["pass2_held"] == int(held["held"][1].sum())
    assert report["pass2_rejects"] == int(rejects[1].sum())
    assert report["candidates"] - report["accepted"] == report["pass1_rejects"] + report["pass2_rejects"] + int(
        (~held["held"][0]).sum())

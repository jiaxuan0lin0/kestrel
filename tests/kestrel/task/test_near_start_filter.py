"""The Newton near-start filter's judge and merge (scripts/kestrel/newton_producers/near_start_filter.py,
arm start table v8): a held-up start is held at one point per physics cell and gets per cell the smallest rung it
passes there (the table-support line dropped, user 12-18), unreadable holds are rejected, an IK-failed group is
rejected whole, every kept group gets one rung row (the rung keeping the most of its cells per physics cell), the merge
refuses outputs that do not match its queue, its pair file or one set of settings, and the user's grip rule of 12-18:
the 11-26 force rule rejects on-table starts only, a held-up start's forces are flagged for review (side, point,
contact row, tick) and never rejected. The hold scene feeds the training's own contact rows to the training's safety
(pads apart from their shells) and marks non-finite forces and non-unit quaternions invalid."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts" / "kestrel" / "newton_producers"))
import near_start_filter as nsf  # noqa: E402

from manipulation.tasks.kestrel.core.mdp.start_bins import NO_RUNG, START_BINS  # noqa: E402

LADDER = (0.0, 0.5, 1.0)
SETTINGS = {"target_set": "/sets/s", "dataset": None, "ladder": list(LADDER), "probe": False, "seed": 0,
            "mass_model": {"density_range_kg_m3": [300.0, 2700.0], "max_object_mass_kg": 0.5, "mass_range_min_ratio": 3.0,
                           "distribution": "uniform_mass_in_the_objects_range"},
            "eager": False}
ROWS = ("fr3_link7", "right_thumb_DP", "right_index_DP")
POINTS = nsf.hold_points(False)


def _unit(lift, ik_ok=None):
    n = len(lift)
    return {"target_id": np.arange(n, dtype=np.int64) + 7, "orientation": np.zeros(n, np.int64),
            "level": np.zeros(n, np.int64), "cell": np.arange(n, dtype=np.int64), "kind": np.ones(n, np.int64),
            "lift_m": np.asarray(lift, np.float64), "ik_ok": np.ones(n, bool) if ik_ok is None else np.asarray(ik_ok)}


def _expand(unit, ladder=LADDER):
    return nsf.expand(unit, ladder, len(POINTS["mass_u"]))


def _holds(jobs):
    from start_hold_scene import STATS

    J = len(jobs["job_cand"])
    holds = {name: np.zeros(J, np.float32) for name in STATS}
    holds["object_weight_n"][:] = 1.0
    for name in STATS[STATS.index("table_peak_row"):]:  # no flag event (the scene's initial -1)
        holds[name][:] = -1.0
    holds.update(cause=np.full(J, -1), step=np.full(J, -1), shift_mm=np.zeros(J), rotation_deg=np.zeros(J),
                 end_speed_mm_s=np.zeros(J), end_angular_speed_deg_s=np.zeros(J), invalid_state=np.zeros(J),
                 mass_kg=np.ones(J))
    return holds


def _judge(unit, jobs, holds):
    return nsf.judge(unit, jobs, holds, POINTS)


def test_the_points_are_the_cells_middles_one_per_cell_in_bin_order():
    """User 12-18: one hold point per physics cell, its middle (start_bins.test_points): the point of cell b falls in
    cell b by the environment's own cell rule (native_start_bins on the training's randomization)."""
    import torch

    from manipulation.physics.newton.pair_friction import PairFrictionCfg
    from manipulation.tasks.kestrel.core.mdp.arm_starts import feedforward_metadata
    from manipulation.tasks.kestrel.core.mdp.start_bins import native_start_bins, start_bin_spec
    from manipulation.tasks.kestrel.core.scene.friction import CLASS_SURFACE, TRAINING_FRICTION_RANGES
    from manipulation.tasks.kestrel.core.scene.object_density import target_set_mass_contract

    record = feedforward_metadata(target_set_mass_contract(False))
    spec = start_bin_spec(record, PairFrictionCfg().class_mu, record["start_bins"]["mass_range"],
                          TRAINING_FRICTION_RANGES, CLASS_SURFACE)
    assert POINTS["cells"] == START_BINS == len(POINTS["mass_u"])
    bins = native_start_bins(torch.as_tensor(POINTS["mass_u"]), torch.as_tensor(POINTS["surface"]), spec)
    assert bins.tolist() == list(range(START_BINS))


def test_a_held_point_with_non_finite_motion_or_the_invalid_latch_does_not_pass():
    """Cell 0's point: rung 0 without its motion, rung 1 with the scene's latch (overflow, non-finite state): its rung
    is 2; the other cells keep rung 0. Unreadable at every rung of every cell: rejected as invalid."""
    unit = _unit([0.02])
    jobs = _expand(unit)
    holds = _holds(jobs)
    cell0 = jobs["job_point"] == 0
    holds["shift_mm"][cell0 & (jobs["job_rung"] == 0)] = np.nan
    holds["invalid_state"][cell0 & (jobs["job_rung"] == 1)] = 1.0
    out = _judge(unit, jobs, holds)
    invalid = nsf.CAUSES.index("invalid_state")
    assert out["point_reject"][0, 0, :2].tolist() == [invalid, invalid]
    assert out["accepted"][0] and out["rung"][0].tolist() == [2] + [0] * (START_BINS - 1)
    holds["shift_mm"][:] = np.nan
    out = _judge(unit, jobs, holds)
    assert not out["accepted"][0] and out["reject"][0] == invalid
    assert out["rung"][0].tolist() == [NO_RUNG] * START_BINS


@pytest.mark.parametrize("fault", ["weight_zero", "weight_nan", "ema_nan"])
def test_a_held_point_with_an_unreadable_decision_input_is_invalid(fault):
    """Codex p3b2 High 3: a live held point needs a positive weight and finite EMA peaks."""
    unit = _unit([0.02, 0.0])
    jobs = _expand(unit, (0.0,))
    holds = _holds(jobs)
    name, value = {"weight_zero": ("object_weight_n", 0.0), "weight_nan": ("object_weight_n", np.nan),
                   "ema_nan": ("table_force_ema_max", np.nan)}[fault]
    holds[name][:] = value
    out = _judge(unit, jobs, holds)
    assert out["reject"].tolist() == [nsf.CAUSES.index("invalid_state")] * 2


def test_a_held_up_start_that_settles_on_the_table_within_the_motion_limits_passes():
    """User 12-18: the table-support line is dropped - an object that sinks a few mm and rests on the table (its whole
    weight on the table over the end window) is a valid near start while its motion stays within the limits."""
    unit = _unit([0.02])
    jobs = _expand(unit, (0.0,))
    holds = _holds(jobs)
    holds["object_table_end_max"][:] = 1.0  # the whole weight (1 N) on the table
    holds["shift_mm"][:] = 4.0
    out = _judge(unit, jobs, holds)
    assert out["accepted"][0] and out["rung"][0].tolist() == [0] * START_BINS
    holds["shift_mm"][:] = 12.0  # beyond the 10 mm shift: a drop
    out = _judge(unit, jobs, holds)
    assert not out["accepted"][0] and out["reject"][0] == nsf.CAUSES.index("object_moved")


def test_each_cell_gets_the_smallest_rung_passed_at_its_own_point():
    """No monotonicity assumed: cell 4 passes at rung 1 only, cell 8 at no rung (NO_RUNG), the others from rung 0; an
    on-table start is rung 0 in every cell; a row without an arm solution is not held."""
    unit = _unit([0.02, 0.0, 0.02], ik_ok=[True, True, False])
    jobs = _expand(unit)
    assert set(jobs["job_cand"].tolist()) == {0, 1}
    assert (jobs["job_point"][jobs["job_cand"] == 1] < 2).all() and (jobs["job_rung"][jobs["job_cand"] == 1] == 0).all()
    holds = _holds(jobs)
    p, k = jobs["job_point"], jobs["job_rung"]
    holds["shift_mm"][(jobs["job_cand"] == 0) & (p == 4) & (k != 1)] = 30.0
    holds["shift_mm"][(jobs["job_cand"] == 0) & (p == 8)] = 30.0
    out = _judge(unit, jobs, holds)
    assert out["rung"][0].tolist() == [0, 0, 0, 0, 1, 0, 0, 0, NO_RUNG]
    assert out["rung"][1].tolist() == [0] * START_BINS and out["accepted"][:2].all()
    assert not out["accepted"][2] and out["reject"][2] == nsf.CAUSES.index("ik_fallback")


def test_a_unit_with_a_non_unit_start_quaternion_is_refused():
    unit = {"object_position": np.zeros((2, 3)), "object_quaternion_xyzw": np.array([[0, 0, 0, 1.0], [0, 0, 0, 2.0]]),
            "arm_q": np.zeros((2, 7)), "hand_q": np.zeros((2, 22)), "lift_m": np.zeros(2), "ik_ok": np.ones(2, bool)}
    with pytest.raises(SystemExit, match="unit quaternion"):
        nsf.check_unit(unit)
    unit["ik_ok"][1] = False  # a row that is not held (the hover fallback) is not checked
    nsf.check_unit(unit)


# ---------------------------------------------------------------------------------------------------------- merge


def _pairs(groups, lift):
    n = len(groups)
    g = np.asarray(groups, np.int64).reshape(n, 4)
    return {"target_id": g[:, 0], "orientation": g[:, 1], "level": g[:, 2], "cell": g[:, 3],
            "kind": np.ones(n, np.int64), "tilt_deg": np.zeros(n), "lift_m": np.asarray(lift, np.float64),
            "touching": np.zeros(n, bool), "object_position": np.arange(3 * n, dtype=np.float64).reshape(n, 3),
            "object_quaternion_xyzw": np.tile([0.0, 0.0, 0.0, 1.0], (n, 1)), "arm_q": np.zeros((n, 7)),
            "ik_ok": np.ones(n, bool), "hand_q": np.zeros((n, 22))}


def _queue(tmp_path: Path, groups, lift, units: int = 1) -> SimpleNamespace:
    q, out = tmp_path / "queue", tmp_path / "units"
    for d in ("todo", "running", "done", "units"):
        (q / d).mkdir(parents=True)
    out.mkdir()
    pairs = _pairs(groups, lift)
    np.savez(tmp_path / "pairs.npz", **pairs)
    (q / ".made").write_text(json.dumps({"pairs": str(tmp_path / "pairs.npz"), "rows": len(groups), "units": units}))
    return SimpleNamespace(queue=q, output_dir=out, merged=tmp_path / "merged", siblings=False, pairs=pairs)


def _avail(cells_rungs):
    """(n, START_BINS, len(LADDER)) usable entries: per held cell a {physics cell: usable rungs} dict, or one rung set
    for every physics cell."""
    out = np.zeros((len(cells_rungs), START_BINS, len(LADDER)), bool)
    for i, entry in enumerate(cells_rungs):
        for b in range(START_BINS):
            for k in (entry.get(b, ()) if isinstance(entry, dict) else entry):
                out[i, b, k] = True
    return out


def _write_unit(args, name: str, rows, avail, reject, flags=None, settings=SETTINGS, held=None, queued=None):
    """A unit's queued file (the pair file at ``rows``, or ``queued``) and its outputs (held on ``held``: by default the
    queued columns), the judge's per-cell entries ``avail`` (n, START_BINS, len(LADDER))."""
    rows = np.asarray(rows)
    n = len(rows)
    columns = {k: v[rows] for k, v in args.pairs.items()}
    np.savez(args.queue / "units" / f"{name}.npz", row=rows, **(queued or columns))
    d = args.output_dir / name
    d.mkdir(parents=True)
    avail = np.asarray(avail)
    has = avail.any(-1)
    none = {"review": np.zeros((n, 3), bool), "review_value": np.full((n, 3), np.nan), "ema_peak": np.zeros((n, 3)),
            "low_margin": np.zeros((n, 3), bool), "force_rule_1126": np.zeros((n, 3), bool),
            **{k: np.full((n, 3), -1) for k in ("review_kind", "review_side", "review_point", "review_row",
                                                 "review_tick")}}
    queued_cols = {f"queued_{k}": v for k, v in {"row": rows, **(held or columns)}.items()}
    np.savez(d / "hold.npz", row=rows, **{k: columns[k] for k in nsf.GROUP_KEYS + ("kind", "lift_m")},
             accepted=has.any(1), reject=np.asarray(reject), suspended=columns["lift_m"] > 0, avail=avail,
             rung=np.where(has, avail.argmax(-1), NO_RUNG).astype(np.uint8), scales=np.tile(LADDER, (n, 1)),
             best_rung=np.zeros(n, np.int64), closeness=np.zeros(n), row_names=np.array(ROWS),
             settings=np.array(json.dumps(settings, sort_keys=True)), **queued_cols, **(none | (flags or {})))
    (d / "summary.json").write_text(json.dumps({"holds": 1, "elapsed_s": 1.0}))


def test_the_merge_rejects_an_ik_failed_group_whole_and_gives_each_kept_group_one_rung_row(tmp_path):
    """Group (5, 0, 1): two held cells, per physics cell the rung usable for both (cell 0: rung 2; the others: rung 1)
    - both kept; group (7, 0, 0) on the table: rung 0 everywhere; an IK-failed group and a rejected one dropped whole."""
    args = _queue(tmp_path, [(5, 0, 1, 10), (5, 0, 1, 11), (5, 1, 1, 12), (6, 0, 0, 13), (7, 0, 0, 14)],
                  [0.02, 0.02, 0.02, 0.0, 0.0])
    ik, moved = nsf.CAUSES.index("ik_fallback"), nsf.CAUSES.index("object_moved")
    first = {b: (1, 2) for b in range(START_BINS)}
    second = {0: (2,), **{b: (1,) for b in range(1, START_BINS)}}
    _write_unit(args, "u0000", rows=[0, 1, 2, 3, 4], avail=_avail([first, second, (), (), (0,)]),
                reject=[-1, -1, ik, moved, -1])
    nsf.merge(args)
    m = args.merged
    rungs = np.load(m / "feedforward_rungs.npz")
    assert rungs["target_id"].tolist() == [5, 7]
    assert rungs["rung"].tolist() == [[2] + [1] * (START_BINS - 1), [0] * START_BINS]
    assert rungs["ladder"].tolist() == list(LADDER) and json.loads(str(rungs["start_bins"]))["count"] == START_BINS
    ik_list, physics = np.load(m / "ik_rejects.npz"), np.load(m / "physics_rejects.npz")
    assert list(zip(ik_list["target_id"], ik_list["orientation"], ik_list["cell"])) == [(5, 1, -1)]
    assert list(zip(physics["target_id"], physics["orientation"], physics["cell"])) == [(6, 0, -1)]
    assert np.load(m / "keep_cells.npz")["cell"].tolist() == [10, 11, 14]
    assert json.loads((m / "summary.json").read_text())["kept_cells"] == 3


def test_a_group_shares_per_cell_the_rung_keeping_most_of_its_cells_and_drops_a_conflicting_cell(tmp_path):
    """Codex p3b2 Medium 9, per physics cell: group 5's cells share rung 2 in cell 0 ({0, 2} and {1, 2}) and rung 0
    elsewhere - both kept. Group 6: cell 20 usable only in physics cell 0 (rung 0), cell 21 only in physics cell 1
    (rung 1), cell 22 in both at those rungs: all three can be kept only by 22, so the group keeps both rungs with 22;
    20 and 21 are dropped with the cause group_rung. Group 8: 30 in physics cell 0 only, 31 in cell 1 only, no cell in
    both - the cell with fewer usable held cells (a tie: the first, 0) loses its rung and 31 is kept."""
    args = _queue(tmp_path, [(5, 0, 1, 10), (5, 0, 1, 11), (6, 0, 1, 20), (6, 0, 1, 21), (6, 0, 1, 22),
                             (8, 0, 1, 30), (8, 0, 1, 31)], [0.02] * 7)
    avail = _avail([{0: (0, 2), **{b: (0,) for b in range(1, START_BINS)}},
                    {0: (1, 2), **{b: (0,) for b in range(1, START_BINS)}},
                    {0: (0,)}, {1: (1,)}, {0: (0,), 1: (1,)}, {0: (0,)}, {1: (2,)}])
    _write_unit(args, "u0000", rows=list(range(7)), avail=avail, reject=[-1] * 7)
    nsf.merge(args)
    m = args.merged
    rungs = np.load(m / "feedforward_rungs.npz")
    by_target = dict(zip(rungs["target_id"].tolist(), rungs["rung"].tolist()))
    assert by_target[5] == [2] + [0] * (START_BINS - 1)
    assert by_target[6] == [0, 1] + [NO_RUNG] * (START_BINS - 2)
    assert by_target[8] == [NO_RUNG, 2] + [NO_RUNG] * (START_BINS - 2)
    assert np.load(m / "keep_cells.npz")["cell"].tolist() == [10, 11, 22, 31]
    group_rung = nsf.CAUSES.index("group_rung")
    assert np.load(m / "all_hold.npz")["reject_shared"].tolist() == [-1, -1, group_rung, group_rung, -1, group_rung, -1]


@pytest.mark.parametrize("fault", ["missing", "extra", "rows", "duplicate", "stale_held", "stale_queue", "settings",
                                   "manifest_rows"])
def test_the_merge_refuses_outputs_that_do_not_match_its_queue(tmp_path, fault):
    """Codex p3b2 High 4: every output exactly once, held on its queued unit, the queued units the manifest's pair file
    at their rows and together its rows, one set of settings."""
    args = _queue(tmp_path, [(5, 0, 0, 1), (5, 0, 0, 2)], [0.0, 0.0], units=2)
    common = dict(avail=_avail([()]), reject=[3])
    _write_unit(args, "u0000", rows=[0], **common)
    if fault != "missing":
        other = {k: v[[1]] for k, v in args.pairs.items()}
        if fault == "stale_held":  # held on other targets than the queued unit (an output of an older queue)
            other_held = dict(other, target_id=np.array([811]))
            _write_unit(args, "u0001", rows=[1], held=other_held, **common)
        elif fault == "stale_queue":  # the queued unit is not the pair file at its rows
            _write_unit(args, "u0001", rows=[1], queued=dict(other, target_id=np.array([812])), **common)
        elif fault == "settings":
            _write_unit(args, "u0001", rows=[1], settings=dict(SETTINGS, probe=True), **common)
        else:
            _write_unit(args, "u0001", rows=[0 if fault == "duplicate" else 1], **common)
    if fault == "extra":
        (args.output_dir / "u0002").mkdir()
    if fault == "rows":
        np.savez(args.queue / "units" / "u0001.npz", row=np.asarray([0]), **{k: v[[0]] for k, v in args.pairs.items()})
    if fault == "manifest_rows":
        made = json.loads((args.queue / ".made").read_text())
        (args.queue / ".made").write_text(json.dumps(dict(made, rows=3)))
    with pytest.raises(SystemExit):
        nsf.merge(args)


def test_a_unit_naming_a_target_outside_the_target_set_is_refused():
    unit = _unit([0.0])
    unit["target_id"] = np.asarray([20])
    unit.update(object_position=np.zeros((1, 3)), object_quaternion_xyzw=np.array([[0, 0, 0, 1.0]]),
                arm_q=np.zeros((1, 7)), hand_q=np.zeros((1, 22)))
    tin = {"target_id": np.asarray([10, 30]), "variant": np.zeros(2, np.int64), "squeeze": np.zeros((2, 22), np.float32),
           "mass_lo": np.full(2, 0.05), "mass_hi": np.full(2, 0.2)}
    scene = SimpleNamespace(device="cpu", worlds=4)
    with pytest.raises(SystemExit, match="does not hold"):
        nsf.run_unit(scene, unit, tin, np.argsort(tin["target_id"]), np.ones(22),
                     SimpleNamespace(ladder=(0.0,), probe=False), print, seed=0)


# ------------------------------------------------------------------------------------------------------ mass model


def test_a_points_mass_is_its_place_in_the_log_uniform_range_and_an_on_table_draw_is_log_uniform():
    """basic Dexonomy (main 7e8bfa1a5): the mass is log-uniform in the object's [m_lo, m_hi]; a held-up point's mass
    place u is its quantile, m_lo (m_hi / m_lo)^u; an on-table candidate's one draw (both points) is log-uniform.
    Another set's volume rule: uniform."""
    import torch

    from manipulation.tasks.kestrel.core.scene.object_density import LOG_UNIFORM_MASS, UNIFORM_MASS

    n_table = 20000
    unit = _unit([0.02] + [0.0] * n_table)
    jobs = _expand(unit, (0.0, 0.5))
    tin = {"mass_lo": np.array([0.05, 0.01]), "mass_hi": np.array([0.2, 0.5]),
           "mass_model": {"distribution": LOG_UNIFORM_MASS}}
    cslot = torch.as_tensor(np.where(jobs["job_cand"] == 0, 0, 1))
    mass, _ = nsf.point_draws(jobs, cslot, tin, 3, POINTS)
    mass = mass.numpy()
    held = jobs["job_cand"] == 0
    u = POINTS["mass_u"][jobs["job_point"][held]]
    np.testing.assert_allclose(mass[held], (0.05 * 4.0 ** u).astype(np.float32), rtol=1e-6)
    table = ~held
    by_cand = mass[table].reshape(n_table, -1)
    assert (by_cand == by_cand[:, :1]).all() and by_cand.shape[1] == 2           # both points share the draw
    m = by_cand[:, 0].astype(np.float64)
    assert (m >= np.float32(0.01)).all() and (m <= np.float32(0.5)).all()
    # Log-uniform: ln(m) uniform; its median the geometric mean (a uniform mass would put it at 0.255 kg).
    q = np.log(m / 0.01) / np.log(50.0)
    assert abs(np.median(m) / np.sqrt(0.01 * 0.5) - 1.0) < 0.03
    assert np.abs(np.quantile(q, [0.1, 0.5, 0.9]) - [0.1, 0.5, 0.9]).max() < 0.02
    # Another set's volume rule: uniform, m_lo + (m_hi - m_lo) u.
    tin["mass_model"] = {"distribution": UNIFORM_MASS}
    mass, _ = nsf.point_draws(jobs, cslot, tin, 3, POINTS)
    np.testing.assert_allclose(mass.numpy()[held], (0.05 + 0.15 * u).astype(np.float32), rtol=1e-6)


def test_the_mass_model_is_the_training_rule_of_the_set():
    """A published basic set: the prop rule [m / 2, min(2 m, 0.5 kg)], log-uniform; any other set: the volume rule
    (min(300 V, m_hi / 3), min(2700 V, 0.5 kg)), uniform - the record the units and the table carry."""
    objects = [{"mass_kg": 0.1, "volume_m3": 1e-4}, {"mass_kg": 0.4, "volume_m3": 1e-3}, {"mass_kg": 0.01,
                                                                                         "volume_m3": 2e-5}]
    record, lo, hi = nsf.object_mass_model(SimpleNamespace(has_prop_masses=True, metadata={"objects": objects}))
    assert record["distribution"] == "log_uniform_mass_in_the_objects_range"
    np.testing.assert_allclose(lo, [0.05, 0.2, 0.005], rtol=1e-6)
    np.testing.assert_allclose(hi, [0.2, 0.5, 0.02], rtol=1e-6)                 # 2 m capped at 0.5 kg
    record, lo, hi = nsf.object_mass_model(SimpleNamespace(has_prop_masses=False, metadata={"objects": objects}))
    assert record["distribution"] == "uniform_mass_in_the_objects_range"
    np.testing.assert_allclose(hi, [0.27, 0.5, 0.054], rtol=1e-6)
    np.testing.assert_allclose(lo, [0.03, 0.5 / 3.0, 0.006], rtol=1e-6)


# ------------------------------------------------------------------------------------------------------- grip rule


def test_the_old_force_rule_rejects_an_on_table_start_but_only_flags_a_held_up_one():
    """User 12-18: the 11-26 rule (instant 45 N / sustained 25 N) no longer rejects held-up starts; a sustained
    object-side level >= 45 N flags the rung with its side, point, row and tick; the old rule's verdict stays per
    rung."""
    unit = _unit([0.02, 0.0])
    jobs = _expand(unit, (0.0, 0.5))
    holds = _holds(jobs)
    at = (jobs["job_rung"] == 0) & (jobs["job_point"] == 0)
    for name, value in (("hand_object_body_max", 60.0), ("object_sustained_max", 50.0), ("object_sustained_row", 2.0),
                        ("object_sustained_tick", 7.0)):
        holds[name][at] = value
    out = _judge(unit, jobs, holds)
    assert out["force_rule_1126"][:, 0].tolist() == [True, True]
    # The held-up start keeps rung 0, flagged (sustained, object side, point 0, its row and tick).
    assert out["accepted"][0] and out["rung"][0].tolist() == [0] * START_BINS
    assert out["review"][0, 0] and not out["review"][0, 1]
    assert nsf.REVIEW_KINDS[out["review_kind"][0, 0]] == "sustained"
    assert nsf.REVIEW_SIDES[out["review_side"][0, 0]] == "object"
    assert (out["review_point"][0, 0], out["review_row"][0, 0], out["review_tick"][0, 0]) == (0, 2, 7)
    assert out["review_value"][0, 0] == pytest.approx(50.0)
    # The on-table start (held at rung 0 only): rejected by the old rule, as before.
    assert not out["accepted"][1] and out["reject"][1] == nsf.CAUSES.index("force_rule_1126")


def test_an_instant_table_side_peak_and_a_high_ema_flag_without_rejecting():
    unit = _unit([0.02])
    jobs = _expand(unit, (0.0,))
    holds = _holds(jobs)
    at = jobs["job_point"] == 5
    for name, value in (("arm_table_body_max", 95.0), ("table_peak_row", 0.0), ("table_peak_tick", 3.0),
                        ("object_force_ema_max", 92.0)):
        holds[name][at] = value
    out = _judge(unit, jobs, holds)
    assert out["accepted"][0]
    assert out["review"][0, 0] and nsf.REVIEW_KINDS[out["review_kind"][0, 0]] == "instant"
    assert nsf.REVIEW_SIDES[out["review_side"][0, 0]] == "table"
    assert (out["review_point"][0, 0], out["review_row"][0, 0], out["review_tick"][0, 0]) == (5, 0, 3)
    assert out["low_margin"][0, 0] and out["ema_peak"][0, 0] == pytest.approx(92.0)
    # Just below every line: no flag.
    holds["arm_table_body_max"][at] = 89.9
    holds["object_force_ema_max"][at] = 89.9
    out = _judge(unit, jobs, holds)
    assert not out["review"][0, 0] and not out["low_margin"][0, 0] and out["review_row"][0, 0] == -1


def test_the_closeness_ranks_by_the_rule_that_judges_the_start():
    """Codex p3b2 Medium 9: a held-up start's review-only 99 N peak does not count (only its motion against the lifted
    limits and its EMAs do); an on-table start's force_rule_1126 ratios do."""
    unit = _unit([0.02, 0.0])
    jobs = _expand(unit, (0.0,))
    holds = _holds(jobs)
    holds["hand_object_body_max"][:] = 99.0
    holds["shift_mm"][:] = 5.0  # half the held-up / self-stable kinds' shift limit (10 mm)
    out = _judge(unit, jobs, holds)
    assert out["accepted"][0] and out["closeness"][0] == pytest.approx(0.5)
    assert not out["accepted"][1] and out["closeness"][1] == pytest.approx(99.0 / 45.0)


def test_the_merge_writes_the_kept_cells_flags_at_their_groups_largest_rung(tmp_path):
    args = _queue(tmp_path, [(5, 0, 1, 10)], [0.02])
    flags = {"review": np.array([[False, True, False]]), "review_kind": np.array([[-1, 0, -1]]),
             "review_side": np.array([[-1, 1, -1]]), "review_point": np.array([[-1, 1, -1]]),
             "review_row": np.array([[-1, 1, -1]]), "review_tick": np.array([[-1, 4, -1]]),
             "review_value": np.array([[np.nan, 120.0, np.nan]]), "ema_peak": np.array([[10.0, 91.0, 20.0]]),
             "low_margin": np.array([[False, True, False]]), "force_rule_1126": np.array([[False, True, True]])}
    _write_unit(args, "u0000", rows=[0], avail=_avail([{0: (0, 1), 3: (1, 2)}]), reject=[-1], flags=flags)
    nsf.merge(args)
    review = np.load(args.merged / "review_flags.npz")
    assert review["cell"].tolist() == [10] and review["rung"].tolist() == [1]
    assert review["review"].tolist() == [True] and review["review_row_name"].tolist() == ["right_thumb_DP"]
    assert (review["review_kind"][0], review["review_side"][0], review["review_tick"][0]) == (0, 1, 4)
    assert review["low_margin"].tolist() == [True] and review["force_rule_1126"].tolist() == [True]
    summary = json.loads((args.merged / "summary.json").read_text())
    assert (summary["suspended_kept_review"], summary["suspended_kept_old_rule_reject"]) == (1, 1)


# ------------------------------------------------------------------------------------------------- the hold scene


def test_the_scene_feeds_the_training_safety_separate_pad_and_shell_rows():
    """Codex p3b2 High 1: orthogonal 60 N loads on the index distal shell and its pad are two rows of the training's
    sensing; the scene hands them to the training's safety as such (table side: the hand rows then the arm rows;
    object side: the hand rows, arm columns zero), whose object EMA latches on the 18th tick (101.99 N); one vector
    sum (72 N) would never latch."""
    import torch

    import start_hold_scene as shs
    from manipulation.tasks.kestrel.task.state.task_state import KestrelTaskState

    cfg = shs.training_task_state_cfg()
    names = tuple(cfg.hand_contact_sensor_names)
    h, a, W = len(names), 5, 1
    sensing = SimpleNamespace(hand_force_n=torch.zeros(W, h, 2), arm_table_n=torch.zeros(W, a),
                              arm_object_total_n=torch.zeros(W), sample=lambda: None)
    sensing.safety_forces_n = lambda: sensing.hand_force_n  # no faulted partner
    safety = KestrelTaskState._make_safety(SimpleNamespace(arm_contacts=SimpleNamespace(
        object_total=sensing.arm_object_total_n)), SimpleNamespace(num_envs=W, device="cpu", physics_dt=shs.DT), cfg)
    scene = SimpleNamespace(sensing=sensing, safety=safety, hand_rows=h, _table_rows=torch.zeros(W, h + a),
                            _object_rows=torch.zeros(W, h + a), _partner_table=1, _partner_object=0)
    shell, pad = names.index("index_distal_object_contact"), names.index("index_object_contact")
    sensing.hand_force_n[0, shell, 0] = 60.0
    sensing.hand_force_n[0, pad, 0] = 60.0
    sensing.arm_table_n[0, 2] = 7.0
    latched = []
    for _ in range(20):
        shs.HoldScene.sample_safety(scene)
        latched.append(bool(safety.excessive_object_contact_latched[0]))
    assert latched.index(True) == 17
    assert scene._object_rows[0, h:].abs().sum() == 0 and scene._table_rows[0, h + 2] == 7.0


def test_the_judge_kernel_marks_non_finite_forces_and_non_unit_quaternions_invalid():
    """Codex p3b2 High 3, on the CPU device: world 0 is readable, world 1 has a non-finite object-table force, world 2 a
    zero quaternion, world 3 a non-finite contact row force."""
    import warp as wp

    import start_hold_scene as shs

    W, R, H = 4, 3, 2
    dev = "cpu"
    f = lambda *shape: wp.zeros(shape, dtype=wp.float32, device=dev)  # noqa: E731
    i = lambda *shape: wp.zeros(shape, dtype=wp.int32, device=dev)  # noqa: E731
    table_rows = np.zeros((W, R), np.float32)
    table_rows[3, 1] = np.nan
    support = np.array([0.0, np.nan, 0.0, 0.0], np.float32)
    q = np.tile(np.array([0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0], np.float32), (W, 1))
    q[2, 3:] = 0.0
    alive = wp.array(np.ones(W, np.int32), dtype=wp.int32, device=dev)
    invalid = i(W)
    stats = f(W, len(shs.STATS))
    wp.launch(shs.judge_tick_kernel, dim=W, device=dev, inputs=[
        0, shs.HOLD_TICKS, shs.DECIMATION, shs.END_STEPS, H, wp.array(table_rows, device=dev), f(W, R),
        wp.array(support, device=dev), wp.zeros(W, dtype=wp.bool, device=dev), wp.zeros(W, dtype=wp.bool, device=dev),
        f(W), f(W), wp.array(np.arange(W, dtype=np.int32), device=dev), wp.array(q, dtype=wp.transform, device=dev),
        wp.zeros(W, dtype=wp.spatial_vector, device=dev), wp.zeros(W, dtype=wp.vec3, device=dev),
        wp.array(np.ones(W, np.float32), device=dev), wp.array(np.array([-1, -9, 9, -9, 9], np.float32), device=dev),
        i(W)], outputs=[i(W), alive, wp.array(np.full(W, -1, np.int32), device=dev), i(W), invalid, stats,
                        f(W, shs.SUSTAIN_TICKS, 2), f(W, 2)])
    assert invalid.numpy().tolist() == [0, 1, 1, 1] and alive.numpy().tolist() == [1, 0, 0, 0]

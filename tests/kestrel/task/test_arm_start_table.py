"""The FR3 arm start table (core/mdp/arm_starts.py, table version ARM_START_TABLE_VERSION): the loader's checks and the
v8 feed-forward on synthetic tables, and the packaged final start table re-verified independently (CPU).

The packaged tests wait on P3-B's final v8 start table (FINAL_START_TABLE_SET; the pilot set's table is v6 and is not
regenerated): until P3-B publishes it they fail at _final_table's version check. A fixed sample of near cells of a
fixed slice of its targets: the reset's computation of the cell centre's IK problem (the generator's seeds; CPU Warp
here, so a different float path than the generator's GPU) must succeed, and its solution is checked against
independent references - the object and palm poses in float64 numpy, the palm pose by the torch FK, the table
clearance by a linear program per link and adapter polytope, the self collision by coal.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from manipulation.controllers.fr3_kinematics import SELF_COLLISION_MARGIN_M, reference_fk
from manipulation.robots.fr3_h22_cfg import FR3_BASE_POSITION_M
from manipulation.robots.fr3_h22_geometry import FR3_JOINT_LIMITS_RAD
from manipulation.tasks.kestrel.core.mdp import arm_starts as starts
from manipulation.tasks.kestrel.core.scene.object_density import target_set_mass_contract  # noqa: E402
from manipulation.tasks.kestrel.core.mdp.start_bins import NO_RUNG, START_BINS
from manipulation.tasks.kestrel.core.targets.target_set import load as load_target_set
from tests.kestrel.core.test_fr3_kinematics import (_coal_self_distance, _quat_matrix_xyzw,
                                                     lp_table_clearance)

SAMPLE_CELLS = 24
# P3-B's final v8 start table: the training's target set (rename here if P3-B publishes it under another name) and the
# number of its targets the packaged tests load (a fixed slice spread over its target ids).
FINAL_START_TABLE_SET = "h22_basic_restmodes"
FINAL_SLICE = 32


def _rotation(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _table_clearance(q: torch.Tensor, kinematics) -> np.ndarray:
    """Independent table clearance of joint vectors (float64): every moving collider's linear program."""
    model = kinematics.clearance_model
    lo, hi = (model.table_lo[0], model.table_lo[1]), (model.table_hi[0], model.table_hi[1])
    parts = lp_table_clearance(q.double().numpy(), lo, hi, model.table_top)
    return torch.stack(list(parts.values())).amin(0).numpy()


def _verify(q: torch.Tensor, palm_position: np.ndarray, palm_rotation: np.ndarray, kinematics) -> None:
    """The joints reach the palm poses (2 mm, 1 deg), clear the table, are free of self collision, keep the margin."""
    position, quaternion, _, _, _ = reference_fk(q.double())
    assert np.linalg.norm(position.numpy() - palm_position, axis=-1).max() < 2e-3
    rotation = _quat_matrix_xyzw(quaternion).numpy()
    angle = np.arccos(np.clip((np.einsum("nij,nij->n", rotation, palm_rotation) - 1.0) / 2.0, -1.0, 1.0))
    assert angle.max() < math.radians(1.0)
    assert _table_clearance(q, kinematics).min() >= -1e-5
    assert np.maximum(_coal_self_distance(q.double().numpy()), 0.0).min() >= SELF_COLLISION_MARGIN_M - 1e-5
    limits = np.asarray(FR3_JOINT_LIMITS_RAD)
    margin = kinematics.settings.joint_margin_rad
    assert ((q.numpy() >= limits[:, 0] + margin - 1e-5) & (q.numpy() <= limits[:, 1] - margin + 1e-5)).all()


def _final_table():
    """P3-B's final start table: (target set, table path, FINAL_SLICE target ids spread over the set). Fails while the
    packaged table is of another version than this code's (waiting on P3-B)."""
    target_set = load_target_set(FINAL_START_TABLE_SET)
    path = target_set.derived_path(starts.ARM_START_COLUMNS_KIND)
    version = starts.read_metadata(path).get("version")
    assert version == starts.ARM_START_TABLE_VERSION, (
        f"waiting on P3-B's final v{starts.ARM_START_TABLE_VERSION} start table: {FINAL_START_TABLE_SET}'s is v{version}")
    ids = list(target_set.target_ids)
    return target_set, path, [ids[int(k)] for k in np.unique(np.linspace(0, len(ids) - 1, FINAL_SLICE).round())]


def test_sampled_near_cells_reverify_independently():
    """Waits on P3-B's final v8 start table (_final_table). A fixed sample of near cells of its slice (both kinds pooled,
    ArmStartTable.draw in the first physics bin the slot is near-capable in): the reset's computation of the cell
    centre's IK problem (start offset spawn clearance + the composite's lift, float32) must succeed and its solution is
    checked against the independent references; links 4..7 and the bracket stay above the top's plane."""
    target_set, path, ids = _final_table()
    metadata = starts.read_metadata(path)
    selection = target_set.select(ids)
    table = starts.ArmStartTable(path, ids, "cpu", target_set=target_set.digest,
                                 rest_quaternion_xyzw=target_set.arrays["rest_quaternion_xyzw"][list(selection.slots)],
                                 near_top=np.zeros((starts.stored_orientation_rows(path, ids), len(starts.START_LEVELS)), bool))
    near = table.near_capable.nonzero().squeeze(1)
    assert int(table.slot_near_count[near].sum()) == sum(metadata["near_cell_counts"][str(ids[int(s)])] for s in near)
    torch.manual_seed(5)
    slots = near[torch.randint(len(near), (SAMPLE_CELLS,))]
    bins = table.near_weight[:, slots].argmax(0)
    assert bool(table.near_weight[bins, slots].all())
    _, orientation_xyzw, rest_height_m, yaw_bin, x_bin, y_bin, _, _, lift_m, _ = table.cells(
        table.draw(slots, torch.ones(len(slots), dtype=torch.bool), bins), slots)
    targets = list(selection)
    p_op = torch.tensor([targets[int(s)].palm_position_object_m for s in slots], dtype=torch.float32)
    q_op = torch.tensor([targets[int(s)].palm_quaternion_object_xyzw for s in slots], dtype=torch.float32)
    objects = [target_set.object_content(int(target_set.arrays["object_slot"][selection.slots[int(s)]])) for s in slots]
    spawn = torch.tensor([o["spawn_clearance_m"] for o in objects], dtype=torch.float32)
    kinematics = starts.cell_kinematics("cpu")
    _, _, _, _, _, palm_c, palm_q_c = starts.centre_palm_targets(
        orientation_xyzw, rest_height_m, spawn + lift_m, yaw_bin, x_bin, y_bin, table.grid, p_op, q_op,
        starts.base_position("cpu"))
    result = kinematics.solve(palm_c, palm_q_c, starts.grasp_seeds(palm_q_c, starts.seed_tensors("cpu")),
                              home=starts.home_joints("cpu"))
    assert bool(result.ok.all())
    # The independent float64 pose: Rz(yaw) R(orientation), centre xy, at the rest height plus the spawn gap and the
    # composite's lift.
    yaw, xy = starts.cell_centres(yaw_bin, x_bin, y_bin, table.grid)
    palm_positions, palm_rotations = [], []
    for i in range(len(slots)):
        c, s = math.cos(float(yaw[i])), math.sin(float(yaw[i]))
        r_object = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ _rotation(orientation_xyzw[i])
        p_object = np.array([float(xy[i, 0]), float(xy[i, 1]),
                             float(rest_height_m[i]) + float(spawn[i]) + float(lift_m[i])])
        palm_positions.append(p_object + r_object @ p_op[i].double().numpy() - np.asarray(FR3_BASE_POSITION_M))
        palm_rotations.append(r_object @ _rotation(q_op[i]))
    _verify(result.q, np.stack(palm_positions), np.stack(palm_rotations), kinematics)
    # Links 4-7 and the bracket stay above the top's plane less the generator's tolerance, past the table edges too
    # (independent float64 FK of the USD joint frames).
    from manipulation.controllers.fr3_kinematics import COLLISION_HULLS_PATH
    from manipulation.robots import fr3_h22_geometry as geometry
    from scripts.kestrel.task.derive_arm_starts import PLANE_TOLERANCE_M

    with np.load(COLLISION_HULLS_PATH) as hulls:
        links = {index: np.array(hulls[f"fr3_link{index}_vertices_m"]) for index in (4, 5, 6, 7)}
    bracket = np.concatenate([vertices for _, vertices, _ in geometry.adapter_pieces()])
    top = starts.ARM_CELL_TABLE_TOP_M - FR3_BASE_POSITION_M[2]
    for q in result.q.double().numpy():
        frames, (r8, p8) = geometry.fr3_forward_kinematics(q)
        lowest = min([float((links[i] @ frames[i - 1][0].T + frames[i - 1][1])[:, 2].min()) for i in links]
                     + [float((bracket @ r8.T + p8)[:, 2].min())])
        assert lowest - top >= -PLANE_TOLERANCE_M - 1e-4


def test_the_grasp_height_table_is_bound_to_the_loaded_arm_start_table_and_bank(tmp_path):
    """Codex r11 (P2): a rebound stale height table changed a lift goal by 39.8 mm under the same contract. The loader
    checks the table's recorded arm start table and settled-pose bank sha256 against the loaded files: the packaged pair
    loads; another start table (the slice's columns under another metadata: other bytes, its own header) or another bank
    file (the bank re-saved with one more member) fails. Waits on P3-B's final v8 start table (_final_table)."""
    import pytest

    from manipulation.tasks.kestrel.core.mdp.arm_grasp_heights import ARM_GRASP_HEIGHT_KIND, ArmGraspHeightTable
    from manipulation.tasks.kestrel.core.targets.derived_inputs import write_assembled_header

    target_set, arm, ids = _final_table()
    heights = target_set.derived_path(ARM_GRASP_HEIGHT_KIND)
    bank = target_set.derived_path("derived_input/settled_pose_bank")
    ids = ids[:3]
    ArmGraspHeightTable(heights, ids, "cpu", target_set=target_set.digest, arm_start_table_path=arm,
                        settled_pose_bank_path=bank)
    metadata, entries = starts.read_entries(arm, ids)
    other_arm = tmp_path / "arm_start_columns.npz"
    starts.write_arm_start_table(other_arm, entries, {**metadata, "note": "another table"})
    write_assembled_header(other_arm, starts.ARM_START_COLUMNS_KIND, target_set=target_set.digest,
                           provenance=[{"producer": "test copy"}])
    other_bank = tmp_path / "settled_poses.npz"
    with np.load(bank, allow_pickle=False) as data:
        np.savez(other_bank, note=np.array("another bank"), **{name: data[name] for name in data.files})
    with pytest.raises(ValueError, match="arm_start_table"):
        ArmGraspHeightTable(heights, ids, "cpu", target_set=target_set.digest, arm_start_table_path=other_arm,
                            settled_pose_bank_path=bank)
    with pytest.raises(ValueError, match="settled_pose_bank"):
        ArmGraspHeightTable(heights, ids, "cpu", target_set=target_set.digest, arm_start_table_path=arm,
                            settled_pose_bank_path=other_bank)


DIGEST = "ab" * 32
TILT = (math.sin(math.radians(20.0)), 0.0, 0.0, math.cos(math.radians(20.0)))


def _synthetic_table(path, change=None, metadata=None):
    """A v8 table of two targets (7: a self-stable and a hand-supported orientation; 9: one self-stable), identity rest
    poses, no held-up start (rung 0 everywhere); ``change(arrays)`` edits its arrays before the write and
    ``metadata(dict)`` its metadata."""
    from manipulation.tasks.kestrel.core.targets.derived_inputs import write_assembled_header

    per = starts.cells_per_orientation(starts.generation_parameters())
    levels = len(starts.START_LEVELS)

    def entry(kinds):
        count = len(kinds)
        near, hover = np.zeros((count, levels, per), np.uint8), np.zeros((count, per), np.uint8)
        near[0, levels - 1, 5] = near[-1, 4, 77] = 1
        hover[0, [5, 6]] = 1
        tilted = np.asarray(kinds) == starts.KIND_HAND_SUPPORTED
        return {"bank_index": np.full(count, -1, np.int32),
                "orientation_xyzw": np.array([[0, 0, 0, 1.0], TILT][:count], np.float32),
                "rest_height_m": np.full(count, 0.02, np.float32), "orientation_kind": np.asarray(kinds, np.int8),
                "tilt_from": np.where(tilted, 0, -1).astype(np.int16), "tilt_feature": np.where(tilted, 0, -1),
                "tilt_deg": np.where(tilted, 20.0, 0.0), "lift_m": np.zeros((count, levels), np.float32),
                "touching": np.ones((count, levels), np.uint8), "near_mask": np.packbits(near, axis=-1),
                "hover_mask": np.packbits(hover, axis=-1),
                "feedforward_rung": np.zeros((count, levels, START_BINS), np.uint8),
                "feedforward_direction_nm": np.linspace(-0.2, 0.3, 22, dtype=np.float32),
                "level_penetration_m": np.zeros(levels), "counts": np.zeros(3)}

    entries = {7: entry([starts.KIND_SELF_STABLE, starts.KIND_HAND_SUPPORTED]), 9: entry([starts.KIND_SELF_STABLE])}
    if change is not None:
        change(entries)
    placement = starts.placement()
    record = {**starts.feedforward_metadata(target_set_mass_contract(False)), "target_set": DIGEST,
              "controls": {"robot": {"base_position_m": placement["base_position_m"]},
                           "table": {"x_bounds_m": placement["x_bounds_m"], "y_bounds_m": placement["y_bounds_m"]}}}
    if metadata is not None:
        metadata(record)
    starts.write_arm_start_table(path, entries, record)
    write_assembled_header(path, starts.ARM_START_COLUMNS_KIND, target_set=DIGEST)
    return path


def test_the_loader_refuses_a_table_whose_cells_or_orientations_the_reset_cannot_draw(tmp_path):
    """Codex r13 (P2) and r11 (P1), on the v6 layout: a NaN quaternion passed the mode check, a target without a
    drawable cell drew index -1, a stored orientation off the target's rest mode loaded. The loader's column check
    (read_table_columns) refuses each - and a column of another length, a tilt whose source is not one of its own
    self-stable orientations, a tilt's hover cell - before the reset can draw it; v8: a rung other than 0 on a start
    resting on the table, a rung outside the ladder, rungs of another dtype or cell count, a non-finite direction or
    one of another width, and a table without a valid ladder or without the physics cells. A held-up pair may hold
    NO_RUNG in some cells."""
    import pytest

    rest = np.tile([0, 0, 0, 1.0], (2, 1))

    def held_up(entries):
        entries[7]["lift_m"][1, 4] = 0.02
        entries[7]["feedforward_rung"][1, 4] = [0, 3, 14, NO_RUNG, NO_RUNG, 1, 2, 2, NO_RUNG]

    metadata, columns = starts.read_table_columns(_synthetic_table(tmp_path / "ok.npz", held_up), [7, 9], rest)
    # The targets' rows in order (target 7's second orientation is row 1).
    assert columns["orientation_count"].tolist() == [2, 1]
    assert columns["feedforward_rung"][1, 4].tolist() == [0, 3, 14, NO_RUNG, NO_RUNG, 1, 2, 2, NO_RUNG]
    assert len(metadata["feedforward_ladder"]) == 15 and metadata["start_bins"]["count"] == START_BINS

    def nan(entries):
        entries[7]["orientation_xyzw"][0, 0] = np.nan

    def no_hover(entries):
        entries[9]["hover_mask"][:] = 0

    def short(entries):
        entries[7]["lift_m"] = entries[7]["lift_m"][:1]

    def foreign_source(entries):
        entries[7]["tilt_from"][1] = 1

    def tilt_hover(entries):
        entries[7]["hover_mask"][1] = entries[7]["hover_mask"][0]

    def off_mode(entries):
        entries[9]["orientation_xyzw"][0] = (1.0, 0.0, 0.0, 0.0)

    def rung_on_table(entries):
        entries[7]["feedforward_rung"][1, 4, 2] = 1

    def rung_past_ladder(entries):
        held_up(entries)
        entries[7]["feedforward_rung"][1, 4, 0] = 15

    # The table's columns are contiguous over its targets: a dtype or width is the table's.
    def float_rungs(entries):
        for entry in entries.values():
            entry["feedforward_rung"] = entry["feedforward_rung"].astype(np.float32)

    def fewer_cells(entries):
        for entry in entries.values():
            entry["feedforward_rung"] = entry["feedforward_rung"][..., :6]

    def nan_direction(entries):
        entries[9]["feedforward_direction_nm"][3] = np.nan

    def wide_direction(entries):
        for entry in entries.values():
            entry["feedforward_direction_nm"] = np.zeros(23, np.float32)

    def unsorted_ladder(record):
        record["feedforward_ladder"] = [0.0, 0.5, 0.25]

    def no_cells(record):
        record["start_bins"] = {**record["start_bins"], "count": 6}

    for k, (change, record, message) in enumerate((
            (nan, None, "non-finite or non-unit"), (no_hover, None, "no hover cell"), (short, None, "index columns"),
            (foreign_source, None, "a tilt not from"), (tilt_hover, None, "a tilt's hover cell"),
            (off_mode, None, "off its rest mode"), (rung_on_table, None, "not 0 on the table"),
            (rung_past_ladder, None, "rung outside its ladder"), (float_rungs, None, "other shapes"),
            (fewer_cells, None, "other shapes"), (nan_direction, None, "non-finite feed-forward direction"),
            (wide_direction, None, "index columns"), (None, unsorted_ladder, "no valid feed-forward ladder"),
            (None, no_cells, "physics cells"))):
        with pytest.raises(ValueError, match=message):
            starts.read_table_columns(_synthetic_table(tmp_path / f"t{k}.npz", change, record), [7, 9], rest)


def test_the_loader_refuses_a_table_of_another_version(tmp_path, monkeypatch):
    """A table derived with another version than this code reads is refused (every row's hover cell: the loader's
    column check, test_the_loader_refuses_a_table_whose_cells_or_orientations_the_reset_cannot_draw)."""
    import pytest

    path = _synthetic_table(tmp_path / "table.npz")
    real = starts.ARM_START_TABLE_VERSION
    monkeypatch.setattr(starts, "ARM_START_TABLE_VERSION", real + 1)
    with pytest.raises(ValueError, match=f"derived with version {real}"):
        starts.ArmStartTable(path, [7, 9], "cpu", target_set=DIGEST,
                             rest_quaternion_xyzw=np.tile([0, 0, 0, 1.0], (2, 1)),
                             near_top=np.zeros((starts.stored_orientation_rows(path, [7, 9]), len(starts.START_LEVELS)), bool))


def test_a_held_up_near_start_holds_its_pairs_scale_times_its_targets_squeeze_torque(tmp_path):
    """v8 (user 12-18): the initial feed-forward of a stored near cell is its (orientation, level) pair's rung in the
    environment's physics bin - its ladder scale - times its target's direction: target 7's held-up pair (orientation
    1, level 4, lift 2 cm) at 1.5 in bin 0 and 3.0 in bin 8, unusable (NO_RUNG) in bin 4 - there the bin's draw never
    takes it and the target is near-capable through its on-table pair only; zero for an on-table pair and for a hover
    cell; the slots' order is the requested targets'."""
    ladder = list(starts.feedforward_metadata(target_set_mass_contract(False))["feedforward_ladder"])

    def held_up(entries):
        entries[7]["lift_m"][1, 4] = 0.02
        entries[7]["feedforward_rung"][1, 4] = ladder.index(1.5)
        entries[7]["feedforward_rung"][1, 4, 8] = ladder.index(3.0)
        entries[7]["feedforward_rung"][1, 4, 4] = NO_RUNG
        entries[9]["feedforward_direction_nm"] = np.linspace(0.5, -0.4, 22, dtype=np.float32)

    path = _synthetic_table(tmp_path / "held.npz", held_up)
    table = starts.ArmStartTable(path, [9, 7], "cpu", target_set=DIGEST, rest_quaternion_xyzw=np.tile([0, 0, 0, 1.0], (2, 1)),
                                 near_top=np.zeros((starts.stored_orientation_rows(path, [9, 7]), len(starts.START_LEVELS)), bool))
    levels = len(starts.START_LEVELS)
    slots = torch.tensor([1, 1, 0, 1])
    near = table.stored_index(slots[:3], torch.tensor([1, 0, 0]), torch.tensor([4, levels - 1, levels - 1]),
                              torch.tensor([77, 5, 5]))
    assert bool((near >= 0).all())
    stored = torch.cat((near, table.slot_hover_first[1:2]))
    direction = torch.linspace(-0.2, 0.3, 22)
    for bin_, scale in ((0, 1.5), (8, 3.0), (4, 0.0)):
        feedforward = table.initial_feedforward(stored, slots, torch.full((4,), bin_))
        torch.testing.assert_close(feedforward[0], scale * direction)
        assert not bool(feedforward[1:].any())
    torch.testing.assert_close(table.feedforward_direction_nm[0], torch.linspace(0.5, -0.4, 22))
    # The bins' draws (slot 1 = target 7): its held-up pair in bins 0 and 8, never in bin 4; near-capable in every bin
    # (its on-table pair).
    assert table.near_weight[:, 1].tolist() == [1.0] * START_BINS
    torch.manual_seed(3)
    for bin_, held in ((0, True), (8, True), (4, False)):
        draws = table.draw(torch.ones(4000, dtype=torch.long), torch.ones(4000, dtype=torch.bool),
                           torch.full((4000,), bin_))
        lift = table.cells(draws, torch.ones(4000, dtype=torch.long))[8]
        assert bool((lift > 0.0).any()) == held, bin_


def test_the_grasp_heights_derive_from_and_bind_to_an_arm_start_table_given_on_the_command_line(tmp_path, monkeypatch):
    """Codex r13 (P2, tooling): an arm start table given on the command line, physically the
    default (here its slice's rows) but of other bytes, loaded and then failed against the default grasp heights (bound to the default table's
    sha256), and the height generator could not derive heights from it. derive_arm_grasp_heights.py --arm-start-table
    selects its verified rows from that table and records its sha256 (a reader
    then loads the pair); the heights equal the default's for the same cells (within 10 um: the packaged heights may
    come from another device's float path, 1.1e-6 m on the v8 trial table). Waits on P3-B's final v8 start table
    (_final_table): its slice."""
    import importlib.util
    import sys

    from manipulation.tasks.kestrel.core.mdp.arm_grasp_heights import (ARM_GRASP_HEIGHT_KIND,
                                                                        ArmGraspHeightTable, read_rows)
    from manipulation.tasks.kestrel.core.targets.derived_inputs import write_assembled_header

    target_set, arm, ids = _final_table()
    metadata, entries = starts.read_entries(arm, ids)
    copy = tmp_path / "arm_start_columns.npz"
    starts.write_arm_start_table(copy, entries, {**metadata, "note": "another copy"})
    write_assembled_header(copy, starts.ARM_START_COLUMNS_KIND, target_set=target_set.digest,
                           provenance=[{"producer": "test copy"}])
    root = __import__("pathlib").Path(__file__).resolve().parents[3]
    script = root / "scripts/kestrel/task/derive_arm_grasp_heights.py"
    monkeypatch.syspath_prepend(str(script.parent))
    spec = importlib.util.spec_from_file_location("derive_arm_grasp_heights", script)
    derive = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(derive)
    output = tmp_path / "arm_grasp_height_columns.npz"
    monkeypatch.setattr(sys, "argv", ["derive", "--target-set", FINAL_START_TABLE_SET, "--arm-start-table", str(copy),
                                      "--targets", ",".join(str(t) for t in ids), "--output", str(output)])
    assert derive.main() == 0
    bank = target_set.derived_path("derived_input/settled_pose_bank")
    derived = ArmGraspHeightTable(output, ids, "cpu", target_set=target_set.digest, arm_start_table_path=copy,
                                  settled_pose_bank_path=bank)
    default = target_set.derived_path(ARM_GRASP_HEIGHT_KIND)
    (_, new), (old_metadata, old) = read_rows(output), read_rows(default)
    assert sorted(new) == sorted(ids)
    for target in ids:
        for name, a, b in zip(("link8_height_m", "raise_m"), new[target], old[target]):
            np.testing.assert_allclose(a, b, rtol=0.0, atol=1.0e-5, err_msg=f"{target} {name}")
    recorded = old_metadata["arm_start_table_sha256"]
    assert derived.metadata["arm_start_table_sha256"] != recorded


def test_the_heights_keep_z_ref_only_where_the_running_adapter_clears_a_zero_lift_cell(monkeypatch):
    """Review 12-01 round 3 (dc2545e56): the grasp heights kept z_ref for every bank row with a self-stable zero-lift
    near cell, verified for the adapter the table was generated with. derive_arm_grasp_heights._grasp_or_start_rows
    decides it with the running adapter's mount clearance at those cells' centres: a row keeps z_ref exactly when the
    running tool clears one of its cells' centres; where it clears none the row loses it and the cells are listed."""
    import importlib.util
    from types import SimpleNamespace

    root = __import__("pathlib").Path(__file__).resolve().parents[3]
    script = root / "scripts/kestrel/task/derive_arm_grasp_heights.py"
    monkeypatch.syspath_prepend(str(script.parent))
    spec = importlib.util.spec_from_file_location("derive_arm_grasp_heights", script)
    derive = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(derive)
    target_set, arm, ids = _final_table()
    rows = [{"target_id": int(t)} for t in ids]
    entries = starts.read_entries(arm, [row["target_id"] for row in rows])[1]
    count = [len(entries[row["target_id"]]["bank_index"]) + 60 for row in rows]
    # The running adapter: the exempt rows are the rows marked, at most the candidates.
    used, report = derive._grasp_or_start_rows(arm, rows, count, target_set, "cpu")
    counts = report["counts"]
    assert counts["candidate_rows"] > 0 and int(used.sum()) == counts["exempt_rows"] <= counts["candidate_rows"]
    real = starts.cell_kinematics

    def offset(margin):
        def kinematics_at(device):
            kinematics = real(device)
            return SimpleNamespace(mount_clearance=lambda p, q: kinematics.mount_clearance(p, q) * 0.0 + margin)
        return kinematics_at

    # A tool that clears every centre: every candidate row keeps z_ref, no cell is listed.
    monkeypatch.setattr(starts, "cell_kinematics", offset(1.0e-3))
    used, report = derive._grasp_or_start_rows(arm, rows, count, target_set, "cpu")
    assert report["counts"]["exempt_rows"] == report["counts"]["candidate_rows"] == counts["candidate_rows"]
    assert int(used.sum()) == counts["candidate_rows"] and len(report["cells"]["cell"]) == 0
    # A tool that clears nothing: no row keeps z_ref, every candidate cell is listed.
    monkeypatch.setattr(starts, "cell_kinematics", offset(-1.0e-3))
    used, report = derive._grasp_or_start_rows(arm, rows, count, target_set, "cpu")
    assert not used.any() and report["counts"]["exempt_rows"] == 0
    assert len(report["cells"]["cell"]) >= report["counts"]["centres"] > 0


def test_the_hand_object_penetration_takes_each_collider_block(tmp_path):
    """The generator's hand-object penetration (level_hands) is per collider block, as the scene collides them, not per
    body hull: an object piece in the gap between a body's two blocks (inside their joint hull, which reads it 6 mm
    deep) is clear; one inside a block is beyond the tolerance."""
    from manipulation.robots import H22_JOINT_NAMES
    from scripts.kestrel.task.derive_arm_starts import level_hands

    def box(lo, hi):
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])

    blocks = [box((0.0, 0.0, 0.0), (0.01, 0.01, 0.01)), box((0.02, 0.0, 0.0), (0.03, 0.01, 0.01))]
    path = tmp_path / "hulls.npz"
    np.savez(path, hand_body_right_hand_C_MC_vertices_m=box((0.0, 0.0, 0.0), (0.03, 0.01, 0.01)),
             hand_block_right_hand_C_MC_vertices_m=np.concatenate(blocks), hand_block_right_hand_C_MC_counts=[8, 8],
             hand_joint_names=np.array([], dtype=str), hand_joint_parent=np.array([], dtype=str),
             hand_joint_child=np.array([], dtype=str), hand_joint_revolute=np.array([], dtype=bool),
             hand_joint_pos0_m=np.zeros((0, 3)), hand_joint_rot0_wxyz=np.zeros((0, 4)),
             hand_joint_pos1_m=np.zeros((0, 3)), hand_joint_rot1_wxyz=np.zeros((0, 4)))
    hand = starts.HandKinematics(path, H22_JOINT_NAMES)

    def item(centre):
        """A 2 mm cube object at ``centre`` [m] of the palm frame (the palm pose in the object frame: identity)."""
        return {"content": {"hand_q_rad": [0.0] * len(H22_JOINT_NAMES), "object": {"object_key": str(centre)}},
                "palm_quaternion_object_xyzw": [0.0, 0.0, 0.0, 1.0], "palm_position_object_m": [0.0, 0.0, 0.0],
                "pieces": [box(np.subtract(centre, 0.001), np.add(centre, 0.001))]}

    gap, inside = level_hands([item((0.015, 0.005, 0.005)), item((0.005, 0.005, 0.005))], hand, "cpu")
    np.testing.assert_allclose(gap["signed_distance_m"], 0.004, atol=1e-4)          # 4 mm from either block
    assert (inside["signed_distance_m"] < -starts.HAND_OBJECT_PENETRATION_M).all()
    np.testing.assert_allclose(inside["signed_distance_m"], -0.006, atol=1e-4)      # 6 mm to the block's nearest face

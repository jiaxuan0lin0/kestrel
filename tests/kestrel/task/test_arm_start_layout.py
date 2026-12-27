"""The v8 arm start table's layout round trip (core/mdp/arm_starts.py): written entries load into the segments, and a
drawn cell decodes to its orientation, level, lift and cell."""

from __future__ import annotations

import numpy as np
import torch

from manipulation.tasks.kestrel.core.mdp import arm_starts as starts
from manipulation.tasks.kestrel.core.scene.object_density import target_set_mass_contract  # noqa: E402
from manipulation.tasks.kestrel.core.mdp.start_bins import START_BINS
from manipulation.tasks.kestrel.core.targets.derived_inputs import write_assembled_header

DIGEST = "ab" * 32


def _entry(orientations, kinds, near_bits, hover_bits, lift):
    grid = starts.generation_parameters()
    per = starts.cells_per_orientation(grid)
    levels = len(starts.START_LEVELS)
    near = np.zeros((orientations, levels, per), dtype=np.uint8)
    for o, l, c in near_bits:
        near[o, l, c] = 1
    hover = np.zeros((orientations, per), dtype=np.uint8)
    for o, c in hover_bits:
        hover[o, c] = 1
    return {"bank_index": np.arange(orientations) - 1, "orientation_xyzw": np.tile([0, 0, 0, 1.0], (orientations, 1)),
            "rest_height_m": np.full(orientations, 0.02), "orientation_kind": np.asarray(kinds),
            "tilt_from": np.where(np.asarray(kinds) == starts.KIND_HAND_SUPPORTED, 0, -1),
            "tilt_feature": np.where(np.asarray(kinds) == starts.KIND_HAND_SUPPORTED, 3, -1),
            "tilt_deg": np.where(np.asarray(kinds) == starts.KIND_HAND_SUPPORTED, 20.0, 0.0),
            "lift_m": lift, "touching": np.ones((orientations, levels)),
            "near_mask": np.packbits(near, axis=-1), "hover_mask": np.packbits(hover, axis=-1),
            "feedforward_rung": np.zeros((orientations, levels, START_BINS), np.uint8),
            "feedforward_direction_nm": np.zeros(22, np.float32),
            "level_penetration_m": np.zeros(levels), "counts": np.zeros(3)}


def test_layout_round_trip(tmp_path):
    levels = len(starts.START_LEVELS)
    lift = np.zeros((2, levels))
    lift[1, 4] = 0.031
    entries = {
        7: _entry(2, [starts.KIND_SELF_STABLE, starts.KIND_HAND_SUPPORTED], [(0, 2, 5), (0, 11, 383), (1, 4, 77)],
                  [(0, 5), (0, 6), (0, 7)], lift),
        9: _entry(1, [starts.KIND_SELF_STABLE], [], [(0, 100)], np.zeros((1, levels))),
    }
    path = tmp_path / "arm_starts.npz"
    placement = starts.placement()
    starts.write_arm_start_table(path, entries, {
        **starts.feedforward_metadata(target_set_mass_contract(False)),
        "target_set": DIGEST, "controls": {"robot": {"base_position_m": placement["base_position_m"]},
                                           "table": {"x_bounds_m": placement["x_bounds_m"],
                                                     "y_bounds_m": placement["y_bounds_m"]}}})
    write_assembled_header(path, starts.ARM_START_COLUMNS_KIND, target_set=DIGEST)
    assert starts.start_classes(path, [7, 9]) == ((7,), (9,))
    table = starts.ArmStartTable(path, [7, 9], "cpu", target_set=DIGEST,
                                 rest_quaternion_xyzw=np.tile([0, 0, 0, 1.0], (2, 1)), 
                                 near_top=np.zeros((starts.stored_orientation_rows(path, [7, 9]), len(starts.START_LEVELS)), bool))
    assert table.slot_pair_count.tolist() == [3, 0] and table.slot_hover_count.tolist() == [3, 1]
    assert table.near_capable.tolist() == [True, False]
    slots = torch.tensor([0, 0, 0, 1])
    torch.manual_seed(3)
    stored = table.draw(slots, torch.tensor([True, True, False, False]), torch.zeros(4, dtype=torch.long))
    bank, _, rest, yaw_bin, x_bin, y_bin, kind, level, lifted, row = table.cells(stored, slots)
    nx, ny = starts.grid_bins(table.grid)
    cell = ((yaw_bin * nx + x_bin) * ny + y_bin).tolist()
    pairs = {(0, 2, 5, 0.0), (0, 11, 383, 0.0), (1, 4, 77, 0.031)}
    for k in (0, 1):
        level_index = starts.START_LEVELS.index(round(float(level[k]), 2))
        assert (int(row[k]), level_index, cell[k], round(float(lifted[k]), 6)) in pairs
        assert int(kind[k]) == (starts.KIND_HAND_SUPPORTED if int(row[k]) == 1 else starts.KIND_SELF_STABLE)
    assert cell[2] in (5, 6, 7) and float(level[2]) == 0.0 and int(row[2]) == 0
    assert cell[3] == 100 and int(row[3]) == 2 and int(bank[3]) == -1
    # The filter's override: (slot, orientation, level, cell) -> the stored index; absent cells give -1.
    found = table.stored_index(torch.tensor([0, 0, 0, 1]), torch.tensor([1, 0, 0, 0]), torch.tensor([4, 11, 3, 0]),
                               torch.tensor([77, 383, 5, 100]))
    assert found[2].item() == -1 and found[3].item() == -1
    decoded = table.cells(found[:2], torch.tensor([0, 0]))
    assert decoded[9].tolist() == [1, 0] and abs(float(decoded[8][0]) - 0.031) < 1e-6
    # Pairs are drawn uniformly, not cells: three pairs of one cell each, ~1/3 each.
    many = table.cells(table.draw(torch.zeros(3000, dtype=torch.long), torch.ones(3000, dtype=torch.bool),
                                  torch.full((3000,), 7)), torch.zeros(3000, dtype=torch.long))
    share = (many[9] == 1).double().mean().item()
    assert 0.28 < share < 0.39

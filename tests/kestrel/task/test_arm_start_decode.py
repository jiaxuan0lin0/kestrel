"""The arm start table's batched decode (core/mdp/arm_starts.py ArmStartTable: one unpack / search pass over the
rank's rows instead of one per target) loads a v8 table bit for bit as the per-target decode it replaced (the reference
below, that decode as it was, with the v8 start choice's columns per target): every tensor's dtype, shape and values, on
a random synthetic table (CPU)."""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch

from manipulation.tasks.kestrel.core.mdp import arm_starts as starts
from manipulation.tasks.kestrel.core.scene.object_density import target_set_mass_contract  # noqa: E402
from manipulation.tasks.kestrel.core.mdp.start_bins import NO_RUNG, START_BINS

DIGEST = "cd" * 32
# The requested targets in slot order (not ascending: the per-slot offsets follow the request); HOVER_ONLY has no near
# cell, HELD_ONLY only held-up pairs, unusable in the physics bins 0-3.
TARGETS = (21, 3, 89, 8, 55, 5, 34, 13)
HOVER_ONLY, HELD_ONLY = 8, 21


def _random_table(path):
    """A v8 table of TARGETS (identity rest poses) with random masks, lifts and rungs: 1-3 orientations per target (the
    first self-stable, then yaw turns of it - its rest mode - or a 10 deg tilt from it, without hover cells), rows
    without near cells, held-up (orientation, level) rows with a rung or NO_RUNG per physics bin (usable in one bin at
    least), rung 0 on the table."""
    from manipulation.tasks.kestrel.core.targets.derived_inputs import write_assembled_header

    generator = np.random.default_rng(11)
    per = starts.cells_per_orientation(starts.generation_parameters())
    levels = len(starts.START_LEVELS)
    record = {**starts.feedforward_metadata(target_set_mass_contract(False)), "target_set": DIGEST}
    rungs = len(record["feedforward_ladder"])
    tilt = [math.sin(math.radians(5.0)), 0.0, 0.0, math.cos(math.radians(5.0))]
    entries = {}
    for target in TARGETS:
        count = int(generator.integers(1, 4))
        kinds = np.array([starts.KIND_SELF_STABLE] + [int(generator.choice((starts.KIND_SELF_STABLE,
                                                                            starts.KIND_HAND_SUPPORTED)))
                                                      for _ in range(count - 1)], np.int8)
        tilted = kinds == starts.KIND_HAND_SUPPORTED
        yaw = generator.uniform(-math.pi, math.pi, count)
        orientation = np.array([tilt if t else [0.0, 0.0, math.sin(a / 2), math.cos(a / 2)] for a, t in zip(yaw, tilted)],
                               np.float32)
        near = (generator.random((count, levels, per)) < 0.03) & (generator.random((count, levels, 1)) < 0.6)
        near &= target != HOVER_ONLY
        near[0, 0, 0] |= target == HELD_ONLY
        hover = (generator.random((count, per)) < 0.05) & ~tilted[:, None]
        hover[0, generator.integers(per)] = True
        held = (generator.random((count, levels)) < 0.4) | (target == HELD_ONLY)
        lift = np.where(held, generator.uniform(0.005, 0.04, (count, levels)), 0.0).astype(np.float32)
        rung = generator.integers(0, rungs, (count, levels, START_BINS))
        rung[generator.random(rung.shape) < 0.4] = NO_RUNG
        rung[np.arange(count)[:, None], np.arange(levels), generator.integers(START_BINS, size=(count, levels))] = \
            generator.integers(0, rungs, (count, levels))
        if target == HELD_ONLY:
            rung[..., :4], rung[..., 4] = NO_RUNG, 1
        rung[~held] = 0
        entries[target] = {
            "bank_index": np.full(count, -1, np.int32), "orientation_xyzw": orientation,
            "rest_height_m": generator.uniform(0.01, 0.05, count).astype(np.float32), "orientation_kind": kinds,
            "tilt_from": np.where(tilted, 0, -1).astype(np.int16), "tilt_feature": np.where(tilted, 0, -1).astype(np.int16),
            "tilt_deg": np.where(tilted, 5.0, 0.0).astype(np.float32), "lift_m": lift,
            "touching": np.ones((count, levels), np.uint8), "near_mask": np.packbits(near, axis=-1),
            "hover_mask": np.packbits(hover, axis=-1), "feedforward_rung": rung.astype(np.uint8),
            "feedforward_direction_nm": generator.normal(0.0, 0.2, 22).astype(np.float32)}
    placement = starts.placement()
    record["controls"] = {"robot": {"base_position_m": placement["base_position_m"]},
                          "table": {"x_bounds_m": placement["x_bounds_m"], "y_bounds_m": placement["y_bounds_m"]}}
    starts.write_arm_start_table(path, entries, record)
    write_assembled_header(path, starts.ARM_START_COLUMNS_KIND, target_set=DIGEST)
    return path


def _per_target_reference(path, target_ids, device="cpu") -> dict:
    """The per-target decode of ArmStartTable as it was until the batched one (11-26), on validated columns, and the v8
    start choice's columns (12-18) per target: its pairs (rows with near cells) in row order, numbered over the
    targets; its on-table pairs; per physics bin its held-up pairs usable there."""
    metadata, entries = starts.read_entries(path, target_ids)
    columns = {name: [entries[int(target)][name] for target in target_ids] for name in starts.TABLE_ARRAYS}
    grid = {name: metadata[name] for name in ("region_m", "cell_m", "yaw_bins")}
    levels = len(starts.START_LEVELS)
    per = starts.cells_per_orientation(grid)
    nx, ny = starts.grid_bins(grid)

    def mask_cells(mask):
        bits = np.unpackbits(np.asarray(mask, dtype=np.uint8).reshape(-1, mask.shape[-1]), axis=-1)[:, :per]
        return np.nonzero(bits)

    def pack(row, cell):
        per_yaw = nx * ny
        return starts.pack_cells(row, cell // per_yaw, (cell // ny) % nx, cell % ny, grid).astype(np.int64)

    near_cells, pair_sizes, slot_pairs, hover_cells = [], [], [], []
    for near, hover in zip(columns["near_mask"], columns["hover_mask"]):
        row, cell = mask_cells(near)
        pairs, sizes = np.unique(row, return_counts=True)
        near_cells.append(pack(row, cell))
        pair_sizes.append(sizes)
        slot_pairs.append(len(pairs))
        row, cell = mask_cells(hover)
        hover_cells.append(pack(row * levels, cell))
    near_count = np.array([len(c) for c in near_cells])
    hover_count = np.array([len(c) for c in hover_cells])
    sizes = np.concatenate(pair_sizes + [np.zeros(0, dtype=np.int64)])
    first_cell = np.cumsum(np.concatenate(([0], sizes[:-1]))).astype(np.int64)
    orientation_count = [len(index) for index in columns["bank_index"]]
    as_long = dict(dtype=torch.long, device=device)
    reference = {
        "pair_first": torch.tensor(first_cell, **as_long), "pair_count": torch.tensor(sizes, **as_long),
        "slot_pair_first": torch.tensor(np.cumsum([0] + slot_pairs[:-1]), **as_long),
        "slot_pair_count": torch.tensor(slot_pairs, **as_long),
        "slot_near_first": torch.tensor(np.cumsum(np.concatenate(([0], near_count[:-1]))), **as_long),
        "slot_near_count": torch.tensor(near_count, **as_long),
        "slot_hover_first": torch.tensor(int(near_count.sum()) + np.cumsum(np.concatenate(([0], hover_count[:-1]))),
                                         **as_long),
        "slot_hover_count": torch.tensor(hover_count, **as_long),
        "slot_orientation_first": torch.tensor(np.cumsum([0] + orientation_count[:-1]), **as_long),
        "cell": torch.tensor(np.concatenate(near_cells + hover_cells + [np.zeros(1)]).astype(np.int32), device=device),
        "bank_index": torch.tensor(np.concatenate(columns["bank_index"]), **as_long),
        "orientation_xyzw": torch.tensor(np.concatenate(columns["orientation_xyzw"]).reshape(-1, 4), device=device),
        "rest_height_m": torch.tensor(np.concatenate(columns["rest_height_m"]), device=device),
        "orientation_kind": torch.tensor(np.concatenate(columns["orientation_kind"]).astype(np.int64), device=device),
        "lift_m": torch.tensor(np.concatenate(columns["lift_m"]).reshape(-1), device=device),
        "level": torch.tensor(starts.START_LEVELS, dtype=torch.float32, device=device),
    }
    reference["slot_kind"] = torch.where(reference["slot_pair_count"] > 0, starts.KIND_SELF_STABLE, starts.KIND_HOVER)
    reference["_search_bits"] = int(max(1, int(near_count.max()) if len(near_count) else 1)).bit_length()
    bins = columns["feedforward_rung"][0].shape[-1]
    table_pairs, table_count, bin_pairs, pair = [], [], [[[] for _ in target_ids] for _ in range(bins)], 0
    for k, (near, lift, rung) in enumerate(zip(columns["near_mask"], columns["lift_m"], columns["feedforward_rung"])):
        own = []
        for orientation in range(near.shape[0]):
            for level in range(levels):
                if not np.unpackbits(near[orientation, level])[:per].any():
                    continue
                if lift[orientation, level] == 0.0:
                    own.append(pair)
                for b in range(bins):
                    if lift[orientation, level] > 0.0 and rung[orientation, level, b] != NO_RUNG:
                        bin_pairs[b][k].append(pair)
                pair += 1
        table_pairs += own
        table_count.append(len(own))
    bin_count = np.array([[len(pairs) for pairs in in_bin] for in_bin in bin_pairs], dtype=np.int64)
    ladder = torch.tensor(metadata["feedforward_ladder"], dtype=torch.float32, device=device)
    rung_scale = torch.zeros(NO_RUNG + 1, dtype=torch.float32, device=device)
    rung_scale[:len(ladder)] = ladder
    reference.update({
        "slot_table_first": torch.tensor(np.cumsum([0] + table_count[:-1]), **as_long),
        "slot_table_count": torch.tensor(table_count, **as_long),
        "table_pair": torch.tensor(table_pairs + [0], **as_long),
        "bin_first": torch.tensor(np.cumsum(np.concatenate(([0], bin_count.reshape(-1)[:-1]))).reshape(bins, -1),
                                  **as_long),
        "bin_count": torch.tensor(bin_count, **as_long),
        "bin_pair": torch.tensor([p for in_bin in bin_pairs for pairs in in_bin for p in pairs] + [0], **as_long),
        "near_weight": torch.tensor([[float(table_count[k] + bin_count[b, k] > 0) for k in range(len(target_ids))]
                                     for b in range(bins)], dtype=torch.float64, device=device),
        "feedforward_rung": torch.tensor(np.concatenate([r.reshape(-1, bins) for r in columns["feedforward_rung"]]),
                                         device=device),
        "feedforward_ladder": ladder, "_rung_scale": rung_scale,
        "feedforward_direction_nm": torch.tensor(np.stack(columns["feedforward_direction_nm"]), device=device),
        "bins": bins})
    reference["metadata"], reference["grid"], reference["levels"] = metadata, grid, levels
    return reference


def test_the_batched_decode_loads_a_table_bit_for_bit_as_the_per_target_decode(tmp_path):
    path = _random_table(tmp_path / "arm_starts.npz")
    for ids in (TARGETS, TARGETS[1::2]):
        table = starts.ArmStartTable(path, ids, "cpu", target_set=DIGEST, rest_quaternion_xyzw=np.tile([0, 0, 0, 1.0], (len(ids), 1)),
                                     near_top=np.zeros((starts.stored_orientation_rows(path, ids), len(starts.START_LEVELS)), bool))
        reference = _per_target_reference(path, ids)
        for key, expected in reference.items():
            value = getattr(table, key)
            if isinstance(expected, torch.Tensor):
                assert value.dtype == expected.dtype and value.shape == expected.shape, (ids, key)
                assert torch.equal(value, expected), (ids, key)
            else:
                assert value == expected, (ids, key)
    # The table reaches every branch: a hover-only slot, held-up pairs in every bin, on-table pairs, a slot
    # near-capable in some bins only.
    table = starts.ArmStartTable(path, TARGETS, "cpu", target_set=DIGEST,
                                 rest_quaternion_xyzw=np.tile([0, 0, 0, 1.0], (len(TARGETS), 1)),
                                 near_top=np.zeros((starts.stored_orientation_rows(path, TARGETS), len(starts.START_LEVELS)),
                                                   bool))
    hover_only, held_only = TARGETS.index(HOVER_ONLY), TARGETS.index(HELD_ONLY)
    assert int(table.slot_pair_count[hover_only]) == 0 and int(table.slot_table_count[held_only]) == 0
    assert table.near_weight[:4, held_only].tolist() == [0.0] * 4 and float(table.near_weight[4, held_only]) == 1.0
    assert bool((table.bin_count.sum(1) > 0).all()) and int(table.slot_table_count.sum()) > 0


def test_the_row_decode_matches_unpackbits_with_a_partial_last_byte():
    """row_cell_counts / decode_cells over masks whose cell count is not a multiple of 8 (padding bits set) and rows
    spanning several decode steps: np.unpackbits(...)[:, :per]'s cells, row then cell order, at row_base * per + cell."""
    generator = np.random.default_rng(3)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for per, device in itertools.product((13, 384), devices):
        masks = generator.integers(0, 256, size=(5000, (per + 7) // 8), dtype=np.uint8)
        masks[::7] = 0
        base = generator.integers(0, 50, size=len(masks))
        real = starts.DECODE_STEP_BITS
        starts.DECODE_STEP_BITS = 8 * masks.shape[1] * 333
        try:
            counts = starts.row_cell_counts(torch.from_numpy(masks).to(device), per)
            out = starts.decode_cells(torch.from_numpy(masks).to(device), torch.from_numpy(base).to(device), per)
        finally:
            starts.DECODE_STEP_BITS = real
        row, cell = np.nonzero(np.unpackbits(masks, axis=1)[:, :per])
        assert counts.dtype == torch.int64 and out.dtype == torch.int32
        assert np.array_equal(counts.cpu().numpy(), np.bincount(row, minlength=len(masks)))
        assert np.array_equal(out.cpu().numpy(), (base[row] * per + cell).astype(np.int32))

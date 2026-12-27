"""The FR3 reset's start sampler in Warp kernels (core/mdp/arm_starts.py, arm_reset.py) computes what the earlier
tensor code computed: the table's draw and cell decode exactly; the cell placements (centre and jittered), the heading
seeds and the hover palm poses to float32 rounding (the kernels contract and order a few products differently)."""

from __future__ import annotations

import math

import pytest
import torch
from isaaclab.utils.math import combine_frame_transforms, quat_from_angle_axis, quat_mul

from manipulation.tasks.kestrel.core.mdp import arm_reset
from manipulation.tasks.kestrel.core.mdp import arm_starts as starts
from manipulation.tasks.kestrel.core.mdp.random_open_hand import (lowest_open_hand_offset,
                                                                   open_hand_points_palm)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
GRID = {"region_m": ((-0.10, 0.10), (-0.15, 0.15)), "cell_m": 0.05, "yaw_bins": 16}


def _placements(orientation, rest, offset, yaw_bin, x_bin, y_bin, grid, palm_p, palm_q, base, jitter):
    """The tensor code the kernel replaces: cell_centres, object_start_pose, palm_target_in_base."""
    (x0, _), (y0, _) = grid["region_m"]
    width = 2.0 * math.pi / grid["yaw_bins"]
    yaw = -math.pi + (yaw_bin.to(torch.float32) + 0.5) * width
    xy = torch.stack((x0 + (x_bin.to(torch.float32) + 0.5) * grid["cell_m"],
                      y0 + (y_bin.to(torch.float32) + 0.5) * grid["cell_m"]), dim=-1)
    if jitter is not None:
        yaw = yaw + jitter[:, 0] * width
        xy = xy + jitter[:, 1:] * grid["cell_m"]
    turn = torch.zeros_like(orientation)
    turn[:, 2], turn[:, 3] = torch.sin(0.5 * yaw), torch.cos(0.5 * yaw)
    quaternion = quat_mul(turn, orientation)
    resting_z = 0.0 + rest
    position = torch.cat((xy, (resting_z + offset).unsqueeze(-1)), dim=-1)
    palm_position, palm_quaternion = combine_frame_transforms(position, quaternion, palm_p, palm_q)
    return yaw, xy, position, quaternion, resting_z, palm_position - base, palm_quaternion


def _random_unit(count, generator):
    q = torch.randn(count, 4, generator=generator)
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)


@pytest.mark.parametrize("device", DEVICES)
def test_the_placement_kernel_places_the_centres_and_the_jittered_cells(device):
    generator = torch.Generator().manual_seed(3)
    count = 2048
    nx, ny = starts.grid_bins(GRID)
    inputs = dict(orientation=_random_unit(2 * count, generator), rest=0.1 * torch.rand(2 * count, generator=generator),
                  offset=0.02 * torch.rand(2 * count, generator=generator),
                  yaw_bin=torch.randint(GRID["yaw_bins"], (2 * count,), generator=generator),
                  x_bin=torch.randint(nx, (2 * count,), generator=generator),
                  y_bin=torch.randint(ny, (2 * count,), generator=generator))
    palm_p, palm_q = 0.2 * torch.randn(count, 3, generator=generator), _random_unit(count, generator)
    base = torch.tensor([-0.5, 0.0, 0.0]) + 0.01 * torch.randn(count, 3, generator=generator)
    jitter = torch.rand(2 * count, 3, generator=generator) - 0.5
    inputs, palm_p, palm_q, base, jitter = ({k: v.to(device) for k, v in inputs.items()}, palm_p.to(device),
                                            palm_q.to(device), base.to(device), jitter.to(device))
    got = starts.cell_placements(*inputs.values(), GRID, palm_p, palm_q, base, jitter=jitter, centres=count)
    near = {k: v[:count] for k, v in inputs.items()}
    centre = _placements(*near.values(), GRID, palm_p, palm_q, base, None)
    jittered = _placements(*inputs.values(), GRID, palm_p.repeat(2, 1), palm_q.repeat(2, 1), base.repeat(2, 1), jitter)
    for name, value, c, j in zip(("yaw", "xy", "position", "quaternion", "resting_z", "palm", "palm_q"), got, centre,
                                 jittered):
        torch.testing.assert_close(value[:count], c, atol=2e-6, rtol=0, msg=name)
        torch.testing.assert_close(value[count:], j, atol=2e-6, rtol=0, msg=name)
    # centre_palm_targets: the same rows as the reset's centres, bit for bit (one kernel), with a (3,) base.
    single = starts.centre_palm_targets(*near.values(), GRID, palm_p, palm_q, base[0])
    reference = starts.cell_placements(*near.values(), GRID, palm_p, palm_q, base[:1].expand(count, 3))
    assert all(torch.equal(a, b) for a, b in zip(single, reference))


def _draw(table, slots, near, bins, u):
    """ArmStartTable.draw's tensor reference (the draws ``u`` given): a near draw picks one of its slot's pairs usable
    in its physics bin - the slot's on-table pairs, then the bin's held-up pairs of the slot - uniformly, then a cell of
    the pair; else one of the slot's hover cells."""
    on_table, held = table.slot_table_count[slots], table.bin_count[bins, slots]
    usable = on_table + held
    k = torch.minimum((u[0] * usable).long(), (usable - 1).clamp_min(0))
    from_table = table.table_pair[(table.slot_table_first[slots] + k).clamp(0, len(table.table_pair) - 1)]
    from_bin = table.bin_pair[(table.bin_first[bins, slots] + k - on_table).clamp(0, len(table.bin_pair) - 1)]
    pair = torch.where(k < on_table, from_table, from_bin)
    size, first = table.pair_count[pair], table.pair_first[pair]
    near_index = first + torch.minimum((u[1] * size).long(), (size - 1).clamp_min(0))
    hovers = table.slot_hover_count[slots]
    hover_index = table.slot_hover_first[slots] + torch.minimum((u[1] * hovers).long(), (hovers - 1).clamp_min(0))
    return torch.where(near, near_index, hover_index)


def _cells(table, stored, slots):
    packed, yaw_bin, x_bin, y_bin = starts.unpack_cells(table.cell[stored].long(), table.grid)
    orientation, level = packed // table.levels, packed % table.levels
    row = orientation + table.slot_orientation_first[slots]
    return (table.bank_index[row], table.orientation_xyzw[row], table.rest_height_m[row], yaw_bin, x_bin, y_bin,
            table.orientation_kind[row], table.level[level], table.lift_m[row * table.levels + level], row)


def _table(device, generator):
    """A synthetic ArmStartTable: 5 slots and 2 physics bins (slot 3 without near cells in either bin, slot 2 near in
    bin 1 only), random pairs, cells and orientations."""
    table = starts.ArmStartTable.__new__(starts.ArmStartTable)
    table.grid, table.levels = GRID, len(starts.START_LEVELS)
    long = lambda values: torch.tensor(values, dtype=torch.long, device=device)  # noqa: E731
    table.pair_count = long([3, 1, 5, 2, 2, 7, 1, 2, 3, 4])
    # The on-table pairs per slot and the held-up pairs per (bin, slot) (CSR, each list padded by one pair).
    table.slot_table_count = long([2, 1, 0, 0, 2])
    table.slot_table_first = long([0, 2, 3, 3, 3])
    table.table_pair = long([0, 1, 2, 6, 7, 0])
    table.bin_count = long([[1, 2, 0, 0, 1], [0, 1, 1, 0, 2]])
    table.bin_first = torch.cumsum(torch.cat((long([0]), table.bin_count.reshape(-1)[:-1])), 0).reshape(2, 5)
    table.bin_pair = long([3, 4, 5, 8, 4, 5, 9, 8, 0])
    table.pair_first = torch.cumsum(torch.cat((long([0]), table.pair_count[:-1])), 0)
    near_cells = int(table.pair_count.sum())
    table.slot_hover_count = long([2, 1, 3, 4, 1])
    table.slot_hover_first = near_cells + torch.cumsum(torch.cat((long([0]), table.slot_hover_count[:-1])), 0)
    table.slot_orientation_first = long([0, 3, 5, 9, 10])
    orientations = 13
    per = starts.cells_per_orientation(GRID)
    cells = int(table.slot_hover_count.sum()) + near_cells + 1
    table.cell = (torch.randint(3 * table.levels * per, (cells,), generator=generator)).to(torch.int32).to(device)
    table.bank_index = torch.randint(-1, 5, (orientations,), generator=generator).to(device)
    table.orientation_xyzw = _random_unit(orientations, generator).to(device)
    table.rest_height_m = torch.rand(orientations, generator=generator).to(device)
    table.orientation_kind = torch.randint(2, (orientations,), generator=generator).to(device)
    table.lift_m = torch.rand(orientations * table.levels, generator=generator).to(device)
    table.level = torch.tensor(starts.START_LEVELS, dtype=torch.float32, device=device)
    return table


@pytest.mark.parametrize("device", DEVICES)
def test_the_draw_and_cell_kernels_draw_and_decode_what_the_tensor_code_did(device):
    generator = torch.Generator().manual_seed(4)
    table = _table(device, generator)
    count = 5000
    slots = torch.randint(5, (count,), generator=generator).to(device)
    bins = torch.randint(2, (count,), generator=generator).to(device)
    usable = table.slot_table_count[slots] + table.bin_count[bins, slots]
    near = (torch.rand(count, generator=generator) < 0.6).to(device) & (usable > 0)
    torch.manual_seed(9)
    if device == "cuda":
        torch.cuda.manual_seed(9)
    stored = table.draw(slots, near, bins)
    torch.manual_seed(9)
    if device == "cuda":
        torch.cuda.manual_seed(9)
    u = torch.rand(2, count, device=device, dtype=torch.float64)
    assert torch.equal(stored, _draw(table, slots, near, bins, u))
    for got, want in zip(table.cells(stored, slots), _cells(table, stored, slots)):
        assert torch.equal(got, want)


def _heading_seeds(target, bases, spread):
    x, y, z, w = target.unbind(-1)
    heading = torch.atan2(2.0 * (y * z - x * w), 2.0 * (x * z + y * w))
    j7 = torch.remainder(bases[:, 6].unsqueeze(0) - heading.unsqueeze(1) + math.pi, 2.0 * math.pi) - math.pi
    seeds = bases.unsqueeze(0).expand(len(target), -1, -1).clone()
    seeds[:, :, 6] = j7
    return torch.cat((seeds, spread.unsqueeze(0).expand(len(target), -1, -1)), dim=1)


@pytest.mark.parametrize("device", DEVICES)
def test_the_heading_seed_kernel_turns_j7_as_the_tensor_code_did(device):
    generator = torch.Generator().manual_seed(5)
    target = _random_unit(4096, generator).to(device)
    bases, spread = (value.to(device) for value in starts.seed_tensors("cpu"))
    got, want = arm_reset.heading_seeds(target, bases, spread), _heading_seeds(target, bases, spread)
    assert got.shape == want.shape == (4096, len(bases) + len(spread), 7)
    # J7 compared on the circle (a value at the +-pi wrap may land on either side).
    difference = got - want
    difference[..., 6] = torch.remainder(difference[..., 6] + math.pi, 2.0 * math.pi) - math.pi
    assert float(difference.abs().max()) <= 2e-6
    assert bool(((got[..., 6] >= -math.pi) & (got[..., 6] <= math.pi)).all())


def _hover(count, home, top, clearance, points, u):
    """hover_palm_targets' tensor code (the draws ``u`` given)."""
    n = count * arm_reset.ARM_HOVER_CANDIDATES
    axis = torch.stack((torch.cos(2.0 * math.pi * u[:, 0]), torch.sin(2.0 * math.pi * u[:, 0]),
                        torch.zeros_like(u[:, 0])), -1)
    angle = torch.acos(1.0 - u[:, 1] * (1.0 - math.cos(arm_reset.ARM_HOVER_TILT_RAD)))
    vertical = torch.zeros_like(axis)
    vertical[:, 2] = 1.0
    turn = quat_mul(quat_from_angle_axis((2.0 * u[:, 2] - 1.0) * arm_reset.ARM_HOVER_YAW_RAD, vertical),
                    quat_from_angle_axis(angle, axis))
    quaternion = quat_mul(turn, home.expand(n, 4))
    low = lambda bounds, value: bounds[0] + (bounds[1] - bounds[0]) * value  # noqa: E731
    below = -lowest_open_hand_offset(quaternion, points)
    height = torch.maximum(low(arm_reset.ARM_HOVER_PALM_HEIGHT_M, u[:, 5]),
                           arm_reset.ARM_HOVER_TABLE_CLEARANCE_M + below)
    height = torch.maximum(height, top.repeat_interleave(arm_reset.ARM_HOVER_CANDIDATES) + clearance + below)
    position = torch.stack((low(arm_reset.ARM_HOVER_PALM_X_M, u[:, 3]), low(arm_reset.ARM_HOVER_PALM_Y_M, u[:, 4]),
                            height), -1)
    return position.view(count, -1, 3), quaternion.view(count, -1, 4)


@pytest.mark.parametrize("device", DEVICES)
def test_the_hover_kernel_draws_the_palm_poses_the_tensor_code_drew(device):
    count, clearance = 2048, 0.06
    home = quat_from_angle_axis(torch.tensor([math.pi]), torch.tensor([[1.0, 0.0, 0.0]]))[0].to(device)
    points = torch.tensor(open_hand_points_palm(), dtype=torch.float32, device=device)
    top = torch.rand(count, generator=torch.Generator().manual_seed(6)).to(device) * 0.3
    torch.manual_seed(8)
    if device == "cuda":
        torch.cuda.manual_seed(8)
    position, quaternion = arm_reset.hover_palm_targets(count, home, top, clearance, points)
    torch.manual_seed(8)
    if device == "cuda":
        torch.cuda.manual_seed(8)
    u = torch.rand(count * arm_reset.ARM_HOVER_CANDIDATES, 6, device=device)
    want_position, want_quaternion = _hover(count, home, top, clearance, points, u)
    torch.testing.assert_close(position, want_position, atol=2e-6, rtol=0)
    torch.testing.assert_close(quaternion, want_quaternion, atol=2e-6, rtol=0)

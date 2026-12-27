"""The continuation frame's one-launch capture and restore (state_gather.FrameGather) against their torch definitions:
every column kind (float32 / float64 / int32 / int64 / bool fields, world positions, ticks, the episode tick, a ring
in episode order, the burn-in memory and window length), the non-finite counts, the exactness flags and a field whose
tensor is replaced. The real codec's layout is checked bit for bit against the torch path it replaced by the GPU harness
(logs/analysis/newton_migration_20261218/p2d/gather_equiv.py)."""

from __future__ import annotations

import pytest
import torch

from manipulation.tasks.kestrel.task.pool.state_gather import (
    TICK, FrameGather, RowZero)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CachedLaunch replays CUDA launches only")

N, RING_ROWS, RING_WIDTH, MEMORY = 11, 5, 3, 4


def _fields(device, generator):
    def rand(*shape):
        return torch.randn(*shape, device=device, generator=generator)

    fields = dict(
        pose=rand(N, 7), wide=rand(N, 2, 3).double(), count32=torch.randint(-50, 50, (N,), device=device,
                                                                          dtype=torch.int32, generator=generator),
        big=torch.randint(0, 1000, (N, 2), device=device, generator=generator),
        flags=torch.rand(N, 2, device=device, generator=generator) > 0.5,
        tick=torch.randint(0, 400, (N,), device=device, generator=generator),
        ring=rand(RING_ROWS, N, RING_WIDTH))
    fields["big"][3, 1] = (1 << 24) + 1                             # no float32 integer: flagged
    fields["pose"][4, 5] = float("nan")
    fields["ring"][2, 7, 1] = float("inf")
    return fields


def _reference_capture(fields, ids, origins, start, count, memory):
    lanes, snapshots, snapshot, step, episode_start, frame = memory
    pose = fields["pose"][ids].clone()
    pose[:, :3] -= origins[ids]
    order = (count + torch.arange(RING_ROWS, device=ids.device)) % RING_ROWS
    ring = fields["ring"].transpose(0, 1)[ids[:, None], order[None, :]].reshape(len(ids), -1)
    first = episode_start[lanes]
    if snapshot < 0:
        window_memory = torch.zeros(len(ids), MEMORY, device=ids.device)
    else:
        window_memory = torch.where((first >= step)[:, None], 0.0, snapshots[snapshot, lanes])
        first = first.clamp_min(step)
    columns = [pose, fields["wide"][ids].reshape(len(ids), -1).float(), fields["count32"][ids, None].float(),
               fields["big"][ids].float(), fields["flags"][ids].float(),
               (fields["tick"][ids] - start[ids])[:, None].float(), (count - start[ids])[:, None].float(), ring,
               window_memory, (frame - first)[:, None].float()]
    return torch.cat(columns, -1)


def _gather(fields, origins, start, count_box, holder):
    gather = FrameGather(origins.device, origins, start=start, count=lambda: count_box[0])
    gather.add(fields["pose"], origin_axes={0: 0, 1: 1, 2: 2})
    gather.add(fields["wide"])
    gather.add(lambda: holder["count32"])
    gather.add(fields["big"], exact=True)
    gather.add(fields["flags"])
    gather.add(fields["tick"], mode=TICK)
    gather.add_episode_tick()
    gather.add(fields["ring"], ring=True)
    gather.add_memory(MEMORY)
    gather.add_window()
    return gather


def test_capture_and_restore_match_their_torch_definitions():
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(3)
    fields = _fields(device, generator)
    holder = {"count32": fields["count32"]}
    origins = torch.randn(N, 3, device=device, generator=generator) * 10.0
    start = torch.randint(0, 100, (N,), device=device, generator=generator)
    count_box = [137]
    gather = _gather(fields, origins, start, count_box, holder)
    width = gather.width
    ids = torch.tensor([7, 0, 4, 9, 3], device=device)
    lanes = torch.tensor([2, 0, 5, 1, 3], device=device)
    snapshots = torch.randn(3, 6, MEMORY, device=device, generator=generator)
    episode_start = torch.tensor([10, 40, 3, 25, 60, 8], device=device)
    for snapshot, step in ((-1, 0), (1, 30)):
        memory = (lanes, snapshots, snapshot, step, episode_start, 77)
        out = torch.empty(len(ids), width, device=device)
        nonfinite = torch.empty(len(ids), dtype=torch.int32, device=device)
        inexact = torch.zeros(width, dtype=torch.int32, device=device)
        gather.capture(ids, width, out, nonfinite, inexact, memory)
        reference = _reference_capture(fields, ids, origins, start, count_box[0], memory)
        assert torch.equal(out.view(torch.int32), reference.view(torch.int32))
        assert torch.equal(nonfinite, (~torch.isfinite(reference)).sum(-1).to(torch.int32))
        big_first = 7 + 6 + 1
        assert inexact.nonzero().flatten().tolist() == [big_first + 1]
        # Into a ring of frames: row i at [counter[rows[i]] % pages, rows[i]], nothing else written.
        pages, rows = 3, torch.tensor([4, 1, 0, 5, 2], device=device)
        counter = torch.tensor([7, 2, 9, 0, 4, 5, 1], device=device)
        ring = torch.full((pages, 7, width), -3.0, device=device)
        expected = ring.clone()
        expected[counter[rows] % pages, rows] = reference
        gather.capture(ids, width, ring, nonfinite, inexact, memory, (rows, counter, pages))
        assert torch.equal(ring.view(torch.int32), expected.view(torch.int32))
        assert torch.equal(nonfinite, (~torch.isfinite(reference)).sum(-1).to(torch.int32))

    # The restore writes every restored column back (into other rows, at another tick): the torch inverse.
    count_box[0] = 140
    packed = out[:, :width - MEMORY - 1].clone()
    packed[:, 5] = 0.25
    recipients = torch.tensor([1, 2, 5, 6, 8], device=device)
    expected = {name: value.clone() for name, value in fields.items()}
    expected_start = start.clone()
    stored_tick = packed[:, 7 + 6 + 1 + 2 + 2 + 1].long()
    new_start = count_box[0] - stored_tick
    expected_start[recipients] = new_start
    pose = packed[:, :7].clone()
    pose[:, :3] += origins[recipients]
    expected["pose"][recipients] = pose
    expected["wide"][recipients] = packed[:, 7:13].reshape(-1, 2, 3).double()
    expected["count32"][recipients] = packed[:, 13].to(torch.int32)
    expected["big"][recipients] = packed[:, 14:16].long()
    expected["flags"][recipients] = packed[:, 16:18].bool()
    expected["tick"][recipients] = packed[:, 18].long() + new_start
    order = (count_box[0] + torch.arange(RING_ROWS, device=device)) % RING_ROWS
    expected["ring"].transpose(0, 1)[recipients[:, None], order[None, :]] = packed[:, 20:].reshape(-1, RING_ROWS,
                                                                                                  RING_WIDTH)
    gather.restore(recipients, packed)
    for name, value in fields.items():
        same = (value.view(torch.int32) == expected[name].view(torch.int32)) if value.dtype == torch.float32 else (
            value == expected[name]) | (value.isnan() & expected[name].isnan() if value.is_floating_point() else False)
        assert bool(same.all()), name
    assert torch.equal(start, expected_start)


def test_a_replaced_field_tensor_is_read_from_its_new_storage():
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(4)
    fields = _fields(device, generator)
    holder = {"count32": fields["count32"]}
    origins = torch.zeros(N, 3, device=device)
    start = torch.zeros(N, dtype=torch.int64, device=device)
    gather = _gather(fields, origins, start, [0], holder)
    ids = torch.arange(N, device=device)
    out = torch.empty(N, gather.width, device=device)
    nonfinite = torch.empty(N, dtype=torch.int32, device=device)
    inexact = torch.zeros(gather.width, dtype=torch.int32, device=device)
    gather.capture(ids, gather.width - MEMORY - 1, out[:, :gather.width - MEMORY - 1], nonfinite, inexact)
    holder["count32"] = torch.arange(N, dtype=torch.int32, device=device) * 3
    gather.capture(ids, gather.width - MEMORY - 1, out[:, :gather.width - MEMORY - 1], nonfinite, inexact)
    assert torch.equal(out[:, 13], torch.arange(N, device=device, dtype=torch.float32) * 3)


def test_row_zero_writes_the_index_fills_it_replaces():
    """RowZero: the rows of every field (each dtype, scalar and multi-element rows, a field replaced between calls)
    become what fill_rows(field, ids, 0 / False) writes; the other rows keep their values."""
    from manipulation.tensor_rows import fill_rows

    device, n = torch.device("cuda"), 40
    generator = torch.Generator(device=device).manual_seed(3)
    holder = {
        "f32": torch.randn(n, device=device, generator=generator) + 3.0,
        "f64": torch.randn(n, 2, 3, device=device, generator=generator, dtype=torch.float64) - 2.0,
        "i32": torch.randint(1, 9, (n, 5), device=device, generator=generator, dtype=torch.int32),
        "i64": torch.randint(1, 9, (n,), device=device, generator=generator),
        "bool": torch.ones(n, 4, device=device, dtype=torch.bool),
    }
    zero = RowZero([lambda key=key: holder[key] for key in holder], device)
    for trial in range(3):
        if trial == 2:
            holder["f32"] = torch.randn(n, device=device, generator=generator) + 5.0     # a new storage
        ids = torch.randperm(n, device=device, generator=generator)[: 11 + trial]
        expected = {key: value.clone() for key, value in holder.items()}
        for value in expected.values():
            fill_rows(value, ids, False if value.dtype == torch.bool else 0)
        zero(ids)
        for key, value in holder.items():
            assert torch.equal(value, expected[key]), key
        assert all(bool(value.ne(0).any()) for value in holder.values())    # untouched rows remain

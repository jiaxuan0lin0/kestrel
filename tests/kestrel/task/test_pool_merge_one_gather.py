"""The continuation pool's merge (sampling.ContinuationStates.merge): its large fields in an arena allocated at
construction (12-19), the surviving rows in their slots, the admitted rows written into free slots. Within the pool's
capacity it equals the concatenate-and-filter merge bit for bit: the rows and their order, the per-target index and the
admitted mask, over updates with duplicate fingerprints, expired, non-finite and unknown-target rows, the per-target
capacity, empty updates and blocks smaller than the pool (since 11-25 no row is deleted for its band; since plan C a
row's band is its donor_h + 1, no evaluation). Beyond it (user 12-19) the oldest rows beyond their targets' floors go
first, never a floor row; the arena is never reallocated."""
import copy

import pytest
import torch

from manipulation.tasks.kestrel.core.targets.index import TargetIndex
from manipulation.tasks.kestrel.task.pool.core import (
    lexsort, segment_positions, uniform_keys)
from manipulation.tasks.kestrel.task.pool.sampling import ContinuationStates
from manipulation.tasks.kestrel.task.pool.state_codec import ERROR_COLUMNS

TARGETS = (3, 11, 40, 41)
WIDTH = 7
WINDOW = (3, 2)
CAPACITY = 8
MIN_ROWS = 3
FIELDS = (*ContinuationStates.BASE_FIELDS, 'window')
DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


class Reference:
    """The concatenate-and-filter merge (before 11-18, with the age floor of 11-20: an expired row stays among its
    target's ``min_rows`` newest) on plain row tensors; ``total``: the capacity rule of 12-19, written row by row."""

    def __init__(self, device, total=None):
        self.index = TargetIndex(sorted(TARGETS), device=device)
        self.total, self.device = (total, device)
        self.rows = dict(states=torch.zeros(0, WIDTH), errors=torch.zeros(0, len(ERROR_COLUMNS)),
                         target=torch.zeros(0, dtype=torch.int64), uid=torch.zeros(0, dtype=torch.int64),
                         fingerprint=torch.zeros(0, 2, dtype=torch.int64), recorded=torch.zeros(0, dtype=torch.int64),
                         score=torch.zeros(0), donor_h=torch.zeros(0, dtype=torch.int64),
                         milestone=torch.zeros(0, dtype=torch.bool), window=torch.zeros(0, *WINDOW))
        self.rows = {name: value.to(device) for name, value in self.rows.items()}

    def merge(self, candidates, *, update, max_age, min_rows):
        n_old, n_new = (len(self.rows['uid']), len(candidates['uid']))
        admitted = torch.zeros(n_new, dtype=torch.bool, device=self.device)
        rows = {name: torch.cat((value, candidates[name].to(device=self.device, dtype=value.dtype)))
                for name, value in self.rows.items()}
        keep = ((self.index.slots(rows['target']) >= 0) & torch.isfinite(rows['states']).all(-1)
                & torch.isfinite(rows['errors']).all(-1))
        rows = {name: value[keep] for name, value in rows.items()}
        source = keep.nonzero().flatten()
        evicted = 0
        if len(source):
            order = lexsort(rows['target'], -rows['recorded'], uniform_keys(rows['uid']))
            keys = torch.cat((rows['target'][order, None], rows['fingerprint'][order]), 1)
            _, group = torch.unique(keys, dim=0, return_inverse=True)
            position = torch.arange(len(order), device=self.device)
            first = torch.full((len(order),), len(order), dtype=torch.int64, device=self.device)
            first.scatter_reduce_(0, group, position, reduce='amin')
            order = order[first[group] == position]
            counts = torch.bincount(self.index.slots(rows['target'][order]), minlength=len(self.index))
            rank = segment_positions(counts, len(order))
            kept = (rank < CAPACITY) & ((rows['recorded'][order] > update - max_age) | (rank < min_rows))
            order, rank = order[kept], rank[kept]
            if self.total is not None and len(order) > self.total:
                recorded, key = (rows['recorded'][order].tolist(), uniform_keys(rows['uid'][order]).tolist())
                beyond = [i for i, r in enumerate(rank.tolist()) if r >= min_rows]
                beyond.sort(key=lambda i: (recorded[i], -key[i]))
                evicted = len(order) - self.total
                dropped = set(beyond[:evicted])
                order = order[[i for i in range(len(order)) if i not in dropped]]
            rows = {name: value[order] for name, value in rows.items()}
            survivors = source[order]
            admitted[survivors[survivors >= n_old] - n_old] = True
        self.rows = rows
        return admitted, evicted


def _candidates(generator, count, update, uid_start, device):
    rand = lambda *shape: torch.rand(*shape, generator=generator)
    states = rand(count, WIDTH)
    states[rand(count) < 0.03, 1] = float('nan')
    states[rand(count) < 0.02, 4] = float('inf')
    errors = rand(count, len(ERROR_COLUMNS))
    errors[rand(count) < 0.02, 2] = float('inf')
    labels = torch.tensor((*TARGETS, 999))
    target = labels[torch.randint(len(labels), (count,), generator=generator)]
    batch = dict(states=states, errors=errors, target=target, uid=torch.arange(uid_start, uid_start + count),
                 # Few distinct fingerprints: duplicates within one update and across updates.
                 fingerprint=torch.randint(0, 12, (count, 2), generator=generator),
                 recorded=update - torch.randint(0, 3, (count,), generator=generator), score=rand(count),
                 donor_h=torch.randint(0, 12, (count,), generator=generator),
                 milestone=torch.rand(count, generator=generator) < 0.5, window=rand(count, *WINDOW))
    return {name: value.to(device) for name, value in batch.items()}


def _same(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.is_floating_point():
        return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    return torch.equal(a, b)


def _run(seed, device, arena_rows, total):
    """16 updates of the arena merge against the reference; returns whether a target reached the per-target capacity
    and whether the pool's capacity rule acted."""
    generator = torch.Generator().manual_seed(seed)
    merged = ContinuationStates(CAPACITY, TARGETS, state_width=WIDTH, arena_rows=arena_rows, window_shape=WINDOW,
                                device=device)
    reference = Reference(device, total)
    storage = {name: value.data_ptr() for name, value in merged.arena.items()}
    uid, capped, evicted_any = 1, False, False
    for update in range(16):
        count = 0 if update in (5, 11) else int(torch.randint(1, 90, (1,), generator=generator))
        candidates = _candidates(generator, count, update, uid, device)
        uid += count
        if update in (7, 13) and len(merged):
            # A stored row gone non-finite (its slot's state) is dropped like a non-finite candidate; a non-finite
            # value in a free slot is not read.
            row = int(torch.randint(len(merged), (1,), generator=generator))
            merged.arena['states'][merged.slot[row], 2] = float('nan')
            reference.rows['states'][row, 2] = float('nan')
            free = sorted(set(range(merged.arena_rows)) - set(merged.slot.tolist()))
            if free:
                merged.arena['states'][free[0], 0] = float('inf')
        admitted = merged.merge(copy.deepcopy(candidates), update=update, max_age=4, min_rows=MIN_ROWS)
        expected, evicted = reference.merge(copy.deepcopy(candidates), update=update, max_age=4, min_rows=MIN_ROWS)
        assert _same(admitted, expected) and merged.evicted == evicted
        for name in FIELDS:
            assert _same(merged.rows_of(name), reference.rows[name]), name
        counts = torch.bincount(reference.index.slots(reference.rows['target']), minlength=len(TARGETS))
        assert _same(merged.count, counts) and _same(merged.start, torch.cumsum(counts, 0) - counts)
        # A restore's rows (sample's indices) read through the slots; every row its own slot; no reallocation.
        rows = torch.randperm(len(merged), generator=generator).to(device)
        assert _same(merged.gather('window', rows), reference.rows['window'][rows])
        assert len(torch.unique(merged.slot)) == len(merged) and len(merged) <= merged.arena_rows
        assert storage == {name: value.data_ptr() for name, value in merged.arena.items()}
        capped |= bool(len(merged)) and int(merged.count.max()) == CAPACITY
        evicted_any |= evicted > 0
    return capped, evicted_any


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_within_the_capacity_the_arena_merge_equals_the_concatenate_and_filter_merge(seed, device):
    assert _run(seed, device, arena_rows=CAPACITY * len(TARGETS), total=None) == (True, False)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_beyond_the_capacity_the_oldest_rows_beyond_the_floors_go_first(seed, device):
    total = MIN_ROWS * len(TARGETS) + 5
    assert _run(seed, device, arena_rows=total, total=total)[1], "the capacity never acted"


@pytest.mark.parametrize("device", DEVICES)
def test_the_rows_file_round_trip_keeps_the_rows_and_their_order(device):
    generator = torch.Generator().manual_seed(4)
    pool = ContinuationStates(CAPACITY, TARGETS, state_width=WIDTH, arena_rows=64, window_shape=WINDOW, device=device)
    for update in range(6):
        pool.merge(_candidates(generator, 40, update, 1 + 40 * update, device), update=update, max_age=4,
                   min_rows=MIN_ROWS)
    assert 0 < len(pool) < pool.arena_rows                            # a load into an arena larger than its rows
    saved = pool.state_dict()
    loaded = ContinuationStates(CAPACITY, TARGETS, state_width=WIDTH, arena_rows=64, window_shape=WINDOW,
                                device=device)
    loaded.load_state_dict(saved)
    for name in FIELDS:
        assert _same(loaded.rows_of(name), pool.rows_of(name)) and saved[name].device.type == 'cpu', name
    assert _same(loaded.slot, torch.arange(len(pool), device=loaded.device))


@pytest.mark.parametrize("device", DEVICES)
def test_the_age_limit_spares_a_slow_targets_newest_rows(device):
    """User 11-20 (max age 50, floor 16): a target whose rows are all older than 50 updates keeps exactly its 16 newest;
    a target admitting fast keeps only rows at most 50 updates old (up to the capacity)."""
    pool = ContinuationStates(64, (5, 6), state_width=WIDTH, arena_rows=128, device=device)
    # Target 5: 30 rows recorded at updates 0 .. 29; target 6: 2 rows per update 0 .. 99.
    recorded = torch.cat((torch.arange(30), torch.arange(100).repeat_interleave(2)))
    target = torch.cat((torch.full((30,), 5), torch.full((200,), 6)))
    count = len(target)
    batch = dict(states=torch.rand(count, WIDTH), errors=torch.rand(count, len(ERROR_COLUMNS)), target=target,
                 uid=torch.arange(1, count + 1), fingerprint=torch.stack((torch.arange(count), torch.zeros(count,
                                                                                 dtype=torch.long)), -1),
                 recorded=recorded, score=torch.rand(count), donor_h=torch.ones(count, dtype=torch.long),
                 milestone=torch.zeros(count, dtype=torch.bool))
    pool.merge({name: value.to(device) for name, value in batch.items()}, update=100, max_age=50, min_rows=16)
    slow = pool.recorded[pool.target == 5]
    assert sorted(slow.tolist()) == list(range(14, 30))                # exactly the 16 newest, all older than 50
    fast = pool.recorded[pool.target == 6]
    assert len(fast) == 64 and bool((fast > 100 - 50).all())          # young rows only, the capacity binds


@pytest.mark.parametrize("device", DEVICES)
def test_a_load_beyond_the_capacity_is_refused_before_it_changes_the_pool(device, monkeypatch):
    """Codex p2d3 L1: rows beyond the arena are refused by the layout check itself (a direct load too), the pool as it
    was; a load of exactly the arena's rows across a block boundary fills every slot."""
    monkeypatch.setattr(ContinuationStates, "BLOCK_ROWS", 4)
    generator = torch.Generator().manual_seed(5)
    source = ContinuationStates(CAPACITY, TARGETS, state_width=WIDTH, arena_rows=32, window_shape=WINDOW, device=device)
    for update in range(6):
        source.merge(_candidates(generator, 40, update, 1 + 40 * update, device), update=update, max_age=4,
                     min_rows=MIN_ROWS)
    saved = source.state_dict()
    rows = len(source)
    assert rows > 9
    pool = ContinuationStates(CAPACITY, TARGETS, state_width=WIDTH, arena_rows=9, window_shape=WINDOW, device=device)
    before = {name: pool.rows_of(name).clone() for name in FIELDS}
    with pytest.raises(ValueError, match='capacity'):
        pool.load_state_dict(saved)
    assert all(_same(pool.rows_of(name), value) for name, value in before.items()) and len(pool.slot) == 0
    nine = {key: (value[:9] if isinstance(value, torch.Tensor) else value) for key, value in saved.items()}
    pool.load_state_dict(nine)
    assert _same(pool.slot, torch.arange(9, device=pool.device)) and pool.evicted == 0
    for name in FIELDS:
        assert _same(pool.rows_of(name), saved[name][:9].to(pool.device)), name


def test_the_reserve_may_be_zero():
    """Codex p2d3 L4: no young-row reserve still holds every floor (the capacity is the floors)."""
    from manipulation.tasks.kestrel.task.pool.core import ContinuationPoolConfig

    assert ContinuationPoolConfig(young_row_reserve=0).young_row_reserve == 0
    with pytest.raises(ValueError):
        ContinuationPoolConfig(young_row_reserve=-1)

"""The continuation pool's EpisodeGroups keeps the finished episodes' keys and value rows and reduces them by key at
collect(): the metrics - keys, their order and the values - are those of a dense targets x start rows h0 x sources
table (K = layout R's 26 rows), on one rank and merged from rank-local dense parts, while its memory follows
the episodes instead of the targets."""
from __future__ import annotations

import pytest
import torch

from manipulation.tasks.kestrel.core.rl.episode_metrics import expand_tables

from manipulation.tasks.kestrel.core.targets.index import TargetIndex
from manipulation.tasks.kestrel.task.pool.sampling import EpisodeGroups
from tests.kestrel.task.pool_fakes import ERRORS, LAYOUTS

TARGETS = (11, 214, 1003, 40210)
ROWS = LAYOUTS["T"].K
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))]


class DenseEpisodeGroups:
    """The dense reference: one float64 row per (target, start rows h0 0 .. K - 1, source)."""
    SOURCES = ('original', 'pool')
    SPAN = ROWS
    NAMES = ('pos', 'rot', 'node_way', 'node_angle', 'palm6_pos', 'pos_limit', 'rot_limit', 'node_way_limit',
             'node_angle_limit', 'length', 'highest_row', 'paid_rows')

    def __init__(self, target_ids, device='cpu'):
        self.index = TargetIndex(sorted(target_ids), device=device)
        self.target_size = len(self.index)
        self.sums = torch.zeros(self.target_size * self.SPAN * len(self.SOURCES), 3 + len(self.NAMES),
                                dtype=torch.float64, device=device)

    def add(self, targets, start, sources, errors, limits, successes, finals, lengths, highest, paid, mask=None):
        if not len(targets):
            return
        column = start.long().clamp(0, self.SPAN - 1)
        slots = self.index.slots(targets.long())
        index = (slots.clamp_min(0) * self.SPAN + column) * len(self.SOURCES) + sources.long()
        values = torch.cat((torch.ones_like(errors[:, :1]), successes.float()[:, None], finals.float()[:, None], errors,
                            limits, lengths.float()[:, None], highest.float()[:, None], paid.float()[:, None]),
                           -1).to(torch.float64)
        valid = slots >= 0
        if mask is not None:
            valid = valid & mask
        values = torch.where(valid[:, None], values, torch.zeros_like(values))
        self.sums.index_add_(0, index, values)

    def collect(self, distributed=False):
        if distributed:
            import torch.distributed as dist
            dist.all_reduce(self.sums)
        groups = self.sums[:, 0].nonzero().flatten()
        keys, rows = (groups.cpu().tolist(), self.sums[groups].cpu().tolist())
        self.sums.zero_()
        metrics = {'ContinuationPool/updated': 1.0}
        for key, (count, success, final, *sums) in zip(keys, rows):
            key, source = divmod(key, len(self.SOURCES))
            slot, start = divmod(key, self.SPAN)
            target = self.index.target_ids[slot]
            prefix = f'ContinuationPool/{target}/{start}/{self.SOURCES[source]}/'
            metrics.update({prefix + 'episodes': count, prefix + 'successes': success, prefix + 'finals': final})
            for name, value in zip(self.NAMES, sums):
                metrics[prefix + name] = value / count
        return metrics

    def clear(self):
        self.sums.zero_()


def _batch(generator, count, targets=TARGETS, device="cpu"):
    pick = torch.randint(0, len(targets) + 1, (count,), generator=generator)
    ids = torch.tensor([*targets, 999])[pick]                                  # 999: no target of the groups
    # Start rows h0 0 .. K - 1 and one above (clamped to K - 1).
    start = torch.randint(0, ROWS + 1, (count,), generator=generator)
    errors = torch.rand(count, ERRORS, generator=generator) * torch.tensor([0.2, 3.0, 0.5, 0.8, 0.3])
    limits = torch.where(torch.rand(count, 4, generator=generator) < 0.3, torch.tensor(-1.0),
                         torch.rand(count, 4, generator=generator))
    batch = dict(targets=ids, start=start, sources=torch.randint(0, 2, (count,), generator=generator),
                 errors=errors, limits=limits, successes=torch.rand(count, generator=generator) < 0.6,
                 finals=torch.rand(count, generator=generator) < 0.3,
                 lengths=torch.randint(1, 300, (count,), generator=generator),
                 highest=torch.randint(0, 23, (count,), generator=generator),
                 paid=torch.randint(0, 23, (count,), generator=generator),
                 mask=torch.rand(count, generator=generator) < 0.8)
    return {name: value.to(device) for name, value in batch.items()}


@pytest.mark.parametrize("device", DEVICES)
def test_sparse_groups_report_what_the_dense_table_reported(device):
    sparse, dense = EpisodeGroups(TARGETS, ROWS, device=device), DenseEpisodeGroups(TARGETS, device=device)
    generator = torch.Generator().manual_seed(0)
    for update in range(4):
        for _ in range(5):
            batch = _batch(generator, 257, device=device)
            sparse.add(**batch)
            dense.add(**batch)
        sparse.add(**{name: value[:0] for name, value in batch.items()})  # an empty reset adds nothing
        a, b = expand_tables(sparse.collect()), dense.collect()
        assert list(a) == list(b), f"update {update}: keys or their order differ"
        if device == "cpu":
            # The same additions per key in the same order (index_add_ on the CPU adds the rows in order).
            assert a == b
        else:
            # CUDA index_add_ adds float64 rows with atomics in no fixed order - in the dense table as well.
            assert all(abs(a[k] - b[k]) <= 1e-12 * max(1.0, abs(b[k])) for k in a)
    assert expand_tables(sparse.collect()) == {'ContinuationPool/updated': 1.0}


def test_rows_without_a_counted_episode_form_no_group():
    sparse, dense = EpisodeGroups(TARGETS, ROWS), DenseEpisodeGroups(TARGETS)
    batch = _batch(torch.Generator().manual_seed(5), 64)
    batch["mask"] = torch.zeros(64, dtype=torch.bool)
    sparse.add(**batch)
    dense.add(**batch)
    assert expand_tables(sparse.collect()) == dense.collect() == {'ContinuationPool/updated': 1.0}


def test_memory_does_not_scale_with_targets_times_ticks():
    groups = EpisodeGroups(tuple(range(1, 1001)), ROWS)
    assert not any(torch.is_tensor(value) and value.numel() > 10_000 for value in vars(groups).values())
    groups.add(**_batch(torch.Generator().manual_seed(1), 64, targets=(1, 2, 3)))
    assert sum(value.numel() for value in groups._values) == 64 * groups.WIDTH
    groups.clear()
    assert expand_tables(groups.collect()) == {'ContinuationPool/updated': 1.0}


def test_rank_local_sparse_cells_merge_to_the_one_process_table():
    """Rank-local (task/course/rank_local.py): each rank's groups over its own targets give only the cells
    with episodes (take, one host transfer, reduce: each key's rows summed in add order); rank 0 merges every rank's
    cells (metrics) into the table one process over every target reports for the same episodes, also when a rank has
    none (rank 1 in the second update) and whichever rank comes first."""
    shards, padded = ((11, 1003), (214, 40210)), 3
    one, ranks = EpisodeGroups(TARGETS, ROWS), [EpisodeGroups(shard, ROWS) for shard in shards]
    for update in range(2):
        generator = torch.Generator().manual_seed(update)
        active = (0,) if update else (0, 1)
        for _ in range(3):
            batch = _batch(generator, 128)
            for rank in active:
                mine = torch.isin(batch["targets"], torch.tensor(shards[rank]))
                ranks[rank].add(**{name: value[mine] for name, value in batch.items()})
            served = torch.isin(batch["targets"], torch.tensor([t for rank in active for t in shards[rank]]))
            one.add(**{name: value[served] for name, value in batch.items()})
        expected = expand_tables(one.collect())
        parts = []
        for groups in ranks:
            keys, values = groups.take()
            cells, sums = EpisodeGroups.reduce(keys.numpy(), values.numpy())
            assert len(cells) <= len(keys) and bool((sums[:, 0] != 0).all())
            parts.append((list(groups.index.target_ids) + [-1] * (padded - len(groups.index)), cells, sums))
        assert expand_tables(ranks[0].metrics(parts)) == expected
        assert expand_tables(ranks[0].metrics(parts[::-1])) == expected

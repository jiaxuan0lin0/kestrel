"""Generic coordinator transport, ordering, resume, and collective failure propagation."""
import os
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from manipulation.tasks.kestrel.core.rl.distributed_state import (
    DistributedTaskState,
)
from manipulation.tasks.kestrel.core.targets.target_sampling import (
    FailureWeightedTargetSampler,
)


class _Part:
    EVENT_STREAMS = ('samples', 'errors')

    def __init__(self, rank, mode):
        self.rank, self.mode = rank, mode
        self.rows = [rank + 10]
        self.calls = []

    def snapshot(self):
        if self.mode == 'snapshot_failure':
            raise ValueError('broken snapshot')
        return {'rows': self.rows}

    def rebase(self, snapshot):
        self.calls.append('rebase')
        self.rows = list(snapshot['rows'])

    def local_events(self, device):
        if self.mode == 'local_failure' and self.rank == 1:
            raise ValueError('broken local rows')
        if self.rank == 0:
            return {'samples': torch.tensor([[4, 10], [2, 11]], device=device),
                    'errors': torch.tensor([[1., .03125]], dtype=torch.float64, device=device)}
        return {'samples': torch.tensor([[2, 20]], device=device),
                'errors': torch.tensor([[2., -.0625]], dtype=torch.float64, device=device)}

    def order(self, packets):
        result = {}
        for name in self.EVENT_STREAMS:
            rows = torch.cat([packet[name] for packet in packets])
            result[name] = rows[torch.sort(rows[:, 0], stable=True).indices]
        return result

    def merge_events(self, ordered):
        self.calls.append('merge')
        if self.mode == 'merge_failure' and self.rank == 1:
            raise ValueError('broken merge')
        self.rows.extend(ordered['samples'][:, 1].tolist())
        assert torch.equal(ordered['errors'][:, 1], torch.tensor([.03125, -.0625], dtype=torch.float64))
        if self.mode == 'divergent' and self.rank == 1:
            self.rows.append(999)

    def replica_summaries(self):
        return [self.rows]

    def after_synchronize(self):
        self.calls.append('after')


def _worker(rank, rendezvous, output, mode):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        sampler = FailureWeightedTargetSampler((1, 4), 'cpu')
        sampler.success_ema.add_(rank * .1)
        term = SimpleNamespace(_target_sampler=sampler, _distributed_target_outcomes=[])
        part = _Part(rank, mode)
        coordinator = DistributedTaskState(term, (part,), 'cpu')
        if mode == 'snapshot_failure':
            with pytest.raises(RuntimeError, match='broken snapshot'):
                coordinator.initialize()
            return
        coordinator.initialize()
        assert part.rows == [10]
        assert torch.equal(sampler.success_ema, torch.full((2,), .5, dtype=torch.float64))
        term._distributed_target_outcomes = [
            (3 if rank == 0 else 1, torch.tensor([0, 1]), torch.tensor([rank == 0, rank == 1]))]
        if mode != 'normal':
            with pytest.raises(RuntimeError, match='synchronization failed'):
                coordinator.synchronize()
            assert 'after' not in part.calls
            return
        coordinator.synchronize()
        assert part.rows == [10, 11, 20, 10]
        assert part.calls == ['rebase', 'merge', 'after']
        assert term._distributed_target_outcomes == []
        expected = FailureWeightedTargetSampler((1, 4), 'cpu')
        expected.update(torch.tensor([0, 1, 0, 1]), torch.tensor([False, True, True, False]))
        assert torch.equal(sampler.success_ema, expected.success_ema)
        assert torch.equal(sampler.outcomes, expected.outcomes)
        if rank:
            part.rows = [999]
            sampler.success_ema.zero_()
        coordinator.rebase()
        assert part.rows == [10, 11, 20, 10]
        assert torch.equal(sampler.success_ema, expected.success_ema)
        if rank == 0:
            torch.save({'sampler': sampler.state_dict(), 'rows': part.rows}, output)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('mode', ['normal', 'local_failure', 'merge_failure', 'divergent', 'snapshot_failure'])
def test_coordinator_keeps_replicas_equal_and_propagates_failures(tmp_path, mode):
    mp.spawn(_worker, args=(str(tmp_path/'rendezvous'), str(tmp_path/'state.pt'), mode), nprocs=2, join=True)


def test_duplicate_streams_and_uninitialized_collectives_are_rejected():
    with pytest.raises(ValueError, match='unique'):
        DistributedTaskState(None, (_Part(0, 'normal'), _Part(0, 'normal')), 'cpu')
    coordinator = DistributedTaskState(None, (), 'cpu')
    with pytest.raises(RuntimeError, match='multi-rank'):
        coordinator.initialize()
    with pytest.raises(RuntimeError, match='before synchronizing'):
        coordinator.synchronize()


class _Reset:
    def __init__(self, rank):
        self._target_sampler = FailureWeightedTargetSampler((1, 2), "cpu")
        self._target_sampler.update(
            torch.tensor([0] * 20), torch.tensor([rank == 0] * 20)
        )
        self._distributed_target_outcomes = []
        self._target_outcome_ready = torch.tensor([True, False])


def _global_worker(rank, directory):
    torch.set_num_threads(1)
    os.environ["RANK"] = str(rank)
    dist.init_process_group(
        "gloo", rank=rank, world_size=2,
        init_method=f"file://{directory}/process-group",
        timeout=timedelta(seconds=90),
    )
    try:
        reset = _Reset(rank)
        coordinator = DistributedTaskState(reset, (), "cpu")
        coordinator.initialize()
        assert reset._target_sampler.state_dict() == _Reset(0)._target_sampler.state_dict()
        assert reset._target_outcome_ready.tolist() == [True, False]

        # Step-first order differs from naively concatenating rank histories:
        # rank 1 finishes earlier, then both finish at the same step.
        if rank == 0:
            reset._distributed_target_outcomes.append((11, torch.zeros(800, dtype=torch.long), torch.ones(800, dtype=torch.bool)))
        else:
            reset._distributed_target_outcomes.extend([
                (10, torch.zeros(600, dtype=torch.long), torch.zeros(600, dtype=torch.bool)),
                (11, torch.ones(400, dtype=torch.long), torch.zeros(400, dtype=torch.bool)),
            ])
        coordinator.synchronize()

        target = FailureWeightedTargetSampler((1, 2), "cpu")
        target.update(torch.zeros(20, dtype=torch.long), torch.ones(20, dtype=torch.bool))
        target.update(torch.tensor([0] * 1400 + [1] * 400), torch.tensor([False] * 600 + [True] * 800 + [False] * 400))
        torch.testing.assert_close(reset._target_sampler.success_ema, target.success_ema, atol=1e-12, rtol=1e-12)
        assert reset._target_sampler.outcomes.tolist() == [1420, 400]
        assert not reset._distributed_target_outcomes

        # No completed episodes anywhere: all ranks still enter collectives,
        # while histories and normal warm-up flags persist.
        target_before = reset._target_sampler.state_dict()
        coordinator.synchronize()
        assert reset._target_sampler.state_dict() == target_before

        # Rebase after a resume: pending pre-load outcomes are discarded, and
        # the restored state becomes the replicated baseline.
        reset._distributed_target_outcomes.append(
            (13, torch.zeros(99, dtype=torch.long), torch.ones(99, dtype=torch.bool))
        )
        coordinator.rebase()
        assert not reset._distributed_target_outcomes
        coordinator.synchronize()
        assert reset._target_sampler.state_dict() == target_before
        assert reset._target_outcome_ready.tolist() == [True, False]
        snapshots = [None, None]
        dist.all_gather_object(snapshots, reset._target_sampler.state_dict())
        assert snapshots[0] == snapshots[1]
    finally:
        dist.destroy_process_group()


def test_two_rank_global_target_outcomes_and_resume(tmp_path):
    mp.spawn(_global_worker, args=(str(tmp_path),), nprocs=2, join=True)


def test_coordinator_requires_initialized_process_group():
    with pytest.raises(RuntimeError, match="process group"):
        DistributedTaskState(None, (), "cpu").initialize()


# Original course/DDP cases restored with their native stage component.

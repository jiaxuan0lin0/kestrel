"""The ladder sampler's update contract (core/mdp/reset.py LadderTargetSampling; plan B, A8 / A12 / A14 (2); plan C:
layout R's 26 rows here): one rank's path is the sequential recursion over the canonical event sequence; the replicated
DistributedTaskState refuses the ladder sampler, which is rank-local since exp/fr3-b2-merge-20261126 stage 2 (its
two-rank tests: tests/kestrel/task/test_rank_local.py)."""

import random

import pytest
import torch

from manipulation.tasks.kestrel.core.mdp.reset import LadderTargetSampling
from manipulation.tasks.kestrel.core.rl.distributed_state import DistributedTaskState
from manipulation.tasks.kestrel.core.targets.target_sampling import LadderTargetSampler
from tests.kestrel.task.pool_fakes import LAYOUTS

ROWS = LAYOUTS["T"].labels()
K = len(ROWS)
TARGETS = (5, 6, 7, 8)
OBJECTS = torch.tensor([0, 0, 1, 1])
ENVS = 6


class _Reset(LadderTargetSampling):
    """The reset term's ladder-sampler side: the sampler and the queue of event rows its resets append."""

    def __init__(self):
        self._device = torch.device("cpu")
        self._target_sampler = LadderTargetSampler(TARGETS, OBJECTS, 2, "cpu",
                                                   near_share=0.5, row_labels=ROWS, grasp_of_target=TARGETS)
        self._target_outcome_queue = []
        self._distributed_target_outcomes = []
        self._distributed_state_enabled = False

    def queue(self, rows):
        """Rows (step, rank, env, slot, h) as one reset block (native hover starts): valid, plus one invalid row (not
        counted)."""
        block = torch.tensor([(*row, 0, 1) for row in rows] + [(0, 0, 0, 0, K, 0, 0)],
                             dtype=torch.long).reshape(-1, 7)
        self._target_outcome_queue.append(block)


def _updates():
    """The canonical event sequence, per update the rows of each rank: update 1 every rank, 2 all empty, 3 only rank
    0, 4 only rank 1; target slot 0 ends on both ranks at the same steps and crosses its 16th sample."""
    rng = random.Random(13)
    updates = []
    for update, ranks in enumerate(((0, 1), (), (0,), (1,), (0, 1), (0, 1))):
        rows = {0: [], 1: []}
        for step in range(update * 16, update * 16 + 16, 3):
            for rank in ranks:
                for env in rng.sample(range(ENVS), 3):
                    slot = 0 if env < 2 else rng.randrange(len(TARGETS))
                    rows[rank].append((step, rank, env, slot, rng.randint(0, K)))
        updates.append(rows)
    return updates


def _single_rank_tables():
    """One rank's path over the same canonical sequence: every update's rows queued, then the update boundary."""
    reset = _Reset()
    tables = []
    for rows in _updates():
        events = rows[0] + rows[1]
        random.Random(len(events)).shuffle(events)
        if events:
            reset.queue(events)
        reset.synchronize_target_outcomes()
        sampler = reset._target_sampler
        tables.append((sampler.row_reach.clone(), sampler.outcomes.clone(), sampler.probability.clone()))
    return tables


def test_the_replicated_task_state_refuses_the_rank_local_ladder_sampler():
    """The ladder sampler is rank-local (task/course/rank_local.LocalLadderTaskState: every rank's sampler holds
    its own objects' targets), so the replicated DistributedTaskState refuses it at construction - on every rank alike,
    from the sampler's type, never from data."""
    with pytest.raises(ValueError, match="rank-local"):
        DistributedTaskState(_Reset(), (), "cpu")


def test_the_single_rank_path_is_the_sequential_recursion():
    from tests.kestrel.core.test_ladder_target_sampling import _reference

    events = [row for rows in _updates() for rank in (0, 1) for row in rows[rank]]
    reach, counts = _reference(events, slots=len(TARGETS), rows=K)
    row_reach, outcomes, _ = _single_rank_tables()[-1]
    assert row_reach.tolist() == reach and outcomes.tolist() == counts

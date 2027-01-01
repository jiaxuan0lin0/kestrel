"""The ending episodes' outcomes at a reset, in one launch: the SAPG per-block monitor, the start-kind monitor and the target
sampler's event rows.

The rules are the reset event's own steps (core/mdp/reset.ResetScene._record_outcomes with LadderTargetSampling,
SettledWrapReset and KestrelReset), which the tests hold it to: the block and start-kind monitors count the completed native
episodes whose environment had a counted start and which no solver fault ended; the sampler gets a row per resetting
environment, the counted ones valid. Counts of 0 and 1 are exact in any order.
"""
from __future__ import annotations

import torch
import warp as wp

from manipulation.tensor_rows import row_index

from ...core.kernels.launch import KernelLaunch
from ...core.newton.solver_health import SOLVER_FAULT_TERM
from ...core.targets.target_sampling import LADDER_OUTCOME_COLUMNS
from ...core.task_state.tracker import get_task_state
from ..course.ladder import START_SOURCE_NATIVE_HOVER, START_SOURCE_NATIVE_NEAR, START_SOURCE_POOL

wp.set_module_options({"enable_backward": False})


@wp.kernel
def episode_outcomes(
    ids: wp.array(dtype=wp.int64), step: wp.int64, rank: wp.int64, fault: int, terms: wp.array(dtype=wp.int32),
    reset: wp.array(dtype=wp.bool), episode_length: wp.array(dtype=wp.int64), term_dones: wp.array2d(dtype=wp.bool),
    slot_of: wp.array(dtype=wp.int64), contact_start: wp.array(dtype=wp.bool), block_of: wp.array(dtype=wp.int64),
    ended_source: wp.array(dtype=wp.int64), ended_final: wp.array(dtype=wp.bool), ended_h: wp.array(dtype=wp.int64),
    ended_target: wp.array(dtype=wp.int64), target_ids: wp.array(dtype=wp.int64), ready: wp.array(dtype=wp.bool),
    blocks: wp.array3d(dtype=wp.float64), starts: wp.array3d(dtype=wp.float64), rows: wp.array2d(dtype=wp.int64),
    matched: wp.array(dtype=wp.bool),
):
    i = wp.tid()
    n = int(ids[i])
    slot = slot_of[n]
    source = ended_source[n]
    success = ended_final[n]
    completed = reset[n] and episode_length[n] > wp.int64(0)
    counts = completed and ready[n] and slot >= wp.int64(0) and not term_dones[n, fault]
    one = wp.float64(1.0)
    if counts and source != wp.int64(START_SOURCE_POOL):
        block = int(block_of[n])
        if block >= 0 and block < blocks.shape[0]:
            for k in range(terms.shape[0] + 1):
                blocks[block, k, 1] += one
            if success:
                blocks[block, 0, 0] += one
            else:
                for k in range(terms.shape[0]):
                    if term_dones[n, terms[k]]:
                        blocks[block, k + 1, 0] += one
        kind = 0 if contact_start[n] else 1
        starts[kind, 0, int(slot)] += one
        if success:
            starts[kind, 1, int(slot)] += one
    near = source == wp.int64(START_SOURCE_NATIVE_NEAR)
    counted = counts and (near or source == wp.int64(START_SOURCE_NATIVE_HOVER))
    if counted and target_ids[int(slot)] != ended_target[n]:
        matched[0] = False
    rows[i, 0] = step
    rows[i, 1] = rank
    rows[i, 2] = ids[i]
    rows[i, 3] = slot
    rows[i, 4] = ended_h[n]
    rows[i, 5] = wp.int64(1) if near else wp.int64(0)
    rows[i, 6] = wp.int64(1) if counted else wp.int64(0)
    if completed:
        ready[n] = True


class EpisodeOutcomes:
    """``record(event, env, env_ids)`` for the reset event ``event`` (KestrelReset)."""

    def __init__(self, env) -> None:
        names = list(env.termination_manager.active_terms)
        self._names = [name for name in names if name != "success"]
        self._terms = torch.tensor([names.index(name) for name in self._names], dtype=torch.int32, device=env.device)
        self._fault = names.index(SOLVER_FAULT_TERM)
        self._launch = KernelLaunch(episode_outcomes, env.device)
        # The SAPG monitor's [sum, count] pairs of this update, (blocks, success + terms, 2): views of it are the values
        # of its Metrics, which starts a new dictionary at every report.
        self._blocks = torch.zeros(1, 1 + len(self._names), 2, dtype=torch.float64, device=env.device)
        self._no_block = torch.full((env.num_envs,), -1, dtype=torch.int64, device=env.device)
        self._published: dict | None = None
        self._matched = torch.ones(1, dtype=torch.bool, device=env.device)

    def _publish(self, sapg) -> None:
        self._published = sapg.metrics.values
        self._blocks = torch.zeros(sapg.config.blocks, 1 + len(self._names), 2, dtype=torch.float64, device=self._terms.device)
        for block, table in enumerate(self._blocks.unbind(0)):
            for name, pair in zip(("success", *(f"termination_{name}" for name in self._names)), table.unbind(0), strict=True):
                self._published[f"sapg/{name}_block{block}"] = pair

    def record(self, event, env, env_ids: torch.Tensor) -> None:
        if not event._update_statistics or not hasattr(env, "reset_buf") or not len(env_ids):
            return
        sapg = getattr(env, "sapg", None)
        if sapg is not None and sapg.metrics.values is not self._published:
            self._publish(sapg)
        ladder, ids = get_task_state(env).ladder, row_index(env_ids)
        # The start-kind monitor decays at every reset with a candidate.
        event._start_monitor.mul_(event._start_monitor_decay)
        rows = torch.empty(len(ids), len(LADDER_OUTCOME_COLUMNS) + 1, dtype=torch.int64, device=ids.device)
        self._launch(len(ids), (
            ids, int(env.common_step_counter), event._outcome_rank, self._fault, self._terms, env.reset_buf,
            env.episode_length_buf, env.termination_manager._term_dones, event._episode_target_slot, event.contact_start,
            self._no_block if sapg is None else sapg.layout.train_block, ladder.ended_source, ladder.ended_final,
            ladder.ended_h, ladder.ended_target, event._target_ids, event._target_outcome_ready, self._blocks,
            event._start_monitor, rows, self._matched))
        torch._assert_async(self._matched, "The ladder snapshot of an ending episode names another target than the episode's.")
        event._target_outcome_queue.append(rows)


__all__ = ["EpisodeOutcomes"]

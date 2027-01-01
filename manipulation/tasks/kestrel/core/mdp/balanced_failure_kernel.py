"""The balanced failure tail's per-step ladder bookkeeping as one Warp kernel (core/mdp/balanced_failure.py).

Per environment and control step (after the termination terms; the ladder's end-of-step snapshot ``tracker.ladder`` is
this step's): the first step of the episode with a paid row is latched; an episode settled at this step (``done``: it ended
on the way to its first goal, or reached that goal and the next one is due; every environment is a training lane of its SAPG
``block``) that failed adds its tail and its latched rate to its own environment's row
(no atomics: summed per block once per update); one of a native hover start adds 1 to the columns of its block's
start-update cohort (TailColumns: the layout's K rows). The cohort counts are integers in float32: exact
and order-free under atomic adds up to 2^24 per entry.
"""

from __future__ import annotations

import torch
import warp as wp

from manipulation.tasks.kestrel.core.kernels.launch import CachedLaunch, KernelLaunch
from manipulation.tasks.kestrel.core.kernels.warp_math import torch_clamp_min_t

wp.init()


wp.set_module_options({"fuse_fp": False, "enable_backward": False})


FAILURE_TIME_EDGES_S = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
"""Bin edges [s] of the time from an episode's first paid row to its failure."""

# Cohort columns: 0 / 1 are every stage's (g's numerator, starts); the rest are the ladder's diagnostics (TailColumns).
NUMERATOR, STARTS, EARNED, FINAL_HOLD, FINAL, EARNED_FAILED = range(6)


class TailColumns:
    """The ladder cohort's column layout for a layout of ``rows`` = K rows (plan C: K-generic): the six counts above,
    then the earned and the earned-failed episodes by the start row h0 (0 .. K: K + 1 columns, 0 = no row passed), by
    the highest paid row (1 .. K: K columns) and the earned-failed ones by the time from the first paid row to the
    failure (len(FAILURE_TIME_EDGES_S) + 1 bins)."""

    def __init__(self, rows: int) -> None:
        if type(rows) is not int or rows < 1:
            raise ValueError(f"The ladder's row count must be a positive integer, got {rows!r}")
        self.rows = rows
        self.earned_by_start = 6
        self.failed_by_start = self.earned_by_start + rows + 1
        self.earned_by_row = self.failed_by_start + rows + 1
        self.failed_by_row = self.earned_by_row + rows
        self.failed_by_time = self.failed_by_row + rows
        self.count = self.failed_by_time + len(FAILURE_TIME_EDGES_S) + 1


@wp.kernel
def _ladder_tail_counts(
    done: wp.array(dtype=wp.bool),
    block: wp.array(dtype=wp.int64),
    source: wp.array(dtype=wp.int64),
    confirmed: wp.array(dtype=wp.int64),
    start_row: wp.array(dtype=wp.int64),
    paid: wp.array(dtype=wp.int64),
    paid_mask: wp.array(dtype=wp.int64),
    final: wp.array(dtype=wp.bool),
    ended_failed: wp.array(dtype=wp.bool),
    failure: wp.array(dtype=wp.bool),
    elapsed: wp.array(dtype=wp.int64),
    start_update: wp.array(dtype=wp.int64),
    tail: wp.array(dtype=float),
    kappa: wp.array(dtype=float),
    time_edges: wp.array(dtype=wp.int64),
    native_hover: wp.int64,
    cohort_slots: wp.int64,
    rows: int,
    final_hold_row: wp.int64,
    earned_by_start: int,
    failed_by_start: int,
    earned_by_row: int,
    failed_by_row: int,
    failed_by_time: int,
    first_paid: wp.array(dtype=wp.int64),
    cohorts: wp.array3d(dtype=float),
    failures: wp.array2d(dtype=float),
):
    n = wp.tid()
    earned = paid[n] > wp.int64(0)
    if earned and first_paid[n] < wp.int64(0):
        first_paid[n] = elapsed[n]
    if not done[n]:
        return
    if failure[n]:
        failures[n, 0] = failures[n, 0] - tail[n]
        failures[n, 1] = failures[n, 1] + kappa[n]
        failures[n, 2] = failures[n, 2] + 1.0
    if source[n] != native_hover:
        return
    slot = int(start_update[n] % cohort_slots)
    b = int(block[n])
    failed = ended_failed[n]
    wp.atomic_add(cohorts, slot, b, STARTS, 1.0)
    if earned and not failed:
        wp.atomic_add(cohorts, slot, b, NUMERATOR, 1.0)
    if earned:
        wp.atomic_add(cohorts, slot, b, EARNED, 1.0)
    if confirmed[n] >= final_hold_row:
        wp.atomic_add(cohorts, slot, b, FINAL_HOLD, 1.0)
    if final[n]:
        wp.atomic_add(cohorts, slot, b, FINAL, 1.0)
    if not earned:
        return
    start = wp.clamp(int(start_row[n]), 0, rows)
    # The highest paid row: the paid mask's highest set bit (bit k - 1 = row k).
    mask = paid_mask[n]
    highest = int(0)
    for k in range(rows):
        if ((mask >> wp.int64(k)) & wp.int64(1)) != wp.int64(0):
            highest = k
    wp.atomic_add(cohorts, slot, b, earned_by_start + start, 1.0)
    wp.atomic_add(cohorts, slot, b, earned_by_row + highest, 1.0)
    if not failed:
        return
    wp.atomic_add(cohorts, slot, b, EARNED_FAILED, 1.0)
    wp.atomic_add(cohorts, slot, b, failed_by_start + start, 1.0)
    wp.atomic_add(cohorts, slot, b, failed_by_row + highest, 1.0)
    waited = elapsed[n] - first_paid[n]
    time_bin = int(0)
    for edge in range(time_edges.shape[0]):
        if waited >= time_edges[edge]:
            time_bin = edge + 1
    wp.atomic_add(cohorts, slot, b, failed_by_time + time_bin, 1.0)


class LadderTailCounts:
    """The kernel over every environment (CachedLaunch on CUDA, ``wp.launch`` on CPU) for a layout of ``rows`` = K rows
    with the final-hold row ``final_hold_row`` (1-based): ``cohorts`` is (cohort slots, blocks, TailColumns.count),
    ``block`` every environment's SAPG block."""

    def __init__(self, device: torch.device | str, step_dt: float, rows: int, final_hold_row: int) -> None:
        self.device = torch.device(device)
        self.columns = TailColumns(rows)
        if type(final_hold_row) is not int or not 1 <= final_hold_row <= rows:
            raise ValueError(f"The final-hold row must be a row id in [1, {rows}], got {final_hold_row!r}")
        self.final_hold_row = final_hold_row
        # The time edges as whole control steps (the first step at or beyond each edge).
        steps = [int(-(-round(edge / step_dt, 9) // 1)) for edge in FAILURE_TIME_EDGES_S]
        self.time_edges = torch.tensor(steps, dtype=torch.long, device=self.device)
        self._launch = CachedLaunch(_ladder_tail_counts, self.device) if self.device.type == "cuda" else None

    def __call__(self, *, done, block, source, confirmed, start, paid, paid_mask, final, ended_failed, failure,
                 elapsed, start_update, tail, kappa, native_hover: int, cohort_slots: int, first_paid, cohorts,
                 failures) -> None:
        columns = self.columns
        args = (done, block, source, confirmed, start, paid, paid_mask, final, ended_failed, failure, elapsed,
                start_update, tail, kappa, self.time_edges, int(native_hover), int(cohort_slots), columns.rows,
                self.final_hold_row, columns.earned_by_start, columns.failed_by_start, columns.earned_by_row,
                columns.failed_by_row, columns.failed_by_time, first_paid, cohorts, failures)
        if self._launch is not None:
            self._launch(len(done), args)
            return
        wp.launch(_ladder_tail_counts, dim=len(done),
                  inputs=[wp.from_torch(arg) if isinstance(arg, torch.Tensor) else arg for arg in args], device="cpu")


@wp.kernel
def _settle_step(
    failed: wp.array(dtype=wp.bool), timed_out: wp.array(dtype=wp.bool), done: wp.array(dtype=wp.bool),
    faulted: wp.array(dtype=wp.bool), step_cost: wp.array(dtype=float), elapsed: wp.array(dtype=wp.int64),
    discount_powers: wp.array(dtype=float), unit_tail: wp.array(dtype=float), kappa: wp.array(dtype=float),
    ended_given: wp.array(dtype=wp.int64), switch_due: wp.array(dtype=wp.bool), ended_final: wp.array(dtype=wp.bool),
    horizon: wp.int64, dt: float, cost_num: wp.array(dtype=float), cost_den: wp.array(dtype=float),
    waits: wp.array2d(dtype=float), settled: wp.array(dtype=wp.bool), tail: wp.array(dtype=float),
):
    n = wp.tid()
    zero = wp.int64(0)
    weight = discount_powers[int(wp.clamp(elapsed[n] - wp.int64(1), zero, horizon))]
    cost_num[n] = cost_num[n] + weight * step_cost[n]
    cost_den[n] = cost_den[n] + weight * dt
    ended = done[n] and not faulted[n]
    tail[n] = 0.0
    if failed[n]:
        tail[n] = kappa[n] * unit_tail[int(wp.clamp(horizon - elapsed[n], zero, horizon))]
    settled[n] = ended_given[n] == zero and (ended or (switch_due[n] and not done[n]))
    # A time-out on the way to a later goal has not waited.
    if ended and timed_out[n] and not ended_final[n]:
        waits[n, 0] = waits[n, 0] + cost_num[n] / torch_clamp_min_t(cost_den[n], 1.0e-9)
        waits[n, 1] = waits[n, 1] + 1.0


class SettleStep:
    """The balanced failure term's step with the ladder (balanced_failure.py): the discounted cost rate of the step that
    just happened, the episodes settled at it, the failures' tails and the time-outs' cost rates, one launch."""

    def __init__(self, num_envs: int, device) -> None:
        self._launch = KernelLaunch(_settle_step, device)
        self._settled = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self._tail = torch.zeros(num_envs, device=device)

    def __call__(self, *arguments) -> tuple[torch.Tensor, torch.Tensor]:
        """``arguments``: _settle_step's inputs. Returns (settled, tail), valid until the next step."""
        self._launch(len(self._tail), (*arguments, self._settled, self._tail))
        return self._settled, self._tail


__all__ = ["EARNED", "EARNED_FAILED", "FAILURE_TIME_EDGES_S", "FINAL", "FINAL_HOLD", "LadderTailCounts", "NUMERATOR",
           "STARTS", "SettleStep", "TailColumns"]

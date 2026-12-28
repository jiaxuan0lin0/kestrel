"""The recorder's frame bookkeeping (ContinuationPool._record_frames: record_kernel's two launches after the capture)
against the torch steps it replaced, bit for bit, over a random episode stream: the ring (state, errors,
restorability, h), the supported run, the decided fallback, the paid milestone frame, the best slot (state, errors,
score, h, milestone flag), the burn-in window adoption, the frame counter and the returned per-lane values - with
non-finite states and errors, lanes that are inactive, resets and a terminal call whose non-recording lanes share the
dummy slot. The torch steps keep every column of a frame in their ring; the recorder's leaves the window's start memory out
and copies it from the rollout boundaries' snapshots."""

from __future__ import annotations

import pytest
import torch

from manipulation.tasks.kestrel.core.kernels.launch import KernelLaunch
from manipulation.tasks.kestrel.task.pool import burn_in
from manipulation.tasks.kestrel.task.pool.record_kernel import COPY_BEST, ERRORS, RECORD_FRAME
from manipulation.tasks.kestrel.task.pool.runtime import ContinuationPool

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the reduction order checked is CUDA's")

N, ROWS, WIDTH, HOLD = 24, 14, 13, 3
FIRST_MEMORY, WINDOW = 4, WIDTH - 1                                  # the memory's columns between the state's and the window's
RING = [*range(FIRST_MEMORY), WINDOW]
K, CADENCE = 4, 4
BOOKS = ("ring_errors", "ring_restorable", "ring_h", "record_frame", "record_run", "best_states",
         "best_errors", "best_score", "best_milestone", "best_h")


class Codec:
    """The codec's frame: per-environment state rows (some non-finite), the start memory of ``burn`` for the lanes
    ``record_slot`` and the tracker fields of a frame."""
    width = WIDTH

    def __init__(self, device, generator, burn, record_slot):
        self.device, self.generator, self.burn, self.record_slot = device, generator, burn, record_slot
        self.captured_nonfinite, self.terminal = None, False

    def draw(self):
        g, d = self.generator, self.device
        rand = lambda *shape: torch.rand(*shape, device=d, generator=g)  # noqa: E731
        self.state = torch.randn(N, WIDTH, device=d, generator=g)
        self.state[:, WINDOW] = torch.randint(0, 40, (N,), device=d, generator=g).float()
        self.state[rand(N) < 0.08, 2] = float("nan")
        errors = [rand(N) * scale for scale in (0.05, 0.5, 0.02, 0.4, 0.06)]
        errors[2][rand(N) < 0.06] = float("nan")
        errors[4][rand(N) < 0.03] = float("inf")
        flags = [rand(N) < share for share in (0.95, 0.9, 0.05, 0.05, 0.05, 0.92)]
        h = torch.randint(0, 12, (N,), device=d, generator=g)
        goal = torch.randint(0, 3, (N,), device=d, generator=g)
        ended = torch.where(rand(N) < 0.8, goal, torch.randint(0, 3, (N,), device=d, generator=g))
        self.fields = (*errors, *flags, h, ended, goal)

    def capture(self, ids, into=None):
        rows = self.state[ids]
        rows[:, FIRST_MEMORY:WINDOW] = self.burn.frame_memory(self.record_slot[ids], self.terminal)[0]
        self.captured_nonfinite = (~torch.isfinite(rows)).sum(-1).to(torch.int32)
        if into is None:
            return rows
        ring, slots, counter, pages = into
        ring[counter[slots] % pages, slots] = rows[:, RING]
        return None

    def ring_memory(self):
        now, past = (self.burn.frame_source(None, self.terminal, age)[2:4] for age in (0, HOLD))
        return (FIRST_MEMORY, self.burn.snapshots, self.burn.episode_start, *now, *past)

    def frame_fields(self):
        return self.fields

    def errors(self, ids):
        return torch.stack([field[ids] for field in self.fields[:5]], -1)

    def restorable(self, ids):
        valid, prelift, drop, severe, excessive = (field[ids] for field in self.fields[5:10])
        return valid & prelift & ~drop & ~severe & ~excessive

    def supported(self, ids):
        return self.restorable(ids) & self.fields[10][ids]

    def window_length(self, packed):
        return packed[:, WINDOW].long()


def _boundaries(device, lanes):
    """The burn-in's rollout boundaries of ``lanes`` (burn_in.BurnIn without its inputs' history)."""
    burn = object.__new__(burn_in.BurnIn)
    burn.steps, burn.cadence, burn.hold, burn.lanes, burn.step, burn.boundary = K, CADENCE, HOLD, lanes, -1, 0
    burn.boundaries, burn.memory_width = -(-(K + CADENCE + HOLD) // CADENCE), WINDOW - FIRST_MEMORY
    burn.snapshots = torch.zeros(burn.boundaries, ROWS + 1, burn.memory_width, device=device)
    burn.snapshot_nonfinite = torch.zeros(burn.boundaries, ROWS + 1, dtype=torch.int32, device=device)
    burn.snapshot_steps = [None] * burn.boundaries
    burn.episode_start = torch.zeros(ROWS + 1, dtype=torch.long, device=device)
    return burn


class BurnIn:
    def __init__(self, device, episode_start):
        self.episode_start = episode_start
        self.best_start = torch.zeros(ROWS + 1, dtype=torch.long, device=device)
        self.best_length = torch.zeros(ROWS + 1, dtype=torch.long, device=device)

    def adopt(self, slots, better, frame_step, length):
        self.best_start[slots] = torch.where(better, frame_step - length, self.best_start[slots])
        self.best_length[slots] = torch.where(better, length, self.best_length[slots])


class Recorder:
    """The pool's recorder state (ContinuationPool._allocate_recorder's buffers)."""

    def __init__(self, device, codec, burn_in, score_position):
        z = lambda *shape, dtype=torch.float32: torch.zeros(*shape, dtype=dtype, device=device)  # noqa: E731
        ring = HOLD + 1
        self.state_codec, self.burn_in, self.endpoint_hold_steps = codec, burn_in, HOLD
        self.ring_states, self.ring_errors = z(ring, ROWS + 1, len(RING)), z(ring, ROWS + 1, ERRORS)
        self.frames = z(ring, ROWS + 1, WIDTH)                       # the torch steps' ring: every column
        self.ring_restorable, self.ring_h = z(ring, ROWS + 1, dtype=torch.bool), z(ring, ROWS + 1, dtype=torch.long)
        self.ring_nonfinite = z(ring, ROWS + 1, dtype=torch.int32)
        self.record_frame, self.record_run = z(ROWS + 1, dtype=torch.long), z(ROWS + 1, dtype=torch.long)
        self.best_states, self.best_errors = z(ROWS + 1, WIDTH), z(ROWS + 1, ERRORS)
        self.best_score = torch.full((ROWS + 1,), torch.inf, device=device)
        self.best_milestone, self.best_h = z(ROWS + 1, dtype=torch.bool), z(ROWS + 1, dtype=torch.long)
        self._score_weights = torch.tensor(ContinuationPool.SCORE_WEIGHTS, device=device)
        self._score_position = score_position
        self._record_launch, self._copy_launch = KernelLaunch(RECORD_FRAME, device), KernelLaunch(COPY_BEST, device)
        self._window_column = len(RING) - 1
        self._ring_memory = codec.ring_memory
        self._windows = (burn_in.episode_start, burn_in.best_start, burn_in.best_length)
        self._frame_out = (z(N, dtype=torch.long), z(N, dtype=torch.long), z(N, dtype=torch.int32), z(N, ERRORS),
                           z(N, dtype=torch.bool), z(N), z(N, dtype=torch.bool))

    def copy_from(self, other):
        for name in BOOKS:
            getattr(self, name).copy_(getattr(other, name))
        for name in ("best_start", "best_length"):
            getattr(self.burn_in, name).copy_(getattr(other.burn_in, name))


def reference_record_frames(self, ids, slots, active, milestone):
    """The torch steps of _record_frames before record_kernel (the score and finiteness test inlined; every step counted,
    an inactive one ending the supported run, since 12-24)."""
    def score_of(errors):
        terms = torch.stack((errors[:, self._score_position], errors[:, 1], errors[:, 2], errors[:, 3]), -1)
        return (terms * self._score_weights).sum(-1)

    def admissible(states, errors, score):
        return torch.isfinite(states).all(-1) & torch.isfinite(errors).all(-1) & torch.isfinite(score)

    codec, hold = (self.state_codec, self.endpoint_hold_steps)
    frame = self.record_frame[slots]
    ring = frame % (hold + 1)
    state = codec.capture(ids)
    self.frames[ring, slots] = state
    errors = codec.errors(ids)
    self.ring_errors[ring, slots] = errors
    restorable = codec.restorable(ids)
    self.ring_restorable[ring, slots] = restorable
    confirmed = codec.fields[11][ids]
    self.ring_h[ring, slots] = confirmed
    run = torch.where(active & codec.supported(ids), self.record_run[slots] + 1, torch.zeros_like(frame))
    self.record_run[slots] = run
    decided = frame - hold
    past = decided.clamp_min(0) % (hold + 1)
    candidate = self.frames[past, slots]
    candidate_errors = self.ring_errors[past, slots]
    score = score_of(candidate_errors)
    better = (active & ~self.best_milestone[slots] & (decided >= 1) & (run > hold) & self.ring_restorable[past, slots]
              & admissible(candidate, candidate_errors, score) & (score < self.best_score[slots]))
    frame_score = score_of(errors)
    frame_ok = admissible(state, errors, frame_score)
    paid = (active & milestone & (frame >= 1) & restorable & frame_ok
            & (codec.fields[12][ids] == codec.fields[13][ids]))
    self.best_states[slots] = torch.where(paid[:, None], state, torch.where(better[:, None], candidate,
                                                                            self.best_states[slots]))
    self.best_errors[slots] = torch.where(paid[:, None], errors, torch.where(better[:, None], candidate_errors,
                                                                             self.best_errors[slots]))
    self.best_score[slots] = torch.where(paid, frame_score, torch.where(better, score, self.best_score[slots]))
    self.best_h[slots] = torch.where(paid, confirmed, torch.where(better, self.ring_h[past, slots], self.best_h[slots]))
    self.best_milestone[slots] |= paid
    start = self.burn_in.episode_start[slots]
    self.burn_in.adopt(slots, better, start + decided, codec.window_length(candidate))
    self.burn_in.adopt(slots, paid, start + frame, codec.window_length(state))
    self.record_frame[slots] = frame + 1
    return ring, errors, paid, frame_score, frame_ok, better


def _bits(tensor):
    return tensor.view(torch.int32) if tensor.dtype == torch.float32 else tensor


@pytest.mark.parametrize("score_position", (0, 4))
def test_record_frames_match_the_torch_steps(score_position):
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(11 + score_position)
    record_ids = torch.arange(ROWS, device=device) + 3                  # envs 3..16 record (slots 0..13)
    record_slot = torch.full((N,), ROWS, device=device)
    record_slot[record_ids] = torch.arange(ROWS, device=device)
    burn = _boundaries(device, record_ids)
    codec = Codec(device, generator, burn, record_slot)
    new = Recorder(device, codec, BurnIn(device, burn.episode_start), score_position)
    old = Recorder(device, codec, BurnIn(device, burn.episode_start), score_position)
    old.copy_from(new)
    hits = torch.zeros(3, dtype=torch.long, device=device)
    # A control step each, and after every eighth the terminal frames of the lanes that end there, in the same step.
    for step in range(320):
        codec.draw()
        codec.terminal = terminal = step % 9 == 8
        if not terminal:
            burn.begin_step([(torch.randn(1, N, (WINDOW - FIRST_MEMORY) // 2, device=device, generator=generator),) * 2],
                            (burn.step + 1) % CADENCE == 0)
        if terminal:                                                 # a reset: recording and other lanes, the
            ids = torch.randperm(N, device=device, generator=generator)[:10]     # latter on the dummy slot
            slots = record_slot[ids]
            active = (slots < ROWS) & (torch.rand(len(ids), device=device, generator=generator) < 0.9)
            milestone = torch.zeros_like(active)
        else:
            order = torch.randperm(ROWS, device=device, generator=generator)
            ids, slots = record_ids[order], order
            active = torch.rand(ROWS, device=device, generator=generator) < 0.93
            milestone = torch.rand(ROWS, device=device, generator=generator) < 0.12
        returned = ContinuationPool._record_frames(new, ids, slots, active, milestone)
        expected = reference_record_frames(old, ids, slots, active, milestone)
        recording = slots < ROWS                                     # the dummy slot's books: racing writes
        for name, mine, theirs in zip(("ring", "errors", "paid", "frame_score", "frame_ok"), returned, expected):
            assert torch.equal(_bits(mine)[recording], _bits(theirs)[recording]), (step, name)
        for name in BOOKS:
            rows = (slice(None), slice(ROWS)) if name.startswith("ring") else slice(ROWS)
            assert torch.equal(_bits(getattr(new, name)[rows]), _bits(getattr(old, name)[rows])), (step, name)
        assert torch.equal(_bits(new.ring_states[:, :ROWS]), _bits(old.frames[:, :ROWS][..., RING])), step
        for name in ("best_start", "best_length"):
            assert torch.equal(getattr(new.burn_in, name), getattr(old.burn_in, name)), (step, name)
        hits += torch.stack((expected[2].sum(), expected[5].sum(), (~expected[4]).sum()))
        if terminal:                                                 # the reset's recorder rows
            done = slots[slots < ROWS]
            burn.episode_start[done] = burn.step + 1
            for recorder in (new, old):
                recorder.record_frame[done] = 0
                recorder.record_run[done] = 0
                recorder.best_score[done] = torch.inf
                recorder.best_milestone[done] = False
    paid, better, rejected = hits.tolist()
    assert paid > 20 and better > 20 and rejected > 20, hits.tolist()
    assert float((new.best_states[:ROWS, FIRST_MEMORY:WINDOW] != 0).float().mean()) > 0.3


def _reference_finish(b, ids, ring, terminal_errors, terminal_score, admissible, retained_of):
    """ContinuationPool._finish_recordings' torch steps around its frame bookkeeping (6fda60a, verbatim but for the
    bookkeeping's returned values passed in and the counters as plain index adds)."""
    from manipulation.tasks.kestrel.task.pool.core import condition_keys

    def count(table, width, column, targets, mask):
        slots = b.index.slots(targets.long())
        index = (slots.clamp_min(0) * 2 + 0) * width + column
        table.view(-1).index_add_(0, index, (mask & (slots >= 0)).long())

    slots = b.record_slot[ids]
    ready = b.record_ready[slots]
    allowed = (b.h[ids] < b.final_hold_row) & ~(b.lifted_off[ids] | b.lifted[ids])
    terminal = b.ring_states[ring, slots]
    terminal_ok = b.ring_restorable[ring, slots] & admissible & (b.record_frame[slots] > 1)
    target = b.goal[ids]
    milestone = (b.step_fresh_paid[ids] > 0) & (b.h[ids] - b.step_h_delta[ids] < b.final_hold_row) & ~b.step_failed[ids]
    b.audit[:, 2].index_add_(0, b.band[ids] - 1, (ready & milestone & b.lifted_off[ids]).to(torch.float64))
    terminal_frame = ready & allowed & milestone & terminal_ok & (b.ended_target[ids] == target)
    states = torch.where(terminal_frame[:, None], terminal, b.best_states[slots])
    errors = torch.where(terminal_frame[:, None], terminal_errors, b.best_errors[slots])
    score = torch.where(terminal_frame, terminal_score, b.best_score[slots])
    donor_h = torch.where(terminal_frame, b.h[ids], b.best_h[slots])
    valid = ready & (terminal_frame | torch.isfinite(b.best_score[slots])) & (b.index.slots(target) >= 0)
    fault = b.fault[ids]
    count(b.outcomes, b.outcome_width, 7, target, valid & fault)
    valid = valid & ~fault
    count(b.yields, b.yield_width, 1, target, valid)
    count(b.yields, b.yield_width, 2, target, valid & terminal_frame)
    milestone_row = terminal_frame | b.best_milestone[slots]
    audit_row = (donor_h + 1).clamp_max(b.rows) - 1
    b.audit[:, 0].index_add_(0, audit_row, (valid & milestone_row).to(torch.float64))
    b.audit[:, 1].index_add_(0, audit_row, (valid & ~milestone_row).to(torch.float64))
    failed = valid & b.ended_failed[ids]
    count(b.outcomes, b.outcome_width, 4, target, failed)
    retained = retained_of(states)
    count(b.outcomes, b.outcome_width, 5, target, failed & ~retained)
    fingerprint = condition_keys((states[:, torch.arange(b.fingerprint_width, device=ids.device)] / 0.0001).round().long())
    return dict(slots=slots, active=ready & allowed, terminal=terminal_frame, valid=valid, errors=errors, score=score,
                donor_h=donor_h, milestone=milestone_row, failed=failed, target=target, fingerprint=fingerprint,
                states=states)


def test_finish_kernels_match_the_torch_steps():
    """FINISH_PRE / FINISH_FRAME / FINISH_STATES / COUNT_UNRETAINED against _finish_recordings' torch steps, bit for
    bit, over random recorder states: every branch (terminal frames, best-slot fallbacks, an infinite best score, an
    unknown target, solver faults, failures, the carried milestones, the dummy slot shared by non-recording lanes), the
    counts and audits, and fingerprints of quantization halfway cases and non-finite states."""
    from types import SimpleNamespace

    import numpy as np

    from manipulation.tasks.kestrel.core.targets.index import TargetIndex
    from manipulation.tasks.kestrel.task.pool.record_kernel import (
        COUNT_UNRETAINED, FINISH_FRAME, FINISH_PRE, FINISH_STATES)

    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(11)
    n, lanes, pages, width, fingerprint_width, rows, labels = 48, 10, 4, 30, 12, 7, 9
    integers = lambda low, high, *shape: torch.randint(low, high, shape, device=device, generator=g)  # noqa: E731
    chance = lambda p, *shape: torch.rand(*shape, device=device, generator=g) < p  # noqa: E731
    mix = torch.tensor(np.array([0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB], dtype=np.uint64)
                       .view(np.int64), device=device)
    inverse = float(np.float32(1.0) / np.float32(0.0001))
    no_memory = torch.zeros(1, 1, 1, device=device)
    launch = {kernel: KernelLaunch(kernel, device) for kernel in (FINISH_PRE, FINISH_FRAME, FINISH_STATES,
                                                                  COUNT_UNRETAINED)}
    checked = dict(terminal=0, fallback=0, unknown=0, faulted=0, failed=0, carried=0, unretained=0)
    for trial in range(12):
        label_values = (torch.randperm(1000, device=device, generator=g)[:labels] + 10**10).tolist()
        index = TargetIndex(label_values, device=device)

        def fresh_states(*shape):
            # Halfway cases of the 1e-4 quantum, large and non-finite values.
            values = (integers(-3000, 3000, *shape).float() + 0.5) * 1.0e-4
            values = torch.where(chance(0.3, *shape), torch.randn(*shape, device=device, generator=g) * 3, values)
            values = torch.where(chance(0.02, *shape), torch.full_like(values, float("nan")), values)
            return torch.where(chance(0.01, *shape), torch.full_like(values, 1.0e30), values)

        best_score = torch.rand(lanes + 1, device=device, generator=g)
        best_score[chance(0.3, lanes + 1)] = float("inf")
        goal = torch.tensor(label_values, device=device)[integers(0, labels, n)]
        goal[chance(0.1, n)] = 7          # an unknown target
        b = SimpleNamespace(
            index=index, final_hold_row=5, rows=rows, fingerprint_width=fingerprint_width,
            record_slot=torch.where(chance(0.4, n), integers(0, lanes, n), torch.full((n,), lanes, device=device)),
            record_ready=chance(0.8, lanes + 1), record_frame=integers(0, 4, lanes + 1),
            ring_restorable=chance(0.8, pages, lanes + 1), ring_states=fresh_states(pages, lanes + 1, width),
            best_states=fresh_states(lanes + 1, width), best_errors=torch.rand(lanes + 1, ERRORS, device=device,
                                                                               generator=g),
            best_score=best_score, best_h=integers(0, rows, lanes + 1), best_milestone=chance(0.3, lanes + 1),
            h=integers(0, rows, n), band=integers(1, rows + 1, n), step_fresh_paid=integers(0, 3, n),
            step_failed=chance(0.1, n), ended_failed=chance(0.3, n), lifted_off=chance(0.15, n),
            lifted=chance(0.1, n), goal=goal, fault=chance(0.1, n),
            yields=integers(0, 5, labels, 2, 5), outcomes=integers(0, 5, labels, 2, 8),
            audit=integers(0, 5, rows, 3).double(), yield_width=5, outcome_width=8)
        b.ended_target = torch.where(chance(0.85, n), goal, goal + 1)
        b.step_h_delta = torch.minimum(integers(0, 4, n), b.h)
        ids = torch.randperm(n, device=device, generator=g)[: 20 + trial]
        k = len(ids)
        ring = integers(0, pages, k)
        terminal_errors = torch.rand(k, ERRORS, device=device, generator=g)
        terminal_errors[chance(0.05, k), 3] = float("nan")
        terminal_score = torch.rand(k, device=device, generator=g)
        admissible = chance(0.85, k)
        retained = chance(0.5, k)
        expected_books = {name: getattr(b, name).clone() for name in ("yields", "outcomes", "audit")}
        reference_books = SimpleNamespace(**{**vars(b), **{name: value.clone() for name, value in expected_books.items()}})
        expected = _reference_finish(reference_books, ids, ring, terminal_errors, terminal_score, admissible,
                                     lambda states: retained)
        out = dict(slots=torch.empty(k, dtype=torch.long, device=device),
                   active=torch.empty(k, dtype=torch.bool, device=device))
        launch[FINISH_PRE](k, (ids, b.record_slot, b.record_ready, b.h, b.lifted_off, b.lifted, b.final_hold_row,
                               out["slots"], out["active"]))
        frame = dict(terminal=torch.empty(k, dtype=torch.bool, device=device),
                     valid=torch.empty(k, dtype=torch.bool, device=device),
                     errors=torch.empty(k, ERRORS, device=device), score=torch.empty(k, device=device),
                     donor_h=torch.empty(k, dtype=torch.long, device=device),
                     milestone=torch.empty(k, dtype=torch.bool, device=device),
                     failed=torch.empty(k, dtype=torch.bool, device=device),
                     target=torch.empty(k, dtype=torch.long, device=device),
                     fingerprint=torch.empty(k, 2, dtype=torch.long, device=device))
        launch[FINISH_FRAME](k, (
            ids, out["slots"], ring, terminal_errors, terminal_score, admissible, b.record_ready, b.record_frame,
            b.ring_restorable, b.ring_states, b.best_states, b.best_errors, b.best_score, b.best_h, b.best_milestone,
            b.h, b.band, b.step_fresh_paid, b.step_h_delta, b.step_failed, b.ended_target, b.ended_failed, b.lifted_off, b.lifted,
            b.goal, b.fault, index._sorted_labels, index._sorted_slots, b.final_hold_row, rows, b.yields.view(-1),
            b.outcomes.view(-1), b.audit, 2, 5, 8, 1, 2, 7, 4, fingerprint_width, inverse, mix, *frame.values()))
        states = torch.empty(k, width, device=device)
        launch[FINISH_STATES]((k, width), (frame["terminal"], ring, out["slots"], b.ring_states, width, no_memory, b.goal, -1, 0,
                                           b.best_states, states))
        launch[COUNT_UNRETAINED](k, (frame["target"], frame["failed"], retained, index._sorted_labels,
                                     index._sorted_slots, b.outcomes.view(-1), 2, 8, 5))
        produced = {**out, **frame, "states": states}
        for name, value in expected.items():
            assert torch.equal(_bits(produced[name]), _bits(value)), (trial, name)
        for name in ("yields", "outcomes", "audit"):
            assert torch.equal(getattr(b, name), getattr(reference_books, name)), (trial, name)
        slot_known = index.slots(expected["target"]) >= 0
        checked["terminal"] += int(expected["terminal"].sum())
        checked["fallback"] += int((expected["valid"] & ~expected["terminal"]).sum())
        checked["unknown"] += int((~slot_known).sum())
        checked["faulted"] += int((b.fault[ids] & slot_known).sum())
        checked["failed"] += int(expected["failed"].sum())
        checked["carried"] += int((b.lifted_off[ids] & (b.step_fresh_paid[ids] > 0)).sum())
        checked["unretained"] += int((expected["failed"] & ~retained).sum())
    assert all(value >= 5 for value in checked.values()), checked

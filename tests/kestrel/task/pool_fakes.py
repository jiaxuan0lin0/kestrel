"""Stand-ins for the continuation pool's tests without the simulator: a stored-state codec with the columns the pool's
restore, recording and stored-possession audit read, its task state (the ladder of a plan-C layout, the lift latches, the
palm metric) and a pool built around them (``bare``)."""
import math
from collections import defaultdict
from types import SimpleNamespace

import torch

from manipulation.tasks.kestrel.task.course import ladder
from manipulation.tasks.kestrel.task.pool.core import ContinuationPoolConfig
from manipulation.tasks.kestrel.task.pool.runtime import (
    SOURCES, ContinuationPool, TensorRows)
from manipulation.tasks.kestrel.task.pool.sampling import (
    ContinuationStates, EpisodeGroups)
from manipulation.tasks.kestrel.task.pool.state_codec import (
    ERROR_COLUMNS, OBJECT_SLOT_KEY)
from manipulation.tasks.kestrel.task.course.tolerances import CourseToleranceBounds

# The task state's final bounds (task_state.course_tolerance_bounds of its configuration: the palm's 2 cm / 10 deg, the
# pads' 2 cm / 25 deg) and the two arms' layouts.
BOUNDS = CourseToleranceBounds(final_position_m=0.02, final_rotation_rad=math.radians(10.0))
LAYOUTS = {name: ladder.ladder_layout(name, BOUNDS) for name in ladder.LADDER_LAYOUT_NAMES}
ERRORS = len(ERROR_COLUMNS)


def paired_frames(states, memory, memory_width):
    """ContinuationStateCodec.capture's frames of the physical rows ``states``: with ``memory`` (BurnIn.frame_source)
    the paired codec's window start memory and window length columns after them, evaluated as BurnIn.frame_memory
    does (the state_gather MEMORY / WINDOW columns)."""
    if memory is None:
        return states
    slots, snapshots, slot, step, episode_start, frame = memory
    start = episode_start[slots]
    if slot < 0:
        window = torch.zeros(len(states), memory_width)
    else:
        window = torch.where((start >= step)[:, None], 0.0, snapshots[slot, slots])
        start = start.clamp_min(step)
    return torch.cat((states, window, (frame - start).float()[:, None]), -1)


class FakeTracker:
    """The task state the pool reads: the ladder of ``layout`` (a LadderState: its step fields, the snapshot, the start),
    the episodes' targets, the lift latches, the palm metric (``cfg.palm_points``), the live frames the recording
    captures (``live_states`` / ``live_errors`` / ``restorable`` / ``held``), a ladder start that records its calls (the
    pool's restore: h = h0 = donor_h) and the best-so-far ledger's install the restore calls after it."""

    def __init__(self, n, width, layout='T', palm_points='wrist'):
        self.ladder = ladder.LadderState(n, "cpu", 12, LAYOUTS[layout])
        self.cfg = SimpleNamespace(palm_points=palm_points, ladder_layout=layout)
        # The arm's support rule (best_progress.ARMS; part of the pool's identity).
        self.support_rule = True
        self.episode_goal_index = torch.zeros(n, dtype=torch.long)
        self.lift = SimpleNamespace(lifted_off=torch.zeros(n, dtype=torch.bool), lifted=torch.zeros(n, dtype=torch.bool))
        # The best-so-far ledger (best_progress.py): its install records the restored rows and their support.
        self.best_progress = SimpleNamespace(install=lambda env_ids, supported=None: self.calls.append(
            ('best_progress', env_ids.tolist(), None if supported is None else supported.tolist())))
        self.live_states = torch.zeros(n, width)
        self.live_errors = torch.zeros(n, ERRORS)
        self.restorable = torch.ones(n, dtype=torch.bool)
        self.held = torch.ones(n, dtype=torch.bool)
        self.starts = []
        self.calls = []

    def refresh_target_cache(self, env_ids=None):
        self.calls.append('refresh')

    def refresh_seated(self, env_ids):
        self.calls.append(('seated', env_ids.tolist()))

    def start_ladder(self, env_ids, source, donor_h=None):
        self.calls.append('start')
        self.starts.append((env_ids.clone(), source, None if donor_h is None else donor_h.clone()))
        h0 = torch.zeros(len(env_ids), dtype=torch.long) if donor_h is None else donor_h
        # The fake's native start begins at row 0.
        self.ladder.start(env_ids, h0, source)


class PoolCodec:
    """The stored-state columns the pool reads: the physical S2 column for the stored possession, the object slot the
    restore checks (codec v37; 0, the bare runtime's catalog), and a free column (the hand-error block) the tests write
    values into."""
    names = ('tracker.target_hand_abs_error_rad', 'tracker.current_possession', OBJECT_SLOT_KEY)
    widths = (22, 1, 1)

    def __init__(self, n=16, layout='T', palm_points='wrist'):
        self.columns, start = {}, 0
        for name, width in zip(self.names, self.widths):
            self.columns[name] = slice(start, start + width)
            start += width
        self.width = start
        self.restored = []
        self.tracker = FakeTracker(n, self.width, layout, palm_points)

    def state(self, *, possession, value=0.0):
        row = torch.zeros(self.width)
        row[self.columns['tracker.current_possession']] = float(possession)
        row[self.columns['tracker.target_hand_abs_error_rad']] = float(value)
        return row[None]

    def rows(self, possession, values=None):
        values = [0.0] * len(possession) if values is None else values
        return torch.cat([self.state(possession=p, value=v) for p, v in zip(possession, values)])

    def stored_possession(self, states, targets, level):
        assert targets.dtype == torch.long and targets.shape == (len(states),)
        possession = states[:, self.columns['tracker.current_possession']].flatten() > .5
        level = torch.as_tensor(level)
        return possession.reshape((-1,) + (1,) * (level.ndim - 1)).expand_as(level)

    # -- the restore ---------------------------------------------------------------------------------------------------
    def restore(self, ids, states, *window):
        self.restored.append((ids.clone(), states.clone()))

    def restore_lift_command(self, ids, states):
        pass

    def progress_supported(self, ids):
        return torch.ones(len(ids), dtype=torch.bool)

    # -- the recording -------------------------------------------------------------------------------------------------
    def attach_memory(self, width):
        self.memory_width = width

    def capture(self, ids, memory=None, into=None):
        """The live rows; with ``memory`` (BurnIn.frame_source) the paired codec's memory and window length columns
        after them (the state_gather MEMORY / WINDOW columns, evaluated as BurnIn.frame_memory does); with ``into``
        written into the ring at [counter[rows] % pages, rows] without the memory (ContinuationStateCodec.capture)."""
        packed = self._packed(ids, memory)
        self.captured_nonfinite = (~torch.isfinite(packed)).sum(-1).to(torch.int32)
        if into is None:
            return packed
        ring, rows, counter, pages = into
        ring[counter[rows] % pages, rows] = packed if memory is None else torch.cat((packed[:, :self.width], packed[:, -1:]), -1)
        return None

    @property
    def ring_width(self):
        return self.width

    def _packed(self, ids, memory):
        states = self.tracker.live_states[ids].clone()
        # The object slot from the catalog (every environment holds slot 0: bare), not from the live states.
        states[:, self.columns[OBJECT_SLOT_KEY]] = 0.0
        return states if memory is None else paired_frames(states, memory, self.memory_width)

    def frame_fields(self):
        """ContinuationStateCodec.frame_fields: restorable is the tracker's one flag (the other terms pass)."""
        t = self.tracker
        passing, clear = torch.ones_like(t.restorable), torch.zeros_like(t.restorable)
        return (*t.live_errors.unbind(-1), t.restorable, passing, clear, clear, clear, t.held, t.ladder.h,
                t.ladder.ended_target, t.episode_goal_index)

    def errors(self, ids):
        return self.tracker.live_errors[ids].clone()

    def restorable(self, ids):
        return self.tracker.restorable[ids]

    def supported(self, ids):
        return self.tracker.restorable[ids] & self.tracker.held[ids]

    # -- persistence ---------------------------------------------------------------------------------------------------
    def state_dict(self):
        return dict(version=6, width=self.width)

    def validate_state_dict(self, state):
        if state != self.state_dict():
            raise ValueError('codec differs')

    # A test sets it to make a captured state inexact (the real codec's device flag).
    inexact = False

    def capture_failed(self):
        return torch.tensor(self.inexact)

    def check_exact_capture(self):
        if self.inexact:
            raise ValueError('an injected inexact capture')


# The rank-local layout of a one-process run (KestrelRunner.rank_layout) for the fake runners that build the stage
# contract.
ONE_RANK_LAYOUT = dict(world_size=1, local_target_counts=[1], max_local_targets=1)


def bare(target_ids, codec, *, n=16, capacity=64, rank=0, world_size=1, window_shape=None, recording=None,
         shared=False):
    """A ContinuationPool without the simulator: the merge, the restore, the recording, the update metrics and the
    persistence on the given targets and codec (its tracker's layout and palm metric) - rank-local: the rank's own
    targets. ``window_shape``: the rows' burn-in windows (a recurrent policy's pool). ``recording``: the recording lanes
    (default: none). ``shared``: every rank records every target (object_placement "replicated")."""
    runtime = object.__new__(ContinuationPool)
    runtime.cfg = ContinuationPoolConfig()
    runtime.shared_targets, runtime._shared_table = shared, None
    runtime.min_rows = runtime.cfg.rank_floor(world_size if shared else 1)
    runtime.target_ids = tuple(sorted(int(t) for t in target_ids))
    runtime.device, runtime.rank, runtime.world_size, runtime.updates, runtime.serial = (
        torch.device('cpu'), rank, world_size, 0, 0)
    runtime.state_codec = codec
    runtime._set_layout(codec.tracker)
    # Every environment holds the catalog slot 0 (the fake codec's rows: object slot 0).
    runtime._catalog = SimpleNamespace(global_env_object_index=torch.zeros(n, dtype=torch.long))
    # The step's terminations: the solver fault only (core/newton/solver_health.fault_mask; set its lanes to fault).
    faults = torch.zeros(n, dtype=torch.bool)
    terminations = SimpleNamespace(active_terms=["solver_fault"], dones=faults, get_term=lambda name: faults)
    runtime.env = SimpleNamespace(scene=SimpleNamespace(write_data_to_sim=lambda: None),
                                  sim=SimpleNamespace(forward=lambda: None), num_envs=n, termination_manager=terminations)
    runtime.pool = ContinuationStates(capacity, runtime.target_ids, state_width=codec.width,
                                      arena_rows=capacity * len(runtime.target_ids), window_shape=window_shape)
    runtime._target_index = runtime.pool.index
    size = len(runtime._target_index)
    runtime.endpoint_hold_steps = 15
    runtime.kind = torch.zeros(n, dtype=torch.long)
    runtime.restore_row = torch.full((n,), -1, dtype=torch.long)
    runtime.source_steps, runtime.source_outcomes = torch.zeros(2), torch.zeros(2, 2)
    runtime._restore_audit = torch.zeros(runtime.rows, 2, dtype=torch.float64)
    runtime._candidate_audit = torch.zeros(runtime.rows, 3, dtype=torch.float64)
    runtime._evicted = torch.zeros(1, dtype=torch.float64)
    runtime._restore_requests = torch.zeros(2, dtype=torch.float64)
    runtime._yield_local = torch.zeros(size, len(SOURCES), len(ContinuationPool.YIELDS), dtype=torch.long)
    runtime._yield_step, runtime._yield_total = torch.zeros_like(runtime._yield_local), torch.zeros_like(runtime._yield_local)
    runtime._outcome_local = torch.zeros(size, len(SOURCES), len(ContinuationPool.OUTCOMES), dtype=torch.long)
    runtime._outcome_step = torch.zeros_like(runtime._outcome_local)
    runtime.timings = defaultdict(float)
    runtime.episode_groups = EpisodeGroups(runtime.target_ids, runtime.rows)
    runtime.max_local_targets, runtime._metric_part, runtime._groups_rows = size, None, None
    fields = dict(
        states=((codec.width,), torch.float32), errors=((ERRORS,), torch.float32), target=((), torch.int64),
        uid=((), torch.int64), fingerprint=((2,), torch.int64), recorded=((), torch.int64), score=((), torch.float32),
        donor_h=((), torch.int64), milestone=((), torch.bool), source=((), torch.int64), failed=((), torch.bool))
    if window_shape is not None:
        fields['window'] = (tuple(window_shape), torch.float32)
    runtime.candidates = TensorRows(256, fields, 'cpu', grown=('window',))
    lanes = torch.zeros(0, dtype=torch.long) if recording is None else torch.as_tensor(recording, dtype=torch.long)
    runtime.record_ids = lanes
    rows = len(lanes)
    runtime.record_slot = torch.full((n,), rows, dtype=torch.long)
    runtime.record_slot[lanes] = torch.arange(rows)
    ring = runtime.endpoint_hold_steps + 1
    runtime.ring_states = torch.zeros(ring, rows + 1, codec.ring_width)
    runtime.ring_errors = torch.zeros(ring, rows + 1, ERRORS)
    runtime.ring_restorable = torch.zeros(ring, rows + 1, dtype=torch.bool)
    runtime.ring_h = torch.zeros(ring, rows + 1, dtype=torch.int64)
    runtime.record_ready = torch.zeros(rows + 1, dtype=torch.bool)
    runtime.record_frame = torch.zeros(rows + 1, dtype=torch.long)
    runtime.record_run = torch.zeros(rows + 1, dtype=torch.long)
    runtime.best_states = torch.zeros(rows + 1, codec.width)
    runtime.best_errors = torch.zeros(rows + 1, ERRORS)
    runtime.best_score = torch.full((rows + 1,), torch.inf)
    runtime._score_weights = torch.tensor(ContinuationPool.SCORE_WEIGHTS)
    runtime.best_milestone = torch.zeros(rows + 1, dtype=torch.bool)
    runtime.best_h = torch.zeros(rows + 1, dtype=torch.long)
    runtime.burn_in = None
    runtime._bind_record_kernel()
    runtime._fingerprint_columns = torch.arange(codec.width)
    return runtime


def batch(states, errors, targets, *, uid_start=1, recorded=0, donor_h=None, milestone=None):
    n = len(targets)
    uid = torch.arange(uid_start, uid_start + n, dtype=torch.long)
    donor = torch.zeros(n, dtype=torch.long) if donor_h is None else torch.as_tensor(donor_h, dtype=torch.long)
    milestone = torch.zeros(n, dtype=torch.bool) if milestone is None else torch.as_tensor(milestone, dtype=torch.bool)
    return dict(states=states, errors=errors, target=torch.as_tensor(targets, dtype=torch.long), uid=uid,
                fingerprint=torch.stack((uid, uid), 1), recorded=torch.full((n,), recorded, dtype=torch.long),
                score=torch.zeros(n), donor_h=donor, milestone=milestone, source=torch.zeros(n, dtype=torch.long),
                failed=torch.zeros(n, dtype=torch.bool))

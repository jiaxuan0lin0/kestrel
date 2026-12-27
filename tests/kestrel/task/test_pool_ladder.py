"""The continuation pool under the plan-C row ladder (PLAN_C_v2.md 4.5, appendix R2 (3) / (8); plan B A6 / A14 for the
recording paths): a row's band is its donor_h + 1; the recording lanes' candidate is the last frame whose boundary PAID
a row (a later one replaces it, nothing else does; the best supported frame only without one; a payment on the ending
step is the terminal frame), each with THAT frame's donor_h; a restore continues the donor (h = h0 = donor_h, nothing
paid; a final-hold donor at P), then installs the best-so-far ledger's bests; the fallback score reads the arm's
palm metric; the persistence names the layout. No simulator."""
from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.task.course import ladder
from manipulation.tasks.kestrel.task.pool.runtime import ContinuationPool
from manipulation.tasks.kestrel.task.pool.sampling import ContinuationStates
from tests.kestrel.task.pool_fakes import ERRORS, LAYOUTS, PoolCodec, bare, batch

TARGETS = (111, 112, 113)


def test_a_rows_band_is_its_donor_h_plus_one_and_no_stored_state_is_reevaluated():
    codec = PoolCodec()
    runtime = bare(TARGETS, codec)
    # The codec offers no stored-state errors: the merge reads only the row fields.
    assert not hasattr(codec, 'stored_node_errors')
    runtime._merge_pool(batch(codec.rows([True] * 4), torch.zeros(4, ERRORS), [111, 111, 112, 113],
                              donor_h=[3, 11, 0, 9], milestone=[True, True, False, True]))
    assert len(runtime.pool) == 4 and runtime.pool.donor_h.tolist() == [3, 11, 0, 9]
    assert not hasattr(runtime.pool, 'band')
    table = ContinuationPool.after_update(runtime)['continuation_pool_targets']
    heads = list(zip(table.heads, table.tails))
    mean = table.values[:, heads.index(('continuation_pool_pool', 'mean_band'))].tolist()
    best = table.values[:, heads.index(('continuation_pool_pool', 'best_band'))].tolist()
    assert mean == [8.0, 1.0, 10.0] and best == [12.0, 1.0, 10.0]


def _recording(n=4, layout='T', palm_points='wrist'):
    codec = PoolCodec(n, layout, palm_points)
    runtime = bare(TARGETS, codec, n=n, recording=torch.arange(n))
    runtime.alg = SimpleNamespace(storage=SimpleNamespace(step=1), transition=None)
    tracker = codec.tracker
    tracker.episode_goal_index[:] = 111
    tracker.ladder.ended_target[:] = 111
    runtime.record_ready[:n] = True
    return runtime, codec, tracker


def _frame(runtime, tracker, value, *, paid=(), failed=(), h=3):
    """One act's pre-step frame: every lane's live state ``value`` + its lane index; at the boundary before it the lanes
    ``paid`` paid a row, ``failed`` had a failure; every lane's h is ``h`` (an int or one per lane)."""
    n = len(tracker.episode_goal_index)
    tracker.live_states[:] = value + torch.arange(n, dtype=torch.float32)[:, None]
    tracker.live_errors[:] = value
    state = tracker.ladder
    state.step_delta_paid.zero_()
    state.step_fresh_paid.zero_()
    state.step_failed.zero_()
    state.h.copy_(torch.as_tensor(h, dtype=torch.long).expand(n))
    for lane in paid:
        state.step_delta_paid[lane] = 1
        state.step_fresh_paid[lane] = 1
    for lane in failed:
        state.step_failed[lane] = True
    runtime.record_step()


def test_no_frame_is_recorded_at_or_after_b10s_confirmation_or_after_a_lift_off():
    """Codex review 3 #2 with the 12-02 lift (no C: the lift starts at B10's confirmation): a frame at or beyond the
    final-hold row (lane 1 in the lift, lane 2 back at row 11 after a put-back: h stays at least the final-hold row) is
    no donor, nor one after the first lift-off (lane 3) - so a restore never starts in the lift (start_lift's rise is
    not a codec column)."""
    runtime, codec, tracker = _recording(4)
    final = runtime.final_hold_row
    assert final == tracker.ladder.layout.final_hold_row
    tracker.ladder.h.copy_(torch.tensor([final - 1, final, final + 1, 0]))
    tracker.lift.lifted_off.copy_(torch.tensor([False, False, False, True]))
    assert runtime._frame_allowed(torch.arange(4)).tolist() == [True, False, False, False]


def test_the_candidate_is_the_last_paid_frame_with_its_own_donor_h():
    runtime, codec, tracker = _recording()
    _frame(runtime, tracker, 1.0)
    # Lanes 0 and 1 pay a row (frame 2's state, h 3).
    _frame(runtime, tracker, 2.0, paid=(0, 1), h=3)
    _frame(runtime, tracker, 3.0, h=3)
    # Lane 0 pays a later one (frame 4, h 5); lane 1's later one is disqualified (lifted off: no stored state is
    # airborne), lane 2's is a failure step's, lane 3 pays none.
    tracker.lift.lifted_off[1] = True
    _frame(runtime, tracker, 4.0, paid=(0, 1), failed=(2,), h=5)
    tracker.lift.lifted_off[1] = False
    for value in range(5, 22):
        _frame(runtime, tracker, float(value), h=5)
    # The episodes go on to h 9 before they end: a candidate keeps its own frame's donor_h (appendix R2 (3)).
    tracker.ladder.h.fill_(9)
    tracker.ladder.step_delta_paid.zero_()
    tracker.ladder.step_fresh_paid.zero_()
    tracker.ladder.ended_failed.zero_()
    runtime._finish_recordings(torch.arange(4))
    staged = runtime.candidates.select(runtime.candidates.rows())
    # In lane order. Lane 0: its later paid frame (value 4 + lane 0); lane 1: its first one (2 + 1), the later
    # disqualified one replaces nothing; lanes 2 and 3 paid none: their best supported frame (decided 15 frames later,
    # the lowest score: the first decided frame, value 2 + lane) with its capture's h.
    assert staged['states'][:, 0].tolist() == [4.0, 3.0, 4.0, 5.0]
    assert staged['donor_h'].tolist() == [5, 3, 3, 3]
    assert staged['milestone'].tolist() == [True, True, False, False]
    # The audit at the donor row (donor_h + 1): rows k 6 / 4 (index 5 / 3; layout T's A5 / A3); lane 1's later paid
    # frame, lifted off, is the one the carry excluded (at its current row h + 1 = 6).
    audit = runtime._candidate_audit
    assert audit[5].tolist() == [1.0, 0.0, 1.0] and audit[3].tolist() == [1.0, 2.0, 0.0]
    assert audit.sum().item() == 5.0
    milestone = runtime._yield_local[runtime._target_index.slot_of[111], 0, ContinuationPool.YIELDS.index(
        'milestone_candidates')]
    assert int(milestone) == 3                                      # the three qualified paid frames recorded
    metrics = ContinuationPool.after_update(runtime)
    assert metrics[f'continuation_pool_candidates/row_{runtime.row_labels[5]}/milestone'] == 1.0
    assert metrics[f'continuation_pool_candidates/row_{runtime.row_labels[3]}/fallback'] == 2.0


def test_a_paid_frame_with_nan_pad_errors_replaces_no_valid_candidate():
    """Codex round 3 item 2: row 0 and the palm rows 1 .. 8 pass with NaN pad errors; such a paid frame is no admissible
    candidate (one finiteness test of the state, the five errors and the score for every candidate kind), so it must not
    replace an earlier valid one (donor_h 2) only to be dropped at the merge."""
    runtime, codec, tracker = _recording(2)
    _frame(runtime, tracker, 1.0)
    _frame(runtime, tracker, 2.0, paid=(0, 1), h=2)
    _frame(runtime, tracker, 3.0, h=2)
    original = codec.frame_fields

    def nan_pads():                                             # the pads' way not finite on this frame
        fields = list(original())
        fields[2] = torch.full_like(fields[2], float('nan'))
        return tuple(fields)

    codec.frame_fields = nan_pads
    _frame(runtime, tracker, 4.0, paid=(0, 1), h=3)
    codec.frame_fields = original
    for value in range(5, 22):
        _frame(runtime, tracker, float(value), h=3)
    tracker.ladder.step_delta_paid.zero_()
    tracker.ladder.step_fresh_paid.zero_()
    tracker.ladder.ended_failed.zero_()
    runtime._finish_recordings(torch.arange(2))
    staged = runtime.candidates.select(runtime.candidates.rows())
    assert staged['donor_h'].tolist() == [2, 2] and staged['milestone'].tolist() == [True, True]
    assert torch.isfinite(staged['errors']).all()
    runtime._merge_pool(staged)
    assert len(runtime.pool) == 2


def test_a_payment_on_the_ending_step_is_the_terminal_frame():
    runtime, codec, tracker = _recording(2)
    for value in range(1, 4):
        _frame(runtime, tracker, float(value))
    # The ending boundary paid a row at lane 1 (h 11: B9 confirmed, the last row a donor stands at - from B10's
    # confirmation on the lift has started, 12-02): its own (post-act) frame is the candidate, at that boundary's h.
    final = LAYOUTS['T'].final_hold_row
    tracker.live_states[:] = 9.0 + torch.arange(2, dtype=torch.float32)[:, None]
    tracker.ladder.step_delta_paid.copy_(torch.tensor([0, 1]))
    tracker.ladder.step_fresh_paid.copy_(torch.tensor([0, 1]))
    tracker.ladder.h.fill_(final - 1)
    tracker.ladder.ended_failed.zero_()
    runtime._finish_recordings(torch.arange(2))
    staged = runtime.candidates.select(runtime.candidates.rows())
    assert staged['states'][:, 0].tolist() == [10.0] and staged['donor_h'].tolist() == [final - 1]
    assert staged['milestone'].tolist() == [True]
    # A payment on the ending step whose episode had lifted off is no candidate: the carry's audit counts it.
    runtime, codec, tracker = _recording(2)
    for value in range(1, 4):
        _frame(runtime, tracker, float(value))
    tracker.ladder.step_delta_paid.copy_(torch.tensor([0, 2]))
    tracker.ladder.step_fresh_paid.copy_(torch.tensor([0, 1]))
    tracker.ladder.h.fill_(5)
    tracker.ladder.ended_failed.zero_()
    tracker.lift.lifted_off[1] = True
    runtime._finish_recordings(torch.arange(2))
    assert len(runtime.candidates) == 0 and runtime._candidate_audit[5].tolist() == [0.0, 0.0, 1.0]


def test_a_failed_donor_is_counted_apart_from_an_unsafe_frame():
    runtime, codec, tracker = _recording(2)
    for value in range(1, 4):
        _frame(runtime, tracker, float(value), paid=(0, 1) if value == 2 else ())
    tracker.ladder.step_delta_paid.zero_()
    tracker.ladder.step_fresh_paid.zero_()
    tracker.ladder.ended_failed.copy_(torch.tensor([True, False]))
    runtime._finish_recordings(torch.arange(2))
    staged = runtime.candidates.select(runtime.candidates.rows())
    assert sorted(staged['failed'].tolist()) == [False, True]
    slot = runtime._target_index.slot_of[111]
    assert int(runtime._outcome_local[slot, 0, ContinuationPool.OUTCOMES.index('failure_candidates')]) == 1


def test_a_solver_faulted_donor_leaves_no_candidate_and_is_counted():
    """An episode the solver fault ended (core/newton/solver_health.py) stages none of its frames - paid or best
    supported, they may already diverge - and counts them as faulted_candidates; the other lane's candidate stays."""
    runtime, codec, tracker = _recording(2)
    for value in range(1, 4):
        _frame(runtime, tracker, float(value), paid=(0, 1) if value == 2 else ())
    tracker.ladder.step_delta_paid.zero_()
    tracker.ladder.step_fresh_paid.zero_()
    tracker.ladder.ended_failed.zero_()
    runtime.env.termination_manager.dones[1] = True    # lane 1: ended by the solver fault
    runtime._finish_recordings(torch.arange(2))
    staged = runtime.candidates.select(runtime.candidates.rows())
    assert len(runtime.candidates) == 1 and staged['states'][:, 0].tolist() == [2.0]
    outcomes = runtime._outcome_local.sum(dim=(0, 1))
    assert int(outcomes[ContinuationPool.OUTCOMES.index('faulted_candidates')]) == 1


def test_the_fallback_score_reads_the_arms_palm_metric():
    """Appendix R2 (8): the best supported frame is the lowest score of the wrist palm position (wrist arm) or of m6
    (six-point arm), with the rotation and the pads alike. Two frames: the first better at the wrist, the second at m6."""
    picked = {}
    for palm_points in ('wrist', 'six'):
        runtime, codec, tracker = _recording(1, palm_points=palm_points)
        hold = runtime.endpoint_hold_steps
        for frame in range(hold + 4):
            tracker.live_states[:] = float(frame)
            tracker.live_errors[:] = torch.tensor([0.5, 0.1, 0.1, 0.1, 0.5])
            if frame == 1:
                tracker.live_errors[:] = torch.tensor([0.01, 0.1, 0.1, 0.1, 0.30])
            if frame == 2:
                tracker.live_errors[:] = torch.tensor([0.05, 0.1, 0.1, 0.1, 0.06])
            tracker.ladder.step_delta_paid.zero_()
            tracker.ladder.step_fresh_paid.zero_()
            runtime.record_step()
        assert not runtime.best_milestone[0]
        picked[palm_points] = runtime.best_states[0, 0].item()
    assert picked == {'wrist': 1.0, 'six': 2.0}


def test_a_fallback_frames_donor_h_is_its_capture_h():
    """A15 (4), appendix R2 (3): the best supported frame is adopted endpoint_hold_steps frames after its capture; its
    donor_h is the h at its capture (the ring keeps it), not at the adoption nor at the episode's end."""
    runtime, _, tracker = _recording()
    hold = runtime.endpoint_hold_steps
    for frame in range(hold + 5):
        # Ever smaller errors (each decided frame is better than the last), h climbing every 5 frames.
        _frame(runtime, tracker, float(100 - frame), h=frame // 5)
    decided = hold + 4 - hold                                 # the last adoption: frame hold + 4 decides frame 4
    assert not runtime.best_milestone[:4].any()
    assert runtime.best_h[:4].tolist() == [decided // 5] * 4
    assert tracker.ladder.h[0].item() == (hold + 4) // 5 != decided // 5


def test_a_restore_continues_its_donor_and_installs_the_best_so_far_ledger_after_its_ladder_start():
    codec = PoolCodec(4)
    runtime = bare(TARGETS, codec, n=4)
    tracker = codec.tracker
    final_hold = LAYOUTS['T'].final_hold_row
    runtime._merge_pool(batch(codec.rows([True, True]), torch.zeros(2, ERRORS), [112, 113], donor_h=[final_hold, 4],
                              milestone=[True, False]))
    ids = torch.tensor([1, 3])
    tracker.episode_goal_index[ids] = torch.tensor([112, 113])
    runtime.restore_row[ids] = torch.tensor([0, 1])
    ContinuationPool._apply_restores(runtime, ids)
    ((started, source, donor_h),) = tracker.starts
    assert started.tolist() == [1, 3] and source == ladder.START_SOURCE_POOL and donor_h.tolist() == [final_hold, 4]
    # The ladder start first, the refresh, then the best-so-far ledger's install of the restored rows with the codec's
    # support (best_progress.BestProgress.install: H from the snapshot's preceding complete window, unpaid).
    assert tracker.calls == ['start', 'refresh', ('seated', [1, 3]), ('best_progress', [1, 3], [True, True])]
    state = tracker.ladder
    # Every row the donor passed stays passed (h = h0 = donor_h), nothing is paid; the final-hold donor (a pool of an
    # older recording: no new one is a donor there since 12-02) climbs row 11, the other row k 5 (layout T's A4).
    assert state.h0[ids].tolist() == [final_hold, 4]
    assert state.band[ids].tolist() == [LAYOUTS['T'].lift_row, 5]
    assert (state.paid_mask[ids] == 0).all() and (state.c[ids] == 0).all()
    assert state.confirmed_mask[ids].tolist() == [(1 << final_hold) - 1, (1 << 4) - 1]
    assert runtime.restore_row[ids].tolist() == [-1, -1]
    # The audit per restore row (donor_h + 1).
    assert runtime._restore_audit[final_hold].tolist() == [1.0, 1.0] and runtime._restore_audit[4].tolist() == [1.0, 0.0]
    metrics = ContinuationPool.after_update(runtime)
    assert metrics['continuation_pool_restore/row_23_11/restores'] == 1.0
    assert metrics['continuation_pool_restore/row_23_11/milestone_share'] == 1.0
    assert metrics['continuation_pool_restore/row_05_A4/milestone_share'] == 0.0


def _qualifying(n, contact=True):
    """A control interval every hold row qualifies for (zero errors and depth, clear, the object supported, the hand
    loaded, reference S2 - unless not ``contact``: then B0 and the final hold do not - and the thumb pads at every
    tick); no lift interval, no failure."""
    no = torch.zeros(n, dtype=torch.bool)
    return ladder.LadderStepInputs(interval_max=torch.zeros(n, len(ladder.INTERVAL_COLUMNS)), interval_clear=~no, interval_loaded=~no,
                                   interval_loaded_any=~no, interval_supported=~no, interval_contact=~no if contact else no,
                                   interval_pads=~no, interval_hold=no, lift_active=no,
                                   failed=no,
                                   timeout=no, s2_qualified_seen=no, s2_full=no, possession=no)


def _bounds():
    from tests.kestrel.task.pool_fakes import BOUNDS

    return BOUNDS


def _event(state, table, target, step, contact=True):
    inputs = _qualifying(len(state.h), contact)
    event = ladder.advance_reference(state.h, state.c, state.confirmed_mask, state.paid_mask, inputs, table,
                                     state.hold_steps, state.contact_window, state.lift_streak)
    state.record(event, inputs, table, target, torch.full_like(state.h, step))


def test_acceptance_a_restore_stands_where_the_native_episode_stands():
    """Appendix R2 (3) under layout T's start scan (the user 12-02): a native start scanned at A0 (passed), every row
    but the contact rows qualifying from then on, until the first paid boundary (0.2 s: 12 intervals); that boundary
    enters the pool with the native episode's h as donor_h, and the restore stands where the native episode stands: the
    same current row and band, nothing paid by the restore, no extra rows to earn. (Which rows pay first is the ladder's
    rule, tested with the ladder; B10's confirmation starts the lift: from there no frame is a donor,
    test_no_frame_is_recorded_at_or_after_b10s_....)"""
    layout = LAYOUTS['T']
    runtime, codec, tracker = _recording(2)
    state, table = tracker.ladder, layout.table('cpu')
    state.start(torch.arange(2), torch.full((2,), layout.a0_row), ladder.START_SOURCE_NATIVE_NEAR)
    target = tracker.episode_goal_index
    step = 0
    while state.paid_count[0] == 0:
        tracker.live_states[:] = float(step)
        runtime.record_step()
        step += 1
        _event(state, table, target, step, contact=False)
    h, band = state.h[0].item(), state.band[0].item()
    assert step == 12 and layout.b0_row < h < [row.name for row in layout.rows].index('B10') + 1
    tracker.live_states[:] = 1000.0
    runtime.record_step()
    step += 1
    _event(state, table, target, step, contact=False)
    state.step_delta_paid.zero_()
    state.step_fresh_paid.zero_()
    state.ended_failed.zero_()
    runtime._finish_recordings(torch.tensor([0]))
    staged = runtime.candidates.select(runtime.candidates.rows())
    assert staged['donor_h'].tolist() == [h] and staged['milestone'].tolist() == [True]
    runtime._merge_pool(staged)
    runtime.restore_row[1] = 0
    ContinuationPool._apply_restores(runtime, torch.tensor([1]))
    assert state.h[1].item() == state.h0[1].item() == h and state.paid_count[1].item() == 0
    assert state.band[1].item() == band
    assert not bool(state.contact_window[1])


def test_the_checkpoint_round_trip_keeps_rows_and_another_version_or_arm_is_refused(tmp_path):
    from manipulation.tasks.kestrel.task.pool.core import make_uid

    codec = PoolCodec()
    runtime = bare(TARGETS, codec)
    frames = batch(codec.rows([True, False, True]), torch.rand(3, ERRORS), [111, 112, 113], donor_h=[2, 3, 4])
    # The pool's own uids (rank 0's): the resume checks them (ContinuationStates.validate_rows).
    frames['uid'] = make_uid(torch.arange(1, 4), 0)
    runtime._merge_pool(frames)
    runtime.updates = 1
    path = tmp_path / 'pool.pt'
    torch.save({'state': runtime.state_dict(), 'rows': runtime.rows_state()}, path)
    payload = torch.load(path, weights_only=True)
    assert payload['state']['ladder'] == dict(layout='T', rows=list(LAYOUTS['T'].labels()), palm_points='wrist',
                                              counting=ladder.COUNTING_POLICY, support_rule=True)
    restored = bare(TARGETS, codec)
    assert restored.validate_rows_state(payload['state'], payload['rows'])
    # Rows admitted by an arm without the support rule (arm B, 11-30) are refused by an arm with it.
    with pytest.raises(ValueError):
        restored.validate_rows_state(payload['state'], {**payload['rows'],
                                                        'ladder': {**payload['state']['ladder'], 'support_rule': False}})
    # A rows file admitted under another counting policy (e.g. v3, the hand off the table on every hold) is refused,
    # in the checkpoint and in the rows file (Codex PLAN_D code review 3, item 3).
    old = {**payload['state']['ladder'], 'counting': 'parallel_nested_segments_contact_rows_sequential_pay_at_once_'
                                                     'deepest_forecast_v3'}
    with pytest.raises(ValueError):
        restored.validate_rows_state(payload['state'], {**payload['rows'], 'ladder': old})
    with pytest.raises(ValueError):
        bare(TARGETS, codec).load_state_dict({**payload['state'], 'ladder': old}, rows=payload['rows']['pool'])
    restored._evicted.fill_(6.0)                     # Codex p2d3 L2: a pending eviction count does not survive a load
    restored.load_state_dict(payload['state'], rows=payload['rows']['pool'])
    assert float(restored._evicted) == 0.0 and restored.pool.evicted == 0
    for name in runtime.pool.FIELDS:
        assert torch.equal(restored.pool.rows_of(name), runtime.pool.rows_of(name)), name
    assert torch.equal(restored.pool.count, runtime.pool.count)
    assert ContinuationPool.VERSION == 22 and ContinuationStates.BASE_FIELDS[-2:] == ("donor_h", "milestone")
    with pytest.raises(ValueError):
        bare(TARGETS, codec).load_state_dict({**payload['state'], 'version': 18})
    # Another arm's pool - the same layout with the other palm metric - is refused, also where the row widths agree.
    for layout, palm_points in (('T', 'six'),):
        other = bare(TARGETS, PoolCodec(layout=layout, palm_points=palm_points))
        assert other.state_codec.width == codec.width
        with pytest.raises(ValueError):
            other.load_state_dict(payload['state'], rows=payload['rows']['pool'])
        with pytest.raises(ValueError):
            other.validate_rows_state(payload['state'], payload['rows'])


def test_a_recurrent_reset_restores_one_lane_and_reverts_another_to_its_own_physics_and_zero_memory():
    """The reset path through _apply_restores with the RECURRENT codec (PairedMemoryCodec): one lane restores a donor
    row while another (a donor lane earlier, without a row now) reverts in the same reset; after PPO's done-reset and
    apply_pending the native lane has its environment's startup physics and zero actor / critic memory, the restored
    lane the donor row's physics and the memory its burn-in window replays to - a new practice episode continuing the
    donor (plan C 3.3) at its donor_h."""
    from manipulation.tasks.kestrel.core.scene import physics_draws
    from manipulation.tasks.kestrel.task.pool.burn_in import BurnIn
    from manipulation.tasks.kestrel.task.pool.paired_memory import (
        PairedMemoryCodec)
    from tests.kestrel.core.test_physics_draws import Term
    from tests.kestrel.core.test_sapg_identity import CONFIG, HIDDEN, observations, sapg_models

    n = 8

    class Physical(PoolCodec):
        @property
        def layout(self):
            return [(name, [width], self.columns[name].start, self.columns[name].stop)
                    for name, width in zip(self.names, self.widths)]

        def restore(self, ids, states):
            super().restore(ids, states)
            # The frame's physics draws: columns 2 .. 4 of the codec's row (density pair, table height).
            physics_draws.restore(runtime.env, ids, states[:, 2:5])

    physical = Physical(n)
    actor, critic = sapg_models(CONFIG)
    alg = SimpleNamespace(actor=actor, critic=critic, transition=SimpleNamespace(hidden_states=None))
    codec = PairedMemoryCodec(physical, alg, n)
    obs = observations(n, torch.arange(n) % CONFIG.blocks, torch.Generator().manual_seed(2))
    burn = BurnIn((actor, critic), obs, torch.arange(n), steps=16, cadence=16, hold=15)
    codec.burn_in = burn
    runtime = bare(TARGETS, codec, n=n)
    runtime.burn_in = burn
    runtime._bind_record_kernel()
    runtime.pool = ContinuationStates(64, runtime.target_ids, state_width=codec.width, arena_rows=64 * len(TARGETS),
                                      window_shape=burn.window_shape)
    runtime._target_index = runtime.pool.index
    startup = torch.arange(2 * n, dtype=torch.float32).view(n, 2) + 10.0
    density = Term(runtime.env, "density", startup.clone())
    table = Term(runtime.env, "table_height", torch.zeros(n), per_episode=True)
    generator = torch.Generator().manual_seed(4)
    for model in (actor, critic):
        model.set_hidden_state(tuple(torch.randn(1, n, HIDDEN, generator=generator) for _ in range(2)))
    restored, native = 2, 5
    # Lane 5 held a donor's physics (an earlier restore); its reset now finds no row.
    physics_draws.restore(runtime.env, torch.tensor([native]), torch.tensor([[900.0, 901.0, 0.004]]))
    # The donor row: a frame of target 113 with its own physics, a window start memory and a 20-step window.
    row = physical.rows([True])
    row[0, 2:5] = torch.tensor([300.0, 301.0, -0.003])
    start = torch.randn(1, burn.memory_width, generator=generator)
    length = torch.tensor([20])
    window = torch.randn(1, *burn.window_shape, generator=generator)
    window[:, 20:] = 0.0
    donor = batch(torch.cat([row, start, length.float()[:, None]], -1), torch.zeros(1, ERRORS), [113], donor_h=[6])
    runtime._merge_pool({**donor, "window": window})
    ids = torch.tensor([restored, native])
    physical.tracker.episode_goal_index[restored] = 113
    runtime.restore_row[ids] = torch.tensor([0, -1])
    table.draw_fields["value"][native] = 0.007                     # the native reset's own table height
    ContinuationPool._apply_restores(runtime, ids)
    dones = torch.zeros(n, dtype=torch.bool)
    dones[ids] = True
    with torch.inference_mode():
        for model in (actor, critic):
            model.reset(dones)
        codec.apply_pending(obs)
        expected = burn.replay(torch.tensor([restored]), start, window, length, length.clone(), obs)
    assert torch.equal(density.draw_fields["value"][native], startup[native])
    assert torch.equal(table.draw_fields["value"][native], torch.tensor(0.007))
    assert torch.equal(density.draw_fields["value"][restored], torch.tensor([300.0, 301.0]))
    assert torch.equal(table.draw_fields["value"][restored], torch.tensor(-0.003))
    for model, state in zip((actor, critic), expected):
        for value, replayed in zip(model.get_hidden_state(), state):
            assert not bool(value[:, native].any())
            assert torch.equal(value[:, restored], replayed[:, 0]) and bool(replayed.any())
    assert physics_draws.donors(runtime.env)[ids].tolist() == [True, False]
    # Only the restored lane started a pool ladder, at its donor_h (row 7 current).
    assert physical.tracker.ladder.h[restored].item() == 6 and physical.tracker.ladder.band[restored].item() == 7
    assert physical.tracker.starts[0][0].tolist() == [restored]


def test_a_pool_milestone_is_a_paid_boundary_not_an_unpaid_pass():
    """Codex round 5: the continuation pool's milestone frame is a boundary that PAID a table row (step_fresh_paid > 0;
    since 12-07 the step payment also pays hold steps) -
    not one that only passed rows unpaid (A0 held from the start with the B rows it anchored, the anchors)."""
    from types import SimpleNamespace

    from manipulation.tasks.kestrel.task.pool.runtime import ContinuationPool

    ladder_state = SimpleNamespace(step_delta_paid=torch.tensor([6, 6, 1, 0]),
                                   step_fresh_paid=torch.tensor([0, 1, 1, 0]),
                                   h=torch.tensor([6, 6, 22, 3]), step_failed=torch.tensor([False, False, False, False]))
    fake = SimpleNamespace(state_codec=SimpleNamespace(tracker=SimpleNamespace(ladder=ladder_state)), final_hold_row=22)
    assert ContinuationPool._milestone(fake, torch.arange(4)).tolist() == [False, True, True, False]


def test_the_staging_appends_masked_at_a_device_cursor_and_merges_exactly_past_its_bound():
    """Codex p2d2 #5: a reset stages its valid candidates at the staging's device cursor without a host read while
    the host bound (the batch sizes since the last clear) stays within the capacity; past it the exact merge keeps the
    staged rows and the new valid ones, and beyond the capacity the lowest uid hashes, counting the excess."""
    from manipulation.tasks.kestrel.task.pool.core import lexsort, uniform_keys
    from manipulation.tasks.kestrel.task.pool.runtime import TensorRows

    def rows(count, first):
        return dict(uid=torch.arange(first, first + count), value=torch.arange(first, first + count).float()[:, None]
                    .expand(count, 3).contiguous())

    fields = dict(uid=((), torch.int64), value=((3,), torch.float32))
    staging = TensorRows(6, fields, 'cpu', grown=('value',))
    staging.append_masked(rows(4, 10), torch.tensor([True, False, True, False]))
    staging.append_masked(rows(2, 20), torch.tensor([False, True]))
    assert staging.bound == 6 and len(staging) == 3
    staged = staging.select(staging.rows())
    assert staged['uid'].tolist() == [10, 12, 21] and staged['value'][:, 0].tolist() == [10.0, 12.0, 21.0]
    with pytest.raises(RuntimeError, match='overflow'):
        staging.append_masked(rows(1, 30), torch.tensor([True]))
    # The runtime's exact path: the bound past the capacity, the staged rows kept, then the lowest uid hashes.
    runtime = SimpleNamespace(candidates=staging, _yield_local=torch.zeros(3, 2, len(ContinuationPool.YIELDS),
                                                                           dtype=torch.long),
                              _target_index=SimpleNamespace(slots=lambda t: t.clamp_max(2)), YIELDS=ContinuationPool.YIELDS)
    runtime._count_yield = lambda *a: ContinuationPool._count_yield(runtime, *a)
    new = dict(rows(2, 40), target=torch.zeros(2, dtype=torch.long), source=torch.zeros(2, dtype=torch.long))
    staging.data.update(target=torch.zeros(7, dtype=torch.long), source=torch.zeros(7, dtype=torch.long))
    ContinuationPool._stage(runtime, new)
    assert staging.bound == len(staging) == 5
    assert sorted(staging.select(staging.rows())['uid'].tolist()) == [10, 12, 21, 40, 41]
    more = dict(rows(3, 50), target=torch.zeros(3, dtype=torch.long), source=torch.zeros(3, dtype=torch.long))
    ContinuationPool._stage(runtime, more)
    union = torch.tensor([10, 12, 21, 40, 41, 50, 51, 52])
    kept = set(union[lexsort(uniform_keys(union))[:6]].tolist())
    assert len(staging) == 6 and int(runtime._yield_local.sum()) == 2
    assert set(staging.select(staging.rows())['uid'].tolist()) == kept


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_a_masked_append_reads_nothing_back():
    from manipulation.tasks.kestrel.task.pool.runtime import TensorRows

    staging = TensorRows(64, dict(uid=((), torch.int64), value=((5,), torch.float32)), 'cuda', grown=('value',))
    batch = dict(uid=torch.arange(8, device='cuda'), value=torch.rand(8, 5, device='cuda'))
    mask = torch.rand(8, device='cuda') < 0.5
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode('error')
    try:
        staging.append_masked(batch, mask)
        staging.append_masked(batch, ~mask)
    finally:
        torch.cuda.set_sync_debug_mode(0)
    assert len(staging) == 8 and sorted(staging.select(staging.rows())['uid'].tolist()) == list(range(8))

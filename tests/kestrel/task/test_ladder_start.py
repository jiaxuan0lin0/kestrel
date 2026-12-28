"""The ladder's episode start on a CPU task state (task_state.start_ladder; layout T, the user 11-30, ladder A restored
12-07): a native start stands at its scanned row (ladder.start_top: the start pose by forward kinematics, reachable the
highest B row prefix met, else the switch A10; otherwise A0; the support at t = 0 geometric on the centre) with A0's
start window open (A0 held from the first interval passes unpaid), the current row's tensors are bound at the reset and
the episode's goal pose is put into the world; its six start values (the target metrics' errors of the first state by forward kinematics, bit for
bit) are staged and published for the critic's first ladder_context; a restore starts at its donor's h (those rows
confirmed, unpaid), the window closed, and keeps its stored goal; the critic's ladder columns."""
from __future__ import annotations

import pytest
import torch
from isaaclab.utils.math import combine_frame_transforms, quat_apply, random_orientation

from manipulation.tasks.kestrel.task.course import ladder
from tests.kestrel.task.test_contract import tracker

START_VALUES = ("target_position_error_m", "target_rotation_error_rad", "target_node_way_max_m",
                "target_node_angle_max_rad", "target_effective_depth_m", "object_clearance_m")


def _placed(limits_rows):
    """A tracker whose palm sits at the given palm offsets [m] from the target (the target palm at the object origin,
    the object at the world origin, identity rotations); the last environment's palm quaternion is no unit one."""
    n = len(limits_rows)
    t = tracker(n)
    body = t._robot.data.body_link_pose_w.torch
    body[:, 0, 0] = torch.tensor(limits_rows, dtype=body.dtype)
    body[-1, 0, 6] = 2.0
    return t


def _goals(t):
    """Random goal poses in the frames of robot bases that stand off the world's origin, turned, and random up directions of
    the resting objects; returns the goals."""
    n = len(t.lift.goal_pose)
    t._robot.data.root_link_pose_w.torch = torch.cat((torch.rand(n, 3), random_orientation(n, "cpu")), -1)
    t._object_rest_up_axis_object = torch.nn.functional.normalize(torch.randn(n, 3), dim=-1)
    t.lift.goal_pose.copy_(torch.cat((torch.rand(n, 3), random_orientation(n, "cpu")), -1))
    return t.lift.goal_pose.clone()


def _assert_bound(t, goal):
    """The goals as they were; in the world the base's pose times them, with their tilt and the start's distance."""
    lift, base = t.lift, t._robot.data.root_link_pose_w.torch
    assert torch.equal(lift.goal_pose, goal)
    world = torch.cat(combine_frame_transforms(base[:, :3], base[:, 3:], goal[:, :3], goal[:, 3:]), -1)
    torch.testing.assert_close(lift.goal_pose_w, world, atol=1e-6, rtol=0)
    up = quat_apply(goal[:, 3:], t._object_rest_up_axis_object)[:, 2]
    torch.testing.assert_close(lift.goal_tilt_rad.cos(), up, atol=1e-6, rtol=0)
    assert torch.equal(lift.start_distance, t.object_goal_error[:, 0]) and bool((lift.start_distance > 0.0).all())


def test_the_start_errors_are_the_target_metrics_of_the_first_state():
    """start_errors reads the simulator's first state by forward kinematics: its palm columns are the target metrics'
    bit for bit; a non-unit palm quaternion is no valid state."""
    t = _placed([0.05, 0.0, 0.0])
    ids = torch.arange(3)
    t.refresh_target_cache()
    errors, valid = t.start_errors(ids)
    assert errors.shape == (3, len(START_VALUES))
    assert torch.equal(errors[:, 0], t.target_position_error_m) and torch.equal(errors[:, 1], t.target_rotation_error_rad)
    assert valid.tolist() == [True, True, False]


def test_a_native_start_meeting_no_row_stands_at_a0_with_its_window_open():
    """The native start meeting no row (layout T, the user 11-30; D* beyond every depth band): h = h0 = 0, nothing
    confirmed or paid, A0's start window open, A0 bound before the first observation (the contact gate, no palm / pad gate, no finger part, no
    coupling), the episode's goal pose in the world: the robot base's pose times it (the user 11-30 of the height: "用基座高度
    这样相对固定"). The start's six values: staged by the start, untouched until the tracker reset that
    follows it has recorded the ending episode's metrics (they read the ENDED episode's values; Codex PLAN_D code review
    3, item 1), then published for the critic's first ladder_context (review 2, item 1); a restore stages nothing and
    closes the window."""
    n = 4
    t = tracker(n)
    errors = torch.rand(n, len(START_VALUES), generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    errors[:, 4] += 0.3                                                # D* beyond A1's 13.8 cm
    errors[1, 4] = float("nan")
    t.start_errors = lambda ids: (errors[ids], torch.ones(len(errors[ids]), dtype=torch.bool))
    ids = torch.arange(n)
    goal = _goals(t)
    t.start_ladder(ids, torch.full((n,), ladder.START_SOURCE_NATIVE_HOVER))
    assert (t.ladder.h == 0).all() and (t.ladder.h0 == 0).all() and (t.ladder.confirmed_mask == 0).all()
    assert (t.ladder.paid_mask == 0).all() and (t.ladder.reach_step == -1).all() and (t.ladder.ended_h == 0).all()
    assert t.ladder.contact_window.all()
    assert (t.episode_course_level == 1).all()
    assert t.episode_contact_gate.all() and not t.episode_palm_gate.any() and not t.episode_pad_gate.any()
    assert not t.episode_shape.any() and not t.episode_coupled.any()
    _assert_bound(t, goal)
    for name in START_VALUES:
        getattr(t, name).fill_(7.0)                                     # the ended episode's values
    t.start_ladder(ids, torch.full((n,), ladder.START_SOURCE_NATIVE_HOVER))
    assert (torch.stack([getattr(t, name) for name in START_VALUES], -1) == 7.0).all()
    t._reset_stage(ids)
    published = torch.stack([getattr(t, name) for name in START_VALUES], -1)
    assert torch.equal(published.nan_to_num(-1.0), errors.to(published.dtype).nan_to_num(-1.0))
    assert not t._start_values_pending.any()
    for name in START_VALUES:
        getattr(t, name).fill_(3.0)
    t.start_ladder(torch.arange(2), ladder.START_SOURCE_POOL, donor_h=torch.tensor([1, 2]))
    t._reset_stage(torch.arange(2))
    assert (torch.stack([getattr(t, name)[:2] for name in START_VALUES], -1) == 3.0).all()
    assert not t.ladder.contact_window[:2].any() and t.ladder.contact_window[2:].all()


def test_the_start_scan_on_the_task_state_reads_the_start_pose_and_its_support():
    """start_ladder scans a native start (ladder.start_top) on its start values with the support at t = 0 - the one
    geometric test (the user 11-30): the object's centre over the footprint minus the edge band and not more than 5 mm
    below the top, whatever the start kind or its clearance (env 3 held up 5 cm is supported); a centre sunk 6 mm (env 4)
    or off the footprint (env 5) is unsupported and stands at A0, as does the unreachable env 1 (D* 3 cm); the
    reachable env 2 far from the reference stands at the switch (ladder A passed, B0 next). The scanned rows pass
    unpaid and the next row is bound."""
    from manipulation.tasks.kestrel.task.state.table_support import SUPPORT_X_M, SUPPORT_Y_M

    n = 6
    t = tracker(n)
    table = t._ladder_table
    names = [row.name for row in t.ladder.layout.rows]
    b5 = t.ladder.layout.table("cpu").limits[names.index("B5")] * 0.999
    errors = torch.zeros(n, 6, dtype=torch.float64)
    errors[:, :4] = b5.double()
    errors[:, 4] = torch.tensor([0.0, 0.03, 0.0, 0.0, 0.0, 0.0])       # D*: reachable but env 1's 3 cm
    errors[2, :4] = 1.0                                                # far
    errors[3, 5] = 0.05                                                # held up 5 cm (its clearance)
    t.start_errors = lambda ids: (errors[ids], torch.ones(len(errors[ids]), dtype=torch.bool))
    centre = torch.tensor([[sum(SUPPORT_X_M) / 2, sum(SUPPORT_Y_M) / 2]] * n)
    centre[5, 0] = SUPPORT_X_M[1] + 0.005                              # over the edge band
    height = torch.tensor([0.03, 0.03, 0.03, 0.08, -0.006, 0.03])     # env 4 sunk 6 mm below the top
    t.object_centre_xy = lambda ids=None: centre if ids is None else centre[ids]
    t.object_centre_height = lambda ids=None: height if ids is None else height[ids]
    t.start_ladder(torch.arange(n), torch.full((n,), ladder.START_SOURCE_NATIVE_HOVER))
    expected = [names.index("B5") + 1, 0, table.reach_row, names.index("B5") + 1, 0, 0]      # env 1 at A0
    assert t.ladder.h.tolist() == t.ladder.h0.tolist() == expected
    assert (t.ladder.paid_mask == 0).all() and t.ladder.confirmed_mask.tolist() == [(1 << h) - 1 for h in expected]
    assert t.episode_course_level.tolist() == [h + 1 for h in expected]


def test_the_contact_records_pay_nothing_on_a_failure_step(monkeypatch):
    """Codex round 4 on the sibling line, #2 (the user 11-30: a centre 5 mm below the top ends the episode, the failure
    step pays nothing): on a failure step (ladder.step_failed) a contact / success-hold record pays no increment, its
    record still advances - the next step pays only the progress beyond it."""
    from types import SimpleNamespace

    from isaaclab.managers import RewardTermCfg

    from manipulation.tasks.kestrel.task.mdp import rewards

    milestone, state = next(iter(rewards._QUALITY_RECORD_STATE_NAMES.items()))
    best = torch.tensor([0.5, 0.5])
    tracker = SimpleNamespace(lifecycle=SimpleNamespace(**{state: best}), sync_latest=lambda: None,
                              ladder=SimpleNamespace(step_failed=torch.tensor([False, True])))
    monkeypatch.setattr(rewards, "get_task_state", lambda env: tracker)
    env = SimpleNamespace(num_envs=2, device="cpu", step_dt=0.25)
    cfg = RewardTermCfg(func=rewards.ContactRecordReward, weight=1.0, params={"milestone": milestone})
    term = cfg.func(cfg, env)
    paid = term(env, milestone) * env.step_dt
    assert paid[0].item() > 0.0 and paid[1].item() == 0.0
    tracker.ladder.step_failed = torch.tensor([False, False])
    best.copy_(torch.tensor([0.6, 0.6]))
    paid = term(env, milestone) * env.step_dt
    assert paid[0].item() == pytest.approx(paid[1].item())


def test_the_critics_first_support_reads_the_start_pose():
    """Codex round 4 on the sibling line, #3: a start's step_supported - the critic's first observation - is the start
    pose's support (the one geometric test), native or restored, not the previous episode's last step."""
    from manipulation.tasks.kestrel.task.state.table_support import SUPPORT_X_M, SUPPORT_Y_M

    n = 2
    t = tracker(n)
    errors = torch.zeros(n, 6, dtype=torch.float64)
    errors[:, 4] = 0.5
    t.start_errors = lambda ids: (errors[ids], torch.ones(len(errors[ids]), dtype=torch.bool))
    centre = torch.tensor([[sum(SUPPORT_X_M) / 2, sum(SUPPORT_Y_M) / 2]] * n)
    height = torch.tensor([0.03, -0.01])
    t.object_centre_xy = lambda ids=None: centre if ids is None else centre[ids]
    t.object_centre_height = lambda ids=None: height if ids is None else height[ids]
    t.ladder.step_supported.copy_(torch.tensor([False, True]))
    t.start_ladder(torch.arange(n), torch.full((n,), ladder.START_SOURCE_NATIVE_HOVER))
    assert t.ladder.step_supported.tolist() == [True, False]
    t.ladder.step_supported.copy_(torch.tensor([False, True]))
    t.start_ladder(torch.arange(n), ladder.START_SOURCE_POOL, donor_h=torch.tensor([0, 0]))
    assert t.ladder.step_supported.tolist() == [True, False]


def test_a_restore_starts_at_its_donors_h_and_keeps_its_goal():
    t = _placed([0.0, 0.0, 0.0])
    goal = _goals(t)
    table = t._ladder_table
    donor = torch.tensor([0, 5, table.final_hold_row])
    t.start_ladder(torch.arange(3), ladder.START_SOURCE_POOL, donor_h=donor)
    _assert_bound(t, goal)
    assert torch.equal(t.ladder.h, donor) and torch.equal(t.ladder.h0, donor)
    assert t.ladder.confirmed_mask.tolist() == [0, (1 << 5) - 1, (1 << table.final_hold_row) - 1]
    assert (t.ladder.paid_mask == 0).all() and (t.ladder.reach_step == -1).all()
    assert not t.ladder.contact_window.any()
    assert t.ladder.start_source.tolist() == [ladder.START_SOURCE_POOL] * 3
    # A final-hold donor restores at row 11 (k 23; C0 / C from fresh physics).
    assert t.lift.active.tolist() == [False, False, True] and t.episode_course_level.tolist() == [1, 6, 23]
    assert table.lift_row == table.final_hold_row + 1 == 23
    with pytest.raises(ValueError):
        t.start_ladder(torch.arange(1), ladder.START_SOURCE_POOL, donor_h=torch.tensor([table.lift_row]))
    with pytest.raises(ValueError):
        t.start_ladder(torch.arange(1), ladder.START_SOURCE_NATIVE_HOVER, donor_h=torch.tensor([1]))


def test_the_critic_reads_h_d_c_d_the_target_rows_progress_the_reach_closeness_and_the_support():
    """observations.LadderContext, 14 columns on layout T: h / K, d / K, c_d over d's hold, B3's stage progress of the
    target row t = min(d + 1, K)'s palm and pad errors against its limits at its width - the palm columns only where t
    has a palm gate (ladder B), the pad columns where it has the pad gate (0 elsewhere; the rows after the final hold
    width 0: 1) -, the effective depth D*'s progress against t's D* limit where t judges D* (the depth rows A1 .. A10),
    the reachability closeness 1 / (1 + D* / l), the object's clearance min(gap, 2 cm) / 2 cm, h_max / K, the switch
    flag (h at or beyond the switch) and the object's support at the latest boundary."""
    from manipulation.tasks.kestrel.core.mdp.observations import stage_progress_from_error
    from manipulation.tasks.kestrel.task.mdp.observations import (LADDER_CONTEXT_COLUMNS,
                                                                   LadderContext, clearance_column,
                                                                   reach_closeness)

    t = tracker(3)
    layout, table = t.ladder.layout, t._ladder_table
    reach, K = layout.reach_row, layout.K
    t.ladder.start(torch.arange(3), torch.tensor([0, reach, 3]), ladder.START_SOURCE_POOL)
    hold = t.ladder.hold_steps
    # d: A2 (the target A3, a depth row), B0 (the target B1: the palm and pad gates on), the strict row.
    t.ladder.d.copy_(torch.tensor([2, reach + 1, K]))
    t.ladder.c_d.copy_(torch.tensor([hold // 2, hold // 4, 0]))
    t.ladder.step_supported.copy_(torch.tensor([True, False, True]))
    dtype = t.target_position_error_m.dtype
    t.target_position_error_m.copy_(torch.tensor([0.3, 0.02, 0.015], dtype=dtype))
    t.target_node_way_max_m.copy_(torch.tensor([0.05, 0.09, float("nan")], dtype=dtype))
    t.target_effective_depth_m = torch.tensor([0.08, 0.01, float("nan")], dtype=dtype)
    t.object_clearance_m = torch.tensor([0.004, 0.05, -float("inf")], dtype=dtype)
    term = object.__new__(LadderContext)
    term._tracker = t
    t.sync_latest = lambda: None
    columns = term(None)
    assert columns.shape == (3, 14) and LadderContext.feature_dim == len(LADDER_CONTEXT_COLUMNS) == 14
    assert torch.allclose(columns[:, 0], torch.tensor([0.0, reach / K, 3 / K]))
    assert torch.allclose(columns[:, 1], torch.tensor([2 / K, (reach + 1) / K, 1.0]))
    assert torch.allclose(columns[:, 2], torch.tensor([0.5, (hold // 4) / hold, 0.0]))
    # A3: no palm or pad gate -> those columns 0; its D* progress against its 6.6 cm at its width.
    assert columns[0, 3:8].tolist() == [0.0] * 5
    depth = stage_progress_from_error(torch.tensor([0.08], dtype=torch.float64), table.depth_m[2].double(),
                                      table.depth_width[2].double())
    assert torch.allclose(columns[0, 8].double(), depth[0], atol=1e-6) and columns[0, 8].item() > 0.0
    # B1: the palm and the pads against its bands at its widths; no D* column.
    r = reach + 1
    expected = stage_progress_from_error(torch.tensor([0.02], dtype=torch.float64), table.position_m[r].double(),
                                         table.progress_width[r, 0].double())
    assert torch.allclose(columns[1, 3].double(), expected[0], atol=1e-6) and columns[1, 5].item() == 1.0
    way = stage_progress_from_error(torch.tensor([0.09], dtype=torch.float64), table.node_position_m[r].double(),
                                    table.progress_width[r, 2].double())
    assert torch.allclose(columns[1, 6].double(), way[0], atol=1e-6) and columns[1, 8].item() == 0.0
    # The strict row: zero width -> 1; a NaN pad error reads 0.
    assert columns[2, 3].item() == 1.0 and columns[2, 6].item() == 0.0 and columns[2, 8].item() == 0.0
    # The reach closeness of D*: below 1 beyond 0, 0 for a NaN D*.
    assert torch.equal(columns[:, 9], reach_closeness(t.target_effective_depth_m).to(torch.float32))
    assert 0.0 < columns[1, 9].item() < 1.0 and columns[2, 9].item() == 0.0
    # The clearance: 4 mm 0.2, capped at 2 cm (1), 0 for an invalid pose's -inf.
    assert torch.equal(columns[:, 10], clearance_column(t.object_clearance_m).to(torch.float32))
    assert columns[0, 10].item() == pytest.approx(0.2) and columns[1, 10].item() == 1.0 and columns[2, 10].item() == 0.0
    # The highest row reached h_max / K (11-28: a put-back keeps it), the switch flag and the support bit.
    assert torch.equal(columns[:, 11], (t.ladder.h_max.to(torch.float32) / K))
    assert columns[:, 12].tolist() == [0.0, 1.0, 0.0] and columns[:, 13].tolist() == [1.0, 0.0, 1.0]


def test_the_reset_draws_targets_with_the_ladder_sampler_and_one_set_of_constants():
    """Kestrel's reset takes the ladder sampler's mixin first (its sampler, its native-hover count, its update
    boundary), and the ladder's native-hover code is core's single definition."""
    from manipulation.tasks.kestrel.core.mdp.reset import LadderTargetSampling
    from manipulation.tasks.kestrel.core.targets import target_sampling
    from manipulation.tasks.kestrel.task.mdp.reset import KestrelReset

    assert KestrelReset.__mro__[1] is LadderTargetSampling
    for name in ("_new_target_sampler", "_sampler_counts", "_observe_target_outcomes", "_samples_adaptively",
                 "_target_sampling_probabilities", "synchronize_target_outcomes"):
        assert getattr(KestrelReset, name) is getattr(LadderTargetSampling, name), name
    assert ladder.START_SOURCE_NATIVE_HOVER == target_sampling.LADDER_START_SOURCE_NATIVE_HOVER


def test_restored_episodes_stay_out_of_the_block_and_start_monitors(monkeypatch, tmp_path):
    """A15 (2): the SAPG per-block monitor and the start-kind (wrap / hover) monitor count native episodes only - a
    continuation-pool restore's ending (the ladder snapshot's start source) is left out by mask, no host selection."""
    from types import SimpleNamespace

    from manipulation.tasks.kestrel.core.mdp.reset import LadderTargetSampling
    from manipulation.tasks.kestrel.task.mdp.reset import KestrelReset
    from manipulation.tasks.kestrel.core.mdp.settled_wrap import SettledWrapReset
    from manipulation.tasks.kestrel.task.state.task_state import (
        KestrelTaskStateCfg, course_tolerance_bounds)
    from tests.kestrel.core.test_dataset_objects import _dataset_env

    layout = ladder.ladder_layout("T", course_tolerance_bounds(KestrelTaskStateCfg()))

    class _Reset(LadderTargetSampling, SettledWrapReset):
        _monitor_counts = KestrelReset._monitor_counts

        def _ladder_row_labels(self, env):
            return layout.labels()

        def _near_capable_slots(self):
            return torch.ones(len(self._selected_target_ids), dtype=torch.bool)

    env, cfg, _, t = _dataset_env(monkeypatch, tmp_path, [0, 1] * 3)
    env.extras, env.common_step_counter = {"log": {}}, 0
    n = 6
    t.ladder = ladder.LadderState(n, "cpu", 12, layout)
    term = _Reset(SimpleNamespace(params=dict(cfg.events.reset_scene.params)), env)
    term._episode_target_slot[:] = torch.tensor([0, 2, 1, 3, 0, 2])
    term._target_outcome_ready[:] = True
    env.reset_buf = torch.ones(n, dtype=torch.bool)
    env.episode_length_buf = torch.full((n,), 9)
    t.ladder.ended_target[:] = term._target_ids[term._episode_target_slot]
    t.ladder.ended_source[:] = torch.tensor([0, 2, 1, 2, 0, 0])            # environments 1 and 3: restores
    term.contact_start[:] = torch.tensor([False, False, True, True, False, False])
    # Every episode ended by success, none by a solver fault (core/newton/solver_health.fault_mask).
    env.termination_manager = SimpleNamespace(get_term=lambda name: torch.ones(n, dtype=torch.bool),
                                              active_terms=["success"], dones=torch.ones(n, dtype=torch.bool))
    assert term._monitor_counts(torch.arange(n)).tolist() == [True, False, True, False, True, True]
    monitor = term._start_monitor.clone()
    term._record_target_outcomes(env, torch.arange(n))
    counted = term._start_monitor[:, 0].sum(-1) - monitor[:, 0].sum(-1) * term._start_monitor_decay
    # Wrap starts counted: environment 2 (3 is a restore); hover starts: 0, 4 and 5 (1 is a restore).
    assert counted.tolist() == [1.0, 3.0]
    recorded = {}
    sapg = SimpleNamespace(record_outcomes=lambda ids, success, terms, mask: recorded.update(mask=mask.clone()),
                           layout=SimpleNamespace(leader=torch.ones(n, dtype=torch.bool)))
    term._record_block_outcomes(env, torch.arange(n), sapg)
    assert recorded["mask"].tolist() == [True, False, True, False, True, True]


def test_the_ending_metrics_read_the_fixed_final_snapshot_of_the_event():
    """A15 (3): the reset event binds the next episode's row before the tracker's reset computes the ending's metrics,
    so the fixed-final certificate comes from the event's snapshot (ended_fixed_final), not from the next band."""
    t = tracker(4)
    t.ended_fixed_final.copy_(torch.tensor([True, False, True, False]))
    # The live certificate says the opposite (here: no final hold count at all).
    t.final_hold_steps_count.zero_()
    metrics = {}
    _, values = t._stage_episode_metrics(torch.arange(4), metrics)
    assert values["final_certificate_success_rate"].tolist() == [True, False, True, False]
    assert float(metrics["Metrics/grasp/final_certificate_success_rate"]) == 0.5


def test_the_real_task_states_chain_values_have_the_compositions_five_columns():
    """The smoke's catch (11-25, then on the hand-node parts): the task state allocates the finger chains' rope values
    D_f with the five columns the rope composition writes (hand_rope.rope_hand_terms, one per finger chain) - a narrower
    buffer would be written past its end."""
    t = tracker(4)
    assert tuple(t.target_chain_value_m.shape) == (4, 5) and t.target_chain_value_m.dtype == torch.float32

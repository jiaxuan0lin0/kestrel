"""The fused episode metrics (task/state/episode_metrics_kernel.py) against the torch steps they replace
(TaskStateTracker._record_episode_metrics with Kestrel's _stage_episode_metrics) on random buffers: zero tick
counts, non-finite errors, every lift / band / side branch, repeated and unknown targets, a fight phase nobody
sampled. The per-episode quantities bit for bit; the log's means and the fight's pooled values within float32 rounding
(the episodes are summed in another order than ATen's reduction), exactly where they count bool / integer values; the
pair counts exactly; the per-target accumulator within float64 rounding (atomics), its counts exactly."""

from __future__ import annotations

import math
import types
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")

N, J, PADS, CHAINS, TERMS_N, DEVICE = 96, 22, 5, 5, 10, "cuda"


def _tracker(generator):
    from manipulation.tasks.kestrel.core.rl.episode_metrics import TargetEpisodeMetrics
    from manipulation.tasks.kestrel.core.sensing.feedforward_fight import HandFeedforwardFightMeter
    from manipulation.tasks.kestrel.core.sensing.hand_command_over_limit import HandOverLimitMeter
    from manipulation.tasks.kestrel.core.sensing.hand_feedforward_bias import joint_fingers
    from manipulation.robots.h22_common import H22_JOINT_NAMES
    from manipulation.tasks.kestrel.task.guidance.best_progress import TERMS, BestProgress
    from manipulation.tasks.kestrel.task.course.ladder import LadderState
    from manipulation.tasks.kestrel.task.state.task_state import KestrelTaskState

    def uniform(*shape, low=0.0, high=1.0):
        return low + (high - low) * torch.rand(*shape, generator=generator, device=DEVICE)

    def flags(*shape, p=0.5):
        return torch.rand(*shape, generator=generator, device=DEVICE) < p

    def integers(high, *shape):
        return torch.randint(0, high, shape, generator=generator, device=DEVICE)

    def with_nan(value, p=0.05):
        return torch.where(flags(*value.shape, p=p), torch.full_like(value, float("nan")), value)

    t = KestrelTaskState.__new__(KestrelTaskState)
    t.cfg = SimpleNamespace(object_table_press_cost_rate=0.05, possession_finger_force_n=0.2)
    term_dones = flags(N, 5, p=0.2)
    t._env = SimpleNamespace(extras={}, episode_length_buf=integers(900, N), termination_manager=SimpleNamespace(
        active_terms=["time_out", "hand_table_overload", "hand_object_overload", "object_out_of_bounds", "success"],
        get_term=lambda name: term_dones[:, 3]))
    hol = HandOverLimitMeter(N, J, 1.0 / 240.0, 1.0 / 60.0, DEVICE,
                             joint_finger=joint_fingers(H22_JOINT_NAMES).to(DEVICE))
    for name in ("torque_cost_s", "torque_cost_postlift_s", "range_cost_s", "ff_range_cost_s"):
        getattr(hol, name).copy_(uniform(N))
    hol.ticks.copy_(torch.where(flags(N, p=0.2), 0.0, integers(400, N).float()))
    hol.steps.copy_(torch.where(flags(N, p=0.2), 0.0, integers(100, N).float()))
    for name in ("torque_ticks", "range_steps", "ff_range_steps"):
        getattr(hol, name).copy_(integers(100, N, J).float())
    hol.u_max.copy_(uniform(N, J, high=3.0))
    hol.range_sum.copy_(uniform(N, J, high=5.0))
    bias = hol.bias
    for name in ("closed_cost_s", "step_cost", "bias_joint_ticks", "unsupported_bias_joint_ticks",
                 "warning_joint_ticks", "unsupported_warning_joint_ticks", "unsupported_finger_ticks"):
        getattr(bias, name).copy_(uniform(N, high=50.0))
    bias.joint_ticks.copy_(torch.where(flags(N, p=0.2), 0.0, integers(300, N).float()))
    bias.finger_ticks.copy_(torch.where(flags(N, p=0.2), 0.0, integers(300, N).float()))
    t._hand_over_limit = SimpleNamespace(meter=hol)
    fight = HandFeedforwardFightMeter(N, 1.0 / 60.0, DEVICE)
    for name in ("cost_s", "raw_cost_s", "outside_cost_s", "fight_steps", "beyond_effort_steps", "outside_steps",
                 "overlap_sum", "feedforward_sum"):
        getattr(fight, name).copy_(uniform(N, 2, high=4.0))
    fight.time_s.copy_(torch.where(flags(N, 2, p=0.3), 0.0, uniform(N, 2, high=10.0)))
    fight.time_s[:, 0] = 0.0                                             # the pre-lift phase never sampled
    t._hand_feedforward_fight = fight
    t.lifecycle = SimpleNamespace(
        grasp_confirm_steps=36, grasp_stable_steps=72, best_grasp_contact_steps=integers(60, N),
        best_grasp_stable_steps=integers(100, N), target_blend=torch.where(flags(N, p=0.3), 1.0, uniform(N)),
        **{name: flags(N) for name in ("contact_ready_latched", "terminal_pose_eligible", "grasp_established",
                                        "grasp_stable_latched", "prelift_latched", "object_contact_latched",
                                        "physical_grasp_stable_latched", "drop_latched", "target_active_latched")},
        **{name: uniform(N) for name in ("best_contact_ready_quality", "best_grasp_confirmation_quality",
                                          "best_prelift_hold_fraction", "best_target_quality", "best_hand_quality",
                                          "best_lift_quality", "best_success_hold_fraction",
                                          "cumulative_target_cost")})
    t.safety = SimpleNamespace(table_contact_duration_s=uniform(N, high=3.0), table_excess_impulse_n_s=uniform(N),
                               table_peak_force_n=uniform(N, high=40.0), object_peak_force_n=uniform(N, high=40.0),
                               table_contact_events=integers(9, N), current_table_contacting=flags(N))
    for name in ("target_position_error_m", "target_wrist_position_error_m", "target_palm6_error_m",
                 "target_rotation_error_rad", "target_hand_rms_error_rad", "target_hand_max_error_rad",
                 "target_node_way_max_m", "target_node_angle_max_rad", "_sampled_relative_object_height_m",
                 "object_clearance_m", "object_table_contact_force_n", "object_table_excess_impulse_n_s",
                 "episode_initial_position_error_m", "episode_initial_rotation_error_rad",
                 "object_table_contact_after_prelift_time_s", "airborne_time_s", "post_lift_time_s"):
        setattr(t, name, with_nan(uniform(N)))
    t.target_node_way_m = uniform(N, PADS, high=0.1)
    t.target_chain_value_m = with_nan(uniform(N, CHAINS, low=-0.05, high=0.1), p=0.02)
    for name in ("current_possession", "object_table_contacting", "airborne_ready", "post_lift_object_table_contact",
                 "post_lift_hand_table_contact", "ended_fixed_final", "ended_fixed_final_alt", "final_pose_eligible"):
        setattr(t, name, flags(N))
    t.current_contact_signature = flags(N, 5)
    t.current_side_realized = flags(N, 5)
    t.contact_sensing = SimpleNamespace(wrong_side_forces_n=uniform(N, 5, high=0.5),
                                        matched_forces_n=uniform(N, 5, high=0.5))
    ladder = SimpleNamespace(ended_h0=integers(32, N), ended_h=integers(32, N), ended_paid=integers(5, N),
                             ended_final=flags(N), ended_source=integers(3, N), ended_final_contiguous=flags(N),
                             ended_given=torch.zeros(N, dtype=torch.long, device=DEVICE),
                             switch_due=torch.zeros(N, dtype=torch.bool, device=DEVICE))
    ladder.ended_h[::7] = 0
    ladder.episode_metrics = types.MethodType(LadderState.episode_metrics, ladder)
    t.ladder = ladder
    t._ladder_table = SimpleNamespace(final_hold_row=22)
    t.lift = SimpleNamespace(
        carry_ticks=12, lifted_off=flags(N), off_table_steps=integers(30, N), carried_share=uniform(N),
        best_rise=uniform(N, high=0.4),
        goal_error=torch.stack((uniform(N, high=0.04), uniform(N, high=math.radians(20.0))), -1),
        episode_goal_tilt_rad=torch.where(flags(N, p=0.1), math.radians(30.0), uniform(N, high=1.6)),
        events=integers(4, N, 4).float(),
        start_time_s=uniform(N, high=5.0), time_s=uniform(N, high=10.0), max_tilt_rad=uniform(N))
    t.ladder.ended_h[flags(N, p=0.5)] = 25                               # many lifted episodes
    t.lift.goal_error[::9] = float("nan")                                # a few lost states
    progress = BestProgress.__new__(BestProgress)
    progress.episode = uniform(N, len(TERMS))
    progress.slack_log = None
    t.best_progress = progress
    t._palm_point_error = None
    t.lift_event_log = None
    t.goal_log = None
    t.ladder_log = None
    targets = list(range(100, 112))
    goal = torch.tensor(targets, device=DEVICE)[integers(len(targets), N)]
    goal[::11] = -1
    t._episode_metrics_goal_index = goal
    t.episode_metric_accumulator = TargetEpisodeMetrics(targets, DEVICE)
    return t, targets


def test_the_fused_episode_metrics_equal_the_torch_steps():
    from manipulation.tasks.kestrel.core.rl.episode_metrics import EpisodePair, TargetEpisodeMetrics
    from manipulation.tasks.kestrel.core.task_state.tracker import TaskStateTracker
    from manipulation.tasks.kestrel.task.state.episode_metrics_kernel import EpisodeMetricsKernel

    generator = torch.Generator(device=DEVICE).manual_seed(3)
    t, targets = _tracker(generator)
    ids = torch.arange(0, N, 2, device=DEVICE)
    # Every fifth ending episode ended by a solver fault: no statistic (the torch steps select the counted ones).
    counted = torch.arange(len(ids), device=DEVICE) % 5 != 3
    # The torch steps (the stage's per-target values of every ending episode, and the log of the counted ones).
    metrics = {}
    reference_values = KestrelTaskState_stage(t, ids, metrics)
    TaskStateTracker._record_episode_metrics(t, ids, counted)
    reference_log = dict(t._env.extras["log"])
    reference = t.episode_metric_accumulator
    # The fused launches into a fresh log and accumulator.
    t._env.extras = {}
    fused = t.episode_metric_accumulator = TargetEpisodeMetrics(targets, DEVICE)
    kernel = EpisodeMetricsKernel(t)
    assert kernel.applies(ids)
    rows = kernel.rows(ids)
    assert kernel.target_names == tuple(reference_values)
    for name, column in zip(kernel.target_names, kernel._target_columns.tolist(), strict=True):
        expected = reference_values[name].to(torch.float32)
        assert torch.equal(rows[:, column].isnan(), expected.isnan()), name
        assert torch.equal(torch.nan_to_num(rows[:, column], nan=7.0).view(torch.int32),
                           torch.nan_to_num(expected, nan=7.0).view(torch.int32)), name
    assert kernel.applies(ids)
    kernel(ids, counted)
    log = t._env.extras["log"]
    assert set(log) == set(reference_log)
    for name, expected in reference_log.items():
        actual = log[name]
        # Every fused scalar is a pair: the per-reset value with count 1 (a counted episode exists).
        assert isinstance(actual, EpisodePair), name
        if isinstance(expected, EpisodePair):
            assert torch.equal(actual.count, expected.count.to(actual.count.dtype)), name
            torch.testing.assert_close(actual.sum, expected.sum, rtol=1e-5, atol=1e-6, msg=name)
        else:
            assert float(actual.count) == 1.0, name
            torch.testing.assert_close(actual.sum, expected.to(actual.sum.dtype), rtol=1e-5, atol=1e-6,
                                       equal_nan=True, msg=name)
    # The rates over bool columns count exactly.
    for name in ("Metrics/contact_ready_rate", "Metrics/grasp/target_thumb_contact_rate",
                 "Metrics/object_out_of_bounds_rate", "Metrics/grasp/target_possession_finger_count"):
        assert torch.equal(log[name].sum, reference_log[name]), name
    assert float(log["Metrics/feedforward_fight/postlift/rate"].count) == 1.0
    assert reference.names == fused.names
    assert torch.equal(fused.counts, reference.counts)
    torch.testing.assert_close(fused.sums, reference.sums, rtol=1e-12, atol=1e-12, equal_nan=True)
    # Per target every ending episode and those the solver fault ended (counted or not; a label -1 is no target).
    labels = t._episode_metrics_goal_index[ids]
    slots = torch.searchsorted(fused.labels, labels.clamp_min(0))
    known = labels >= 0
    ended = torch.zeros_like(fused.ended).index_add_(0, slots[known], torch.ones_like(fused.ended[slots[known]]))
    faults = torch.zeros_like(fused.faults).index_add_(0, slots[known & ~counted],
                                                       torch.ones_like(fused.faults[slots[known & ~counted]]))
    assert float(faults.sum()) > 0
    for accumulator in (reference, fused):
        assert torch.equal(accumulator.ended, ended) and torch.equal(accumulator.faults, faults)


def test_an_episode_that_goes_on_keeps_the_row_of_its_first_arrival():
    """``keep`` writes the rows of the environments whose next goal is due after the first one alone; the reset takes them for the
    episodes that were given a later goal and the present state for the others."""
    from manipulation.tasks.kestrel.task.state.episode_metrics_kernel import EpisodeMetricsKernel

    generator = torch.Generator(device=DEVICE).manual_seed(11)
    t, _ = _tracker(generator)
    kernel, everyone = EpisodeMetricsKernel(t), torch.arange(N, device=DEVICE)
    bits = lambda rows: rows.clone().view(torch.int32)  # noqa: E731

    def present():
        assert kernel.applies(everyone)
        return bits(kernel.rows(everyone))

    at_arrival = present()
    t.ladder.switch_due.copy_(everyone % 3 == 0)
    t.ladder.ended_given.copy_((everyone % 2 == 0).long())                # half of the goals reached now were later ones
    kernel.keep()
    first = t.ladder.switch_due & (t.ladder.ended_given == 0)
    assert torch.equal(bits(kernel._kept)[first], at_arrival[first]) and not kernel._kept[~first].any()
    # The episodes go on and end in another state: those with a later goal with what was kept.
    later, _ = _tracker(torch.Generator(device=DEVICE).manual_seed(12))
    for owner, other in ((t, later), (t.lift, later.lift), (t.lifecycle, later.lifecycle), (t.safety, later.safety)):
        for name, value in vars(owner).items():
            if isinstance(value, torch.Tensor) and value.shape[:1] == (N,):
                value.copy_(getattr(other, name))
    t.ladder.switch_due.zero_()
    t.ladder.ended_given.zero_()
    at_end = present()
    t.ladder.ended_given.copy_(first.long() * 4)
    expected = torch.where(first[:, None], at_arrival, at_end)
    assert torch.equal(present(), expected) and not torch.equal(at_end[first], at_arrival[first])
    ids = everyone[1::2].flip(0)
    assert kernel.applies(ids)
    assert torch.equal(bits(kernel.rows(ids)), expected[ids])


def KestrelTaskState_stage(t, ids, metrics):
    """The stage's per-target values of the torch steps (without feeding the accumulator)."""
    from manipulation.tasks.kestrel.task.state.task_state import KestrelTaskState

    return KestrelTaskState._stage_episode_metrics(t, ids, metrics)[1]


def test_the_fight_pairs_count_only_a_sampled_phase():
    """Every ending episode with the post-lift phase unsampled: its pooled values have count 0 and a 0 sum."""
    from manipulation.tasks.kestrel.task.state.episode_metrics_kernel import EpisodeMetricsKernel

    generator = torch.Generator(device=DEVICE).manual_seed(5)
    t, _ = _tracker(generator)
    ids = torch.arange(0, N, 3, device=DEVICE)
    t.hand_feedforward_fight_meter.time_s[ids, 1] = 0.0
    kernel = EpisodeMetricsKernel(t)
    assert kernel.applies(ids)
    kernel(ids, torch.ones(len(ids), dtype=torch.bool, device=DEVICE))
    pair = t._env.extras["log"]["Metrics/feedforward_fight/postlift/rate"]
    assert float(pair.count) == 0.0 and float(pair.sum) == 0.0


def test_a_reset_of_faulted_episodes_only_adds_nothing():
    """Every ending episode ended by a solver fault: every logged pair has count 0 and sum 0 (the means drop the
    reset; no NaN even with NaN quantities) and the per-target accumulator stays empty."""
    from manipulation.tasks.kestrel.core.rl.episode_metrics import EpisodePair, metric_totals, totals_means
    from manipulation.tasks.kestrel.task.state.episode_metrics_kernel import EpisodeMetricsKernel

    generator = torch.Generator(device=DEVICE).manual_seed(7)
    t, _ = _tracker(generator)
    ids = torch.arange(1, N, 2, device=DEVICE)
    kernel = EpisodeMetricsKernel(t)
    assert kernel.applies(ids)
    kernel(ids, torch.zeros(len(ids), dtype=torch.bool, device=DEVICE))
    log = t._env.extras["log"]
    assert log and all(isinstance(value, EpisodePair) for value in log.values())
    assert all(float(value.count) == 0.0 and float(value.sum) == 0.0 for value in log.values())
    assert totals_means(metric_totals([log])) == {}
    accumulator = t.episode_metric_accumulator
    assert not bool(accumulator.counts.any()) and not bool(accumulator.sums.any())

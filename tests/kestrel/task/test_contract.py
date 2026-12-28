"""Independent A-recipe checks: physical hold, contact transition, targets and replay credit."""
from types import SimpleNamespace
import math
import pytest
import torch

from manipulation.tasks.kestrel.task.env_cfg import KestrelEnvCfg
from manipulation.tasks.kestrel.task.state.task_state import KestrelTaskState, KestrelTaskStateCfg
from manipulation.tasks.kestrel.task.state.goal_distance import GoalErrors
from manipulation.tasks.kestrel.task.state.lifecycle import KestrelLifecycle
from manipulation.tasks.kestrel.task import contract
from manipulation.tasks.kestrel.task.course.ladder import FINAL_STRICT_TICK
from manipulation.tasks.kestrel.core.mdp.arm_starts import KIND_HOVER
from tests.kestrel.fakes import logging_tracker


def tracker(n=2):
    from manipulation.tasks.kestrel.core.targets.defaults import DEFAULT_TARGET_SET
    from manipulation.tasks.kestrel.core.targets.target_set import load, resolve

    # The reset event term the start window resolves at construction (hover starts, no continuation pool), and the
    # simulation's float32: its reset kernel reads the object's root pose and body masses as float32.
    reset_term = SimpleNamespace(start_kind=torch.full((n,), KIND_HOVER, dtype=torch.int64), continuation_pool=None,
                                 start_held_up=torch.zeros(n, dtype=torch.bool),
                                 native_start_bin=torch.zeros(n, dtype=torch.int64))
    result = logging_tracker(n, task_class=KestrelTaskState, cfg_class=KestrelTaskStateCfg,
                             reset_term=reset_term, dtype=torch.float32)
    # The contact sensing's per-finger side-matched and wrong-side loads (the side-realized monitoring reads them; no
    # contact) and its palmar walk's reference rows, bound (the first reset binds them on the Newton sensing).
    vars(result.contact_sensing).update(matched_forces_n=torch.zeros(n, 5), wrong_side_forces_n=torch.zeros(n, 5),
                                        directions_bound=True)
    # The success gates' reference possession reads the TargetSet's reference table (core/targets/reference_contacts.py).
    result._env.cfg = SimpleNamespace(events=SimpleNamespace(reset_scene=SimpleNamespace(
        params={"target_set_path": str(resolve(DEFAULT_TARGET_SET)),
                "selected_target_ids": load(DEFAULT_TARGET_SET).target_ids})))
    # The ending's success term (the per-target episode metrics read it): no success unless a test sets one.
    if not hasattr(result._env, "termination_manager"):
        no_success = torch.zeros(n, dtype=torch.bool)
        result._env.termination_manager = SimpleNamespace(active_terms=(), get_term=lambda name: no_success)
    # The object's surface centroid (its way to the goal is the position error): its recorded origin.
    result._fixed_goal_errors = GoalErrors(torch.zeros(n, dtype=torch.int32), torch.zeros(1, 3))
    result.set_episode_goal(slice(None), goal_index=113)
    result.refresh_target_cache()
    return result


def lifecycle_tick(state, *, required=True, possession=True, eligible=True, success=None):
    """possession: physical S2 (establishing / retaining); success: the success gate's possession (default = possession)."""
    n = state.grasp_established.numel()
    def b(value):
        return torch.as_tensor(value, dtype=torch.bool).expand(n)
    zero = torch.zeros(n)
    state.update(establishing_grasp=b(possession), retaining_object=b(possession),
                 pose_within_tolerance=b(True), target_quality=zero, target_cost=zero,
                 hand_quality=zero, hand_cost=zero, post_lift_clearance_cost=zero,
                 target_pose_eligible=b(eligible), target_height_ready=b(True), contact_required=b(required),
                 success_possession=b(possession if success is None else success))


def fresh_lifecycle():
    return KestrelLifecycle(num_envs=1, device="cpu", physics_dt=1/240,
                             grasp_confirm_steps=6, grasp_stable_steps=72, success_hold_steps=48)


def test_final_contact_needs_48_continuous_ticks_without_a_stable_grasp_prerequisite():
    state = fresh_lifecycle()
    for _ in range(47):
        lifecycle_tick(state)
    assert not state.grasp_stable_latched.item()
    lifecycle_tick(state)
    assert state.grasp_stable_latched.item()
    assert state.success_hold_steps_count.item() == 48


@pytest.mark.parametrize("break_condition", ["possession", "eligible"])
def test_breaking_contact_or_pose_restarts_the_hold(break_condition):
    # The hand side's table contact is no condition of the success hold (the user 11-26; the update takes no table input).
    state = fresh_lifecycle()
    for _ in range(47):
        lifecycle_tick(state)
    lifecycle_tick(state, **{break_condition: False})
    assert state.success_hold_steps_count.item() == 0
    for _ in range(47):
        lifecycle_tick(state)
    assert not state.grasp_stable_latched.item()
    lifecycle_tick(state)
    assert state.grasp_stable_latched.item()


def test_precontact_course_can_finish_geometry_and_release_is_not_a_drop():
    state = fresh_lifecycle()
    for _ in range(48):
        lifecycle_tick(state, required=False, possession=False)
    assert state.grasp_stable_latched.item()
    state = fresh_lifecycle()
    for _ in range(10):
        lifecycle_tick(state, eligible=False)
    for _ in range(100):
        lifecycle_tick(state, possession=False, eligible=False)
    assert not state.drop_latched.item()


def test_rows_0_10_and_12_bind_their_contact_flags_and_one_hold():
    t = tracker(3)
    # Layout T (the default; the user 11-30, ladder A's A1 .. A10 back since 12-07): A0 (k 1, the hand loaded
    # 0.2 s), B10 (k 22, the on-table final hold) and row 12 (k 32, the strict window after the lift rows 11 ... 11.8,
    # k 23 ... 31; the level grid's FINAL_STRICT_TICK).
    layout = t.ladder.layout
    assert (layout.name, layout.K, layout.final_hold_row, layout.strict_row) == ("T", 32, 22, 32)
    t.ladder.h.copy_(torch.tensor([0, 21, 31]))
    t.bind_row(torch.arange(3))
    assert t.episode_course_level.tolist() == [1, 22, 32]
    assert FINAL_STRICT_TICK == 11 * 1024 and t.episode_course_lambda[2].item() == pytest.approx(11 / 9)
    assert t.episode_contact_required.tolist() == [False, False, True]
    # The success hold needs reference possession at the contact row (appendix R2 (2)) and from the final hold on; the
    # final hold's interval needs reference S2 too (PLAN_D 2.5), the windows do not.
    assert t.episode_completion_contact.tolist() == [True, True, True]
    assert t.episode_contact_gate.tolist() == [True, True, False]
    assert t.episode_palm_gate.tolist() == [False, True, True] and t.episode_pad_gate.tolist() == [False, True, True]
    assert t.episode_recall.tolist() == [False, True, False] and t.episode_kept.tolist() == [False, False, True]
    assert t.episode_coupled.tolist() == [False, True, False]
    assert t.episode_shape.tolist() == [False, True, True]
    assert t.lift.active.tolist() == [False, False, True] and t.lift.strict.tolist() == [False, False, True]
    assert t.lifecycle.success_hold_threshold.tolist() == [48, 48, 48]


def test_the_final_bands_are_the_A_recipe():
    t = tracker(1)
    assert t._course_tolerance_bounds.final_hand_joint_rad == (math.radians(10),)*22


def test_the_palm_final_band_is_2cm_10deg():
    """11-25 (the user): the palm's final band 2 cm / 10 deg at its one definition (tolerances.PALM_FINAL_*) - the task
    state's finals and the band table read it (until 11-27 the pose potential kept eps 1 cm / 5 deg below the gate; the
    best-so-far palm quantities have no scale, best_progress.py)."""
    from manipulation.tasks.kestrel.core.constants import FINAL_POSITION_TOLERANCE_M as SHARED_POSITION
    from manipulation.tasks.kestrel.task.course.tolerances import (
        PALM_FINAL_POSITION_M, PALM_FINAL_ROTATION_RAD)

    assert PALM_FINAL_POSITION_M == 0.02 and PALM_FINAL_ROTATION_RAD == math.radians(10.0) and SHARED_POSITION == 0.01
    t = tracker(1)
    assert t.cfg.final_position_tolerance_m == PALM_FINAL_POSITION_M
    assert t.cfg.final_rotation_tolerance_rad == PALM_FINAL_ROTATION_RAD
    assert t._course_tolerance_bounds.final_position_m == PALM_FINAL_POSITION_M
    assert t._course_tolerance_bounds.final_rotation_rad == PALM_FINAL_ROTATION_RAD
    state = KestrelEnvCfg().actions.task_state
    contract.validate_tabletop_goal_configuration(state)
    for name, value in (("final_rotation_tolerance_rad", math.radians(5.0)), ("final_position_tolerance_m", 0.01)):
        state = KestrelEnvCfg().actions.task_state
        setattr(state, name, value)
        with pytest.raises(ValueError, match=name):
            contract.validate_tabletop_goal_configuration(state)


def test_other_stages_keep_the_potential_credit_bound_one():
    """The other stages' potential credit (core/mdp/potential.py; Kestrel pays no potential since 11-27, its
    inside-tolerance tail and its bound went with it) clamps at 1 and refuses a bound below 1."""
    from manipulation.tasks.kestrel.core.mdp.potential import AbsolutePotentialCredit

    best = torch.tensor([[1.1268, 4.704]])
    gate = torch.ones(1, dtype=torch.bool)
    other = AbsolutePotentialCredit(1, "cpu", components=2)
    other.sample(best, gate=gate)
    assert torch.equal(other.current_potential, torch.ones_like(best))
    with pytest.raises(ValueError, match="at least 1"):
        AbsolutePotentialCredit(1, "cpu", upper_bound=0.5)


def test_out_of_bounds_metrics_read_the_ending_termination():
    # Until 11-10 the out-of-bounds metrics read a tracker flag nothing set: always 0, also per target.
    t = tracker(3)
    assert not hasattr(t, "object_out_of_bounds")
    assert t._ended_out_of_bounds(torch.arange(3)).tolist() == [False, False, False]   # no termination manager
    ended = torch.tensor([False, True, True])
    t._env.termination_manager = SimpleNamespace(active_terms=("time_out", "object_out_of_bounds", "success"),
                                                 get_term=lambda name: {"object_out_of_bounds": ended}[name])
    assert t._ended_out_of_bounds(torch.tensor([0, 2])).tolist() == [False, True]
    t._env.termination_manager = SimpleNamespace(active_terms=("time_out", "success"), get_term=None)
    assert t._ended_out_of_bounds(torch.arange(3)).tolist() == [False, False, False]


def test_the_reference_finger_check_and_the_depth_table_run_inside_build_runtime():
    """Stage 2 + PLAN_D (the stage-2 review, P1-2 / P1-3): the per-rank reference-finger check (PLAN_D D3) and the
    finger-node / reference-depth tables (hand_node_way) are built in the stage's build_stage_runtime - inside
    StageRunner._build_runtime, whose failure meets every rank at the setup agreement - before the continuation pool;
    the training-configuration validation (before the first collective) runs neither."""
    import inspect

    from manipulation.tasks.kestrel.core.rl.runner import StageRunner
    from manipulation.tasks.kestrel.task.runner import KestrelRunner

    hook = inspect.getsource(KestrelRunner.build_stage_runtime)
    order = [hook.index(name) for name in ("require_reference_fingers()", "hand_node_way()", "ContinuationPool(")]
    assert order == sorted(order)
    assert "build_stage_runtime" in inspect.getsource(StageRunner._build_runtime)
    validation = inspect.getsource(contract.validate_kestrel_training_configuration)
    assert "require_reference_fingers()" not in validation and "hand_node_way()" not in validation

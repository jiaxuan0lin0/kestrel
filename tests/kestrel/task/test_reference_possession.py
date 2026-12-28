"""11-09/11-10 (the 213 clamp): the success gates' possession = at least two of the target's validated reference fingers
(gates v2: credit, shaping, lifecycle and pool admission keep physical S2)."""
import json
from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.core.mdp.reference_contact import (
    ANNOTATION_PATH, ReferenceTable, geometry_arrays)
from manipulation.tasks.kestrel.task.state.task_state import (
    POSSESSION_SEMANTICS, KestrelTaskState)
from tests.kestrel.task.pool_fakes import ONE_RANK_LAYOUT

T, I, M, R, P = range(5)


def _signature(*fingers):
    row = [False] * 5
    for finger in fingers:
        row[finger] = True
    return row


@pytest.fixture(scope="module")
def tracker():
    # No reward term: the tracker reads the reference table itself (observations need it before the reward manager exists).
    from manipulation.tasks.kestrel.core.targets.defaults import DEFAULT_TARGET_SET
    from manipulation.tasks.kestrel.core.targets.target_set import load, resolve

    env = SimpleNamespace(cfg=SimpleNamespace(events=SimpleNamespace(reset_scene=SimpleNamespace(
        params={"target_set_path": str(resolve(DEFAULT_TARGET_SET)),
                "selected_target_ids": load(DEFAULT_TARGET_SET).target_ids}))))
    fake = SimpleNamespace(_fixed_reference_table=None, _fixed_reference_finger_mask=None, _env=env,
                           current_possession=torch.zeros(1, dtype=torch.bool))
    fake.reference_possession_of = lambda s, g, p: KestrelTaskState.reference_possession_of(fake, s, g, p)
    return fake


CASES = [  # target, loaded fingers, physical S2, expected
    (213, (T, I), True, False),        # the HR pinch: one reference finger (index) only
    (213, (I, M), True, True),         # the reference clamp
    (213, (T, I, M), True, True),      # extra non-reference fingers are neutral
    (213, (I,), False, False),
    (213, (M, R), True, False),
    (402, (T, I), True, True),         # 402's reference fingers are thumb and index
    (402, (I, M), True, False),
    (311, (R, P), True, True),         # any two of a five-finger reference
    (212, (T, I), False, True),        # v3 (11-10): 212's reference fingers are thumb, index and middle
    (212, (T,), True, False),
    (999, (T, I), True, True),         # unknown target: physical S2
]


@pytest.mark.parametrize("target,fingers,physical,expected", CASES)
def test_reference_possession_counts_only_reference_fingers(tracker, target, fingers, physical, expected):
    signature = torch.tensor([_signature(*fingers)])
    result = tracker.reference_possession_of(signature, torch.tensor([target]), torch.tensor([physical]))
    assert result.tolist() == [expected]


def test_reference_possession_is_batched_and_the_mask_is_built_once(tracker):
    signature = torch.tensor([_signature(*f) for _, f, _, _ in CASES])
    goals = torch.tensor([t for t, _, _, _ in CASES])
    physical = torch.tensor([p for _, _, p, _ in CASES])
    assert tracker.reference_possession_of(signature, goals, physical).tolist() == [e for _, _, _, e in CASES]
    mask = tracker._fixed_reference_finger_mask
    tracker.reference_possession_of(signature, goals, physical)
    assert tracker._fixed_reference_finger_mask is mask
    row = int(tracker._fixed_reference_table.slots(torch.tensor([213]))[0])
    assert mask[row].tolist() == [False, True, True, False, False]


def test_the_pool_reads_reference_possession_from_stored_signature_physical_s2_and_the_exact_target(tracker):
    """The stored state has no target column (11-17: float32 rounds ids above 2^24); the caller passes each row's exact
    int64 target."""
    from manipulation.tasks.kestrel.task.pool.state_codec import (
        ContinuationStateCodec)
    # exp/side-lift-20261115: the stored side-realized bits (codec v6) next to the signature, read only where the
    # semantics gates the judged level on the side (none under the identity gates; test_side_lift_gates.py).
    tracker.side_witness_mask = lambda level: torch.zeros_like(level, dtype=torch.bool)
    codec = SimpleNamespace(columns={"tracker.current_contact_signature": slice(0, 5),
                                     "tracker.current_possession": slice(5, 6),
                                     "tracker.current_side_realized": slice(6, 11)}, tracker=tracker)
    states = torch.tensor([[*map(float, _signature(*f)), float(p), *[0.0] * 5] for t, f, p, _ in CASES])
    targets = torch.tensor([t for t, _, _, _ in CASES])
    assert ContinuationStateCodec.stored_possession(codec, states, targets, torch.ones(len(CASES))).tolist() == [
        e for _, _, _, e in CASES]


def test_the_stage_contract_records_the_semantics_and_a_contract_without_it_is_refused():
    from manipulation.tasks.kestrel.core.checkpoint.shared_contract import contract_diff
    from manipulation.tasks.kestrel.core.env_cfg import ensure_configured_targets
    from manipulation.tasks.kestrel.task import contract
    from manipulation.tasks.kestrel.task.env_cfg import KestrelEnvCfg
    from manipulation.tasks.kestrel.task.runner import KestrelRunner

    def configured(cfg):
        # The environment binds the default set's targets and derived inputs so before it builds (KestrelEnv).
        ensure_configured_targets(cfg)
        return cfg

    # The recipe's default is the side-realized gates at the final stage 11 (11-23; until then also at the 8.1 practice); the
    # identity gates v2 are the plain rules.
    live = contract.build_stage_contract(SimpleNamespace(task_env=SimpleNamespace(cfg=configured(KestrelEnvCfg())), rank_layout=ONE_RANK_LAYOUT)).value
    assert live["possession"] == "reference_side_realized_final_gates_v1"
    saved = {key: value for key, value in live.items() if key != "possession"}  # a physical-S2 stage contract
    assert contract_diff({"stage": saved}, {"stage": live}, {}) == ["contract.stage.possession: saved <missing>, live "
                                                                    "'reference_side_realized_final_gates_v1'"]
    plain = KestrelEnvCfg()
    plain.actions.task_state.possession_semantics = POSSESSION_SEMANTICS
    value = contract.build_stage_contract(SimpleNamespace(task_env=SimpleNamespace(cfg=configured(plain)), rank_layout=ONE_RANK_LAYOUT)).value
    assert value["possession"] == POSSESSION_SEMANTICS and "possession_witnesses" not in value
    assert "possession" not in KestrelRunner.RESUME_AMENDMENTS  # no amendment into it (no legacy resume path)


def test_the_core_tracker_owns_reference_possession():
    """The success gates' reference-finger possession is the core tracker's; the stage contract records its semantics."""
    from manipulation.tasks.kestrel.core.task_state.tracker import POSSESSION_SEMANTICS as CORE, TaskStateTracker

    assert CORE == POSSESSION_SEMANTICS == "reference_finger_identity_gates_v2"
    assert KestrelTaskState.reference_possession_of is TaskStateTracker.reference_possession_of


# gates v2 (user 11-09 "保持势能还是不要求参考手指啊，lifecycle 的 establishing / retaining 也不必要参考手指啊 ... 矫枉过正"):
# reference fingers only in the success gates; credit, shaping, the lifecycle and pool admission keep physical S2.

def test_kestrel_keeps_the_core_physical_retaining_object():
    from manipulation.tasks.kestrel.core.task_state.tracker import TaskStateTracker
    assert "current_retaining_object" not in vars(KestrelTaskState)
    assert KestrelTaskState.current_retaining_object is TaskStateTracker.current_retaining_object


@pytest.mark.parametrize("completion_contact,reference,table,expected", [
    (True, True, False, True),
    (True, False, False, False),     # physical S2 alone (e.g. 213's thumb + index pinch) does not complete
    (False, False, False, True),     # geometry-only completion (below stage 10)
    (True, True, True, True),        # the hand on the table completes too (the user 11-26: no hold judges it)
    (True, False, True, False),
])
def test_a_contact_completion_needs_reference_possession(completion_contact, reference, table, expected):
    fake = SimpleNamespace(safety=SimpleNamespace(current_table_contacting=torch.tensor([table])),
                           current_reference_possession=torch.tensor([reference]),
                           episode_completion_contact=torch.tensor([completion_contact]))
    assert KestrelTaskState._success_support(fake).tolist() == [expected]


def test_the_contact_required_hold_counts_reference_possession_and_the_rest_of_the_lifecycle_physical_s2():
    from tests.kestrel.task.test_contract import fresh_lifecycle, lifecycle_tick
    state = fresh_lifecycle()
    for _ in range(60):  # physical S2 without the reference fingers
        lifecycle_tick(state, possession=True, success=False)
    assert state.grasp_established.item()                 # establishing / retaining: physical S2
    assert state.success_hold_steps_count.item() == 0     # the success gate: reference fingers
    assert not state.grasp_stable_latched.item()
    for _ in range(48):
        lifecycle_tick(state, possession=True, success=True)
    assert state.success_hold_steps_count.item() == 48
    assert state.grasp_stable_latched.item()
    state = fresh_lifecycle()
    for _ in range(48):  # a geometry-only completion ignores possession
        lifecycle_tick(state, required=False, possession=True, success=False)
    assert state.success_hold_steps_count.item() == 48
    with pytest.raises(ValueError, match="success gate's possession"):
        state.update(**{**_lifecycle_inputs(1), "success_possession": None})


def _lifecycle_inputs(n):
    b = lambda value: torch.full((n,), value, dtype=torch.bool)
    zero = torch.zeros(n)
    return dict(establishing_grasp=b(True), retaining_object=b(True), pose_within_tolerance=b(True),
                target_quality=zero, target_cost=zero, hand_quality=zero, hand_cost=zero,
                post_lift_clearance_cost=zero, target_pose_eligible=b(True), target_height_ready=b(True),
                contact_required=b(True), success_possession=b(True))


def test_credit_and_shaping_read_physical_s2_and_the_gates_read_reference_fingers():
    import inspect
    from manipulation.tasks.kestrel.task.mdp.observations import ContactMemoryContext
    # The tick's steps after its contact sample (the torch steps; the fused ones below).
    tick = inspect.getsource(KestrelTaskState._tick_after_contact)
    assert "possession = sample.possession" in tick  # follower, contact memory, lifecycle establishing / retaining
    # The lifecycle's success gate (stage 0's Contact certificate, the second reader, removed 11-23).
    assert tick.count("current_reference_possession") == 1
    # The success gate: the row's reference possession at every row (until 12-02 from the frozen stage 11 on (N8)
    # also the direction condition and, before C, the same-side rule).
    assert "identity_possession = self.current_reference_possession" in tick
    # The contact rows' old hold record reads identity S2 (Codex round 3 item 5).
    assert ("success_gate = torch.where(self.episode_contact_gate, self.current_identity_possession, "
            "identity_possession)" in tick)
    assert "success_possession=success_gate" in tick
    # The fused steps (tick_kernel.py) take the same gates: the success gate from identity possession (the kernel's
    # prologue), physical S2 for the rest.
    fused = inspect.getsource(KestrelTaskState._fused_tick_after_contact)
    assert "kernels.prologue(identity_possession, possession, self.current_identity_possession)" in fused
    assert "success_possession=success_gate" in fused
    assert "establishing_grasp=possession, retaining_object=possession" in fused
    # The best-so-far shaping (best_progress.py; the potentials until 11-27) reads the contact memory, which observes
    # physical S2, and no reference possession.
    from manipulation.tasks.kestrel.task.guidance import best_progress

    assert "reference_possession" not in inspect.getsource(best_progress)
    assert "memory.qualified" in inspect.getsource(best_progress.BestProgress.arguments)
    assert "observation(tracker.current_possession)" in inspect.getsource(ContactMemoryContext.__call__)
    # The fixed-final certificate (the episode metrics' snapshot at the event, A15 (3)): the boundary tick's reference
    # possession, the episode's own band's.
    assert "eligible &= reference_possession" in inspect.getsource(KestrelTaskState._fixed_final)
    assert "self._fixed_final(self.boundary_reference_possession, alt=alt)" in inspect.getsource(KestrelTaskState.ladder_step)



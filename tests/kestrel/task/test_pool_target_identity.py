"""The continuation pool's target identity never travels through the float32 state (11-17: the 1000-target formal run
restored a float32-rounded id at update 137 and the course of that time refused it). The state has no target column, a restore takes
the pool row's int64 target and requires it to be the episode's, the gates read exact ids, and an integer or boolean
field that float32 cannot hold exactly is refused before any merge."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from manipulation.robots.fr3_h22_geometry import FR3_FLANGE_BODY_NAME
from manipulation.tasks.kestrel.core.sensing.sensor_model import configure_training_sensors
from manipulation.tasks.kestrel.core.targets.target_set import load, resolve
from manipulation.tasks.kestrel.task.pool.runtime import ContinuationPool
from manipulation.tasks.kestrel.task.course.ladder import START_SOURCE_POOL, LadderState
from manipulation.tasks.kestrel.task.pool.sampling import ContinuationStates
from manipulation.tasks.kestrel.task.pool.state_codec import (
    EXCLUDED, OBJECT_SLOT_KEY, REBASED, STATE_COLUMNS, ContinuationStateCodec)
from tests.kestrel.fakes import attach_sensor_model

PILOT = "newton_pilot100x10_v3mass"


def _float32(value: int) -> int:
    return int(torch.tensor(value, dtype=torch.float64).to(torch.float32).to(torch.float64).item())


@pytest.fixture(scope="module")
def pilot_ids():
    return tuple(int(t) for t in load(PILOT).target_ids)


@pytest.fixture(scope="module")
def colliding(pilot_ids):
    """(id, the other valid id its float32 value equals) for the 1000-target set."""
    valid = set(pilot_ids)
    return [(t, _float32(t)) for t in pilot_ids if _float32(t) != t and _float32(t) in valid]


def test_the_1000_target_set_has_ids_float32_rounds_onto_other_ids(pilot_ids, colliding):
    # The measured defect: ids above 2^24, rounded ones, and rounded ones that land on another valid target.
    assert sum(t > 2 ** 24 for t in pilot_ids) == 930
    assert sum(_float32(t) != t for t in pilot_ids) == 857
    assert len(colliding) == 17
    assert _float32(20091125) == 20091124


def kestrel_state_env(goals, *, integer_fields=()):
    """A CPU double of the Kestrel environment with every bound, rebased and excluded field of the codec; the
    tracker's target ids ``goals`` are int64, ``integer_fields`` other int64 fields."""
    count = len(goals)
    origins = torch.tensor([[0.0, 0.0, 0.0], [100.0, -50.0, 0.0], [-30.0, 20.0, 3.0], [7.0, 7.0, 0.0]])[:count]

    class Asset:
        def __init__(self):
            self.data = SimpleNamespace(
                root_pose_w=torch.cat((origins + 0.2, torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(count, -1)), -1),
                root_vel_w=torch.arange(count * 6).view(count, 6).float(),
                joint_pos=torch.arange(count * 29).view(count, 29).float() / 10,
                joint_vel=torch.arange(count * 29).view(count, 29).float() / 20)

        def write_root_pose_to_sim_index(self, root_pose, env_ids, skip_forward=False):
            self.data.root_pose_w[env_ids] = root_pose

        def write_root_velocity_to_sim_index(self, root_velocity, env_ids, skip_forward=False):
            self.data.root_vel_w[env_ids] = root_velocity

        def write_joint_position_to_sim_index(self, position, env_ids):
            self.data.joint_pos[env_ids] = position

        def write_joint_velocity_to_sim_index(self, velocity, env_ids):
            self.data.joint_vel[env_ids] = velocity

    class Scene(dict):
        env_origins = origins.clone()

        def write_data_to_sim(self):
            pass

    tracker = SimpleNamespace(support_rule=True)
    groups = {'tracker': tracker, 'lifecycle': SimpleNamespace(), 'safety': SimpleNamespace(),
              'manager': SimpleNamespace()}
    for index, (key, shape) in enumerate(STATE_COLUMNS[6:]):
        group, name = key.split('.', 1)
        owner = groups.setdefault(group, SimpleNamespace())
        value = (torch.arange(count * math.prod(shape)).reshape(count, *shape).float() + index) / 23
        if name.endswith(('_valid', '_latched', '_ready')) or name == 'current_possession':
            value = torch.ones_like(value, dtype=torch.bool)
        if key in integer_fields:
            value = torch.arange(count * math.prod(shape)).reshape(count, *shape) + 3
        setattr(owner, name, value)
    for key in (*REBASED, *sorted(EXCLUDED)):
        group, name = key.split('.', 1)
        setattr(groups.setdefault(group, SimpleNamespace()), name, torch.ones(count))
    tracker.episode_goal_index = torch.tensor(goals, dtype=torch.long)
    tracker._episode_metrics_goal_index = tracker.episode_goal_index.clone()
    tracker.lifecycle = groups['lifecycle']
    tracker.safety = groups['safety']
    tracker.initial_object_z = origins[:, 2] + 0.15
    tracker.reference_contact_guidance = None
    tracker.refresh_target_cache = lambda env_ids=None: None
    tracker.refresh_seated = lambda env_ids: None
    # exp/way-potential-20261122: the stored-state node gate's term (every node at its place; test_hand_nodes.py).
    from tests.kestrel.conftest import _NeutralHandNodes

    tracker.hand_node_way = _NeutralHandNodes
    arm, hand = groups['arm'], groups['hand']
    hand.controller = groups['hand_controller']
    hand.controller._all_commands_initialized = True
    from manipulation.tasks.kestrel.core.control.actions import H22MITAction
    hand._fixed_feedforward_scale = torch.full((count, 22), 1.0e6)
    hand.validate_feedforward = lambda ids, feedforward, what: H22MITAction.validate_feedforward(
        hand, ids, feedforward, what=what)
    terms = {'task_state': tracker, 'arm': arm, 'hand': hand}
    manager = groups['manager']
    manager.get_term = terms.__getitem__
    manager.active_terms = list(terms)
    manager.total_action_dim = manager._action.shape[1]
    # The episode's lift command and the sensing model at the training settings (codec v9 / v10: their columns follow).
    tracker.lift = SimpleNamespace(goal_pose=torch.rand(count, 7, generator=torch.Generator().manual_seed(5)),
                                   grasp_height=torch.linspace(0.05, 0.3, count))
    rewards = {key.removeprefix('reward_'): owner for key, owner in groups.items() if key.startswith('reward_')}
    env = SimpleNamespace(
        num_envs=count, device='cpu', episode_length_buf=torch.full((count,), 17),
        scene=Scene(robot=Asset(), object=Asset()), sim=SimpleNamespace(forward=lambda: None), action_manager=manager,
        # The object catalog's live slots (codec v37's object column): each environment another object.
        _object_catalog=SimpleNamespace(global_env_object_index=torch.arange(count) + 7),
        event_manager=SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=SimpleNamespace())),
        reward_manager=SimpleNamespace(active_terms=list(rewards),
                                       get_term_cfg=lambda key: SimpleNamespace(func=rewards[key])))
    sensors = SimpleNamespace(end_effector_body_name=FR3_FLANGE_BODY_NAME)
    configure_training_sensors(SimpleNamespace(actions=SimpleNamespace(sensors=sensors)))
    terms['sensors'] = attach_sensor_model(env, hand, **vars(sensors))
    return env, tracker


# ------------------------------------------------------------------------------------------------- (a) the codec
def test_the_state_has_no_target_column_and_a_round_trip_keeps_the_exact_goal(colliding):
    rounded, other = colliding[0]
    goals = [rounded, 630093014, 111]
    env, tracker = kestrel_state_env(goals)
    codec = ContinuationStateCodec(env)
    # No target id column (the merge with main's M11), no episode hand reference (11-18), no H and its valid bit (11-28).
    assert 'tracker.episode_goal_index' not in codec.columns
    assert 'tracker.episode_hand_reference_rms_rad' not in codec.columns
    assert 'tracker.current_side_realized' in codec.columns
    assert not {'tracker.table_unloading_h', 'tracker.table_unloading_h_valid'} & set(codec.columns)
    assert 'tracker.episode_goal_index' in EXCLUDED
    assert all(name != 'tracker.episode_goal_index' for name, _ in STATE_COLUMNS)
    ids = torch.arange(len(goals))
    packed = codec.capture(ids)
    codec.check_exact_capture()
    # The reset of the new episodes already assigned the same targets; the restore writes no id.
    tracker._episode_metrics_goal_index[:] = -1
    codec.restore(ids, packed)
    assert tracker.episode_goal_index.tolist() == goals
    assert tracker._episode_metrics_goal_index.tolist() == goals
    # What the float32 column would have restored: another valid target's id.
    assert _float32(rounded) == other != rounded
    # The episode's lift command (codec v27, the goal pose since v39): the goal in the base's frame and z_grasp (the goal in
    # the world = the restored base times it; no start height column).
    lift = tracker.lift
    assert 'lift.object_start_height' not in codec.columns
    stored = [value.clone() for value in (lift.goal_pose, lift.grasp_height)]
    receivers = torch.tensor([2, 0, 1])
    for value in (lift.goal_pose, lift.grasp_height):
        value.zero_()
    codec.restore_lift_command(receivers, packed)
    assert torch.equal(lift.goal_pose[receivers], stored[0]) and torch.equal(lift.grasp_height[receivers], stored[1])
    # The object slot (codec v37): captured exactly from the catalog's live slots, never written back (a restore of
    # rows holding other slots leaves the catalog as it was; the runtime refuses such a row before the restore).
    slots = env._object_catalog.global_env_object_index
    assert torch.equal(packed[:, codec.columns[OBJECT_SLOT_KEY]].flatten(), slots.float())
    codec.restore(ids, packed[[2, 0, 1]])
    assert slots.tolist() == [7, 8, 9]


# ------------------------------------------------------------------------------------------------- (b) the guard
def _exact_keys(codec) -> set[str]:
    """The bound fields the frame gather checks for exactness (integer and boolean tensors: _frame_gather's ``exact``)."""
    return {key for key, (obj, name) in codec.bindings.items() if not getattr(obj, name).dtype.is_floating_point}


def test_an_integer_field_float32_cannot_hold_is_refused_by_name():
    fields = ('lifecycle.hold_steps', 'lifecycle.phase', 'safety.table_sustained_force_steps')
    env, tracker = kestrel_state_env([5, 6, 7], integer_fields=fields)
    codec = ContinuationStateCodec(env)
    assert set(fields) <= _exact_keys(codec)
    assert 'tracker.current_possession' in _exact_keys(codec), "booleans are checked as well"
    ids = torch.arange(3)
    codec.capture(ids)
    codec.check_exact_capture()  # small counters and flags survive
    tracker.lifecycle.phase[1] = 2 ** 24 + 1
    codec.capture(ids[1:2])
    with pytest.raises(ValueError, match=r'lifecycle\.phase') as error:
        codec.check_exact_capture()
    assert 'tracker.certificate_candidate_ticks' not in str(error.value)
    # 2^24 itself is exact; the flag stays raised once set (the pool stops at the next merge).
    env, tracker = kestrel_state_env([5, 6, 7], integer_fields=fields)
    codec = ContinuationStateCodec(env)
    tracker.safety.table_sustained_force_steps[:] = 2 ** 24
    codec.capture(ids)
    codec.check_exact_capture()


def test_mains_new_boolean_columns_are_guarded_too():
    """main's v6 columns (N8 direction validity, the side-realized bits) are booleans in {0, 1}: the
    guard checks them like every integer field; the loads and scores are floats."""
    env, tracker = kestrel_state_env([5, 6, 7])
    tracker.current_side_realized = torch.zeros(3, 5, dtype=torch.bool)
    codec = ContinuationStateCodec(env)
    new = {'tracker.current_direction_valid', 'tracker.current_side_realized'}
    assert new <= _exact_keys(codec)
    assert not {'tracker.current_finger_loads_n', 'tracker.current_direction_score'} & _exact_keys(codec)
    codec.capture(torch.arange(3))
    codec.check_exact_capture()


# ------------------------------------------------------------------------------------- (c) the gates' possession
@pytest.fixture(scope="module")
def pilot_tracker():
    from manipulation.tasks.kestrel.task.state.task_state import KestrelTaskState

    env = SimpleNamespace(cfg=SimpleNamespace(events=SimpleNamespace(reset_scene=SimpleNamespace(
        params={"target_set_path": str(resolve(PILOT)), "selected_target_ids": load(PILOT).target_ids}))))
    fake = SimpleNamespace(_fixed_reference_table=None, _fixed_reference_finger_mask=None, _env=env,
                           current_possession=torch.zeros(1, dtype=torch.bool))
    fake.reference_possession_of = lambda s, g, p: KestrelTaskState.reference_possession_of(fake, s, g, p)
    return fake


def test_stored_possession_reads_the_exact_large_target(pilot_tracker, colliding):
    """Every 5-finger signature for each colliding id: the exact id's reference fingers decide, not those of the
    target its float32 value names (which the old column decoded)."""
    signatures = torch.tensor([[(code >> finger) & 1 for finger in range(5)] for code in range(32)], dtype=torch.bool)
    # main's v6 side-realized bits next to the signature: read only where the semantics gates the judged level on the
    # side (the identity gates here; test_side_lift_gates.py has the side-realized ones).
    pilot_tracker.side_witness_mask = lambda level: torch.zeros_like(level, dtype=torch.bool)
    codec = SimpleNamespace(columns={"tracker.current_contact_signature": slice(0, 5),
                                     "tracker.current_possession": slice(5, 6),
                                     "tracker.current_side_realized": slice(6, 11)}, tracker=pilot_tracker)
    states = torch.cat((signatures.float(), torch.zeros(32, 1), torch.zeros(32, 5)), -1)
    differs = 0
    for exact, other in colliding:
        result = ContinuationStateCodec.stored_possession(codec, states, torch.full((32,), exact), torch.ones(32))
        own = pilot_tracker.reference_possession_of(signatures, torch.full((32,), exact), torch.zeros(32, dtype=torch.bool))
        wrong = pilot_tracker.reference_possession_of(signatures, torch.full((32,), other), torch.zeros(32, dtype=torch.bool))
        assert torch.equal(result, own)
        differs += int(not torch.equal(own, wrong))
    assert differs > 0, "some colliding pair has other reference fingers: the old decode changed the gate"


# ---------------------------------------------------------------------------- (d) plan_reset -> _apply_restores
def _aot_runtime(env, tracker, target_ids, codec):
    runtime = object.__new__(ContinuationPool)
    # Every lane continues from the pool (the configuration itself requires a share in (0, 1)).
    runtime.cfg = SimpleNamespace(original_reset_share=0.0)
    runtime.env, runtime.device, runtime.rank = env, torch.device('cpu'), 0
    runtime.target_ids = tuple(target_ids)
    runtime.state_codec = codec
    runtime._catalog = env._object_catalog
    runtime.pool = ContinuationStates(4, runtime.target_ids, state_width=codec.width, arena_rows=4 * len(target_ids))
    runtime._target_index = runtime.pool.index
    runtime.restore_row = torch.full((env.num_envs,), -1, dtype=torch.long)
    runtime.kind = torch.zeros(env.num_envs, dtype=torch.long)
    started = []
    from tests.kestrel.task.pool_fakes import LAYOUTS

    tracker.ladder = LadderState(env.num_envs, 'cpu', 12, LAYOUTS['T'])
    tracker.cfg = SimpleNamespace(palm_points='wrist')
    runtime._set_layout(tracker)
    runtime._restore_audit = torch.zeros(runtime.rows, 2, dtype=torch.float64)
    runtime._restore_requests = torch.zeros(2, dtype=torch.float64)

    def start_ladder(ids, source, donor_h=None):
        # The restore's ladder start: it reads the episodes' exact targets.
        started.append((ids.tolist(), source, tracker.episode_goal_index[ids].tolist()))
        tracker.ladder.start(ids, donor_h, source)
    tracker.start_ladder = start_ladder
    # No best-so-far ledger (best_progress.py): the restore installs none.
    tracker.best_progress = None
    tracker.refresh_target_cache = lambda env_ids=None: None
    tracker.refresh_seated = lambda env_ids: None
    return runtime, started


def test_plan_reset_then_restore_starts_the_rows_exact_large_targets(colliding):
    (first, first_other), (second, _) = colliding[0], colliding[1]
    targets = (first, second, first_other, 630093014)
    goals = [first, second, first_other, 630093014]
    env, tracker = kestrel_state_env(goals)
    seen = []
    tracker.reference_possession_of = lambda signature, goal_ids, physical: (
        seen.append(goal_ids.clone()), physical.to(torch.bool))[1]
    tracker.side_witness_mask = lambda level: torch.zeros_like(level, dtype=torch.bool)
    codec = ContinuationStateCodec(env)
    runtime, started = _aot_runtime(env, tracker, targets, codec)
    ids = torch.arange(4)
    states = codec.capture(ids)
    candidates = dict(states=states, errors=torch.full((4, 5), 1.0), target=torch.tensor(targets),
                      uid=torch.arange(1, 5), fingerprint=torch.arange(8).view(4, 2), recorded=torch.zeros(4, dtype=torch.long),
                      score=torch.zeros(4), donor_h=torch.ones(4, dtype=torch.long),
                      milestone=torch.zeros(4, dtype=torch.bool))
    runtime.pool.merge(candidates, update=0, max_age=10, min_rows=1)
    assert sorted(runtime.pool.target.tolist()) == sorted(targets)
    # A reset assigns the episodes their targets (the tracker's exact ids), then plans the restores.
    runtime.plan_reset(ids, torch.tensor(goals))
    assert (runtime.restore_row >= 0).all()
    runtime._apply_restores(ids)
    (started_ids, source, started_targets), = started
    assert source == START_SOURCE_POOL and started_targets == [goals[i] for i in started_ids]
    assert tracker.episode_goal_index.tolist() == goals
    # The defect's shape: a float32-rounded id that is another valid target (first -> first_other) would restore that
    # target silently; with the exact pool target the mismatch is refused and nothing is restored or started.
    tracker.episode_goal_index[0] = first_other
    runtime.plan_reset(ids[:1], torch.tensor([first]))
    with pytest.raises(RuntimeError, match='another target'):
        runtime._apply_restores(ids[:1])
    assert len(started) == 1
    assert _float32(630093014) not in targets
    # An environment that holds another object than the row's (the reset's swap did not install the target's object):
    # refused before anything moves.
    env._object_catalog.global_env_object_index[1] = 99
    runtime.plan_reset(ids[1:2], torch.tensor([second]))
    with pytest.raises(RuntimeError, match='another object'):
        runtime._apply_restores(ids[1:2])
    assert len(started) == 1 and env._object_catalog.global_env_object_index.tolist() == [7, 99, 9, 10]


# ------------------------------------------------------------------------------------------- (e) checkpoint schema
def test_schema_21_is_refused():
    from manipulation.tasks.kestrel.core.checkpoint import store
    from manipulation.tasks.kestrel.core.checkpoint.schema import INFOS_KEY, IncompatibleCheckpoint, read_header

    payload = store.payload({"actor_state_dict": {}, "critic_state_dict": {}, "optimizer_state_dict": {}}, 3,
                            "kestrel", {"shared": {}, "stage": {}, "training": {}},
                            {"target_sampler": {}}, [], {})
    assert read_header(payload).stage == "kestrel"
    payload["infos"][INFOS_KEY]["schema_version"] = 21
    with pytest.raises(IncompatibleCheckpoint, match="schema 21 checkpoints .* at commit 6121461f"):
        read_header(payload)

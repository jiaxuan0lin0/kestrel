"""Current checkpoint schemas, non-mutating refusals and artifact integrity."""
import copy
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.core.sensing.sensor_model import SensorModelActionCfg

from manipulation.tasks.kestrel.core import artifacts
from manipulation.tasks.kestrel.core.checkpoint import provenance, store
from manipulation.tasks.kestrel.core.checkpoint.schema import (
    INFOS_KEY,
    IncompatibleCheckpoint,
    json_compatible,
    read_header,
)
from manipulation.tasks.kestrel.core.checkpoint.shared_contract import (
    ACTION_DISTRIBUTION_CLASS,
    D2_ACTION_DISTRIBUTION_CLASS,
    contract_diff,
    validate_action_configuration,
    validate_actor_distribution,
)
from manipulation.tasks.kestrel.registry import register_gym_tasks
from tests.kestrel.core.test_runner_load_route import (
    _playback,
    _real_reset,
    make_runner,
)


def sample_payload(stage='contact_sapg'):
    return store.payload(
        {'actor_state_dict': {'weight': torch.arange(6).reshape(2, 3)}, 'critic_state_dict': {}, 'optimizer_state_dict': {}},
        17, stage, {'shared': {'action': 'sqrt'}, 'stage': {}, 'training': {}},
        {'target_sampler': {'target_ids': [1]}},
        [{'event': 'started', 'git': None, 'iteration': 0, 'source': None}], {'custom': {'kept': [1]}},
    )


def test_current_payload_round_trip_keeps_upstream_tensors_and_infos(tmp_path):
    original = sample_payload()
    path = tmp_path / 'model.pt'
    torch.save(original, path)
    loaded, header = store.read(path)
    assert header.stage == 'contact_sapg'
    assert loaded['iter'] == 17
    torch.testing.assert_close(loaded['actor_state_dict']['weight'], original['actor_state_dict']['weight'])
    assert loaded['infos']['custom'] == {'kept': [1]}
    infos = {'custom': {'kept': [2]}}
    tensor = original['actor_state_dict']['weight']
    built = store.payload({key: original[key] for key in ('actor_state_dict', 'critic_state_dict', 'optimizer_state_dict')},
                          4, 'contact_sapg', header.contract, header.state, header.provenance, infos)
    infos['custom']['kept'].append(3)
    assert built['infos']['custom']['kept'] == [2]
    assert built['actor_state_dict']['weight'] is tensor


def test_store_write_loads_what_torch_save_loads_in_page_sized_writes(tmp_path, monkeypatch):
    import os

    payload = {**sample_payload(), 'pool': {'states': torch.randn(5, 3 * store.WRITE_BYTES // 4 + 3),
                                            'uid': torch.arange(40, dtype=torch.int64)[::3],
                                            'half': torch.randn(4, 7).half(), 'empty': torch.zeros(0, 2)}}
    sizes, write = [], os.write
    monkeypatch.setattr(os, 'write', lambda fd, data: sizes.append(len(data)) or write(fd, data))
    store.write(payload, tmp_path / 'paged.pt')
    monkeypatch.undo()
    torch.save(payload, tmp_path / 'path.pt')
    assert max(sizes) <= store.WRITE_BYTES

    def leaves(value, where=''):
        if isinstance(value, torch.Tensor):
            yield where, (value.dtype, value.shape, value.stride(), value.contiguous().reshape(-1).view(torch.uint8).tolist())
        elif isinstance(value, dict):
            yield where, ('dict', list(value))
            for key, item in value.items():
                yield from leaves(item, f'{where}/{key}')
        elif isinstance(value, (list, tuple)):
            yield where, (type(value).__name__, len(value))
            for index, item in enumerate(value):
                yield from leaves(item, f'{where}[{index}]')
        else:
            yield where, (type(value).__name__, value)
    paged, path = (torch.load(tmp_path / name, weights_only=True) for name in ('paged.pt', 'path.pt'))
    assert list(leaves(paged)) == list(leaves(path)) == list(leaves(payload))


def test_an_interrupted_store_write_leaves_the_existing_checkpoint_intact(tmp_path, monkeypatch):
    """A save that fails mid-write (here the third page) keeps the previous checkpoint at its path, byte for byte, and
    leaves no temporary file; the next save replaces it."""
    import os

    path = tmp_path / 'model_100.pt'
    store.write(sample_payload(), path)
    before = path.read_bytes()
    big = {**sample_payload(), 'pool': {'states': torch.randn(8, store.WRITE_BYTES)}}
    calls, write = [0], os.write

    def failing(fd, data):
        calls[0] += 1
        if calls[0] == 3:
            raise OSError('injected write failure')
        return write(fd, data)
    monkeypatch.setattr(os, 'write', failing)
    # torch.save's archive writer reports the failed write as its own RuntimeError.
    with pytest.raises((OSError, RuntimeError)):
        store.write(big, path)
    monkeypatch.undo()
    assert path.read_bytes() == before and sorted(p.name for p in tmp_path.iterdir()) == ['model_100.pt']
    store.write(big, path)
    loaded, _ = store.read(path)
    assert torch.equal(loaded['pool']['states'], big['pool']['states'])


@pytest.mark.parametrize('value', [(1,), {1: 'bad'}, float('nan'), float('inf'), torch.tensor(1), object()])
def test_contract_rejects_non_json_values(value):
    assert not json_compatible(value)
    payload = sample_payload()
    payload['infos'][INFOS_KEY]['contract']['stage']['bad'] = value
    with pytest.raises(IncompatibleCheckpoint, match='JSON'):
        read_header(payload)


@pytest.mark.parametrize('mutation,match', [
    (lambda p: p.pop('actor_state_dict'), 'actor_state_dict'),
    (lambda p: p.update(iter=True), 'iter'),
    (lambda p: p['infos'].pop(INFOS_KEY), 'Unsupported checkpoint format'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=999), 'Unsupported checkpoint format'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=1), 'checkpoint-schema-v1'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=2), 'checkpoint-schema-v2'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=3), 'checkpoint-schema-v3'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=4), 'schema 4 checkpoints .* at commit 92f2a18'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=5), 'schema 5 checkpoints .* at commit 093fd44'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=6), 'schema 6 checkpoints .* at commit 68b0b9a'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=7), 'schema 7 checkpoints .* at commit fb7faae'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=8), 'schema 8 checkpoints .* at commit 65651b2'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=9), 'schema 9 checkpoints .* at commit 6446ec5'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=10), 'schema 10 checkpoints .* at commit 8e24031'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=11), 'schema 11 checkpoints .* at commit 9f5a109'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=12), 'schema 12 checkpoints .* at commit c5b84f1'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=13),
     'schema 13 checkpoints \\(the 20 Hz control rate, .* at commit d7718e5'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=14), 'schema 14 checkpoints .* at commit 9454510 \\(the 60 Hz'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=14), 'schema 14 checkpoints .* or 7620fb5 \\(the frozen'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=15), 'schema 15 checkpoints .* at commit aac2cea'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=16), 'schema 16 checkpoints .* at commit e2bb30e'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=17),
     'schema 17 checkpoints \\(the 60 Hz line with the actor.s std form, the hard-stop rejection and the SAPG actor.s '
     'identity at its LSTM input with the all-block memory bank, .* at commit e77ac52'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=18),
     'schema 18 checkpoints \\(AdjustOnTable without deterministic lanes, the other stages with them, .* at commit '
     'd8a64c0'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=19),
     'schema 19 checkpoints \\(two lines numbered independently\\) at commit 81d89a8 .* or e4a0687 \\(no stage with '
     'deterministic lanes'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=20),
     'schema 20 checkpoints \\(the actor.s std vector in the actor.s Adam group at the KL-adaptive rate, no std '
     'group\\) at commit 8e1a9f0 .* or a37cfce'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=21),
     'schema 21 checkpoints \\(the continuation pools. float32 state with the episode.s target id, rounded above '
     '2\\^24\\) at commit 6121461f'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=22),
     'schema 22 checkpoints \\(the AdjustOnTable hand calibrations at 256 samples, the 244th order statistic\\) at '
     'commit 5c557941'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=23),
     'schema 23 checkpoints \\(the 64-sample hand calibrations that discarded a target.s early holds when its stage-8 '
     'collection started\\) at commit 59fd4b39'),
    # The merge of main's M11 recipe and the 60 Hz baseline into schema 25 names both parents.
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=10), 'schema 10 checkpoints .* or f84faad1 \\(main.s M11 '
     'recipe at 20 Hz'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=24),
     'schema 24 checkpoints \\(the 60 Hz one-run baseline without M11, .* at commit 608b4e3a'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=25),
     'schema 25 checkpoints \\(the critic without the value normalization: .* at commit 74aa0c02'),
    (lambda p: p['infos'][INFOS_KEY].update(schema_version=True), 'Unsupported checkpoint format'),
    (lambda p: p['infos'][INFOS_KEY]['state'].pop('target_sampler'), 'target_sampler'),
    (lambda p: p['infos'][INFOS_KEY].update(provenance=[torch.tensor(1)]), 'provenance'),
])
def test_structural_refusals(mutation, match):
    payload = sample_payload()
    mutation(payload)
    with pytest.raises(IncompatibleCheckpoint, match=match):
        read_header(payload)


def test_a_stage_loads_only_its_own_checkpoints():
    header = read_header(sample_payload('contact_sapg'))
    with pytest.raises(IncompatibleCheckpoint, match="differs from 'kestrel'"):
        store.require_stage(header, 'kestrel')
    store.require_stage(header, 'contact_sapg')


def test_contract_diff_reports_one_sided_keys_and_longest_cfg_source():
    saved = {'stage': {'reward': {'weights': {'success': 7.5}, 'old': 1}}}
    live = {'stage': {'reward': {'weights': {'success': 15.0}, 'new': 2}}}
    sources = {'stage': 'env', 'stage.reward.weights': 'env.rewards'}
    differences = contract_diff(saved, live, sources)
    assert len(differences) == 3
    assert any('success' in row and 'cfg env.rewards' in row for row in differences)
    assert any('<missing>' in row and '.old' in row for row in differences)
    assert not contract_diff(saved, live, sources, skip=('stage.reward',))
    with pytest.raises(IncompatibleCheckpoint, match='success'):
        store.require_equal(saved, live, sources, what='contract')


def test_provenance_events_are_deterministic_and_do_not_mutate_input(monkeypatch):
    monkeypatch.setattr(provenance, 'git_revision', lambda: 'revision')
    assert provenance.started(0) == provenance.started(0)
    details = {'setting': {'from': 1, 'to': 2}}
    event = provenance.amended('model.pt', 7, details)
    details['setting']['to'] = 3
    assert event['amendments']['setting']['to'] == 2
    assert not {'created', 'time', 'timestamp'} & event.keys()
    assert json_compatible(event)


def test_artifact_embedded_and_sidecar_round_trip_and_tampering(tmp_path):
    payload = {'states': torch.arange(6, dtype=torch.float32).reshape(2, 3), 'rows': [1, 2]}
    digest = artifacts.content_digest(payload)
    assert digest == artifacts.content_digest(dict(reversed(list(payload.items()))))
    header = artifacts.ArtifactHeader('pose_pool/raw', digest, 'targets')
    path = artifacts.write_artifact(tmp_path / 'raw.pt', payload, header)
    loaded_header, loaded = artifacts.read_artifact(path, 'pose_pool/raw', target_set='targets')
    assert loaded_header == header
    torch.testing.assert_close(loaded['states'], payload['states'])
    artifacts.write_sidecar(tmp_path / 'pool', header)
    assert artifacts.read_sidecar(tmp_path / 'pool', 'pose_pool/raw', payload) == header
    with pytest.raises(ValueError, match='kind'):
        artifacts.read_artifact(path, 'pose_pool')
    with pytest.raises(ValueError, match='target_set'):
        artifacts.read_artifact(path, 'pose_pool/raw', target_set='other')
    saved = torch.load(path, weights_only=True)
    saved['states'][0, 0] += 1
    torch.save(saved, path)
    with pytest.raises(ValueError, match='digest'):
        artifacts.read_artifact(path, 'pose_pool/raw')


def test_importing_registry_imports_no_simulator_torch_or_gym():
    script = '''import sys
import manipulation.tasks.kestrel
import manipulation.tasks.kestrel.registry
assert not any(name.split('.')[0] in {'torch', 'gymnasium', 'isaaclab'} for name in sys.modules)
'''
    completed = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr


def _contract_runner(monkeypatch, extension):
    from types import SimpleNamespace

    from manipulation.tasks.kestrel.core.checkpoint import (
        shared_contract as module,
    )
    from manipulation.tasks.kestrel.core.checkpoint.shared_contract import (
        Built,
    )
    for name in ('hand_stops_contract', 'hand_feedforward_contract', 'hand_feedforward_scales_contract',
                 'arm_actuation_contract', 'dataset_objects_contract', 'control_rate_contract'):
        monkeypatch.setattr(module, name, lambda value, **options: {})
    monkeypatch.setattr(module, 'hand_control_cost_entries', lambda state, rewards: {})
    fields = ('hand_table_allowance_n', 'hand_table_sustained_limit_n', 'sustained_limit_window_s',
              'hand_table_instant_limit_n', 'hand_table_duration_cost_rate', 'hand_table_excess_force_cost_rate',
              'hand_table_max_cost_rate', 'object_table_press_allowance_n', 'object_table_press_cost_rate',
              'object_table_press_max_cost_rate', 'object_table_contact_force_n', 'table_surface_height_m')
    state = SimpleNamespace(**dict.fromkeys(fields, 1.), hand_object_sustained_limit_n=2.,
                            hand_object_instant_limit_n=3., potential_discount=.99,
                            table_force_ema_limit_n=None, table_force_ema_alpha=.1)
    from manipulation.tasks.kestrel.core.targets.target_set import resolve
    cfg = SimpleNamespace(actions=SimpleNamespace(task_state=state, hand=SimpleNamespace(coupled_side_soft_limits=False),
                                                  sensors=SensorModelActionCfg(asset_name='robot')),
                          rewards=None, global_target_ids=(1, 4),
                          events=SimpleNamespace(reset_scene=SimpleNamespace(params={
                              'target_set_path': str(resolve("dex_cube")), 'selected_target_ids': [1, 4]})))
    from isaaclab.managers import ObservationManager
    manager = object.__new__(ObservationManager)
    manager._group_obs_term_names = {'extra': ['values']}
    manager._group_obs_term_cfgs = {
        'extra': [SimpleNamespace(func=SimpleNamespace(COLUMNS=('a', 'b')))]}
    assert not hasattr(manager, 'get_term_cfg')
    from manipulation.tasks.kestrel.core.rl.model.model import FusedBlock
    model = SimpleNamespace(exploration_scale_group=None, policy_group='policy',
                            group_columns={'policy': (0, 174), 'extra': (174, 176)},
                            fused_blocks=(FusedBlock('policy', None, 0, 174, 'policy'),
                                          FusedBlock('extra', ((0, 2),), 174, 176, 'raw')))
    class Stage:
        build_model_input_contract = staticmethod(lambda runner: Built(extension, {'encodings': 'env.observations'}))
    runner = SimpleNamespace(task_env=SimpleNamespace(cfg=cfg, observation_manager=manager, physics_dt=1.0 / 240.0),
                             cfg={'obs_groups': {'actor': ['policy'], 'critic': ['policy', 'extra']}, 'clip_actions': None,
                                  'actor': {}},
                             alg=SimpleNamespace(actor=model, critic=model), _stage_runner=Stage)
    return module, runner


def test_stage_model_contract_extension_preserves_live_layout_and_rng(monkeypatch):
    module, runner = _contract_runner(monkeypatch, {'encodings': {'goal_progress': 'zero'},
                                                  'actor': {'std_scale': {'base': .25}},
                                                  'critic': {'noise_projection': {'width': 1}}})
    before = torch.get_rng_state().clone()
    built = module.shared_contract(runner)
    assert torch.equal(before, torch.get_rng_state())
    assert built.value['action']['entropy'] == module.FEEDFORWARD_ENTROPY_CONTRACT  # no distribution: the default
    # No object-shape or hand-object geometry group in this environment double: no record (no point cloud since 11-18).
    assert built.value['object_shape'] is None and built.value['hand_object_geometry'] is None
    assert 'point_cloud' not in built.value
    assert built.value['contact_surfaces']['force_aggregation'] == 'sum_mjwarp_contact_normal_force_per_distinct_finger'  # a0f74aa
    model = built.value['model_inputs']
    assert model['actor']['groups'] == ['policy']
    assert model['critic']['latent'][1] == {'block': 'extra', 'width': 2, 'columns': ['a', 'b']}
    assert model['actor']['std_scale'] == {'base': .25}
    assert model['critic']['noise_projection'] == {'width': 1}
    assert built.sources['model_inputs.encodings'] == 'env.observations'


@pytest.mark.parametrize('extension', [
    {}, {'encodings': {}, 'actor': {'groups': []}}, {'encodings': {}, 'critic': {'latent': []}},
    {'encodings': {}, 'unknown': 1}, {'encodings': []},
])
def test_stage_model_contract_extension_cannot_replace_generic_layout(monkeypatch, extension):
    module, runner = _contract_runner(monkeypatch, extension)
    with pytest.raises(ValueError):
        module.shared_contract(runner)


def test_shared_contract_records_term_normalization_without_changing_layout_or_rng(monkeypatch):
    module, runner = _contract_runner(monkeypatch, {'encodings': {}})
    runner.task_env.observation_manager._group_obs_term_cfgs['extra'] = [SimpleNamespace(
        func=SimpleNamespace(COLUMNS=('a', 'b'), NORMALIZATION='fixed_scales'))]
    before = torch.get_rng_state().clone()
    model = module.shared_contract(runner).value['model_inputs']
    assert torch.equal(before, torch.get_rng_state())
    assert model['critic']['latent'][1] == {
        'block': 'extra', 'width': 2, 'columns': ['a', 'b'], 'normalization': 'fixed_scales'}
    assert model['actor']['latent'] == [
        {'block': 'policy', 'width': 174, 'normalization': 'running_goal_error_aware'}]


@pytest.mark.parametrize('values', [
    ('fixed_scales', None), ('fixed_scales', 'other'), ('fixed_scales', 42), ('fixed_scales', []),
])
def test_shared_contract_refuses_inconsistent_group_normalization(monkeypatch, values):
    module, runner = _contract_runner(monkeypatch, {'encodings': {}})
    manager = runner.task_env.observation_manager
    manager.active_terms['extra'] = ['a', 'b']
    manager._group_obs_term_cfgs['extra'] = [
        SimpleNamespace(func=SimpleNamespace(COLUMNS=(name,), NORMALIZATION=value))
        for name, value in zip(('a', 'b'), values)]
    with pytest.raises(ValueError, match='normalization metadata.*inconsistent'):
        module.shared_contract(runner)


def test_shared_console_helpers_keep_nonfinite_and_width_semantics():
    from manipulation.tasks.kestrel.core.rl.metrics_console import (
        _number,
        _width,
    )
    assert [_number(value) for value in (None, float('nan'), float('inf'), -float('inf'), 1.234)] == [
        '--', 'NaN', '+Inf', '-Inf', '1.23']
    assert _number(.25, percent=True) == '25.0%'
    assert _width('A手') == 3


def test_resume_restores_target_sampling_and_continues_ema(tmp_path):
    original, _ = make_runner()
    original._reset_sampler = _real_reset((1, 2, 3), num_envs=4)
    old_sampler = original._reset_sampler._target_sampler
    old_sampler.update(torch.tensor([0, 0, 1, 2]), torch.tensor([True, False, True, False]))
    payload = store.payload({'actor_state_dict': {}, 'critic_state_dict': {}, 'optimizer_state_dict': {}}, 47,
                            original.STAGE_ID, original._contract, original.state_dict(), [], None)
    path = tmp_path/'model.pt'
    torch.save(payload, path)
    resumed, _ = make_runner()
    resumed._reset_sampler = _real_reset((1, 2, 3), num_envs=8)
    resumed.load(str(path))
    new_sampler = resumed._reset_sampler._target_sampler
    assert new_sampler.state_dict() == old_sampler.state_dict()
    assert resumed._reset_sampler._target_outcome_ready.shape == (8,)
    assert not resumed._reset_sampler._target_outcome_ready.any()
    assert resumed._reset_sampler._distributed_target_outcomes == []
    for sampler in (old_sampler, new_sampler):
        sampler.update(torch.tensor([0, 1, 2]), torch.tensor([False, True, True]))
    assert new_sampler.state_dict() == old_sampler.state_dict()


def test_trajectory_candidate_reset_state_is_rejected_before_loading_weights(tmp_path):
    runner, calls = make_runner()
    runner._reset_sampler = _real_reset()
    state = runner.state_dict()
    state['target_sampler'].update(schema='removed_trajectory_candidate_state', version=2, candidates=[])
    payload = store.payload({'actor_state_dict': {}, 'critic_state_dict': {}, 'optimizer_state_dict': {}}, 47,
                            runner.STAGE_ID, runner._contract, state, [], None)
    path = tmp_path/'model.pt'
    torch.save(payload, path)
    before = runner._reset_sampler.state_dict()
    with pytest.raises(ValueError, match='Reset sampling schema'):
        runner.load(str(path))
    assert calls == []
    assert runner._reset_sampler.state_dict() == before


def test_read_only_reset_never_records_target_outcomes():
    reset = _real_reset()
    reset._update_statistics = False
    def fail(name):
        pytest.fail('Read-only reset must not query an outcome')
    env = SimpleNamespace(reset_buf=torch.ones(4,dtype=torch.bool), episode_length_buf=torch.full((4,),12),
                          termination_manager=SimpleNamespace(get_term=fail))
    before = reset.state_dict()
    reset._record_target_outcomes(env, torch.tensor([0, 1]))
    assert reset.state_dict() == before
    assert torch.all(reset._target_sampler.outcomes == 0)


def _checkpoint_runner(stage='grasp'):
    """Real core save/load and ResetScene; the algorithm records actual weight mutations."""
    runner, calls = make_runner()
    runner.STAGE_ID = stage
    runner._reset_sampler = _real_reset()
    runner._initial_reset_state = runner._reset_sampler.state_dict()
    runner._contract['shared']['action'] = {'distribution': 'sqrt_gaussian', 'clip_actions': None,
                                           'entropy': 'gained_feedforward_map_entropy'}
    runner._contract['shared']['targets'] = {'ids': [1, 2]}
    runner.is_distributed = False
    runner.alg.weight = torch.tensor([1.])
    def save():
        return {'actor_state_dict': {'weight': runner.alg.weight.clone()},
                'critic_state_dict': {}, 'optimizer_state_dict': {}}
    def load(loaded, load_cfg, strict):
        calls.append(('weights', load_cfg, strict))
        runner.alg.weight.copy_(loaded['actor_state_dict']['weight'])
        return True
    runner.alg.save, runner.alg.load = save, load
    runner.build_contract = lambda: (copy.deepcopy(runner._contract), runner._contract_sources)
    runner.logger = SimpleNamespace(save_model=lambda path, iteration: None)
    return runner, calls


@pytest.mark.parametrize('change', ['version', 'bool_version', 'distribution', 'missing_distribution', 'stage'])
@pytest.mark.parametrize('source_stage', ['contact_sapg', 'grasp'])
def test_incompatible_action_checkpoint_rejected_before_any_weight_load(tmp_path, change, source_stage):
    source, _ = _checkpoint_runner(source_stage)
    source.alg.weight.fill_(42.)
    path = tmp_path / 'model.pt'
    source.save(str(path))
    payload = torch.load(path, weights_only=True)
    header = payload['infos'][INFOS_KEY]
    if change == 'version':
        header['schema_version'] = 25  # any schema but the live one (26)
    elif change == 'bool_version':
        header['schema_version'] = True
    elif change == 'distribution':
        header['contract']['shared']['action']['distribution'] = 'tanh_gaussian'
    elif change == 'missing_distribution':
        header['contract']['shared']['action'].pop('distribution')
    else:
        header['stage'] = 'unknown'
    torch.save(payload, path)
    resumed, calls = _checkpoint_runner(source_stage)
    before = copy.deepcopy(resumed.state_dict())
    with pytest.raises(IncompatibleCheckpoint):
        resumed.load(str(path))
    assert not any(isinstance(call, tuple) for call in calls)
    assert resumed.alg.weight.item() == 1.
    assert resumed.state_dict() == before
    assert resumed.current_learning_iteration == 0


def test_invalid_target_sampler_snapshot_rejected_before_loading_weights(tmp_path):
    original, _ = _checkpoint_runner()
    original.alg.weight.fill_(42.)
    path = tmp_path / 'model.pt'
    original.save(str(path))
    payload = torch.load(path, weights_only=True)
    payload['infos'][INFOS_KEY]['state']['target_sampler']['target_sampling']['success_ema'][0] = -1.
    torch.save(payload, path)
    resumed, calls = _checkpoint_runner()
    before = copy.deepcopy(resumed.state_dict())
    with pytest.raises(ValueError, match='invalid success statistics'):
        resumed.load(str(path))
    assert not any(isinstance(call, tuple) for call in calls)
    assert resumed.alg.weight.item() == 1.
    assert resumed.state_dict() == before


@pytest.mark.parametrize('source_stage', ['contact_sapg', 'grasp'])
def test_legacy_checkpoint_is_rejected_even_with_neighboring_yaml(tmp_path, source_stage):
    source, _ = _checkpoint_runner(source_stage)
    path = tmp_path / 'model.pt'
    # A foreign infos envelope and a neighboring config cannot supply the required schema-1 header.
    torch.save({**source.alg.save(), 'actor_state_dict': {'weight': torch.tensor([9.])}, 'iter': 23,
                'infos': {'foreign_format': {'version': 27, 'stage': source_stage}}}, path)
    params = tmp_path / 'params'
    params.mkdir()
    (params / 'env.yaml').write_text(f'stage: {source_stage}\n')
    (params / 'agent.yaml').write_text('algorithm:\n  learning_rate: 0.0003\n')
    resumed, calls = _checkpoint_runner(source_stage)
    before = copy.deepcopy(resumed.state_dict())
    with pytest.raises(IncompatibleCheckpoint, match='Unsupported checkpoint format'):
        resumed.load(str(path))
    assert calls == []
    assert resumed.alg.weight.item() == 1.
    assert resumed.current_learning_iteration == 0
    assert resumed.state_dict() == before


def test_playback_rejects_tanh_metadata_before_loading_actor(tmp_path, monkeypatch):
    runner, live, loaded, path, calls = _playback(tmp_path, monkeypatch)
    live['action'] = {'distribution': 'sqrt_gaussian'}
    loaded['infos'][INFOS_KEY]['contract']['shared']['action'] = {'distribution': 'tanh_gaussian'}
    torch.save(loaded, path)
    with pytest.raises(IncompatibleCheckpoint, match='action.distribution'):
        runner.load(str(path))
    assert calls == []


def test_playback_rejects_wrong_stage_before_loading_weights(tmp_path, monkeypatch):
    runner, _live, loaded, path, calls = _playback(tmp_path, monkeypatch)
    loaded['infos'][INFOS_KEY]['stage'] = 'contact_sapg'
    torch.save(loaded, path)
    with pytest.raises(IncompatibleCheckpoint, match='stage'):
        runner.load(str(path))
    assert calls == []


@pytest.mark.parametrize("change", ["rsl_rl.modules:GaussianDistribution", D2_ACTION_DISTRIBUTION_CLASS, "clipping", "missing"])
def test_action_configuration_rejects_incompatible_overrides(change):
    cfg = _action_train_cfg()
    if change == "clipping":
        cfg["clip_actions"] = 1.0
    elif change == "missing":
        cfg["actor"].pop("distribution_cfg")
    else:
        cfg["actor"]["distribution_cfg"]["class_name"] = change
    with pytest.raises(ValueError, match="requires SqrtGaussianDistribution"):
        validate_action_configuration(cfg)


def test_actor_distribution_must_match_declared_contract():
    with pytest.raises(TypeError, match="must use SqrtGaussianDistribution"):
        validate_actor_distribution(SimpleNamespace(distribution=object()))


def test_actual_environment_clipping_is_rejected_even_if_configuration_is_valid():
    with pytest.raises(ValueError, match="clip_actions=None"):
        validate_action_configuration(_action_train_cfg(), SimpleNamespace(clip_actions=1.0))


def _action_train_cfg():
    return {
        "actor": {"distribution_cfg": {"class_name": ACTION_DISTRIBUTION_CLASS}},
        "clip_actions": None,
    }


def test_play_launcher_routes_to_upstream_play_and_sets_read_only_overrides(monkeypatch):
    """--play hands the playback run (train._play, kit-less since 988fa85) the checkpoint and the read-only overrides;
    they resolve to a Kestrel configuration without curriculum and without target statistics updates."""
    from isaaclab.managers import CurriculumManager
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from train import train
    from tests.kestrel.core.test_devices import AOT, _main_command

    monkeypatch.setenv("PYTHONPATH", str(train.PROJECT_ROOT))
    command, options = _main_command(monkeypatch, "--play", "--checkpoint", "/tmp/model.pt")[0]
    assert command[command.index("--task") + 1] == AOT
    assert command[command.index("--checkpoint") + 1] == "/tmp/model.pt"
    assert "env.curriculum=null" in command
    assert "env.events.reset_scene.params.update_statistics=false" in command
    assert options == {"play": True, "actuation_probe": False, "amendments": None,
                       "log_dir_override": None, "cpu_threads": None, "startup_profile": None}
    register_gym_tasks()
    monkeypatch.setattr(sys, "argv", ["play-config-check", *[arg for arg in command if arg.startswith("env.")]])
    env_cfg, _ = resolve_task_config(AOT, "rsl_rl_cfg_entry_point")
    assert env_cfg.curriculum is None
    fake_env = SimpleNamespace(sim=SimpleNamespace(is_playing=lambda: True))
    assert CurriculumManager(env_cfg.curriculum, fake_env).active_terms == []
    assert env_cfg.events.reset_scene.params["update_statistics"] is False

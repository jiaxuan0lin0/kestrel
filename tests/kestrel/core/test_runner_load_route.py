"""The actual runner routes reads, validates state and restores it in a stable order."""
import copy
import io
from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch

from manipulation.tasks.kestrel.core.checkpoint import store
from manipulation.tasks.kestrel.core.checkpoint.schema import (
    INFOS_KEY,
    IncompatibleCheckpoint,
)
from manipulation.tasks.kestrel.core.rl.runner import StageRunner


class _Sampler:
    def __init__(self, calls):
        self.calls = calls
        self.value = {'value': 1}

    def state_dict(self):
        return copy.deepcopy(self.value)

    def validate_state_dict(self, state):
        self.calls.append('validate_sampler')
        if set(state) != {'value'} or type(state['value']) is not int:
            raise ValueError('invalid sampler')

    def load_state_dict(self, state):
        self.calls.append('load_sampler')
        self.value = copy.deepcopy(state)


class _Algorithm:
    def __init__(self, calls):
        self.calls = calls
        self.actor = object()

    def load(self, loaded, load_cfg, strict):
        self.calls.append(('weights', load_cfg, strict))
        return True


class _Runner(StageRunner):
    STAGE_ID = 'destination'


def make_runner():
    runner = _Runner.__new__(_Runner)
    calls = []
    runner._amendments = {}
    runner._amendment_details = {}
    runner._reset_sampler = _Sampler(calls)
    runner._initial_reset_state = runner._reset_sampler.state_dict()
    runner._initial_stage_state = None
    runner.alg = _Algorithm(calls)
    runner._distributed_state = SimpleNamespace(rebase=lambda: calls.append('rebase'))
    runner.current_learning_iteration = 0
    runner._contract = {'shared': {'exploration': {}}, 'stage': {'setting': 2}, 'training': {}}
    runner._contract_sources = {'stage.setting': 'env.setting'}
    runner._provenance = []
    return runner, calls


def save_input(path, runner, stage='destination'):
    state = runner.state_dict()
    state['target_sampler']['value'] = 9
    payload = store.payload({'actor_state_dict': {}, 'critic_state_dict': {}, 'optimizer_state_dict': {}}, 47,
                            stage, runner._contract, state, [], {'extra': 5})
    torch.save(payload, path)
    return payload


def test_resume_validates_then_loads_weights_sampler_and_rebases(tmp_path):
    runner, calls = make_runner()
    path = tmp_path / 'model.pt'
    save_input(path, runner)
    infos = runner.load(str(path))
    assert calls == ['validate_sampler', ('weights', None, True), 'load_sampler', 'rebase']
    assert runner._reset_sampler.value == {'value': 9}
    assert runner.current_learning_iteration == 47 and infos['extra'] == 5
    assert runner._provenance[-1]['event'] == 'resumed'


def test_a_resume_goes_on_after_the_checkpoints_iteration_and_never_saves_over_it(tmp_path):
    """model_100.pt holds iteration 100 completed: the resumed run (rsl_rl's own loop) logs and saves 101, 102, 103 and
    neither repeats 100 nor saves over model_100.pt (save interval 100); the continued TensorBoard log purges from 101."""
    runner, _ = make_runner()
    path = tmp_path / 'model_100.pt'
    payload = save_input(path, runner)
    payload['iter'] = 100
    torch.save(payload, path)
    runner.load(str(path))
    assert runner.current_learning_iteration == 100
    logged, saved = [], []
    observations = torch.zeros(1, 1)
    runner.device, runner.is_distributed, runner._continue_log = 'cpu', False, True
    runner.cfg = {'num_steps_per_env': 1, 'check_for_nan': False, 'save_interval': 100, 'algorithm': {'rnd_cfg': None}}
    runner.env = SimpleNamespace(device='cpu', get_observations=lambda: observations,
                                 step=lambda actions: (observations, torch.zeros(1), torch.zeros(1), {}))
    alg = runner.alg
    alg.train_mode = lambda: None
    alg.act = lambda obs: torch.zeros(1, 1)
    alg.process_env_step = lambda *args: None
    alg.compute_returns = lambda obs: None
    alg.update = lambda: {}
    alg.learning_rate = 0.0
    alg.get_policy = lambda: SimpleNamespace(output_std=torch.ones(1))
    runner.logger = SimpleNamespace(purge_step=None, writer=object(), log_dir=str(tmp_path),
                                    init_logging_writer=lambda: None, stop_logging_writer=lambda: None,
                                    process_env_step=lambda *args: None, log=lambda **kwargs: logged.append(kwargs['it']))
    runner.save = lambda target, infos=None: saved.append(target.rsplit('/', 1)[-1])
    StageRunner.learn(runner, 3)
    assert runner.logger.purge_step == 101 and logged == [101, 102, 103] and saved == ['model_103.pt']


@pytest.mark.parametrize('change', ['stage', 'contract', 'sampler', 'section'])
def test_invalid_resume_refuses_before_weight_or_component_writes(tmp_path, change):
    runner, calls = make_runner()
    path = tmp_path / 'model.pt'
    payload = save_input(path, runner)
    header = payload['infos'][INFOS_KEY]
    if change == 'stage':
        header['stage'] = 'source'
    elif change == 'contract':
        header['contract']['stage']['setting'] = 3
    elif change == 'sampler':
        header['state']['target_sampler']['value'] = 'bad'
    else:
        # A state section this run does not hold (a schema-189 checkpoint's smoothness section, say).
        header['state']['hand_command_smoothness'] = {'updates': 3}
    torch.save(payload, path)
    with pytest.raises(ValueError):
        runner.load(str(path))
    assert not any(isinstance(call, tuple) or call.startswith('load_') for call in calls)
    assert runner.current_learning_iteration == 0
    assert runner._reset_sampler.value == {'value': 1}


def _sapg_runner(monkeypatch):
    """A route runner whose algorithm carries a real SAPG update and a real D2 split teacher on the SAPG D2 actor
    (core/rl/sapg.py, core/rl/split_teacher.py)."""
    import manipulation.tasks.kestrel.core.rl.model.model as models
    from manipulation.tasks.kestrel.core.rl import sapg
    from manipulation.tasks.kestrel.core.rl.split_teacher import SplitTeacher
    from tests.kestrel.core.test_sapg_identity import sapg_models
    
    config = sapg.SapgConfig()
    actor, _ = sapg_models(config)
    runner, calls = make_runner()
    runner._sapg = config
    host = SimpleNamespace(entropy_coef=1.0, normalize_advantage_per_mini_batch=False, actor_loss_mask=None,
                           device='cpu', actor=actor, value_loss_coef=1.0,
                           storage=SimpleNamespace(num_transitions_per_env=16))
    runner.alg.sapg = sapg.LeaderFollowerUpdate(host, sapg.BlockLayout(8, config, 'cpu'),
                                                distributed=False)
    runner.alg.split_teacher = SplitTeacher(actor)
    return runner, calls


def _stepped_teacher(teacher):
    for parameter in teacher.parameters:
        parameter.grad = torch.full_like(parameter, 0.1)
    teacher.optimizer.step()
    return teacher.state_dict()


def test_a_resume_keeps_the_split_teacher_adam_and_restores_the_sapg_state(tmp_path, monkeypatch):
    source, _ = _sapg_runner(monkeypatch)
    saved_teacher = _stepped_teacher(source.alg.split_teacher)
    source.alg.sapg.updates = 17
    path = tmp_path / 'source.pt'
    save_input(path, source)
    runner, calls = _sapg_runner(monkeypatch)
    runner.load(str(path))
    live = runner.alg.split_teacher.optimizer.state_dict()
    assert live['state'] and set(live['state']) == set(saved_teacher['optimizer']['state'])
    for index, moments in saved_teacher['optimizer']['state'].items():
        for name, value in moments.items():
            torch.testing.assert_close(live['state'][index][name], value)
    # A resume continues the SAPG update count.
    assert runner.alg.sapg.updates == 17


def test_a_resume_with_another_sapg_contract_is_refused(tmp_path, monkeypatch):
    source, _ = _sapg_runner(monkeypatch)
    path = tmp_path / 'model.pt'
    payload = save_input(path, source)
    state = payload['infos'][INFOS_KEY]['state']['sapg']
    state['contract'] = {**state['contract'], 'follower_kl_budget': [0.075] * 3}
    state['follower_kl_coef'] = [1.0] * 4
    torch.save(payload, path)
    runner, _ = _sapg_runner(monkeypatch)
    with pytest.raises(ValueError, match='not trained with this SAPG configuration'):
        runner.load(str(path))


def test_fresh_state_is_an_independent_construction_snapshot():
    runner, _ = make_runner()
    first = runner.fresh_state()
    first['target_sampler']['value'] = 12
    assert runner.fresh_state()['target_sampler'] == {'value': 1}


def test_resume_records_only_the_applied_amendment_details(tmp_path):
    runner, _calls = make_runner()
    path = tmp_path / 'model.pt'
    save_input(path, runner)
    runner._amendments = {'course.level': .5}
    runner._amendment_details = {'stale': {'from': 0, 'to': 1}}
    def apply(state, amendments):
        assert runner._amendment_details == {}
        runner._amendment_details = {'course.level': {'from': .25, 'to': .5}}
    runner.load_state = apply
    runner.load(str(path))
    assert runner._provenance[-1]['event'] == 'amended'
    assert runner._provenance[-1]['amendments'] == {'course.level': {'from': .25, 'to': .5}}


@pytest.mark.parametrize('details', [{}, {'course.level': .5}, {'course.level': {'to': .5}}])
def test_an_amendment_without_complete_audit_details_is_refused(tmp_path, details):
    runner, _calls = make_runner()
    path = tmp_path / 'model.pt'
    save_input(path, runner)
    runner._amendments = {'course.level': .5}
    runner.load_state = lambda state, amendments: setattr(runner, '_amendment_details', details)
    with pytest.raises(RuntimeError, match='provenance details'):
        runner.load(str(path))
    assert not any(event['event'] == 'amended' for event in runner._provenance)


def _playback(tmp_path, monkeypatch):
    from manipulation.tasks.kestrel.core.checkpoint.shared_contract import (
        Built,
    )
    from manipulation.tasks.kestrel.core.rl import playback as module
    # Every shared contract holds the catalog entries (shared_contract.CATALOG_ENTRIES; None without an object catalog).
    common = {'exploration': {}, 'targets': {'ids': [1, 2]}, 'hand_actuation': {'gain': 1},
              'base_actuation': {'gain': 2}, 'objects': None, 'object_shape': None, 'hand_object_geometry': None,
              'sensor_model': {'object_frame': {'random': True, 'size_error': 0.1}}}
    live = copy.deepcopy(common)
    calls = []
    class Stage:
        STAGE_ID = 'destination'
        build_stage_contract = staticmethod(lambda runner: Built({'setting': 2}, {}))
        prepare_playback_state = staticmethod(lambda runner: calls.append(('prepare',)))
        apply_playback_state = staticmethod(lambda runner: calls.append(('apply',)))
    runner = module.PlaybackRunner.__new__(module.PlaybackRunner)
    runner._stage_runner = Stage
    runner._actuation_probe, runner.actuation_probe = False, None
    runner.device = 'cpu'
    runner.alg = _Algorithm(calls)
    monkeypatch.setattr(module, 'shared_contract', lambda runner: Built(live, {}))
    loaded = store.payload({'actor_state_dict': {}, 'critic_state_dict': {}, 'optimizer_state_dict': {}}, 47,
                           'destination', {'shared': common, 'stage': {'setting': 2}, 'training': {}},
                           {'target_sampler': {}}, [], None)
    path = tmp_path / 'model.pt'
    torch.save(loaded, path)
    return runner, live, loaded, path, calls


def test_playback_prepares_then_loads_only_the_actor_and_applies(tmp_path, monkeypatch):
    runner, live, _loaded, path, calls = _playback(tmp_path, monkeypatch)
    live['targets']['ids'] = [2]
    runner.load(str(path), {'optimizer': True})
    assert calls == [('prepare',), ('weights', {'actor': True}, True), ('apply',)]
    with pytest.raises(RuntimeError, match='does not save'):
        runner.save(str(path))


@pytest.mark.parametrize('difference', ['stage', 'targets', 'stage_contract', 'actuation'])
def test_playback_refuses_incompatible_inputs_before_any_state_write(tmp_path, monkeypatch, difference):
    runner, live, loaded, path, calls = _playback(tmp_path, monkeypatch)
    if difference == 'stage':
        loaded['infos'][INFOS_KEY]['stage'] = 'source'
        torch.save(loaded, path)
    elif difference == 'targets':
        live['targets']['ids'] = [4]
    elif difference == 'stage_contract':
        loaded['infos'][INFOS_KEY]['contract']['stage']['setting'] = 3
        torch.save(loaded, path)
    else:
        live['hand_actuation']['gain'] = 2
    with pytest.raises(IncompatibleCheckpoint):
        runner.load(str(path))
    assert calls == []


def test_playback_probe_records_explicit_actuation_change(tmp_path, monkeypatch):
    runner, live, _loaded, path, _calls = _playback(tmp_path, monkeypatch)
    runner._actuation_probe = True
    live['hand_actuation']['gain'] = 2
    runner.load(str(path))
    assert runner.actuation_probe == {'hand_actuation': {'trained': {'gain': 1}, 'played': {'gain': 2}}}


def test_playback_in_the_recorded_axes_is_said_and_another_frame_error_is_refused(tmp_path, monkeypatch, capsys):
    runner, live, _loaded, path, _calls = _playback(tmp_path, monkeypatch)
    live['sensor_model']['object_frame']['random'] = False
    runner.load(str(path))
    assert 'sees the objects in the recorded axes' in capsys.readouterr().out
    live['sensor_model']['object_frame']['size_error'] = 0.2
    with pytest.raises(IncompatibleCheckpoint):
        runner.load(str(path))


@pytest.mark.parametrize('probe', [False, True])
def test_playback_prints_no_probe_for_a_difference_only_in_a_skipped_field(tmp_path, monkeypatch, capsys, probe):
    """Training's table-height range against playback's dh = 0 is skipped by design: no probe record, no line; a field
    outside it is an intervention, printed under its own group."""
    runner, live, loaded, path, _calls = _playback(tmp_path, monkeypatch)
    runner._actuation_probe = probe
    loaded['infos'][INFOS_KEY]['contract']['shared']['base_actuation'] = {
        'gain': 2, 'cell': {'table_height_shift_m': {'uniform_half_range': 0.01}}}
    torch.save(loaded, path)
    live['base_actuation'] = {'gain': 2, 'cell': {'table_height_shift_m': {'uniform_half_range': 0.0}}}
    runner.load(str(path))
    assert runner.actuation_probe is None and 'Intervention' not in capsys.readouterr().out
    if probe:
        live['base_actuation']['gain'] = 3
        runner.load(str(path))
        out = capsys.readouterr().out
        assert 'Intervention probe, base_actuation differs from training' in out and 'hand_actuation' not in out
        assert list(runner.actuation_probe) == ['base_actuation']


def test_constructor_keeps_snapshots_hooks_and_rng_draw_positions(monkeypatch):
    from rsl_rl.runners import OnPolicyRunner

    from manipulation.tasks.kestrel.core.mdp import reset
    from manipulation.tasks.kestrel.core.rl import runner as module
    from manipulation.tasks.kestrel.core.rl.model import model as models
    calls, draws = [], []
    def record(name):
        def operation(*args, **kwargs):
            calls.append(name)
        return operation
    for name in ('validate_action_configuration', 'apply_hand_feedforward_observation_groups',
                 'apply_fingertip_error_group', 'validate_hand_feedforward_discard_term',
                 'validate_hand_feedforward_fight_term', 'validate_actor_distribution'):
        monkeypatch.setattr(module, name, record(name))
    monkeypatch.setattr(reset, 'ResetScene', _Sampler)
    sampler = _Sampler(calls)
    env = SimpleNamespace(num_envs=8)
    env.unwrapped = SimpleNamespace(
        num_envs=8,
        cfg=SimpleNamespace(actions=SimpleNamespace(task_state=object()), observations=object(),
                            global_target_ids=(1,),
                            events=SimpleNamespace(reset_scene=SimpleNamespace(params={'selected_target_ids': [1]})),
                            scene=SimpleNamespace(num_envs=8)),
        event_manager=SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=sampler)),
        termination_manager=SimpleNamespace(active_terms=[]),
    )
    class Recording(StageRunner):
        STAGE_ID = 'recording'
        def validate_train_cfg(self, cfg): calls.append('stage_validate')
        def before_algorithm(self, cfg):
            calls.append('before_algorithm')
            self.stage_value = {'value': 3}
        def stage_state(self):
            calls.append('stage_snapshot')
            return self.stage_value
        def configure_logger(self): calls.append('logger')
        def build_stage_runtime(self, cfg):
            calls.append('build_stage_runtime')
            draws.append(torch.rand(3))
        def build_contract(self):
            calls.append('contract')
            return {'shared': {}, 'stage': {}, 'training': {}}, {}
        def print_lanes(self): calls.append('print_lanes')
    def algorithm_init(self, env, cfg, log_dir, device):
        calls.append('algorithm')
        draws.append(torch.rand(3))
        self.cfg, self.device = cfg, device
        self.is_distributed, self.gpu_world_size, self.gpu_global_rank = False, 1, 0
        self.alg = SimpleNamespace(actor=SimpleNamespace(exploration_scale_group=None, exploration_scale_role=None),
                                   critic=SimpleNamespace(), learning_rate_summary=lambda: "the groups' rates",
                                   bind_bounds_loss=lambda task_env: calls.append('bind_bounds_loss'))
        self.logger = SimpleNamespace()
    monkeypatch.setattr(OnPolicyRunner, '__init__', algorithm_init)
    # The model arguments of both roles (agent.<role>_mlp_head writes each role's head, heads.apply_mlp_heads).
    cfg = {'num_steps_per_env': 2, 'target_metrics_interval': 1, 'actor': {}, 'critic': {}}
    torch.manual_seed(41)
    expected = [torch.rand(3), torch.rand(3)]
    torch.manual_seed(41)
    runner = Recording(env, cfg)
    assert runner._loading_contract is None
    assert all(torch.equal(a, b) for a, b in zip(draws, expected))
    assert calls == ['validate_action_configuration', 'apply_hand_feedforward_observation_groups',
                     'apply_fingertip_error_group', 'stage_validate',
                     'validate_hand_feedforward_discard_term', 'validate_hand_feedforward_fight_term',
                     'before_algorithm', 'stage_snapshot', 'algorithm', 'validate_actor_distribution',
                     'logger', 'build_stage_runtime', 'bind_bounds_loss', 'contract', 'print_lanes']
    sampler.value['value'] = 99
    runner.stage_value['value'] = 99
    assert runner._initial_reset_state == {'value': 1}
    assert runner._initial_stage_state == {'value': 3}


def test_constructor_amendment_refusal_precedes_environment_access():
    class Amended(StageRunner):
        STAGE_ID = 'destination'
        RESUME_AMENDMENTS: ClassVar[dict] = {'course.level': float}
    with pytest.raises(ValueError, match='Unsupported amendments'):
        Amended(None, {}, amendments={'unknown': 'x'})


def test_save_uses_upstream_payload_and_the_given_path(tmp_path):
    runner, calls = make_runner()
    runner.is_distributed, runner.gpu_global_rank = False, 0
    runner.current_learning_iteration = 19
    runner.build_contract = lambda: (copy.deepcopy(runner._contract), runner._contract_sources)
    runner.alg.save = lambda: {'actor_state_dict': {'w': torch.tensor([2.])}, 'critic_state_dict': {},
                               'optimizer_state_dict': {}}
    runner.logger = SimpleNamespace(save_model=lambda path, iteration: calls.append(('save_model', path, iteration)))
    path = str(tmp_path/'model.pt')
    runner.save(path, {'extra': {'kept': True}})
    loaded, header = store.read(path)
    assert loaded['iter'] == 19 and loaded['infos']['extra'] == {'kept': True}
    assert header.contract == runner._contract and header.stage == 'destination'
    assert torch.equal(loaded['actor_state_dict']['w'], torch.tensor([2.]))
    assert not list(tmp_path.glob('*.tmp'))


def test_save_writes_the_setup_contract_without_rebuilding_it(tmp_path):
    runner, _ = make_runner()
    runner.is_distributed, runner.gpu_global_rank = False, 0
    setup = copy.deepcopy(runner._contract)

    def rebuild():
        raise AssertionError('a save rebuilt the contract')

    runner.build_contract = rebuild
    runner.alg.save = lambda: {'actor_state_dict': {}, 'critic_state_dict': {}, 'optimizer_state_dict': {}}
    runner.logger = SimpleNamespace(save_model=lambda path, iteration: None)
    for name in ('first.pt', 'second.pt'):
        runner.save(str(tmp_path/name))
        loaded, header = store.read(tmp_path/name)
        saved = loaded['infos'][INFOS_KEY]['contract']
        assert header.contract == saved == setup and saved is not runner._contract
        # The saved contract's bytes are the setup contract's.
        first, second = io.BytesIO(), io.BytesIO()
        torch.save(saved, first)
        torch.save(setup, second)
        assert first.getvalue() == second.getvalue()


def _real_reset(target_ids=(1, 2), num_envs=4):
    from manipulation.tasks.kestrel.core.mdp.reset import ResetScene
    from manipulation.tasks.kestrel.core.targets.target_sampling import (
        FailureWeightedTargetSampler,
    )
    reset = ResetScene.__new__(ResetScene)
    reset._selected_target_ids = target_ids
    reset._target_sampler = FailureWeightedTargetSampler(target_ids, 'cpu')
    reset._target_outcome_ready = torch.ones(num_envs, dtype=torch.bool)
    reset._distributed_target_outcomes = [(1, torch.tensor([0]), torch.tensor([True]))]
    return reset


def _saved_contract_context_input(tmp_path, source='deterministic'):
    runner, calls = make_runner()
    runner._contract['training'] = {'marker': {'value': source}}
    runner._contract['shared']['nested'] = {'rows': [{'value': 1}]}
    runner._amendments = {'marker.value': 'amended'}
    runner.alg.weight = torch.tensor([1.])
    original_load = runner.alg.load
    def load_weights(loaded, load_cfg, strict):
        runner.alg.weight.fill_(42.)
        return original_load(loaded, load_cfg, strict)
    runner.alg.load = load_weights
    path = tmp_path / 'context.pt'
    payload = save_input(path, runner)
    return runner, calls, path


@pytest.mark.parametrize('source', ['deterministic', 'stochastic'])
def test_saved_contract_context_is_readonly_isolated_and_available_to_both_hooks(tmp_path, monkeypatch, source):
    runner, calls, path = _saved_contract_context_input(tmp_path, source)
    retained, reads = [], []
    original_read = store.read
    def read(*args, **kwargs):
        assert runner._loading_contract is None
        loaded, header = original_read(*args, **kwargs)
        reads.append((loaded, SimpleNamespace(contract=loaded['infos'][INFOS_KEY]['contract'])))
        return loaded, header
    monkeypatch.setattr(store, 'read', read)
    def validate(state, amendments):
        context = runner._loading_contract
        retained.append(context)
        assert context['training']['marker']['value'] == source
        assert context is not reads[0][1].contract
        assert context['shared']['nested'] is not reads[0][1].contract['shared']['nested']
        with pytest.raises(TypeError):
            context['training']['marker']['value'] = 'changed'
        with pytest.raises(TypeError):
            context['shared']['nested']['rows'][0]['value'] = 9
        with pytest.raises(TypeError):
            context['shared']['nested']['rows'][0] = {'value': 9}
        StageRunner.validate_state(runner, state, amendments)
    def apply(state, amendments):
        assert runner._loading_contract is retained[0]
        StageRunner.load_state(runner, state, amendments)
        runner._amendment_details = {'marker.value': {
            'from': runner._loading_contract['training']['marker']['value'], 'to': 'amended'}}
    runner.validate_state, runner.load_state = validate, apply
    runner.load(str(path))
    assert len(reads) == 1
    assert runner._loading_contract is None
    assert calls == ['validate_sampler', ('weights', None, True), 'load_sampler', 'rebase']
    assert runner.alg.weight.item() == 42.
    assert runner._provenance[-1]['amendments']['marker.value'] == {'from': source, 'to': 'amended'}
    assert reads[0][1].contract['shared']['nested'] == {'rows': [{'value': 1}]}
    # The snapshot does not retain any mutable dictionaries/lists from the reader's header.
    reads[0][1].contract['shared']['nested']['rows'][0]['value'] = 10
    assert retained[0]['shared']['nested']['rows'][0]['value'] == 1


@pytest.mark.parametrize('failure', ['validation', 'algorithm', 'state'])
def test_saved_contract_context_clears_on_every_hook_failure(tmp_path, failure):
    runner, calls, path = _saved_contract_context_input(tmp_path)
    runner._amendment_details = {'stale': {'from': 1, 'to': 2}}
    before_contract = copy.deepcopy(runner._contract)
    before_state = copy.deepcopy(runner.state_dict())
    original_file = path.read_bytes()
    def fail(*args, **kwargs):
        assert runner._loading_contract['training']['marker']['value'] == 'deterministic'
        assert runner._amendment_details == {}
        runner._amendment_details = {'partial': {'from': 3, 'to': 4}}
        raise RuntimeError('controlled load failure')
    if failure == 'validation':
        runner.validate_state = fail
    elif failure == 'algorithm':
        runner.alg.load = fail
    else:
        runner.load_state = fail
    with pytest.raises(RuntimeError, match='controlled load failure'):
        runner.load(str(path))
    assert runner._loading_contract is None
    assert runner._contract == before_contract
    assert runner._amendment_details == {}
    assert path.read_bytes() == original_file
    if failure in ('validation', 'algorithm'):
        assert runner.state_dict() == before_state
        assert runner.alg.weight.item() == 1.
        assert runner.current_learning_iteration == 0
        assert not any(isinstance(call, tuple) or call.startswith('load_') for call in calls)


def test_repeated_plain_loads_never_reuse_a_saved_contract_context(tmp_path, monkeypatch):
    runner, _calls = make_runner()
    observed, reads = [], []
    original_read = store.read
    def read(*args, **kwargs):
        assert runner._loading_contract is None
        assert runner._amendment_details == {}
        reads.append(args[0])
        return original_read(*args, **kwargs)
    monkeypatch.setattr(store, 'read', read)
    def validate(state, amendments):
        observed.append(runner._loading_contract['training']['revision'])
        StageRunner.validate_state(runner, state, amendments)
    runner.validate_state = validate
    for revision in ('first', 'second'):
        runner._contract['training'] = {'revision': revision}
        path = tmp_path / f'{revision}.pt'
        save_input(path, runner)
        runner._loading_contract = {'stale': True}
        runner._amendment_details = {'stale': {'from': 1, 'to': 2}}
        runner.load(str(path))
        assert runner._loading_contract is None
    assert observed == ['first', 'second']
    assert len(reads) == 2
    runner._loading_contract = {'stale': True}
    runner._amendment_details = {'stale': {'from': 1, 'to': 2}}
    with pytest.raises(FileNotFoundError):
        runner.load(str(tmp_path / 'missing.pt'))
    assert runner._loading_contract is None
    assert observed == ['first', 'second']
    assert runner._amendment_details == {}



"""The load path refuses another arm's checkpoint (PLAN_C_v2.md 4.7, U39): the arms of the one ladder layout "T"
(ladder.LADDER_LAYOUT_NAMES) with the same widths - T-wrist and T-six - are told apart by the contract (the layout
record and the palm metric) and by the continuation pool's ladder identity, each before any state is written. No
simulator."""
import pytest
import torch

from manipulation.tasks.kestrel.core.checkpoint import store
from tests.kestrel.task.pool_fakes import ERRORS, LAYOUTS, PoolCodec, bare, batch
from tests.kestrel.core.test_runner_load_route import make_runner, save_input

ARMS = (("T", "wrist"), ("T", "six"))


def _contract(layout, palm_points):
    """A stage contract's ladder part as the arms record it (the layout's record and the palm metric)."""
    return {'shared': {'exploration': {}}, 'training': {},
            'stage': {'ladder': {'layout': LAYOUTS[layout].record(), 'palm_points': palm_points}}}


@pytest.mark.parametrize("saved", ARMS)
@pytest.mark.parametrize("live", ARMS)
def test_a_checkpoint_of_another_arm_is_refused_before_any_write(tmp_path, saved, live):
    source, _ = make_runner()
    source._contract = _contract(*saved)
    source._contract_sources = {}
    path = tmp_path / 'model.pt'
    save_input(path, source)
    runner, calls = make_runner()
    runner._contract, runner._contract_sources = _contract(*live), {}
    if saved == live:
        runner.load(str(path))
        assert 'load_sampler' in calls
        return
    with pytest.raises(ValueError):
        runner.load(str(path))
    assert not any(isinstance(call, tuple) or call.startswith('load_') for call in calls)


@pytest.mark.parametrize("live", [("T", "six")])
def test_the_runner_refuses_a_pool_of_another_arm_with_the_same_row_width(monkeypatch, tmp_path, live):
    """KestrelRunner.validate_state (the pool section): a T-wrist pool's state into a T-six run - the same codec
    width, the same field shapes - is refused by its ladder identity before the rows file is read."""
    from types import SimpleNamespace

    from manipulation.tasks.kestrel.core.rl.runner import StageRunner
    from manipulation.tasks.kestrel.task.runner import KestrelRunner

    codec = PoolCodec()
    pool = bare((111,), codec)
    pool._merge_pool(batch(codec.rows([True]), torch.zeros(1, ERRORS), [111], donor_h=[4]))
    # The model file's sections; the rank's shard (read and checked against the model by _read_shard) holds the pool's.
    state = {'target_sampler': {}, 'advantage_scale': {}}
    other = bare((111,), PoolCodec(layout=live[0], palm_points=live[1]))
    assert other.state_codec.width == codec.width
    runner = KestrelRunner.__new__(KestrelRunner)
    runner._sapg, runner.alg = None, SimpleNamespace(split_teacher=None)
    runner._reset_sampler = SimpleNamespace(validate_state_dict=lambda state, **options: None)
    runner._read_shard = lambda state: {'target_sampler': {}, 'continuation_pool': pool.state_dict()}
    runner._continuation_pool = other
    runner._advantage_scale = SimpleNamespace(validate_state_dict=lambda state: None)
    runner._shard_rows = lambda shard: pytest.fail('the rows file is read after the identity check')
    with pytest.raises(ValueError, match='ladder layout differs'):
        KestrelRunner.validate_state(runner, state, {})
    # The same arm passes the identity check.
    runner._continuation_pool = bare((111,), PoolCodec())
    runner._shard_rows = lambda shard: None
    KestrelRunner.validate_state(runner, state, {})

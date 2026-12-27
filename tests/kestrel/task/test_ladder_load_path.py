"""The load path refuses another arm's checkpoint (PLAN_C_v2.md 4.7, U39): the arms of the one ladder layout "T"
(ladder.LADDER_LAYOUT_NAMES) with the same widths - T-wrist and T-six - are told apart by the contract (the layout
record and the palm metric) before any state is written. No simulator."""
import pytest

from tests.kestrel.task.pool_fakes import LAYOUTS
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

"""G1 live defaults and actual force-accounting boundaries; CPU only."""
from types import SimpleNamespace
import pytest
import torch
from manipulation.tasks.kestrel.core.constants import (
    HAND_TABLE_ALLOWANCE_N, OBJECT_TABLE_PRESS_ALLOWANCE_N,
)
from manipulation.tasks.kestrel.core.task_state.tracker import TaskStateCfg, TaskStateTracker
from tests.kestrel.core.test_safety import _safety


def test_core_defaults_are_both_five_newtons():
    cfg = TaskStateCfg()
    assert HAND_TABLE_ALLOWANCE_N == cfg.hand_table_allowance_n == 5.0
    assert OBJECT_TABLE_PRESS_ALLOWANCE_N == cfg.object_table_press_allowance_n == 5.0


@pytest.mark.parametrize('force,contacting,excess', [(4.9, False, 0.0), (5.0, False, 0.0), (5.1, True, 0.1)])
def test_hand_total_force_boundary_uses_five_newtons(force, contacting, excess):
    state = _safety()
    # Split across bodies: detection must use total force, not maximum body force.
    state.update(torch.tensor([[force / 2, force / 2, 0.0], [0.0, 0.0, 0.0]]), torch.zeros(2, 3))
    assert state.current_table_contacting.tolist() == [contacting, False]
    torch.testing.assert_close(state.table_excess_impulse_n_s, torch.tensor([excess / 240, 0.0]), rtol=1e-5, atol=1e-8)
    expected = (0.1 + 0.05 * excess) / 240 if contacting else 0.0
    assert state.cumulative_table_cost[0].item() == pytest.approx(expected, rel=1e-5, abs=1e-8)


@pytest.mark.parametrize('mass,gravity', [(0.025, 9.81), (0.1, 3.7)])
def test_object_allowance_is_five_newtons_above_live_weight(mass, gravity):
    tracker = object.__new__(TaskStateTracker)
    tracker.cfg = TaskStateCfg()
    tracker.cfg.object_table_press_cost_rate = 0.05
    tracker._asset = SimpleNamespace(data=SimpleNamespace(body_mass=SimpleNamespace(torch=torch.full((4, 1), mass, dtype=torch.float64))))
    tracker._env = SimpleNamespace(physics_dt=1 / 240, cfg=SimpleNamespace(sim=SimpleNamespace(gravity=(0.0, 0.0, -gravity))))
    tracker.object_table_contact_force_n = mass * gravity + torch.tensor([4.9, 5.0, 5.1, 5.1], dtype=torch.float64)
    tracker.object_table_excess_impulse_n_s = torch.zeros(4, dtype=torch.float64)
    tracker.safety = SimpleNamespace(cumulative_table_cost=torch.zeros(4, dtype=torch.float64))
    tracker._charge_object_table_press(torch.tensor([True, True, True, False]))
    expected = torch.tensor([0.0, 0.0, 0.1 / 240, 0.0], dtype=torch.float64)
    torch.testing.assert_close(tracker.object_table_excess_impulse_n_s, expected, rtol=1e-12, atol=1e-15)
    torch.testing.assert_close(tracker.safety.cumulative_table_cost, expected * 0.05, rtol=1e-12, atol=1e-15)

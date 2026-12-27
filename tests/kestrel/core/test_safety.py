from __future__ import annotations

import pytest
import torch

from manipulation.tasks.kestrel.core.sensing.safety import (
    ContactSafetyState,
)


def _safety(sustained=25.0):
    return ContactSafetyState(2, 'cpu', physics_dt=1.0 / 240.0, hand_table_allowance_n=5.0, hand_table_duration_cost_rate=0.1, hand_table_excess_force_cost_rate=0.05, hand_table_max_cost_rate=3.0, hand_table_sustained_limit_n=25.0, sustained_limit_window_steps=5, hand_table_instant_limit_n=45.0, hand_object_instant_limit_n=45.0, hand_object_sustained_limit_n=sustained)

def test_a_hand_object_force_ends_like_the_table_rule():
    safety = _safety()
    table = torch.zeros(2, 3)
    for tick in range(5):
        safety.update(table, torch.tensor([[30.0, 0.0, 0.0], [30.0 if tick < 4 else 10.0, 0.0, 0.0]]))
        assert safety.excessive_object_contact_latched.tolist() == [tick == 4, False]
    safety = _safety()
    safety.update(table, torch.tensor([[45.0, 0.0, 0.0], [44.0, 44.0, 0.0]]))
    assert safety.excessive_object_contact_latched.tolist() == [True, False]
    with pytest.raises(ValueError, match='between zero and object_overload_force_n'):
        _safety(sustained=45.0)

def test_the_control_step_maxima_restart_each_step():
    safety = _safety()
    safety.update(torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]]), torch.tensor([[2.0, 7.0, 1.0], [0.0, 0.0, 0.0]]))
    safety.update(torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.5]]))
    assert safety.step_table_force_max_n.tolist() == [4.0, 0.0]
    assert safety.step_object_force_max_n.tolist() == [7.0, 0.5]
    safety.begin_control_step()
    assert safety.step_table_force_max_n.tolist() == [0.0, 0.0] and safety.step_object_force_max_n.tolist() == [0.0, 0.0]


def test_table_peak_tracks_one_body_while_cost_and_detection_use_total_load():
    safety = _safety()
    table = torch.tensor([[30.0, 0.0, 0.0], [10.0, 10.0, 10.0]])
    objects = torch.zeros_like(table)
    for tick in range(5):
        safety.update(table, objects)
        assert safety.step_table_force_max_n.tolist() == [30.0, 10.0]
        assert safety.severe_table_collision_latched.tolist() == [tick == 4, False]
    assert safety.current_table_contacting.tolist() == [True, True]
    torch.testing.assert_close(safety.cumulative_table_cost[0], safety.cumulative_table_cost[1])
    assert safety.table_peak_force_n.tolist() == [30.0, 10.0]

    safety.begin_control_step()
    safety.update(torch.ones_like(table), objects)
    assert safety.step_table_force_max_n.tolist() == [1.0, 1.0]
    assert safety.table_peak_force_n.tolist() == [30.0, 10.0]
    safety.reset(torch.tensor([0]))
    assert safety.step_table_force_max_n.tolist() == [0.0, 1.0]

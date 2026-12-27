from __future__ import annotations
import pytest
import torch
from tests.kestrel.task.test_contract import tracker as make_tracker


def test_partial_reset_logs_and_clears_only_selected_excess_impulse():
    tracker = make_tracker(2)
    tracker.cfg.object_table_press_cost_rate = 0.05
    tracker.object_table_excess_impulse_n_s = torch.tensor([0.4, 0.8])
    tracker.reset(torch.tensor([0]))
    assert tracker._env.extras["log"][
        "Metrics/object_table_excess_impulse_Ns"
    ] == pytest.approx(0.4)
    torch.testing.assert_close(
        tracker.object_table_excess_impulse_n_s, torch.tensor([0.0, 0.8])
    )

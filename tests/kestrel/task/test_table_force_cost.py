"""The table force cost (task/safety/table_force_cost.py) on Warp's CPU device against a hand computation."""
from __future__ import annotations

import pytest
import torch

from manipulation.tasks.kestrel.task.safety.table_force_cost import (
    TableForceExcess, reference_table_force_excess)

CAP, TICKS, INSTANT = 20.0, 4, 45.0


def test_the_step_excess_is_the_mean_over_its_ticks_of_the_most_pressing_bodys_excess_and_restarts_each_step():
    generator = torch.Generator().manual_seed(3)
    n, bodies = 16, 9
    cost = TableForceExcess(n, "cpu", CAP, TICKS, INSTANT)
    charged = excess_sum = 0.0
    for step in range(3):
        cost.begin_control_step()
        expected = torch.zeros(n)
        for _ in range(TICKS):
            # Mostly below the cap, some bodies far above it, a few environments without any contact.
            forces = torch.rand(n, bodies, generator=generator) * torch.where(
                torch.rand(n, 1, generator=generator) < 0.5, 15.0, 60.0)
            forces[::5] = 0.0
            cost.sample(forces)
            # By hand: per environment the largest body force's excess above the cap.
            tick = torch.stack([torch.clamp(row.max() - CAP, min=0.0) for row in forces])
            torch.testing.assert_close(reference_table_force_excess(forces, CAP, INSTANT), tick)
            expected += tick / TICKS
            charged += float((tick > 0).sum())
            excess_sum += float(tick.sum())
        torch.testing.assert_close(cost.step_excess, expected, atol=1e-5, rtol=1e-6)
        assert bool((cost.step_excess[::5] == 0.0).all()) and bool((cost.step_excess > 0).any())
    totals = cost.drain()
    samples = 3 * TICKS * n
    assert totals["Metrics/table_force_excess/charged_share"] == pytest.approx([charged, samples])
    assert totals["Metrics/table_force_excess/excess_n"] == pytest.approx([excess_sum, charged], rel=1e-5)
    assert totals["Metrics/table_force_excess/mean_excess_n"] == pytest.approx([excess_sum, samples], rel=1e-5)
    # The drain restarts the log.
    assert cost.drain()["Metrics/table_force_excess/charged_share"] == [0.0, 0.0]


def test_a_force_at_or_below_the_cap_is_free():
    cost = TableForceExcess(3, "cpu", CAP, TICKS, INSTANT)
    cost.begin_control_step()
    for _ in range(TICKS):
        cost.sample(torch.tensor([[CAP, 0.0], [19.9, 20.0], [0.0, 0.0]]))
    assert torch.equal(cost.step_excess, torch.zeros(3))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no CUDA device"))])
def test_non_finite_forces_read_as_the_safety_reads_them_and_keep_the_reward_and_log_finite(device):
    """NaN / -Inf read 0 and +Inf the instant limit (core/sensing/safety.py), several bodies of one tick at once; the
    raw sample is left for the safety, which latches the ending on it."""
    from manipulation.tasks.kestrel.core.sensing.safety import ContactSafetyState

    inf, nan = float("inf"), float("nan")
    forces = torch.tensor([[inf, 0.0, 0.0],      # +Inf alone: the instant limit
                           [nan, 30.0, 0.0],     # NaN beside a finite excess: the finite body's
                           [-inf, nan, inf],     # every kind at once: the instant limit
                           [-inf, nan, 10.0],    # nothing above the cap
                           [0.0, 60.0, 21.0]], device=device)  # finite: the formula
    raw = forces.clone()
    cost = TableForceExcess(len(forces), device, CAP, TICKS, INSTANT)
    cost.begin_control_step()
    for tick in range(TICKS):
        cost.sample(forces if tick == 0 else torch.zeros_like(forces))
    expected = torch.tensor([INSTANT - CAP, 30.0 - CAP, INSTANT - CAP, 0.0, 60.0 - CAP], device=device) / TICKS
    assert torch.equal(cost.step_excess, expected)
    torch.testing.assert_close(reference_table_force_excess(forces, CAP, INSTANT), expected * TICKS)
    totals = cost.drain()
    assert all(torch.isfinite(torch.tensor(pair)).all() for pair in totals.values())
    assert totals["Metrics/table_force_excess/charged_share"] == [4.0, float(TICKS * len(forces))]
    assert totals["Metrics/table_force_excess/excess_n"] == pytest.approx([float(expected.sum() * TICKS), 4.0])
    # The input is untouched: the safety's update sees the raw sample and latches the rows with a non-finite force.
    assert torch.equal(torch.isnan(forces), torch.isnan(raw)) and torch.equal(forces.nan_to_num(), raw.nan_to_num())
    safety = ContactSafetyState(len(forces), device, physics_dt=1.0 / 240.0, hand_table_allowance_n=5.0,
                                hand_table_duration_cost_rate=0.0, hand_table_excess_force_cost_rate=0.0,
                                hand_table_max_cost_rate=3.0, hand_table_sustained_limit_n=25.0,
                                sustained_limit_window_steps=5, hand_table_instant_limit_n=INSTANT,
                                hand_object_instant_limit_n=INSTANT, table_force_ema_limit_n=100.0)
    safety.update(forces, torch.zeros_like(forces))
    assert safety.severe_table_collision_latched.tolist() == [True, True, True, True, False]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no CUDA device"))])
def test_a_huge_finite_force_keeps_the_log_finite(device):
    """Review 12-01 round 3: four ticks at a finite 1e38 N summed the float32 log to Inf; the log is float64."""
    cost = TableForceExcess(2, device, CAP, TICKS, INSTANT)
    cost.begin_control_step()
    for _ in range(TICKS):
        cost.sample(torch.tensor([[1.0e38, 0.0], [0.0, 30.0]], device=device))
    assert bool(torch.isfinite(cost.step_excess).all())
    totals = cost.drain()
    assert all(torch.isfinite(torch.tensor(pair, dtype=torch.float64)).all() for pair in totals.values())
    assert totals["Metrics/table_force_excess/excess_n"][0] == pytest.approx(4 * (1.0e38 - CAP) + 4 * 10.0, rel=1e-6)

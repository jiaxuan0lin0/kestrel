"""core/rl/square_decay.py: the decay reaches float32 weights whole, however small one step's share is, at rates that change, and a
run that is saved and resumed goes on bit for bit."""
from __future__ import annotations

import copy
import math

import pytest
import torch

from manipulation.tasks.kestrel.core.rl.square_decay import SMALLEST_SHRINK, SquareDecay

STEPS = 30_000


def _optimizer(per_rates, rate):
    """One group ("actor") of a weight per value of kappa / r0^2; no gradients: the decay alone acts."""
    generator = torch.Generator().manual_seed(0)
    weights = [torch.nn.Parameter(torch.randn(4096, generator=generator) / 30) for _ in per_rates]
    optimizer, decay = torch.optim.Adam([{"params": weights, "lr": rate, "name": "actor"}]), SquareDecay()
    for weight, per_rate in zip(weights, per_rates, strict=True):
        decay.add("actor", weight, per_rate)
    optimizer.register_step_pre_hook(decay.step)
    return weights, optimizer


@pytest.mark.parametrize("rate", [9.5e-6, 6.7e-5, 3e-4])
def test_the_whole_decay_arrives_at_the_rates_and_sizes_in_use(rate):
    per_rates = [kappa * 3.0 * inputs for kappa in (0.04, 0.08) for inputs in (24, 256, 2752)]
    weights, optimizer = _optimizer(per_rates, rate)
    start = [weight.detach().double().clone() for weight in weights]
    exact = [0.0] * len(per_rates)
    for step in range(STEPS):
        now = rate * (1.0 if step % 1000 < 500 else 1.5)                # as the KL rule moves it
        optimizer.param_groups[0]["lr"] = now
        optimizer.step()
        exact = [total - math.log1p(-per_rate * now ** 2) for total, per_rate in zip(exact, per_rates)]
    for weight, old, total in zip(weights, start, exact):
        applied = -math.log(float(weight.double().norm() / old.norm()))
        assert abs(applied - total) < 0.01 * total + 1.1 * SMALLEST_SHRINK
        # Every weight by the same: a multiplication shrinks by 2^-18 or more and rounds by 2^-24 at most, 1/64 of it.
        torch.testing.assert_close(weight.double(), old * math.exp(-applied), rtol=min(1e-3, total / 64 + 1e-6), atol=0)


def test_multiplied_at_every_step_the_smallest_would_never_arrive():
    per_rate, rate = 0.04 * 3.0 * 256, 9.5e-6                           # an attention matrix of the actor at a low rate
    weight = torch.randn(4096, generator=torch.Generator().manual_seed(0))
    assert torch.equal(weight * (1.0 - per_rate * rate ** 2), weight)
    (kept,), optimizer = _optimizer([per_rate], rate)
    before = kept.detach().clone()
    while optimizer.param_groups[0].get("pending_shrink", {per_rate: 0.0})[per_rate] < 0.99 * SMALLEST_SHRINK:
        optimizer.step()
        assert torch.equal(kept, before)
    for _ in range(100):
        optimizer.step()
    torch.testing.assert_close(kept.detach(), before * (1.0 - SMALLEST_SHRINK), rtol=2e-7, atol=0)


def test_a_resumed_run_goes_on_bit_for_bit():
    per_rates = [7.7, 61.44]
    whole, optimizer = _optimizer(per_rates, 3e-4)
    for _ in range(501):
        optimizer.step()
    saved, values = copy.deepcopy(optimizer.state_dict()), [weight.detach().clone() for weight in whole]
    assert all(optimizer.param_groups[0]["pending_shrink"].values())
    resumed, again = _optimizer(per_rates, 3e-4)
    with torch.no_grad():
        for weight, value in zip(resumed, values):
            weight.copy_(value)
    again.load_state_dict(saved)
    for _ in range(501):
        optimizer.step()
        again.step()
    for one, other in zip(whole, resumed):
        assert torch.equal(one, other)

"""The bounds loss (core/rl/ppo.py _BoundsLoss, 12-11): per sample c1 sum relu(|mu| - 1.1)^2 over the 29 FR3 D2 mean
latents plus c2 sum relu(discard - 0.1)^2 over the chain's discard channels (arm 7, hand 2 x 22) for the clipped mean
in the stored state. Its gradient on mu is zero while every discard stays within the allowance and |mu| <= 1.1, and
pushes the mean back where a discard exceeds it (inside the clip)."""
from __future__ import annotations

import pytest
import torch
from tensordict import TensorDict

from manipulation.tasks.kestrel.core.control.command_chain import COMMAND_CHAIN_KEY, ArmChainConstants
from manipulation.tasks.kestrel.core.rl.model.d2 import SPLIT_GROUP
from manipulation.tasks.kestrel.core.rl.ppo import _bound_terms, _BoundsLoss, _compiled_bound_terms
from manipulation.tasks.kestrel.core.rl.runner_cfg import RunnerCfg

C1, C2, SOFT, ALLOWANCE = 1e-4, 1e-3, 1.1, 0.1
STEPS, LANES = 16, 3
DT = 1.0 / 60.0


def _loss():
    loss = _BoundsLoss(C1, SOFT, C2, ALLOWANCE, base_dim=7)
    arm = ArmChainConstants(lower=torch.full((7,), -3.0), upper=torch.full((7,), 3.0), max_speed=torch.ones(7),
                            windup=torch.full((7,), 0.2), acceleration_step=5.0 * DT, dt=DT)
    loss.bind(arm)
    return loss


def _state(*, arm_offset: float, hand_at_bound: bool):
    """(steps, lanes) stored states: the arm held ``arm_offset`` above its reading (the windup bound 0.2 above it)
    at full speed; the hand free (load 0), its feed-forward zero, its target at the upper
    command bound (``hand_at_bound``) or in the middle of a wide range."""
    shape = (STEPS, LANES)
    p_hi = torch.zeros(*shape, 22) if hand_at_bound else torch.full((*shape, 22), 5.0)
    split = torch.cat((torch.zeros(*shape, 22), torch.zeros(*shape, 22), torch.full((*shape, 22), -5.0), p_hi,
                       torch.full((*shape, 22), 3.0), torch.zeros(*shape, 22)), dim=-1)
    zeros7 = torch.zeros(*shape, 7)
    chain = torch.cat((zeros7, torch.full((*shape, 7), arm_offset), torch.ones(*shape, 7), zeros7), dim=-1)
    obs = TensorDict({SPLIT_GROUP: split, COMMAND_CHAIN_KEY: chain}, batch_size=[STEPS, LANES])
    return obs, torch.ones(STEPS, LANES, dtype=torch.bool)


def _gradient(loss, mean, obs, masks):
    mean = mean.clone().requires_grad_(True)
    loss.observe(obs, masks)
    loss.observe_actions(torch.cat((mean.detach(), torch.zeros(STEPS, LANES, 22)), dim=-1))
    per_sample = loss.minibatch(mean)
    (gradient,) = torch.autograd.grad(per_sample.sum(), mean)
    return per_sample.detach(), gradient


def test_the_configuration_defaults():
    algorithm = RunnerCfg().algorithm.to_dict()
    assert (algorithm["bounds_loss_coef"], algorithm["bounds_loss_soft_bound"], algorithm["bounds_loss_state_coef"],
            algorithm["bounds_loss_state_allowance"]) == (0.0, SOFT, 0.0, ALLOWANCE)


def test_the_gradient_is_zero_within_the_allowance():
    loss = _loss()
    # Arm: v = v_max, request 0.95 (within the limiter's 1 - 5 dt) -> the target moves 0.95 dt; 0.9 dt below the
    # windup bound: 0.05 cut.
    obs, masks = _state(arm_offset=0.2 - 0.9 * DT, hand_at_bound=True)
    mean = torch.full((STEPS, LANES, 29), 0.95)
    # Hand: at its upper bound, free, net drive 0.08 -> issued on the position request: 0.08 cut.
    mean[..., 7:] = 0.08
    per_sample, gradient = _gradient(loss, mean, obs, masks)
    assert not per_sample.any() and not gradient.any()
    readouts = loss.minibatches.pop()
    arm_discard, hand_discard = readouts[2], readouts[7 + 2]
    assert float(arm_discard) == pytest.approx(0.05, abs=1e-3)
    assert float(hand_discard) == pytest.approx(0.08 / 2, abs=1e-4)  # the c channels 0.08, the d channels 0


def test_the_gradient_pushes_the_mean_back_beyond_the_allowance():
    loss = _loss()
    obs, masks = _state(arm_offset=0.2, hand_at_bound=True)
    mean = torch.full((STEPS, LANES, 29), 0.95)
    mean[..., 7:] = 0.3
    per_sample, gradient = _gradient(loss, mean, obs, masks)
    # Arm: 0.95 full steps cut, d discard / d mu = 1 inside the clip and the limiter.
    arm = 2.0 * C2 * (0.95 - ALLOWANCE)
    torch.testing.assert_close(gradient[..., :7], torch.full((STEPS, LANES, 7), arm), rtol=1e-3, atol=0)
    # Hand: the split issues the drive no channel can execute on the position request (free, the band holds no
    # feed-forward; one increment per unit): 0.3 cut, d c / d m_v = 1.
    hand = 2.0 * C2 * (0.3 - ALLOWANCE)
    torch.testing.assert_close(gradient[..., 7:], torch.full((STEPS, LANES, 22), hand), rtol=1e-3, atol=0)
    expected = C2 * (7 * (0.95 - ALLOWANCE) ** 2 + 22 * (0.3 - ALLOWANCE) ** 2)
    torch.testing.assert_close(per_sample, torch.full((STEPS, LANES), expected), rtol=1e-3, atol=0)
    loss.minibatches.clear()


def test_the_global_term_acts_beyond_the_soft_bound_only():
    loss = _loss()
    obs, masks = _state(arm_offset=0.0, hand_at_bound=False)
    mean = torch.zeros(STEPS, LANES, 29)
    mean[..., 0] = 1.5      # clipped: no state gradient; the global term 2 c1 (1.5 - 1.1)
    mean[..., 1] = 1.05     # inside the soft bound
    mean[..., 8] = -1.3
    per_sample, gradient = _gradient(loss, mean, obs, masks)
    expected = torch.zeros(STEPS, LANES, 29)
    expected[..., 0] = 2.0 * C1 * 0.4
    expected[..., 8] = -2.0 * C1 * 0.2
    torch.testing.assert_close(gradient, expected, rtol=1e-4, atol=1e-12)
    torch.testing.assert_close(per_sample, torch.full((STEPS, LANES), C1 * (0.4 ** 2 + 0.2 ** 2)), rtol=1e-4, atol=0)
    readouts = loss.minibatches.pop()
    assert float(readouts[0]) == pytest.approx(1 / 7) and float(readouts[7]) == pytest.approx(1 / 22)


def test_a_share_without_samples_and_a_ratio_without_a_surrogate_gradient_are_not_logged():
    # rank_means' reduced layout: per group the minibatch fields (the lead's sum and count last), then per group the
    # bound term's and the surrogate's gradient norms.
    fields = len(_BoundsLoss.MINIBATCH_FIELDS)
    arm = [0.1, 0.0, 0.0, 0.0, 0.0, 1.5, 3.0]
    hand = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert len(arm) == fields
    metrics = _loss().metrics(arm + hand + [0.2, 0.4, 0.0, 0.0])
    assert metrics["bounds/arm_at_bound_lead_share"] == pytest.approx(0.5)
    assert metrics["bounds/arm_grad_norm_ratio"] == pytest.approx(0.5)
    assert "bounds/hand_at_bound_lead_share" not in metrics and "bounds/hand_grad_norm_ratio" not in metrics
    assert all(value == value for value in metrics.values())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_compiled_term_equals_the_eager_one():
    """On random states with every clip of the chain in use: the term, its gradient and the readouts, to the last digits of fp32."""
    device, rows = "cuda:0", 4096
    generator = torch.Generator(device).manual_seed(1)

    def uniform(columns, low, high):
        return low + (high - low) * torch.rand(rows, columns, device=device, generator=generator)

    arm = ArmChainConstants(lower=torch.full((7,), -1.0, device=device), upper=torch.full((7,), 1.0, device=device),
                            max_speed=torch.linspace(0.5, 2.0, 7, device=device), windup=torch.full((7,), 0.2, device=device),
                            acceleration_step=5.0 * DT, dt=DT)
    mean, load = 1.6 * uniform(29, -1.0, 1.0), uniform(22, 0.0, 1.0)
    split = torch.cat((uniform(22, -1.0, 1.0), uniform(22, -3.0, 3.0), uniform(22, -2.0, 0.0), uniform(22, 0.0, 2.0),
                       uniform(22, 1.0, 3.0), uniform(22, -1.0, 1.0)), dim=-1)
    reading = uniform(7, -1.1, 1.1)
    chain = torch.cat((reading, reading + uniform(7, -0.2, 0.2), uniform(7, -1.0, 1.0), reading), dim=-1)

    def run(function):
        latent = mean.clone().requires_grad_(True)
        term, readouts = function(latent, load, split, chain, arm, 7, C1, SOFT, C2, ALLOWANCE)
        (gradient,) = torch.autograd.grad(term.sum(), latent)
        return term.detach(), gradient, readouts.detach()

    eager, compiled = run(_bound_terms), run(_compiled_bound_terms())
    assert all(bool((group > 0).any()) for group in (eager[0], eager[1][:, :7].abs(), eager[1][:, 7:].abs(), eager[2]))
    for value, expected in zip(compiled, eager):
        torch.testing.assert_close(value, expected, rtol=1e-5, atol=1e-8)

"""The 12-11 clipped action map and the executable command chain (core/control/command_chain.py): the environment's
action terms and the bounds loss's chain (chain_discards on the stored state) cut the same discards for the same
executed requests - the hand (H22MITAction on its real methods with simulator doubles)
and the FR3 arm (fr3_joint_command_kernel on Warp's CPU device), at random states with every bound binding somewhere."""

from __future__ import annotations

import torch

from manipulation.controllers.fr3_joint_delta import fr3_joint_command_kernel
from manipulation.tasks.kestrel.core.control.command_chain import (
    COMMAND_CHAIN_DIM,
    ArmChainConstants,
    chain_discards,
)
from manipulation.tasks.kestrel.core.rl.model.action_mapping import clip_command, transform_actions
from manipulation.tasks.kestrel.core.rl.model.d2 import D2NetSqrtGaussianDistribution
from manipulation.tasks.kestrel.core.rl.split_head import split_commands
from tests.kestrel.fakes import HAND_EFFORT as EFFORT
from tests.kestrel.fakes import h22_hand_term


def test_the_one_dimensional_map_is_a_clip_and_ppo_scores_the_unclipped_latent():
    x = torch.linspace(-4.0, 4.0, 81, dtype=torch.float64)
    assert torch.equal(clip_command(x), x.clamp(-1.0, 1.0))
    # Inside [-1, 1] the map is the identity (its own inverse there): a D2 command passes the environment unchanged.
    inside = torch.linspace(-1.0, 1.0, 21)
    assert torch.equal(clip_command(inside), inside)
    # The FR3 layout (7 arm + 44 hand latents) is clipped column for column.
    latent = 3.0 * torch.randn(5, 51, dtype=torch.float64)
    assert torch.equal(transform_actions(latent), latent.clamp(-1.0, 1.0))
    # The D2 likelihood is the plain Gaussian density of the sampled (unclipped) latents; the load columns are ignored.
    distribution = D2NetSqrtGaussianDistribution(29)
    mean, std = torch.randn(6, 29), torch.rand(6, 29) + 0.3
    distribution.update(mean, conditional_log_std=std.log())
    sampled = 3.0 * torch.randn(6, 29)
    actions = torch.cat((sampled, torch.rand(6, 22)), dim=-1)
    expected = torch.distributions.Normal(mean, std).log_prob(sampled).sum(-1)
    torch.testing.assert_close(distribution.log_prob(actions), expected)
    torch.testing.assert_close(distribution.entropy, torch.distributions.Normal(mean, std).entropy().sum(-1))


def _random_hand(n, generator):
    """A hand term at a random state: asymmetric command ranges, measured joints and held targets inside and beyond
    them, held feed-forwards up to and beyond +-E."""
    rand = lambda *shape: torch.rand(*shape, generator=generator)  # noqa: E731
    hand = h22_hand_term(n)
    lower, upper = -0.1 - 1.4 * rand(n, 22), 0.1 + 1.4 * rand(n, 22)
    limits = torch.stack((lower, upper), dim=-1)
    hand._command_joint_limits = limits
    hand._asset.data.joint_pos_limits.torch = limits.clone()
    span = upper - lower
    hand._asset.data.joint_pos.torch = lower - 0.1 * span + 1.2 * span * rand(n, 22)
    controller = hand._controller
    controller._joint_pos_target.copy_(lower - 0.2 * span + 1.4 * span * rand(n, 22))
    controller._feedforward_effort.copy_((2.0 * rand(n, 22) - 1.0) * 1.1 * EFFORT)
    return hand


def _random_arm(n, generator):
    """An arm step's state (7 joints, reading at columns 1..7 of 9) with the windup bound, the joint limits and the
    acceleration limiter binding on some rows."""
    rand = lambda *shape: torch.rand(*shape, generator=generator)  # noqa: E731
    speed = torch.tensor([0.8] * 4 + [1.2] * 3)
    dt = 1.0 / 60.0
    constants = ArmChainConstants(lower=torch.full((7,), -1.0), upper=torch.full((7,), 1.0), max_speed=speed,
                                  windup=torch.full((7,), 0.05), acceleration_step=5.0 * dt, dt=dt)
    reading = 2.2 * rand(n, 7) - 1.1
    held = (reading + 0.12 * rand(n, 7) - 0.06).clamp(-1.0, 1.0)
    velocity = (2.0 * rand(n, 7) - 1.0) * speed
    joints = reading + 0.02 * (2.0 * rand(n, 7) - 1.0)
    return constants, reading, held, velocity, joints


def _arm_kernel(latent, constants, reading, held, velocity):
    import warp as wp

    n = latent.shape[0]
    readings = torch.zeros(n, 9)
    readings[:, 1:8] = reading
    held, velocity = held.clone(), velocity.clone()
    discard = torch.full_like(held, -1.0)
    c = constants
    wp.launch(fr3_joint_command_kernel, dim=n, device="cpu", inputs=[
        wp.from_torch(latent.contiguous()), 0, wp.from_torch(readings),
        wp.from_torch(torch.arange(1, 8, dtype=torch.int32)), wp.from_torch(c.lower), wp.from_torch(c.upper),
        wp.from_torch(c.max_speed), wp.from_torch(c.windup), c.acceleration_step, c.dt,
        wp.from_torch(held), wp.from_torch(velocity), wp.from_torch(discard)])
    return held, discard


def test_the_environment_and_the_loss_chain_cut_the_same_discards():
    """For random stored states and D2 actions (arm latents, net latents, load estimates): the hand term's recorded
    range and feed-forward discards and the arm kernel's discard equal chain_discards on the command_chain / hand_split
    layout the loss reads; so do the next split state's p and f."""
    generator = torch.Generator().manual_seed(11)
    n = 512
    hand = _random_hand(n, generator)
    constants, reading, held, velocity, joints = _random_arm(n, generator)
    latent = 2.0 * torch.randn(n, 29, generator=generator)
    load = torch.rand(n, 22, generator=generator)
    split = hand.split_state().flatten(1)
    chain = torch.cat((reading, held, velocity, joints), dim=-1)
    assert chain.shape[-1] == COMMAND_CHAIN_DIM
    expected = chain_discards(latent, load, split, chain, constants)
    # The environment: the D2 actor's env format (the split commands) through the hand term, the arm latents through
    # the kernel.
    u_q, u_f = split_commands(latent[:, 7:], load, split)
    hand.process_actions(torch.cat((u_q, u_f), dim=-1))
    torch.testing.assert_close(hand.discarded_request_increments, expected.hand_position, atol=2e-5, rtol=0)
    torch.testing.assert_close(hand.feedforward_discard_increments, expected.hand_feedforward, atol=2e-5, rtol=0)
    after = hand.split_state()
    torch.testing.assert_close(expected.hand_drive, (after[:, 0] + after[:, 1]).abs() / after[:, 4], atol=2e-5, rtol=0)
    arm_held, arm_discard = _arm_kernel(latent[:, :7], constants, reading, held, velocity)
    torch.testing.assert_close(arm_discard, expected.arm, atol=2e-4, rtol=0)
    torch.testing.assert_close(expected.arm_lead, (arm_held - joints).abs() / constants.windup, atol=2e-4, rtol=0)
    # Every bound binds somewhere and the chain is idle elsewhere: range and feed-forward discards, windup / limit cuts.
    assert bool((expected.hand_position > 0.1).any() and (expected.hand_position == 0).any())
    assert bool((expected.hand_feedforward > 0.1).any() and (expected.hand_feedforward == 0).any())
    assert bool((expected.arm > 0.1).any() and (expected.arm == 0).any())

from __future__ import annotations

from manipulation.tasks.kestrel.core.checkpoint.store import require_equal


def _roundtrip_shared(shared, stage='contact_sapg'):
    import io

    from manipulation.tasks.kestrel.core.checkpoint import schema, store
    actor = {'weight': torch.tensor([0.25, -0.75])}
    contract = {'shared': shared, 'stage': {}, 'training': {}}
    state = {'target_sampler': {}}
    payload = store.payload({'actor_state_dict': actor, 'critic_state_dict': {}, 'optimizer_state_dict': {}}, 7, stage, contract, state, [], None)
    stream = io.BytesIO()
    torch.save(payload, stream)
    stream.seek(0)
    restored = torch.load(stream, weights_only=True)
    header = schema.read_header(restored)
    require_equal(header.contract, contract, {}, what='fresh shared contract')
    assert header.stage == stage and restored['iter'] == 7
    torch.testing.assert_close(restored['actor_state_dict']['weight'], actor['weight'], rtol=0, atol=0)
from types import SimpleNamespace

import pytest
import torch

from tests.kestrel.fakes import LiveSensing
from torch.distributions import Normal

from manipulation.controllers import H22MITController, H22MITControllerCfg
from manipulation.tasks.kestrel.core.checkpoint.shared_contract import (
    apply_hand_feedforward_observation_groups,
)
from manipulation.tasks.kestrel.core.control.actions import H22MITAction
from manipulation.tasks.kestrel.core.mdp.observations import (
    FEEDFORWARD_COMMAND_KEY as FF,
)
from manipulation.tasks.kestrel.core.rl.model.action_distribution import (
    SqrtGaussianDistribution,
)
from manipulation.tasks.kestrel.core.rl.model.action_mapping import (
    clip_command,
    log_abs_det_jacobian,
    transform_actions,
)
from tests.kestrel.core.test_observations import _TensorProperty

BASE = 6

def _state(**overrides):
    return SimpleNamespace(**overrides)

def test_the_map_treats_feedforward_latents_like_the_joint_target_increments():
    latent = 3.0 * torch.randn(7, 50, dtype=torch.float64)
    groups = log_abs_det_jacobian(latent)
    assert groups.shape[-1] == 46
    # 12-11: the one-dimensional groups are clipped (no map term).
    torch.testing.assert_close(groups[..., 2:], torch.zeros_like(latent[..., 6:]))
    torch.testing.assert_close(transform_actions(latent)[..., 6:], clip_command(latent[..., 6:]), rtol=0, atol=0)
    for width in (28, 49, 52):
        with pytest.raises(ValueError, match='50'):
            transform_actions(torch.zeros(2, width))
    # The FR3-mounted hand's 51 latents: seven scalar arm groups, then the hand's.
    arm = 3.0 * torch.randn(7, 51, dtype=torch.float64)
    torch.testing.assert_close(transform_actions(arm), clip_command(arm), rtol=0, atol=0)
    torch.testing.assert_close(log_abs_det_jacobian(arm), torch.zeros_like(arm))

def test_the_distribution_is_consistent_and_a_feedforward_entropy_saturates_like_a_joint_target():
    torch.manual_seed(2)
    distribution = SqrtGaussianDistribution(50)
    mean = torch.randn(4, 50, dtype=torch.float64)
    std = torch.rand(4, 50, dtype=torch.float64) + 0.2
    distribution._distribution = Normal(mean, std)
    latent = mean + std * torch.randn(4, 50, dtype=torch.float64)
    expected = Normal(mean, std).log_prob(latent).sum(-1) - log_abs_det_jacobian(latent).sum(-1)
    torch.testing.assert_close(distribution.log_prob(latent), expected)
    torch.testing.assert_close(distribution.log_abs_det_jacobian(latent), log_abs_det_jacobian(latent))
    torch.testing.assert_close(distribution.deterministic_action(mean), transform_actions(mean))
    twin = torch.cat((mean[..., :28], mean[..., 6:28]), dim=-1)
    twin_std = torch.cat((std[..., :28], std[..., 6:28]), dim=-1)
    distribution._distribution = Normal(twin, twin_std)
    groups = distribution.entropy_per_group
    torch.testing.assert_close(groups[..., 24:], groups[..., 2:24], rtol=1e-12, atol=1e-12)
    distribution._distribution = Normal(mean[:1], std[:1])
    samples = mean[:1] + std[:1] * torch.randn(200000, 50, dtype=torch.float64)
    monte_carlo = -distribution.log_prob(samples).mean()
    assert float(distribution.entropy.squeeze()) == pytest.approx(float(monte_carlo), abs=0.05)
    with pytest.raises(ValueError, match='50'):
        SqrtGaussianDistribution(28)

def test_the_command_observation_follows_the_policy_group_in_every_config():
    train_cfg = {'obs_groups': {'actor': ['policy'], 'critic': ['policy', 'stage_progress']}, 'actor': {'distribution_cfg': {'class_name': 'x', 'init_std': 0.35}}}
    apply_hand_feedforward_observation_groups(train_cfg, _state())
    assert train_cfg['obs_groups'] == {'actor': ['policy', FF], 'critic': ['policy', FF, 'stage_progress']}
    assert train_cfg['actor']['distribution_cfg'] == {'class_name': 'x', 'init_std': 0.35}, 'no distribution option'
    apply_hand_feedforward_observation_groups(train_cfg, _state())
    assert train_cfg['obs_groups']['actor'] == ['policy', FF], 'idempotent'
    for bad in ({'obs_groups': None}, {'obs_groups': {'actor': ['stage_progress'], 'critic': ['policy']}}):
        with pytest.raises(ValueError):
            apply_hand_feedforward_observation_groups(bad, _state())

def test_the_task_state_has_no_feedforward_switches():
    from manipulation.tasks.kestrel.core.task_state.tracker import (
        TaskStateCfg,
    )
    cfg = TaskStateCfg(asset_name='object')
    for name in ('hand_feedforward_torque_enabled', 'hand_feedforward_mode', 'hand_feedforward_torque_fraction', 'hand_feedforward_sum_loading_step'):
        assert not hasattr(cfg, name), name
    assert not hasattr(cfg, 'feedforward_over_effort_cost_rate'), 'the accumulator bound replaced the excess cost'

def _increment_owner(n, effort, stiffness):
    asset = SimpleNamespace(data=SimpleNamespace(joint_pos=_TensorProperty(torch.zeros(n, BASE + 22)), joint_pos_limits=_TensorProperty(torch.tensor([-1.0, 1.0]).repeat(n, BASE + 22, 1))))
    controller = H22MITController(H22MITControllerCfg(action_scale_rad=0.075), num_envs=n, num_joints=22, device='cpu')
    owner = SimpleNamespace(_asset=asset, _joint_ids=list(range(BASE, BASE + 22)), _controller=controller, _sensor_model=LiveSensing, _fixed_feedforward_scale=effort, _fixed_feedforward_increment=stiffness * 0.075,
                            _feedforward_discard=SimpleNamespace(value=torch.zeros(n, 22)))
    owner._raw_actions = torch.zeros(n, 44)
    controller.reset(torch.zeros(n, 22))
    owner._command_joint_limits = asset.data.joint_pos_limits.torch[:, BASE:]
    owner.command_joint_limits = H22MITAction.command_joint_limits.fget(owner)
    owner._fixed_coupled_limits = None  # the scalar soft range: coupled side soft limits off, as on main
    owner.command_joint_limits_at = lambda q: H22MITAction.command_joint_limits_at(owner, q)
    return owner

def test_increments_accumulate_once_per_step_within_the_effort_bound_hold_and_reset_to_zero():
    n = 3
    effort = torch.linspace(0.2, 3.3, 22).repeat(n, 1)
    stiffness = torch.linspace(0.6, 23.5, 22).repeat(n, 1)
    owner = _increment_owner(n, effort, stiffness)
    step = stiffness * 0.075
    torch.testing.assert_close(H22MITAction.feedforward_increment.fget(owner), step)
    torch.manual_seed(3)
    actions = [3.0 * torch.randn(n, 44) for _ in range(6)]
    expected = torch.zeros(n, 22)
    for action in actions:
        H22MITAction.process_actions(owner, action)
        requested = expected + step * clip_command(action[:, 22:])
        expected = torch.minimum(torch.maximum(requested, -effort), effort)
        torch.testing.assert_close(H22MITAction.feedforward_torque.fget(owner), expected)
        torch.testing.assert_close(H22MITAction.feedforward_discard_increments.fget(owner),
                                   (requested - expected).abs() / step)
    for _ in range(12):
        torch.testing.assert_close(owner._controller.compute()[2], expected)
    held = H22MITAction.feedforward_torque.fget(owner).clone()
    zero = torch.zeros(n, 44)
    zero[:, :22] = 2.0
    H22MITAction.process_actions(owner, zero)
    torch.testing.assert_close(H22MITAction.feedforward_torque.fget(owner), held)
    for _ in range(60):
        H22MITAction.process_actions(owner, torch.full((n, 44), 1000000.0))
    command = H22MITAction.feedforward_command.fget(owner)
    torch.testing.assert_close(command, torch.ones(n, 22), msg='held at the effort bound, never beyond (anti-windup)')
    discard = H22MITAction.feedforward_discard_increments.fget(owner)
    assert (discard > 0.99).all() and (discard <= 1.0 + 1e-6).all(), 'a full outward increment at the bound is discarded'
    hold = torch.zeros(n, 44)
    H22MITAction.process_actions(owner, hold)
    torch.testing.assert_close(H22MITAction.feedforward_command.fget(owner), torch.ones(n, 22), msg='zero holds')
    assert not H22MITAction.feedforward_discard_increments.fget(owner).any(), 'holding the bound discards nothing'
    inward = torch.zeros(n, 44)
    inward[:, 22:] = -1000000.0
    H22MITAction.process_actions(owner, inward)
    assert (H22MITAction.feedforward_command.fget(owner) < 1.0).all(), 'an inward request leaves the bound at once'
    owner._controller.reset(torch.zeros(n, 22), [1])
    torque = H22MITAction.feedforward_torque.fget(owner)
    assert not torque[1].any() and torque[0].abs().gt(0).all() and torque[2].abs().gt(0).all()

def test_training_requires_the_over_limit_term_that_charges_the_discard():
    from manipulation.tasks.kestrel.core.checkpoint.shared_contract import (
        validate_hand_feedforward_discard_term,
    )
    from manipulation.tasks.kestrel.core.mdp.rewards import hand_command_over_limit_cost

    def env(active, func, weight):
        cfg = SimpleNamespace(func=func, weight=weight)
        return SimpleNamespace(reward_manager=SimpleNamespace(active_terms=active, get_term_cfg=lambda _: cfg))
    validate_hand_feedforward_discard_term(env(['hand_command_over_limit_cost'], hand_command_over_limit_cost, -0.15))
    for bad in (env([], hand_command_over_limit_cost, -0.15), env(['hand_command_over_limit_cost'], object(), -0.15),
                env(['hand_command_over_limit_cost'], hand_command_over_limit_cost, 0.0)):
        with pytest.raises(ValueError, match='hand_command_over_limit_cost'):
            validate_hand_feedforward_discard_term(bad)

def test_reset_preloads_and_restores_beyond_the_bound_are_rejected():
    n = 2
    effort = torch.linspace(0.2, 3.3, 22).repeat(n, 1)
    owner = _increment_owner(n, effort, torch.linspace(0.6, 23.5, 22).repeat(n, 1))
    ids = torch.tensor([1])
    H22MITAction.validate_feedforward(owner, ids, effort[1:].clone(), what='at the bound')
    beyond = effort[1:].clone()
    beyond[0, 5] *= 1.01
    with pytest.raises(ValueError, match='feed-forward bound'):
        H22MITAction.validate_feedforward(owner, ids, beyond, what='A reset feed-forward torque')
    with pytest.raises(ValueError, match='feed-forward bound'):
        H22MITAction.validate_feedforward(owner, ids, -beyond, what='A restored continuation feed-forward torque')


def test_a_held_up_near_start_holds_its_reset_feedforward_clamped_per_joint_and_every_reader_sees_it():
    """The Kestrel held-up near start (core/mdp/arm_reset.py, user 12-18): set_reset_feedforward stages a torque
    that the hand's next reset holds - clamped per joint to +-E (the near hold check's rule), the target the measured
    joints - and every reader of the held feed-forward sees it: the actuator's effort target, feedforward_command
    (tau / E), the split state's f (tau / Kp s, inside +-f_max) with p = 0. A staging waits for its environment's
    reset, an environment reset without one holds zero, and a staging is consumed."""
    from tests.kestrel.fakes import HAND_EFFORT, h22_hand_term

    hand = h22_hand_term(3)
    joints = torch.linspace(-0.3, 0.3, 22)
    hand._asset.data.joint_pos.torch[:] = joints
    request = torch.linspace(-0.9, 0.9, 22).repeat(2, 1)  # beyond E = 0.5 on the outer joints
    hand.set_reset_feedforward(torch.tensor([0, 2]), request)
    hand.reset(torch.tensor([0, 1]))
    held = request[0].clamp(-HAND_EFFORT, HAND_EFFORT)
    assert float(held.abs().max()) == HAND_EFFORT and bool((request[0].abs() > HAND_EFFORT).any())
    torch.testing.assert_close(hand.feedforward_torque[0], held)
    assert not hand.feedforward_torque[1:].any()
    torch.testing.assert_close(hand._asset.written['set_effort_index']['value'][0], held)
    torch.testing.assert_close(hand.controller.joint_pos_target[0], joints)
    torch.testing.assert_close(hand.feedforward_command[0], held / HAND_EFFORT)
    split = hand.split_state()
    assert not split[0, 0].any()
    torch.testing.assert_close(split[0, 1], held / hand.feedforward_increment[0])
    assert bool((split[0, 1].abs() <= split[0, 4] * (1.0 + 1.0e-6)).all())
    hand.reset(torch.tensor([2]))
    torch.testing.assert_close(hand.feedforward_torque[2], held)
    hand.reset(torch.tensor([0]))
    assert not hand.feedforward_torque[0].any()

def test_the_scales_validator_ignores_key_order():
    entry = {'joints': [f'j{index}' for index in range(22)], 'position_increment_rad': [0.02] * 22, 'increment_nm': [0.1] * 22, 'effort_nm': [0.5] * 22, 'control_dt_s': 0.05}
    shuffled = {key: entry[key] for key in reversed(list(entry))}
    require_equal(shuffled, entry, {}, what='feed-forward scales')
    _roundtrip_shared({'hand_actuation': {'feedforward_scales': shuffled}})


def test_shared_contract_storage_round_trip():
    _roundtrip_shared({"supplemental": {"value": 1}})

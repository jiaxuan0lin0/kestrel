from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from manipulation.controllers import H22MITController, H22MITControllerCfg
from manipulation.tasks.kestrel.core.control.joint_index import (
    joint_effort_limits,
)
from manipulation.tasks.kestrel.core.rl.model.action_distribution import (
    SqrtGaussianDistribution,
)
from manipulation.tasks.kestrel.core.rl.model.action_mapping import action_group_sizes
from manipulation.tasks.kestrel.core.rl.ppo import kl_group_split
from tests.kestrel.core.test_observations import _TensorProperty


from manipulation.tasks.kestrel.core.rl.model import model as models

BASE = 6

def test_all_latent_stds_start_equal_and_the_contract_is_the_50_dim_map():
    ff = SqrtGaussianDistribution(50)
    torch.testing.assert_close(ff.log_std_param.detach(), torch.full((50,), math.log(0.35)))
    with pytest.raises(TypeError):
        SqrtGaussianDistribution(50, feedforward_init_std=0.1)
    with pytest.raises(TypeError):
        SqrtGaussianDistribution(50, feedforward_gain=1.0)
    assert ff.action_group_sizes.tolist() == [3, 3] + [1] * 44
    ff.update(torch.zeros(4, 50))
    assert ff.entropy_per_group.shape == (4, 46)
    assert SqrtGaussianDistribution(50).load_state_dict(ff.state_dict()) is not None
    legacy = {**ff.state_dict(), 'action_group_sizes': torch.tensor([3, 3] + [1] * 22)}
    with pytest.raises(RuntimeError, match='action group contract'):
        SqrtGaussianDistribution(50).load_state_dict(legacy, strict=False)
    for width in (28, 40):
        with pytest.raises(ValueError, match='action layout'):
            SqrtGaussianDistribution(width)

def test_the_controller_holds_a_feedforward_torque_until_the_next_joint_target():
    controller = H22MITController(H22MITControllerCfg(), num_envs=2, num_joints=22, device='cpu')
    controller.reset(torch.zeros(2, 22))
    effort = torch.linspace(-1.0, 1.0, 44).reshape(2, 22)
    controller.set_feedforward_effort(effort)
    torch.testing.assert_close(controller.compute()[2], effort)
    controller.set_bounded_command(torch.zeros(2, 22), torch.zeros(2, 22), torch.tensor([-1.0, 1.0]).repeat(2, 22, 1))
    assert not controller.feedforward_effort.any(), 'a new joint target clears it'
    with pytest.raises(ValueError, match='non-finite'):
        controller.set_feedforward_effort(torch.full((2, 22), float('nan')))
    with pytest.raises(ValueError, match='shape'):
        controller.set_feedforward_effort(torch.zeros(2, 21))

def test_the_kl_split_sums_to_the_kl_the_learning_rate_uses():
    torch.manual_seed(3)
    old = (torch.randn(16, 50), torch.rand(16, 50) + 0.2)
    new = (torch.randn(16, 50), torch.rand(16, 50) + 0.2)
    parts = kl_group_split(old, new)
    assert parts.shape == (5,)
    torch.testing.assert_close(parts[:4].sum(), SqrtGaussianDistribution(50).kl_divergence(old, new).mean())
    assert 0.0 < float(parts[4]) <= 1.0, "the top 1 % elements' share of the KL"
    assert kl_group_split(old, (old[0], new[1]))[2] == 0, 'no mean shift, no feed-forward mean term'
    assert kl_group_split(old, (new[0], old[1]))[3] == 0, 'no std change, no feed-forward std term'
    assert kl_group_split((old[0][:, :28], old[1][:, :28]), (new[0][:, :28], new[1][:, :28])) is None
    assert kl_group_split((old[0],), (new[0],)) is None

def test_effort_limits_come_from_the_actuator_models_by_joint_index():
    n = 2
    implicit = SimpleNamespace(joint_indices=list(range(BASE)), is_implicit_model=True)
    order = list(reversed(range(BASE, BASE + 22)))
    hand = SimpleNamespace(joint_indices=order, effort_limit=torch.arange(1.0, 23.0).repeat(n, 1), is_implicit_model=False)
    # An implicit group's limits are the articulation's joint effort limits (the solver's drive clamp); an explicit
    # group's are its own (core/control/joint_index.NewtonPDGroup).
    articulation_limits = torch.zeros(n, BASE + 22)
    articulation_limits[:, :BASE] = 200.0
    robot = SimpleNamespace(actuators={'base': implicit, 'hand': hand}, data=SimpleNamespace(
        joint_pos=_TensorProperty(torch.zeros(n, BASE + 22)), joint_effort_limits=_TensorProperty(articulation_limits)))
    limits = joint_effort_limits(robot)
    torch.testing.assert_close(limits[:, BASE:], torch.arange(22.0, 0.0, -1.0).repeat(n, 1))
    assert (limits[:, :BASE] == 200.0).all()
    explicit = joint_effort_limits(robot, explicit_only=True)
    assert torch.isnan(explicit[:, :BASE]).all(), 'implicit models add no feed-forward to a PD torque'
    torch.testing.assert_close(explicit[:, BASE:], limits[:, BASE:])

def test_joint_load_penalty_counts_actuator_and_stop_loads_relative_to_effort_limits(monkeypatch):
    from isaaclab.managers import RewardTermCfg

    from manipulation.tasks.kestrel.core.mdp import rewards
    from manipulation.tasks.kestrel.core.mdp.rewards import (
        HandJointLoadCost,
    )
    n, joints = (2, BASE + 22)
    hand_ids = list(range(BASE, BASE + 22))
    base = SimpleNamespace(joint_indices=list(range(BASE)), is_implicit_model=True)
    hand_order = list(reversed(hand_ids))
    hand_limits = torch.full((n, 22), 1.864)
    hand_limits[:, hand_order.index(BASE + 1)] = 1.0
    hand_act = SimpleNamespace(joint_indices=hand_order, effort_limit=hand_limits, is_implicit_model=False)
    forces = torch.zeros(n, joints)
    forces[1, BASE + 1] = 0.891
    forces[1, BASE + 7] = 1.864
    robot = SimpleNamespace(actuators={'base': base, 'h22_hand': hand_act}, data=SimpleNamespace(
        joint_pos=_TensorProperty(torch.zeros(n, joints)), joint_effort_limits=_TensorProperty(torch.full((n, joints), 200.0))))
    # The projected joint forces of the articulation (Newton's reader, manipulation/controllers/projected_joint_force.py).
    monkeypatch.setattr(rewards, 'projected_joint_forces', lambda articulation: forces)
    hand = SimpleNamespace(_asset=robot, _joint_ids=hand_ids)
    env = SimpleNamespace(num_envs=n, device='cpu', step_dt=0.05, action_manager=SimpleNamespace(get_term=lambda name: hand))
    term = HandJointLoadCost(RewardTermCfg(func=HandJointLoadCost, weight=-0.01), env)
    # A cost rate per second (60 Hz line): the reward manager's weight x rate x dt integrates the same load to the same
    # cost per second at any control rate; the stages' weight -0.22 / s is the 20 Hz recipe's -0.011 per step.
    rate = term(env)
    torch.testing.assert_close(rate, torch.tensor([0.0, 0.891 ** 2 + 1.0]), atol=1e-05, rtol=0.0)
    from manipulation.tasks.kestrel.core.mdp.rewards import HAND_JOINT_LOAD_COST_WEIGHT_PER_S

    assert HAND_JOINT_LOAD_COST_WEIGHT_PER_S == pytest.approx(-0.011 * 20)
    for step_dt in (0.05, 1.0 / 60.0):
        env.step_dt = step_dt
        one_second = sum(float(term(env)[1]) * HAND_JOINT_LOAD_COST_WEIGHT_PER_S * step_dt for _ in range(round(1 / step_dt)))
        assert one_second == pytest.approx(-0.22 * (0.891 ** 2 + 1.0), rel=1e-5)
    env.step_dt = 0.05
    hand_act.effort_limit = torch.zeros(n, 22)
    with pytest.raises(ValueError, match='effort limit'):
        HandJointLoadCost(RewardTermCfg(func=HandJointLoadCost, weight=-0.01), env)

from __future__ import annotations
import copy
import math
from functools import partial
from types import SimpleNamespace
import pytest
import torch

from tests.kestrel.fakes import LiveSensing
from tensordict import TensorDict
import manipulation.tasks.kestrel.core.rl.model.model as model_module
from manipulation.tasks.kestrel.core.rl.distributed_normalization import (
    DistributedEmpiricalNormalization,
    GoalErrorAwareNormalization,
)
from tests.kestrel.fakes import dex_cube_env
from manipulation.tasks.kestrel.core.mdp.observations import (
    GoalErrorMagnitudeObservation,
)
from manipulation.tasks.kestrel.core.mdp.observations import GOAL_ERROR_DIM
from manipulation.tasks.kestrel.core.mdp.observations import (
    POLICY_OBSERVATION_DIM,
)
from manipulation.tasks.kestrel.core.mdp.observations import (
    goal_error_magnitude,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_position_numerical_samples_without_clipping(dtype):
    distances = torch.tensor([0.0, 0.01, 0.05, 0.1, 0.15, 0.3], dtype=dtype)
    errors = torch.zeros(len(distances), 3, dtype=dtype)
    errors[:, 0] = distances
    values = goal_error_magnitude(errors, torch.zeros_like(errors))[:, 0]
    expected = torch.tensor(
        [math.asinh(float(d) / 0.05) / math.asinh(0.1 / 0.05) for d in distances],
        dtype=dtype,
    )
    torch.testing.assert_close(values, expected)
    assert torch.isfinite(values).all()
    assert torch.all(values.diff() > 0)
    assert values[0] == 0
    assert values[3].item() == pytest.approx(1.0)
    assert values[4] > 1
    assert values[-1] > 1
    print(f"position ({dtype}): {values.tolist()}")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_rotation_numerical_samples(dtype):
    degrees = [0.0, 1.0, 5.0, 10.0, 30.0, 90.0, 180.0]
    errors = torch.zeros(len(degrees), 3, dtype=dtype)
    errors[:, 1] = torch.deg2rad(torch.tensor(degrees, dtype=dtype))
    values = goal_error_magnitude(torch.zeros_like(errors), errors)[:, 1]
    expected = torch.tensor(
        [
            math.asinh(math.radians(a) / (math.pi / 18)) / math.asinh(18.0)
            for a in degrees
        ],
        dtype=dtype,
    )
    torch.testing.assert_close(values, expected)
    assert torch.isfinite(values).all()
    assert torch.all(values.diff() > 0)
    assert values[0] == 0
    assert values[3].item() == pytest.approx(0.246, abs=0.001)
    assert values[4].item() == pytest.approx(0.51, abs=0.003)
    assert values[-1].item() == pytest.approx(1.0)
    print(f"rotation ({dtype}): {values.tolist()}")


def test_the_arms_state_inputs_are_their_value_over_their_scale_at_any_size():
    """No state input is cut (user 12-25): beyond a joint's limits, its speed limit or a position's scale the column keeps
    growing in proportion. Row 0 lies inside every scale, row 1 outside."""
    import manipulation.tasks.kestrel.core.mdp.observations as observations

    def rows(inside, outside, width):
        return torch.tensor([[inside], [outside]]).expand(2, width).clone()

    def data(**values):
        return SimpleNamespace(data=SimpleNamespace(**{name: SimpleNamespace(torch=v) for name, v in values.items()}))

    identity = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(2, 4)
    limits = torch.tensor([-1.0, 3.0])
    term = object.__new__(observations.ArmProprioceptionObservation)
    term._arm_joint_ids, term._hand_joint_ids = list(range(7)), list(range(7, 29))
    term._arm_joint_limits, term._safe_hand_joint_limits = limits.expand(2, 7, 2), limits.expand(2, 22, 2)
    term._robot = data(
        root_link_pose_w=torch.cat((torch.zeros(2, 3), identity), 1), root_link_vel_w=torch.zeros(2, 6),
        joint_pos=torch.cat((rows(2.0, 4.0, 7), rows(1.5, -2.0, 22)), 1),
        joint_vel=torch.cat((rows(1.0, -6.0, 7), rows(5.0, 17.0, 22)), 1),
        joint_vel_limits=torch.cat((rows(2.0, 2.0, 7), rows(10.0, 10.0, 22)), 1),
        body_link_pose_w=torch.cat((rows(0.3, 1.4, 3), identity), 1)[:, None],
        body_link_vel_w=torch.cat((rows(0.6, 4.5, 3), rows(1.0, -5.0, 3)), 1)[:, None])
    term._palm_body_id = 0
    term._arm_action = SimpleNamespace(held_target=rows(2.4, 10.0, 7), velocity=rows(0.2, 0.4, 7), max_joint_speed=rows(0.8, 0.8, 7))
    term._hand_action = SimpleNamespace(controller=SimpleNamespace(joint_pos_target=rows(1.9, 4.0, 22)))
    term._sensors = LiveSensing(term)
    expected = torch.cat((rows(0.3, 1.4, 3), torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).expand(2, 6), rows(0.2, 1.5, 3),
                          rows(0.4, -2.0, 3), rows(0.5, 1.5, 7), rows(0.5, -3.0, 7), rows(0.1, 1.5, 7), rows(0.25, 0.5, 7),
                          rows(0.25, -1.5, 22), rows(0.5, 1.7, 22), rows(0.1, 1.5, 22)), 1)
    torch.testing.assert_close(term(None), expected, atol=1e-6, rtol=0)
    goal = object.__new__(observations.GoalErrorObservation)
    goal._robot = data(joint_pos=term._robot.data.joint_pos.torch, soft_joint_pos_limits=limits.expand(2, 29, 2))
    goal._hand_joint_ids, goal._sensors = term._hand_joint_ids, LiveSensing(goal)
    goal._tracker = SimpleNamespace(final_target_hand_q=rows(1.9, 4.0, 22), goal_pose_error=lambda: (torch.zeros(2, 3), torch.zeros(2, 3)),
                                    cfg=SimpleNamespace(goal_position_smoothing_m=0.01, goal_rotation_smoothing_rad=0.05))
    torch.testing.assert_close(goal(None)[:, -22:], rows(0.1, 1.5, 22), atol=1e-6, rtol=0)


def _magnitude_term(tracker, *, reference_scale_m=0.1):
    term = object.__new__(GoalErrorMagnitudeObservation)
    term._sensors = LiveSensing(term)
    term._tracker, term._robot, term._object = (tracker, tracker._robot, tracker._asset)
    term._palm_body_id = 0
    return partial(term, pos_reference_scale_m=reference_scale_m)


def test_shortest_rotation_angle_and_goal_changes_are_read_directly():
    object_pose = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32
    )
    palm_pose = object_pose.clone()
    palm_pose[:, 0] = 0.1
    angle = math.radians(270.0)
    palm_pose[:, 3:7] = torch.tensor(
        [math.sin(angle / 2), 0.0, 0.0, math.cos(angle / 2)], dtype=torch.float32
    )
    target_position = torch.zeros(1, 3, dtype=torch.float32)
    tracker = SimpleNamespace(
        _robot=SimpleNamespace(
            data=SimpleNamespace(
                body_link_pose_w=SimpleNamespace(torch=palm_pose[:, None])
            )
        ),
        _asset=SimpleNamespace(
            data=SimpleNamespace(root_link_pose_w=SimpleNamespace(torch=object_pose))
        ),
        final_target_palm_position_object=target_position,
        final_target_palm_quaternion_object=object_pose[:, 3:7],
    )
    term = _magnitude_term(tracker)
    result = term(None)
    torch.testing.assert_close(
        result,
        torch.tensor(
            [[math.asinh(2.0) / math.asinh(2.0), math.asinh(9.0) / math.asinh(18.0)]],
            dtype=torch.float32,
        ),
    )
    palm_pose[:, 3:7].neg_()
    torch.testing.assert_close(term(None), result)
    target_position[:, 0] = 0.1
    assert term(None)[0, 0] == 0


def _models(monkeypatch, *, normalization=True):
    obs = TensorDict(
        {"policy": torch.randn(4, POLICY_OBSERVATION_DIM)}, [4]
    )
    # The object-index column is an index into the model's object table (one object here), not a random real.
    obs["policy"][:, model_module.OBJECT_INDEX_COLUMN] = 0
    kwargs = dict(
        obs=obs,
        obs_groups={"actor": ["policy"], "critic": ["policy"]},
        hidden_dims=[16, 8],
        obs_normalization=normalization,
    )
    actor = model_module.GoalConditionedPointNetModel(
        **kwargs,
        obs_set="actor",
        output_dim=50,
        distribution_cfg={
            "class_name": "manipulation.tasks.kestrel.core.rl.model.action_distribution:SqrtGaussianDistribution"
        },
    )
    critic = model_module.GoalConditionedPointNetModel(**kwargs, obs_set="critic", output_dim=1)
    actor, critic
    optimizer = torch.optim.Adam(
        [*actor.parameters(), *critic.parameters()], lr=0.0001, amsgrad=True
    )
    return (SimpleNamespace(actor=actor, critic=critic, optimizer=optimizer), obs)


def test_normalizer_has_fresh_magnitude_history_and_preserves_old_update_arithmetic():
    legacy = DistributedEmpiricalNormalization(167)
    normalizer = GoalErrorAwareNormalization(169, 2)
    legacy.update(torch.randn(7, 167))
    for name in ("_mean", "_var", "_std"):
        getattr(normalizer, name)[:, :167].copy_(getattr(legacy, name))
    normalizer.count.fill_(1000000)
    legacy.count.copy_(normalizer.count)
    batch = torch.randn(11, 169)
    normalizer.update(batch)
    legacy.update(batch[:, :167])
    for name in ("_mean", "_var", "_std"):
        assert torch.equal(getattr(normalizer, name)[:, :167], getattr(legacy, name))
    torch.testing.assert_close(
        normalizer._mean[:, 167:], batch[:, 167:].mean(0, keepdim=True)
    )
    torch.testing.assert_close(
        normalizer._var[:, 167:], batch[:, 167:].var(0, unbiased=False, keepdim=True)
    )
    assert normalizer.count == 1000011
    assert normalizer.goal_error_magnitude_count == 11
    restored = GoalErrorAwareNormalization(169, 2)
    restored.load_state_dict(normalizer.state_dict(), strict=True)
    torch.testing.assert_close(
        restored.state_dict(), normalizer.state_dict(), rtol=0, atol=0
    )
    restored.eval()
    before = copy.deepcopy(restored.state_dict())
    restored.update(batch)
    torch.testing.assert_close(restored.state_dict(), before, rtol=0, atol=0)


@pytest.mark.parametrize("normalization", [False, True])
def test_both_magnitudes_reach_actor_and_critic_and_never_the_std(monkeypatch, normalization):
    algorithm, obs = _models(monkeypatch, normalization=normalization)
    captured = {}
    for role in ("actor", "critic"):
        model = getattr(algorithm, role)
        non_point = model._compact_observations(obs)
        if normalization:
            reference = DistributedEmpiricalNormalization(172)
            assert (
                model.obs_normalizer.count
                == model.obs_normalizer.goal_error_magnitude_count
                == 0
            )
            for batch in (obs, obs * 2):
                model.update_normalization(batch)
                reference.update(model._compact_observations(batch))
            for name in ("_mean", "_var", "_std", "count"):
                torch.testing.assert_close(
                    getattr(model.obs_normalizer, name),
                    getattr(reference, name),
                    rtol=0,
                    atol=0,
                )
            assert model.obs_normalizer.goal_error_magnitude_count == 8
        model.eval()
        hook = model.mlp.register_forward_pre_hook(
            lambda module, args, key=role: captured.update(
                {key: args[0].detach().clone()}
            )
        )
        model(obs).square().mean().backward()
        hook.remove()
        torch.testing.assert_close(
            captured[role][:, 170:172], model.obs_normalizer(non_point)[:, 170:172]
        )
        assert (model.mlp[0].weight.grad[:, 170:172].abs().sum(dim=0) > 0).all()
    # The actor's std is its state-independent vector: the same on every row whatever the observation.
    algorithm.actor(obs, stochastic_output=True)
    std = algorithm.actor.distribution.std
    assert std.shape == (4, 50)
    assert torch.equal(std, algorithm.actor.block_log_std.detach()[0].exp().expand(4, -1))


import numpy as np
from manipulation.robots import H22_JOINT_NAMES
from manipulation.tasks.kestrel.core.mdp.observations import (
    ABSOLUTE_ERROR_MAGNITUDE_DIM,
)
from manipulation.tasks.kestrel.core.mdp.observations import (
    POLICY_OBSERVATION_DIM,
)
from manipulation.tasks.kestrel.core.mdp.observations import (
    FINAL_GRASP_TARGET_CONDITION_DIM,
)
from manipulation.tasks.kestrel.core.mdp.observations import (
    OBJECT_INDEX_DIM,
)
from manipulation.tasks.kestrel.core.scene.object_cloud import OBJECT_CLOUD_POINT_COUNT
from manipulation.tasks.kestrel.core.mdp.observations import (
    STATE_OBSERVATION_DIM,
)
from manipulation.tasks.kestrel.core.mdp.observations import (
    OBJECT_POSE_IN_PALM_DIM,
)
from manipulation.tasks.kestrel.core.mdp.observations import (
    TargetConditionObservation,
)
from manipulation.tasks.kestrel.core.mdp.observations import (
    ObjectPoseInPalmObservation,
)
from manipulation.tasks.kestrel.core.scene.object_cloud import (
    dex_cube_surface_points,
)


class _TensorProperty:
    def __init__(self, value: torch.Tensor) -> None:
        self.torch = value


def _identity_pose(batch_size: int) -> torch.Tensor:
    pose = torch.zeros(batch_size, 7, dtype=torch.float32)
    pose[:, 6] = 1.0
    return pose


def test_goal_conditioned_observation_layout_is_173d() -> None:
    from manipulation.tasks.kestrel.core.mdp.observations import (
        PolicyObservationCfg,
    )
    from manipulation.tasks.kestrel.core.rl.model.model import (
        OBJECT_INDEX_COLUMN,
    )

    cfg = PolicyObservationCfg()
    assert OBJECT_POSE_IN_PALM_DIM == 9
    # The state block: the proprioception and the object pose in the palm (no pose age: a critic input only).
    assert STATE_OBSERVATION_DIM == 108
    assert [name for name in vars(cfg) if hasattr(getattr(cfg, name), "func")][:3] == [
        "proprioception", "object_pose_in_palm", "goal_error"]
    assert OBJECT_INDEX_DIM == 1
    assert FINAL_GRASP_TARGET_CONDITION_DIM == 32
    assert GOAL_ERROR_DIM == 31
    assert POLICY_OBSERVATION_DIM == 173
    assert (
        POLICY_OBSERVATION_DIM
        == STATE_OBSERVATION_DIM
        + GOAL_ERROR_DIM
        + FINAL_GRASP_TARGET_CONDITION_DIM
        + ABSOLUTE_ERROR_MAGNITUDE_DIM
    )
    assert cfg.target_condition.func is TargetConditionObservation
    assert OBJECT_INDEX_COLUMN == STATE_OBSERVATION_DIM + GOAL_ERROR_DIM


def test_state_based_vision_is_pose_only_and_never_reads_velocity() -> None:
    palm_pose = _identity_pose(2).unsqueeze(1)
    object_pose = _identity_pose(2)
    object_pose[:, :3] = torch.tensor(
        [[0.1, -0.2, 0.3], [-0.4, 0.5, -0.6]], dtype=torch.float32
    )
    term = object.__new__(ObjectPoseInPalmObservation)
    term._sensors = LiveSensing(term)
    term._robot = SimpleNamespace(
        data=SimpleNamespace(body_link_pose_w=_TensorProperty(palm_pose))
    )
    term._object = SimpleNamespace(
        data=SimpleNamespace(root_link_pose_w=_TensorProperty(object_pose))
    )
    term._palm_body_id = 0
    observation = term(SimpleNamespace())
    assert observation.shape == (2, OBJECT_POSE_IN_PALM_DIM)
    torch.testing.assert_close(observation[:, :3], object_pose[:, :3])
    torch.testing.assert_close(
        observation[:, 3:],
        torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]] * 2, dtype=torch.float32),
    )


def test_dex_cube_cloud_is_2048_distinct_samples_of_its_faces() -> None:
    cloud = dex_cube_surface_points()
    assert (
        cloud.shape == (OBJECT_CLOUD_POINT_COUNT, 3)
        and len(np.unique(cloud, axis=0)) == OBJECT_CLOUD_POINT_COUNT
    )
    assert np.all(np.abs(cloud) <= 0.03 + 1e-07)
    assert np.all(np.isclose(np.abs(cloud), 0.03, atol=1e-07).any(axis=1)), (
        "every point on a face"
    )
    for axis in range(3):
        for side in (-0.03, 0.03):
            assert np.isclose(cloud[:, axis], side, atol=1e-07).any(), (
                "every face sampled"
            )


def test_final_condition_is_static_but_target_specific_per_environment() -> None:
    num_envs = 2
    target_position = torch.tensor(
        [[0.01, -0.02, 0.03], [-0.04, 0.05, -0.06]], dtype=torch.float32
    )
    target_quaternion = torch.zeros(num_envs, 4, dtype=torch.float32)
    target_quaternion[:, 3] = 1.0
    target_hand = torch.stack(
        (
            torch.linspace(-0.5, 0.5, len(H22_JOINT_NAMES)),
            torch.linspace(0.5, -0.5, len(H22_JOINT_NAMES)),
        )
    ).to(torch.float32)
    term = object.__new__(TargetConditionObservation)
    term._sensors, term._finite = LiveSensing(term), torch.ones(1, dtype=torch.bool)
    term._tracker = SimpleNamespace(
        final_target_palm_position_object=target_position,
        final_target_palm_quaternion_object=target_quaternion,
        final_target_hand_q=target_hand,
    )
    term._hand_joint_limits = torch.empty(
        num_envs, len(H22_JOINT_NAMES), 2, dtype=torch.float32
    )
    term._hand_joint_limits[..., 0] = -1.0
    term._hand_joint_limits[..., 1] = 1.0
    env = dex_cube_env()
    env.num_envs, env.live_pose = (num_envs, torch.randn(num_envs, 7))
    before = term(env)
    env.live_pose.normal_()
    after = term(env)
    assert before.shape == (num_envs, FINAL_GRASP_TARGET_CONDITION_DIM)
    assert torch.isfinite(before).all()
    torch.testing.assert_close(before, after)
    object_index, target_position_columns, target_hand_columns = (
        slice(0, 1),
        slice(1, 4),
        slice(10, 32),
    )
    assert torch.equal(
        before[:, object_index], torch.zeros(num_envs, 1, dtype=torch.float32)
    )
    assert not torch.equal(
        before[0, target_position_columns], before[1, target_position_columns]
    )
    assert not torch.equal(
        before[0, target_hand_columns], before[1, target_hand_columns]
    )
    torch.testing.assert_close(
        before[:, target_position_columns], target_position / 0.1
    )
    torch.testing.assert_close(before[:, target_hand_columns], target_hand)

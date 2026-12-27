from __future__ import annotations
import math
import torch
from isaaclab.utils.math import quat_apply
from manipulation.tasks.kestrel.core.mdp.random_open_hand import (
    HAND_GEOMETRY_MARGIN_M,
)
from manipulation.tasks.kestrel.core.mdp.random_open_hand import (
    lowest_open_hand_offset,
)
from manipulation.tasks.kestrel.core.mdp.random_open_hand import (
    open_hand_points_palm,
)
from manipulation.tasks.kestrel.core.mdp.random_open_hand import (
    random_palm_down_quaternions,
)


def test_the_open_hand_starts_its_clearance_above_the_object_top():
    points = torch.tensor(open_hand_points_palm(), dtype=torch.float64)
    torch.manual_seed(0)
    quaternion = random_palm_down_quaternions(
        512, math.radians(15.0), "cpu", torch.float64
    )
    offset = lowest_open_hand_offset(quaternion, points)
    rotated = quat_apply(
        quaternion[:, None, :].expand(-1, len(points), -1),
        points[None].expand(len(quaternion), -1, -1),
    )
    assert torch.allclose(offset, rotated[..., 2].amin(-1) - HAND_GEOMETRY_MARGIN_M)
    assert (
        offset <= -HAND_GEOMETRY_MARGIN_M + 1e-12
    ).all() and offset.min().item() > -0.09


import copy
from types import SimpleNamespace
from tests.kestrel.fakes import TensorProperty
import pytest
from isaaclab.utils.math import matrix_from_quat
from isaaclab.utils.math import quat_from_angle_axis
from isaaclab.utils.math import quat_mul
from manipulation.tasks.kestrel.core.mdp.random_open_hand import (
    PALM_DOWN_QUATERNION_XYZW,
)
from manipulation.tasks.kestrel.core.mdp.random_open_hand import (
    VIRTUAL_ROTATION_LIMIT_RAD,
)
from manipulation.tasks.kestrel.core.mdp.random_open_hand import (
    palm_down_quaternions,
)
from manipulation.tasks.kestrel.core.mdp.random_open_hand import (
    virtual_base_joints,
)
from manipulation.tasks.kestrel.core.mdp.random_open_hand import (
    virtual_base_quaternion,
)
from manipulation.tasks.kestrel.core.task_state.tracker import (
    TaskStateTracker,
)
from manipulation.tasks.kestrel.core.scene.scene_cfg import (
    INITIAL_HAND_ROOT_QUATERNION_XYZW,
)
from manipulation.tasks.kestrel.core.scene.scene_cfg import (
    OBJECT_INITIAL_POSITION_M,
)

TILT_LIMIT_RAD = math.radians(15.0)


def _random_quaternions(count: int) -> torch.Tensor:
    quaternion = torch.randn(count, 4, dtype=torch.float64)
    return quaternion / torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True)


def _heading_pitch_roll(
    quaternion_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inverse of palm_down_quaternions: the fingers (palm +Z) point along the heading at elevation -pitch, and the
    lateral axis (palm +Y) rises by cos(pitch) sin(roll)."""
    matrix = matrix_from_quat(quaternion_w.double())
    fingers, lateral = (matrix[..., 2], matrix[..., 1])
    pitch = -torch.asin(fingers[:, 2].clamp(-1.0, 1.0))
    return (
        torch.atan2(fingers[:, 1], fingers[:, 0]),
        pitch,
        torch.asin((lateral[:, 2] / torch.cos(pitch)).clamp(-1.0, 1.0)),
    )


def _axis(index: int, count: int) -> torch.Tensor:
    axis = torch.zeros(count, 3, dtype=torch.float64)
    axis[:, index] = 1.0
    return axis


def _chain_quaternion(roll, pitch, yaw) -> torch.Tensor:
    """The palm orientation the virtual chain gives in the articulation-root frame: Rx(roll) Ry(pitch) Rz(yaw)."""
    return virtual_base_quaternion(torch.stack((roll, pitch, yaw), dim=-1))


def test_virtual_base_quaternion_is_the_chain_rotation():
    torch.manual_seed(9)
    angles = torch.empty(256, 3, dtype=torch.float64).uniform_(
        -2 * math.pi, 2 * math.pi
    )
    count = angles.shape[0]
    expected = quat_mul(
        quat_mul(
            quat_from_angle_axis(angles[:, 0], _axis(0, count)),
            quat_from_angle_axis(angles[:, 1], _axis(1, count)),
        ),
        quat_from_angle_axis(angles[:, 2], _axis(2, count)),
    )
    torch.testing.assert_close(virtual_base_quaternion(angles), expected)
    roll = matrix_from_quat(
        virtual_base_quaternion(
            angles * torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
        )
    )
    torch.testing.assert_close(
        roll[:, 0, 0], torch.ones(count, dtype=torch.float64), msg="roll turns about x"
    )


def test_virtual_base_joints_invert_the_chain_everywhere_including_the_pitch_singularity():
    torch.manual_seed(3)
    quaternion = _random_quaternions(4096)
    angles = torch.tensor(
        [
            [0.4, math.pi / 2, -1.1],
            [-2.0, -math.pi / 2, 2.5],
            [1.0, math.pi / 2 - 1e-07, 0.3],
            [math.pi, 0.0, -math.pi],
        ],
        dtype=torch.float64,
    )
    quaternion = torch.cat((quaternion, _chain_quaternion(*angles.T)))
    position = torch.randn(quaternion.shape[0], 3, dtype=torch.float64)
    joints = virtual_base_joints(position, quaternion)
    torch.testing.assert_close(joints[:, :3], position)
    roll, pitch, yaw = joints[:, 3:].T
    assert bool(
        (roll.abs() <= math.pi).all()
        and (yaw.abs() <= math.pi).all()
        and (pitch.abs() <= math.pi / 2).all()
    )
    torch.testing.assert_close(
        matrix_from_quat(_chain_quaternion(roll, pitch, yaw)),
        matrix_from_quat(quaternion),
        atol=1e-06,
        rtol=0.0,
    )
    assert yaw[-4].item() == 0.0 and yaw[-3].item() == 0.0, (
        "the singular branch puts the whole turn on roll"
    )
    assert (
        virtual_base_joints(position.float(), quaternion.float()).dtype == torch.float32
    )


def test_widened_rotation_limits_cover_every_continuous_turn_from_a_start():
    assert VIRTUAL_ROTATION_LIMIT_RAD == pytest.approx(2 * math.pi - 0.01)
    assert VIRTUAL_ROTATION_LIMIT_RAD - math.pi > math.pi - 0.02


def test_open_hand_points_are_the_link_origins_below_the_palm():
    points = torch.tensor(open_hand_points_palm())
    assert points.shape == (33, 3)
    torch.testing.assert_close(points[0], torch.zeros(3))
    torch.testing.assert_close(
        points.amin(0), torch.tensor([0.0, -0.0311, 0.0]), atol=0.0005, rtol=0.0
    )
    torch.testing.assert_close(
        points.amax(0), torch.tensor([0.0154, 0.1233, 0.2034]), atol=0.0005, rtol=0.0
    )
    assert torch.linalg.vector_norm(points, dim=-1).max().item() == pytest.approx(
        0.2037, abs=0.0005
    )


def test_palm_down_is_the_articulation_roots_orientation():
    torch.testing.assert_close(
        torch.tensor(PALM_DOWN_QUATERNION_XYZW),
        torch.nn.functional.normalize(
            torch.tensor(INITIAL_HAND_ROOT_QUATERNION_XYZW), dim=0
        ),
    )
    down = matrix_from_quat(
        torch.tensor([PALM_DOWN_QUATERNION_XYZW], dtype=torch.float64)
    )[0]
    torch.testing.assert_close(
        down[:, 0],
        torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64),
        msg="palm normal down",
    )
    torch.testing.assert_close(
        down[:, 2],
        torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64),
        msg="fingers along +X",
    )


def test_palm_down_quaternions_turn_the_heading_and_tilt_by_pitch_and_roll():
    torch.manual_seed(7)
    count = 512
    heading = torch.empty(count, dtype=torch.float64).uniform_(-math.pi, math.pi)
    pitch, roll = torch.empty(2, count, dtype=torch.float64).uniform_(-1.2, 1.2)
    quaternion = palm_down_quaternions(heading, pitch, roll)
    torch.testing.assert_close(
        torch.linalg.vector_norm(quaternion, dim=-1),
        torch.ones(count, dtype=torch.float64),
    )
    for recovered, expected in zip(
        _heading_pitch_roll(quaternion), (heading, pitch, roll)
    ):
        torch.testing.assert_close(recovered, expected)
    normal = matrix_from_quat(quaternion)[..., 0]
    torch.testing.assert_close(normal[:, 2], -torch.cos(pitch) * torch.cos(roll))
    zero = torch.zeros(count, dtype=torch.float64)
    flat = matrix_from_quat(palm_down_quaternions(heading, zero, zero))
    torch.testing.assert_close(
        flat[..., 0],
        torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64).expand(count, 3),
    )


def test_random_palm_down_quaternions_cover_the_heading_within_the_tilt_limit():
    torch.manual_seed(11)
    heading, pitch, roll = _heading_pitch_roll(
        random_palm_down_quaternions(40000, TILT_LIMIT_RAD, "cpu", torch.float64)
    )
    assert (
        heading.min().item() < -0.99 * math.pi and heading.max().item() > 0.99 * math.pi
    )
    assert (
        torch.cos(heading).mean().abs().item() < 0.02
        and torch.sin(heading).mean().abs().item() < 0.02
    )
    for angle in (pitch, roll):
        assert (
            angle.abs().max().item() <= TILT_LIMIT_RAD + 1e-09
            and angle.abs().max().item() > 0.99 * TILT_LIMIT_RAD
        )
        assert angle.mean().abs().item() < 0.005
        assert angle.var().item() == pytest.approx(TILT_LIMIT_RAD**2 / 3, rel=0.03), (
            "uniform"
        )
    assert abs(torch.corrcoef(torch.stack((pitch, roll)))[0, 1].item()) < 0.02


def test_reset_hands_the_object_pose_to_the_task_state():
    env, term = _minimal_reset_for_hooks(16)
    tracker = env.action_manager.get_term("task_state")
    received = {}
    original = tracker.set_object_reset_pose
    tracker.set_object_reset_pose = lambda ids, position: (
        received.update(ids=ids),
        original(ids, position),
    )
    term._apply_reset(env, None, (-math.pi, math.pi))
    torch.testing.assert_close(received["ids"], torch.arange(16))
    torch.testing.assert_close(
        tracker.object_reset_position_w, env.object.written_pose[:, :3]
    )
    torch.testing.assert_close(
        tracker._default_object_z(), env.object.written_pose[:, 2]
    )
    ids = torch.tensor([3, 9])
    before = tracker.object_reset_position_w.clone()
    env.scene.env_origins[ids, 0] += 2
    term._apply_reset(env, ids, (-math.pi, math.pi))
    torch.testing.assert_close(
        tracker.object_reset_position_w[ids], env.object.written_pose[:, :3]
    )
    untouched = torch.ones(16, dtype=torch.bool)
    untouched[ids] = False
    torch.testing.assert_close(
        tracker.object_reset_position_w[untouched], before[untouched]
    )


@pytest.mark.parametrize(
    "change",
    [
        dict(hand_xy_offset_m=-0.01),
        dict(hand_tilt_limit_rad=float("nan")),
        dict(hand_height_range_m=(0.7, 0.5)),
        dict(hand_height_range_m=(0.5,)),
        dict(object_yaw_range_rad=(1.0, -1.0)),
    ],
)
def test_invalid_random_start_configurations_fail_at_construction(change):
    from isaaclab.managers import EventTermCfg
    from manipulation.tasks.kestrel.core.mdp.reset import ResetScene

    params = dict(
        object_yaw_range_rad=(-math.pi, math.pi), hand_height_range_m=(0.5, 0.7)
    )
    params.update(change)
    with pytest.raises(ValueError):
        ResetScene(
            EventTermCfg(func=ResetScene, params=params),
            SimpleNamespace(num_envs=2, device="cpu"),
        )


def test_zero_hover_clearance_is_rejected():
    from manipulation.tasks.kestrel.core.mdp.reset import ResetScene

    with pytest.raises(ValueError, match="finite positive"):
        ResetScene._validate_ranges(dict(hand_object_clearance_m=0.0))


def test_ranges_cannot_change_after_construction():
    from manipulation.tasks.kestrel.core.mdp.reset import ResetScene

    term = object.__new__(ResetScene)
    constructed = ((0.5, 0.7), math.radians(15), 0.05)
    term._check_unchanged(constructed, constructed)
    for change in (
        ((0.5, 0.8), constructed[1], 0.05),
        (constructed[0], 0.1, 0.05),
        (*constructed[:2], 0.0),
    ):
        with pytest.raises(ValueError, match="cannot change"):
            term._check_unchanged(change, constructed)


def test_a_start_height_the_open_hand_could_reach_the_object_from_fails_at_construction():
    from tests.kestrel.fakes import FakeObject
    from manipulation.tasks.kestrel.core.mdp.reset import ResetScene

    term = object.__new__(ResetScene)
    term._object, term._object_catalog, term._table_surface_height_m = (
        FakeObject(2),
        None,
        0.0,
    )
    term._random_start = dict(
        hand_object_clearance_m=None, hand_height_range_m=(0.2, 0.7)
    )
    with pytest.raises(ValueError, match="raise hand_height_range_m"):
        term._validate_start_clearance()
    term._random_start["hand_height_range_m"] = (0.26, 0.7)
    term._validate_start_clearance()


TARGET_POSITION_OBJECT = (-0.09, -0.01, 0.08)
TARGET_QUATERNION_OBJECT = (0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5))


def _goal_tracker(
    object_pose: torch.Tensor, palm_pose: torch.Tensor
) -> TaskStateTracker:
    tracker = object.__new__(TaskStateTracker)
    tracker._asset = SimpleNamespace(
        data=SimpleNamespace(root_link_pose_w=TensorProperty(object_pose))
    )
    tracker._robot = SimpleNamespace(
        data=SimpleNamespace(body_link_pose_w=TensorProperty(palm_pose[:, None]))
    )
    tracker._init_object_reset_state(object_pose[:, :3], palm_body_id=0)
    tracker._final_target_palm_position_object = torch.tensor(
        TARGET_POSITION_OBJECT
    ).repeat(len(object_pose), 1)
    tracker._final_target_palm_quaternion_object = torch.tensor(
        TARGET_QUATERNION_OBJECT
    ).repeat(len(object_pose), 1)
    return tracker


def test_the_goal_errors_to_the_final_target_follow_the_object():
    count = 64
    torch.manual_seed(13)
    object_pose = torch.tensor([*OBJECT_INITIAL_POSITION_M, 0.0, 0.0, 0.0, 1.0]).repeat(
        count, 1
    )
    palm_pose = torch.tensor(
        [
            *(a + b for a, b in zip(OBJECT_INITIAL_POSITION_M, TARGET_POSITION_OBJECT)),
            *TARGET_QUATERNION_OBJECT,
        ]
    ).repeat(count, 1)
    position, rotation = TaskStateTracker.final_target_pose_errors(
        _goal_tracker(object_pose, palm_pose)
    )
    torch.testing.assert_close(position, torch.zeros(count, 3), atol=1e-06, rtol=0.0)
    torch.testing.assert_close(rotation, torch.zeros(count, 3), atol=1e-06, rtol=0.0)
    palm_pose[:, :3] += torch.randn(count, 3) * 0.02
    before = TaskStateTracker.final_target_pose_errors(
        _goal_tracker(object_pose, palm_pose)
    )
    yaw = torch.empty(count).uniform_(-math.pi, math.pi)
    turn = quat_from_angle_axis(yaw, _axis(2, count).float())
    shift = torch.cat((torch.randn(count, 2) * 0.05, torch.zeros(count, 1)), dim=-1)
    moved_object, moved_palm = (object_pose.clone(), palm_pose.clone())
    moved_object[:, 3:7] = quat_mul(turn, object_pose[:, 3:7])
    moved_palm[:, :3] = (
        quat_apply(turn, palm_pose[:, :3] - object_pose[:, :3])
        + object_pose[:, :3]
        + shift
    )
    moved_object[:, :3] += shift
    moved_palm[:, 3:7] = quat_mul(turn, palm_pose[:, 3:7])
    after = TaskStateTracker.final_target_pose_errors(
        _goal_tracker(moved_object, moved_palm)
    )
    for first, second in zip(before, after):
        torch.testing.assert_close(first, second, atol=1e-05, rtol=0.0)
    assert before[0].abs().max().item() > 0.01


def test_core_reset_hook_order_and_random_draws_are_preserved():
    from tests.kestrel.fakes import FakeSim
    from types import SimpleNamespace as NS
    from manipulation.tasks.kestrel.core.mdp.reset import ResetScene as Base

    events = []

    n = 5
    pose = torch.zeros(n, 7)
    pose[:, 6] = 1

    class Template(Base):
        def _outcome_candidates(self, ids):
            events.append("outcome_candidates")
            return ids

        def _record_target_outcomes(self, env, ids):
            events.append("record_outcomes")
            self.recorded = ids.clone()

        def _sample_start(self, env, ids, root_pose, yaw_range):
            events.append("sample_start")
            assert torch.equal(root_pose[:, :3], env.scene.env_origins[ids])
            yaw = torch.rand(len(ids))
            root_pose[:, 0] += yaw
            return NS(
                slots=torch.arange(len(ids)) % 2,
                yaw=yaw,
                settled_position=root_pose[:, :3].clone(),
            )

        def _hand_start(self, env, ids, joint_position, root_pose, start):
            events.append("hand_start")
            assert torch.equal(self.object_written, root_pose)
            return joint_position + torch.rand_like(joint_position)

        def _after_write(self, env, ids, start):
            events.append("after_write")
            assert torch.equal(self._episode_target_slot[ids], start.slots)
            assert "write_joint_velocity" in events

    term = object.__new__(Template)
    term._broadphase_primed, term._object_catalog = False, None

    def write_object(**kw):
        events.append("write_object_pose")
        term.object_written = kw["root_pose"].clone()

    def set_reset(ids, position):
        events.append("set_object_reset_pose")
        term.reset_position = position.clone()

    def set_goal(ids, **kw):
        events.append("set_episode_goal")
        term.goal = kw

    def write_hand(**kw):
        events.append("write_joint_position")
        term.hand_written = kw["position"].clone()

    term._object = NS(
        data=NS(
            default_root_pose=NS(torch=pose),
            default_root_vel=NS(torch=torch.zeros(n, 6)),
        ),
        write_root_pose_to_sim_index=write_object,
        write_root_velocity_to_sim_index=lambda **kw: events.append(
            "write_object_velocity"
        ),
    )
    term._robot = NS(
        data=NS(
            default_joint_pos=NS(torch=torch.zeros(n, 3)),
            default_joint_vel=NS(torch=torch.zeros(n, 3)),
        ),
        write_joint_position_to_sim_index=write_hand,
        write_joint_velocity_to_sim_index=lambda **kw: events.append(
            "write_joint_velocity"
        ),
    )
    term._final_hand_q = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    term._final_palm_position_object = torch.zeros(2, 3)
    term._final_palm_quaternion_object = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(
        2, 1
    )
    term._target_ids = torch.tensor([10, 20])
    term._episode_target_slot = torch.full((n,), -1)
    term.object_yaw_rad = torch.full((n,), -9.0)
    env = NS(
        num_envs=n,
        device="cpu",
        scene=NS(env_origins=torch.arange(n * 3).reshape(n, 3)),
        tracker=NS(set_object_reset_pose=set_reset, set_episode_goal=set_goal),
    )
    env.tracker = object.__new__(TaskStateTracker)
    env.tracker.set_object_reset_pose = set_reset
    env.tracker.set_episode_goal = set_goal
    env.action_manager = NS(get_term=lambda name: env.tracker)
    env.sim = FakeSim()
    ids = torch.tensor([1, 2, 4])
    torch.manual_seed(71)
    expected_yaw = torch.rand(3)
    expected_hand = torch.rand(3, 3)
    expected_next = torch.rand(4)
    torch.manual_seed(71)
    term._apply_reset(env, ids, (-1.0, 1.0))
    assert events == [
        "outcome_candidates",
        "record_outcomes",
        "sample_start",
        "write_object_pose",
        "write_object_velocity",
        "hand_start",
        "set_object_reset_pose",
        "set_episode_goal",
        "write_joint_position",
        "write_joint_velocity",
        "after_write",
    ], events
    assert term.recorded.tolist() == [1, 2, 4]
    assert torch.equal(term.object_yaw_rad[ids], expected_yaw)
    assert torch.equal(term.hand_written, expected_hand)
    assert torch.equal(torch.rand(4), expected_next), (
        "core reset consumed additional RNG draws"
    )
    assert term.object_yaw_rad[[0, 3]].tolist() == [-9.0, -9.0]
    assert term._episode_target_slot.tolist() == [-1, 0, 1, -1, 0]
    assert term.goal["goal_index"].tolist() == [10, 20, 10]
    assert torch.equal(term.reset_position, term.object_written[:, :3])
    events.clear()
    term._apply_reset(env, None, (-1.0, 1.0))
    assert term.recorded.tolist() == list(range(n))


def _minimal_reset_for_hooks(num_envs):
    from tests.kestrel.fakes import FakeEnv
    from manipulation.tasks.kestrel.core.mdp.reset import (
        ResetScene,
        ResetStart,
    )

    class HookReset(ResetScene):
        def _record_target_outcomes(self, env, ids):
            pass

        def _sample_start(self, env, ids, pose, yaw_range):
            return ResetStart(
                torch.zeros(len(ids), dtype=torch.long),
                torch.zeros(len(ids)),
                pose[:, :3].clone(),
            )

        def _hand_start(self, env, ids, joint_position, pose, start):
            return joint_position.clone()

    env = FakeEnv(num_envs)
    env.object.data.default_root_pose.torch[:, 2] = 0.031
    term = object.__new__(HookReset)
    term._broadphase_primed, term._object_catalog = False, None
    term._env, term._object, term._robot = (env, env.object, env.robot)
    term._episode_target_slot = torch.full((num_envs,), -1)
    term.object_yaw_rad = torch.zeros(num_envs)
    term._final_hand_q = torch.zeros(1, 22)
    term._final_palm_position_object = torch.zeros(1, 3)
    term._final_palm_quaternion_object = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    term._target_ids = torch.tensor([1])
    return (env, term)

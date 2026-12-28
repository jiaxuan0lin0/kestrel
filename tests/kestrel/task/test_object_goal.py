"""The goal pose of the object as the networks read it (task/mdp/object_goal.py): every column against its plain definition, all of
them 0 at the goal in both copies, the same whatever axes the episode gives the object, in the axes of the robot's base. CPU, and
CUDA where there is one."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from isaaclab.utils.math import (
    combine_frame_transforms, matrix_from_quat, quat_from_angle_axis, quat_mul, random_orientation, subtract_frame_transforms)

from manipulation.tasks.kestrel.core.sensing.object_frame import ObjectFrames
from manipulation.tasks.kestrel.task.course.tolerances import GOAL_UNIT_M
from manipulation.tasks.kestrel.task.mdp import object_goal as og
from tests.kestrel.core.test_object_frame import N, world  # noqa: F401 - the fixture

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))]


def _pose(n, spread=0.3):
    return torch.cat((torch.randn(n, 3) * spread, random_orientation(n, "cpu")), -1)


def _compose(a, b):
    return torch.cat(combine_frame_transforms(a[:, :3], a[:, 3:], b[:, :3], b[:, 3:]), -1)


def _turn_columns(turn):
    """The first two columns of the matrices ``turn`` minus the unit matrix's, column after column."""
    return (turn - torch.eye(3))[:, :, :2].mT.flatten(1)


class _Sensors:
    """Two readings of the object and the palm, in the frames of an episode's draws."""

    def __init__(self, env, readings, **draws):
        vars(self).update(draws)
        self.readings, self.object_frames = readings, ObjectFrames(env, self)

    def robot_state(self, measured=True):
        return SimpleNamespace(palm_pose_w=self.readings[measured][1])

    def object_frame_pose_w(self, measured=True):
        return self.object_frames.object_pose(self.readings[measured][0], measured)


def _term(monkeypatch, world, device, goal, target, base, readings, frame, offset):
    move = lambda value: value.to(device).contiguous()  # noqa: E731
    catalog = world.env._object_catalog
    env = SimpleNamespace(
        num_envs=N, device=device, cfg=world.env.cfg, scene={"robot": SimpleNamespace(data=SimpleNamespace(
            root_link_pose_w=SimpleNamespace(torch=move(base))))},
        _object_catalog=SimpleNamespace(**{**vars(catalog), "surface_points_m": move(catalog.surface_points_m),
                                           "global_env_object_index_int32": move(catalog.global_env_object_index_int32)}))
    sensors = _Sensors(env, {key: tuple(move(value) for value in reading) for key, reading in readings.items()},
                       object_frame=move(frame.int()), object_origin_offset=move(offset), object_size_factor=torch.ones(N, device=device))
    tracker = SimpleNamespace(lift=SimpleNamespace(goal_pose_w=move(goal)), final_target_palm_position_object=move(target[:, :3]),
                              final_target_palm_quaternion_object=move(target[:, 3:]))
    monkeypatch.setattr(og, "get_task_state", lambda env: tracker)
    monkeypatch.setattr(og, "get_sensor_model", lambda env: sensors)
    return og.ObjectGoalObservation(SimpleNamespace(params={}), env), env, sensors


@pytest.mark.parametrize("device", DEVICES)
def test_the_columns_are_what_is_left_to_the_goal(monkeypatch, world, device):  # noqa: F811
    goal, target, base = _pose(N), _pose(N, 0.1), _pose(N, 1.0)
    readings = {measured: (_pose(N), _pose(N)) for measured in (True, False)}
    frame, offset = torch.randint(6, (N,)), torch.randn(N, 3) * 0.05
    term, env, sensors = _term(monkeypatch, world, device, goal, target, base, readings, frame, offset)
    assert term.feature_dim == len(term.COLUMNS) == 18
    table, slots = sensors.object_frames.table, world.slots
    # The point the policy sees the object at, given in the recorded frame.
    origin = table.centroid_m.cpu()[slots] + table.radius_m.cpu()[slots][:, None] * offset
    place = lambda pose: pose[:, :3] + (matrix_from_quat(pose[:, 3:]) @ origin[:, :, None])[:, :, 0]  # noqa: E731
    to_base = matrix_from_quat(base[:, 3:]).mT
    for measured, (now, palm) in readings.items():
        columns = term(env, measured=measured).cpu()
        way = (to_base @ (place(goal) - place(now))[:, :, None])[:, :, 0]
        torch.testing.assert_close(columns[:, :3], way / GOAL_UNIT_M, atol=1e-5, rtol=0)
        turn = to_base @ matrix_from_quat(goal[:, 3:]) @ matrix_from_quat(now[:, 3:]).mT @ to_base.mT
        torch.testing.assert_close(columns[:, 3:9], _turn_columns(turn), atol=1e-5, rtol=0)
        there = _compose(goal, target)
        way, turn = subtract_frame_transforms(palm[:, :3], palm[:, 3:], there[:, :3], there[:, 3:])
        torch.testing.assert_close(columns[:, 9:12], way / GOAL_UNIT_M, atol=1e-5, rtol=0)
        torch.testing.assert_close(columns[:, 12:], _turn_columns(matrix_from_quat(turn)), atol=1e-5, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_nothing_is_left_at_the_goal(monkeypatch, world, device):  # noqa: F811
    """The object at its goal in the target grasp, for any axes and origin of the policy's frame and either sign of the
    quaternions; a way that is not finite reads 0."""
    goal, target, base = _pose(N), _pose(N, 0.1), _pose(N, 1.0)
    at_goal = (torch.cat((goal[:, :3], -goal[:, 3:]), -1), _compose(goal, target))
    term, env, sensors = _term(monkeypatch, world, device, goal, target, base, {True: at_goal, False: at_goal},
                               torch.randint(6, (N,)), torch.randn(N, 3) * 0.05)
    for measured in (True, False):
        torch.testing.assert_close(term(env, measured=measured).cpu(), torch.zeros(N, 18), atol=5e-6, rtol=0)
    sensors.readings[True][0][3, 1] = float("nan")
    broken = term(env, measured=True)[3]
    assert torch.isfinite(broken).all() and (broken[:3] == 0).all()


@pytest.mark.parametrize("device", DEVICES)
def test_a_turn_reads_the_same_whatever_axes_the_episode_gives_the_object(monkeypatch, world, device):  # noqa: F811
    """The policy sees the object in axes drawn per episode (six frames): no column changes with them. 30 degrees to the left
    about the vertical is (cos 30 - 1, sin 30, 0) and (-sin 30, cos 30 - 1, 0); the columns are in the axes of the robot's
    base: a base that stands turned by 90 degrees to the left sees a turn about the world's x axis as one about its own -y
    axis, and a way along the world's x axis as one along its own -y axis."""
    now, target, palm, offset = _pose(N), _pose(N, 0.1), _pose(N), torch.randn(N, 3) * 0.05
    angle, axes = torch.full((N,), math.radians(30.0)), torch.eye(3)[:, None].expand(3, N, 3)
    cos, sin = math.cos(math.radians(30.0)) - 1.0, 0.5
    level = torch.cat((torch.rand(N, 3), torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(N, 4)), -1)
    left = level.clone()
    left[:, 3:] = quat_from_angle_axis(torch.full((N,), 0.5 * math.pi), axes[2])
    for base, axis, turn, way in ((level, 2, [cos, sin, 0.0, -sin, cos, 0.0], [1.0, 0.0, 0.0]),
                                  (left, 2, [cos, sin, 0.0, -sin, cos, 0.0], [0.0, -1.0, 0.0]),
                                  (left, 0, [cos, 0.0, sin, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0])):
        turned = quat_mul(quat_from_angle_axis(angle, axes[axis]), now[:, 3:])
        goal = torch.cat((now[:, :3] + GOAL_UNIT_M * axes[0], turned), -1)
        seen = []
        for frame in range(6):
            term, env, _ = _term(monkeypatch, world, device, goal, target, base, {True: (now, palm), False: (now, palm)},
                                 torch.full((N,), frame), offset)
            seen.append(term(env).cpu().clone())
            torch.testing.assert_close(seen[-1], seen[0], atol=1e-5, rtol=0)
        torch.testing.assert_close(seen[0][:, 3:9], torch.tensor(turn).expand(N, 6), atol=1e-5, rtol=0)
        # The way of the recorded origin: without the origin's offset and the centroid's.
        term, env, sensors = _term(monkeypatch, world, device, torch.cat((goal[:, :3], now[:, 3:]), -1), target, base,
                                   {True: (now, palm), False: (now, palm)}, torch.zeros(N), offset)
        torch.testing.assert_close(term(env).cpu()[:, :3], torch.tensor(way).expand(N, 3), atol=1e-5, rtol=0)

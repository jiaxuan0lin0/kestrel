"""The draw of the object's goal pose (task/course/goal_pose.py) around real arm postures: every goal meets every check, by
kinematics written independently of the kernel's; it is the object in the target grasp at the posture it reports; its tilt follows
the uniform draw; without a posture that counts it is the object as it lies, straight up; other environments keep theirs. The next
goals (draw_next) meet the same checks near the object as it is held."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from isaaclab.utils.math import (combine_frame_transforms, matrix_from_quat, quat_apply, quat_error_magnitude, random_orientation,
                                 subtract_frame_transforms)

from manipulation.controllers.fr3_kinematics import FR3PalmKinematics
from manipulation.robots.fr3_h22_cfg import FR3_HOME_JOINT_POS_RAD
from manipulation.robots.fr3_h22_geometry import FR3_JOINT_LIMITS_RAD, fr3_forward_kinematics, palm_pose_in_base
from manipulation.tasks.kestrel.task.course import goal_pose as gp

N, OBJECTS, TABLE_M = 256, 4, 0.02
ARM_JOINTS = (3, 0, 5, 1, 6, 2, 8)              # the arm's joints among the articulation's 10
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA"))]


@pytest.fixture(params=DEVICES)
def world(request):
    """Arms near their home posture on bases that stand off the environments' origins, turned; objects held 8 cm in front of the
    palm in random orientations, their hulls random points within 4 cm and the centroids of their surfaces off the origin."""
    device = request.param
    torch.manual_seed(6)
    kinematics = FR3PalmKinematics(device, (0.15, 0.70), (-0.35, 0.35), 0.0)
    q = torch.tensor(FR3_HOME_JOINT_POS_RAD) + 0.2 * (2.0 * torch.rand(N, 7) - 1.0)
    joints = torch.randn(N, 10)
    joints[:, ARM_JOINTS] = q
    palm = torch.cat([value.cpu() for value in kinematics.fk(q)[:2]], -1)
    target = torch.cat((torch.randn(N, 3) * 0.01 + torch.tensor([0.0, 0.0, 0.08]), random_orientation(N, "cpu")), -1)
    object_b = torch.cat(combine_frame_transforms(palm[:, :3], palm[:, 3:], *subtract_frame_transforms(
        target[:, :3], target[:, 3:], torch.zeros(N, 3), torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(N, 4))), -1)
    origins = torch.randn(N, 3)
    base = torch.cat((origins + 0.1 * torch.randn(N, 3), torch.zeros(N, 4)), -1)
    heading = 2.0 * math.pi * torch.rand(N)
    base[:, 2] = origins[:, 2] + 0.01 * torch.rand(N)             # the table is TABLE_M above the origin, the base 0 to 1 cm
    base[:, 5], base[:, 6] = (0.5 * heading).sin(), (0.5 * heading).cos()
    object_w = torch.cat(combine_frame_transforms(base[:, :3], base[:, 3:], object_b[:, :3], object_b[:, 3:]), -1)
    slot = (torch.arange(N) % OBJECTS).int()
    sizes = torch.tensor([20, 33, 8, 40], dtype=torch.int32)
    hulls = 0.04 * (2.0 * torch.rand(OBJECTS, 40, 3) - 1.0)
    for i, size in enumerate(sizes.tolist()):
        hulls[i, size:] = 9.0                                     # the rows past a hull's size are no points
    values = dict(joints=joints, base=base, object_w=object_w, target=target, origins=origins, q=q, slot=slot, sizes=sizes, hulls=hulls,
                  centroid=0.02 * torch.randn(OBJECTS, 3), up=torch.nn.functional.normalize(torch.randn(N, 3), dim=-1))
    return SimpleNamespace(device=device, chain=kinematics.chain, cpu=SimpleNamespace(**values),
                           **{name: value.to(device).contiguous() for name, value in values.items()})


def _sampler(world):
    catalog = SimpleNamespace(global_env_object_index_int32=world.slot, env_object_index_int32=world.slot, hull_points_m=world.hulls,
                              _hull_sizes_device=world.sizes)
    return gp.GoalSampler(world.chain, ARM_JOINTS, catalog, world.centroid, world.origins, TABLE_M)


def _draw(world, sampler, ids=None):
    goal = torch.full((N, 7), 7.0, device=world.device)
    ids = torch.arange(N, device=world.device) if ids is None else ids.to(world.device)
    sampler.draw(ids, world.joints, world.base, world.object_w, world.target[:, :3].contiguous(), world.target[:, 3:].contiguous(), world.up,
                 goal)
    return goal.cpu(), sampler.kept.cpu(), sampler.posture.cpu()


def _centroid(world, goal):
    return goal[:, :3] + quat_apply(goal[:, 3:], world.cpu.centroid[world.cpu.slot.long()])


def _tilt(world, goal):
    return torch.acos(quat_apply(goal[:, 3:], world.cpu.up)[:, 2].clamp(-1.0, 1.0))


def _check(world, goal, posture, drawn, reach):
    """The goals of the environments ``drawn`` are the object in the target grasp at their postures, at most ``reach`` (7,)
    from the arm's, and meet every check."""
    cpu = world.cpu
    table = cpu.origins[:, 2] + TABLE_M - cpu.base[:, 2]
    limits = torch.tensor(FR3_JOINT_LIMITS_RAD)
    assert bool(((posture - cpu.q).abs() <= reach + 1e-5)[drawn].all())
    assert bool(((posture >= limits[:, 0] + 0.1 - 1e-5) & (posture <= limits[:, 1] - 0.1 + 1e-5))[drawn].all())
    centroid = _centroid(world, goal)
    for axis, (low, high) in enumerate(gp.BOX_M):
        assert bool(((centroid[:, axis] >= low - 1e-5) & (centroid[:, axis] <= high + 1e-5))[drawn].all())
    for n in drawn.nonzero().flatten().tolist():
        q = posture[n].double().numpy()
        links, (_, flange) = fr3_forward_kinematics(q)
        rotation, position = palm_pose_in_base(q)
        at_goal = torch.cat(combine_frame_transforms(goal[n:n + 1, :3], goal[n:n + 1, 3:], cpu.target[n:n + 1, :3], cpu.target[n:n + 1, 3:]), -1)[0]
        np.testing.assert_allclose(at_goal[:3].numpy(), position, atol=3e-6)
        np.testing.assert_allclose(matrix_from_quat(at_goal[None, 3:])[0].numpy(), rotation, atol=5e-6)
        assert min(p[2] for _, p in links[2:]) >= table[n] + gp.ARM_CLEARANCE_M - 1e-5
        assert flange[2] >= table[n] + gp.ARM_CLEARANCE_M - 1e-5 and position[2] >= table[n] + gp.PALM_CLEARANCE_M - 1e-5
        hull = cpu.hulls[int(cpu.slot[n]), :int(cpu.sizes[int(cpu.slot[n])])]
        lowest = (goal[n, :3] + quat_apply(goal[n:n + 1, 3:].expand(len(hull), 4), hull))[:, 2].min()
        assert lowest >= table[n] + gp.OBJECT_CLEARANCE_M - 1e-5


def test_a_goal_is_the_object_in_the_target_grasp_at_a_posture_that_meets_every_check(world):
    goal, kept, posture = _draw(world, _sampler(world))
    drawn = kept > 0
    assert drawn.float().mean() > 0.9
    reach = torch.tensor(gp.JOINT_RANGE_RAD)
    assert reach.tolist() == pytest.approx([1.024] * 4 + [1.536] * 3, abs=0.02)
    _check(world, goal, posture, drawn, reach)


def test_a_next_goal_meets_the_same_checks_near_the_object_as_it_is_held(world):
    """A posture that 1 s of the arm's motion reaches; the centroid at most 20 cm and the object at most 90 degrees from where
    it is held, the turns spread; without a posture straight up or down, 25 to 35 cm above the base; the same pose in the
    world; the environments that are not due keep theirs."""
    cpu, sampler = world.cpu, _sampler(world)
    due = torch.arange(N) % 4 != 1
    goals, goals_w = [], []
    for _ in range(4):
        goal, goal_w = (torch.full((N, 7), 7.0, device=world.device) for _ in range(2))
        sampler.draw_next(due.to(world.device), world.joints, world.base, world.object_w, world.target[:, :3].contiguous(),
                          world.target[:, 3:].contiguous(), goal, goal_w)
        goals.append(goal.cpu())
        goals_w.append(goal_w.cpu())
    kept, posture = sampler.kept.cpu(), sampler.posture.cpu()
    for goal, goal_w in zip(goals, goals_w):
        assert bool((goal[~due] == 7.0).all()) and bool((goal_w[~due] == 7.0).all())
        world_pose = torch.cat(combine_frame_transforms(cpu.base[:, :3], cpu.base[:, 3:], goal[:, :3], goal[:, 3:]), -1)
        torch.testing.assert_close(goal_w[due], world_pose[due], atol=2e-6, rtol=0)
    assert int(kept[~due].sum()) == 0 and int(sampler.drain()["Metrics/goal/straight_up_share"][1]) == 4 * int(due.sum())
    held = torch.cat(subtract_frame_transforms(cpu.base[:, :3], cpu.base[:, 3:], cpu.object_w[:, :3], cpu.object_w[:, 3:]), -1)
    way = torch.stack([(_centroid(world, goal) - _centroid(world, held)).norm(dim=-1) for goal in goals])
    turn = torch.stack([torch.rad2deg(quat_error_magnitude(goal[:, 3:], held[:, 3:])) for goal in goals])
    drawn = due & (kept > 0)
    assert drawn[due].float().mean() > 0.8
    reach = torch.tensor(gp.JOINT_RANGE_RAD) * gp.NEXT_GOAL_MOTION_S / gp.MOTION_S
    _check(world, goals[-1], posture, drawn, reach)
    assert way[-1][drawn].max() <= 0.20 + 1e-5 and turn[-1][drawn].max() <= 90.0 + 1e-2
    shares = [((turn[-1] >= low) & (turn[-1] < low + 30.0))[drawn].float().mean().item() for low in (0.0, 30.0, 60.0)]
    assert min(shares) > 0.15, shares
    straight = due & (kept == 0)
    assert turn[-1][straight].max() < 0.1 and bool((posture == cpu.q).all(-1)[straight].all())
    torch.testing.assert_close(goals[-1][straight, :2], held[straight, :2], atol=2e-6, rtol=0)
    height = _centroid(world, goals[-1])[straight, 2]
    assert height.min() >= 0.25 - 1e-5 and height.max() <= 0.35 + 1e-5


def test_the_tilts_are_spread_over_0_to_90_degrees_and_every_draw_is_another(world):
    """The kept posture nearest to a uniform draw: about a third of the tilts in each third; two draws, and two environments, get
    different goals."""
    sampler = _sampler(world)
    first, kept, _ = _draw(world, sampler)
    second = _draw(world, sampler)[0]
    assert kept.float().mean() > 20 and bool((first[:, :3] != second[:, :3]).any(1).float().mean() > 0.95)
    assert len(torch.unique(first[kept > 0], dim=0)) == int((kept > 0).sum())
    goals = [first, second] + [_draw(world, sampler)[0] for _ in range(6)]
    tilt = torch.cat([torch.rad2deg(_tilt(world, goal)) for goal in goals])
    shares = [((tilt >= low) & (tilt < low + 30.0)).float().mean().item() for low in (0.0, 30.0, 60.0)]
    assert min(shares) > 0.2 and (tilt > 100.0).float().mean() < 0.05, shares


def test_without_a_posture_that_counts_the_goal_is_straight_up(world):
    """The arm's start far from the box (the object 1 m farther out than the palm): the orientation of the start, the centroid
    above where it lies, 25 to 35 cm above the base; and the share of such goals in the log."""
    cpu = world.cpu
    far = cpu.target.clone()
    far[:, :3] += 5.0
    world.target = far.to(world.device).contiguous()
    sampler = _sampler(world)
    goal, kept, posture = _draw(world, sampler)
    assert int(kept.sum()) == 0 and torch.equal(posture, cpu.q)
    lies = torch.cat(subtract_frame_transforms(cpu.base[:, :3], cpu.base[:, 3:], cpu.object_w[:, :3], cpu.object_w[:, 3:]), -1)
    assert quat_error_magnitude(goal[:, 3:], lies[:, 3:]).max() < 1e-3
    centroid, before = _centroid(world, goal), _centroid(world, lies)
    torch.testing.assert_close(goal[:, :2], lies[:, :2], atol=2e-6, rtol=0)
    torch.testing.assert_close(centroid[:, :2], before[:, :2], atol=3e-6, rtol=0)
    assert centroid[:, 2].min() >= 0.25 - 1e-5 and centroid[:, 2].max() <= 0.35 + 1e-5
    assert centroid[:, 2].mean().item() == pytest.approx(0.30, abs=0.01)
    assert sampler.drain() == {"Metrics/goal/straight_up_share": [float(N), float(N)]}
    assert sampler.drain() == {"Metrics/goal/straight_up_share": [0.0, 0.0]}


def test_only_the_environments_of_the_reset_get_a_goal(world):
    ids = torch.tensor([3, 200, 17])
    sampler = _sampler(world)
    goal, kept, _ = _draw(world, sampler, ids.int())              # a step's resets come as int32, a full reset as int64
    untouched = torch.ones(N, dtype=torch.bool)
    untouched[ids] = False
    assert bool((goal[untouched] == 7.0).all()) and bool((goal[ids] != 7.0).any(1).all())
    assert int(kept[untouched].sum()) == 0 and sampler.drain()["Metrics/goal/straight_up_share"][1] == 3.0

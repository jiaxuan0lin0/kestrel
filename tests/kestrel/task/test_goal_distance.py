"""How far the object is from its goal pose (task/state/goal_distance.py): the way of the centroid of its surface to its place at
the goal and the angle of the turn left. For turned objects whose centroid is off their recorded origin the lift's rule, the values
kept at B10, the progress records and the critic's four columns read the same two errors, by the kernels and by their torch steps,
and they are those of the definition."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_from_angle_axis, quat_mul, random_orientation

from manipulation.tasks.kestrel.task.course import ladder
from manipulation.tasks.kestrel.task.course.lift import CRITIC_COLUMNS
from manipulation.tasks.kestrel.task.course.tolerances import GOAL_UNIT_M
from manipulation.tasks.kestrel.task.guidance import best_progress as bp
from manipulation.tasks.kestrel.task.mdp.observations import LiftContext
from manipulation.tasks.kestrel.task.state.goal_distance import GoalErrors, goal_errors_reference
from tests.kestrel.task import test_best_progress as progress
from tests.kestrel.task import test_ladder_event as event
from tests.kestrel.task import test_lift_tick_kernel as lift_tick

N, SLOTS = 64, 5
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA"))]


@pytest.fixture(params=DEVICES)
def objects(request):
    """Objects in random poses, the centroids of their surfaces 3 to 6 cm off the recorded origins, and goals up to 20 cm away
    per axis, turned from them by 0 to 180 degrees."""
    device = request.param
    torch.manual_seed(4)
    centroid = torch.nn.functional.normalize(torch.randn(SLOTS, 3), dim=-1) * (0.03 + 0.03 * torch.rand(SLOTS, 1))
    slot = torch.randint(0, SLOTS, (N,)).int()
    pose = torch.cat((torch.rand(N, 3), random_orientation(N, "cpu")), -1)
    angle = math.pi * torch.rand(N)
    turn = quat_from_angle_axis(angle, torch.nn.functional.normalize(torch.randn(N, 3), dim=-1))
    goal = torch.cat((pose[:, :3] + 0.4 * torch.rand(N, 3) - 0.2, quat_mul(turn, pose[:, 3:])), -1)
    # The definition: the centroid where it is and where it is at the goal; the angle the goal was turned by.
    centre = centroid[slot.long()]
    place = lambda p: p[:, :3] + (matrix_from_quat(p[:, 3:]) @ centre[:, :, None])[:, :, 0]  # noqa: E731
    errors = torch.stack(((place(goal) - place(pose)).norm(dim=-1), angle), -1)
    return SimpleNamespace(device=device, **{name: value.to(device) for name, value in dict(
        centroid=centroid, slot=slot, pose=pose, goal=goal, errors=errors).items()})


def _place(tracker, objects):
    tracker._fixed_goal_errors = GoalErrors(objects.slot, objects.centroid)
    tracker._asset.data.root_link_pose_w.torch = objects.pose
    tracker.lift.goal_pose_w.copy_(objects.goal)


def _close(value, expected, atol=1e-6):
    torch.testing.assert_close(value, expected, atol=atol, rtol=0)


def _ticked(objects, fused):
    """The lift after a physics tick, whose errors its rows judge."""
    device = objects.device
    generator = torch.Generator(device=device).manual_seed(1)
    t = lift_tick._tracker(N, device, fused, generator)
    lift_tick._apply(t, lift_tick._inputs(N, device, generator, 0, torch.zeros(N, 3, device=device), torch.zeros(N, device=device)))
    _place(t, objects)
    t._update_lift(t.lifecycle.drop_latched)
    assert (t._fixed_lift_tick_kernel is not None) == (fused and device == "cuda")
    return t.lift


def _started(objects, fused):
    """A tracker whose control boundary has just confirmed B10 in every environment."""
    t = event._tracker(N, fused=fused, seed=5, device=objects.device)
    for value in (t.safety.severe_table_collision_latched, t.safety.excessive_object_contact_latched, t.lifecycle.drop_latched,
                  *t._env.termination_manager.values.values()):
        value.fill_(False)
    state, everyone = t.ladder, torch.arange(N, device=objects.device)
    last = state.layout.final_hold_row
    state.start(everyone, torch.full((N,), last - 1, device=objects.device), ladder.START_SOURCE_POOL)
    t.bind_row(everyone)
    state.c.zero_()
    state.c[:, last - 1] = 11
    state.interval_max.fill_(0.0)
    for flag in (state.interval_clear, state.interval_contact, state.interval_loaded, state.interval_supported):
        flag.fill_(True)
    _place(t, objects)
    t.ladder_step()
    assert bool((state.h >= last).all()) and bool(t.lift.active.all())
    return t


def _records(objects, kernel):
    """The two errors as the progress records take them at an install on a lift row."""
    args = progress._state(N, torch.Generator().manual_seed(2), "T")
    k = [row.name for row in progress._layout(bp.ARMS["T"]["layout"]).rows].index("11") + 1
    values = dict(install=1, include=torch.ones(N, dtype=torch.bool), level=torch.full((N,), k), confirmed=torch.full((N,), k - 1),
                  delta_h=torch.zeros(N, dtype=torch.long), drop=torch.zeros(N, dtype=torch.bool),
                  lift_started=torch.ones(N, dtype=torch.bool), object_pose=objects.pose, object_slot=objects.slot,
                  object_centroid=objects.centroid, goal_pose=objects.goal, goal_started=torch.zeros(N, dtype=torch.bool))
    for name, value in values.items():
        args[progress.I[name]] = value
    return progress._run(args, kernel=kernel, device=objects.device)[progress.I["best"]][:, bp.GOAL_QUANTITIES]


@pytest.mark.parametrize("fused", [False, True])
def test_every_use_reads_the_errors_of_the_definition(objects, fused):
    lift = _ticked(objects, fused)
    _close(lift.goal_error, objects.errors)
    t = _started(objects, fused)
    _close(t.object_goal_error, objects.errors)
    _close(t.lift.goal_start_error, objects.errors)
    _close(_records(objects, fused).cpu(), objects.errors.cpu())
    context = LiftContext.__new__(LiftContext)
    context._tracker = t
    columns = context(None)
    for error, unit, names in ((0, GOAL_UNIT_M, ("goal_position_at_start_over_unit", "goal_position_over_unit")),
                               (1, 1.0, ("goal_rotation_at_start", "goal_rotation"))):
        for name in names:
            _close(columns[:, CRITIC_COLUMNS.index(name)], objects.errors[:, error] / unit, 1e-5)


def test_the_launch_equals_the_torch_reference_bit_for_bit(objects):
    launched = GoalErrors(objects.slot, objects.centroid)(objects.pose, objects.goal)
    reference = goal_errors_reference(objects.pose, objects.goal, objects.slot, objects.centroid)
    torch.testing.assert_close(launched, reference, atol=0, rtol=0)


def test_a_way_and_a_turn_about_the_centroid_are_told_apart(objects):
    """Both 0 at the goal with either sign of the quaternion; a way without a turn is the position error alone, a turn about the
    centroid of the surface the rotation error alone, exact for small angles and up to half a turn; not a number where the pose is
    none."""
    launch, goal = GoalErrors(objects.slot, objects.centroid), objects.goal
    measure = lambda pose: launch(pose, goal).cpu()  # noqa: E731
    zero = torch.zeros(N, 2)
    _close(measure(goal), zero, 0.0)
    _close(measure(torch.cat((goal[:, :3], -goal[:, 3:]), -1)), zero, 0.0)
    way = 0.02 * torch.nn.functional.normalize(torch.randn(N, 3), dim=-1).to(objects.device)
    _close(measure(torch.cat((goal[:, :3] + way, goal[:, 3:]), -1)), zero + torch.tensor([0.02, 0.0]))
    centre = objects.centroid[objects.slot.long()]
    for angle in (0.05, 20.0, 179.9):
        axis = torch.nn.functional.normalize(torch.randn(N, 3), dim=-1).to(objects.device)
        angle = math.radians(angle)
        turned = quat_mul(quat_from_angle_axis(torch.full((N,), angle, device=objects.device), axis), goal[:, 3:])
        position = goal[:, :3] + quat_apply(goal[:, 3:], centre) - quat_apply(turned, centre)
        _close(measure(torch.cat((position, turned), -1)), zero + torch.tensor([0.0, angle]), 2e-6)
    broken = goal.clone()
    broken[::2, 4] = math.nan
    assert torch.equal(measure(broken).isnan(), (torch.arange(N) % 2 == 0)[:, None].expand(N, 2))

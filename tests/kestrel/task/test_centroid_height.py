"""The lift's one height, the world z of the object's surface centroid (task/state/centroid_height.py): for tilted objects whose
centroid is off their recorded origin the rule, the rise at B10, the height record and the critic's two columns read the same
height, by the kernels and by their torch steps."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from isaaclab.utils.math import quat_apply, random_orientation

from manipulation.tasks.kestrel.task.course import ladder
from manipulation.tasks.kestrel.task.course.lift import CRITIC_COLUMNS
from manipulation.tasks.kestrel.task.course.tolerances import LIFT_FULL_RISE_M
from manipulation.tasks.kestrel.task.guidance import best_progress as bp
from manipulation.tasks.kestrel.task.mdp.observations import LiftCommand, LiftContext
from manipulation.tasks.kestrel.task.state.centroid_height import CentroidHeight, centroid_height_reference
from tests.kestrel.task import test_best_progress as progress
from tests.kestrel.task import test_ladder_event as event
from tests.kestrel.task import test_lift_tick_kernel as lift_tick

N, SLOTS = 64, 5
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA"))]


@pytest.fixture(params=DEVICES)
def objects(request):
    """Objects in random orientations, their centroids 3 to 6 cm off the recorded origins, 5 to 30 cm below the target."""
    device = request.param
    generator = torch.Generator().manual_seed(4)
    centroid = torch.nn.functional.normalize(torch.randn(SLOTS, 3, generator=generator), dim=-1)
    centroid *= 0.03 + 0.03 * torch.rand(SLOTS, 1, generator=generator)
    slot = torch.randint(0, SLOTS, (N,), generator=generator).int()
    pose = torch.cat((torch.rand(N, 3, generator=generator), random_orientation(N, "cpu")), -1)
    height = pose[:, 2] + quat_apply(pose[:, 3:], centroid[slot.long()])[:, 2]
    assert (height - pose[:, 2]).abs().max() > 0.03                         # not the recorded origin's
    target = height + 0.05 + 0.25 * torch.rand(N, generator=generator)
    return SimpleNamespace(device=device, **{name: value.to(device) for name, value in dict(
        centroid=centroid, slot=slot, pose=pose, height=height, target=target).items()})


def _place(tracker, objects):
    tracker._fixed_centroid_height = CentroidHeight(objects.slot, objects.centroid)
    tracker._asset.data.root_link_pose_w.torch = objects.pose
    tracker.lift.height_target.copy_(objects.target)


def _close(value, expected):
    torch.testing.assert_close(value, expected, atol=1e-6, rtol=0)


def _rule(objects, fused):
    """|z - T| of the lift's physics tick, the error its rows judge."""
    device = objects.device
    generator = torch.Generator(device=device).manual_seed(1)
    t = lift_tick._tracker(N, device, fused, generator)
    lift_tick._apply(t, lift_tick._inputs(N, device, generator, 0, torch.zeros(N, 3, device=device), torch.zeros(N, device=device)))
    _place(t, objects)
    t._update_lift(t.lifecycle.drop_latched)
    assert (t._fixed_lift_tick_kernel is not None) == (fused and device == "cuda")
    return t.lift.height_error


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
    assert bool((state.h == last).all()) and bool(t.lift.active.all())
    return t


def _record(objects, rise, kernel):
    """|z - T| / rise, the value the height record takes at an install on a lift row."""
    args = progress._state(N, torch.Generator().manual_seed(2), "T")
    k = [row.name for row in progress._layout(bp.ARMS["T"]["layout"]).rows].index("11") + 1
    values = dict(install=1, include=torch.ones(N, dtype=torch.bool), level=torch.full((N,), k), confirmed=torch.full((N,), k - 1),
                  delta_h=torch.zeros(N, dtype=torch.long), drop=torch.zeros(N, dtype=torch.bool),
                  lift_started=torch.ones(N, dtype=torch.bool), object_pose=objects.pose, object_slot=objects.slot,
                  object_centroid=objects.centroid, height_target=objects.target, rise=rise)
    for name, value in values.items():
        args[progress.I[name]] = value
    return progress._run(args, kernel=kernel, device=objects.device)[progress.I["best"]][:, bp.HEIGHT_QUANTITY]


@pytest.mark.parametrize("fused", [False, True])
def test_every_use_reads_the_height_of_the_surface_centroid(objects, fused):
    gap = objects.target - objects.height
    _close(_rule(objects, fused), gap)
    t = _started(objects, fused)
    _close(t.lift_object_height_m, objects.height)
    _close(t.lift.c_rise, gap)
    _close(_record(objects, t.lift.c_rise, fused) * t.lift.c_rise, gap)
    command = LiftCommand.__new__(LiftCommand)
    vars(command).update(_tracker=t, _kernel=None)
    _close(command(None, measured=False)[:, 0], gap / LIFT_FULL_RISE_M)
    context = LiftContext.__new__(LiftContext)
    context._tracker = t
    _close(context(None)[:, CRITIC_COLUMNS.index("object_remaining_over_full")], gap / LIFT_FULL_RISE_M)


def test_the_launch_equals_the_torch_reference_bit_for_bit(objects):
    launched = CentroidHeight(objects.slot, objects.centroid)(objects.pose)
    torch.testing.assert_close(launched, centroid_height_reference(objects.pose, objects.slot, objects.centroid), atol=0, rtol=0)

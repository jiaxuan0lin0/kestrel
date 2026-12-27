"""The frame the policy sees its object in (core/sensing/object_frame.py), on the CPU: the recorded frame gives the former inputs up
to the origin rule, a turned frame leaves the target palm in the world where it is, and a frame lasts exactly one episode."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from isaaclab.utils.math import (
    combine_frame_transforms, matrix_from_quat, quat_apply, quat_error_magnitude, quat_from_angle_axis, quat_mul,
    random_orientation, subtract_frame_transforms)

from manipulation.tasks.kestrel.core.kernels.launch import KernelLaunch
from manipulation.tasks.kestrel.core.mdp import observations
from manipulation.tasks.kestrel.core.mdp.object_shape import ObjectShapeObservation, policy_shape_table
from manipulation.tasks.kestrel.core.mdp.object_velocity import (
    OBJECT_ANGULAR_VELOCITY_SCALE_RAD_S, OBJECT_LINEAR_VELOCITY_SCALE_M_S, ObjectVelocityObservation, _object_velocity)
from manipulation.tasks.kestrel.core.sensing import sensor_kernels
from manipulation.tasks.kestrel.core.sensing.object_frame import ObjectFrames
from manipulation.tasks.kestrel.task.course.tolerances import LIFT_FULL_RISE_M
from manipulation.tasks.kestrel.task.mdp.observations import LiftCommand
from tests.kestrel.fakes import LiveSensing, attach_sensor_model, write_shape_table

N, SCALES, SLOTS = 64, (0.1, 0.2, 0.1), (0, 1, 2)
SCALE_M = 0.5


def _data(**tensors):
    return SimpleNamespace(data=SimpleNamespace(**{name: SimpleNamespace(torch=value) for name, value in tensors.items()}))


class _Sensing(LiveSensing):
    """Live poses in the frames of ``draws`` (object_frame, object_origin_offset, object_size_factor)."""

    def __init__(self, owner, env, **draws):
        super().__init__(owner)
        vars(self).update(draws)
        self.object_frames = ObjectFrames(env, self)

    def object_frame_pose_w(self, measured=True):
        return self.object_frames.object_pose(self.object_pose_w(measured), measured)


@pytest.fixture
def world(tmp_path):
    """The object a and b in two sizes, away from their recorded origins, in random poses with random palms and targets."""
    torch.manual_seed(3)
    clouds = {name: torch.rand(50, 3, dtype=torch.float64) + shift for name, shift in (("a", 0.4), ("b", -0.7))}
    table = write_shape_table(tmp_path / "table.pt", clouds)
    names = ("a", "b", "b")
    specs = [SimpleNamespace(usd_path=f"/x/{name}.usd", scale=scale) for name, scale in zip(names, SCALES)]
    slots = torch.arange(N) % 3
    points = torch.stack([clouds[name].float() * scale for name, scale in zip(names, SCALES)])
    env = SimpleNamespace(
        num_envs=N, device="cpu", cfg=SimpleNamespace(shape_table_path=str(tmp_path / "table.pt")),
        _object_catalog=SimpleNamespace(configured_specs=specs, global_slots=SLOTS, surface_points_m=points,
                                        global_env_object_index=slots, env_object_index=slots,
                                        global_env_object_index_int32=slots.int()))
    pose = lambda: torch.cat((torch.randn(N, 3) * 0.1, random_orientation(N, "cpu")), -1)  # noqa: E731
    return SimpleNamespace(env=env, table=table, slots=slots, rows=torch.tensor([0, 1, 1])[slots], points=points,
                           scale=torch.tensor(SCALES)[slots], object=pose(), palm=pose(), root=pose(), target=pose())


def _inputs(world, **draws):
    """The three inputs of the object frame and the shape input, by the observation terms."""
    n = len(world.object)
    draws = {"object_frame": torch.zeros(n, dtype=torch.int32), "object_origin_offset": torch.zeros(n, 3),
             "object_size_factor": torch.ones(n), **draws}
    owner = SimpleNamespace(_robot=_data(body_link_pose_w=world.palm[:, None], root_link_pose_w=world.root),
                            _object=_data(root_link_pose_w=world.object), _palm_body_id=0)
    sensors = _Sensing(owner, world.env, **draws)

    def term(cls, **attributes):
        value = cls.__new__(cls)
        vars(value).update(_sensors=sensors, _robot=owner._robot, _object=owner._object, **attributes)
        return value

    tracker = SimpleNamespace(final_target_hand_q=torch.zeros(n, 22), final_target_palm_position_object=world.target[:, :3],
                              final_target_palm_quaternion_object=world.target[:, 3:])
    limits = torch.tensor([-1.0, 1.0]).expand(n, 22, 2)
    shape = ObjectShapeObservation.__new__(ObjectShapeObservation)
    shape._frames = sensors.object_frames
    return {"palm": term(observations.ObjectPoseInPalmObservation)(world.env).clone(),
            "base": term(observations.ObjectPoseInBaseObservation)(world.env).clone(),
            "target": term(observations.TargetConditionObservation, _tracker=tracker, _hand_joint_limits=limits,
                           _final_target_position_scale_m=SCALE_M)(world.env)[:, 1:10].clone(),
            "shape": shape(world.env).clone()}


def _former(world, origin):
    """The inputs of the recorded axes about ``origin`` (N, 3), by the plain definition."""
    rotation = observations._rotation_6d_from_quat
    position = world.object[:, :3] + quat_apply(world.object[:, 3:], origin)
    out = {}
    for name, frame in (("palm", world.palm), ("base", world.root)):
        p, q = subtract_frame_transforms(frame[:, :3], frame[:, 3:], position, world.object[:, 3:])
        out[name] = torch.cat((p / observations.PALM_POSITION_SCALE_M, rotation(q)), -1)
    out["target"] = torch.cat(((world.target[:, :3] - origin) / SCALE_M, rotation(world.target[:, 3:])), -1)
    return out


def test_the_recorded_frame_gives_the_former_inputs_about_the_centroid(world):
    centroid = world.points.mean(1)[world.slots]
    inputs, former = _inputs(world), _former(world, centroid)
    for name, value in former.items():
        torch.testing.assert_close(inputs[name], value, atol=2e-5, rtol=0, msg=name)
    code, radius = inputs["shape"][:, :-1], inputs["shape"][:, -1]
    torch.testing.assert_close(code, world.table["feature"][world.rows, 0], rtol=0, atol=0)
    true = (world.points - world.points.mean(1, keepdim=True)).norm(dim=-1).amax(1)[world.slots]
    torch.testing.assert_close(radius, (true - 0.1) / 0.04, atol=1e-5, rtol=0)


def _pose(value, scale):
    """(position, rotation matrix) of a normalized position and a 6-D rotation, the first two columns of the matrix."""
    x, y = value[:, 3:6], value[:, 6:9]
    return value[:, :3] * scale, torch.stack((x, y, torch.linalg.cross(x, y)), -1)


def test_a_turned_frame_keeps_the_target_palm_in_the_world(world):
    """For random axes, origins and factors: the object pose in the palm times the target palm pose in the object frame is the
    recorded target relative to the palm, and the code is the one of the drawn axes."""
    world.object[:, :3] = world.palm[:, :3] + 0.02 * torch.randn(N, 3)      # nothing clips
    frame, offset = torch.randint(6, (N,)), torch.randn(N, 3) * 0.05
    inputs = _inputs(world, object_frame=frame.int(), object_origin_offset=offset, object_size_factor=1.0 + 0.1 * torch.rand(N))
    recorded = _inputs(world)
    p, rotation = _pose(inputs["palm"], observations.PALM_POSITION_SCALE_M)
    t, turn = _pose(inputs["target"], SCALE_M)
    target_p, target_q = combine_frame_transforms(world.object[:, :3], world.object[:, 3:], world.target[:, :3], world.target[:, 3:])
    expected_p, expected_q = subtract_frame_transforms(world.palm[:, :3], world.palm[:, 3:], target_p, target_q)
    assert inputs["palm"][:, :3].abs().max() < 1 and inputs["target"][:, :3].abs().max() < 1
    torch.testing.assert_close(p + (rotation @ t[..., None])[..., 0], expected_p, atol=2e-5, rtol=0)
    torch.testing.assert_close(rotation @ turn, matrix_from_quat(expected_q), atol=2e-5, rtol=0)
    # Q turns the object's recorded axes: R Q^T, with the matrix whose code the policy reads.
    q = world.table["rotations"][frame]
    _, before = _pose(recorded["palm"], observations.PALM_POSITION_SCALE_M)
    torch.testing.assert_close(rotation @ q, before, atol=2e-5, rtol=0)
    torch.testing.assert_close(inputs["shape"][:, :-1], world.table["feature"][world.rows, frame], rtol=0, atol=0)
    radius = policy_shape_table(world.env).radius_m[world.slots]
    moved = (p - _pose(recorded["palm"], observations.PALM_POSITION_SCALE_M)[0]).norm(dim=-1)
    torch.testing.assert_close(moved, radius * offset.norm(dim=-1), atol=2e-5, rtol=0)


def _velocity(world, twist, **draws):
    """The critic's object velocity for the link origins' world twists ``twist`` (N, 6), by the observation term."""
    owner = SimpleNamespace(_robot=_data(root_link_pose_w=world.root),
                            _object=_data(root_link_pose_w=world.object, root_link_vel_w=twist))
    term = ObjectVelocityObservation.__new__(ObjectVelocityObservation)
    vars(term).update(_robot=owner._robot, _object=owner._object, _sensors=_Sensing(owner, world.env, **draws),
                      _velocity=torch.zeros(N, 6), _launch=KernelLaunch(_object_velocity, "cpu"))
    return term(world.env).clone()


def _turned(quaternion, angular, dt):
    """``quaternion`` after ``dt`` at the world angular velocity ``angular``."""
    return quat_mul(quat_from_angle_axis(angular.norm(dim=-1) * dt, torch.nn.functional.normalize(angular, dim=-1)), quaternion)


def test_the_object_velocity_is_the_rate_of_the_pose_the_critic_reads(world):
    """Over a short time the position in the base of ObjectPoseInBaseObservation (the frame's origin, moved off the mesh's)
    changes by the linear part and its axes turn by the angular part, both times their fixed scales."""
    draws = {"object_frame": torch.randint(6, (N,)).int(), "object_origin_offset": torch.randn(N, 3) * 0.5,
             "object_size_factor": torch.ones(N)}
    twist = torch.cat((torch.randn(N, 3) * 0.05, torch.randn(N, 3) * 0.5), -1)
    velocity = _velocity(world, twist, **draws)
    linear = velocity[:, :3] * OBJECT_LINEAR_VELOCITY_SCALE_M_S
    angular = velocity[:, 3:] * OBJECT_ANGULAR_VELOCITY_SCALE_RAD_S
    world.root[:, :3] = world.object[:, :3] + 0.1 * torch.randn(N, 3)       # near the object: nothing clips, small rounding
    start, dt, seen = world.object, 5e-3, []
    for sign in (-1, 1):
        world.object = torch.cat((start[:, :3] + sign * dt * twist[:, :3], _turned(start[:, 3:], twist[:, 3:], sign * dt)), -1)
        seen.append(_pose(_inputs(world, **draws)["base"], observations.PALM_POSITION_SCALE_M))
    (before, axes_before), (after, axes_after) = seen
    assert torch.stack((before, after)).abs().max() < 1
    torch.testing.assert_close(linear, (after - before) / (2 * dt), atol=1e-3, rtol=0)
    turn = (axes_after @ axes_before.transpose(1, 2) - torch.eye(3)) / (2 * dt)
    rate = torch.stack((turn[:, 2, 1] - turn[:, 1, 2], turn[:, 0, 2] - turn[:, 2, 0], turn[:, 1, 0] - turn[:, 0, 1]), -1) / 2
    torch.testing.assert_close(angular, rate, atol=2e-3, rtol=0)


def test_the_object_velocity_has_one_scale_at_every_speed(world):
    draws = {"object_frame": torch.zeros(N, dtype=torch.int32), "object_origin_offset": torch.randn(N, 3) * 0.05,
             "object_size_factor": torch.ones(N)}
    a, b = (torch.cat((torch.randn(N, 3) * 0.05, torch.randn(N, 3) * 0.3), -1) for _ in range(2))
    f = lambda twist: _velocity(world, twist, **draws)  # noqa: E731
    torch.testing.assert_close(f(a + b), f(a) + f(b), atol=1e-5, rtol=0)
    torch.testing.assert_close(f(-2.0 * a), -2.0 * f(a), atol=1e-5, rtol=0)
    torch.testing.assert_close(f(1e3 * a) / 1e3, f(a), atol=1e-5, rtol=0)
    assert not f(torch.zeros(N, 6)).any()


@pytest.fixture
def sensors(world):
    """The sensor model with random frames; its kernels run on the CPU."""
    n = 4096
    slots = torch.arange(n) % 3
    world.env.num_envs = n
    vars(world.env._object_catalog).update(global_env_object_index=slots, global_env_object_index_int32=slots.int())
    pose = torch.cat((torch.randn(n, 3), random_orientation(n, "cpu")), -1)
    robot = _data(joint_pos=torch.zeros(n, 29), joint_vel=torch.zeros(n, 29), body_link_pose_w=pose[:, None].expand(-1, 3, -1),
                  body_link_vel_w=torch.zeros(n, 3, 6))
    hand = SimpleNamespace(controller=SimpleNamespace())
    world.env.scene = SimpleNamespace(env_origins=torch.randn(n, 3))
    world.env.action_manager = SimpleNamespace(get_term=lambda name: hand, active_terms=["hand"])
    term = attach_sensor_model(world.env, hand, random_object_frame=True, object_origin_offset=0.05, object_size_error=0.1,
                               object_jitter_position_std_m=0.007)
    term._launches = {name: KernelLaunch(getattr(sensor_kernels, f"_{name}"), "cpu") for name in ("episode_begin", "record", "read")}
    term._asset, term._object = robot, _data(root_link_pose_w=pose)
    return term


def _draws(term):
    return [value.clone() for value in (term.object_frame, term.object_origin_offset, term.object_size_factor)]


def test_a_frame_is_drawn_uniformly_at_the_reset_and_lasts_the_episode(sensors):
    torch.manual_seed(0)
    sensors.reset(None)
    frame, offset, factor = _draws(sensors)
    share = torch.bincount(frame, minlength=6) / len(frame)
    assert len(share) == 6 and (share - 1 / 6).abs().max() < 0.03
    length = offset.norm(dim=-1)
    assert length.max() <= 0.05 and torch.quantile(length, 0.5) == pytest.approx(0.025, abs=0.002)
    assert (offset.mean(0) / 0.05).abs().max() < 0.03
    assert 0.9 <= factor.min() < 0.901 and 1.099 < factor.max() <= 1.1 and factor.mean() == pytest.approx(1.0, abs=0.005)
    for draws in ((frame.float(), length), (frame.float(), factor), (length, factor)):       # independent draws
        assert abs(torch.corrcoef(torch.stack(draws))[0, 1]) < 0.06
    for _ in range(8):  # physics ticks of two control steps
        sensors.apply_actions()
        sensors.object_frame_pose_w(True)
    assert all(torch.equal(a, b) for a, b in zip(_draws(sensors), (frame, offset, factor)))
    again = torch.arange(0, len(frame), 2)
    sensors.reset(again)
    after = _draws(sensors)
    for old, new in zip((frame, offset, factor), after):
        assert torch.equal(old[1::2], new[1::2])
        assert (old[::2] != new[::2]).float().mean() > 0.8      # one of 6 frames repeats by chance
    sensors.cfg.random_object_frame = False
    sensors.reset(None)
    assert not sensors.object_frame.any() and not sensors.object_origin_offset.any() and (sensors.object_size_factor == 1).all()


def test_a_restored_episode_keeps_its_frame(sensors):
    """A pool row carries its frame into an environment with another one, and the policy sees the object as before."""
    sensors.reset(None)
    given, taken = torch.arange(0, 60, 3), torch.arange(300, 360, 3)     # the same objects, other frames
    before, seen = _draws(sensors), sensors.object_frames.shape_input()[given].clone()
    rows = sensors.capture_episode(given)
    sensors.reset(taken)
    assert not torch.equal(sensors.object_frame[taken], before[0][given])
    sensors.restore_episode(taken, rows)
    for stored, now in zip(before, _draws(sensors)):
        assert torch.equal(now[taken], stored[given])
    torch.testing.assert_close(sensors.object_frames.shape_input()[taken], seen, rtol=0, atol=0)
    poses = sensors.object_pose_w(False)
    same = poses[given]
    sensors._object.data.root_link_pose_w.torch = poses.index_copy(0, taken, same)
    shown = sensors.object_frame_pose_w(False)
    torch.testing.assert_close(shown[taken, :3], shown[given, :3], rtol=0, atol=1e-6)
    assert quat_error_magnitude(shown[taken, 3:], shown[given, 3:]).max() < 1e-3


def test_the_actors_lift_command_reads_the_origin_of_the_pose_it_is_given(sensors):
    """T minus the height of the measured pose of the policy's frame - the centroid with the episode's origin error -, from the one
    launch that every term of an observation shares; a new tick and a new episode are read again."""
    sensors.reset(None)
    n, frames = len(sensors.object_frame), sensors.object_frames
    target, launches, launch = torch.rand(n) + 1.0, [], frames.object_pose
    frames.object_pose = lambda pose, measured: launches.append(measured) or launch(pose, measured)
    command = LiftCommand.__new__(LiftCommand)
    vars(command).update(_tracker=SimpleNamespace(lift=SimpleNamespace(height_target=target)), _sensors=sensors, _kernel=None)

    def check():
        shown = sensors.object_frame_pose_w(True)
        column = command(None, measured=True)[:, 0]
        assert launches == [True]
        launches.clear()
        measured, table, slots = sensors.object_pose_w(True), frames.table, sensors._env._object_catalog.global_env_object_index
        origin = table.centroid_m[slots] + table.radius_m[slots][:, None] * sensors.object_origin_offset
        height = measured[:, 2] + quat_apply(measured[:, 3:], origin)[:, 2]
        torch.testing.assert_close(column, (target - shown[:, 2]) / LIFT_FULL_RISE_M, rtol=0, atol=0)
        torch.testing.assert_close(column * LIFT_FULL_RISE_M, target - height, rtol=0, atol=2e-6)
        return column.clone()

    first = check()
    for _ in range(4):
        sensors.apply_actions()
    second = check()
    sensors.reset(torch.arange(0, n, 2))
    third = check()
    assert not torch.equal(first, second) and not torch.equal(second[::2], third[::2])

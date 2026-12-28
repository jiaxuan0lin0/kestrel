"""The fingertips' errors to the target grasp (task/mdp/fingertip_error.py): the columns against the graded term's own kernel and
against the poses they are to correct, zero at the target, the measured and the simulated reading, the switch and the actor's
inputs with and without it, the burn-in replay of a restored pool frame. CPU, and CUDA where there is one."""
from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from manipulation.robots import H22_JOINT_NAMES, H22_PALM_BODY_NAME
from manipulation.robots.h22_hand_geometry import quaternion_matrix
from manipulation.tasks.kestrel.core.checkpoint.shared_contract import apply_fingertip_error_group
from manipulation.tasks.kestrel.core.mdp.observations import FINGERTIP_ERROR_KEY
from manipulation.tasks.kestrel.core.rl.model.model import GoalConditionedPointNetModel
from manipulation.tasks.kestrel.core.sensing.hand_kinematics import HandLinkKinematics
from manipulation.tasks.kestrel.task.guidance import hand_nodes as hn
from manipulation.tasks.kestrel.task.mdp import fingertip_error as fe
from manipulation.tasks.kestrel.task.pool.burn_in import BurnInLayout
from manipulation.tasks.kestrel.task.runner_cfg import KestrelRunnerCfg
from tests.kestrel.task.test_hand_nodes import NODES, TIPS, _buffers, _devices, _own, _Robot, _targets, _term, _write_tables
from tests.kestrel.task.test_live_input_normalization import WIDTHS

N = 96
IDS = [7, 9, 12]


def _quaternions(rng, *shape):
    q = rng.normal(size=(*shape, 4))
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _pose(rng, *shape):
    return np.concatenate((rng.normal(0.0, 0.3, (*shape, 3)), _quaternions(rng, *shape)), -1)


def _compose(a, b):
    """The pose a b of poses (.., 7) xyzw."""
    r = quaternion_matrix(a[3:])
    x, y, z, w = a[3:]
    m = np.array([[w, -z, y, x], [z, w, -x, y], [-y, x, w, z], [-x, -y, -z, w]])
    return np.concatenate((a[:3] + r @ b[:3], m @ b[3:]))


class _Sensors:
    """Two readings of the robot and the object: the measured one and the simulated one."""

    def __init__(self, readings):
        self.readings = readings

    def robot_state(self, measured=True):
        joints, palm, _ = self.readings[measured]
        return SimpleNamespace(joint_pos=joints, palm_pose_w=palm)

    def object_pose_w(self, measured=True):
        return self.readings[measured][2]


def _observation(monkeypatch, device, robot, targets, goals, readings):
    """The term of N environments whose episodes have the targets ``goals`` (rows of ``targets``)."""
    robot.num_joints = len(robot.order)
    tensor = lambda value: torch.tensor(np.asarray(value), dtype=torch.float32, device=device)  # noqa: E731
    tracker = SimpleNamespace(
        cfg=SimpleNamespace(hand_nodes_path=hn.HAND_NODES_PATH),
        final_target_hand_q=tensor([targets[g].hand_q_rad for g in goals]),
        final_target_palm_position_object=tensor([targets[g].palm_position_object_m for g in goals]),
        final_target_palm_quaternion_object=tensor([targets[g].palm_quaternion_object_xyzw for g in goals]))
    sensors = _Sensors({key: tuple(tensor(value) for value in reading) for key, reading in readings.items()})
    monkeypatch.setattr(fe, "get_task_state", lambda env: tracker)
    monkeypatch.setattr(fe, "get_sensor_model", lambda env: sensors)
    env = SimpleNamespace(num_envs=len(goals), device=device, scene={"robot": robot})
    return fe.FingertipErrorObservation(SimpleNamespace(params={}), env), env


def _reading(rng, robot, n=N):
    """Joints (n, J) of the articulation, a palm and an object in the world."""
    joints = np.zeros((n, len(robot.order)))
    hand = [robot.order.index(name) for name in H22_JOINT_NAMES]
    joints[:, hand] = rng.uniform(-0.2, 1.2, (n, 22))
    return joints, _pose(rng, n), _pose(rng, n)


@pytest.mark.parametrize("device", _devices())
def test_distance_and_angle_are_the_graded_ones_and_way_and_turn_lead_to_the_target(tmp_path, monkeypatch, device):
    """Without sensing errors: the distance and the angle of every finger are the way W_k and the link angle theta_k of the
    graded node kernel in free space (a way table without detours whose centres are the reference grasp's), and the way and
    the turn, taken from the palm frame to the world and applied to the pad, give its pose in the target grasp."""
    rng = np.random.default_rng(3)
    robot = _Robot(rng)
    targets = _targets(IDS, rng)
    path, _ = _write_tables(tmp_path, IDS, rng)
    table = dict(np.load(path))
    way, _ = _term(tmp_path, path, targets, _own(targets), robot, device, rng)
    reference = way.reference_link_pose[:, TIPS].cpu().double().numpy()                # (targets, pads, 7) in the object
    centre = np.stack([[pose[:3] + quaternion_matrix(pose[3:]) @ NODES.offsets_m[k] for pose, k in zip(row, TIPS)]
                       for row in reference])
    table.update(centre=np.float32(centre), data=np.zeros_like(table["data"]))
    np.savez(path, **table)
    way, _ = _term(tmp_path, path, targets, _own(targets), robot, device, rng)

    goals = rng.integers(0, len(IDS), N)
    joints, palm, obj = _reading(rng, robot)
    term, env = _observation(monkeypatch, device, robot, targets, goals, {True: (joints, palm, obj)})
    out = term(env)
    assert out.shape == (N, len(term.COLUMNS)) == (N, 40)
    out = out.reshape(N, 5, 8)

    # The simulator's link poses of these joints, and the graded term on them.
    bodies = HandLinkKinematics(robot, [name for name in robot.body_names if name.startswith("right_")], N, device)
    links = bodies(torch.tensor(joints, dtype=torch.float32, device=device),
                   torch.tensor(palm, dtype=torch.float32, device=device))
    poses = torch.zeros(N, len(robot.body_names), 7, device=device)
    poses[:, [robot.body_names.index(name) for name in bodies.links]] = links
    tracker = SimpleNamespace(
        **_buffers(N, device), episode_goal_index=torch.tensor([IDS[g] for g in goals], device=device),
        _robot=SimpleNamespace(data=SimpleNamespace(body_link_pose_w=SimpleNamespace(torch=poses))),
        _asset=SimpleNamespace(data=SimpleNamespace(root_link_pose_w=SimpleNamespace(
            torch=torch.tensor(obj, dtype=torch.float32, device=device)))))
    way.reset(None, N)
    way(tracker)
    torch.testing.assert_close(fe.POSITION_UNIT_M * out[..., 6], tracker.target_node_way_m, rtol=0, atol=2e-6)
    torch.testing.assert_close(out[..., 7], tracker.target_node_angle_rad[:, TIPS], rtol=0, atol=2e-5)

    out = out.cpu().double().numpy()
    link_of = {name: links[:, k].cpu().double().numpy() for k, name in enumerate(bodies.links)}
    for n in range(N):
        palm_r = quaternion_matrix(palm[n, 3:])
        for f, k in enumerate(TIPS):
            pad = link_of[NODES.links[k]][n]
            target = _compose(obj[n], reference[goals[n], f])
            here = pad[:3] + quaternion_matrix(pad[3:]) @ NODES.offsets_m[k]
            there = target[:3] + quaternion_matrix(target[3:]) @ NODES.offsets_m[k]
            np.testing.assert_allclose(here + palm_r @ (fe.POSITION_UNIT_M * out[n, f, :3]), there, atol=2e-6)
            angle = np.linalg.norm(out[n, f, 3:6])
            axis = palm_r @ out[n, f, 3:6] / angle
            turn = quaternion_matrix(np.append(math.sin(angle / 2) * axis, math.cos(angle / 2)))
            np.testing.assert_allclose(turn @ quaternion_matrix(pad[3:]), quaternion_matrix(target[3:]), atol=1e-5)
            np.testing.assert_allclose((np.linalg.norm(out[n, f, :3]), angle), out[n, f, 6:], atol=1e-5)
            assert angle <= math.pi + 1e-6


@pytest.mark.parametrize("device", _devices())
def test_zero_at_the_target_and_each_reading_is_read(monkeypatch, device):
    """A hand exactly in its target grasp reads zero in every column, wherever the object is; the measured reading is the
    actor's and measured=False reads the simulated state."""
    rng = np.random.default_rng(5)
    robot = _Robot(rng)
    targets = _targets(IDS, rng)
    goals = rng.integers(0, len(IDS), N)
    joints, _, obj = _reading(rng, robot)
    hand = [robot.order.index(name) for name in H22_JOINT_NAMES]
    joints[:, hand] = [targets[g].hand_q_rad for g in goals]
    palm = np.stack([_compose(obj[n], np.concatenate((targets[g].palm_position_object_m,
                                                      targets[g].palm_quaternion_object_xyzw)))
                     for n, g in enumerate(goals)])
    other = _reading(rng, robot)
    term, env = _observation(monkeypatch, device, robot, targets, goals, {False: (joints, palm, obj), True: other})
    assert float(term(env, measured=False).abs().max()) < 2e-5
    measured = term(env).clone()
    alone, env = _observation(monkeypatch, device, robot, targets, goals, {True: other})
    assert torch.equal(measured, alone(env)) and float(measured.abs().min(0).values.max()) > 0.0


def test_the_columns_are_named_by_finger():
    assert fe.FingertipErrorObservation.COLUMNS[:9] == (
        "thumb_way_x", "thumb_way_y", "thumb_way_z", "thumb_turn_x", "thumb_turn_y", "thumb_turn_z", "thumb_distance",
        "thumb_angle", "index_way_x")
    assert H22_PALM_BODY_NAME not in NODES.links


def _env_cfg(**fields):
    from manipulation.tasks.kestrel.task.env_cfg import KestrelEnvCfg

    cfg = KestrelEnvCfg(**fields)
    cfg.configure_observations()
    return cfg


def test_the_switch_adds_the_group_before_the_snapshot_and_without_it_nothing_changes():
    before = KestrelRunnerCfg().to_dict()
    plain = copy.deepcopy(before)
    cfg = _env_cfg(fingertip_error=False)
    assert cfg.observations.fingertip_error is None
    apply_fingertip_error_group(plain, cfg.observations)
    assert plain == before
    train = copy.deepcopy(before)
    apply_fingertip_error_group(train, _env_cfg().observations)
    names = before["obs_groups"]["actor"]
    at = names.index("hand_object_geometry")
    assert train["obs_groups"]["actor"] == [*names[:at], FINGERTIP_ERROR_KEY, *names[at:]]
    assert train["actor"].pop("normalized_columns") == {**before["actor"].pop("normalized_columns"),
                                                        FINGERTIP_ERROR_KEY: [[0, None]]}
    assert train["actor"] == before["actor"] and train["critic"] == before["critic"]
    assert train["obs_groups"]["critic"] == before["obs_groups"]["critic"]


def _actor(train, obs):
    """The actor's input layers of a runner configuration (the snapshot group read as plain columns here)."""
    cfg = train["actor"]
    return GoalConditionedPointNetModel(
        obs=obs, obs_groups={"actor": train["obs_groups"]["actor"]}, obs_set="actor", output_dim=1, hidden_dims=[16],
        obs_normalization=True, normalized_columns=cfg["normalized_columns"], policy_block_group=cfg["policy_block_group"],
        policy_blocks=cfg["policy_blocks"], policy_block_embedding_dim=cfg["policy_block_embedding_dim"])


def test_the_actor_reads_the_group_normalized_and_a_burn_in_window_gives_it_back():
    train = KestrelRunnerCfg().to_dict()
    apply_fingertip_error_group(train, SimpleNamespace(fingertip_error=object()))
    train["obs_groups"]["actor"] = [name for name in train["obs_groups"]["actor"] if name != "hand_split"]
    train["actor"]["normalized_columns"].pop("feedforward_command")                   # the runner inserts that group
    generator = torch.Generator().manual_seed(2)
    widths = {**WIDTHS, FINGERTIP_ERROR_KEY: 40}
    obs = TensorDict({name: torch.randn(N, widths.get(name, 3), generator=generator)
                      for name in train["obs_groups"]["actor"]}, [N])
    obs["policy_block"] = torch.zeros(N, 1)
    actor = _actor(train, obs)
    (block,) = [block for block in actor.fused_blocks if block.group == FINGERTIP_ERROR_KEY]
    assert block.normalization == "plain" and block.end - block.start == 40 and block.end <= actor.normalized_non_point_dim
    actor.update_normalization(obs)
    fused = actor._fused_features(obs)[:, block.start:block.end]
    normalizer = actor.obs_normalizer
    torch.testing.assert_close(fused, (obs[FINGERTIP_ERROR_KEY] - normalizer._mean[:, block.start:block.end])
                               / (normalizer._std[:, block.start:block.end] + normalizer.eps), rtol=0, atol=0)

    layout = BurnInLayout((actor,), obs)
    ids = torch.tensor([3, 50, 11])
    replayed = layout.groups_of(layout.capture(obs, ids), layout.static_rows(obs, ids), ids)
    assert layout.contract()["groups"][FINGERTIP_ERROR_KEY] == {"width": 40, "stored": 40, "static": 0, "compact": None}
    assert torch.equal(replayed[FINGERTIP_ERROR_KEY], obs[FINGERTIP_ERROR_KEY][ids])
    assert torch.equal(actor._fused_features(replayed), actor._fused_features(obs[ids]))

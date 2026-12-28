"""The target hand at the object's surface (core/mdp/target_hand_geometry.py): the keypoints against the URDF's link frames, the
points against a full scan, and what a change of the target, the object or the object's frame updates."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from manipulation.robots import FR3_JOINT_NAMES, H22_JOINT_NAMES
from manipulation.robots.h22_hand_geometry import H22HandGeometry, quaternion_matrix
from manipulation.tasks.kestrel.core.mdp import target_hand_geometry as tg
from manipulation.tasks.kestrel.shape.keypoints import load_hand_keypoints
from manipulation.tasks.kestrel.shape.point_tokens import exhaustive_neighbours
from tests.kestrel.core.test_hand_object_attention import DEVICES, _table

N = 24


class _Robot:
    def __init__(self, rng):
        self.order = [*FR3_JOINT_NAMES, *(H22_JOINT_NAMES[k] for k in rng.permutation(len(H22_JOINT_NAMES)))]
        self.num_joints = len(self.order)

    def find_joints(self, names, preserve_order=True):
        assert preserve_order
        return [self.order.index(name) for name in names], list(names)


def _decoded(out):
    """The columns of the group (N, 272): point ids, keypoints, slot, frame."""
    bits = out.contiguous().view(torch.int32)
    ids = torch.stack((bits[:, :216] & 0x7FF, (bits[:, :216] >> 11) & 0x7FF), -1).reshape(-1, 18, 24)
    return ids, out[:, 216:270].reshape(-1, 18, 3), bits[:, 270] & 0x7FFFFF, bits[:, 271] & 0x7FFFFF


def _term(monkeypatch, device):
    rng = np.random.default_rng(1)
    table, _ = _table(device)
    quaternion = rng.normal(size=(N, 4))
    tensor = lambda value: torch.tensor(value, dtype=torch.float32, device=device)  # noqa: E731
    tracker = SimpleNamespace(
        final_target_hand_q=tensor(rng.uniform(-0.2, 1.2, (N, 22))),
        final_target_palm_position_object=tensor(rng.uniform(-0.08, 0.08, (N, 3))),
        final_target_palm_quaternion_object=tensor(quaternion / np.linalg.norm(quaternion, axis=1, keepdims=True)))
    integers = lambda top: torch.tensor(rng.integers(0, top, N), dtype=torch.int32, device=device)  # noqa: E731
    slots, frame = integers(len(table.names)), integers(1024)
    monkeypatch.setattr(tg, "get_task_state", lambda env: tracker)
    monkeypatch.setattr(tg, "get_sensor_model", lambda env: SimpleNamespace(object_frame=frame))
    monkeypatch.setattr(tg, "object_catalog", lambda env: SimpleNamespace(global_env_object_index_int32=slots))
    monkeypatch.setattr(tg, "hand_object_token_table", lambda env: table)
    env = SimpleNamespace(num_envs=N, device=device, scene={"robot": _Robot(rng)}, cfg=SimpleNamespace())
    return tg.TargetHandGeometryObservation(SimpleNamespace(params={}), env), env, tracker, table, slots, frame


def _expected(tracker, table, slots, device):
    _, links, offsets = load_hand_keypoints()
    hand, keypoints = H22HandGeometry(), np.zeros((N, 18, 3))
    joints = tracker.final_target_hand_q.cpu().double().numpy()
    position = tracker.final_target_palm_position_object.cpu().double().numpy()
    quaternion = tracker.final_target_palm_quaternion_object.cpu().double().numpy()
    for n in range(N):
        frames, palm = hand.link_frames(joints[n]), quaternion_matrix(quaternion[n])
        for k, (link, offset) in enumerate(zip(links, offsets)):
            rotation, at = frames[link]
            keypoints[n, k] = position[n] + palm @ (at + rotation @ offset)
    return torch.tensor(keypoints, dtype=torch.float32, device=device)


@pytest.mark.parametrize("device", DEVICES)
def test_keypoints_and_points_of_the_present_target(monkeypatch, device):
    term, env, tracker, table, slots, frame = _term(monkeypatch, device)
    out = term(env)
    assert out.shape == (N, len(term.COLUMNS)) == (N, tg.TARGET_WIDTH) == (N, 272)
    ids, keypoints, slot, index = _decoded(out)
    torch.testing.assert_close(keypoints, _expected(tracker, table, slots, device), rtol=0, atol=2e-6)
    assert torch.equal(ids, exhaustive_neighbours(keypoints.contiguous(), slots, table.scales, table.points))
    assert torch.equal(slot, slots) and torch.equal(index, frame)


@pytest.mark.parametrize("device", DEVICES)
def test_only_a_changed_target_or_object_is_computed(monkeypatch, device):
    """A row whose target and object stay is not touched, however the others change; every kind of change is noticed; the frame's
    column is always the present one."""
    term, env, tracker, table, slots, frame = _term(monkeypatch, device)
    term(env)
    term._out[:, :270] = 0.0
    tracker.final_target_hand_q[2, 21] += 0.1
    tracker.final_target_palm_position_object[5, 0] += 0.01
    tracker.final_target_palm_quaternion_object[7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device)
    slots[11] = (slots[11] + 1) % len(table.names)
    frame[13] = (frame[13] + 1) % 1024
    ids, keypoints, slot, index = _decoded(term(env))
    changed = [2, 5, 7, 11]
    rest = [n for n in range(N) if n not in changed]
    assert float(term._out[rest, :270].abs().max()) == 0.0
    torch.testing.assert_close(keypoints[changed], _expected(tracker, table, slots, device)[changed], rtol=0, atol=2e-6)
    assert torch.equal(ids[changed], exhaustive_neighbours(keypoints.contiguous(), slots, table.scales, table.points)[changed])
    assert torch.equal(slot, slots) and torch.equal(index, frame)

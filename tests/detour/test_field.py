"""The detour field's labels, inputs and export, on small made-up data."""
import numpy as np
import pytest
import torch

from train.detour.field import CHAIN_BALLS, NODES, DetourField, ExportedField, ObjectClearance
from train.detour.field_inputs import check_labels, pack_paths, read_paths
from train.detour.paths import POSES
from train.detour.train_field import STAGES, batch_states, loss_per_state

TARGETS, OBJECTS = 6, 2


@pytest.fixture
def field():
    torch.manual_seed(3)
    finger = torch.arange(NODES) * 5 // NODES
    mean = torch.nn.functional.one_hot(finger, 5).float()
    inputs = dict(ball_radius=torch.full((OBJECTS, CHAIN_BALLS), 0.008),
                  ball_weights=torch.softmax(torch.randn(OBJECTS, CHAIN_BALLS, NODES), 2),
                  ball_finger=torch.randint(5, (CHAIN_BALLS,)), finger_mean=mean / mean.sum(0),
                  target_allowance=torch.zeros(TARGETS, CHAIN_BALLS), target_nodes=torch.randn(TARGETS, NODES, 3) * 0.05,
                  target_object=torch.arange(TARGETS) % OBJECTS, target_features=torch.randn(TARGETS, 102))
    return DetourField(inputs, list(ObjectClearance(OBJECTS).weights))


def straight_paths(goal: np.ndarray, start: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nodes (N, 97, 24, 3) on the straight lines and their remaining lengths."""
    t = np.linspace(0, 1, POSES)[None, :, None, None]
    y = (start[:, None] + (goal - start)[:, None] * t).astype(np.float32)
    left = np.linalg.norm(np.diff(y.astype(float), axis=1, append=goal[:, None]), axis=-1)[:, ::-1].cumsum(1)[:, ::-1]
    return y, left.astype(np.float32)


def write_labels(folder, target_id, goal, **changes):
    rng = np.random.default_rng(0)
    tid = np.repeat(target_id, 3)
    ref = np.repeat(goal, 3, 0)
    y, suffix = straight_paths(ref, ref + rng.normal(size=ref.shape) * 0.05)
    q = np.zeros((len(tid), POSES, 28), np.float32)
    arrays = dict(accepted=np.ones(len(tid), bool), tid=tid, Q0=q[:, 0], q=q, y=y, suffix=suffix, ref=ref,
                  linear_ok=np.arange(len(tid)) % 2 == 0) | changes
    (folder / "labels").mkdir(exist_ok=True)
    np.savez(folder / "labels/0.npz", **arrays)
    return arrays


def test_export_is_the_trained_field_and_ignores_the_noise(field):
    row = torch.arange(TARGETS)
    nodes = field.target_nodes + torch.randn(TARGETS, NODES, 3) * 0.05
    exported = ExportedField(field)
    with torch.no_grad():
        value = field.flow(field.state(nodes - field.target_nodes, row, field.codes()))
        assert torch.allclose(exported(nodes, row, torch.randn(TARGETS, NODES)), value, atol=1e-6)
        assert exported(field.target_nodes, row, torch.randn(TARGETS, NODES)).abs().max() < 1e-7


def test_a_straight_path_has_no_detour():
    goal = np.random.default_rng(1).normal(size=(64, NODES, 3)).astype(np.float32) * 0.05
    y, left = straight_paths(goal, goal + 0.06)
    rows = torch.cat([torch.from_numpy(y).flatten(2), torch.from_numpy(left)], 2)
    path = torch.arange(64)
    x, detour, direction, *_ = batch_states(torch.stack([rows[:, 10], rows[:, 13]]), path, torch.from_numpy(goal),
                                            torch.zeros(64, dtype=torch.bool), path)
    on_path = (x == torch.from_numpy(y[:, 10] - goal)).flatten(1).all(1)
    assert 0 < on_path.sum() < 64
    assert detour[on_path].max() < 1e-5
    assert torch.allclose(direction.square().sum(2).mean(1), torch.ones(64), atol=1e-4)


@pytest.mark.parametrize("stage", STAGES)
def test_every_parameter_gets_a_gradient(field, stage):
    x = torch.randn(8, NODES, 3) * 0.05
    direction = x / x.square().sum(2).mean(1, keepdim=True).sqrt()[:, :, None]
    loss, *_ = loss_per_state(field, x, torch.arange(8) % TARGETS, torch.rand(8, NODES) * 0.01, direction,
                              torch.randn(8, NODES), torch.rand(8, 1), stage)
    loss.mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in field.parameters())


def test_check_labels(tmp_path):
    target_id = np.array([5, 9])
    goal = np.random.default_rng(2).normal(size=(2, NODES, 3)).astype(np.float32) * 0.05
    good = write_labels(tmp_path, target_id, goal)
    assert check_labels(tmp_path / "labels/0.npz", target_id)["paths"] == 6
    write_labels(tmp_path, target_id, goal, suffix=good["suffix"] * 1.01)
    with pytest.raises(ValueError, match="remaining lengths differ"):
        check_labels(tmp_path / "labels/0.npz", target_id)
    write_labels(tmp_path, target_id, goal, accepted=good["tid"] == 5)
    with pytest.raises(ValueError, match="no path for the target grasps"):
        check_labels(tmp_path / "labels/0.npz", target_id)


def test_packed_paths_round_trip(tmp_path):
    target_id = np.array([5, 9])
    goal = np.random.default_rng(2).normal(size=(2, NODES, 3)).astype(np.float32) * 0.05
    accepted = np.array([True, False, True, True, True, False])
    labels = write_labels(tmp_path, target_id, goal, accepted=accepted)
    inputs = dict(target_id=torch.from_numpy(target_id), target_nodes=torch.from_numpy(goal), objects=torch.tensor([0]),
                  target_object=torch.zeros(len(target_id), dtype=torch.long))
    pack_paths(tmp_path, inputs, tmp_path / "paths.f32")
    paths, target, blocked = read_paths(tmp_path / "paths.f32")
    assert target.tolist() == [0, 0, 1, 1]
    assert blocked.tolist() == (~labels["linear_ok"][accepted]).tolist()
    assert np.array_equal(paths[:, :, :72].reshape(4, POSES, NODES, 3), labels["y"][accepted])
    assert np.array_equal(paths[:, :, 72:], labels["suffix"][accepted])

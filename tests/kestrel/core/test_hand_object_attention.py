"""The hand-object attention (shape/point_tokens.py, core/rl/model/hand_object_attention.py and its fused kernels):
exact token search and replay, the readout's layout and math, and the PPO integration."""
from __future__ import annotations

import inspect
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from manipulation.tasks.kestrel.core.mdp.observations import POLICY_OBSERVATION_DIM
from manipulation.tasks.kestrel.core.rl.model.d2 import (
    D2_ACTION_DIM,
    SPLIT_GROUP,
    TEACHER_GROUP,
    D2RecurrentPointNetModel,
)
from manipulation.tasks.kestrel.core.rl.model import hand_object_attention_kernels as hk
from manipulation.tasks.kestrel.core.rl.model.hand_object_attention import (
    HAND_OBJECT_ATTENTION_CONFIG,
    HandObjectAttention,
)
from manipulation.tasks.kestrel.core.rl.model.model import OBJECT_INDEX_COLUMN
from manipulation.tasks.kestrel.core.rl.model.recurrent import RecurrentPointNetModel
from manipulation.tasks.kestrel.core.rl.ppo import KestrelPPO
from manipulation.tasks.kestrel.core.rl.runner_cfg import D2NetSqrtGaussianDistributionCfg
from manipulation.tasks.kestrel.core.rl.split_teacher import SplitTeacher
from manipulation.tasks.kestrel.core.targets.target_set import load as load_target_set
from manipulation.tasks.kestrel.shape import point_tokens as pt
from manipulation.tasks.kestrel.shape.distance_code import distance_code
from manipulation.tasks.kestrel.shape.point_tokens import (
    POINT_TOKEN_TABLE_PATH,
    SNAPSHOT_WIDTH,
    PointTokenTable,
    build_trees,
    decode_snapshot,
    exhaustive_neighbours,
    launch_snapshot,
    reconstruct_tokens,
)

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
ROOT = Path(__file__).resolve().parents[3]
GEOMETRY = "hand_object_geometry"
GEOMETRY_TRUE = "hand_object_geometry_true"
SHAPE = "object_shape"


def _pilot(count=4):
    target_set = load_target_set("newton_pilot100x10_v3mass")
    entries = {}
    for entry in target_set.select(target_set.target_ids).objects:
        entries.setdefault(entry.object_key, entry)
    return list(entries.values())[:count]


def _table(device, count=4):
    entries = _pilot(count)
    table = PointTokenTable(POINT_TOKEN_TABLE_PATH, [Path(e.usd_path).stem for e in entries],
                            [float(e.scale) for e in entries], device=device)
    return table, entries


def _poses(keypoints_object, object_pose, palm_q, device):
    """Body poses whose keypoint bodies 1..K sit at ``keypoints_object`` (N, K, 3) of the objects at ``object_pose``
    (N, 7, float64), zero offsets; body 0 is the palm with orientation ``palm_q``."""
    n, k = keypoints_object.shape[:2]
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_quat(object_pose[:, 3:])
    world = np.einsum("nij,nkj->nki", rotation.as_matrix(), keypoints_object) + object_pose[:, None, :3]
    body = np.zeros((n, k + 1, 7))
    body[..., 6] = 1.0
    body[:, 0, 3:] = palm_q
    body[:, 1:, :3] = world
    tensors = [torch.as_tensor(v, dtype=torch.float32, device=device) for v in (body, object_pose)]
    keypoint_body = wp.array(np.arange(1, k + 1, dtype=np.int32), dtype=wp.int32, device=device)
    offsets = wp.array(np.zeros((k, 3), np.float32), dtype=wp.vec3, device=device)
    return tensors[0], tensors[1], keypoint_body, offsets


def _random_state(table, n, rng, device, spread=0.12):
    registration = torch.as_tensor(rng.integers(0, len(table.names), n), dtype=torch.int32, device=device)
    keypoints = rng.normal(size=(n, 18, 3)) * spread
    quat = rng.normal(size=(n, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    object_pose = np.concatenate((rng.uniform(-1, 1, size=(n, 3)), quat), -1)
    palm_q = rng.normal(size=(n, 4))
    palm_q /= np.linalg.norm(palm_q, axis=-1, keepdims=True)
    return registration, keypoints, object_pose, palm_q


def _snapshot(table, registration, keypoints, object_pose, palm_q, device):
    body, obj, keypoint_body, offsets = _poses(keypoints, object_pose, palm_q, device)
    out = torch.zeros(len(registration), SNAPSHOT_WIDTH, device=device)
    launch_snapshot(body, obj, registration, keypoint_body, offsets, 0, table, out)
    if out.is_cuda:
        torch.cuda.synchronize()
    return out


# -- exact search ----------------------------------------------------------------------------------------------------
def _closest_on_triangles(p, a, b, c):
    """Closest points (P, F, 3) on triangles (F, 3) to points (P, 3) (Ericson, Real-Time Collision Detection 5.1.5),
    float64, and the barycentric weights (P, F, 3)."""
    p = p[:, None, :]
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = p - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = p - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    shape = np.broadcast_shapes(d1.shape)
    w = np.zeros(shape + (3,))
    done = np.zeros(shape, dtype=bool)

    def put(mask, weights):
        nonlocal done
        mask = mask & ~done
        w[mask] = weights[mask] if weights.ndim == len(shape) + 1 else weights
        done |= mask

    one = np.ones(shape)
    zero = np.zeros(shape)
    put((d1 <= 0) & (d2 <= 0), np.stack((one, zero, zero), -1))
    put((d3 >= 0) & (d4 <= d3), np.stack((zero, one, zero), -1))
    with np.errstate(divide="ignore", invalid="ignore"):
        v = d1 / (d1 - d3)
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), np.stack((1 - v, v, zero), -1))
        put((d6 >= 0) & (d5 <= d6), np.stack((zero, zero, one), -1))
        t = d2 / (d2 - d6)
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), np.stack((1 - t, zero, t), -1))
        s = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), np.stack((zero, 1 - s, s), -1))
        denominator = 1.0 / (va + vb + vc)
        v2, w2 = vb * denominator, vc * denominator
        put(np.ones(shape, dtype=bool), np.stack((1 - v2 - w2, v2, w2), -1))
    q = w[..., 0:1] * a + w[..., 1:2] * b + w[..., 2:3] * c
    return q, w

def _numpy_neighbours(points, scale, x):
    """Float32 distances in the kernel's summation order, ties by the smaller id: the 24 ids of one keypoint."""
    out = []
    for prefix in pt.LEVEL_PREFIXES:
        delta = points[:prefix] * np.float32(scale) - x.astype(np.float32)
        d = (delta[:, 0] * delta[:, 0] + delta[:, 1] * delta[:, 1]) + delta[:, 2] * delta[:, 2]
        out.extend(np.lexsort((np.arange(prefix), d))[:8].tolist())
    return out


@pytest.mark.parametrize("device", DEVICES)
def test_tree_search_equals_the_exhaustive_scan_on_real_clouds(device):
    table, _ = _table(device)
    rng = np.random.default_rng(5)
    registration, keypoints, object_pose, palm_q = _random_state(table, 96, rng, device)
    # Keypoints on, near and far from the surface: some exactly at stored points.
    unit = table.points.cpu().numpy()
    scales = table.scales.cpu().numpy()
    reg = registration.cpu().numpy()
    keypoints[:, :4] = unit[reg[:, None], rng.integers(0, 2048, (96, 4))] * scales[reg, None, None]
    keypoints[:, 4:8] *= 4.0
    snapshot = _snapshot(table, registration, keypoints, object_pose, palm_q, device)
    fields = decode_snapshot(snapshot)
    reference = exhaustive_neighbours(fields["keypoints"].contiguous(), registration, table.scales, table.points)
    assert torch.equal(fields["ids"].int(), reference)
    for env in range(0, 96, 7):
        for k in (0, 5, 17):
            expected = _numpy_neighbours(unit[reg[env]], scales[reg[env]], fields["keypoints"][env, k].cpu().numpy())
            assert fields["ids"][env, k].tolist() == expected


@pytest.mark.parametrize("device", DEVICES)
def test_tree_search_breaks_ties_by_the_smaller_original_id(device):
    """A cloud of duplicated grid points (many exactly equal distances): the tree's order equals the full scan's."""
    rng = np.random.default_rng(9)
    grid = np.stack(np.meshgrid(*[np.arange(-4, 4)] * 3, indexing="ij"), -1).reshape(-1, 3).astype(np.float32) * 0.01
    cloud = grid[rng.integers(0, len(grid), 2048)]
    cloud[1000:1010] = cloud[0]
    order, lower, upper = build_trees(cloud)
    table = SimpleNamespace(points=torch.as_tensor(cloud[None], device=device),
                            normals=torch.zeros(1, 2048, 3, device=device),
                            order=torch.as_tensor(order[None], device=device),
                            lower=torch.as_tensor(lower[None], device=device),
                            upper=torch.as_tensor(upper[None], device=device),
                            scales=torch.ones(1, device=device))
    keypoints = grid[rng.integers(0, len(grid), (64, 18))].astype(np.float64) + rng.choice([0.0, 0.005], (64, 18, 3))
    identity = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (64, 1))
    registration = torch.zeros(64, dtype=torch.int32, device=device)
    snapshot = _snapshot(table, registration, keypoints, identity, identity[:, 3:], device)
    fields = decode_snapshot(snapshot)
    reference = exhaustive_neighbours(fields["keypoints"].contiguous(), registration, table.scales, table.points)
    assert torch.equal(fields["ids"].int(), reference)
    for env in range(0, 64, 9):
        assert fields["ids"][env, 0].tolist() == _numpy_neighbours(cloud, 1.0, fields["keypoints"][env, 0].cpu().numpy())


def test_tables_are_the_audited_original_fps_clouds_normals_and_trees():
    """The table's rows: unit clouds x scale = the catalog's metric clouds, every prefix tree a valid partition, the
    normals the nearest visual triangles' winding normals (numpy brute force on a sample), the builder's comparison
    against the 11-18 audit bank recorded with zero differing objects."""
    import json

    record = json.loads(POINT_TOKEN_TABLE_PATH.with_suffix(".json").read_text())
    audit = record["verification"]["audit_bank"]
    assert audit["objects_compared"] == 100 and not any(audit["objects_differing"].values())
    table, entries = _table("cpu", 3)
    with np.load(POINT_TOKEN_TABLE_PATH) as data:
        rows = {str(name): i for i, name in enumerate(data["names"])}
        faces = data["face"]
    for i, entry in enumerate(entries):
        unit = table.points[i].numpy()
        with np.load(entry.geometry_path) as geometry:
            metric = geometry["surface_points_m"]
            vertices = geometry["visual_points"].astype(np.float32).astype(np.float64)
            triangles = geometry["visual_faces"]
        assert np.abs(unit * np.float32(entry.scale) - metric).max() < 3e-8
        order = table.order[i].numpy()
        for level, prefix in enumerate(pt.LEVEL_PREFIXES):
            ids = order[pt.ORDER_OFFSETS[level]:pt.ORDER_OFFSETS[level] + prefix]
            assert sorted(ids.tolist()) == list(range(prefix))
        sample = np.arange(0, 2048, 37)
        a, b, c = (vertices[triangles[:, j]] for j in range(3))
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        q, _ = _closest_on_triangles(unit[sample].astype(np.float64), a, b, c)
        d = np.linalg.norm(q - unit[sample, None].astype(np.float64), axis=-1)
        best = d.argmin(-1)
        unique = (d <= d[np.arange(len(sample)), best][:, None] + 1e-7).sum(-1) == 1
        face = faces[rows[table.names[i]], sample]
        assert (face[unique] == best[unique]).all()
        cosine = (table.normals[i].numpy()[sample] * normal[face]).sum(-1)
        assert np.allclose(cosine, 1.0, atol=1e-5)


# -- snapshot and replay ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
def test_snapshot_layout_tokens_and_palm_frame(device):
    from scipy.spatial.transform import Rotation

    table, _ = _table(device)
    rng = np.random.default_rng(13)
    registration, keypoints, object_pose, palm_q = _random_state(table, 32, rng, device)
    snapshot = _snapshot(table, registration, keypoints, object_pose, palm_q, device)
    fields = decode_snapshot(snapshot)
    assert torch.equal(fields["registration"], registration)
    assert bool((fields["tags"] == 0x3F800000).all()) and bool(torch.isfinite(snapshot).all())
    assert bool(((snapshot[:, :216] >= 1) & (snapshot[:, :216] < 2)).all())
    np.testing.assert_allclose(fields["keypoints"].cpu().numpy(), keypoints, atol=2e-6)
    expected_q = (Rotation.from_quat(palm_q).inv() * Rotation.from_quat(object_pose[:, 3:])).as_quat()
    q = fields["quaternion"].cpu().numpy().astype(np.float64)
    assert np.minimum(np.abs(q - expected_q).max(-1), np.abs(q + expected_q).max(-1)).max() < 1e-5
    tokens = reconstruct_tokens(snapshot, table.scales, table.points, table.normals).cpu().numpy().astype(np.float64)
    assert tokens.shape == (32, 18, 24, 8)
    ids = fields["ids"].cpu().numpy()
    reg = registration.cpu().numpy()
    unit = table.points.cpu().numpy().astype(np.float64)
    normals = table.normals.cpu().numpy().astype(np.float64)
    scale = table.scales.cpu().numpy().astype(np.float64)
    rotation = Rotation.from_quat(expected_q).as_matrix()
    delta = unit[reg[:, None, None], ids] * scale[reg, None, None, None] - keypoints[:, :, None]
    r = np.einsum("nij,nktj->nkti", rotation, delta) / 0.05
    n = np.einsum("nij,nktj->nkti", rotation, normals[reg[:, None, None], ids])
    np.testing.assert_allclose(tokens[..., :3], r, atol=2e-4)
    np.testing.assert_allclose(tokens[..., 3:6], n, atol=2e-5)
    np.testing.assert_allclose(tokens[..., 6], np.linalg.norm(delta, axis=-1) / 0.05, atol=2e-4)
    # The keypoint's signed distance to the token's tangent plane, -r . n = (keypoint - point) . normal, in B's code u.
    plane = -(delta * normals[reg[:, None, None], ids]).sum(-1)
    np.testing.assert_allclose(tokens[..., 7], distance_code(torch.as_tensor(plane)).numpy(), atol=1e-5)
    # |r| is rotation invariant; tokens of a level are sorted by distance.
    np.testing.assert_allclose(np.linalg.norm(tokens[..., :3], axis=-1), tokens[..., 6], atol=1e-4)
    level = tokens[..., 6].reshape(32, 18, 3, 8)
    assert (np.diff(level, axis=-1) >= -1e-5).all()


@pytest.mark.parametrize("device", DEVICES)
def test_tokens_replay_bit_exactly_after_storage_and_shuffling(device):
    table, _ = _table(device)
    rng = np.random.default_rng(17)
    registration, keypoints, object_pose, palm_q = _random_state(table, 64, rng, device)
    snapshot = _snapshot(table, registration, keypoints, object_pose, palm_q, device)
    tokens = reconstruct_tokens(snapshot, table.scales, table.points, table.normals)
    # Through a rollout storage's copy, a TensorDict shuffle and a padded-sequence round trip.
    storage = TensorDict({GEOMETRY: torch.zeros(4, 64, SNAPSHOT_WIDTH, device=device)}, [4, 64])
    storage[2] = TensorDict({GEOMETRY: snapshot}, [64])
    perm = torch.randperm(64, device=device)
    replay = storage[2][perm][GEOMETRY].clone()
    again = reconstruct_tokens(replay, table.scales, table.points, table.normals)
    assert torch.equal(again.view(torch.int32), tokens[perm].view(torch.int32))
    assert torch.equal(replay.view(torch.int32), snapshot[perm].view(torch.int32))


# -- the readout -----------------------------------------------------------------------------------------------------
def _split_state(count, generator):
    rand = lambda *s: torch.rand(*s, generator=generator)  # noqa: E731
    p_lo, p_hi = -rand(count, 22) * 10.0, rand(count, 22) * 10.0
    f_max = 0.5 + rand(count, 22) * 2.0
    p = p_lo + (p_hi - p_lo) * rand(count, 22)
    f = (2.0 * rand(count, 22) - 1.0) * f_max
    reading = 0.6 * rand(count, 22)
    return torch.cat((p, f, p_lo, p_hi, f_max, reading), dim=-1)


def _observations(count, generator, snapshot, true_snapshot):
    policy = torch.randn(count, POLICY_OBSERVATION_DIM, generator=generator)
    policy[:, OBJECT_INDEX_COLUMN] = 0.0
    values = {"policy": policy, "feedforward_command": torch.randn(count, 22, generator=generator),
              "object_goal": torch.rand(count, 18, generator=generator), SHAPE: torch.randn(count, 30, generator=generator),
              SPLIT_GROUP: _split_state(count, generator), TEACHER_GROUP: torch.rand(count, 22, generator=generator),
              "course_pose_progress": torch.rand(count, 2, generator=generator)}
    values[GEOMETRY] = snapshot
    values[GEOMETRY_TRUE] = true_snapshot
    return TensorDict(values, [count])


# The actor reads the measured snapshot, the critic the simulated one (each through its own attention readout).
GROUPS = {"actor": ["policy", "feedforward_command", "object_goal", SHAPE, GEOMETRY, SPLIT_GROUP],
          "critic": ["policy", "feedforward_command", "object_goal", "course_pose_progress", SHAPE, GEOMETRY_TRUE]}


def _models(obs, seed=0, normalization=True):
    torch.manual_seed(seed)
    actor = D2RecurrentPointNetModel(obs, GROUPS, "actor", D2_ACTION_DIM, hidden_dims=[32, 16],
                                     obs_normalization=normalization,
                                     distribution_cfg=D2NetSqrtGaussianDistributionCfg().to_dict(),
                                     recurrent_hidden_size=24, split_head={"hidden_dims": [16]},
                                     hand_object_attention=dict(HAND_OBJECT_ATTENTION_CONFIG))
    critic = RecurrentPointNetModel(obs, GROUPS, "critic", 1, hidden_dims=[32, 16], obs_normalization=normalization,
                                    recurrent_hidden_size=24, hand_object_attention=dict(HAND_OBJECT_ATTENTION_CONFIG))
    return actor, critic


def _attach(table, *models):
    for model in models:
        model.hand_object_attention.set_token_table(table.points.cpu(), table.normals.cpu(), table.scales.cpu())


def _attention_inputs(count, seed=21, device="cpu"):
    table, _ = _table(device)
    rng = np.random.default_rng(seed)
    registration, keypoints, object_pose, palm_q = _random_state(table, count, rng, device, spread=0.08)
    snapshot = _snapshot(table, registration, keypoints, object_pose, palm_q, device).cpu()
    return table, snapshot


def _true_snapshot(table, snapshot, seed):
    """A snapshot of the same objects (registrations) with other keypoints and poses: the critic's simulated state."""
    rng = np.random.default_rng(seed)
    registration = decode_snapshot(snapshot)["registration"].to(torch.int32)
    _, keypoints, object_pose, palm_q = _random_state(table, len(registration), rng, "cpu", spread=0.08)
    return _snapshot(table, registration, keypoints, object_pose, palm_q, "cpu")


def test_widths_module_layout_and_initialization():
    table, snapshot = _attention_inputs(8)
    obs = _observations(8, torch.Generator().manual_seed(1), snapshot, _true_snapshot(table, snapshot, 5))
    actor, critic = _models(obs)
    _attach(table, actor, critic)
    # The policy group (172 model columns, without the age and the reference progress since 12-08); the critic's own
    # readout of the simulated state's tokens.
    assert actor.lstm.input_size == 172 + 22 + 18 + 30 + 126 == 368
    assert critic.lstm.input_size == 172 + 22 + 18 + 2 + 30 + 126 == 370
    assert actor.group_columns[GEOMETRY] == (242, 368) and actor.unnormalized_tail_dim == 22 + 18 + 30 + 126
    assert critic.attention_group == GEOMETRY_TRUE and critic.group_columns[GEOMETRY_TRUE] == (244, 370)
    assert GEOMETRY not in critic.group_columns and GEOMETRY_TRUE not in actor.group_columns
    module = actor.hand_object_attention
    assert isinstance(module, HandObjectAttention)
    assert module.keypoint_query.shape == (18, 64) and module.level_embedding.shape == (3, 8)
    assert module.project.in_features == 1152 and module.project.out_features == 126
    assert abs(float(module.keypoint_query.std()) - 0.02) < 0.005
    for linear in (module.token_in, module.token_out, module.query, module.key, module.value, module.output_projection,
                   module.project):
        assert float(linear.weight.abs().sum()) > 0 and float(linear.bias.abs().sum()) > 0
    assert not [m for m in module.modules() if isinstance(m, torch.nn.Dropout)]
    names = [name for name, _ in actor.named_parameters()]
    assert any(name.startswith("hand_object_attention.") for name in names)
    assert not [name for name in actor.state_dict() if name.startswith("hand_object_attention.points")]
    # The 126 LSTM input columns keep the default initialization.
    assert actor.lstm.weight_ih_l0[:, 242:].abs().sum(0).gt(0).all()
    with torch.no_grad():
        features = actor._fused_features(obs.select(*actor._fused_groups()))
        torch.testing.assert_close(features[:, 242:], module(snapshot), rtol=0, atol=0)
        torch.testing.assert_close(features[:, 212:242], obs[SHAPE], rtol=0, atol=0)


def test_activation_checkpoint_is_exact_and_train_eval_identical():
    table, snapshot = _attention_inputs(40)
    torch.manual_seed(3)
    module = HandObjectAttention(**{**HAND_OBJECT_ATTENTION_CONFIG, "chunk_rows": 16})
    module.set_token_table(table.points.cpu(), table.normals.cpu(), table.scales.cpu())
    grads = []
    for checkpointed in (True, False):
        module.activation_checkpoint = checkpointed
        module.zero_grad()
        out = module(snapshot)
        out.square().sum().backward()
        grads.append([p.grad.clone() for p in module.parameters()])
    assert all(torch.equal(a, b) for a, b in zip(*grads))
    module.eval()
    with torch.no_grad():
        evaluated = module(snapshot)
    module.train()
    with torch.no_grad():
        trained = module(snapshot)
    torch.testing.assert_close(evaluated, trained, rtol=0, atol=0)
    # Row chunks do not change a row's result beyond float rounding of the matrix products.
    whole = HandObjectAttention(**{**HAND_OBJECT_ATTENTION_CONFIG, "chunk_rows": 4096})
    whole.load_state_dict(module.state_dict())
    whole.set_token_table(table.points.cpu(), table.normals.cpu(), table.scales.cpu())
    with torch.no_grad():
        torch.testing.assert_close(whole(snapshot), trained, rtol=1e-5, atol=1e-5)


LANES, STEPS = 8, 16


def _alg():
    table, snapshot = _attention_inputs(LANES * (STEPS + 2), seed=31)
    generator = torch.Generator().manual_seed(4)
    snapshots = snapshot.view(STEPS + 2, LANES, SNAPSHOT_WIDTH)
    true_snapshots = _true_snapshot(table, snapshot, 37).view(STEPS + 2, LANES, SNAPSHOT_WIDTH)
    obs = _observations(LANES, generator, snapshots[0], true_snapshots[0])
    # No running normalization: the replay below compares with the rollout's stored distributions.
    actor, critic = _models(obs, normalization=False)
    _attach(table, actor, critic)
    storage = RolloutStorage("rl", LANES, STEPS, obs, [D2_ACTION_DIM], "cpu")
    alg = KestrelPPO(actor, critic, storage, num_learning_epochs=1, num_mini_batches=2,
                      learning_rate=3e-4, desired_kl=0.02)
    alg.split_teacher = SplitTeacher(actor)
    recorded = []
    with torch.inference_mode():
        current = obs
        for step in range(STEPS):
            recorded.append(current[GEOMETRY].clone())
            alg.act(current)
            current = _observations(LANES, generator, snapshots[step + 1], true_snapshots[step + 1])
            dones = torch.rand(LANES, generator=generator) < 0.15
            alg.process_env_step(current, torch.randn(LANES, generator=generator), dones, {})
        alg.compute_returns(current)
    return alg, torch.stack(recorded), table


def test_the_update_replays_the_rollout_tokens_and_logs_the_diagnostics():
    alg, recorded, table = _alg()
    actor = alg.actor
    stored = alg.storage.observations[GEOMETRY]
    assert torch.equal(stored.view(torch.int32), recorded.view(torch.int32))
    seen = []
    module = actor.hand_object_attention
    original = module.tokens

    def recording(snapshot):
        tokens = original(snapshot)
        seen.append((snapshot.detach().clone(), tokens.detach().clone()))
        return tokens

    module.tokens = recording
    try:
        losses = alg.update()
    finally:
        module.tokens = original
    # Every token the update used is the rollout snapshot's, rebuilt bit for bit (minibatch shuffling included).
    reference = {tuple(row.view(torch.int32).tolist()): None for row in recorded.reshape(-1, SNAPSHOT_WIDTH)}
    rebuilt = reconstruct_tokens(recorded.reshape(-1, SNAPSHOT_WIDTH), table.scales.cpu(), table.points.cpu(),
                                 table.normals.cpu())
    by_row = {tuple(row.view(torch.int32).tolist()): tok for row, tok in zip(recorded.reshape(-1, SNAPSHOT_WIDTH),
                                                                           rebuilt)}
    used = 0
    for snapshots, tokens in seen:
        for row, tok in zip(snapshots, tokens):
            key = tuple(row.view(torch.int32).tolist())
            assert key in reference
            assert torch.equal(tok.view(torch.int32), by_row[key].view(torch.int32))
            used += 1
    assert used >= LANES * STEPS
    names = [name for name in losses if name.startswith("hoa/")]
    assert len(names) == 18 and all(math.isfinite(losses[name]) for name in names)
    assert 0 < losses["hoa/attention_entropy_over_ln24"] <= 1.0
    assert losses["hoa/grad_norm_module"] > 0 and losses["hoa/grad_norm_lstm"] > 0
    assert abs(sum(losses[f"hoa/attention_mass_level{i}"] for i in range(3)) - 1.0) < 1e-5


def test_rollout_and_update_forwards_agree():
    alg, recorded, _ = _alg()
    actor = alg.actor
    storage = alg.storage
    padded, masks, (state, _) = storage.window(0, torch.arange(LANES))
    actor(padded, masks=masks, hidden_state=state, stochastic_output=True)
    torch.testing.assert_close(actor.output_mean, storage.distribution_params[0], rtol=1e-5, atol=1e-5)


def test_the_critic_reads_the_true_snapshot_through_its_own_module_in_the_critic_group():
    """The critic's attention reads the stored simulated snapshot, shares no parameter with the actor's, sits in the
    critic's Adam group only, and the value loss reaches it but never the actor; the actor's loss never the critic's."""
    alg, _, _ = _alg()
    actor, critic = alg.actor, alg.critic
    own, other = critic.hand_object_attention, actor.hand_object_attention
    ids = lambda params: {id(p) for p in params}  # noqa: E731
    groups = {group["name"]: ids(group["params"]) for group in alg.optimizer.param_groups}
    assert ids(own.parameters()) <= groups["critic"] and ids(other.parameters()) <= groups["actor"]
    assert not ids(own.parameters()) & (groups["actor"] | groups["std"]) and not ids(own.parameters()) & ids(
        other.parameters())
    stored = alg.storage.observations
    assert not torch.equal(stored[GEOMETRY_TRUE].view(torch.int32), stored[GEOMETRY].view(torch.int32))
    rows = stored[0]
    with torch.no_grad():
        start, end = critic.group_columns[GEOMETRY_TRUE]
        fused = critic._fused_features(rows.select(*critic._fused_groups()))
        torch.testing.assert_close(fused[:, start:end], own(rows[GEOMETRY_TRUE]), rtol=0, atol=0)
        assert not torch.allclose(fused[:, start:end], own(rows[GEOMETRY]))
    padded, masks, states = alg.storage.window(0, torch.arange(LANES))
    # The rollout stored its starting memory under inference mode: plain copies for the backward.
    actor_state, critic_state = (tuple(value.clone() for value in state) for state in states)
    alg.optimizer.zero_grad(set_to_none=True)
    critic(padded, masks=masks, hidden_state=critic_state).square().mean().backward()
    assert all(p.grad is None for p in actor.parameters())
    assert all(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in own.parameters())
    alg.optimizer.zero_grad(set_to_none=True)
    actor(padded, masks=masks, hidden_state=actor_state, stochastic_output=True)
    actor.output_mean.square().mean().backward()
    assert all(p.grad is None for p in critic.parameters())
    assert any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in other.parameters())



# -- batching and syncs ----------------------------------------------------------------------------------------------
def test_hot_paths_have_no_python_loop_or_host_read():
    from manipulation.tasks.kestrel.core.mdp.hand_object_geometry import (
        HandObjectGeometryObservation, geometry_pose_reading)
    from manipulation.tasks.kestrel.core.sensing.hand_kinematics import HandLinkKinematics

    for function in (HandObjectGeometryObservation.__call__, HandObjectGeometryObservation.launch_tokens,
                     geometry_pose_reading, HandLinkKinematics.__call__,
                     launch_snapshot, reconstruct_tokens, HandObjectAttention._attend, HandObjectAttention._pooled,
                     HandObjectAttention.tokens, HandObjectAttention.forward, HandObjectAttention._fused,
                     hk.FusedTokenAttention.forward):
        source = inspect.getsource(function)
        for forbidden in ("for ", "while ", ".item(", ".tolist(", "float(", "bool(", "print(", ".cpu("):
            assert forbidden not in source, (function.__qualname__, forbidden)
    # The eager path's only loop is over the fixed row chunks (2 at 8192 environments), the fused backward's over its
    # row chunks of CHUNK_TOKENS tokens; each chunk fully batched.
    for function, loop in ((HandObjectAttention._eager, "for chunk in chunks"),
                           (hk.FusedTokenAttention.backward, "for start in range(0, rows, chunk)")):
        source = inspect.getsource(function)
        assert source.count("for ") == 1 + (function is HandObjectAttention._eager) and loop in source
        assert not any(f in source for f in (".item(", ".tolist(", "float(", "bool(", "print(", ".cpu("))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="host synchronization is a CUDA property")
def test_snapshot_and_readout_launch_once_without_host_synchronization(monkeypatch):
    table, _ = _table("cuda:0")
    rng = np.random.default_rng(23)
    registration, keypoints, object_pose, palm_q = _random_state(table, 256, rng, "cuda:0")
    body, obj, keypoint_body, offsets = _poses(keypoints, object_pose, palm_q, "cuda:0")
    out = torch.zeros(256, SNAPSHOT_WIDTH, device="cuda:0")
    module = HandObjectAttention(**HAND_OBJECT_ATTENTION_CONFIG).cuda()
    module.set_token_table(table.points, table.normals, table.scales)
    launch_snapshot(body, obj, registration, keypoint_body, offsets, 0, table, out)
    module(out)
    torch.cuda.synchronize()
    launches = []
    original = pt.wp.launch
    monkeypatch.setattr(pt.wp, "launch", lambda *a, **k: (launches.append(a[0]), original(*a, **k)))
    torch.cuda.set_sync_debug_mode("error")
    try:
        launch_snapshot(body, obj, registration, keypoint_body, offsets, 0, table, out)
        with torch.no_grad():
            result = module(out)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert [k.key for k in launches] == [pt._snapshot.key, hk._token_stats.key, hk._attend.key]
    torch.cuda.synchronize()
    assert result.shape == (256, 126) and torch.isfinite(result).all()


@pytest.mark.parametrize("device", DEVICES)
def test_nearest_fine_token_plane_code_is_positive_outside_near_the_surface(device):
    """Keypoints 0.5-4 mm off the pilot objects' surfaces along the cloud's outward normals (either side): the
    tangent-plane code of the nearest fine token is positive outside and negative inside."""
    table, entries = _table(device)
    rng = np.random.default_rng(31)
    agree = []
    for slot in range(len(entries)):
        ids = rng.integers(0, 2048, 18 * 40)
        offset = rng.uniform(0.5e-3, 4e-3, len(ids)) * rng.choice((-1.0, 1.0), len(ids))
        points = table.points[slot].cpu().numpy().astype(np.float64) * float(table.scales[slot])
        normals = table.normals[slot].cpu().numpy().astype(np.float64)
        keypoints = points[ids] + offset[:, None] * normals[ids]
        # 18 keypoints per environment, the object and the palm at the identity.
        registration = torch.full((40,), slot, dtype=torch.int32, device=device)
        identity = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (40, 1))
        snapshot = _snapshot(table, registration, keypoints.reshape(40, 18, 3), identity, identity[:, 3:], device)
        tokens = reconstruct_tokens(snapshot, table.scales, table.points, table.normals)
        nearest = tokens[:, :, 0, 7].reshape(-1).cpu()
        agree.append((torch.sign(nearest) == torch.sign(torch.as_tensor(offset, dtype=torch.float32))).float())
    assert float(torch.cat(agree).mean()) >= 0.97


def test_distance_code_values():
    d = torch.tensor([0.0, 0.04, -0.04, 0.25, -0.25, 0.3, -1.0, 0.01], dtype=torch.float64)
    u = distance_code(d)
    gain = 1 + 0.04 / 0.25
    expected = [0.0, gain * 0.5, -gain * 0.5, 1.0, -1.0, 1.0, -1.0, gain * 0.01 / 0.05]
    torch.testing.assert_close(u, torch.tensor(expected, dtype=torch.float64))


# -- the fused CUDA path ---------------------------------------------------------------------------------------------
def _random_table_and_snapshots(rows, generator, device):
    """A random table (3 objects, unit points and normals, scales 0.5-1.5) and snapshots of random point ids, keypoints,
    palm-from-object quaternions and registrations, in the snapshot's encoding."""
    points = torch.rand(3, 2048, 3, generator=generator) * 0.2 - 0.1
    normals = torch.nn.functional.normalize(torch.randn(3, 2048, 3, generator=generator), dim=-1)
    scales = torch.rand(3, generator=generator) + 0.5
    ids = torch.randint(0, 2048, (rows, 18 * 24), generator=generator, dtype=torch.int32)
    bits = torch.empty(rows, SNAPSHOT_WIDTH, dtype=torch.int32)
    bits[:, :216] = pt.INTEGER_TAG | (ids[:, 1::2] << 11) | ids[:, 0::2]
    bits[:, 274] = pt.INTEGER_TAG | torch.randint(0, 3, (rows,), generator=generator, dtype=torch.int32)
    snapshot = bits.view(torch.float32)
    snapshot[:, 216:270] = torch.randn(rows, 54, generator=generator) * 0.1
    snapshot[:, 270:274] = torch.nn.functional.normalize(torch.randn(rows, 4, generator=generator), dim=-1)
    return [t.to(device) for t in (points, normals, scales, snapshot)]


def _fused_and_eager(module, snapshot, weights):
    results = []
    for forward in (module, lambda snapshot: module.project(module._eager(snapshot))):
        module.zero_grad(set_to_none=True)
        out = forward(snapshot)
        (out * weights).sum().backward()
        results.append((out.detach(), {name: p.grad.clone() for name, p in module.named_parameters()}))
    return results


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused kernels run on CUDA")
@pytest.mark.parametrize("tokens", ["real", "random"])
def test_fused_forward_and_every_gradient_equal_the_eager_module(tokens, monkeypatch):
    """The fused kernels (hand_object_attention_kernels.py) against the eager module on the same parameters: outputs and
    every parameter gradient to float32 rounding (normwise: max |fused - eager| / max |eager|), on the pilot objects'
    real tokens and on random tables and snapshots; row chunks of the backward with a remainder."""
    torch.backends.cuda.matmul.allow_tf32 = False
    generator = torch.Generator().manual_seed(41)
    rows = 150
    if tokens == "real":
        table, snapshot = _attention_inputs(rows, seed=43, device="cuda:0")
        points, normals, scales, snapshot = table.points, table.normals, table.scales, snapshot.cuda()
    else:
        points, normals, scales, snapshot = _random_table_and_snapshots(rows, generator, "cuda:0")
    monkeypatch.setattr(hk, "CHUNK_TOKENS", 18 * 24 * 37)
    torch.manual_seed(7)
    module = HandObjectAttention(**HAND_OBJECT_ATTENTION_CONFIG).cuda()
    module.set_token_table(points, normals, scales)
    for scale in (0.0, 0.3):   # the initialization, then larger parameters off it
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.add_(torch.randn(parameter.shape, generator=generator).cuda() * scale)
        weights = torch.randn(rows, 126, generator=generator).cuda()
        (fused, fused_grads), (eager, eager_grads) = _fused_and_eager(module, snapshot, weights)
        errors = {"output": float((fused - eager).abs().max() / eager.abs().max())}
        largest = max(float(g.abs().max()) for g in eager_grads.values())
        for name, grad in eager_grads.items():
            if name == "key.bias":   # zero up to rounding: the softmax ignores a per-(keypoint, head) offset
                assert float(fused_grads[name].abs().max()) < 1e-6 * largest
                continue
            errors[name] = float((fused_grads[name] - grad).abs().max() / grad.abs().max())
        assert max(errors.values()) < 2e-5, errors


@pytest.mark.skipif(not torch.cuda.is_available(), reason="host synchronization is a CUDA property")
def test_fused_forward_and_backward_have_no_host_synchronization():
    points, normals, scales, snapshot = _random_table_and_snapshots(64, torch.Generator().manual_seed(3), "cuda:0")
    module = HandObjectAttention(**HAND_OBJECT_ATTENTION_CONFIG).cuda()
    module.set_token_table(points, normals, scales)
    module(snapshot).sum().backward()
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with torch.no_grad():
            module(snapshot)
        module(snapshot).square().sum().backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    assert all(torch.isfinite(p.grad).all() for p in module.parameters())


def test_two_ranks_with_different_objects_read_their_own_rows():
    """Two fake ranks hold different catalog slots; every environment's tokens are its own object's (equal to a
    one-object table's), whatever the other rows of the resident table."""
    table, _ = _table("cpu")
    rng = np.random.default_rng(29)
    for slots in ((0, 2), (1, 3)):
        registration = torch.as_tensor(np.resize(slots, 10), dtype=torch.int32)
        _, keypoints, object_pose, palm_q = _random_state(table, 10, rng, "cpu")
        snapshot = _snapshot(table, registration, keypoints, object_pose, palm_q, "cpu")
        tokens = reconstruct_tokens(snapshot, table.scales, table.points, table.normals)
        for env, slot in enumerate(registration.tolist()):
            alone = SimpleNamespace(points=table.points[slot:slot + 1], normals=table.normals[slot:slot + 1],
                                    order=table.order[slot:slot + 1], lower=table.lower[slot:slot + 1],
                                    upper=table.upper[slot:slot + 1], scales=table.scales[slot:slot + 1])
            single = _snapshot(alone, torch.zeros(1, dtype=torch.int32), keypoints[env:env + 1],
                               object_pose[env:env + 1], palm_q[env:env + 1], "cpu")
            assert torch.equal(decode_snapshot(single)["ids"], decode_snapshot(snapshot[env:env + 1])["ids"])
            expected = reconstruct_tokens(single, alone.scales, alone.points, alone.normals)
            assert torch.equal(tokens[env:env + 1], expected)


def test_readout_equals_the_reference_multi_head_attention():
    """The folded evaluation (no per-token K / V) equals the textbook cross-attention with materialized keys and values:
    q = W_q LN(e_k) + b_q, k_t = W_k x_t + b_k, v_t = W_v x_t + b_v, softmax(q . k / sqrt(16)) over the 24 tokens, the
    weighted sum of the values (no residual), W_o, LayerNorm, flatten, Linear 1152 -> 126."""
    table, snapshot = _attention_inputs(24, seed=37)
    torch.manual_seed(11)
    module = HandObjectAttention(**HAND_OBJECT_ATTENTION_CONFIG)
    module.set_token_table(table.points.cpu(), table.normals.cpu(), table.scales.cpu())
    with torch.no_grad():
        tokens = module.tokens(snapshot)
        level = module.level_embedding.repeat_interleave(8, 0).expand(24, 18, -1, -1)
        x = module.token_norm(module.token_out(torch.nn.functional.elu(module.token_in(torch.cat((tokens, level), -1)))))
        q = module.query(module.query_norm(module.keypoint_query)).view(18, 4, 16)
        k = module.key(x).view(24, 18, 24, 4, 16)
        v = module.value(x).view(24, 18, 24, 4, 16)
        logits = (k * q[None, :, None]).sum(-1) / 4.0                    # (M, K, T, H)
        a = torch.softmax(logits, dim=2)
        attended = (a[..., None] * v).sum(2).reshape(24, 18, 64)
        reference = module.project(module.output_norm(module.output_projection(attended)).flatten(1))
        torch.testing.assert_close(module(snapshot), reference, rtol=1e-5, atol=1e-5)
        weights = module._attend(snapshot)[1]
        torch.testing.assert_close(weights, a.permute(0, 1, 3, 2), rtol=1e-5, atol=1e-6)

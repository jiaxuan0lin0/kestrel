"""The surface tokens (core/rl/model/surface_tokens.py and its three kernel files): the geometry against a plain loop, the
kernels against torch operations, one row's independence of the others, the frames, and the hooks."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from manipulation.robots import H22_PALM_BODY_NAME
from manipulation.tasks.kestrel.core.data_root import DATA_ROOT
from manipulation.tasks.kestrel.core.mdp.hand_object_geometry import TOKEN_TABLE_ATTRIBUTE
from manipulation.tasks.kestrel.core.mdp.target_hand_geometry import TARGET_HAND_GEOMETRY_KEY
from manipulation.tasks.kestrel.core.rl.model import surface_tokens as st
from manipulation.tasks.kestrel.core.rl.model.patch_attention_kernels import patch_records
from manipulation.tasks.kestrel.shape.keypoints import load_hand_keypoints
from manipulation.tasks.kestrel.shape.local_features import FROZEN_ENCODER_FILE
from manipulation.tasks.kestrel.shape.policy_table import SHAPE_TABLE_PATH
from tests.kestrel.core.test_hand_object_attention import DEVICES, _random_state, _snapshot, _table

FRAMES = 6
CLOUDS = DATA_ROOT / "objects/point_token_table.npz"
ENCODER = SHAPE_TABLE_PATH.with_name(FROZEN_ENCODER_FILE)
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _bits(values):
    return (0x3F800000 | values.int()).view(torch.float32)


def _patches(cloud, device):
    """Patches of random features for a point table's four objects, of which the last shares the first one's; the centres are any
    points of the cloud."""
    generator = torch.Generator().manual_seed(4)
    centres = torch.stack([torch.randperm(2048, generator=generator)[:128] for _ in range(3 * FRAMES)])
    features = 0.4 * torch.randn(3, FRAMES, 128, 256, generator=generator) + 1.0
    rotations = torch.tensor(Rotation.random(FRAMES, random_state=2).as_matrix(), dtype=torch.float32)
    table = SimpleNamespace(
        features=features.half(), centres=centres.view(3, FRAMES, 128).short(), rotations=rotations,
        object_row=torch.tensor([0, 1, 2, 0], dtype=torch.int32), size=torch.tensor([0.3, -1.0, 0.7, 0.1]),
        mean=torch.full((256,), 1.0), std=torch.full((256,), 0.4))
    return SimpleNamespace(**{name: value.to(device) for name, value in vars(table).items()})


def _module(cloud, patches, device, seed=0, width=256):
    torch.manual_seed(seed)
    module = st.SurfaceTokens(width=width).to(device)
    for attention in (module.now, module.target):
        attention.set_token_table(cloud.points, cloud.normals, cloud.scales)
    module.set_local_features(patches)
    return module


def _rows(cloud, trajectories, rows, device, seed=0):
    """Snapshots (rows, 275) with the palm's keypoints where a palm has them, targets (trajectories, 272), the rows' trajectories,
    and the true palm <- object as (rotations, translations)."""
    rng = np.random.default_rng(seed)
    _, links, offsets = load_hand_keypoints()
    palm = [k for k, link in enumerate(links) if link == H22_PALM_BODY_NAME]
    group = np.arange(rows) * trajectories // rows
    slots, target, _, _ = _random_state(cloud, trajectories, rng, device, spread=0.05)
    _, keypoints, pose, palm_q = _random_state(cloud, rows, rng, device, spread=0.05)
    turn = Rotation.from_quat(palm_q).inv() * Rotation.from_quat(pose[:, 3:])
    place = rng.normal(size=(rows, 3)) * 0.08                                             # of the object in the palm frame
    for k in palm:
        keypoints[:, k] = turn.inv().apply(offsets[k] - place)
    slot = slots[torch.as_tensor(group, device=device)]
    snapshot = _snapshot(cloud, slot, keypoints, pose, palm_q, device)
    still = np.tile([0, 0, 0, 0, 0, 0, 1.0], (trajectories, 1))
    goal = _snapshot(cloud, slots, target, still, still[:, 3:], device)
    frame = torch.as_tensor(rng.integers(0, FRAMES, trajectories), dtype=torch.int32, device=device)
    target = torch.cat((goal[:, :270], goal[:, 274:275], _bits(frame)[:, None]), 1)
    return snapshot, target, torch.as_tensor(group, device=device), (turn.as_matrix(), place)


def _records(module, snapshot, target, group):
    return patch_records(snapshot, target, group.int(), module.anchor, module.anchor_palm, module.now.points, module.now.normals,
                         module.now.scales, module.centres, module.object_row, module.size, module.rotations)


@pytest.mark.parametrize("device", DEVICES)
def test_nearest_patches_and_geometry_against_a_plain_loop(device):
    cloud, _ = _table(device)
    patches = _patches(cloud, device)
    module = _module(cloud, patches, device)
    snapshot, target, group, (turn, place) = _rows(cloud, 5, 12, device)
    patch, record, position = (value.float().cpu().double().numpy() for value in _records(module, snapshot, target, group))
    points, normals = cloud.points.cpu().double().numpy(), cloud.normals.cpu().double().numpy()
    for m in range(12):
        g = int(group[m])
        slot, frame = (int(target[g, k:k + 1].view(torch.int32)) & 0x7FFFFF for k in (270, 271))
        row = int(patches.object_row[slot])
        here = snapshot[m, 216:270].cpu().double().numpy().reshape(18, 3)
        there = target[g, 216:270].cpu().double().numpy().reshape(18, 3)
        ids = patches.centres[row, frame].long().cpu().numpy()
        centres = points[slot, ids] * float(cloud.scales[slot])
        axes = turn[m] @ patches.rotations[frame].cpu().double().numpy().T                   # palm <- the encoder's axes
        for p, x in enumerate(np.concatenate((here, there))):
            order = np.argsort(np.linalg.norm(centres - x, axis=1), kind="stable")[:8]
            assert patch[p, m].tolist() == (128 * g + order).tolist()
            np.testing.assert_allclose(position[m, p], (turn[m] @ x + place[m]) / 0.1, atol=1e-4)
            for t, near in enumerate(order):
                way = turn[m] @ (centres[near] - x) / 0.05
                normal = turn[m] @ normals[slot, ids[near]]
                expected = np.concatenate((way, [np.linalg.norm(way)], normal, [float(patches.size[slot])], axes[:, 0], axes[:, 1],
                                           [1.0, 0.0]))
                np.testing.assert_allclose(record[p, m, t], expected, atol=3e-5, rtol=2.0 ** -8)


@pytest.mark.parametrize("device", DEVICES)
def test_the_mapped_features_are_each_targets_own(device):
    cloud, _ = _table(device)
    patches = _patches(cloud, device)
    module = _module(cloud, patches, device)
    _, target, _, _ = _rows(cloud, 9, 9, device)
    out = module.patches(target)
    for g in range(9):
        slot, frame = (int(target[g, k:k + 1].view(torch.int32)) & 0x7FFFFF for k in (270, 271))
        features = (patches.features[patches.object_row[slot], frame].float() - 1.0) / 0.4
        expected = features @ module.patch_in.weight[:, :256].t()
        torch.testing.assert_close(out[g].float(), expected, rtol=0, atol=0.05)


def _output_and_gradients(module, snapshot, target, group, weight):
    module.zero_grad()
    out = module(snapshot, target, module.patches(target), group)
    (out * weight).sum().backward()
    return out.detach(), {name: p.grad.clone() for name, p in module.named_parameters()}


@cuda
@pytest.mark.parametrize("width", [256, 512])
def test_the_kernels_equal_the_torch_operations(width):
    """The tokens and every parameter's gradient to the rounding of the bf16 products; every parameter has a gradient."""
    device = "cuda:0"
    cloud, _ = _table(device)
    module = _module(cloud, _patches(cloud, device), device, width=width)
    snapshot, target, group, _ = _rows(cloud, 40, 777, device)
    weight = torch.randn(777, 36, width, device=device, generator=torch.Generator(device).manual_seed(3))
    fused, gradients = _output_and_gradients(module, snapshot, target, group, weight)
    module._fused = module._eager
    eager, reference = _output_and_gradients(module, snapshot, target, group, weight)
    assert float((fused - eager).norm() / eager.norm()) < 0.01
    for name, expected in reference.items():
        if name.endswith("key.bias"):                                 # adds one number to all of a head's logits
            assert not gradients[name].any(), name
            continue
        assert float(expected.norm()) > 1.0e-2, name
        assert float((gradients[name] - expected).norm() / expected.norm()) < 0.015, name


@cuda
def test_the_points_attention_equals_the_hand_object_attention():
    """point_attention_kernels.py computes HandObjectAttention's function, up to its bf16 products: the keypoints' outputs and every
    gradient against the fp32 kernels of the policies without surface tokens, for the hand now and for the target's."""
    device = "cuda:0"
    cloud, _ = _table(device)
    module = _module(cloud, _patches(cloud, device), device)
    snapshot, target, group, _ = _rows(cloud, 40, 777, device)
    weight = torch.randn(777, 18, 64, device=device, generator=torch.Generator(device).manual_seed(3))
    rows = torch.arange(777, dtype=torch.int32, device=device)
    goal = torch.cat((target[group, :270], snapshot[:, 270:]), 1)
    for attention, table, index, whole in ((module.now, snapshot, rows, snapshot), (module.target, target, group.int(), goal)):
        def gradients(value):
            attention.zero_grad()
            (value * weight).sum().backward()
            return value.detach(), {name: p.grad.clone() for name, p in attention.named_parameters()}

        read = module._raw(attention, snapshot, table, index) + attention.value.bias
        output, own = gradients(attention.output_norm(attention.output_projection(read)))
        expected, reference = gradients(attention._fused(whole).view(777, 18, 64))
        assert float((output - expected).norm() / expected.norm()) < 0.01
        for name, value in reference.items():
            if name != "key.bias":
                assert float((own[name] - value).norm() / value.norm()) < 0.015, name


@pytest.mark.parametrize("device", DEVICES)
def test_a_row_depends_on_no_other_row_and_not_on_gradients(device):
    """The update (rows of trajectories, with gradients) computes the tokens of the rollout (a target per row, without), bit for
    bit, whatever the rows that are computed together."""
    cloud, _ = _table(device)
    module = _module(cloud, _patches(cloud, device), device)
    rows = 1500 if device != "cpu" else 40
    snapshot, target, group, _ = _rows(cloud, 11, rows, device)
    update = module(snapshot, target, module.patches(target), group)
    assert update.requires_grad and update.shape == (rows, 36, 256) and update.dtype == torch.float32
    with torch.no_grad():
        for part in (slice(0, rows), slice(3, 4), slice(5, 38), slice(rows // 2, rows)):
            own = target[group[part]]
            assert torch.equal(module(snapshot[part], own, module.patches(own)), update[part])
        assert module(snapshot[:0], target[:0], module.patches(target[:0])).shape == (0, 36, 256)


@pytest.mark.skipif(not (CLOUDS.is_file() and ENCODER.is_file()), reason="the shape data is not on this machine")
def test_the_objects_recorded_axes_do_not_matter():
    """An object recorded in other axes, encoded again, with the same axes of the encoder on its surface: the tokens stay, to the
    rounding of the encoder's inputs. The same rows read with another frame's features change by far more."""
    from train.shape_encoder.local_features import encode_local_features, load_frozen_encoder, unit_clouds

    device = DEVICES[-1]
    with np.load(CLOUDS) as arrays:
        pick = [0, 40, 90, 150]
        points, normals = (torch.from_numpy(arrays[key][pick]).to(device, torch.float32) for key in ("points", "normals"))
    cloud = SimpleNamespace(points=points, normals=normals, scales=torch.tensor([1.0, 0.8, 1.2, 1.0], device=device),
                            names=[str(k) for k in pick])
    real, _ = _table(device)
    encoder = load_frozen_encoder(ENCODER, device)
    turns = torch.tensor(Rotation.random(FRAMES, random_state=8).as_matrix(), dtype=torch.float32, device=device)
    turn = torch.tensor(Rotation.random(random_state=9).as_matrix(), dtype=torch.float32, device=device)

    def world(points, normals, rotations):
        features, centres = encode_local_features(encoder, unit_clouds(points, device), rotations)
        return (SimpleNamespace(points=points, normals=normals, scales=cloud.scales),
                SimpleNamespace(features=features, centres=centres, rotations=rotations, size=torch.zeros(4, device=device),
                                object_row=torch.arange(4, dtype=torch.int32, device=device),
                                mean=features.float().mean((0, 1, 2)), std=features.float().std((0, 1, 2)) + 1e-3))

    snapshot, target, group, _ = _rows(real, 16, 64, device)
    recorded, turned = world(points, normals, turns @ turn), world(points @ turn.mT, normals @ turn.mT, turns)
    turned[1].mean, turned[1].std = recorded[1].mean, recorded[1].std
    other = [value.clone() for value in (snapshot, target)]
    for rows in other:
        rows[:, 216:270] = (rows[:, 216:270].view(-1, 18, 3) @ turn.mT).flatten(1)
    rotation = Rotation.from_quat(snapshot[:, 270:274].cpu().numpy()) * Rotation.from_matrix(turn.cpu().numpy()).inv()
    other[0][:, 270:274] = torch.tensor(rotation.as_quat(), dtype=torch.float32, device=device)
    with torch.no_grad():
        before, after = (_module(*data, device) for data in (recorded, turned))
        tokens = before(snapshot, target, before.patches(target), group)
        same = after(other[0], other[1], after.patches(other[1]), group)
        target[:, 271] = _bits(((target[:, 271].contiguous().view(torch.int32) & 0x7FFFFF) + 1) % FRAMES)
        frame = before(snapshot, target, before.patches(target), group)
    change, sensitivity = (float((value - tokens).square().mean().sqrt()) for value in (same, frame))
    print(f"other recorded axes: {change:.2g}, another frame's features: {sensitivity:.2g} (rms, tokens of spread 1)")
    assert change < 0.01 and sensitivity > 10 * change, (change, sensitivity)


def _train_cfg():
    return {"obs_groups": {"actor": ["policy", "hand_object_geometry", "policy_block"],
                           "critic": ["policy", "hand_object_geometry_true"]},
            "actor": {}, "critic": {}, "entity_token_width": 256}


def test_the_switch_adds_the_group_before_the_snapshot():
    plain = _train_cfg()
    cfg = copy.deepcopy(plain)
    st.apply_surface_tokens(cfg)
    assert cfg == plain
    cfg["entity_surface_tokens"] = True
    st.apply_surface_tokens(cfg)
    assert cfg["obs_groups"] == {"actor": ["policy", TARGET_HAND_GEOMETRY_KEY, "hand_object_geometry", "policy_block"],
                                 "critic": ["policy", TARGET_HAND_GEOMETRY_KEY, "hand_object_geometry_true"]}
    assert cfg["actor"] == cfg["critic"] == {"surface_tokens": st.SURFACE_TOKENS_CONFIG}
    assert st.SurfaceTokens(**cfg["actor"]["surface_tokens"]).join.out_features == 256


def test_both_networks_read_one_table_and_only_the_features_scale_is_saved():
    cloud, _ = _table("cpu")
    patches = _patches(cloud, "cpu")
    env = SimpleNamespace(**{TOKEN_TABLE_ATTRIBUTE: cloud, st.LOCAL_FEATURES_ATTRIBUTE: patches})
    algorithm = SimpleNamespace(**{role: SimpleNamespace(surface_tokens=st.SurfaceTokens()) for role in ("actor", "critic")})
    st.attach_surface_tokens(algorithm, env)
    actor, critic = algorithm.actor.surface_tokens, algorithm.critic.surface_tokens
    assert actor.features is critic.features is patches.features
    assert torch.equal(actor.now.points, cloud.points) and torch.equal(actor.target.points, cloud.points)
    saved = actor.state_dict()
    assert torch.equal(saved["feature_mean"], patches.mean) and torch.equal(saved["feature_std"], patches.std)
    assert set(saved) - {name for name, _ in actor.named_parameters()} == {"feature_mean", "feature_std"}
    assert not {id(p) for p in actor.parameters()} & {id(p) for p in critic.parameters()}

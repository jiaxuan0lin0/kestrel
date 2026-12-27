from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from isaaclab.utils.math import quat_apply

from manipulation.tasks.kestrel.core.scene.object_catalog import (
    CATALOG_ATTRIBUTE,
    ObjectCatalog,
    dataset_object_cfgs,
)
from manipulation.tasks.kestrel.core.scene.object_cloud import (
    DEX_CUBE_GEOMETRY_PATH,
    OBJECT_CLOUD_POINT_COUNT,
)
from manipulation.tasks.kestrel.core.sensing.object_clearance import (
    box_table_clearance,
    hull_table_clearance,
)
from manipulation.tasks.kestrel.core.targets.target_set import TargetSet, load, resolve
from tests.kestrel.target_fixtures import subset_with_derived
from tests.kestrel.core.test_settled_poses import _random_quaternions
from tests.kestrel.fakes import dex_cube_env

S011_TARGET_SET = resolve("h22_s011")
# The set with a near-start table (11-10: h22_s011 keeps none): Contact-stage fixtures read this one.
S011_CONTACT_TARGET_SET = resolve("h22_s011_contact")

def _two_object_target_set(tmp_path: Path) -> Path:
    """Mug and bottle of the s011 manifest with two targets each."""
    return subset_with_derived(load(S011_CONTACT_TARGET_SET), (111,112,211,212), tmp_path / "two_objects").path

def test_s011_target_set_registers_four_objects_with_four_targets_each() -> None:
    manifest = load(S011_TARGET_SET)
    default = load("dex_cube")
    assert manifest.header.kind == "target_set" and manifest.header.schema_version == 1
    assert [entry.object_key for entry in manifest.select(manifest.target_ids).objects] == ['mug', 'bottle', 'stapler', 'dex_cube']
    assert manifest.target_ids == (111, 112, 113, 114, 211, 212, 213, 214, 311, 312, 313, 314, 401, 402, 403, 404)
    assert [entry.scale for entry in manifest.select(manifest.target_ids).objects] == pytest.approx([0.11, 0.11, 0.11, 1.0])
    for entry in manifest.select(manifest.target_ids).objects:
        assert entry.usd_path.is_file() and entry.geometry_path.is_file()
    # TargetSet schema 4: the rest pose is each target's.
    for target in manifest.select(manifest.target_ids):
        assert target.top_height_m > target.rest_height_m > 0.0
        assert math.isclose(sum(v * v for v in target.rest_quaternion_xyzw), 1.0, rel_tol=1e-06)
    keys = [target.object_key for target in manifest.select(manifest.target_ids)]
    assert keys == ['mug'] * 4 + ['bottle'] * 4 + ['stapler'] * 4 + ['dex_cube'] * 4
    assert [entry.object_key for entry in manifest.select((311, 111)).objects] == ['stapler', 'mug']
    cube = manifest.object(3)
    for target in manifest.select((401, 402, 403, 404)):
        assert target.rest_quaternion_xyzw == (0.0, 0.0, 0.0, 1.0)
        assert (target.rest_height_m, target.top_height_m) == pytest.approx((0.03, 0.06))
    # The historical cube geometry (the set's asset root may be another checkout of the repository).
    assert cube.geometry_path.read_bytes() == DEX_CUBE_GEOMETRY_PATH.read_bytes()
    for new_id, old_id in zip((401, 402, 403, 404), (1, 2, 3, 4)):
        new, old = (manifest.select((new_id,))[0], default.select((old_id,))[0])
        assert new.palm_position_object_m == pytest.approx(old.palm_position_object_m)
        assert new.palm_quaternion_object_xyzw == pytest.approx(old.palm_quaternion_object_xyzw)
        assert new.hand_q_rad == pytest.approx(old.hand_q_rad)


def test_target_set_rejects_targets_of_unregistered_objects(tmp_path: Path) -> None:
    path = _two_object_target_set(tmp_path)
    target_set = load(path)
    arrays = {key:value.copy() for key,value in target_set.arrays.items()}
    arrays["object_slot"][0] = len(target_set.metadata["objects"])
    with pytest.raises(ValueError, match="unknown object slot"):
        TargetSet.create(target_set.metadata, arrays)

def _catalog(manifest_path: Path, env_object_index: list[int]) -> ObjectCatalog:
    manifest = load(manifest_path)
    specs = dataset_object_cfgs(manifest.select(manifest.target_ids).objects)
    return ObjectCatalog(specs, torch.tensor(env_object_index), device='cpu', dtype=torch.float64)

def test_lowest_point_offset_is_the_hull_support_function() -> None:
    catalog = _catalog(S011_TARGET_SET, [0, 1, 2, 3, 2, 1, 0, 3])
    manifest = load(S011_TARGET_SET)
    generator = torch.Generator().manual_seed(3)
    quaternion = torch.randn(8, 4, generator=generator, dtype=torch.float64)
    quaternion /= torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True)
    offset = catalog.lowest_point_offset(quaternion)
    for env, k in enumerate(catalog.env_object_index.tolist()):
        with np.load(manifest.select(manifest.target_ids).objects[k].geometry_path) as geometry:
            points = torch.tensor(np.asarray(geometry['hull_points_m'], dtype=np.float64))
        rotated = quat_apply(quaternion[env].expand(len(points), -1), points)
        assert offset[env].item() == pytest.approx(rotated[:, 2].min().item(), abs=1e-12)

def test_rest_pose_lowest_point_matches_the_validated_rest_height() -> None:
    manifest = load(S011_TARGET_SET)
    catalog = _catalog(S011_TARGET_SET, [0, 1, 2, 3])
    targets = list(manifest.select(manifest.target_ids))
    for target in targets:
        k = [entry.object_key for entry in manifest.select(manifest.target_ids).objects].index(target.object_key)
        rest = torch.tensor([target.rest_quaternion_xyzw], dtype=torch.float64)
        lowest = catalog.hull_z_range_of(torch.tensor([k]), rest)[0]
        assert target.rest_height_m + lowest[0].item() == pytest.approx(0.0, abs=0.002)

def test_hull_clearance_of_a_box_equals_the_box_support_function() -> None:
    half = (0.03, 0.03, 0.03)
    corners = np.array([[sx * half[0], sy * half[1], sz * half[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    catalog = ObjectCatalog.__new__(ObjectCatalog)
    catalog.env_object_index = torch.zeros(5, dtype=torch.long)
    catalog.env_ids_by_object = (torch.arange(5),)
    catalog._set_hulls((torch.tensor(corners, dtype=torch.float64),))
    pose = torch.zeros(5, 7, dtype=torch.float64)
    pose[:, 2] = torch.linspace(0.0, 0.2, 5, dtype=torch.float64)
    q = torch.randn(5, 4, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    pose[:, 3:7] = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    table = torch.zeros(5, dtype=torch.float64)
    torch.testing.assert_close(hull_table_clearance(pose, table, catalog), box_table_clearance(pose, table, half))
    pose[1, 3:7] = float('nan')
    assert hull_table_clearance(pose, table, catalog)[1].item() == -math.inf

def test_dataset_objects_contract_records_the_objects() -> None:
    from manipulation.tasks.kestrel.core.checkpoint.schema import (
        IncompatibleCheckpoint,
    )
    from manipulation.tasks.kestrel.core.checkpoint.shared_contract import (
        dataset_objects_contract,
    )
    from manipulation.tasks.kestrel.core.checkpoint.store import (
        require_equal,
    )
    cube = SimpleNamespace(object_catalog=(), target_position_input_scale_m=0.1)
    assert dataset_objects_contract(cube) is None
    manifest = load(S011_TARGET_SET)
    state = SimpleNamespace(object_catalog=dataset_object_cfgs(manifest.select(manifest.target_ids).objects), target_position_input_scale_m=0.25)
    entry = dataset_objects_contract(state)
    assert [obj['object_key'] for obj in entry['objects']] == ['mug', 'bottle', 'stapler', 'dex_cube']
    assert entry['target_position_input_scale_m'] == 0.25
    require_equal(dict(entry), entry, {}, what='dataset objects')
    for bad in ({key: value for key, value in entry.items() if key != 'objects'}, {**entry, 'unexpected_field': False}):
        with pytest.raises(IncompatibleCheckpoint, match='differs'):
            require_equal(bad, entry, {}, what='dataset objects')

def test_every_object_cloud_is_2048_distinct_points() -> None:
    for entry in load(S011_TARGET_SET).select(load(S011_TARGET_SET).target_ids).objects:
        with np.load(entry.geometry_path) as geometry:
            surface = geometry['surface_points_m']
        assert surface.shape == (OBJECT_CLOUD_POINT_COUNT, 3), entry.object_key
        assert len(np.unique(surface, axis=0)) == OBJECT_CLOUD_POINT_COUNT, entry.object_key

def _box(hx, hy, hz):
    corners = torch.tensor([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=torch.float64)
    return corners

def test_the_reset_support_function_matches_the_tracker_one():
    catalog = object.__new__(ObjectCatalog)
    catalog._set_hulls((_box(0.03, 0.03, 0.03), _box(0.01, 0.02, 0.05)))
    catalog.env_object_index = torch.tensor([0, 1, 1, 0])
    q = _random_quaternions(4, 1)
    lowest, highest = catalog.hull_z_range_of(catalog.env_object_index, q)
    assert torch.allclose(lowest, catalog.lowest_point_offset(q))
    assert torch.allclose(highest, -lowest)
    identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2, dtype=torch.float64)
    lowest, highest = catalog.hull_z_range_of(torch.tensor([1, 0]), identity)
    assert lowest.tolist() == pytest.approx([-0.05, -0.03]) and highest.tolist() == pytest.approx([0.05, 0.03])
    turned = torch.tensor([[math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]], dtype=torch.float64)
    lowest, highest = catalog.hull_z_range_of(torch.tensor([1]), turned)
    assert (lowest.item(), highest.item()) == pytest.approx((-0.02, 0.02))
    assert catalog.max_extent_m().tolist() == pytest.approx([2 * math.sqrt(3) * 0.03, 2 * math.sqrt(0.01 ** 2 + 0.02 ** 2 + 0.05 ** 2)])

from manipulation.tasks.kestrel.core.mdp.settled_wrap import SettledWrapReset
from tests.kestrel.fakes import FakeEnv, FakeActionManager, wrap_reset_env_cfg
from tests.kestrel.core.test_target_selection import _tracker

def _dataset_env(monkeypatch, tmp_path, object_index):
    cfg = wrap_reset_env_cfg(_two_object_target_set(tmp_path))
    env = FakeEnv(len(object_index))
    env.cfg = cfg
    catalog = ObjectCatalog(cfg.actions.task_state.object_catalog, torch.tensor(object_index), device='cpu')
    setattr(env, CATALOG_ATTRIBUTE, catalog)
    tracker = _tracker(len(object_index), env)
    env.action_manager = FakeActionManager(tracker)
    return env, cfg, catalog, tracker


def test_reset_refuses_targets_of_objects_the_scene_does_not_spawn(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env, cfg, _, _ = _dataset_env(monkeypatch, tmp_path, [0, 1])
    manifest = load(S011_TARGET_SET)
    only_mug = ObjectCatalog(dataset_object_cfgs(manifest.select(manifest.target_ids).objects[:1]), torch.tensor([0, 0]), device='cpu')
    setattr(env, CATALOG_ATTRIBUTE, only_mug)
    with pytest.raises(ValueError, match='does not spawn'):
        SettledWrapReset(SimpleNamespace(params=dict(cfg.events.reset_scene.params)), env)

def test_the_configuration_spawns_the_target_set_objects(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _, cfg, catalog, _ = _dataset_env(monkeypatch, tmp_path, [0, 1])
    spawn = cfg.scene.object.spawn
    # The variants of one Newton body (object_catalog.dataset_object_spawn_cfg): the physical-size USDs at scale 1
    # with their authored mass properties, one per object.
    assert [Path(p).name for p in spawn.usd_path] == [Path(s.usd_path).name for s in catalog.specs]
    assert spawn.scale is None and spawn.mass_props is None and spawn.static is False
    assert cfg.scene.object.init_state.pos == (0.0, 0.0, 0.5)
    assert cfg.actions.task_state.target_position_input_scale_m == pytest.approx(0.50)
    assert cfg.events.reset_scene.params['selected_target_ids'] == (111, 112, 211, 212)
    cube = wrap_reset_env_cfg("dex_cube", target_artifacts={})
    assert cube.actions.task_state.object_catalog == ()
    assert cube.actions.task_state.target_position_input_scale_m == pytest.approx(0.1)

def test_the_wrap_reset_installs_the_selected_object_targets(monkeypatch, tmp_path):
    env, cfg, catalog, tracker = _dataset_env(monkeypatch, tmp_path, [0, 1] * 64)
    params = dict(cfg.events.reset_scene.params)
    term = SettledWrapReset(SimpleNamespace(params=params), env)
    torch.manual_seed(17)
    term(env, None, **params)
    sampled = tracker.episode_goal_index
    objects = catalog.env_object_index
    assert set(sampled[objects == 0].tolist()) == {111, 112}
    assert set(sampled[objects == 1].tolist()) == {211, 212}
    by_id = {target.target_id: target for target in load(params['target_set_path']).select(params['selected_target_ids'])}
    torch.testing.assert_close(tracker.final_target_hand_q, torch.tensor([by_id[i].hand_q_rad for i in sampled.tolist()], dtype=torch.float32))
    torch.testing.assert_close(tracker.final_target_palm_position_object, torch.tensor([by_id[i].palm_position_object_m for i in sampled.tolist()], dtype=torch.float32))
    assert term._contact_starts is not None


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_dense_hull_support_preserves_per_object_and_concatenated_matmul(device, dtype):
    """Reset (hull_z_range_of) and live (lowest_point_offset, core/scene/hull_support.py) clearance equal the matrix
    product of each environment's own hull within float rounding: the reference is computed with TF32 off (training does
    not enable it), 1e-6 m absolute."""
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA is required for the CUDA hull support')
    original_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        close = dict(rtol=0, atol=1.0e-6)
        generator = torch.Generator().manual_seed(4921)
        hulls = tuple((torch.randn(count, 3, generator=generator, dtype=dtype) * 0.07).to(device)
                      for count in (8, 11, 21, 33))
        objects = (torch.arange(64, device=device) * 3) % len(hulls)
        quaternion = torch.randn(64, 4, generator=generator, dtype=dtype).to(device)
        catalog = ObjectCatalog.__new__(ObjectCatalog)
        catalog.env_object_index = objects
        catalog._set_hulls(hulls)
        assert isinstance(catalog.hull_points_m, torch.Tensor)
        assert catalog.hull_points_m.shape == (4, 33, 3)
        q = quaternion / torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True).clamp_min(1.0e-12)
        x, y, z, w = q.unbind(-1)
        rz = torch.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1)
        reset_min, reset_max = torch.full_like(x, math.inf), torch.full_like(x, -math.inf)
        for slot, hull in enumerate(hulls):
            offsets = rz @ hull.to(rz.dtype).T
            reset_min = torch.where(objects == slot, offsets.amin(-1), reset_min)
            reset_max = torch.where(objects == slot, offsets.amax(-1), reset_max)
        actual_min, actual_max = catalog.hull_z_range_of(objects, quaternion)
        torch.testing.assert_close(actual_min, reset_min, **close)
        torch.testing.assert_close(actual_max, reset_max, **close)
        points = torch.cat(hulls)
        owner = torch.cat([torch.full((len(hull),), slot, device=device, dtype=torch.long)
                           for slot, hull in enumerate(hulls)])
        excluded = owner[None, :] != objects[:, None]
        live_min = (rz @ points.T).masked_fill(excluded, math.inf).amin(-1)
        torch.testing.assert_close(catalog.lowest_point_offset(quaternion), live_min, **close)
        # Reset accepts a subset, including unmatched slots; padding is never a vertex.
        subset = torch.tensor([3, 1, -1, 4], device=device)
        lo, hi = catalog.hull_z_range_of(subset, quaternion[:4])
        assert torch.isposinf(lo[2:]).all() and torch.isneginf(hi[2:]).all()
        torch.testing.assert_close(lo[:2], torch.stack([(rz[:4] @ hulls[int(slot)].T).amin(-1)[row]
                                                        for row, slot in enumerate((3, 1))]), **close)
        # Replacing hull tables cannot reuse a cached concatenation from an earlier table.
        replacement = tuple(hull * 2 for hull in hulls)
        catalog._set_hulls(replacement)
        expected = (rz @ torch.cat(replacement).T).masked_fill(excluded, math.inf).amin(-1)
        torch.testing.assert_close(catalog.lowest_point_offset(quaternion), expected, **close)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = original_tf32

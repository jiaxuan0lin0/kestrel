import numpy as np
import pytest
import torch

from train.shape_encoder.dataset import (
    ShapeDatasetCfg,
    ShapeSource,
    assemble_shape_arrays,
    build_shape_arrays,
    load_shape_dataset,
    read_shape_parts,
    read_source_pack,
    read_source_packs,
    shard_range,
    write_shape_dataset,
    write_shape_part,
    write_source_pack,
)
from train.shape_encoder.geometry import farthest_point_sample, sample_surface
from train.shape_encoder.sdf import signed_distance


def _box(extents):
    half = np.asarray(extents, dtype=float) / 2.0
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], dtype=np.int32)
    return corners, faces


def _source(name, extents, scales):
    vertices, faces = _box(extents)
    pool = torch.as_tensor(sample_surface(vertices, faces, 8192, np.random.default_rng(3)), dtype=torch.float32)
    cloud = pool[farthest_point_sample(pool[None], 2048, torch.tensor([0]))[0]].numpy()
    return ShapeSource(name, cloud, vertices, faces, scales)


CFG = ShapeDatasetCfg(resamples=2, resample_pool=4096, near_queries=512, uniform_queries=256, batch_objects=1,
                      force_train=("flat",))
SOURCES = [_source("flat", (0.4, 0.2, 0.05), (0.05, 0.11)), _source("tall", (0.1, 0.1, 0.3), (0.2,)),
           _source("cube", (0.06, 0.06, 0.06), (1.0,))]


def test_signed_distance_sign_and_magnitude_on_a_box():
    vertices, faces = _box((1.0, 1.0, 1.0))
    points = np.array([[0, 0, 0], [0.4, 0, 0], [1.0, 0, 0], [0, 0, 2.0]])
    np.testing.assert_allclose(signed_distance(vertices, faces, points, device="cpu"), [-0.5, -0.1, 0.5, 1.5],
                               atol=1e-6)


@pytest.fixture(scope="module")
def built():
    return assemble_shape_arrays([build_shape_arrays(SOURCES, CFG, device="cpu")], CFG)


def test_arrays_are_unit_radius_and_labelled_on_the_normalized_mesh(built):
    arrays = built
    assert arrays["canonical"].shape == (3, 2048, 3) and arrays["resampled"].shape == (3, 2, 2048, 3)
    np.testing.assert_allclose(np.linalg.norm(arrays["canonical"], axis=-1).max(axis=1), 1.0, atol=1e-6)
    for i, source in enumerate(SOURCES):
        radius = np.linalg.norm(source.cloud, axis=1).max()
        assert np.isclose(arrays["radius_unit"][i], radius)
        np.testing.assert_allclose(arrays["extents_unit"][i], source.cloud.max(0) - source.cloud.min(0))
        # Resamples lie on the same normalized surface as the recorded cloud.
        surface = signed_distance(source.vertices / radius, source.faces,
                                  arrays["resampled"][i].reshape(-1, 3).astype(np.float32), device="cpu")
        assert np.abs(surface).max() < 2e-3
        # Stored labels are the signed distances at the stored (rounded) query positions.
        labels = signed_distance(source.vertices / radius, source.faces, arrays["query"][i].astype(np.float32),
                                 device="cpu")
        np.testing.assert_allclose(arrays["sdf"][i], labels, atol=1e-6)
    np.testing.assert_allclose(arrays["scales"][0], [0.05, 0.11])
    assert np.isnan(arrays["scales"][1, 1]) and arrays["scales"][1, 0] == 0.2
    assert arrays["split"][0] == 0 and int(arrays["near_queries"]) == CFG.near_queries
    inside = arrays["sdf"][:, CFG.near_queries:] < 0
    assert inside.any() and (~inside).any()


def test_building_is_deterministic(built):
    again = assemble_shape_arrays([build_shape_arrays(SOURCES, CFG, device="cpu")], CFG)
    for key, value in built.items():
        np.testing.assert_array_equal(again[key], value, err_msg=key)


def test_sharded_build_equals_the_single_build(built, tmp_path):
    shards = 2
    for index in range(shards):
        rows = shard_range(len(SOURCES), shards, index)
        part = build_shape_arrays([SOURCES[i] for i in rows], CFG, device="cpu")
        write_shape_part(tmp_path / f"part_{index:03d}_of_{shards:03d}.npz", part, CFG, shards=shards, index=index,
                         sources_sha256="x")
    parts, meta = read_shape_parts(tmp_path, shards)
    assert meta["sources_sha256"] == "x"
    merged = assemble_shape_arrays(parts, CFG)
    for key, value in built.items():
        np.testing.assert_array_equal(merged[key], value, err_msg=key)


def test_shard_ranges_cover_every_object_once():
    covered = [i for k in range(7) for i in shard_range(100, 7, k)]
    assert covered == list(range(100))


def test_source_pack_round_trips(tmp_path):
    write_source_pack(tmp_path / "sources.npz", SOURCES, {"origin": "test"})
    sources, provenance = read_source_pack(tmp_path / "sources.npz")
    assert provenance == {"origin": "test"}
    for read, original in zip(sources, SOURCES, strict=True):
        assert read.name == original.name and read.scales == original.scales
        np.testing.assert_array_equal(read.cloud, original.cloud)
        np.testing.assert_array_equal(read.vertices, original.vertices)
        np.testing.assert_array_equal(read.faces, original.faces)
    with pytest.raises(FileExistsError):
        write_source_pack(tmp_path / "sources.npz", SOURCES, {})


def test_written_dataset_round_trips(built, tmp_path):
    manifest = write_shape_dataset(tmp_path / "shapes", built, CFG, {"test": True})
    loaded, read_manifest = load_shape_dataset(tmp_path / "shapes")
    assert read_manifest == manifest and manifest["objects"] == 3
    for key, value in built.items():
        np.testing.assert_array_equal(loaded[key], value, err_msg=key)
    with pytest.raises(FileExistsError):
        write_shape_dataset(tmp_path / "shapes", built, CFG, {})


def test_packs_join_in_order_and_their_splits_win_over_the_name_hash(tmp_path):
    from dataclasses import replace
    write_source_pack(tmp_path / "plain.npz", SOURCES[:1], {"pack": 1})
    named = [replace(SOURCES[1], split="extra_val"), replace(SOURCES[2], split="val")]
    write_source_pack(tmp_path / "named.npz", named, {"pack": 2})
    sources, provenance = read_source_packs([tmp_path / "plain.npz", tmp_path / "named.npz"])
    assert [s.name for s in sources] == ["flat", "tall", "cube"]
    assert [s.split for s in sources] == [None, "extra_val", "val"]
    assert provenance == {"plain.npz": {"pack": 1}, "named.npz": {"pack": 2}}
    parts = [build_shape_arrays(sources[:2], CFG, device="cpu"), build_shape_arrays(sources[2:], CFG, device="cpu")]
    assert assemble_shape_arrays(parts, CFG)["split"].tolist() == [0, 3, 1]  # flat: train by the configuration
    with pytest.raises(ValueError, match="names its split"):
        write_source_pack(tmp_path / "mixed.npz", sources, {})

import numpy as np
import pytest
import torch

from train.shape_encoder.geometry import (
    assign_splits,
    farthest_point_sample,
    normalize_shape,
    sample_surface,
    unit_radius,
)


def test_same_shape_at_any_scale_normalizes_to_the_same_cloud():
    rng = np.random.default_rng(0)
    unit = rng.uniform(-1.0, 1.0, size=(64, 3))
    clouds = [unit * s for s in (0.05, 0.11, 0.2)]
    normalized = [normalize_shape(c, unit_radius(c)) for c in clouds]
    for other in normalized[1:]:
        np.testing.assert_allclose(other, normalized[0], rtol=0, atol=1e-12)
    assert np.isclose(np.linalg.norm(normalized[0], axis=1).max(), 1.0)


def test_normalization_keeps_the_object_frame_origin():
    cloud = np.array([[0.0, 0.0, 0.3], [0.0, 0.0, -0.1], [0.2, 0.0, 0.0]])
    normalized = normalize_shape(cloud, unit_radius(cloud))
    np.testing.assert_allclose(normalized, cloud / 0.3)


def test_splits_are_deterministic_and_respect_forced_training_objects():
    names = [f"object_{i}" for i in range(2000)]
    first = assign_splits(names, seed=42, force_train=["object_7"])
    np.testing.assert_array_equal(first, assign_splits(names, seed=42, force_train=["object_7"]))
    assert first[7] == 0
    shares = np.bincount(first, minlength=3) / len(names)
    np.testing.assert_allclose(shares, [0.8, 0.1, 0.1], atol=0.03)
    # Adding objects never moves existing ones.
    np.testing.assert_array_equal(assign_splits(names + ["extra"], seed=42, force_train=["object_7"])[:-1], first)
    with pytest.raises(ValueError):
        assign_splits(names, seed=42, force_train=["missing"])


def test_surface_samples_lie_on_the_mesh_with_area_weights():
    # Two unit squares in z = 0 and z = 1; the second is four times larger.
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                         [0, 0, 1], [2, 0, 1], [2, 2, 1], [0, 2, 1]], dtype=float)
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    points = sample_surface(vertices, faces, 20000, np.random.default_rng(1))
    top = np.isclose(points[:, 2], 1.0, rtol=0, atol=1e-12)
    bottom = np.isclose(points[:, 2], 0.0, rtol=0, atol=1e-12)
    assert (top | bottom).all()
    assert abs(top.mean() - 0.8) < 0.02
    assert (points[:, :2] >= -1e-12).all() and (points[bottom, :2] <= 1 + 1e-12).all()


def test_farthest_point_sample_starts_at_the_given_index_and_spreads():
    points = torch.tensor([[[0.0, 0, 0], [0.1, 0, 0], [1.0, 0, 0], [0.5, 0, 0], [0.9, 0, 0]]])
    index = farthest_point_sample(points, 3, torch.tensor([0]))
    assert index.tolist() == [[0, 2, 3]]

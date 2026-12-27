"""The Rust functions of native/ against plain numpy computations."""
import kestrel_native
import numpy as np


def _box():
    """A box of 2 x 1 x 0.5 cm round the origin: vertices and outward faces."""
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float32)
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6],
                      [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.int32)
    return corners * np.array([0.01, 0.005, 0.0025], np.float32), faces


def test_the_signed_grid_of_a_box_in_either_memory_layout():
    vertices, faces = _box()
    low, shape, spacing = [-0.03, -0.02, -0.02], [41, 28, 27], 0.0015
    points = np.stack(np.meshgrid(*[low[k] + spacing * np.arange(shape[k]) for k in range(3)], indexing="ij"), -1)
    outside = np.abs(points) - vertices.max(0)
    expected = np.linalg.norm(np.maximum(outside, 0), axis=-1) + np.minimum(outside.max(-1), 0)
    for order in "CF":
        grid = kestrel_native.signed_grid(np.array(vertices, order=order), np.array(faces, order=order), low, shape,
                                           spacing, 0.5)
        assert np.abs(grid.reshape(shape) - expected).max() < 1e-7, order


def test_closest_points_and_nearest_cells_in_either_memory_layout():
    generator = np.random.default_rng(0)
    triangles = generator.normal(size=(50, 3, 3))
    point = [0.3, -2.0, 1.0]
    distance, closest = kestrel_native.closest_points(point, triangles)
    assert np.allclose(np.linalg.norm(closest - point, axis=1), distance, atol=1e-12)
    weights = generator.dirichlet((1, 1, 1), 4000)
    sampled = np.linalg.norm(np.einsum("sk,tkc->stc", weights, triangles) - point, axis=-1).min(0)
    assert (distance <= sampled + 1e-12).all() and (sampled - distance).max() < 0.1
    for mine, theirs in zip(kestrel_native.closest_points(point, np.asfortranarray(triangles)), (distance, closest)):
        assert np.array_equal(mine, theirs)
    values = generator.random((6, 7, 8)).astype(np.float32)
    free = np.argwhere(values >= 0.9)
    cells = np.argwhere(np.ones_like(values))
    nearest = kestrel_native.nearest_free(np.asfortranarray(values), 0.9)
    assert (values[tuple(nearest.T)] >= 0.9).all()
    squared = ((cells[:, None] - free[None]) ** 2).sum(-1).min(1)
    assert np.array_equal(((nearest - cells) ** 2).sum(1), squared)


def test_the_rungs_of_a_group_are_the_ones_most_of_its_starts_share():
    """Group 0: both starts pass at rung 2 of cell 0 and at rung 0 of cell 1. Group 1 has no start. Group 2: its starts
    pass in one cell each, so the group gives up cell 0, the first of two equal ones, and keeps its second start."""
    usable = np.zeros((4, 2, 3), bool)
    usable[0, 0, [0, 2]] = usable[1, 0, [1, 2]] = usable[:2, 1, 0] = True
    usable[2, 0, 0] = usable[3, 1, 2] = True
    rungs, kept = kestrel_native.group_rungs(np.array([0, 0, 2, 2]), 3, usable, 255)
    assert rungs.tolist() == [[2, 0], [255, 255], [255, 2]] and kept.tolist() == [True, True, False, True]

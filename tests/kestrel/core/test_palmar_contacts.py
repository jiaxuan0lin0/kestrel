from __future__ import annotations

import importlib

import numpy as np
import pytest
import torch
from trimesh.triangles import closest_point

runtime = importlib.import_module('manipulation.tasks.kestrel.core.sensing.palmar_contacts')


@pytest.fixture(scope='module')
def classifier():
    return runtime.PalmarSurfaceClassifier('cpu')

def _interior_sample(classifier, mesh, label=runtime.PALMAR):
    start, count = classifier.geometry.mesh_ranges[mesh]
    faces = np.arange(start, start + count)
    faces = faces[classifier.geometry.labels[faces] == label]
    triangles = classifier.geometry.triangles[faces]
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    for index in np.argsort(-area):
        face = faces[index]
        point = classifier.geometry.triangles[face].mean(axis=0)
        normal = classifier.geometry.normals[face]
        actual, _, _ = classifier.classify_local(mesh, torch.tensor(point[None]), torch.tensor(normal[None]))
        expected = runtime.PALMAR if label in (runtime.PALMAR, runtime.SIDE) else label
        if actual.item() == expected:
            return (torch.tensor(point), torch.tensor(normal))
    raise AssertionError(f'No interior point with label {label} on {mesh}')

def test_all_approved_meshes_match_independent_brute_force_projection(classifier):
    rng = np.random.default_rng(20260916)
    for mesh, (start, count) in classifier.geometry.mesh_ranges.items():
        triangles = classifier.geometry.triangles[start:start + count].astype(np.float64)
        planes = classifier.geometry.normals[start:start + count].astype(np.float64)
        authored = classifier.geometry.labels[start:start + count].copy()
        authored[authored == runtime.SIDE] = runtime.PALMAR
        points = rng.uniform(triangles.min(axis=(0, 1)) - 0.003, triangles.max(axis=(0, 1)) + 0.003, size=(80, 3))
        normals = rng.normal(size=points.shape)
        points = points.astype(np.float32).astype(np.float64)
        normals = normals.astype(np.float32).astype(np.float64)
        labels, distance, agreement = classifier.classify_local(mesh, torch.tensor(points), torch.tensor(normals))
        for i, point in enumerate(points):
            closest = closest_point(triangles, np.broadcast_to(point, (count, 3)))
            distances = np.linalg.norm(closest - point, axis=1)
            face = np.argmin(distances)
            tied_labels = set(authored[distances <= distances[face] + classifier.boundary_tolerance_m])
            near = distances <= distances[face] + classifier.boundary_tolerance_m
            possible_dots = planes[near] @ (normals[i] / np.linalg.norm(normals[i]))
            expected = int(authored[face]) if len(tied_labels) == 1 and (possible_dots > 0).any() else runtime.UNKNOWN
            assert labels[i].item() == expected, (mesh, i, labels[i], expected)
            assert distance[i].item() == pytest.approx(distances[face], abs=8e-08)
            assert np.min(np.abs(possible_dots - agreement[i].item())) < 3e-06

def test_one_launch_over_several_meshes_matches_the_per_mesh_classification(classifier):
    """classify_points (one launch, per-point face ranges; the force-closure reader) labels every point as classify_local
    does on its own mesh; a zero face count reads UNKNOWN."""
    rng = np.random.default_rng(20261014)
    points, normals, starts, counts, expected = ([], [], [], [], [])
    for mesh, (start, count) in classifier.geometry.mesh_ranges.items():
        triangles = classifier.geometry.triangles[start:start + count]
        local = rng.uniform(triangles.min(axis=(0, 1)) - 0.003, triangles.max(axis=(0, 1)) + 0.003, size=(20, 3))
        outward = rng.normal(size=local.shape)
        labels, _, _ = classifier.classify_local(mesh, torch.tensor(local), torch.tensor(outward))
        (points.append(local), normals.append(outward), expected.append(labels))
        starts += [start] * len(local)
        counts += [count] * len(local)
    (points.append(np.zeros((3, 3))), normals.append(np.ones((3, 3))), expected.append(torch.full((3,), runtime.UNKNOWN, dtype=torch.int32)))
    starts += [0] * 3
    counts += [0] * 3
    order = rng.permutation(len(starts))
    labels = classifier.classify_points(torch.tensor(np.concatenate(points)[order]), torch.tensor(np.concatenate(normals)[order]), torch.tensor(starts)[order], torch.tensor(counts)[order])
    assert torch.equal(labels, torch.cat(expected)[order])

def test_palmar_dorsal_and_normal_reversal_on_every_mesh(classifier):
    for mesh in classifier.geometry.mesh_ranges:
        for label in (runtime.PALMAR, runtime.SIDE, runtime.DORSAL):
            p, n = _interior_sample(classifier, mesh, label)
            actual, _, _ = classifier.classify_local(mesh, torch.stack((p, p)), torch.stack((n, -n)))
            expected = runtime.PALMAR if label == runtime.SIDE else label
            assert actual.tolist() == [expected, runtime.UNKNOWN]

def test_exact_boundary_and_nonfinite_points_are_excluded(classifier):
    mesh = 'right_thumb_pad'
    start, count = classifier.geometry.mesh_ranges[mesh]
    triangles = classifier.geometry.triangles[start:start + count]
    labels = classifier.geometry.labels[start:start + count].copy()
    labels[labels == runtime.SIDE] = runtime.PALMAR
    edges = {}
    for face, triangle in enumerate(triangles):
        for i, j in ((0, 1), (1, 2), (2, 0)):
            key = tuple(sorted((tuple(triangle[i]), tuple(triangle[j]))))
            edges.setdefault(key, []).append(face)
    boundary = next(((edge, faces) for edge, faces in edges.items() if len(faces) == 2 and len({labels[f] for f in faces}) == 2))
    point = torch.tensor(np.mean(boundary[0], axis=0), dtype=torch.float32)
    normal = torch.tensor(classifier.geometry.normals[start + boundary[1][0]])
    actual, _, _ = classifier.classify_local(mesh, torch.stack((point, point * float('nan'), point)), torch.stack((normal, normal, torch.zeros(3))))
    assert actual.tolist() == [runtime.UNKNOWN] * 3

@pytest.mark.parametrize('pair,expected', [((runtime.PALMAR, runtime.SIDE), runtime.PALMAR), ((runtime.SIDE, runtime.DORSAL), runtime.UNKNOWN)])
def test_inner_side_seams_are_continuous_but_side_dorsal_seams_are_excluded(classifier, pair, expected):
    checked = 0
    for mesh, (start, count) in classifier.geometry.mesh_ranges.items():
        triangles = classifier.geometry.triangles[start:start + count]
        labels = classifier.geometry.labels[start:start + count]
        edges = {}
        for face, triangle in enumerate(triangles):
            for i, j in ((0, 1), (1, 2), (2, 0)):
                edge = tuple(sorted((tuple(triangle[i]), tuple(triangle[j]))))
                edges.setdefault(edge, []).append(face)
        candidates = [(edge, faces) for edge, faces in edges.items() if len(faces) == 2 and {labels[f] for f in faces} == set(pair)]
        assert candidates, (mesh, pair)
        edge, faces = max(candidates, key=lambda item: np.linalg.norm(np.subtract(*item[0])))
        midpoint = torch.tensor(np.mean(edge, axis=0), dtype=torch.float32)
        normals = torch.tensor(classifier.geometry.normals[[start + f for f in faces]])
        actual, _, _ = classifier.classify_local(mesh, midpoint.expand(2, -1), normals)
        assert actual.tolist() == [expected, expected], (mesh, pair, actual)
        checked += 1
    assert checked == len(classifier.geometry.mesh_ranges)   # every reviewed mesh (schema 2: one pad mesh per finger)

def test_reviewed_pad_seam_faces_all_provide_support(classifier):
    # The reviewed seam faces in the schema 3 hulls' polygon ids (2333d4b renumbered the polygons; matched by centroid
    # and normal: index within 1 um, thumb within its 0.2-0.5 mm rigid offset).
    reviewed = {'right_index_pad': {2, 5, 6, 26, 31}, 'right_thumb_pad': {4, 5, 6, 7, 12, 22, 24}}
    import json
    payload = json.loads(runtime.ANNOTATION_PATH.read_text())
    assert runtime.UNKNOWN not in classifier.geometry.labels
    for mesh, polygons in reviewed.items():
        start, _ = classifier.geometry.mesh_ranges[mesh]
        selected = [start + i for i, polygon in enumerate(payload['meshes'][mesh]['face_polygon_ids']) if polygon in polygons]
        points = torch.tensor(classifier.geometry.triangles[selected].mean(axis=1))
        normals = torch.tensor(classifier.geometry.normals[selected])
        actual, _, _ = classifier.classify_local(mesh, points, normals)
        assert actual.tolist() == [runtime.PALMAR] * len(selected)

def test_same_label_thumb_vertex_accepts_the_compatible_incident_plane(classifier):
    mesh = 'DP_HB1_TH.STL'
    point = torch.tensor([0.0323918685, -0.0063001257, -0.0001237076])
    normal = torch.tensor([0.5579944, 0.8101534, 0.1797053])
    jitter = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [-1.0, -1.0, -1.0], [1.0, -1.0, 1.0], [-1.0, 1.0, -1.0]]) * 5e-08
    points = point[None] + jitter
    actual, _, agreements = classifier.classify_local(mesh, points, normal[None].expand_as(points))
    assert actual.tolist() == [runtime.PALMAR] * len(points)
    assert (agreements > 0).all()
    start, count = classifier.geometry.mesh_ranges[mesh]
    triangles = classifier.geometry.triangles[start:start + count].astype(np.float64)
    projected = closest_point(triangles, np.broadcast_to(point.numpy(), (count, 3)))
    distance = np.linalg.norm(projected - point.numpy(), axis=1)
    near = distance <= distance.min() + classifier.boundary_tolerance_m
    assert set(classifier.geometry.labels[start:start + count][near]) == {runtime.PALMAR}
    dots = classifier.geometry.normals[start:start + count][near] @ normal.numpy()
    assert dots.min() < 0 < dots.max()

def test_annotation_or_source_mesh_change_requires_review(tmp_path):
    copied = tmp_path / 'edited.json'
    copied.write_text(runtime.ANNOTATION_PATH.read_text() + ' ')
    with pytest.raises(ValueError, match='annotation changed'):
        runtime.load_annotation_geometry(str(copied))


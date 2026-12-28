"""The frozen encoder's patches (train/shape_encoder/local_features.py, manipulation/tasks/kestrel/shape/local_features.py) with
the published encoder: they come from the encoding that made the shape table, and lie where the policy looks for them."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist

from manipulation.tasks.kestrel.core.data_root import DATA_ROOT, REPOSITORY
from manipulation.tasks.kestrel.shape.local_features import FROZEN_ENCODER_FILE, LocalFeatureTable
from manipulation.tasks.kestrel.shape.policy_table import SHAPE_TABLE_PATH, PolicyShapeTable, load_table
from train.shape_encoder.local_features import PATCHES, encode_frames, load_frozen_encoder, unit_clouds

CLOUDS = DATA_ROOT / "objects/point_token_table.npz"
ENCODER = SHAPE_TABLE_PATH.with_name(FROZEN_ENCODER_FILE)
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
# The sampling passes over points of this one near its centroid: its patches are not at the cloud's first points.
SKIPPING = "oak_toothbrush_maya6"

pytestmark = pytest.mark.skipif(not (CLOUDS.is_file() and ENCODER.is_file()), reason="the shape data is not on this machine")


def _objects():
    names = load_table(SHAPE_TABLE_PATH)["names"]
    return [names[0], SKIPPING, names[60], names[-1]]


def _clouds(names):
    with np.load(CLOUDS) as table:
        row = {str(name): k for k, name in enumerate(table["names"])}
        return torch.from_numpy(table["points"][[row[name] for name in names]])


def test_the_code_on_the_way_is_the_shape_tables_and_the_centres_are_points_of_the_cloud():
    names, frames = _objects(), torch.tensor([0, 1, 17, 500, 1023])
    encoder, table = load_frozen_encoder(ENCODER, DEVICE), load_table(SHAPE_TABLE_PATH)
    whitening = torch.load(ENCODER, map_location=DEVICE, weights_only=False)["whitening"]
    clouds = unit_clouds(_clouds(names), DEVICE)
    for name, cloud in zip(names, clouds):
        rotations = table["rotations"][frames].to(DEVICE, torch.float32)
        latent, features, centres = encode_frames(encoder, cloud.expand(len(frames), -1, -1), rotations)
        code = (latent - whitening["mean"].float()) @ whitening["projection"].float()
        stored = table["feature"][list(table["names"]).index(name)][frames].float()
        torch.testing.assert_close(code.cpu(), stored, rtol=0, atol=2e-5)
        # The encoder's own centres, against the points the table names.
        own = encoder.encode(cloud.expand(len(frames), -1, -1) @ rotations.mT)[1]
        torch.testing.assert_close(cloud[centres] @ rotations.mT, own, rtol=0, atol=1e-6)
        assert features.shape == (len(frames), PATCHES, 256)
        first = bool((centres == torch.arange(PATCHES, device=DEVICE)).all())
        assert first == (name != SKIPPING)


def test_the_table_of_a_scene():
    """Objects that differ in their scale share their patches; the features are those of encode_frames, and standardized with the
    library's constants they have a spread of about one."""
    a, b = _objects()[:2]
    shape = PolicyShapeTable(SHAPE_TABLE_PATH, [a, b, a], [1.0, 1.1, 0.8], DEVICE)
    kept = torch.arange(0, 1024, 128)
    shape.rotations = shape.rotations[kept]
    table = LocalFeatureTable(shape, CLOUDS, DEVICE, range(3))
    assert table.features.shape == (2, len(kept), PATCHES, 256) and table.features.dtype == torch.half
    assert table.centres.shape == (2, len(kept), PATCHES) and table.centres.dtype == torch.int16
    assert table.object_row.tolist() == [0, 1, 0]
    radius = table.size * shape.size_std + shape.size_mean
    torch.testing.assert_close(radius[2], 0.8 * radius[0])
    encoder, cloud = load_frozen_encoder(ENCODER, DEVICE), unit_clouds(_clouds([b]), DEVICE)
    _, features, centres = encode_frames(encoder, cloud.expand(len(kept), -1, -1), shape.rotations)
    torch.testing.assert_close(table.features[1].float(), features, rtol=2e-3, atol=2e-3)
    assert torch.equal(table.centres[1].long(), centres)
    assert float(table.std.min()) > 0.05
    spread = ((table.features.float() - table.mean) / table.std).std()
    assert 0.6 < float(spread) < 1.4


def test_a_rank_encodes_its_own_objects_and_standardizes_them_like_the_others(tmp_path):
    a, b, c = names = _objects()[:3]
    clouds = tmp_path / "clouds.npz"
    np.savez(clouds, names=np.array(names), points=_clouds(names).numpy())
    shape = PolicyShapeTable(SHAPE_TABLE_PATH, [a, b, c, b], [1.0, 1.0, 0.9, 1.2], DEVICE)
    shape.rotations = shape.rotations[:2]
    whole, own = (LocalFeatureTable(shape, clouds, DEVICE, slots) for slots in (range(4), (1, 3)))
    assert own.features.shape[0] == 1 and own.object_row.tolist() == [-1, 0, -1, 0]
    for slot in (1, 3):
        assert torch.equal(own.features[own.object_row[slot]], whole.features[whole.object_row[slot]])
        assert torch.equal(own.centres[own.object_row[slot]], whole.centres[whole.object_row[slot]])
    assert torch.equal(own.mean, whole.mean) and torch.equal(own.std, whole.std) and torch.equal(own.size, whole.size)


def _rank_table(rank, world, store, clouds, names, out):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
    shape = PolicyShapeTable(SHAPE_TABLE_PATH, names, [1.0] * len(names), "cpu")
    shape.rotations = shape.rotations[:2]
    table = LocalFeatureTable(shape, clouds, "cpu", range(len(names)), shared=True)
    torch.save((table.features, table.centres, table.object_row), f"{out}/{rank}.pt")
    dist.destroy_process_group()


@pytest.mark.parametrize("world", (2, 4))
def test_ranks_with_the_same_objects_share_the_encoding(tmp_path, world):
    """Three objects, one of them in two sizes, on fewer and on more ranks than objects."""
    names = _objects()[:3]
    clouds = tmp_path / "clouds.npz"
    np.savez(clouds, names=np.array(names), points=_clouds(names).numpy())
    names = [names[0], names[1], names[0], names[2]]
    torch.multiprocessing.spawn(_rank_table, (world, tmp_path / "store", str(clouds), names, str(tmp_path)), nprocs=world)
    shape = PolicyShapeTable(SHAPE_TABLE_PATH, names, [1.0] * 4, "cpu")
    shape.rotations = shape.rotations[:2]
    alone = LocalFeatureTable(shape, clouds, "cpu", range(4))
    for rank in range(world):
        features, centres, row = torch.load(tmp_path / f"{rank}.pt")
        assert torch.equal(centres, alone.centres) and row.tolist() == alone.object_row.tolist() == [0, 1, 0, 2]
        torch.testing.assert_close(features, alone.features, rtol=0, atol=2e-3)


def test_the_encoder_is_found_in_the_training_process():
    """``python train/train.py`` puts train/ first on the path, where the name ``train`` is train.py."""
    code = ("import importlib.util, sys; assert importlib.util.find_spec('train').origin.endswith('train.py'); "
            "from manipulation.tasks.kestrel.shape.local_features import _encoder_module; print(_encoder_module().PATCHES)")
    path = os.pathsep.join((str(REPOSITORY / "train"), str(REPOSITORY)))
    environment = {**os.environ, "PYTHONPATH": path, "CUDA_VISIBLE_DEVICES": ""}
    done = subprocess.run([sys.executable, "-c", code], env=environment, cwd=Path("/"), capture_output=True, text=True, check=False)
    assert done.returncode == 0 and done.stdout.split()[-1] == str(PATCHES), done.stderr

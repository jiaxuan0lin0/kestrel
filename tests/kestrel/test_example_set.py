"""The example target set: complete in its folder, and row for row the published set's values."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from manipulation.tasks.kestrel.core.artifacts import ArtifactHeader
from manipulation.tasks.kestrel.core.data_root import shape_table_path
from manipulation.tasks.kestrel.core.mdp import arm_grasp_heights, arm_starts, reference_contact
from manipulation.tasks.kestrel.core.targets.defaults import KESTREL_TARGET_SET, EXAMPLE_TARGET_SET, BASIC_DIGESTS
from manipulation.tasks.kestrel.core.targets.derived_inputs import verify_assembled
from manipulation.tasks.kestrel.core.targets.stored_arrays import map_stored_npz
from manipulation.tasks.kestrel.core.targets.target_set import load
from manipulation.tasks.kestrel.shape.point_tokens import PointTokenTable
from manipulation.tasks.kestrel.shape.policy_table import PolicyShapeTable
from manipulation.tasks.kestrel.task.guidance.hand_rope import HandRopeField
from manipulation.tasks.kestrel.task.guidance.object_sdf import ObjectSDF

ROOT = Path(__file__).resolve().parents[2]
BIND = """
import json
from manipulation.tasks.kestrel.core.env_cfg import ensure_configured_targets
from manipulation.tasks.kestrel.task.env_cfg import KestrelEnvCfg
from train import train

arguments = []
target_set, ids = train._target_arguments(train._parser().parse_args(["--target-set", "example"]), arguments)
assert train._missing_basic_inputs(target_set, arguments) == []
cfg = KestrelEnvCfg()
cfg.target_set = str(target_set.path)
ensure_configured_targets(cfg)
state, reset = cfg.actions.task_state, cfg.events.reset_scene.params
print("BOUND" + json.dumps({
    "tokens": cfg.point_token_table_path, "shapes": cfg.shape_table_path, "sdf": state.hand_rope_sdf_path,
    "tip": state.hand_tip_way_table_path, "rope": state.hand_rope_field_path,
    "near": reset["near_start_row_table_path"], **{key: reset[key] for key in cfg.target_artifacts}}))
"""


@pytest.fixture(scope="module")
def example():
    try:
        return load(EXAMPLE_TARGET_SET)
    except FileNotFoundError:
        pytest.skip("The example set is not on this machine (train/fetch_data.py --example)")


@pytest.fixture(scope="module")
def published():
    try:
        target_set = load(KESTREL_TARGET_SET)
        target_set.derived_path("derived_input/arm_start_columns")
    except FileNotFoundError:
        pytest.skip("The published set's data is not on this machine")
    return target_set


def test_binds_with_no_other_data(example, tmp_path):
    (tmp_path / "target_sets").mkdir()
    (tmp_path / "target_sets" / example.path.name).symlink_to(example.path)
    result = subprocess.run([sys.executable, "-c", BIND], cwd=ROOT, text=True, capture_output=True, timeout=300,
                            env={**os.environ, "KESTREL_DATA": str(tmp_path), "PYTHONPATH": str(ROOT)})
    assert result.returncode == 0, result.stderr[-3000:]
    bound = json.loads(next(line for line in result.stdout.splitlines() if line.startswith("BOUND"))[5:])
    for path in map(Path, bound.values()):
        assert path.exists() and path.is_relative_to(example.path)


def test_headers_and_objects(example):
    assert example.digest == BASIC_DIGESTS[EXAMPLE_TARGET_SET]
    headers = sorted((example.path / "derived").glob("*.header.json"))
    assert len(headers) == 6
    for sidecar in headers:
        header = ArtifactHeader.from_dict(json.loads(sidecar.read_text()))
        verify_assembled(Path(str(sidecar).removesuffix(".header.json")), header.kind, target_set=example.digest)
    for slot in range(len(example.metadata["objects"])):
        assert example.resolve_asset(slot, "usd").is_file() and example.resolve_asset(slot, "geometry").is_file()


def same(left, right):
    assert left.keys() == right.keys()
    for key in left:
        np.testing.assert_array_equal(left[key], right[key], err_msg=key)


def test_rows_equal_the_published_set(example, published):
    ids = example.target_ids
    slots = published.select(ids).slots
    for name in set(example.arrays) - {"target_slot", "object_slot"}:
        np.testing.assert_array_equal(example.arrays[name], published.arrays[name][list(slots)], err_msg=name)
    grasps = {target: published.grasp_ids()[target] for target in ids}
    assert example.grasp_ids() == grasps
    small, large = example.derived_directory, published.derived_directory

    rest = example.arrays["rest_quaternion_xyzw"]
    same(*(arm_starts.read_table_columns(d / "arm_start_columns.npz", ids, rest)[1] for d in (small, large)))
    rows = [arm_starts.read_near_start_rows(d / "near_start_rows.npz", ids, target_set=s.digest)
            for d, s in ((small, example), (large, published))]
    np.testing.assert_array_equal(*rows)
    tables = [arm_grasp_heights.ArmGraspHeightTable(
        d / "arm_grasp_height_columns.npz", ids, "cpu", target_set=s.digest,
        arm_start_table_path=d / "arm_start_columns.npz", settled_pose_bank_path=d / "settled_poses.npz")
        for d, s in ((small, example), (large, published))]
    assert all(torch.equal(getattr(tables[0], k), getattr(tables[1], k)) for k in ("slot_first", "height_m"))

    bodies = reference_contact.geometry_arrays(reference_contact.ANNOTATION_PATH)[0]
    distance = reference_contact.ReferenceDistance(reference_contact.ANNOTATION_PATH)
    contacts, patches = [], []
    for target_set in (example, published):
        contacts.append(reference_contact.load_reference_table(target_set.path, "cpu", ids))
        patches.append(reference_contact.load_reference_patches(contacts[-1], distance, contacts[-1].digest,
                                                                target_set.path))
    assert contacts[0].body_names == tuple(bodies)
    for a, b in (contacts, patches):
        names = [name for name, value in vars(a).items() if isinstance(value, torch.Tensor)]
        assert names and all(torch.equal(getattr(a, name), getattr(b, name)) for name in names if name != "indices")


def test_object_tables_equal_the_published_set(example, published):
    records = example.metadata["objects"]
    names, scales = zip(*((r["scene_profile"]["source_object_name"], r["scale"]) for r in records))
    keys = [r["object_key"] for r in published.metadata["objects"]]
    roots = [Path(s.asset_roots["v3_mass"]) for s in (example, published)]
    tokens = [PointTokenTable(r / "point_token_table.npz", names, scales) for r in roots]
    assert all(torch.equal(getattr(tokens[0], k), getattr(tokens[1], k))
               for k in ("points", "normals", "order", "lower", "upper", "scales"))
    shapes = [PolicyShapeTable(shape_table_path(r), names, scales) for r in roots]
    assert all(torch.equal(getattr(shapes[0], k), getattr(shapes[1], k))
               for k in ("codes", "code_row", "rotations", "centroid_m", "radius_m"))
    assert shapes[0].frozen_sha256 == shapes[1].frozen_sha256
    slots = [range(len(records)), [keys.index(r["object_key"]) for r in records]]
    grids = [ObjectSDF(r / "object_sdf_1p5mm.npz", s, "cpu") for r, s in zip(roots, slots)]
    assert all(torch.equal(getattr(grids[0], k), getattr(grids[1], k)) for k in ("origin", "shape", "offset", "data"))
    assert (grids[0].spacing, grids[0].clearance_m) == (grids[1].spacing, grids[1].clearance_m)
    for slot, other in zip(*slots):
        assert example.object_content(slot) == published.object_content(other)


def test_hand_fields_equal_the_published_set(example, published):
    grasps = sorted(set(example.grasp_ids().values()))
    small, large = (map_stored_npz(s.derived_directory / "hand_tip_way_table.npz") for s in (example, published))
    assert set(small) == set(large) and small["target_ids"].tolist() == grasps
    rows = np.searchsorted(large["target_ids"], grasps)
    for key in ("has", "origin", "shape", "centre"):
        np.testing.assert_array_equal(small[key], large[key][rows], err_msg=key)
    for key in set(small) - {"target_ids", "has", "origin", "shape", "centre", "offset", "stats", "data"}:
        np.testing.assert_array_equal(small[key], large[key], err_msg=key)
    cells = small["shape"].prod(-1).reshape(-1)
    assert cells.sum() == len(small["data"])
    for a, b, n in zip(small["offset"].reshape(-1), large["offset"][rows].reshape(-1), cells):
        np.testing.assert_array_equal(small["data"][a:a + n], large["data"][b:b + n])
    ids = example.target_ids
    fields = [HandRopeField(s.derived_directory / "hand_rope_field", ids, [s.grasp_ids()[t] for t in ids], s.digest,
                            s.metadata["parent_digest"], "cpu") for s in (example, published)]
    assert torch.equal(fields[0].reference, fields[1].reference)
    nodes = 0.05 * torch.randn(len(ids), 24, 3, generator=torch.Generator().manual_seed(1))
    values = [f.field(nodes, f.target_row, torch.zeros_like(nodes)) for f in fields]
    assert torch.equal(*values) and bool(torch.isfinite(values[0]).all()) and float(values[0].abs().max()) > 0

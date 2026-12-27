"""Native target storage, explicit selection and derived-input integrity."""
import copy
import io
import json
import subprocess
import sys

import numpy as np
import pytest

from manipulation.tasks.kestrel.core.data_root import DATASETS, DERIVED_CACHE
from manipulation.tasks.kestrel.core.targets.target_set import TargetSet, load, npz_bytes
from manipulation.tasks.kestrel.core.targets.derived_inputs import (
    DerivedCache, assemble, import_derived, read_assembled, read_bound, subset_bundle, write_assembled_header,
)
from tests.kestrel.target_fixtures import subset_with_derived


def test_native_content_identity_excludes_provenance_and_asset_root_locations(tmp_path):
    parent = load("h22_s011")
    other = TargetSet.create(parent.metadata, parent.arrays, asset_roots={"historical":"/relocated"},
                             provenance=[{"producer":"another tool","created":"another time","git":"another commit"}])
    assert other.digest == parent.digest
    assert other.header.provenance != parent.header.provenance
    written = parent.write(tmp_path / "copy")
    assert (written.path / "targets.npz").read_bytes() == (parent.path / "targets.npz").read_bytes()
    assert written.digest == parent.digest


@pytest.mark.parametrize("change", ["duplicate_label","zero_label","unknown_object","non_dense_slot",
                                   "float_label","nonfinite","nonunit_quaternion"])
def test_native_storage_refuses_malformed_arrays(change):
    parent = load("dex_cube")
    arrays = {key:value.copy() for key,value in parent.arrays.items()}
    if change == "duplicate_label": arrays["target_id"][1] = arrays["target_id"][0]
    elif change == "zero_label": arrays["target_id"][0] = 0
    elif change == "unknown_object": arrays["object_slot"][0] = 1
    elif change == "non_dense_slot": arrays["target_slot"][0] = 7
    elif change == "float_label": arrays["target_id"] = arrays["target_id"].astype(np.float64)
    elif change == "nonfinite": arrays["hand_q_rad"][0,0] = np.nan
    else: arrays["palm_quaternion_object_xyzw"][0] *= 2
    with pytest.raises(ValueError):
        TargetSet.create(parent.metadata, arrays)


@pytest.mark.parametrize("labels", [(True,), (0,), (-1,), (1,1), (2**63,), (), "1,2", (999,)])
def test_explicit_target_labels_refuse_invalid_or_unknown_values(labels):
    with pytest.raises(ValueError):
        load("dex_cube").select(labels)


def test_native_npz_writer_preserves_scalar_metadata_and_array_dimensions():
    values = {"metadata":np.array('{"schema":"test"}'),"matrix":np.arange(12).reshape(3,4)}
    first = npz_bytes(values)
    assert first == npz_bytes(dict(reversed(list(values.items()))))
    with np.load(io.BytesIO(first),allow_pickle=False) as archive:
        assert archive["metadata"].shape == ()
        assert json.loads(str(archive["metadata"])) == {"schema":"test"}
        np.testing.assert_array_equal(archive["matrix"], values["matrix"])


def test_subset_reuses_component_keys_and_binds_its_actual_settled_bank(tmp_path):
    parent = load("h22_s011_contact")
    child = subset_with_derived(parent, (404,111), tmp_path / "subset")
    assert child.metadata["parent_digest"] == parent.digest
    assert child.target_ids == (404,111)
    assert [o["object_key"] for o in child.metadata["objects"]] == ["dex_cube","mug"]
    import hashlib
    bank = child.derived_path("derived_input/settled_pose_bank")
    table = child.derived_path("derived_input/wrap_start_table")
    with np.load(table) as archive:
        assert archive["metadata"].shape == ()
        meta = json.loads(str(archive["metadata"]))
        assert meta["object_settled_pose_sha256"] == hashlib.sha256(bank.read_bytes()).hexdigest()
    for kind in ("settled_pose_bank","wrap_start_table"):
        original = json.loads((parent.path/"derived"/"bundles"/kind/"bundle.json").read_text())["payload"]
        selected = json.loads((child.path/"derived"/"bundles"/kind/"bundle.json").read_text())["payload"]
        original_keys = {row["label"]:row["key"] for row in original["entries"]}
        assert all(row["key"] == original_keys[row["label"]] for row in selected["entries"])
    with pytest.raises(ValueError, match="target_set"):
        read_assembled(table,"derived_input/wrap_start_table",target_set=parent.digest)


def test_subset_wrap_requires_its_explicit_bank(tmp_path):
    parent = load("h22_s011_contact")
    child = parent.subset((111,)).write(tmp_path/"subset")
    bundle = subset_bundle(parent.path/"derived/bundles/wrap_start_table",parent,child,output=tmp_path/"bundle")
    cache = DerivedCache(DERIVED_CACHE)
    with pytest.raises(ValueError, match="assembled settled-pose bank"):
        assemble(bundle,child,cache=cache,output=tmp_path/"out.npz")
    with pytest.raises(ValueError, match="target_set"):
        assemble(bundle,child,cache=cache,output=tmp_path/"out.npz",
                 settled_pose_bank=parent.derived_path("derived_input/settled_pose_bank"))
    assert not (tmp_path/"out.npz").exists()


def test_subset_wrap_rejects_a_differently_generated_bank_with_the_same_set(tmp_path):
    parent = load("h22_s011_contact")
    child = parent.subset((111,)).write(tmp_path/"subset")
    with np.load(parent.derived_path("derived_input/settled_pose_bank")) as source:
        metadata = json.loads(str(source["metadata"]))
        arrays = {key:np.roll(source[key],1,axis=0) for key in source.files if key!="metadata"}
    metadata["seed"] += 1
    different_source = tmp_path/"different_bank.npz"
    different_source.write_bytes(npz_bytes({"metadata":np.array(json.dumps(metadata)),**arrays}))
    cache = DerivedCache(tmp_path/"different_cache")
    full_bank = import_derived(different_source,parent,kind="derived_input/settled_pose_bank",
                               cache=cache,output=tmp_path/"bank_bundle")
    bank_bundle = subset_bundle(full_bank,parent,child,output=tmp_path/"bank_subset")
    bank = tmp_path/"bank.npz"
    assemble(bank_bundle,child,cache=cache,output=bank)
    wrap_bundle = subset_bundle(parent.path/"derived/bundles/wrap_start_table",parent,child,output=tmp_path/"wrap")
    with pytest.raises(ValueError,match="original wrap generation"):
        assemble(wrap_bundle,child,cache=DerivedCache(DERIVED_CACHE),
                 output=tmp_path/"out.npz",settled_pose_bank=bank)
    assert not (tmp_path/"out.npz").exists()


def test_a_training_start_checks_the_binding_and_the_offline_check_the_bytes(tmp_path):
    parent = load("h22_s011_contact")
    kind = "derived_input/settled_pose_bank"
    bank = tmp_path/"bank.npz"
    bank.write_bytes(parent.derived_path(kind).read_bytes())
    write_assembled_header(bank, kind, target_set=parent.digest)
    assert read_bound(bank, kind, target_set=parent.digest).kind == kind
    with pytest.raises(ValueError, match="target_set"):
        read_bound(bank, kind, target_set="ab"*32)
    with pytest.raises(ValueError, match="kind"):
        read_bound(bank, "derived_input/wrap_start_table", target_set=parent.digest)
    # Changed bytes under the same header: the start's binding check passes, the offline check refuses.
    data = bytearray(bank.read_bytes())
    data[len(data) // 2] ^= 0xFF
    bank.write_bytes(bytes(data))
    read_bound(bank, kind, target_set=parent.digest)
    with pytest.raises(ValueError, match="digest"):
        read_assembled(bank, kind, target_set=parent.digest)


def test_stored_tables_map_back_bit_for_bit_and_compressed_files_are_refused(tmp_path):
    """The contiguous derived tables (stored_arrays.py): every member maps back with its dtype, shape and bytes - the
    large one in place (memmap) - and a compressed .npz is refused (no second reader of another layout)."""
    from manipulation.tasks.kestrel.core.targets.stored_arrays import map_stored_npz, write_stored_npz

    arrays = {"metadata": np.array(json.dumps({"layout": "x"})), "ids": np.arange(5, dtype=np.int64),
              "big": np.random.default_rng(0).random((600, 500)).astype(np.float32),
              "mask": np.random.default_rng(1).integers(0, 256, (7, 3, 11), dtype=np.uint8)}
    path = tmp_path / "table.npz"
    write_stored_npz(path, arrays)
    mapped = map_stored_npz(path)
    assert set(mapped) == set(arrays) and isinstance(mapped["big"], np.memmap)
    for name, value in arrays.items():
        assert mapped[name].dtype == value.dtype and mapped[name].shape == value.shape
        assert np.asarray(mapped[name]).tobytes() == value.tobytes()
    with np.load(path, allow_pickle=False) as data:  # an ordinary .npz to numpy
        assert np.array_equal(data["mask"], arrays["mask"])
    compressed = tmp_path / "compressed.npz"
    np.savez_compressed(compressed, **arrays)
    with pytest.raises(ValueError, match="compressed|stored"):
        map_stored_npz(compressed)


def test_object_volumes_are_the_registry_volume_at_the_object_scale():
    """Every object's volume (the run's mass is density x volume, core/scene/object_density.py) is the v2 registry's
    watertight visual volume times its scale cubed - the 6 cm DexCube 0.06^3 - in the TargetSet and in the catalog's
    per-environment table, for scaled dataset objects and the cube."""
    import torch

    from manipulation.tasks.kestrel.core.scene.object_catalog import ObjectCatalog, dataset_object_cfgs

    with np.load(DATASETS / "h22_grasp_rows_v2/objects.npz") as registry:
        unit = dict(zip(registry["object_name"].tolist(), registry["visual_volume_m3"].astype(np.float64).tolist()))
    for name, count in (("h22_s011", 4), ("newton_pilot100x10_v3mass", 3)):
        target_set = load(name)
        objects = target_set.select(target_set.target_ids).objects[:count]
        expected = []
        for obj in objects:
            stem = obj.usd_path.stem
            volume = (0.06 ** 3 if stem.startswith("dex_cube") else unit[stem]) * float(obj.scale) ** 3
            assert obj.volume_m3 == volume
            expected.append(volume)
        assert any(obj.scale != 1.0 for obj in objects)
        index = torch.tensor([count - 1, 0, *range(count)])
        catalog = ObjectCatalog(dataset_object_cfgs(objects), index, device="cpu", verify_files=False)
        assert torch.equal(catalog.per_env(catalog.volume_m3), torch.tensor(expected, dtype=torch.float32)[index])
    assert any(obj.object_key == "dex_cube" for obj in load("h22_s011").select(load("h22_s011").target_ids).objects)


def test_native_public_cli_inspect_subset_and_runtime_selection(tmp_path):
    def cli(*args):
        result = subprocess.run([sys.executable,"-m","scripts.kestrel.target_set",*map(str,args)],
                                capture_output=True,text=True)
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)
    parent = load("dex_cube")
    assert cli("inspect",parent.path)["digest"] == parent.digest
    result = cli("subset",parent.path,"--targets","4,2","--name","subset","--output-root",tmp_path)
    assert result["target_ids"] == [4,2] and result["parent_digest"] == parent.digest
    from tests.kestrel.fakes import wrap_reset_env_cfg
    cfg = wrap_reset_env_cfg(result["path"], target_artifacts={})
    assert cfg.events.reset_scene.params["selected_target_ids"] == (4,2)


@pytest.mark.parametrize("change", ["permuted", "unknown", "duplicate"])
def test_native_joint_order_is_canonical_at_creation_and_load(tmp_path, change):
    from manipulation.h22_hand import H22_JOINT_NAMES
    from manipulation.tasks.kestrel.core.artifacts import content_digest
    from manipulation.tasks.kestrel.core.targets.target_set import canonical_payload

    parent = load("dex_cube")
    assert tuple(parent.metadata["joint_names"]) == H22_JOINT_NAMES
    metadata = copy.deepcopy(parent.metadata)
    names = metadata["joint_names"]
    if change == "permuted":
        names[0], names[1] = names[1], names[0]
    elif change == "unknown":
        names[0] = "unregistered_joint"
    else:
        names[1] = names[0]
    with pytest.raises(ValueError, match="canonical H22 joint order"):
        TargetSet.create(metadata, parent.arrays, asset_roots=parent.asset_roots)
    written = parent.write(tmp_path / "changed_joint_contract")
    document = json.loads((written.path / "target_set.json").read_text())
    document["payload"] = metadata
    digest = content_digest(canonical_payload(metadata, parent.arrays))
    document["header"]["digest"] = digest
    document["header"]["target_set"] = digest
    (written.path / "target_set.json").write_text(json.dumps(document))
    with pytest.raises(ValueError, match="canonical H22 joint order"):
        load(written.path)
    assert tuple(parent.metadata["joint_names"]) == H22_JOINT_NAMES


@pytest.mark.parametrize("change", ["pose_rows", "wire_only"])
def test_full_set_wrap_refuses_another_bank_before_writing_output(tmp_path, change):
    from manipulation.tasks.kestrel.core.targets.derived_inputs import write_assembled_header

    parent = load("h22_s011_contact")
    original_bank = parent.derived_path("derived_input/settled_pose_bank")
    with np.load(original_bank) as source:
        arrays = {key: source[key].copy() for key in source.files}
    if change == "pose_rows":
        for key in arrays:
            if key != "metadata":
                arrays[key] = np.roll(arrays[key], 1, axis=0)
    bank = tmp_path / "different_bank.npz"
    bank.write_bytes(npz_bytes(arrays))
    assert bank.read_bytes() != original_bank.read_bytes()
    write_assembled_header(bank, "derived_input/settled_pose_bank", target_set=parent.digest)
    output = tmp_path / "must_not_exist.npz"
    with pytest.raises(ValueError, match="original wrap generation"):
        assemble(parent.path / "derived/bundles/wrap_start_table", parent,
                 cache=DerivedCache(DERIVED_CACHE),
                 output=output, settled_pose_bank=bank)
    assert not output.exists()
    assert not output.with_name(output.name + ".header.json").exists()


def test_full_set_wrap_accepts_the_original_bank_at_another_path(tmp_path):
    from manipulation.tasks.kestrel.core.targets.derived_inputs import write_assembled_header

    parent = load("h22_s011_contact")
    bank = tmp_path / "same_bank.npz"
    bank.write_bytes(parent.derived_path("derived_input/settled_pose_bank").read_bytes())
    write_assembled_header(bank, "derived_input/settled_pose_bank", target_set=parent.digest)
    output = tmp_path / "wrap.npz"
    assemble(parent.path / "derived/bundles/wrap_start_table", parent,
             cache=DerivedCache(DERIVED_CACHE),
             output=output, settled_pose_bank=bank)
    assert output.read_bytes() == parent.derived_path("derived_input/wrap_start_table").read_bytes()
    header, _ = read_assembled(output, "derived_input/wrap_start_table", target_set=parent.digest)
    assert header.target_set == parent.digest

"""The reference-contact table builder (core/targets/reference_contacts.py; user 11-10 "直接换成v3，统一用v3"): rows from
the v3 grasp labels, ``validated`` = the label's ``contact_valid``, fingers from the annotated geometry."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from manipulation.tasks.kestrel.core.mdp import reference_contact as rc
from manipulation.tasks.kestrel.core.sensing.palmar_contacts import ANNOTATION_PATH
from manipulation.tasks.kestrel.core.targets.reference_contacts import (
    LABEL_SCHEMA, SCHEMA, build_reference_table)

LINKS = ["right_hand_C_MC", "right_thumb_DP", "right_index_DP", "right_middle_MP"]
PALM = np.array([[0.5, 0.25, 0.125], [0.0, 0.5, 0.25]], np.float32)
QUAT = np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]], np.float32)
JOINTS = np.array([[0.25] * 22, [0.5] * 22], np.float32)


def _inputs(tmp_path, schema=LABEL_SCHEMA):
    labels, dataset = tmp_path / "labels", tmp_path / "dataset"
    labels.mkdir()
    dataset.mkdir()
    (dataset / "meta.json").write_text(json.dumps({"contact_links": LINKS}))
    # row 0: palm (valid) + thumb tip (valid); row 1: thumb tip (valid), index tip (invalid), middle MP (valid)
    np.savez(labels / "grasp_labels_003.npz", schema=np.array(schema), obj_scale=np.array([2.0, 0.5], np.float32),
             radius_m=np.array([1.5, 0.25], np.float32),
             contact_offset=np.array([0, 2, 5]), palm_position_object_m=PALM, palm_quaternion_object_xyzw=QUAT,
             hand_qpos_grasp_rad=JOINTS, contact_link=np.array([0, 1, 1, 2, 3], np.uint8),
             contact_point_unit=np.arange(15, dtype=np.float32).reshape(5, 3) / 100,
             contact_normal=np.tile(np.array([0.0, 0.0, 1.0], np.float32), (5, 1)),
             contact_valid=np.array([True, True, True, False, True]))
    targets = [SimpleNamespace(palm_position_object_m=PALM[r].tolist(), palm_quaternion_object_xyzw=QUAT[r].tolist(),
                               hand_q_rad=JOINTS[r].tolist()) for r in (1, 0)]
    target_set = SimpleNamespace(digest="d" * 64, target_ids=[7, 9], target=lambda slot: targets[slot],
                                 header=SimpleNamespace(provenance=[{"producer": "target_set build", "inputs": {
                                     "selected_rows": [{"target_id": 7, "shard": "shard_003.npz", "row": 1},
                                                       {"target_id": 9, "shard": "shard_003.npz", "row": 0}]}}]))
    return target_set, targets, labels, dataset


def test_validated_is_the_label_bit_and_the_fingers_come_from_the_annotation(tmp_path):
    target_set, _, labels, dataset = _inputs(tmp_path)
    payload = build_reference_table(target_set, labels, dataset, annotation_path=ANNOTATION_PATH)
    assert payload["schema"] == SCHEMA and payload["target_set"] == "d" * 64
    assert list(payload["label_shards_sha256"]) == ["grasp_labels_003.npz"]
    seven, nine = payload["targets"]
    assert (seven["target_id"], nine["target_id"]) == (7, 9)
    assert seven["source"] == {"labels": "grasp_labels_003.npz", "shard": "shard_003.npz", "grasp_row": 1}
    assert [(c["link"], c["finger"], c["validated"]) for c in seven["contacts"]] == [
        ("right_thumb_DP", 0, True), ("right_index_DP", 1, False), ("right_middle_MP", 2, True)]
    assert seven["coverage_fingers"] == [0, 2]
    # metres = contact_point_unit x radius_m (0.25), not x obj_scale (0.5)
    np.testing.assert_allclose(seven["contacts"][0]["point_object"], np.array([0.06, 0.07, 0.08]) * 0.25, atol=1e-7)
    # the palm is no finger: validated but outside the coverage
    assert [(c["finger"], c["validated"]) for c in nine["contacts"]] == [(-1, True), (0, True)]
    assert nine["coverage_fingers"] == [0]
    names, _, _ = rc.geometry_arrays(ANNOTATION_PATH)
    table = rc.ReferenceTable(payload, names)
    assert table.covered.tolist() == [True, False]


def test_a_label_row_that_is_not_the_target_or_a_foreign_label_file_is_refused(tmp_path):
    target_set, targets, labels, dataset = _inputs(tmp_path)
    targets[0].hand_q_rad = [0.5] * 21 + [0.75]
    with pytest.raises(ValueError, match="differs"):
        build_reference_table(target_set, labels, dataset, annotation_path=ANNOTATION_PATH)
    (tmp_path / "other").mkdir()
    target_set, _, labels, dataset = _inputs(tmp_path / "other", schema="functional_grasping.grasp_labels/v1")
    with pytest.raises(ValueError, match="grasp_labels/v2"):
        build_reference_table(target_set, labels, dataset, annotation_path=ANNOTATION_PATH)

"""Table collisions are scene-specific and do not change the original grasp."""
import json

import numpy as np
import pytest

from tests.test_dataset_build import source
from manipulation.tasks.kestrel.core.targets.build import BuildOptions, build_dataset
from manipulation.tasks.kestrel.core.targets.derived_inputs import DerivedCache, read_assembled
from scripts.kestrel.targets.build_table_collision_targets import (
    build_cases, case_label, write_direct_starts,
)
from scripts.kestrel.targets.select_table_collisions import select_collisions


def test_collision_case_preserves_target_and_excludes_clear_rest(source, tmp_path):
    data, v2, _ = source
    parent = build_dataset(data, v2=v2, cache=DerivedCache(tmp_path / 'cache'),
                           options=BuildOptions(objects=1, grasps_per_object=2))
    obj = parent.metadata['objects'][0]
    profile = obj['scene_profile']
    rest = profile['usable_rest_indices'][0]
    rows = []
    for label, clearance in zip(parent.target_ids, (-0.01, 0.01), strict=True):
        rows.append({'target_id': label, 'object_key': obj['object_key'], 'object_slot': 0,
                     'rest_index': rest, 'rest_quaternion_xyzw': profile['usable_rest_quaternions_xyzw'][0],
                     'rest_height_m': profile['usable_rest_heights_m'][0],
                     'hand_table_clearance_m': clearance, 'table_collision': clearance < 0})
    report = {'schema': 'functional_grasping_table_collision_cases', 'version': 1,
              'target_set': parent.digest, 'clearance_threshold_m': 0., 'cases': rows}
    result = build_cases(parent, report, tmp_path / 'v3_mass' / 'rest_poses.npz', report_sha256='a' * 64)
    assert result.target_ids == (case_label(parent.target_ids[0], rest),)
    assert result.metadata['parent_digest'] == parent.digest
    for field in ('palm_position_object_m', 'palm_quaternion_object_xyzw', 'hand_q_rad'):
        np.testing.assert_array_equal(result.arrays[field][0], parent.arrays[field][0])
    identity = result.header.provenance[0]['inputs']['scene_cases'][0]
    assert identity['original_target_id'] == parent.target_ids[0]
    assert identity['rest_index'] == rest
    # TargetSet schema 4: the case's rest pose is the target's own.
    np.testing.assert_array_equal(result.arrays['rest_quaternion_xyzw'][0], profile['usable_rest_quaternions_xyzw'][0])
    assert result.arrays['rest_height_m'][0] == profile['usable_rest_heights_m'][0]
    result = result.write(tmp_path / 'collision_target')
    path, _ = write_direct_starts(result)
    _, wire = read_assembled(path, 'derived_input/search_start_table', target_set=result.digest)
    starts = json.loads(wire)
    assert starts['physically_calibrated'] is False
    assert starts['starts'][0]['target_id'] == result.target_ids[0]
    assert starts['starts'][0]['hand_q_rad'] == result.arrays['hand_q_rad'][0].tolist()
    report['cases'][0]['table_collision'] = False
    with pytest.raises(ValueError, match='does not match clearance'):
        build_cases(parent, report, tmp_path / 'v3_mass' / 'rest_poses.npz', report_sha256='a' * 64)


def test_screen_checks_each_valid_rest_orientation(source, tmp_path):
    data, v2, _ = source
    parent = build_dataset(data, v2=v2, cache=DerivedCache(tmp_path / 'cache'),
                           options=BuildOptions(objects=1, grasps_per_object=2))
    cases = select_collisions(parent, reference_checks=2)
    assert len(cases) == 2
    assert {row['target_id'] for row in cases} == set(parent.target_ids)
    assert all(row['table_collision'] == (row['hand_table_clearance_m'] < 0) for row in cases)

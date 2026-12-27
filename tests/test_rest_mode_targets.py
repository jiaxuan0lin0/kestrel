"""A parent set's grasps on every admitted rest mode of their objects
(scripts/kestrel/targets/build_rest_mode_targets.py): the parent's objects kept, each target its own
rest pose (the parent's selected mode keeps the parent target's pose), and every (grasp, mode) is a target - no
feasibility filter."""
import numpy as np

from tests.test_dataset_build import source  # noqa: F401
from manipulation.tasks.kestrel.core.targets.build import BuildOptions, build_dataset
from manipulation.tasks.kestrel.core.targets.derived_inputs import DerivedCache
from scripts.kestrel.targets.build_rest_mode_targets import build
from scripts.kestrel.targets.build_table_collision_targets import case_label


def test_every_grasp_on_every_mode_of_the_parents_objects(source, tmp_path):  # noqa: F811
    data, v2, _ = source
    parent = build_dataset(data, v2=v2, cache=DerivedCache(tmp_path / 'cache'),
                           options=BuildOptions(objects=2, grasps_per_object=2))
    table_path = tmp_path / 'v3_mass' / 'rest_poses.npz'
    with np.load(table_path) as data_:
        table = {key: np.array(data_[key]) for key in data_.files}
    # Both modes admitted; mode 0 upside down (180 deg about x) 4 cm high, mode 1 the fixture's upright pose.
    table['usable'][:] = True
    table['start_quat_xyzw'][:, :, 0] = [1.0, 0.0, 0.0, 0.0]
    table['start_height_m'][:, :, 0] = 0.04
    table['top_height_m'][:, :, 0] = 0.07
    np.savez(table_path, **table)
    target, report = build(parent, table_path)
    assert target.metadata['objects'] == parent.metadata['objects'] and report['objects'] == 2
    assert report['modes_per_object'] == [2, 2]
    selected = [obj['scene_profile']['usable_rest_indices'][0] for obj in parent.metadata['objects']]
    cases = {case['target_id']: case for case in target.header.provenance[0]['inputs']['scene_cases']}
    for slot, label in enumerate(target.target_ids):
        case = cases[label]
        parent_slot = parent.target_ids.index(case['original_target_id'])
        object_slot = int(target.arrays['object_slot'][slot])
        assert object_slot == int(parent.arrays['object_slot'][parent_slot]) and label == case_label(
            case['original_target_id'], case['rest_index'])
        for key in ('palm_position_object_m', 'palm_quaternion_object_xyzw', 'hand_q_rad'):
            assert np.array_equal(target.arrays[key][slot], parent.arrays[key][parent_slot])
        if case['rest_index'] == selected[object_slot]:
            for key in ('rest_quaternion_xyzw', 'rest_height_m', 'top_height_m'):
                assert np.array_equal(target.arrays[key][slot], parent.arrays[key][parent_slot])
        else:
            np.testing.assert_allclose(target.arrays['rest_quaternion_xyzw'][slot], [1.0, 0.0, 0.0, 0.0])
            assert abs(target.arrays['rest_height_m'][slot] - 0.04) < 1e-7
            assert abs(target.arrays['top_height_m'][slot] - 0.07) < 1e-7
    # Every grasp on every mode of its object, the parent's own (grasp, selected mode) among them.
    assert set(target.target_ids) == {case_label(int(label), mode) for label in parent.target_ids for mode in (0, 1)}
    assert report['targets'] == 2 * len(parent.target_ids)
    assert report['original_combinations_included'] == len(parent.target_ids)
    # One object carries targets on both of its modes.
    for slot in range(2):
        rows = target.arrays['object_slot'] == slot
        assert len(np.unique(target.arrays['rest_height_m'][rows])) == 2


def test_grasp_ids_map_every_case_to_its_parent_grasp(source, tmp_path):  # noqa: F811
    data, v2, _ = source
    parent = build_dataset(data, v2=v2, cache=DerivedCache(tmp_path / 'cache'),
                           options=BuildOptions(objects=2, grasps_per_object=2))
    assert parent.grasp_ids() == {int(t): int(t) for t in parent.target_ids}
    target, _ = build(parent, tmp_path / 'v3_mass' / 'rest_poses.npz')
    assert target.grasp_ids() == {int(label): (int(label) - 1) // 32 for label in target.target_ids}

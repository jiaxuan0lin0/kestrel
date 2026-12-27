"""TargetSelection.object_target_counts (the object sharding's per-object target counts, env_cfg.configure_dataset_objects)
equals the per-object count of the selection's targets, for the whole set and for a reordered subset."""
from tests.test_dataset_build import source  # noqa: F401
from manipulation.tasks.kestrel.core.targets.build import BuildOptions, build_dataset
from manipulation.tasks.kestrel.core.targets.derived_inputs import DerivedCache


def test_counts_equal_the_per_object_loop(source, tmp_path):  # noqa: F811
    data, v2, _ = source
    target_set = build_dataset(data, v2=v2, cache=DerivedCache(tmp_path / 'cache'),
                               options=BuildOptions(objects=3, grasps_per_object=3))
    ids = list(target_set.target_ids)
    for selection in (target_set.select(ids), target_set.select(ids[::-2] + ids[1::4])):
        loop = tuple(sum(target.object_key == obj.object_key for target in selection) for obj in selection.objects)
        assert selection.object_target_counts == loop
        assert sum(loop) == len(selection)

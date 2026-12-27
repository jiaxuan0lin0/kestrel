"""Native TargetSet fixtures with actual subset cache reuse."""
from manipulation.tasks.kestrel.core.data_root import DERIVED_CACHE
from manipulation.tasks.kestrel.core.targets.derived_inputs import DerivedCache, assemble, subset_bundle


def subset_with_derived(parent, labels, output):
    subset = parent.subset(labels).write(output)
    cache = DerivedCache(DERIVED_CACHE)
    bundles = sorted((parent.path / "derived" / "bundles").iterdir(),
                     key=lambda path: (path.name != "settled_pose_bank", path.name))
    for bundle in bundles:
        target_bundle = subset.path / "derived" / "bundles" / bundle.name
        subset_bundle(bundle, parent, subset, output=target_bundle)
        suffix = ".json" if bundle.name == "search_start_table" else ".npz"
        kwargs = ({"settled_pose_bank": subset.path / "derived" / "settled_pose_bank.npz"}
                  if bundle.name == "wrap_start_table" else {})
        assemble(target_bundle, subset, cache=cache,
                 output=subset.path / "derived" / (bundle.name + suffix), **kwargs)
    return subset

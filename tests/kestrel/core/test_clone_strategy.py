"""The object-balanced clone strategy (core/scene/clone_strategy.py; the user 11-25) on the run's TargetSet
newton_pilot100x10_restmodes (TargetSet schema 4: 100 objects on 100 slots, each object's rest modes its targets'), with
the object-level partition (core/targets/object_sharding.partition_objects) at 1, 4 and 8 ranks.

Measured max |count - share| (the golden-ratio assignment; envs per rank N, the SAPG blocks then the 4 contiguous ranges
of the training lanes before the last min(256, N / 8) reserved smoothness lanes, removed 2026-12-18: the blocks now
split every environment and are checked against the same bounds), objects / slots (one slot per object, so the two
agree; the 503-slot set of 11-25 measured 2.19 .. 2.41 per mode at 8192):

    ranks  N     whole rank    worst SAPG block (12-18, blocks over every environment)
    1      8192  0.92 / 0.92   2.48 / 2.48
    4      8192  0.68 / 0.68   1.08 / 1.08
    8      8192  0.85 / 0.85   2.33 / 2.33
    1      128   0.72 / 0.72   0.68 / 0.68
    4      128   0.88 / 0.88   1.28 / 1.28
    8      128   0.85 / 0.85   1.54 / 1.54

The whole rank's counts are exact quotas (each object floor or ceil of N / objects; the bare golden-ratio draw of 11-25
measured 1.92 / 2.32 / 1.67 at 8192 and 1.28 / 1.12 / 1.33 at 128, leaving 3 of 100 objects without an environment at
1 x 128); the blocks stay within 2.5 environments of their share at 8192 (about 20 per object and block) and 1.6 at
128 (with the reserve they measured 1.84 / 1.64 / 1.67 and 0.72 / 1.12 / 1.33: the range lengths moved).

The global envs per object: 4 x 8192 327 .. 328, 8 x 8192 630 .. 683 (12 or 13 objects per rank).
"""
from __future__ import annotations

import collections

import numpy as np
import pytest

from manipulation.tasks.kestrel.core.scene.clone_strategy import (ObjectBalancedClone, apportion_lanes,
                                                                   assign, clone_contract, object_identity,
                                                                   slot_weights, weights_sha256)
from manipulation.tasks.kestrel.core.targets.object_sharding import partition_objects
from manipulation.tasks.kestrel.core.targets.target_set import load

TARGET_SET = load("newton_pilot100x10_restmodes")
SELECTION = TARGET_SET.select(list(TARGET_SET.target_ids))
KEYS = tuple(object_identity(target_object) for target_object in SELECTION.objects)
COUNTS = SELECTION.object_target_counts
# The measured bounds above, rounded up (objects, modes) for the whole rank and for every contiguous range.
BOUNDS = {8192: (2.5, 2.5), 128: (1.6, 1.6)}


def _ranges(n):
    sizes = [len(chunk) for chunk in np.array_split(np.arange(n), 4)]
    starts = np.cumsum([0] + sizes)
    return [(0, n)] + [(int(starts[b]), int(starts[b + 1])) for b in range(4)]


def _deviations(objects, n):
    weights = slot_weights(objects)
    slots = assign(objects, n)
    keys = sorted(set(objects))
    owner = np.array([keys.index(key) for key in objects])[slots]
    result = []
    for start, end in _ranges(n):
        size = end - start
        per_object = np.abs(np.bincount(owner[start:end], minlength=len(keys)) - size / len(keys)).max()
        per_mode = np.abs(np.bincount(slots[start:end], minlength=len(weights)) - size * weights).max()
        result.append((per_object, per_mode))
    return result, np.bincount(owner, minlength=len(keys)), keys


def test_the_run_set_has_100_objects_on_100_slots():
    assert len(KEYS) == 100 and len(set(KEYS)) == 100


@pytest.mark.parametrize("world", [1, 4, 8])
@pytest.mark.parametrize("n", [8192, 128])
def test_every_rank_and_every_contiguous_range_gets_its_objects_and_modes_near_their_shares(world, n):
    shards = partition_objects(COUNTS, KEYS, world)
    bound_object, bound_mode = BOUNDS[n]
    for shard in shards:
        objects = [KEYS[slot] for slot in shard]
        deviations, _, _ = _deviations(objects, n)
        for per_object, per_mode in deviations:
            assert per_object <= bound_object and per_mode <= bound_mode, (world, n, deviations)
        # Exact quotas: every slot floor or ceil of its share, so no object without environments at either size.
        counts = np.bincount(assign(objects, n), minlength=len(objects))
        share = n * slot_weights(objects) / slot_weights(objects).sum()
        assert (counts >= np.floor(share)).all() and (counts <= np.ceil(share)).all() and counts.sum() == n
        assert (counts > 0).all()


def test_the_global_share_per_object_across_ranks():
    for world, (low, high) in ((4, (327, 328)), (8, (630, 683))):
        per_object = collections.Counter()
        for shard in partition_objects(COUNTS, KEYS, world):
            _, counts, keys = _deviations([KEYS[slot] for slot in shard], 8192)
            per_object.update(dict(zip(keys, counts.tolist())))
        assert len(per_object) == 100 and (min(per_object.values()), max(per_object.values())) == (low, high)


def test_the_strategy_builds_its_layout_sorted_and_refuses_another_prototype_count():
    objects = ["a", "a", "b", "c", "c", "c"]
    strategy = ObjectBalancedClone(objects)
    layout = strategy.layout(120)
    assert np.array_equal(layout, assign(objects, 120))
    # Isaac Lab replicates each contiguous run of one prototype at once: the build order is the layout sorted, one run
    # per variant with the layout's counts (the environment then selects the layout, core/env.py).
    order = strategy(np.ones(6), 120)
    assert np.array_equal(order, np.sort(layout)) and np.count_nonzero(np.diff(order)) == 5
    assert np.array_equal(order, ObjectBalancedClone(objects)(np.ones(6), 120))
    # Per object 40 envs, split evenly over its modes (20 / 20, 40, 13 or 14 x 3).
    counts = np.bincount(layout, minlength=6).tolist()
    assert counts[:2] == [20, 20] and counts[2] == 40 and sorted(counts[3:]) in ([13, 13, 14], [13, 14, 14])
    with pytest.raises(ValueError, match="world prototypes"):
        strategy(np.ones(5), 120)


def test_the_contract_records_the_partition_and_each_ranks_weights_digest():
    shards = partition_objects(COUNTS, KEYS, 4)
    contract = clone_contract(shards, KEYS)
    assert contract == clone_contract(partition_objects(COUNTS, KEYS, 4), KEYS)
    assert contract["object_slots_by_rank"] == [list(shard) for shard in shards]
    assert contract["weights_sha256_by_rank"][0] == weights_sha256([KEYS[slot] for slot in shards[0]])
    assert len(set(contract["weights_sha256_by_rank"])) == 4


def test_the_cloning_contract_is_the_same_on_a_rank_holding_one_slot():
    """The contract entry is decided from the global catalog: with shards ((0, 2), (1,)) the rank holding the single slot 1
    records the same entry as the rank holding slots 0 and 2 (else its resume check differs from the other rank's)."""
    from types import SimpleNamespace

    from manipulation.tasks.kestrel.core.scene.clone_strategy import cloning_contract

    keys, shards = ("a", "b", "c"), ((0, 2), (1,))
    rank0 = SimpleNamespace(object_keys=keys, object_shards=shards, object_spawn_slots=(0, 2))
    rank1 = SimpleNamespace(object_keys=keys, object_shards=shards, object_spawn_slots=(1,))
    assert cloning_contract(rank0) is not None
    assert cloning_contract(rank0) == cloning_contract(rank1)
    assert cloning_contract(SimpleNamespace(object_keys=("a",), object_shards=((0,),), object_spawn_slots=(0,))) is None
    assert cloning_contract(SimpleNamespace(object_keys=(), object_shards=(), object_spawn_slots=())) is None


def _largest_remainder(objects, n):
    """The plain exact quotas (largest remainder, ties by slot order) without the every-object-first rule."""
    weights = slot_weights(objects)
    share = n * weights / weights.sum()
    quota = np.floor(share).astype(np.int64)
    quota[np.argsort(-(share - quota), kind="stable")[:n - int(quota.sum())]] += 1
    return quota


@pytest.mark.parametrize("n", [128, 512, 1024, 8192])
def test_every_object_of_a_many_mode_set_gets_an_environment(n):
    """Codex r13 (P1): newton_table_collision holds 385 slots of 100 objects. The plain largest remainder left 49
    objects without an environment at 1 x 128 and one at 1 x 512. With every object first in the left-over environments
    each object holds one (every environment is a training lane) and each slot stays the floor or the ceiling of its
    share; where the plain quotas already cover every object (the restmodes set at every rank count above) they are
    unchanged."""
    target_set = load("newton_table_collision")
    selection = target_set.select(list(target_set.target_ids))
    objects = [object_identity(target_object) for target_object in selection.objects]
    keys = sorted(set(objects))
    assert (len(objects), len(keys)) == (385, 100)
    owner = np.array([keys.index(key) for key in objects])
    share = n * slot_weights(objects)
    plain = _largest_remainder(objects, n)
    assert (np.bincount(owner, weights=plain, minlength=len(keys)) == 0).any() == (n <= 512)
    slots = assign(objects, n)
    counts = np.bincount(slots, minlength=len(objects))
    assert counts.sum() == n and (counts >= np.floor(share)).all() and (counts <= np.ceil(share)).all()
    assert (np.bincount(owner[slots], minlength=len(keys)) > 0).all()
    if (np.bincount(owner, weights=plain, minlength=len(keys)) > 0).all():
        assert np.array_equal(counts, plain)
    for world in (1, 4, 8):
        for shard in partition_objects(COUNTS, KEYS, world):
            shard_objects = [KEYS[slot] for slot in shard]
            for size in (64, 128, 8192):
                if size >= len(set(shard_objects)):
                    assert np.array_equal(np.bincount(assign(shard_objects, size), minlength=len(shard)),
                                          _largest_remainder(shard_objects, size))


def test_apportioned_lanes_minimise_the_largest_demand_per_lane():
    """The near-hold check's layout (apportion_lanes, Adams): every slot at least one lane, all lanes used, and no
    other apportionment has a smaller largest weight / lanes (checked against the bound of a one-lane move)."""
    rng = np.random.default_rng(0)
    weights = rng.integers(8_000, 57_000, size=100).astype(float)
    for n in (128, 8192, 16384, 24576):
        lanes = apportion_lanes(weights, n)
        assert lanes.sum() == n and (lanes >= 1).all()
        worst = (weights / lanes).max()
        # Optimal: taking a lane from any slot with more than one makes that slot at least as bad as the worst.
        donors = lanes > 1
        assert (weights[donors] / (lanes[donors] - 1) >= worst - 1e-9).all()
    assert apportion_lanes([0.0, 1.0, 3.0], 6).tolist() == [1, 2, 3]
    with pytest.raises(ValueError):
        apportion_lanes([1.0, 1.0, 1.0], 2)


def test_explicit_quotas_replace_the_object_balanced_ones():
    objects = [f"o{k}" for k in range(5)]
    quotas = [1, 7, 2, 30, 24]
    slots = assign(objects, 64, quotas=quotas)
    assert np.bincount(slots, minlength=5).tolist() == quotas
    assert np.array_equal(slots, assign(objects, 64, quotas=quotas))
    strategy = ObjectBalancedClone(objects, quotas=quotas)
    assert np.array_equal(strategy.layout(64), slots)
    assert np.array_equal(strategy(np.ones(5), 64), np.repeat(np.arange(5), quotas))
    with pytest.raises(ValueError):
        assign(objects, 64, quotas=[1, 7, 2, 30, 23])

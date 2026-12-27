"""The batched rest-mode assignment of the Newton rest-pose validation gives rest_rule's per-object result."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/kestrel/newton_producers"))

from rest_modes import assign_modes, mode_table  # noqa: E402

from manipulation.tasks.kestrel.core.targets.rest_rule import assign_modes as reference  # noqa: E402

TOLERANCE = np.radians(10.0)


def _cases(seed: int, n: int = 300, k: int = 13, r: int = 2):
    """Seeds on a few faces; releases that keep their face, tip onto another seed's face, onto a shared new face or
    a random one, with invalid seeds and unsettled releases mixed in."""
    rng = np.random.default_rng(seed)
    faces = rng.normal(size=(n, 6, 3))
    faces /= np.linalg.norm(faces, axis=-1, keepdims=True)
    seed_up = faces[np.arange(n)[:, None], rng.integers(0, 4, size=(n, k))]
    seed_up = seed_up + 0.02 * rng.normal(size=seed_up.shape)
    choice = rng.integers(0, 4, size=(n, k, r))
    other = faces[np.arange(n)[:, None, None], rng.integers(0, 6, size=(n, k, r))]
    settled = np.where((choice == 0)[..., None], seed_up[:, :, None], other)
    settled = np.where((choice == 3)[..., None], rng.normal(size=settled.shape), settled)
    settled = settled + 0.03 * rng.normal(size=settled.shape)
    valid = rng.random((n, k)) > 0.15
    ok = rng.random((n, k, r)) > 0.1
    return seed_up, valid, settled, ok


def test_batched_assignment_matches_rest_rule():
    for seed in range(3):
        seed_up, valid, settled, ok = _cases(seed)
        batched = assign_modes(seed_up, valid, settled, ok, TOLERANCE)
        expected = np.stack([reference(seed_up[i], valid[i], settled[i], ok[i], TOLERANCE) for i in range(len(ok))])
        np.testing.assert_array_equal(batched, expected)
        assert (expected >= 13).any() and (expected == -1).any()


def test_mode_table_defining_release():
    ids = np.array([[[0, 14], [0, 1], [13, 13], [-1, 1]]])  # one object, 4 seeds x 2 releases
    mode_id, source = mode_table(ids)
    np.testing.assert_array_equal(mode_id, [[0, 1, 13, 14]])
    # mode 0: seed 0's own release 0; mode 1: seed 1's own release 1; new modes: first in release-major order.
    np.testing.assert_array_equal(source, [[[0, 0], [1, 1], [2, 0], [0, 1]]])

"""Rest-mode bookkeeping of the rest-pose validation, batched over objects (simulator-free, numpy).

:func:`assign_modes` is ``rest_rule.assign_modes`` for every object at once: the loops run over the fixed seed slots
and releases, never over objects. :func:`mode_table` picks each object's present modes and their defining releases as
validate_dataset_rest_poses.py does; :func:`pose_geometry` is its bottom / top / footprint of an orientation.
"""
from __future__ import annotations

import numpy as np

from manipulation.tasks.kestrel.core.targets.rest_rule import DATASET_SEED_SLOTS


def _last_max(c: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row of ``c`` (N, J): the LAST index of the maximum among the ``ok`` entries (rest_rule's ``c >= best_cos``
    update keeps the later of equal candidates) and whether any entry is ok."""
    masked = np.where(ok, c, -np.inf)
    last = masked.shape[1] - 1 - np.argmax(masked[:, ::-1], axis=1)
    return last, ok.any(1)


def assign_modes(seed_up: np.ndarray, seed_valid: np.ndarray, settled_up: np.ndarray, settled_ok: np.ndarray,
                 tolerance_rad: float) -> np.ndarray:
    """``rest_rule.assign_modes`` of N objects at once: ``seed_up`` (N, K, 3), ``seed_valid`` (N, K), ``settled_up``
    (N, K, R, 3), ``settled_ok`` (N, K, R) -> (N, K, R) int64 mode IDs (-1: no rest)."""
    N, K, R = settled_ok.shape
    cos_tol = np.cos(tolerance_rad)
    with np.errstate(invalid="ignore", divide="ignore"):  # unsettled releases (zero vectors) are masked out below
        seed_up = seed_up / np.linalg.norm(seed_up, axis=-1, keepdims=True)
        settled_up = settled_up / np.linalg.norm(settled_up, axis=-1, keepdims=True)
    live = seed_valid[:, :, None] & settled_ok
    own = live & (np.einsum("nkrd,nkd->nkr", settled_up, seed_up) >= cos_tol)
    ids = np.where(own, np.arange(K)[None, :, None], -1)
    kept = own.any(2)  # (N, K): seeds whose own release kept their face
    new_modes = np.zeros((N, K * R, 3))
    new_count = np.zeros(N, np.int64)
    rows = np.arange(N)
    for k in range(K):  # seed slots and releases in rest_rule's order
        for r in range(R):
            todo = live[:, k, r] & (ids[:, k, r] < 0)
            u = settled_up[:, k, r]
            c_kept = np.einsum("nd,njd->nj", u, seed_up)
            best_kept, any_kept = _last_max(c_kept, kept & (c_kept >= cos_tol))
            c_new = np.einsum("nd,nmd->nm", u, new_modes)
            best_new, any_new = _last_max(c_new, (np.arange(K * R)[None] < new_count[:, None]) & (c_new >= cos_tol))
            fresh = todo & ~any_kept & ~any_new
            new_modes[rows[fresh], new_count[fresh]] = u[fresh]
            chosen = np.where(any_kept, best_kept, np.where(any_new, DATASET_SEED_SLOTS + best_new,
                                                            DATASET_SEED_SLOTS + new_count))
            ids[:, k, r] = np.where(todo, chosen, ids[:, k, r])
            new_count += fresh
    return ids


def mode_table(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each object's present modes in ascending ID order and their defining release (the seed's own release first,
    otherwise the first release in release-then-seed order), as validate_dataset_rest_poses.py stores them.

    Returns ``mode_id`` (N, M) (-1 padded) and ``mode_source`` (N, M, 2) (seed, release; -1 padded)."""
    N, K, R = ids.shape
    top = max(int(ids.max()) + 1, 1)
    present = np.zeros((N, top), bool)
    n_idx, k_idx, r_idx = np.nonzero(ids >= 0)
    present[n_idx, ids[n_idx, k_idx, r_idx]] = True
    width = max(int(present.sum(1).max()), 1)
    order = np.argsort(~present, axis=1, kind="stable")[:, :width]  # present IDs first, ascending
    mode_id = np.where(np.take_along_axis(present, order, 1), order, -1)
    # Rank of each (k, r) for the defining-release choice: own seed first, then release-major order.
    rank = np.arange(R)[None, :] * K + np.arange(K)[:, None]  # (K, R)
    match = ids[:, None] == mode_id[:, :, None, None]  # (N, M, K, R)
    own = match & (np.arange(K)[None, None, :, None] == mode_id[:, :, None, None])
    score = np.where(own, rank, np.where(match, K * R + rank, 2 * K * R))
    best = score.reshape(N, width, -1).argmin(-1)
    source = np.stack([best // R, best % R], -1)
    return mode_id, np.where((mode_id >= 0)[..., None], source, -1)


def pose_geometry(points: np.ndarray, quats: np.ndarray) -> np.ndarray:
    """Per object orientation: [bottom depth below the origin, top above it, footprint radius about it] [m], from
    the object's collider points ``points`` (N, P, 3) and orientations ``quats`` (N, M, 4) x y z w -> (N, M, 3)."""
    q = np.asarray(quats, dtype=np.float64)
    u, w = q[..., None, :3], q[..., None, 3:4]
    p = np.broadcast_to(points[:, None], q.shape[:-1] + points.shape[1:])
    t = 2.0 * np.cross(u, p)
    rotated = p + w * t + np.cross(u, t)
    return np.stack([-rotated[..., 2].min(-1), rotated[..., 2].max(-1),
                     np.linalg.norm(rotated[..., :2], axis=-1).max(-1)], axis=-1)

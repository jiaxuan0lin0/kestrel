"""Signed distances to watertight triangle meshes with Warp (winding-number sign, exact closest point)."""
from __future__ import annotations

import numpy as np
import warp as wp

_NO_HIT = 1.0e10


@wp.kernel
def _signed_distance_kernel(
    mesh: wp.uint64,
    points: wp.array(dtype=wp.vec3),
    max_distance: float,
    out: wp.array(dtype=float),
):
    i = wp.tid()
    p = points[i]
    query = wp.mesh_query_point_sign_winding_number(mesh, p, max_distance, 2.0, 0.5)
    if query.result:
        closest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        out[i] = query.sign * wp.length(p - closest)
    else:
        out[i] = _NO_HIT


def signed_distance(
    vertices: np.ndarray,
    faces: np.ndarray,
    points: np.ndarray,
    *,
    device: str = "cuda:0",
    max_distance: float = 100.0,
) -> np.ndarray:
    """Signed distance of each point to a closed mesh: negative inside, positive outside.

    Args:
        vertices: Mesh vertices, shape (V, 3).
        faces: Triangle vertex indices, shape (F, 3).
        points: Query points, shape (Q, 3), in the unit of ``vertices``.
        device: Warp device.
        max_distance: Search radius; every query must find the surface within it.

    Returns:
        Signed distances, shape (Q,), float32.
    """
    wp.init()
    mesh = wp.Mesh(
        points=wp.array(np.asarray(vertices, dtype=np.float32), dtype=wp.vec3, device=device),
        indices=wp.array(np.asarray(faces, dtype=np.int32).reshape(-1), dtype=wp.int32, device=device),
    )
    query = wp.array(np.asarray(points, dtype=np.float32), dtype=wp.vec3, device=device)
    out = wp.empty(len(points), dtype=float, device=device)
    wp.launch(_signed_distance_kernel, dim=len(points), inputs=[mesh.id, query, float(max_distance), out], device=device)
    result = out.numpy()
    if not np.isfinite(result).all() or (np.abs(result) >= _NO_HIT).any():
        raise RuntimeError("A query found no surface within max_distance.")
    return result


__all__ = ["signed_distance"]

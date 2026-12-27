"""Convert a bracket design's PhysX export into the project's adapter file (fr3_h22_geometry.HAND_MOUNT.adapter).

    python scripts/kestrel/convert_fr3_adapter.py --physx <design>_physx.npz [--mass <design>_mass.json] \
        [--output assets/robots/fr3_h22/<adapter>.npz]

The output holds what the composed USD (build_fr3_h22_asset.py), the reset IK's clearance and self collision
(fr3_kinematics) and the reference hand's rigid tool (reference_depth, derive_arm_starts) read: ``pieces`` (the convex
collider pieces' names), per piece ``<name>_vertices_link8_m`` (V, 3) float64 and ``<name>_triangles`` (F, 3) int32
(the outward hull triangles), and the merged body's ``mass_kg``, ``com_link8_m`` (3,) and
``inertia_about_com_link8_kg_m2`` (3, 3) - all in FR3 link8's frame [m, kg].

The design file gives every piece as ``<name>_vertices_link8_m`` / ``<name>_triangles`` (the piece names in
``pieces``); its mass properties are taken from it when it carries them, else from ``--mass`` (the design's mass
record: ``merged_mass_kg``, ``com_link8_m``, ``inertia_about_com_link8_kgm2``).

PhysX cooks a GPU convex hull with at most 64 vertices and 64 polygons; a piece beyond that would be cooked into a
smaller hull than the one the IK checks. Such a piece is replaced by an enclosing hull within the limits: the piece's
face planes (coplanar triangles merged), dropping one plane at a time - the one whose removal grows the hull the
least (the largest distance of a new vertex outside the piece's planes) - until the remaining planes' intersection has
at most 64 vertices. Every reduced piece contains its original; its growth is printed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection

ROOT = Path(__file__).resolve().parents[2]
PHYSX_HULL_LIMIT = 64
# Coplanar triangles of a hull share one plane: their normals within 1e-6 and offsets within 1e-9 m.
NORMAL_TOLERANCE = 1.0e-6
OFFSET_TOLERANCE_M = 1.0e-9


def hull_planes(vertices: np.ndarray) -> np.ndarray:
    """The hull's distinct face planes (P, 4): unit outward normal n and offset d with n . x <= d inside."""
    hull = ConvexHull(vertices)
    planes = np.concatenate([hull.equations[:, :3], -hull.equations[:, 3:]], axis=1)
    distinct = []
    for plane in planes:
        if not any(np.abs(plane[:3] - other[:3]).max() < NORMAL_TOLERANCE
                   and abs(plane[3] - other[3]) < OFFSET_TOLERANCE_M for other in distinct):
            distinct.append(plane)
    return np.array(distinct)


def plane_vertices(planes: np.ndarray, interior: np.ndarray) -> np.ndarray | None:
    """The vertices of the intersection of the half-spaces ``planes`` around ``interior``, or None if unbounded."""
    try:
        points = HalfspaceIntersection(np.concatenate([planes[:, :3], -planes[:, 3:]], axis=1), interior).intersections
    except Exception:
        return None
    if not np.isfinite(points).all() or np.abs(points).max() > 10.0:
        return None
    return points[ConvexHull(points).vertices]


def reduce_piece(vertices: np.ndarray) -> tuple[np.ndarray, float]:
    """An enclosing convex hull of ``vertices`` within PHYSX_HULL_LIMIT vertices and polygons (the piece itself if it
    fits) and its growth [m]: the largest distance of a reduced vertex outside the piece's planes."""
    vertices = vertices[ConvexHull(vertices).vertices]
    planes = hull_planes(vertices)
    if len(vertices) <= PHYSX_HULL_LIMIT and len(planes) <= PHYSX_HULL_LIMIT:
        return vertices, 0.0
    interior = vertices.mean(axis=0)
    kept = planes
    current = vertices
    while len(current) > PHYSX_HULL_LIMIT or len(kept) > PHYSX_HULL_LIMIT:
        best = None
        for index in range(len(kept)):
            candidate = plane_vertices(np.delete(kept, index, axis=0), interior)
            if candidate is None:
                continue
            growth = float(np.max(candidate @ planes[:, :3].T - planes[:, 3]).clip(min=0.0))
            if best is None or growth < best[0]:
                best = (growth, index, candidate)
        if best is None:
            raise ValueError("No face plane can be dropped without an unbounded hull.")
        kept = np.delete(kept, best[1], axis=0)
        current = best[2]
    growth = float(np.max(current @ planes[:, :3].T - planes[:, 3]).clip(min=0.0))
    return current, growth


def outward_triangles(vertices: np.ndarray) -> np.ndarray:
    """The hull triangles of ``vertices`` (every one a hull vertex), counter-clockwise seen from outside."""
    hull = ConvexHull(vertices)
    if len(hull.vertices) != len(vertices):
        raise ValueError("A piece has vertices inside its hull.")
    triangles = hull.simplices.copy()
    for k, (a, b, c) in enumerate(triangles):
        if np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a]) @ hull.equations[k, :3] < 0.0:
            triangles[k] = (a, c, b)
    return triangles.astype(np.int32)


def convert(physx: Path, mass: Path | None, output: Path) -> None:
    with np.load(physx, allow_pickle=False) as data:
        names = [str(name) for name in data["pieces"]]
        pieces = {name: np.asarray(data[f"{name}_vertices_link8_m"], dtype=np.float64) for name in names}
        properties = {key: np.asarray(data[key], dtype=np.float64) for key in
                      ("mass_kg", "com_link8_m", "inertia_about_com_link8_kg_m2") if key in data.files}
    if len(properties) < 3:
        if mass is None:
            raise ValueError(f"{physx} carries no mass properties: give the design's mass record (--mass).")
        record = json.loads(mass.read_text())
        properties = {"mass_kg": np.asarray(record["merged_mass_kg"], dtype=np.float64),
                      "com_link8_m": np.asarray(record["com_link8_m"], dtype=np.float64),
                      "inertia_about_com_link8_kg_m2": np.asarray(record["inertia_about_com_link8_kgm2"],
                                                                  dtype=np.float64)}
    arrays = {"pieces": np.array(names)}
    for name in names:
        vertices, growth = reduce_piece(pieces[name])
        arrays[f"{name}_vertices_link8_m"] = vertices
        arrays[f"{name}_triangles"] = outward_triangles(vertices)
        print(f"[ADAPTER] {name}: {len(pieces[name])} -> {len(vertices)} vertices, {len(hull_planes(vertices))} "
              f"planes, growth {growth * 1e3:.3f} mm", flush=True)
    arrays.update(properties)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **arrays)
    inertia = properties["inertia_about_com_link8_kg_m2"]
    print(f"[ADAPTER] wrote {output}: {len(names)} pieces, {float(properties['mass_kg']) * 1e3:.3f} g, COM "
          f"{np.round(properties['com_link8_m'] * 1e3, 3).tolist()} mm, inertia about the COM (xx, yy, zz, xy, xz, yz) "
          f"{np.round(np.array([inertia[0, 0], inertia[1, 1], inertia[2, 2], inertia[0, 1], inertia[0, 2], inertia[1, 2]]) * 1e5, 3).tolist()} "
          f"x 1e-5 kg m^2", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--physx", type=Path, required=True)
    parser.add_argument("--mass", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "assets" / "robots" / "fr3_h22" / "fr3_w01_pla_p4_s2_notie_adapter.npz")
    args = parser.parse_args()
    convert(args.physx, args.mass, args.output)


if __name__ == "__main__":
    main()

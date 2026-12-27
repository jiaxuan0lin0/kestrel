"""One-off transfer (Newton port, 2026-12-18) of the reviewed pad labels onto the Newton pad hulls: the palmar
annotation (assets/robots/h22_wave/contact_surfaces/palmar_contact_surfaces.json) schema 2 -> 3.

Schema 2 kept each pad binding's geometry from the old elastomer STL (the PhysX asset's cooked pad hull), mapped into
the DP frame through the official URDF's fixed pad joint. The Newton physics collides with the official
high-fidelity MJCF's pad hull instead (assets/robots/h22_hifi_newton: ``piece_05x_right_<finger>_elastomer_elastomer_000``
under ``right_<finger>_DP``, identity local transform): the same pad hull (congruent: same vertices up to a rigid
motion), placed up to 0.64 mm away. Schema 3 puts each pad binding on that hull:

- geometry: the hull's own vertices and triangles (DP frame; each triangle wound outward); each triangle's polygon is
  the convex-hull facet it lies on (Qhull's facet plane, outward normal; coplanar triangles share one polygon), which
  the loaders read as the triangle's outward normal;
- labels ride with the pad surface: the least-squares rigid motion of the corresponding vertices (old -> new) is
  undone, each new triangle carries area-weighted samples (a fixed barycentric grid), a sample takes the label of the
  closest old triangle whose normal agrees with the new triangle's (dot > 0, the classifier's compatibility), and the
  triangle takes the area-majority label of its samples.

The DP rigid shells already are the Newton DP hulls (0 mm) and stay, as does every other binding, the bindings'
``surface`` field and their order (a DP's rigid shell, then its pad: the patch tables' triangle ids rely on it). The
script prints the checks (rigid offset, per-label areas, plane residuals, surface distances, the matching in the DP
frame for comparison) and refuses a transfer in which a new triangle straddles two old labels, an old polygon (the
reviewed selection unit) carries its label onto no new triangle, or a label's area changes.

    python scripts/kestrel/transfer_pad_labels_to_newton_hulls.py [--out PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
ANNOTATION = ROOT / "assets/robots/h22_wave/contact_surfaces/palmar_contact_surfaces.json"
ASSET = ROOT / "assets" / "robots" / "h22_hifi_newton" / "right_h22_wave_high_res_MITmode.usda"
TOOL = "scripts/kestrel/transfer_pad_labels_to_newton_hulls.py"
LABELS = ("palmar", "dorsal", "side", "unknown")
ACCEPTED = ("palmar", "side")
GRID = 16  # samples per triangle: GRID**2 equal-area sub-triangles, one at each centroid
# Relative change of a label's area: the hulls are congruent; only the triangulation of the old cooked polygons merged
# across up to 2.2 deg differs (a second-order area change: measured <= 1.1e-6).
AREA_TOLERANCE = 1.0e-5
FACET_RESIDUAL_MAX_M = 1.0e-9


def pad_hulls(asset: Path = ASSET) -> dict[str, tuple[np.ndarray, np.ndarray, str]]:
    """Per finger: the Newton pad hull's (points (V, 3) float64, triangles (F, 3) int64, prim path) in its DP body's
    frame; refuses anything but one triangle mesh per DP."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(asset))
    cache = UsdGeom.XformCache()
    hulls = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        finger = next((f for f in FINGERS if f"right_{f}_elastomer_elastomer" in prim.GetName()), None)
        if finger is None:
            continue
        if finger in hulls:
            raise ValueError(f"More than one pad hull of the {finger}.")
        body = prim.GetParent()
        while body and body.GetName() != f"right_{finger}_DP":
            body = body.GetParent()
        if not body:
            raise ValueError(f"{prim.GetPath()} is not under right_{finger}_DP.")
        mesh = UsdGeom.Mesh(prim)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        if (counts != 3).any():
            raise ValueError(f"{prim.GetPath()}: expected a triangle mesh.")
        relative = (np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
                    @ np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(body), dtype=np.float64)))
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        points = points @ relative[:3, :3] + relative[3, :3]  # USD row-vector convention
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64).reshape(-1, 3)
        hulls[finger] = (points, faces, str(prim.GetPath()))
    if set(hulls) != set(FINGERS):
        raise ValueError(f"Pad hulls found for {sorted(hulls)} only.")
    return hulls


def hull_polygons(points: np.ndarray, faces: np.ndarray):
    """(faces wound outward (F, 3), polygon id per face (F,), polygon planes (P, 4) [n, d] with n . x + d = 0 and n the
    outward unit normal, max facet residual [m]): each face's polygon is the convex-hull facet all its corners lie on
    (Qhull merges coplanar facets; its triangles of one facet share the plane)."""
    from scipy.spatial import ConvexHull

    hull = ConvexHull(points)
    if len(np.unique(hull.simplices)) != len(points):
        raise ValueError("A pad mesh vertex lies inside its convex hull.")
    planes, inverse = np.unique(hull.equations, axis=0, return_inverse=True)
    corners = points[faces]
    residual = np.abs(np.einsum("fcj,pj->fcp", corners, planes[:, :3]) + planes[None, None, :, 3]).max(1)
    polygon = residual.argmin(1)
    worst = float(residual[np.arange(len(faces)), polygon].max())
    if worst > FACET_RESIDUAL_MAX_M:
        raise ValueError(f"A face lies on no convex-hull facet (residual {worst:.3e} m).")
    # The mesh covers the hull exactly: the area per facet equals Qhull's.
    area = triangle_areas(corners)
    hull_area = np.bincount(inverse.ravel(), weights=triangle_areas(points[hull.simplices]), minlength=len(planes))
    if not np.allclose(np.bincount(polygon, weights=area, minlength=len(planes)), hull_area, rtol=0, atol=1e-12):
        raise ValueError("The pad mesh does not cover its convex hull facet by facet.")
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    flip = np.einsum("fj,fj->f", normal, planes[polygon, :3]) < 0
    faces = np.where(flip[:, None], faces[:, [0, 2, 1]], faces)
    used, polygon = np.unique(polygon, return_inverse=True)
    return faces, polygon, planes[used], worst


def triangle_areas(triangles: np.ndarray) -> np.ndarray:
    return 0.5 * np.linalg.norm(np.cross(triangles[..., 1, :] - triangles[..., 0, :],
                                         triangles[..., 2, :] - triangles[..., 0, :]), axis=-1)


def grid_samples(triangles: np.ndarray, grid: int = GRID):
    """(samples (F, grid**2, 3), weights (F, grid**2)): the centroids of each triangle's grid**2 equal-area
    sub-triangles, each weighted with its area."""
    i, j = np.meshgrid(np.arange(grid), np.arange(grid), indexing="ij")
    keep = i + j < grid
    up = np.stack([(i[keep] + 1 / 3), (j[keep] + 1 / 3)], -1) / grid
    i2, j2 = i[i + j < grid - 1], j[i + j < grid - 1]
    down = np.stack([(i2 + 2 / 3), (j2 + 2 / 3)], -1) / grid
    uv = np.concatenate([up, down])
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    samples = a[:, None] + uv[None, :, :1] * (b - a)[:, None] + uv[None, :, 1:] * (c - a)[:, None]
    weights = np.repeat(triangle_areas(triangles)[:, None] / len(uv), len(uv), axis=1)
    return samples, weights


def point_triangle_distances(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Distances (N, M) of every point (N, 3) to every triangle (M, 3, 3): faces, edges and vertices."""
    p = points[:, None]
    a, b, c = triangles[None, :, 0], triangles[None, :, 1], triangles[None, :, 2]
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    plane = p - (((p - a) * normal).sum(-1) / (normal * normal).sum(-1))[..., None] * normal
    v = plane - a
    aa, bb, cc = (ab * ab).sum(-1), (ab * ac).sum(-1), (ac * ac).sum(-1)
    ad, cd = (v * ab).sum(-1), (v * ac).sum(-1)
    den = aa * cc - bb * bb
    u, w = (cc * ad - bb * cd) / den, (aa * cd - bb * ad) / den
    inside = (u >= 0) & (w >= 0) & (u + w <= 1)
    squared = [np.where(inside, ((p - plane) ** 2).sum(-1), np.inf)]
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        t = np.clip(((p - start) * edge).sum(-1) / (edge * edge).sum(-1), 0.0, 1.0)
        squared.append(((p - (start + t[..., None] * edge)) ** 2).sum(-1))
    return np.sqrt(np.min(squared, axis=0))


def rigid_fit(old: np.ndarray, new: np.ndarray):
    """(correspondence old vertex -> new vertex (V,), rotation (3, 3), translation (3,), RMS residual [m]): nearest
    vertices (refused unless one-to-one), then the least-squares rigid motion (Kabsch) old -> new."""
    match = np.linalg.norm(old[:, None] - new[None], axis=-1).argmin(1)
    if len(old) != len(new) or len(np.unique(match)) != len(new):
        raise ValueError("The old and new pad vertices do not correspond one to one.")
    target = new[match]
    mo, mn = old.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((old - mo).T @ (target - mn))
    rotation = (u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt).T
    translation = mn - rotation @ mo
    residual = float(np.sqrt((((old @ rotation.T + translation) - target) ** 2).sum(-1).mean()))
    return match, rotation, translation, residual


def vote(triangles, normals, o_triangles, o_normals, o_labels):
    """Per new face (triangles (F, 3, 3), outward normals (F, 3)): (label (F,), share of its area under that label
    (F,), the old face of each grid sample (F, S), the samples' weights (F, S), their distances to it (F, S)) - each
    sample takes the closest old triangle whose normal agrees (dot > 0)."""
    samples, weights = grid_samples(triangles)
    distance = point_triangle_distances(samples.reshape(-1, 3), o_triangles).reshape(len(triangles), -1,
                                                                                    len(o_triangles))
    distance = np.where(((normals @ o_normals.T) > 0.0)[:, None, :], distance, np.inf)
    source = distance.argmin(-1)
    votes = np.stack([(weights * (o_labels[source] == label)).sum(1) for label in LABELS], 1)
    return (np.asarray(LABELS)[votes.argmax(1)], votes.max(1) / votes.sum(1), source, weights,
            np.take_along_axis(distance, source[..., None], -1)[..., 0])


def transfer(old_record: dict, points: np.ndarray, faces: np.ndarray, prim: str, finger: str):
    """(the schema-3 pad record, its check report) of one finger.

    The two hulls are congruent (the same pad, placed differently on the DP): the labels ride with the pad surface, so
    the new faces are matched in the old pad's placement (the least-squares rigid motion of the corresponding
    vertices undone). Matched in the DP frame instead, the 0.4-0.6 mm offset would slide the label boundaries over
    the faces (reported as ``dp_frame_match``)."""
    o_vertices = np.asarray(old_record["vertices_local"], dtype=np.float64)
    o_faces = np.asarray(old_record["faces"], dtype=np.int64)
    o_planes = {int(p["id"]): np.asarray(p["plane"], dtype=np.float64) for p in old_record["polygons"]}
    o_polygon = np.asarray(old_record["face_polygon_ids"], dtype=np.int64)
    o_normals = np.stack([o_planes[int(i)][:3] for i in o_polygon])
    o_normals /= np.linalg.norm(o_normals, axis=1, keepdims=True)
    o_labels = np.asarray(old_record["face_labels"])
    o_triangles = o_vertices[o_faces]
    o_area = triangle_areas(o_triangles)

    faces, polygon, planes, facet_residual = hull_polygons(points, faces)
    triangles = points[faces]
    area = triangle_areas(triangles)
    normals = planes[polygon, :3]
    match, rotation, translation, fit_rms = rigid_fit(o_vertices, points)
    # x_old = R^T (x_new - t), row vectors: (x - t) @ R.
    labels, share, source, weights, sample_distance = vote((triangles - translation) @ rotation, normals @ rotation,
                                                          o_triangles, o_normals, o_labels)
    dp_labels, dp_share, _, _, dp_distance = vote(triangles, normals, o_triangles, o_normals, o_labels)

    report = {"finger": finger, "prim": prim, "faces_old_new": [len(o_faces), len(faces)],
              "polygons_old_new": [len(o_planes), len(planes)]}
    angle = np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
    report["rigid_offset"] = {"translation_mm": (translation * 1e3).round(4).tolist(),
                              "centroid_shift_mm": round(float(np.linalg.norm(points.mean(0) - o_vertices.mean(0))) * 1e3, 4),
                              "rotation_deg": round(float(angle), 5), "fit_rms_um": round(fit_rms * 1e6, 5),
                              "vertex_displacement_max_mm": round(float(np.linalg.norm(points[match] - o_vertices,
                                                                                      axis=1).max()) * 1e3, 4)}
    # Old faces with an identical new face (the rest: old cooked polygons triangulated differently).
    same = (np.sort(match[o_faces], 1)[:, None] == np.sort(faces, 1)[None]).all(-1)  # (old F, new F)
    report["old_faces_with_an_identical_new_face"] = int((same.sum(1) == 1).sum())
    old_area = {label: float(o_area[o_labels == label].sum()) for label in LABELS}
    new_area = {label: float(area[labels == label].sum()) for label in LABELS}
    present = [label for label in LABELS if old_area[label] or new_area[label]]
    report["area_mm2_old_new"] = {label: [round(old_area[label] * 1e6, 4), round(new_area[label] * 1e6, 4)]
                                  for label in present}
    report["area_relative_change_max"] = float(max(abs(new_area[k] - old_area[k]) / max(old_area[k], 1e-12)
                                                   for k in present))
    report["accepted_faces_old_new"] = [int(np.isin(o_labels, ACCEPTED).sum()), int(np.isin(labels, ACCEPTED).sum())]
    report["palmar_faces_old_new"] = [int((o_labels == "palmar").sum()), int((labels == "palmar").sum())]
    # Every old (cooked) polygon - the reviewed selection unit - is the area-majority source of a new face that carries
    # its label.
    by_polygon = np.zeros((len(faces), len(o_planes)))
    np.add.at(by_polygon, (np.repeat(np.arange(len(faces)), source.shape[1]), o_polygon[source].ravel()),
              weights.ravel())
    majority = by_polygon.argmax(1)
    polygon_label = {int(p): label for p, label in zip(o_polygon, o_labels)}
    covered = np.zeros(len(o_planes), dtype=bool)
    covered[majority[labels == np.asarray([polygon_label[int(p)] for p in majority])]] = True
    report["old_polygons_without_a_new_face"] = np.flatnonzero(~covered).tolist()
    report["straddling_faces"] = int((share < 1.0 - 1e-9).sum())
    report["new_unknown_faces"] = int((labels == "unknown").sum())
    report["registered_sample_distance_mm_max"] = round(float(sample_distance.max()) * 1e3, 4)
    o_samples, _ = grid_samples(o_triangles)
    report["surface_distance_old_to_new_mm_max"] = round(float(
        point_triangle_distances(o_samples.reshape(-1, 3), triangles).min(1).max()) * 1e3, 4)
    report["surface_distance_new_to_old_mm_max"] = round(float(dp_distance.max()) * 1e3, 4)
    report["dp_frame_match"] = {"faces_labelled_differently": int((dp_labels != labels).sum()),
                                "straddling_faces": int((dp_share < 1.0 - 1e-9).sum()),
                                "palmar_area_change_mm2": round(float(area[dp_labels == "palmar"].sum()
                                                                      - old_area["palmar"]) * 1e6, 3)}
    report["plane_residual_m_max"] = float(facet_residual)
    own = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    own /= np.linalg.norm(own, axis=1, keepdims=True)
    o_own = np.cross(o_triangles[:, 1] - o_triangles[:, 0], o_triangles[:, 2] - o_triangles[:, 0])
    o_own /= np.linalg.norm(o_own, axis=1, keepdims=True)
    report["face_vs_polygon_normal_deg_max_old_new"] = [
        round(float(np.degrees(np.arccos(np.clip(np.einsum("fj,fj->f", a, b), -1, 1))).max()), 4)
        for a, b in ((o_own, o_normals), (own, normals))]
    report["outward_from_vertex_mean_min_m"] = float(np.einsum("fj,fj->f", normals, triangles.mean(1) - points.mean(0)).min())

    if (report["old_polygons_without_a_new_face"] or report["straddling_faces"]
            or report["new_unknown_faces"] > int((o_labels == "unknown").sum())
            or report["area_relative_change_max"] > AREA_TOLERANCE or report["outward_from_vertex_mean_min_m"] <= 0):
        raise ValueError(f"The {finger} pad labels do not transfer cleanly: {report}")

    record = {
        "geometry_frame": (f"right_{finger}_DP body frame: the Newton pad hull (official high-fidelity MJCF, identity "
                           "local transform under the DP), the physics' pad collider"),
        "source": {"asset": str(ASSET.relative_to(ROOT)), "prim": prim},
        "label_source": {"tool": TOOL, "from_mesh": old_record["source"]["mesh"],
                         "rule": ("the schema-2 pad's labels carried with the congruent pad surface: per new triangle "
                                  "the area-majority label of its grid samples, each the label of the closest "
                                  "normal-compatible (dot > 0) old triangle after undoing the old -> new rigid offset"),
                         "rigid_offset_mm": report["rigid_offset"]["vertex_displacement_max_mm"]},
        "vertices_local": points.tolist(),
        "faces": faces.tolist(),
        "face_labels": labels.tolist(),
        "face_polygon_ids": polygon.tolist(),
        "polygons": [{"id": k, "plane": plane.tolist()} for k, plane in enumerate(planes)],
    }
    return record, report


def convert(raw: bytes, hulls) -> tuple[dict, list[dict]]:
    data = json.loads(raw)
    if data["schema_version"] != 2:
        raise ValueError("Expected the schema-2 annotation.")
    pads = {(b["body_name"]): b["mesh"] for b in data["bodies"] if b["surface"] == "pad"}
    meshes, reports = dict(data["meshes"]), []
    for finger in FINGERS:
        name = pads[f"right_{finger}_DP"]
        points, faces, prim = hulls[finger]
        meshes[name], report = transfer(data["meshes"][name], points, faces, prim, finger)
        reports.append(report)
    converted = {
        "schema_version": 3,
        "annotation_method": data["annotation_method"],
        "source_annotation_sha256": data["source_annotation_sha256"],
        "pad_geometry": {"tool": TOOL, "schema_2_sha256": hashlib.sha256(raw).hexdigest(),
                         "asset": str(ASSET.relative_to(ROOT)),
                         "rule": ("each pad binding on the Newton pad hull of its DP (vertices, triangles, hull facet "
                                  "planes); labels transferred from the schema-2 pad (old elastomer STL hull)")},
        "finger_order": data["finger_order"],
        "bodies": data["bodies"],
        "meshes": meshes,
    }
    return converted, reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--schema2-annotation", type=Path, default=ANNOTATION,
                        help="the schema-2 annotation (default: the repository's)")
    parser.add_argument("--out", type=Path, default=ANNOTATION, help="where to write schema 3 (default: in place)")
    args = parser.parse_args(argv)
    raw = args.schema2_annotation.read_bytes()
    converted, reports = convert(raw, pad_hulls())
    for report in reports:
        print(json.dumps(report))
    text = json.dumps(converted, separators=(",", ":"), allow_nan=False)
    args.out.write_text(text)
    print(f"annotation schema 2 {hashlib.sha256(raw).hexdigest()} -> schema 3 "
          f"{hashlib.sha256(text.encode()).hexdigest()} ({args.out})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

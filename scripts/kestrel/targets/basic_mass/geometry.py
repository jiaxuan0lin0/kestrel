"""Read only the basic target set, resolve source keys, and export millimetre STL for slicing."""

import csv
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("W", ROOT.parents[4])) / "datasets"
TS = DATA / "newton_port_20261218/target_sets/h22_basic_restmodes-3d27883da4e9"
SOURCE = DATA / "h22_basic_hifi"
GEOM = DATA / "h22_basic_mass/geometry"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def objects():
    source = read(SOURCE / "entries.csv")
    targets = json.loads((TS / "target_set.json").read_text())["payload"]["objects"]
    index = {
        r["object_name"] + "_s" + format(float(r["obj_scale"]), ".2f"): r
        for r in source
    }
    if not (
        len(source) == len(index) == len(targets) == 200
        and set(index) == {t["object_key"] for t in targets}
    ):
        raise ValueError("Expected the 200 unique basic mesh and scale keys")
    return [(t, index[t["object_key"]]) for t in targets]


def mesh(t):
    name = t["scene_profile"]["source_object_name"]
    with np.load(GEOM / (name + ".npz"), allow_pickle=False) as f:
        return f["visual_points"].astype("f8") * (1000 * t["scale"]), f[
            "visual_faces"
        ].astype(int)


def stl(path, v, faces):
    tri = v[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    data = np.zeros(
        len(tri), dtype=[("normal", "<3f"), ("tri", "<f4", (3, 3)), ("pad", "<u2")]
    )
    data["normal"] = normal / np.maximum(
        np.linalg.norm(normal, axis=1, keepdims=True), 1e-12
    )
    data["tri"] = tri
    with path.open("wb") as f:
        f.write(bytes(80) + len(tri).to_bytes(4, "little"))
        data.tofile(f)


def build():
    scratch = Path(os.environ["TMPM"]) / "stl"
    scratch.mkdir(parents=True, exist_ok=True)
    grasps = read(SOURCE / "grasps.csv")
    assert len(grasps) == 4000
    inside = Counter(r["entry"] for r in grasps if int(r["fingers_inside_cavity"]))
    result = []
    for i, (t, meta) in enumerate(objects()):
        name = t["scene_profile"]["source_object_name"]
        assert name == meta["object_name"] and t["slot"] == i
        v, f = mesh(t)
        a, b, c = v[f].transpose(1, 0, 2)
        vol = abs(np.einsum("ij,ij->", a, np.cross(b, c)) / 6e3)
        assert np.isclose(vol, t["volume_m3"] * 1e6, rtol=2e-5), (
            i,
            vol,
            t["volume_m3"],
        )
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 200.0
        hull = ConvexHull(v)
        poses = t["scene_profile"]["usable_rest_quaternions_xyzw"]
        R = Rotation.from_quat(poses).as_matrix()
        k = np.argmin(np.ptp(v @ R[:, 2].T, axis=0))
        w = v @ R[k].T
        stl(scratch / f"{i:03}.stl", w - w.min(0), f)
        hi = min(500.0, 2.7 * vol)
        lo = min(0.3 * vol, hi / 3)
        result.append(
            {
                "slot": i,
                "entry": int(meta["entry"]),
                "object_key": t["object_key"],
                "category": meta["category"],
                "source": meta["mesh_source"],
                "length_mm": round(float(meta["longest_side_cm"]) * 10, 2),
                "x_mm": round(np.ptp(v[:, 0]), 3),
                "y_mm": round(np.ptp(v[:, 1]), 3),
                "z_mm": round(np.ptp(v[:, 2]), 3),
                "volume_cc": round(vol, 6),
                "area_cm2": round(area, 5),
                "hull_area_cm2": round(hull.area / 100, 4),
                "fill": round(vol * 1000 / hull.volume, 6),
                "area_hull_ratio": round(100 * area / hull.area, 6),
                "cavity_grasps": inside[meta["entry"]],
                "print_pose_index": int(k),
                "print_height_mm": round(np.ptp(w[:, 2]), 3),
                "old_nom_g": round(1000 * t["mass_kg"], 4),
                "old_min_g": round(lo, 4),
                "old_max_g": round(hi, 4),
                "old_mean_g": round((lo + hi) / 2, 4),
            }
        )
    assert len({r["entry"] for r in result}) == 200
    write(ROOT / "geometry.csv", result)
    print(
        len(result),
        "records",
        len({r["object_key"].rsplit("_s", 1)[0] for r in result}),
        "meshes",
    )


if __name__ == "__main__":
    build()

"""Build the pack that the detour labels read (train/detour): the grasps of one shard, and the meshes and distance grids of
its objects. The objects keep their numbers in the object library."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from manipulation.object_names import object_key


def cloud(path, scale, rng):
    with np.load(path) as mesh:
        v = (mesh["visual_points"].astype(np.float32) * np.float32(scale)).astype(np.float64)
        f = mesh["visual_faces"].astype(np.int64)
    cross = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    tri = rng.choice(len(f), 8192, p=area / area.sum())
    s = np.sqrt(rng.random(8192))
    t = rng.random(8192)
    p = (1 - s)[:, None] * v[f[tri, 0]] + (s * (1 - t))[:, None] * v[f[tri, 1]] + (s * t)[:, None] * v[f[tri, 2]]
    n = cross[tri] / np.maximum(np.linalg.norm(cross[tri], axis=1, keepdims=True), 1e-12)
    return {"p": p.astype(np.float32), "n": n.astype(np.float32), "v": v.astype(np.float32), "f": f.astype(np.int32)}


def build(dataset, out, assets, grids):
    manifest = json.loads((assets / "manifest.json").read_text())
    pairs = {(p["object_name"], float(np.float32(p["scale"]))) for p in manifest["pairs"]}
    keys = sorted(pairs, key=lambda x: object_key(*x))
    slots = {pair: i for i, pair in enumerate(keys)}
    if sorted(dataset.glob("shard_*.npz")) != [dataset / "shard_000.npz"]:
        raise ValueError(f"Expected one shard, shard_000.npz, in {dataset}")
    with np.load(dataset / "shard_000.npz") as data:
        names = data["object_name"]
        entries = [
            (str(names[i]), float(np.float32(s))) for i, s in zip(data["object_index"], data["obj_scale"], strict=True)
        ]
        if not set(entries) <= pairs or not data["done"].all():
            raise ValueError("The object library must have every object of the shard, and every grasp must be done")
        (out / "out/sdf").mkdir(parents=True)
        np.savez(
            out / "targets.npz",
            tid=900_000_001 + np.arange(len(entries), dtype=np.int64),
            obj=np.array([slots[e] for e in entries], np.int64),
            palm_p=data["palm_position_object_m"].astype(np.float64),
            palm_q=data["palm_quaternion_object_xyzw"].astype(np.float64),
            q=data["hand_qpos_grasp_rad"].astype(np.float64),
        )
    rng = np.random.default_rng(0)
    used = set(entries)
    for slot, (name, scale) in enumerate(keys):
        if (name, scale) not in used:
            continue
        grid = grids / f"{object_key(name, scale)}.npz"
        (out / f"out/sdf/obj{slot}_15.npz").symlink_to(grid.resolve(strict=True))
        np.savez(out / f"cloud_{slot}.npz", **cloud(assets / "geometry" / f"{name}.npz", scale, rng))
    print(f"Packed {len(entries)} grasps on {len(used)} objects")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--assets", type=Path, required=True, help="the object library: manifest.json, geometry/")
    parser.add_argument("--grids", type=Path, required=True, help="the distance grids (build_sdf.py's sdf/)")
    build(**vars(parser.parse_args()))

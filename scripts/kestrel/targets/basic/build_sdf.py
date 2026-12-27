"""Build the 1.5 mm winding-number grids and links for the Newton bead table.

    python build_sdf.py ASSETS OUTPUT [--workers N]                                every grid
    python build_sdf.py ASSETS OUTPUT --previous SDF_DIR --base GEOMETRY_DIR       only what is new

ASSETS holds manifest.json and geometry/ (build_assets.py). OUTPUT gets sdf/<object>_s<scale>.npz (sd: float32 metres,
negative inside; lo: the first cell's centre) and pack/out/sdf/obj<slot>_15.npz, links in slot order. CPU only. The
published grids need Warp 1.20 or later: older versions pick other closest faces at equal distance.
"""

import argparse
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parents[2] / "task" / "way")]

from manipulation.object_names import object_key  # noqa: E402

VOXEL_M, MARGIN_M, CHUNK = 0.0015, 0.07, 2_000_000


def object_grid(geometry, scale):
    """The signed distance to the visual mesh x float32 scale at lo + i 1.5 mm, over the mesh's box and 7 cm round it."""
    from wayfield import mesh_sdf, wmesh

    with np.load(geometry, allow_pickle=False) as arrays:
        vertices = arrays["visual_points"].astype(np.float32) * np.float32(scale)
        faces = arrays["visual_faces"].astype(np.int32)
    mesh = wmesh(vertices, faces)
    lo = vertices.min(0) - MARGIN_M
    shape = np.ceil((vertices.max(0) + MARGIN_M - lo) / VOXEL_M).astype(int) + 1
    cells = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1).reshape(-1, 3)
    sd = np.concatenate([mesh_sdf(mesh, lo + cells[start:start + CHUNK] * VOXEL_M)
                         for start in range(0, len(cells), CHUNK)]).reshape(shape).astype(np.float32)
    return sd, lo.astype(np.float64)


def make_grid(job):
    source, scale, path = job
    sd, lo = object_grid(source, scale)
    if not np.isfinite(sd).all() or not sd.min() < 0 < sd.max():
        raise ValueError(f"Invalid SDF for {source}")
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, sd=sd, lo=lo)
    temp.replace(path)
    return path.name, sd.shape


def build(assets, output, workers, previous, base):
    if (previous is None) != (base is None):
        raise SystemExit("--previous and --base go together")
    manifest = json.loads((assets / "manifest.json").read_text())
    pairs = sorted(manifest["pairs"], key=lambda p: object_key(p["object_name"], p["scale"]))
    grids = output / "sdf"
    pack = output / "pack" / "out" / "sdf"
    for folder in (grids, pack):
        folder.mkdir(parents=True)
    jobs = []
    for slot, pair in enumerate(pairs):
        name, scale = pair["object_name"], float(np.float32(pair["scale"]))
        geometry = assets / "geometry" / f"{name}.npz"
        path = grids / f"{object_key(name, scale)}.npz"
        same = False
        if previous is not None and (previous / path.name).exists():
            with np.load(geometry) as g, np.load(base / geometry.name) as old:
                same = all(np.array_equal(g[k], old[k]) for k in ("visual_points", "visual_faces"))
        if same:
            shutil.copyfile(previous / path.name, path)
        else:
            jobs.append((geometry, scale, path))
        (pack / f"obj{slot}_15.npz").symlink_to(Path("../../../sdf") / path.name)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, shape in pool.map(make_grid, jobs):
            print(name, shape, flush=True)
    print(f"{len(jobs)} new grids and {len(pairs) - len(jobs)} reused")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous", type=Path, help="grids to copy where mesh and size are unchanged")
    parser.add_argument("--base", type=Path, help="the geometry directory the previous grids were built from")
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    args = parser.parse_args()
    build(args.assets, args.output, args.workers, args.previous, args.base)

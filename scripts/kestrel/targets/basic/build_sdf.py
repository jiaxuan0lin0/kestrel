"""Build the 1.5 mm winding-number grids and links for the Newton bead table.

    python build_sdf.py ASSETS OUTPUT [--workers N]                                every grid
    python build_sdf.py ASSETS OUTPUT --previous SDF_DIR --base GEOMETRY_DIR       only what is new

ASSETS holds manifest.json and geometry/ (build_assets.py). OUTPUT gets sdf/<object>_s<scale>.npz (sd: float32 metres,
negative inside; lo: the first cell's centre) and pack/out/sdf/obj<slot>_15.npz, links in slot order. CPU only: the
distances come from native/src/mesh.rs, on every CPU the process may use. Inside is where the generalized winding number
is above 0.5, so open meshes work too. Several processes, on one or more machines, may share one OUTPUT (claims.py).
"""

import argparse
import contextlib
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import kestrel_native
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from manipulation.object_names import object_key  # noqa: E402
from scripts.kestrel.claims import claim  # noqa: E402

VOXEL_M, MARGIN_M, FAR_M = 0.0015, 0.07, 0.5


def object_grid(geometry, scale):
    """The signed distance to the visual mesh x float32 scale at lo + i 1.5 mm, over the mesh's box + 7 cm round it."""
    with np.load(geometry, allow_pickle=False) as arrays:
        vertices = arrays["visual_points"].astype(np.float32) * np.float32(scale)
        faces = arrays["visual_faces"].astype(np.int32)
    lo = (vertices.min(0) - MARGIN_M).astype(np.float64)
    shape = np.ceil((vertices.max(0) + MARGIN_M - lo) / VOXEL_M).astype(int) + 1
    sd = kestrel_native.signed_grid(vertices, faces, lo.tolist(), shape.tolist(), VOXEL_M, FAR_M).reshape(shape)
    return sd, lo


def make_grid(job):
    source, scale, path = job
    if path.exists() or not claim(path.parents[1], path.name):
        return
    sd, lo = object_grid(source, scale)
    if not np.isfinite(sd).all() or not sd.min() < 0 < sd.max():
        raise ValueError(f"Invalid SDF for {source}")
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, sd=sd, lo=lo)
    temp.replace(path)
    print(path.name, sd.shape, flush=True)


def build(assets, output, previous, base):
    if (previous is None) != (base is None):
        raise SystemExit("--previous and --base go together")
    manifest = json.loads((assets / "manifest.json").read_text())
    pairs = sorted(manifest["pairs"], key=lambda p: object_key(p["object_name"], p["scale"]))
    grids = output / "sdf"
    pack = output / "pack" / "out" / "sdf"
    for folder in (grids, pack):
        folder.mkdir(parents=True, exist_ok=True)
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
        with contextlib.suppress(FileExistsError):
            (pack / f"obj{slot}_15.npz").symlink_to(Path("../../../sdf") / path.name)
    with ThreadPoolExecutor(2) as pool:  # the distances are parallel themselves; the second grid fills the writing time
        list(pool.map(make_grid, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous", type=Path, help="grids to copy where mesh and size are unchanged")
    parser.add_argument("--base", type=Path, help="the geometry directory the previous grids were built from")
    args = parser.parse_args()
    build(args.assets, args.output, args.previous, args.base)

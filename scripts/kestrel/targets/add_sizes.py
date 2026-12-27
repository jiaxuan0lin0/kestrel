"""Write an object library with every object also at larger or smaller sizes.

    python scripts/kestrel/targets/add_sizes.py OBJECTS OUTPUT --factors 0.8 0.9 1 1.1 1.2

OBJECTS has manifest.json, usd/, geometry/, surface_clouds.npz and point_token_table.npz; the last three are per object at
scale 1 and are copied. An object of mass m at factor f weighs m f^3, at most OBJECT_MASS_MAX_KG; its centre of mass scales
with f, its inertia with its mass and f^2.
"""

import argparse
import hashlib
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from manipulation.object_names import scale_text  # noqa: E402
from manipulation.tasks.kestrel.core.scene.object_mass_properties import OBJECT_MASS_MAX_KG  # noqa: E402

SHARED = ("geometry", "surface_clouds.npz", "point_token_table.npz")


def resize(job: tuple[Path, Path, dict, float]) -> dict:
    """The manifest row of ``row`` at ``factor`` times its size; writes its USD."""
    source, output, row, factor = job
    old = source / row["usd"]
    if hashlib.sha256(old.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"{old} is not the file of the manifest")
    if factor == 1.0:
        new = output / row["usd"]
        new.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(old, new)
        return row
    scale = float(np.float32(row["scale"] * factor))
    relative = Path("usd") / f"s{scale_text(scale)}" / f"{row['object_name']}.usd"
    new = output / relative
    new.parent.mkdir(parents=True, exist_ok=True)
    original = Usd.Stage.Open(str(old))  # its layer lives as long as the stage
    original.GetRootLayer().Export(str(new))
    stage = Usd.Stage.Open(str(new))
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            (op,) = UsdGeom.Xformable(prim).GetOrderedXformOps()
            if op.GetOpName() != "xformOp:scale":
                raise ValueError(f"{old}: {prim.GetPath()} has {op.GetOpName()}, expected its scale alone")
            op.Set(Gf.Vec3f(scale, scale, scale))
    size = scale / row["scale"]
    power = {"mass_kg": 3, "solid_mass_kg": 3, "nominal_450_kg": 3, "center_of_mass_m": 1, "inertia_kg_m2": 5,
             "diagonal_inertia_kg_m2": 5}
    made = row | {key: (np.asarray(row[key]) * size ** n).tolist() for key, n in power.items() if key in row}
    if made["mass_kg"] > OBJECT_MASS_MAX_KG:
        lighter = OBJECT_MASS_MAX_KG / made["mass_kg"]
        made |= {"mass_kg": OBJECT_MASS_MAX_KG, "capped": True}
        made |= {key: (np.asarray(made[key]) * lighter).tolist() for key in ("inertia_kg_m2", "diagonal_inertia_kg_m2")}
    body = UsdPhysics.MassAPI(stage.GetDefaultPrim())
    body.GetMassAttr().Set(made["mass_kg"])
    body.GetCenterOfMassAttr().Set(Gf.Vec3f(*made["center_of_mass_m"]))
    body.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*made["diagonal_inertia_kg_m2"]))
    stage.GetRootLayer().Save()
    return made | {"scale": scale, "usd": str(relative), "parent_sha256": row["sha256"], "size_factor": factor,
                   "sha256": hashlib.sha256(new.read_bytes()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("objects", type=Path)
    parser.add_argument("output", type=Path, help="a new folder")
    parser.add_argument("--factors", type=float, nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    manifest = json.loads((args.objects / "manifest.json").read_text())
    jobs = [(args.objects, args.output, row, factor) for row in manifest["pairs"] for factor in args.factors]
    with ProcessPoolExecutor(args.workers) as pool:
        pairs = list(pool.map(resize, jobs, chunksize=8))
    if len({(row["object_name"], row["usd"]) for row in pairs}) != len(jobs):
        raise ValueError("Two sizes of an object are equal")
    for name in SHARED:
        path = args.objects / name
        (shutil.copytree if path.is_dir() else shutil.copyfile)(path, args.output / name)
    (args.output / "manifest.json").write_text(
        json.dumps(manifest | {"pairs": pairs, "size_factors": args.factors}, indent=1, allow_nan=False) + "\n")
    print(f"{len(pairs)} objects at a size: {args.output}")


if __name__ == "__main__":
    main()

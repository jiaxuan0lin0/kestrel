"""Give the basic objects the masses of the real or printed props: the object library that training uses.

    python scripts/kestrel/targets/basic/set_prop_masses.py V2 OUTPUT

V2 is the output of build_assets.py, whose masses are estimated from the volume. OUTPUT gets the same meshes, centres of
mass and principal axes; the mass is ``props.base_g`` of the mass plan (mass.base_plan) and the inertia scales with it.
``solid_mass_kg`` in the manifest stays the volume times 450 kg/m^3.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdPhysics

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from manipulation.object_names import object_key  # noqa: E402
from scripts.kestrel.targets.basic.mass import base_plan  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_objects(source: Path, output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Build in an empty directory: {output}")
    manifest = json.loads((source / "manifest.json").read_text())
    props = {key: entry["props"] for key, entry in base_plan()["objects"].items()}
    shutil.copytree(source / "geometry", output / "geometry")
    for name in ("surface_clouds.npz", "point_token_table.npz"):
        shutil.copyfile(source / name, output / name)
    for row in manifest["pairs"]:
        prop = props[object_key(row["object_name"], row["scale"])]
        old, new = source / row["usd"], output / row["usd"]
        if sha(old) != row["sha256"]:
            raise ValueError(f"{old} is not the file of the manifest")
        mass = prop["base_g"] / 1000.0
        factor = mass / row["mass_kg"]
        row.update(nominal_450_kg=row["mass_kg"], mass_kg=mass, parent_sha256=row["sha256"],
                   source="basic_repair_props", capped=bool(prop["over_cap"]),
                   **{k: (np.asarray(row[k]) * factor).tolist() for k in ("diagonal_inertia_kg_m2", "inertia_kg_m2")})
        new.parent.mkdir(parents=True, exist_ok=True)
        original = Usd.Stage.Open(str(old))
        original.GetRootLayer().Export(str(new))
        stage = Usd.Stage.Open(str(new))
        body = UsdPhysics.MassAPI(stage.GetPrimAtPath("/Object"))
        body.GetMassAttr().Set(mass)
        body.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*row["diagonal_inertia_kg_m2"]))
        stage.GetRootLayer().Save()
        row["sha256"] = sha(new)
    manifest.update(mass_rule="props.base_g / 1000; centre of mass and inertia per kg of the visual mesh. "
                              "solid_mass_kg: the volume of the visual mesh times 450 kg/m^3.",
                    asset_variant="props.base_g", source_v2_manifest_sha256=sha(source / "manifest.json"))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=1, allow_nan=False) + "\n")
    print(f"{len(manifest['pairs'])} objects: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, metavar="V2")
    parser.add_argument("output", type=Path, metavar="OUTPUT")
    args = parser.parse_args()
    write_objects(args.source, args.output)

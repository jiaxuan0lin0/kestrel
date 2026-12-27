"""Bind the basic mass priors and refreshed print estimates to a new target set. The plan always lists the whole object
library, under the library's object numbers."""

import json
from pathlib import Path

from manipulation.object_names import object_key
from scripts.kestrel.targets.basic_mass.build_plan import profile

ROOT = Path(__file__).resolve().parents[4]
PATCH = ROOT / "assets/objects/basic/repairs.json"
BASE = Path(__file__).resolve().parents[1] / "basic_mass/mass_plan.json"
BASE_SIZES = PATCH.with_name("base_sizes.json")


def base_plan():
    """The mass plan, with the objects of base_sizes.json at their base size and its mass."""
    plan = json.loads(BASE.read_text())
    base = json.loads(BASE_SIZES.read_text())
    objects = {}
    for key, obj in plan["objects"].items():
        if key in base:
            mass = profile(base[key]["mass_g"])
            key = object_key(key.rsplit("_s", 1)[0], base[key]["scale"])
            obj = obj | {"anchor_key": key, "props": mass, "pla": mass}
        objects[key] = obj
    return plan | {"objects": objects}


def sized_plan(plan, pairs):
    """``plan`` for a library that holds its objects at several sizes (add_sizes.py): every object at a size has the mass
    of the base size times the cube of the size factor, and its number in the library."""
    base = {}
    for key, obj in plan["objects"].items():
        name, scale = key.rsplit("_s", 1)
        base.setdefault(name, []).append((float(scale), obj))
    objects = {}
    for pair in pairs:
        factor = pair.get("size_factor", 1)  # add_sizes.py copies the base size unchanged
        obj = next(o for scale, o in base[pair["object_name"]] if abs(scale * factor / pair["scale"] - 1) < 1e-5)
        masses = {use: profile(obj[use]["raw_g"] * factor**3) for use in ("props", "pla")}
        objects[object_key(pair["object_name"], pair["scale"])] = obj | masses
    return plan | {"objects": {key: objects[key] | {"slot": slot} for slot, key in enumerate(sorted(objects))}}


def write_plan(target_set, assets):
    repairs = json.loads(PATCH.read_text())
    manifest = json.loads((assets / "manifest.json").read_text())
    if manifest.get("repairs_sha256") != repairs["repairs_sha256"]:
        raise ValueError("These print estimates require the basic v2 repairs")
    plan = base_plan()
    for key, obj in plan["objects"].items():
        slot = obj["slot"]
        spec = repairs["objects"].get(key.rsplit("_s", 1)[0])
        if spec and spec["visual"]:
            if spec["slot"] != slot:
                raise ValueError(f"Print mass is for a different scale of {key}")
            obj["pla"] = profile(spec["pla_g"])
        if slot == 69:
            obj["assumption"] = "带盖塑料壶"
        if slot in (67, 76, 167):
            obj["assumption"] = "带盖轻质塑料锅道具含柄"
    if manifest.get("size_factors", [1]) != [1]:
        plan = sized_plan(plan, manifest["pairs"])
    if unknown := {obj["object_key"] for obj in target_set.metadata["objects"]} - set(plan["objects"]):
        raise ValueError(f"No mass prior for {sorted(unknown)}")

    plan.update(target_set_digest=target_set.digest, repairs_sha256=repairs["repairs_sha256"])
    path = target_set.path.with_name(target_set.path.name + ".mass_plan.json")
    content = json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != content:
            raise FileExistsError(f"Conflicting mass plan at {path}")
    else:
        with path.open("x") as stream:
            stream.write(content)
    return path

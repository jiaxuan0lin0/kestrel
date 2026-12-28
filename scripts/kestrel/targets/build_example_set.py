"""Cut a small target set with all its inputs out of a published one: the ``example`` set, a separate small
download (train/fetch_data.py --example). Every value is the published set's; only rows of other targets, grasps and objects are left out.

    python scripts/kestrel/targets/build_example_set.py --objects ddg_gd_cucumber_poisson_000_s0.08 \
        ddg_gd_lemon_poisson_000_s0.05 --grasps 2

The set's directory holds everything: target_set.json, targets.npz, objects/ (USDs, point tokens, distance fields),
shape/ (shape codes and their encoder), object_geometry/ and derived/. A new example digest also goes into core/targets/defaults.py BASIC_DIGESTS,
and its files into train/example_manifest.txt (train/fetch_data.py --example --write-manifest).
Runs on the CPU.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from manipulation.tasks.kestrel.core.data_root import (  # noqa: E402
    DATA_ROOT, FROZEN_ENCODER_FILE, shape_table_path)
from manipulation.tasks.kestrel.core.targets import defaults  # noqa: E402
from manipulation.tasks.kestrel.core.targets.authored_mass import AUTHORED_MASS_ROOT  # noqa: E402
from manipulation.tasks.kestrel.core.targets.derived_inputs import write_assembled_header  # noqa: E402
from manipulation.tasks.kestrel.core.targets.stored_arrays import map_stored_npz, write_stored_npz  # noqa: E402
from manipulation.tasks.kestrel.core.targets.target_set import (  # noqa: E402
    TargetSet, load, sha256_file)
from manipulation.tasks.kestrel.shape.policy_table import load_table  # noqa: E402

PRODUCER = "scripts/kestrel/targets/build_example_set.py"
# The rope network's tables with one row per grasp and one per object; every other buffer is a weight.
FIELD_GRASP_ROWS = ("core.codes", "core.reference", "core.m.allow", "core.m.rows")
FIELD_OBJECT_ROWS = ("core.m.rad", "core.m.W", *(f"core.m.side.{k}" for k in range(8)))


def spans(first, chosen):
    """(rows of the chosen owners in order, the new offsets) of a column with the offsets ``first``."""
    first = np.asarray(first)
    count = first[chosen + 1] - first[chosen]
    rows = np.concatenate([np.arange(first[k], first[k + 1]) for k in chosen])
    return rows, np.concatenate(([0], np.cumsum(count))).astype(first.dtype)


def places(all_ids, wanted):
    """Each wanted id's row in the ascending ``all_ids``."""
    all_ids, wanted = np.asarray(all_ids), np.asarray(wanted)
    rows = np.searchsorted(all_ids, wanted)
    if not np.array_equal(all_ids[rows], wanted):
        raise ValueError("The published table misses an id of the example")
    return rows


def write_shape_table(source: Path, names, out: Path) -> None:
    """The rows of the objects ``names`` of the shape table ``source``."""
    table, names = load_table(source), list(dict.fromkeys(names))
    rows = [table["names"].index(name) for name in names]
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**table, "names": names, "rotations": table["rotations"].clone(),
                **{key: table[key][rows].clone() for key in ("feature", "centroid_unit", "radius_unit")}}, out)


def write_objects(source: TargetSet, objects, keys, names, out: Path) -> None:
    root = Path(source.asset_roots[AUTHORED_MASS_ROOT])
    for slot in objects:
        for kind, folder in (("usd", "objects"), ("geometry", "object_geometry")):
            target = out / folder / source.object_content(int(slot))[kind]["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source.resolve_asset(int(slot), kind), target)
    with np.load(root / "point_token_table.npz", mmap_mode="r") as table:
        stored = table["names"].tolist()
        rows = [stored.index(name) for name in dict.fromkeys(names)]
        write_stored_npz(out / "objects/point_token_table.npz",
                         {key: table[key] if key == "schema" else table[key][rows] for key in table.files})
    write_shape_table(shape_table_path(root), names, shape_table_path(out / "objects"))
    shutil.copyfile(shape_table_path(root).with_name(FROZEN_ENCODER_FILE),
                    shape_table_path(out / "objects").with_name(FROZEN_ENCODER_FILE))
    grids = map_stored_npz(root / "object_sdf_1p5mm.npz")
    rows = places(grids["object_slot"], objects)
    sizes = np.asarray(grids["shape"])[rows].prod(1)
    starts = np.asarray(grids["offset"])[rows]
    np.savez(out / "objects/object_sdf_1p5mm.npz", format=grids["format"], spacing=grids["spacing"],
             clearance_m=grids["clearance_m"], object_slot=np.arange(len(rows)),
             origin=grids["origin"][rows], shape=grids["shape"][rows], source=np.array(PRODUCER),
             source_sha256=grids["source_sha256"][rows],
             offset=np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64),
             data=np.concatenate([grids["data"][a:a + n] for a, n in zip(starts, sizes)]))


def write_reference(source: Path, targets, digest: str, name: str, out: Path) -> None:
    from manipulation.tasks.kestrel.core.mdp.reference_patches import PATCH_FILE_NAME, PATCH_KIND

    path = out / "reference_contacts.json"
    payload = json.loads((source / path.name).read_text())
    wanted = set(targets.tolist())
    payload.update(target_set=digest, targets=[row for row in payload["targets"] if row["target_id"] in wanted])
    path.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    header = write_assembled_header(path, "derived_input/reference_contact_table", target_set=digest)

    old = map_stored_npz(source / PATCH_FILE_NAME)
    metadata = json.loads(str(old["metadata"]))
    metadata["provenance"].update(target_set=name, target_set_digest=digest)
    metadata["reference_table_digest"] = header.digest
    chosen = places(old["target_ids"], targets)
    rows, row_first = spans(old["row_first"], chosen)
    fingers, finger_first = spans(old["finger_first"], chosen)
    patch, patch_first = spans(old["patch_first"], fingers)
    used, used_first = spans(old["used_first"], fingers)
    arrays = {"metadata": np.array(json.dumps(metadata, sort_keys=True)), "target_ids": targets, "row_first": row_first,
              "finger_first": finger_first, "patch_first": patch_first, "used_first": used_first,
              "patch_local": old["patch_local"][patch], "used_rows": old["used_rows"][used],
              **{key: old[key][rows] for key in ("row_index", "row_finger", "row_body", "row_facing")},
              **{key: old[key][fingers] for key in ("finger_id", "finger_body", "finger_unused")}}
    if set(arrays) != set(old):
        raise ValueError(f"The patch table has other members: {sorted(set(arrays) ^ set(old))}")
    write_stored_npz(out / PATCH_FILE_NAME, arrays)
    write_assembled_header(out / PATCH_FILE_NAME, PATCH_KIND, target_set=digest)


def write_starts(source: Path, targets, keys, digest: str, out: Path) -> None:
    from manipulation.tasks.kestrel.core.mdp import arm_grasp_heights as heights
    from manipulation.tasks.kestrel.core.mdp import arm_starts as starts

    bank = map_stored_npz(source / "settled_poses.npz")
    metadata = json.loads(str(bank["metadata"]))
    metadata.update(target_set=digest, counts={key: metadata["counts"][key] for key in keys},
                    components=[part for part in metadata["components"] if part["member"] in keys])
    poses = out / "settled_poses.npz"
    write_stored_npz(poses, {"metadata": np.array(json.dumps(metadata)),
                             **{f"{key}_quaternion_xyzw": bank[f"{key}_quaternion_xyzw"] for key in keys}})
    write_assembled_header(poses, "derived_input/settled_pose_bank", target_set=digest)

    metadata, entries = starts.read_entries(source / "arm_start_columns.npz", targets.tolist())
    metadata.pop("sources")
    metadata["target_set"] = digest
    for key in ("components", "counts"):
        metadata[key] = {str(target): metadata[key][str(target)] for target in targets.tolist()}
    columns = out / "arm_start_columns.npz"
    starts.write_arm_start_table(columns, entries, metadata)
    header = write_assembled_header(columns, starts.ARM_START_COLUMNS_KIND, target_set=digest)

    metadata, rows = heights.read_rows(source / "arm_grasp_height_columns.npz")
    metadata.update(target_set=digest, arm_start_table_sha256=header.digest,
                    settled_pose_bank_sha256=sha256_file(poses))
    path = out / "arm_grasp_height_columns.npz"
    heights.write_arm_grasp_height_table(path, {int(t): rows[int(t)][0] for t in targets},
                                         {int(t): rows[int(t)][1] for t in targets}, metadata)
    write_assembled_header(path, heights.ARM_GRASP_HEIGHT_KIND, target_set=digest)

    with np.load(source / defaults.NEAR_START_ROWS_FILE) as near:
        chosen = places(near["target_ids"], targets)
        rows, _ = spans(np.concatenate(([0], np.cumsum(near["orientation_count"]))), chosen)
        np.savez(out / defaults.NEAR_START_ROWS_FILE, schema=near["schema"], target_set=np.array(digest),
                 target_ids=targets, orientation_count=near["orientation_count"][chosen], h0=near["h0"][rows],
                 top_row=near["top_row"], levels=near["levels"])


def write_hand_tables(source: Path, targets, grasp_of, grasps, objects, parent: str, digest: str, out: Path) -> None:
    from manipulation.tasks.kestrel.task.guidance import hand_nodes, hand_rope

    name = hand_nodes.TIP_WAY_TABLE_KIND.rpartition("/")[2] + ".npz"
    table = map_stored_npz(source / name)
    rows = places(table["target_ids"], grasps)
    shape, offset = np.asarray(table["shape"])[rows], np.asarray(table["offset"])[rows]
    if not table["has"][rows].all():
        raise ValueError(f"{name} lacks a field of the example's grasps")
    sizes = shape.prod(-1).reshape(-1).astype(np.int64)
    data = [table["data"][a:a + n] for a, n in zip(offset.reshape(-1), sizes)]
    part = {key: table[key][rows] for key in ("target_ids", "has", "origin", "shape", "centre")}
    part["offset"] = (np.cumsum(sizes) - sizes).reshape(offset.shape)
    part["stats"] = table["stats"][np.isin(table["stats"][:, 0], grasps)]
    part["data"] = np.concatenate(data)
    write_stored_npz(out / name, {**table, **part})
    hand_nodes.bind_way_table(digest, out / name)

    folder = out / "hand_rope_field"
    folder.mkdir()
    old = hand_rope.load_lookup(source / folder.name)
    rows = torch.from_numpy(places(old["target_ids"].numpy(), grasps))
    object_rows = torch.from_numpy(places(old["objects"].numpy(), objects))
    local = (old["ob"][rows][:, None] == object_rows).int().argmax(1)
    torch.save({"target_ids": old["target_ids"][rows], "scene_ids": torch.from_numpy(targets),
                "base_indices": torch.from_numpy(places(grasps, grasp_of)), "ref": old["ref"][rows].clone(),
                "objects": torch.arange(len(object_rows)), "ob": local}, folder / "lookup.pt")
    field = torch.jit.load(str(hand_rope.field_files(source / folder.name)["field"]), map_location="cpu")
    chosen = {**dict.fromkeys(FIELD_GRASP_ROWS, rows), **dict.fromkeys(FIELD_OBJECT_ROWS, object_rows)}
    tables = {**dict(field.named_buffers()), **dict(field.named_parameters())}
    rowed = {name for name, value in tables.items() if value.shape[0] in (len(old["target_ids"]), len(old["objects"]))}
    if rowed != {"core.m.ob", *chosen}:
        raise ValueError(f"The rope network has other per-grasp or per-object tables: {sorted(rowed)}")
    for name in ("core.m.ob", *chosen):
        owner = field
        *parents, leaf = name.split(".")
        for parent_name in parents:
            owner = getattr(owner, parent_name)
        value = local if name == "core.m.ob" else tables[name].detach()[chosen[name]].clone()
        if isinstance(tables[name], torch.nn.Parameter):
            value = torch.nn.Parameter(value, requires_grad=False)
        setattr(owner, leaf, value)
    field.save(str(folder / "field.ts"))
    checks = hand_rope.read_checks(source / folder.name)
    checks.update(scene_digest=digest, grasp_digest=parent, grasp=len(grasps), scene=len(targets))
    (folder / "checks.json").write_text(json.dumps({key: checks[key] for key in ("name", "uses_noise", "start", "steps",
        "kappa", "grasp", "scene", "grasp_digest", "scene_digest", "identity")}, indent=2) + "\n")


def build(source: TargetSet, object_keys, grasps_per_object: int, name: str, root: Path) -> Path:
    slots = {source.object_content(k)["object_key"]: k for k in range(len(source.metadata["objects"]))}
    grasp_ids = source.grasp_ids()
    targets, grasps = [], []
    for slot in (slots[key] for key in object_keys):
        own = np.asarray(source.arrays["target_id"])[np.asarray(source.arrays["object_slot"]) == slot]
        first = sorted({grasp_ids[int(t)] for t in own})[:grasps_per_object]
        grasps += first
        targets += [int(t) for t in own if grasp_ids[int(t)] in first]
    targets, grasps = np.sort(np.asarray(targets, np.int64)), np.sort(np.asarray(grasps, np.int64))
    grasp_of = np.asarray([grasp_ids[int(t)] for t in targets])

    selection = source.subset(targets.tolist())
    keys = [item["object_key"] for item in selection.metadata["objects"]]
    names = [item["scene_profile"]["source_object_name"] for item in selection.metadata["objects"]]
    objects = np.asarray([slots[key] for key in keys])
    cut = TargetSet.create(selection.metadata, selection.arrays, provenance=({
        "producer": PRODUCER, "inputs": {"target_set": source.digest},
        "parameters": {"objects": keys, "grasps_per_object": grasps_per_object}},))
    path = root / f"{name}-{cut.digest[:12]}"
    if path.exists():
        raise FileExistsError(path)
    cut.write(path)
    (path / "asset_locations.json").write_text(json.dumps(
        {AUTHORED_MASS_ROOT: "objects", "derived": "object_geometry"}, indent=2) + "\n")
    for folder in ("objects", "object_geometry", "derived"):
        (path / folder).mkdir()
    derived = source.derived_directory
    write_objects(source, objects, keys, names, path)
    write_reference(derived, targets, cut.digest, name, path / "derived")
    write_starts(derived, targets, keys, cut.digest, path / "derived")
    write_hand_tables(derived, targets, grasp_of, grasps, objects, cut.metadata["parent_digest"], cut.digest,
                      path / "derived")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=defaults.KESTREL_TARGET_SET, help="the published target set")
    parser.add_argument("--objects", nargs="+", required=True, help="object keys")
    parser.add_argument("--grasps", type=int, default=2, help="grasps per object (every rest mode of each)")
    parser.add_argument("--name", default="example")
    parser.add_argument("--output-root", type=Path, default=DATA_ROOT / "target_sets")
    args = parser.parse_args()
    path = build(load(args.source), args.objects, args.grasps, args.name, args.output_root)
    print(path, load(path).digest)


if __name__ == "__main__":
    main()

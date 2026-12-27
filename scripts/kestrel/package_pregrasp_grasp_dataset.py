"""Combine the torque and measured-contact datasets without changing array values, recording each object's volume.

Run on a compute node. Source datasets stay intact; the destination appears only
after all 65 shards pass a complete comparison against their source arrays.

Objects carry ``object_volume_m3`` (the v2 watertight visual volume at scale 1; DexCube: the unit cube) instead of the
upstream placeholder ``object_mass_kg`` (0.1 kg for every object): mass = density x object_volume_m3 x obj_scale^3
(core/scene/object_density.py).
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import socket
import tempfile
import time
import zipfile
from zoneinfo import ZoneInfo

import numpy as np


SOURCE_MASS_FIELD = "object_mass_kg"
OBJECT_VOLUME_FIELD = "object_volume_m3"
DEX_CUBE_UNIT_VOLUME_M3 = 1.0


BASE_RENAMES = {"hand_qpos_rad": "hand_qpos_pregrasp_rad"}
CONTACT_FIELDS = {
    "contact_hand_qpos_rad": "hand_qpos_grasp_rad",
    "palm_shift_mm": "palm_shift_mm",
    "done": "done",
    "joint_names": "joint_names",
}
FORBIDDEN = {
    "hand_qpos_rad", "contact_hand_qpos_rad", "hand_qpos_original_rad",
    "hand_qpos_squeezed_rad", "squeeze_command_rad", "hand_qpos_squeeze_command_rad",
}


def object_volumes(v2: Path) -> dict[str, float]:
    """Unit-scale watertight visual volume per object name: the v2 registry's and DexCube's unit cube."""
    with np.load(v2 / "objects.npz", allow_pickle=False) as objects:
        names, volumes = objects["object_name"].tolist(), objects["visual_volume_m3"].astype(np.float64)
    if len(set(names)) != len(names) or not np.isfinite(volumes).all() or (volumes <= 0).any():
        raise ValueError("The v2 registry needs unique names and positive finite volumes")
    return {**dict(zip(names, volumes.tolist())), "dex_cube": DEX_CUBE_UNIT_VOLUME_M3}


def _volume_column(object_names, volumes: dict[str, float], path) -> np.ndarray:
    missing = [name for name in object_names if name not in volumes]
    if missing:
        raise ValueError(f"No volume for {missing[:3]} ({len(missing)} objects): {path}")
    return np.asarray([volumes[name] for name in object_names], dtype=np.float64)


def _write_array(output_zip, name: str, value: np.ndarray) -> None:
    with output_zip.open(name + ".npy", "w", force_zip64=True) as dst:
        np.lib.format.write_array(dst, value, allow_pickle=False)


def _check_volume(output, volumes, path) -> None:
    column = output[OBJECT_VOLUME_FIELD]
    expected = _volume_column(output["object_name"].tolist(), volumes, path)
    if column.dtype != np.float64 or column.shape != expected.shape or not np.array_equal(column, expected):
        raise ValueError(f"Object volumes differ from the registry: {path}")


def merge_shard(base_path: Path, contact_path: Path, output_path: Path, joint_names: list[str],
                volumes: dict[str, float]) -> dict:
    """Copy serialized arrays, rename the two poses, omit the control command and the placeholder mass, add the
    object volumes, then verify."""
    with zipfile.ZipFile(base_path) as base_zip, zipfile.ZipFile(contact_path) as contact_zip:
        with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as output_zip:
            for source_zip, renames in (
                (base_zip, {name.removesuffix(".npy"): BASE_RENAMES.get(name.removesuffix(".npy"), name.removesuffix(".npy"))
                            for name in base_zip.namelist()}),
                (contact_zip, CONTACT_FIELDS),
            ):
                for old, new in renames.items():
                    if old == SOURCE_MASS_FIELD:
                        continue
                    with source_zip.open(old + ".npy") as src, output_zip.open(new + ".npy", "w", force_zip64=True) as dst:
                        shutil.copyfileobj(src, dst, length=1024 * 1024)
            with np.load(base_path, allow_pickle=False) as base:
                _write_array(output_zip, OBJECT_VOLUME_FIELD, _volume_column(base["object_name"].tolist(), volumes, base_path))

    with np.load(base_path, allow_pickle=False) as base, np.load(contact_path, allow_pickle=False) as contact, \
            np.load(output_path, allow_pickle=False) as output:
        expected = {BASE_RENAMES.get(name, name): (base, name) for name in base.files if name != SOURCE_MASS_FIELD}
        if set(expected) & set(CONTACT_FIELDS.values()):
            raise ValueError("Source field collision")
        expected.update({new: (contact, old) for old, new in CONTACT_FIELDS.items()})
        if set(output.files) != set(expected) | {OBJECT_VOLUME_FIELD} or set(output.files) & FORBIDDEN:
            raise ValueError(f"Unexpected output schema: {output_path}")
        for name, (source, old) in expected.items():
            actual, original = output[name], source[old]
            equal_nan = original.dtype.kind in "fc"
            if (actual.dtype != original.dtype or actual.shape != original.shape
                    or not np.array_equal(actual, original, equal_nan=equal_nan)):
                raise ValueError(f"Array values changed: {output_path}:{name}")
        _check_volume(output, volumes, output_path)
        rows = len(output["object_index"])
        if output["joint_names"].tolist() != joint_names:
            raise ValueError(f"Joint order mismatch: {output_path}")
        if output["done"].shape != (rows,) or output["done"].dtype != np.bool_ or not output["done"].all():
            raise ValueError(f"Incomplete shard: {output_path}")
        for name in ("hand_qpos_pregrasp_rad", "hand_qpos_grasp_rad"):
            value = output[name]
            if value.shape != (rows, 22) or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"Invalid hand joints: {output_path}:{name}")
        offsets = output["contact_offset"]
        contacts = len(output["contact_link"])
        if offsets.shape != (rows + 1,) or offsets[0] != 0 or offsets[-1] != contacts or (np.diff(offsets) < 0).any():
            raise ValueError(f"Invalid contact offsets: {output_path}")
        delta = np.degrees(np.abs(output["hand_qpos_grasp_rad"] - output["hand_qpos_pregrasp_rad"]).max(axis=1))
        return {
            "shard": output_path.name, "rows": rows, "fields": len(output.files),
            "all_arrays_equal_to_sources": True, "all_done": True, "all_joint_values_finite": True,
            "largest_joint_change_deg_median": round(float(np.median(delta)), 3),
            "largest_joint_change_deg_p95": round(float(np.percentile(delta, 95)), 3),
        }


VOLUME_META = ("object_volume_m3: each object's watertight visual volume at scale 1 [m^3] (open cavities excluded, sealed "
               "interiors solid; v2 registry visual_volume_m3, DexCube the unit cube); mass = density x object_volume_m3 x "
               "obj_scale^3. Training draws the density per environment (the USDs' own mass is not used).")
VOLUME_README = """Each shard's `object_volume_m3` is the object's watertight visual volume at scale 1 (open cavities excluded,
sealed interiors solid; the v2 registry's `visual_volume_m3`, DexCube the unit cube). An object's mass is
`density x object_volume_m3 x obj_scale^3`; training draws the density per environment (the USDs' own mass is not used).
The upstream placeholder `object_mass_kg` (0.1 kg for every object) is not included."""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2", type=Path, required=True, help="v2 dataset: objects.npz holds the object volumes.")
    parser.add_argument("--base", type=Path)
    parser.add_argument("--contact", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if any(value is None for value in (args.base, args.contact, args.output)):
        parser.error("Packaging needs --base, --contact and --output")
    volumes = object_volumes(args.v2.resolve())
    base, contact, dest = args.base.resolve(), args.contact.resolve(), args.output.resolve()
    if dest.exists():
        raise FileExistsError(dest)
    shard_ids = [f"{index:03d}" for index in range(65)]
    if sorted(path.stem.removeprefix("shard_") for path in base.glob("shard_*.npz")) != shard_ids:
        raise ValueError("Expected all 65 base shards")
    if sorted(path.stem.removeprefix("contact_shard_") for path in contact.glob("contact_shard_*.npz")) != shard_ids:
        raise ValueError("Expected all 65 measured-contact shards")
    meta = json.loads((base / "meta.json").read_text())
    source_summary = json.loads((contact / "contact_summary.json").read_text())
    # Smoke-check the schema with the four DexCube rows before processing the full dataset.
    with tempfile.TemporaryDirectory(prefix="pregrasp-grasp-smoke-") as temp:
        smoke = merge_shard(base / "shard_064.npz", contact / "contact_shard_064.npz",
                            Path(temp) / "shard_064.npz", meta["joint_names"], volumes)
        if smoke["rows"] != 4:
            raise ValueError("Expected four DexCube rows")
    print("[SMOKE_PASS] four DexCube rows; all fields exactly match sources", flush=True)
    stage = dest.with_name(dest.name + ".staging")
    stage.mkdir()
    start = time.monotonic()
    records = []
    for shard in shard_ids:
        record = merge_shard(base / f"shard_{shard}.npz", contact / f"contact_shard_{shard}.npz",
                             stage / f"shard_{shard}.npz", meta["joint_names"], volumes)
        for key in ("rows", "largest_joint_change_deg_median", "largest_joint_change_deg_p95"):
            if record[key] != source_summary[f"shard_{shard}"][key]:
                raise ValueError(f"Summary mismatch: shard {shard}:{key}")
        records.append(record)
        print(f"[SHARD_PASS] {shard}: {record['rows']} rows; {len(records)}/65", flush=True)
    rows = sum(record["rows"] for record in records)
    if rows != 6_365_987:
        raise ValueError(f"Unexpected row count: {rows}")
    meta.update({
        "schema_version": 2, "dataset_name": dest.name, "shards": 65, "grasps": rows,
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "sources": {"pregrasp_and_object_data": str(base), "measured_grasp": str(contact),
                    "upstream": "OWNER/h22_grasp_rows", "upstream_revision": "9d71b646"},
        "hand_pose_fields": {
            "hand_qpos_pregrasp_rad": "Original stored, nominally non-contact hand pose; source hand_qpos_rad, unchanged.",
            "hand_qpos_grasp_rad": "Measured hand pose after squeeze; source contact_hand_qpos_rad, unchanged. Default RL target.",
        },
        "hand_pose_layout": "Both poses are float32 (N, 22) radians in joint_names order. One shared object-relative palm pose.",
        "pose_naming": "pregrasp/grasp are this package's user-defined names, not Dexonomy's original trajectory stage names; no extra opening or pose optimization was applied.",
        "contacts": meta["contacts"] + " These are upstream contacts at the original pregrasp pose, not newly measured grasp contacts.",
        "squeeze": "squeeze_joint_torque_nm is the upstream generation torque at the pregrasp pose. The measured result is hand_qpos_grasp_rad; no position-command array is included.",
        "generation": {"gravity_enabled": False, "object_kinematic": True, "physics_hz": 240,
                       "hand_model": "training H22 rubber hand with training actuators and mechanical stops",
                       "target_ramp_seconds": 0.25, "target_hold_seconds": 0.5},
        "training_target_field": "hand_qpos_grasp_rad",
        "asset_note": "Array package only. Source USDs and validated v2 mass/rest/scale filtering remain separate; see README.md.",
        "volume": VOLUME_META,
    })
    meta.pop("mass", None)
    report = {"status": "PASS", "node": socket.gethostname(), "created_at": meta["created_at"],
              "shards": 65, "rows": rows, "elapsed_seconds": round(time.monotonic() - start, 2),
              "checks": ["every output array equals its source including dtype, shape and row order",
                         "all 65 paired shards", "all rows completed", "finite 22-DOF poses and matching joint order",
                         "contact offsets valid", "per-shard statistics match", "no old pose names or control-command arrays"],
              "per_shard": records}
    (stage / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    (stage / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    shutil.copyfile(contact / "contact_summary.json", stage / "grasp_summary.json")
    shutil.copyfile(contact / "README.md", stage / "SOURCE_CONTACT_README.md")
    (stage / "README.md").write_text(f"""# {dest.name}

Unified on {meta['created_at'][:10]}: **65 shards, {rows:,} grasps**. Every shard contains the original object,
palm-pose, contact and torque arrays together with both hand poses; no cross-directory row join is needed.

| Field | Meaning |
| --- | --- |
| `hand_qpos_pregrasp_rad` | Original nominally non-contact pose, formerly `hand_qpos_rad` |
| `hand_qpos_grasp_rad` | Measured pose after squeeze, formerly `contact_hand_qpos_rad`; default RL target |
| `joint_names` | Joint order shared by both float32 `(N, 22)` pose arrays, radians |
| `done` | Completion flag, true for every row |
| `palm_shift_mm` | Measured floating-base deflection during generation |

Both hand poses retain the same stored object-relative palm pose. No control-command angle array is included.
Other base arrays are unchanged, including `squeeze_joint_torque_nm`. The `contact_*` arrays remain Dexonomy's
upstream contact annotations at the original pose, not new contact measurements of the final pose.
Here pregrasp/grasp are the user's names for these two arrays, not Dexonomy's trajectory-stage nomenclature.
No values were optimized or filtered during packaging. Completion does not certify that every row touches or holds.

```python
import numpy as np
with np.load("shard_000.npz", allow_pickle=False) as shard:
    pregrasp = shard["hand_qpos_pregrasp_rad"]
    grasp = shard["hand_qpos_grasp_rad"]  # RL hand-state target
    palm_position = shard["palm_position_object_m"]
    palm_quaternion = shard["palm_quaternion_object_xyzw"]
```

## Provenance and validation

- Base: `{base}`; measured grasp: `{contact}`; upstream revision `9d71b646`.
- `meta.json`: coordinate, scale, joint and contact conventions and generation conditions.
- `validation.json`: all output arrays compared exactly against sources, all 65 shards and completion flags checked.
- `grasp_summary.json`: original per-shard change statistics.
- `SOURCE_CONTACT_README.md`: historical generation/geometry evidence; its old field names describe the source only.
- Rebuild with `scripts/kestrel/package_pregrasp_grasp_dataset.py --v2 V2 --base BASE --contact CONTACT --output NEW_DIR`
  in the tabletop_task repository, on a compute allocation.

## Simulation assets and applicability

This package includes arrays and metadata, not USD assets. For the recorded hand-contact model, use the v2 object
USDs under `../h22_grasp_rows_v2/usd` and the training H22 hand. DexCube uses the repository's 6 cm cube
at scale 1, corresponding to the dataset unit cube at `obj_scale=0.06`.

{VOLUME_README}

Keep v2's object/scale eligibility and validated rest-pose lookup when training with the v2 scene; its filtered
shard row numbers cannot be joined to this full dataset by row number.

Grasp poses were measured with gravity off and the object fixed; they depend on the hand's actuators and collision
model and allow simulated rubber-pad compression. They are not strict zero-penetration or stable-holding certificates.
Some contacts are dorsal rather than S2-labelled. Existing geometry samples report 94.5-95.3% with at least two
S2 fingers touching at 0.5 mm tolerance. See the source README for the original limitations and generation method.
""")
    stage.rename(dest)
    print(f"[PACKAGE_COMPLETE] {dest}: {rows} rows; validation PASS", flush=True)


if __name__ == "__main__":
    main()

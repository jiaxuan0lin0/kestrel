"""Rebuild the annotation-bound derived tables of TargetSets: re-run after the palmar annotation
(assets/robots/h22_wave/contact_surfaces/palmar_contact_surfaces.json) or a set's reference grasps change.

Per set:

- the reference-contact table (derived/reference_contacts.json, core/targets/reference_contacts.py): re-bound to the
  repository's annotation - its contacts (object-frame points and normals, links, the grasp labels' validation bits)
  are kept, each contact's finger must be the one its link has in the annotation, and ``geometry_sha256`` becomes the
  annotation's;
- the hand-patch table (derived/reference_contact_patches.npz), where the set has one: rebuilt from the re-bound
  table by the v5 producer (core/mdp/reference_patches.py build_for) at the set's reference grasps, in the DP frames.

Both are rebuilt from the source set's own inputs in a fresh staging mirror (every other file a symlink to the source
set; nothing read from an earlier output), validated together by the runtime loaders (the reference table, and the
patch table on that table and the annotation geometry), and only then published together: in place, the two tables
(and their headers) replace the set's files - a symlinked file is replaced by a real one, never written through; with
``--out`` the staged mirror replaces ``--out/<set dir>`` as a whole.

    python scripts/kestrel/rebuild_reference_tables.py SET_DIR [SET_DIR ...] [--out DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from manipulation.tasks.kestrel.core.mdp import reference_patches  # noqa: E402
from manipulation.tasks.kestrel.core.mdp.reference_contact import PATCH_FILE_NAME  # noqa: E402
from manipulation.tasks.kestrel.core.sensing.palmar_contacts import ANNOTATION_PATH  # noqa: E402
from manipulation.tasks.kestrel.core.targets import reference_contacts  # noqa: E402
from manipulation.tasks.kestrel.core.targets.target_set import load as load_target_set  # noqa: E402

TOOL = "scripts/kestrel/rebuild_reference_tables.py"


def mirror(source: Path, out: Path) -> Path:
    """``out`` holding a symlink to every file of the TargetSet ``source`` (its derived/ directory file by file)."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "derived").mkdir(exist_ok=True)
    for directory, target in ((source, out), (source / "derived", out / "derived")):
        for path in directory.iterdir():
            if path.name != "derived" and not os.path.lexists(target / path.name):
                os.symlink(path.resolve(), target / path.name)
    return out


def _replace(path: Path):
    """Remove a derived file and its header before it is rewritten (a symlink is removed, not followed)."""
    for item in (path, Path(f"{path}.header.json")):
        if os.path.lexists(item):
            item.unlink()


def rebind_reference_table(set_dir: Path) -> tuple[str, str]:
    """Re-bind the set's reference table to the annotation; (old, new) sha256 of the table bytes."""
    target_set = load_target_set(set_dir)
    path = target_set.path / "derived" / reference_contacts.FILE_NAME
    payload, _ = reference_contacts.read_reference_table(set_dir)
    old_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    annotation = json.loads(ANNOTATION_PATH.read_text())
    finger_of = {body["body_name"]: int(body["finger_index"]) for body in annotation["bodies"]}
    for entry in payload["targets"]:
        for contact in entry["contacts"]:
            if finger_of.get(contact["link"], -1) != int(contact["finger"]):
                raise ValueError(f"{set_dir.name}: target {entry['target_id']}: the finger of {contact['link']} differs "
                                 "from the annotation's binding.")
    geometry = hashlib.sha256(ANNOTATION_PATH.read_bytes()).hexdigest()
    if payload["geometry_sha256"] == geometry:
        return old_sha, old_sha
    previous = payload["geometry_sha256"]
    payload["geometry_sha256"] = geometry
    header = json.loads(Path(f"{path}.header.json").read_text())
    _replace(path)
    reference_contacts.write_reference_table(target_set, payload, provenance=(*header["provenance"], {
        "producer": TOOL, "inputs": {"source_sha256": old_sha, "annotation": str(ANNOTATION_PATH.relative_to(ROOT))},
        "parameters": {"rule": "contacts kept, each finger checked against the annotation's body binding; "
                               "geometry_sha256 re-bound", "geometry_sha256_was": previous,
                       "geometry_sha256": geometry}}))
    return old_sha, hashlib.sha256(path.read_bytes()).hexdigest()


def rebuild_patch_table(set_dir: Path) -> int:
    """Rebuild the set's patch table with the v5 producer; the number of patch rows."""
    payload = reference_patches.build_for(str(set_dir))
    path = set_dir / "derived" / PATCH_FILE_NAME
    _replace(path)
    reference_patches.write_patch_table(str(set_dir), reference_patches.patch_arrays(payload))
    return sum(len(target["rows"]) for target in payload["targets"])


def validate(set_dir: Path, has_patches: bool) -> None:
    """The staged tables as training reads them: the reference table, and the patch table on that table's header
    digest and the annotation geometry (both bound to the set's digest)."""
    from manipulation.tasks.kestrel.core.mdp.reference_contact import (
        ReferenceDistance, ReferenceTable, load_reference_patches)

    payload, table_digest = reference_contacts.read_reference_table(set_dir)
    distance = ReferenceDistance(ANNOTATION_PATH)
    table = ReferenceTable(payload, distance.body_names)
    if has_patches:
        load_reference_patches(table, distance, table_digest, set_dir)


def publish(staged: Path, destination: Path, in_place: bool) -> None:
    """In place: the staged tables and headers replace the set's files (one rename each, after both validated); else
    the staged mirror replaces ``destination`` as a whole."""
    if in_place:
        for table in (reference_contacts.FILE_NAME, PATCH_FILE_NAME):
            for name in (table, f"{table}.header.json"):
                path = staged / "derived" / name
                if path.is_file() and not path.is_symlink():  # rebuilt (an unchanged table is still the source's link)
                    os.replace(path, destination / "derived" / name)
        return
    previous = None
    if os.path.lexists(destination):
        previous = destination.with_name(f".{destination.name}.previous-{os.getpid()}")
        os.rename(destination, previous)
    os.rename(staged, destination)
    if previous is not None:
        shutil.rmtree(previous)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sets", nargs="+", type=Path, help="TargetSet directories")
    parser.add_argument("--out", type=Path, default=None, help="publish each rebuilt set as --out/<set dir>")
    args = parser.parse_args(argv)
    print(f"annotation {ANNOTATION_PATH.relative_to(ROOT)} sha256 {hashlib.sha256(ANNOTATION_PATH.read_bytes()).hexdigest()}")
    for source in args.sets:
        source = source.resolve()
        destination = source if args.out is None else args.out.resolve() / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        # The staging set keeps the set's directory name (the patch table's provenance names the set by it).
        staging_root = Path(tempfile.mkdtemp(prefix=f".{source.name}.staging-", dir=destination.parent))
        try:
            staged = mirror(source, staging_root / source.name)
            start = time.time()
            has_patches = os.path.lexists(staged / "derived" / PATCH_FILE_NAME)
            old, new = rebind_reference_table(staged)
            rows = rebuild_patch_table(staged) if has_patches else None
            validate(staged, has_patches)
            publish(staged, destination, in_place=args.out is None)
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)
        print(f"{destination}: reference table {old[:12]} -> {new[:12]}; patch rows {rows} ({time.time() - start:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

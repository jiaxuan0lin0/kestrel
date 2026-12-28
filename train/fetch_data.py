"""Download the training data and check it against data_manifest.txt.

    python train/fetch_data.py --repo OWNER/NAME              download what is missing, then check every file
    python train/fetch_data.py --repo OWNER/NAME --example    only the example target set (23 MB): try the installation
    python train/fetch_data.py --repo OWNER/NAME --source     only what train/prepare.sh makes the training data from
    python train/fetch_data.py --repo OWNER/NAME --prepared   the same with the finished steps of our target set tabletop
    python train/fetch_data.py                                check only

OWNER/NAME is a dataset repository on Hugging Face. The files go to the data directory: KESTREL_DATA, or data/ in this
repository. A manifest (data_, example_, source_ or prepared_manifest.txt) holds the sha256, size and path of every file, so the
content is fixed whatever the revision.
An existing file that differs from it is reported, never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manipulation.tasks.kestrel.core.data_root import DATA_ROOT, ENVIRONMENT  # noqa: E402

MANIFEST = Path(__file__).with_name("data_manifest.txt")
EXAMPLE_MANIFEST = Path(__file__).with_name("example_manifest.txt")
SOURCE_MANIFEST = Path(__file__).with_name("source_manifest.txt")
PREPARED_MANIFEST = Path(__file__).with_name("prepared_manifest.txt")
# The original object library, the surface points of its objects, the source grasps, and the objects' shape codes, which
# replace step 3.
SOURCES = ("datasets/object_library/**/*", "datasets/object_surface_points/point_token_table.npz",
           "datasets/source_grasps/shard_000.npz", "datasets/source_grasps/meta.json",
           "datasets/source_grasps/tested.csv", "shape/frozen_shape_encoder_v3.pt")
# The results of the finished steps of the target set tabletop (train/prepare.sh --name tabletop --list).
PREPARED = ("objects/*.*", "objects/geometry/*", "objects/usd/**/*", "object_geometry/**/*", "shape/shape_orientations.pt",
            "target_sets/tabletop*", "target_sets/tabletop*/*", "prepare/tabletop/targets.json",
            "prepare/tabletop/grasps/**/*", "tables/e7fced454dff/**/*")
# The default target set's derived tables.
TABLES = ("settled_poses.npz", "arm_start_columns.npz", "arm_grasp_height_columns.npz", "reference_contacts.json",
          "reference_contact_patches.npz", "hand_tip_way_table.npz")


class File(NamedTuple):
    sha256: str
    size: int
    path: str


def read_manifest(path: Path) -> list[File]:
    rows = (line.split(maxsplit=2) for line in path.read_text().splitlines())
    return [File(sha256, int(size), name) for sha256, size, name in rows]


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare(files: list[File], root: Path, *, content: bool) -> tuple[list[File], list[File]]:
    """The files that are missing and those that differ, by size or (``content``) by size and sha256."""
    def state(file):
        path = root / file.path
        if not path.is_file():
            return "missing"
        same = path.stat().st_size == file.size and (not content or sha256_file(path) == file.sha256)
        return "same" if same else "different"

    with ThreadPoolExecutor() as pool:
        states = list(pool.map(state, files))
    return tuple([file for file, value in zip(files, states) if value == name] for name in ("missing", "different"))


def names(files: list[File]) -> str:
    return "\n  ".join(["", *(file.path for file in files[:10]), *(["..."] if len(files) > 10 else [])])


def fetch(files: list[File], root: Path, repo: str | None, revision: str) -> None:
    missing, different = compare(files, root, content=False)
    if different:
        raise SystemExit(f"{len(different)} files in {root} have another size than the manifest says. Remove them and run "
                         f"this again:{names(different)}")
    if missing and repo:
        from huggingface_hub import snapshot_download  # part of the environment; only a download needs it

        print(f"Downloading {len(missing)} files ({sum(file.size for file in missing) / 1e9:.2f} GB) to {root}", flush=True)
        snapshot_download(repo_id=repo, repo_type="dataset", revision=revision, local_dir=root,
                          allow_patterns=[file.path for file in missing])
    print(f"Checking {len(files)} files ({sum(file.size for file in files) / 1e9:.2f} GB) in {root}", flush=True)
    missing, different = compare(files, root, content=True)
    problems = [f"{len(part)} files {text}:{names(part)}" for part, text in (
        (missing, "are missing"), (different, "differ from the manifest")) if part]
    if problems:
        raise SystemExit("\n".join(problems) + ("" if repo else "\nDownload the missing files with --repo OWNER/NAME."))
    print("All files are complete.")


def training_files() -> list[str]:
    """What a run of the default target set reads from the data directory (the manifest's paths)."""
    from manipulation.tasks.kestrel.core.data_root import FROZEN_ENCODER_FILE, shape_table_path, stored
    from manipulation.tasks.kestrel.core.targets.defaults import (
        KESTREL_TARGET_SET, HAND_ROPE_FIELD_FILES, NEAR_START_ROWS_FILE, BASIC_HAND_TABLES)
    from manipulation.tasks.kestrel.core.targets.target_set import load

    target_set = load(KESTREL_TARGET_SET)
    tables = target_set.derived_directory
    field = tables / BASIC_HAND_TABLES["hand_rope_field_path"]
    objects = Path(target_set.asset_roots["v3_mass"])
    paths = [Path(target_set.asset_roots[spec["root"]]) / spec["path"]
             for item in target_set.metadata["objects"] for spec in (item["usd"], item["geometry"])]
    shapes = shape_table_path(objects)
    paths += [objects / name for name in ("point_token_table.npz", "object_sdf_1p5mm.npz")]
    paths += [shapes, shapes.with_name(FROZEN_ENCODER_FILE)]
    paths += [tables / (name + suffix) for name in TABLES for suffix in ("", ".header.json")]
    paths += [field / name for name in HAND_ROPE_FIELD_FILES.values()] + [tables / NEAR_START_ROWS_FILE]
    return sorted(stored(path).removeprefix(f"${ENVIRONMENT}/") for path in paths)


def example_files() -> list[str]:
    """The files of the example target set, which holds all its inputs (its manifest's paths)."""
    from manipulation.tasks.kestrel.core.targets.defaults import EXAMPLE_TARGET_SET, BASIC_DIGESTS

    folder = DATA_ROOT / "target_sets" / f"{EXAMPLE_TARGET_SET}-{BASIC_DIGESTS[EXAMPLE_TARGET_SET][:12]}"
    return sorted(path.relative_to(DATA_ROOT).as_posix() for path in folder.rglob("*") if path.is_file())


def source_files(patterns=SOURCES) -> list[str]:
    """What train/prepare.sh starts from (its manifest's paths)."""
    paths = {path for pattern in patterns for path in DATA_ROOT.glob(pattern)}
    return sorted(path.relative_to(DATA_ROOT).as_posix() for path in paths if path.is_file())


def prepared_files() -> list[str]:
    """The same with the results of the finished steps of our set."""
    return source_files((*SOURCES, *PREPARED))


def write_manifest(manifest: Path, names: list[str]) -> None:
    if not names:
        raise SystemExit(f"No files for {manifest.name} in {DATA_ROOT}")

    def row(name):
        path = DATA_ROOT / name
        return f"{sha256_file(path)} {path.stat().st_size} {name}\n"

    with ThreadPoolExecutor() as pool:
        manifest.write_text("".join(pool.map(row, names)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", metavar="OWNER/NAME", help="Hugging Face dataset repository to download from")
    parser.add_argument("--revision", default="main", help="its branch, tag or commit (default: main)")
    part = parser.add_mutually_exclusive_group()
    part.add_argument("--example", action="store_true", help="only the example target set")
    part.add_argument("--source", action="store_true", help="only the files that train/prepare.sh starts from")
    part.add_argument("--prepared", action="store_true", help="these and the finished steps of our set tabletop")
    parser.add_argument("--write-manifest", action="store_true",
                        help="for maintainers: write the manifest from this machine's data directory")
    args = parser.parse_args()
    manifest, names = ((EXAMPLE_MANIFEST, example_files) if args.example else
                       (SOURCE_MANIFEST, source_files) if args.source else
                       (PREPARED_MANIFEST, prepared_files) if args.prepared else (MANIFEST, training_files))
    if args.write_manifest:
        write_manifest(manifest, names())
    else:
        fetch(read_manifest(manifest), DATA_ROOT, args.repo, args.revision)


if __name__ == "__main__":
    main()

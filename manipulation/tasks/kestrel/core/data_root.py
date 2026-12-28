"""The data directory: the task's large files, which are not in git.

``KESTREL_DATA`` names it; without it, it is ``data/`` in the repository (ignored by git; a link to a shared copy
works). ``train/fetch_data.py`` fills the first four folders, with ``--example`` only target_sets/example-<digest>:

    objects/          object USDs, surface point tokens, distance fields
    shape/            the shape codes of the objects in many frames, and the frozen encoder they come from
    object_geometry/  object geometry payloads by content digest
    tables/<digest>/  the tables derived for a target set (the first 12 digits of its digest)
    target_sets/      more target sets, found by name (optional)
    datasets/         source datasets of the tools that build the files above (optional)
    derived_cache/    cache of those tools (optional)
"""
from __future__ import annotations

import os
from pathlib import Path

ENVIRONMENT = "KESTREL_DATA"
REPOSITORY = Path(__file__).resolve().parents[4]
DATA_ROOT = Path(os.path.abspath(Path(os.environ.get(ENVIRONMENT) or REPOSITORY / "data").expanduser()))
DATASETS = DATA_ROOT / "datasets"
DERIVED_CACHE = DATA_ROOT / "derived_cache"
# The shape table, in the folder shape/ beside a target set's objects/ (shape/policy_table.py).
SHAPE_TABLE_FILE = "shape_orientations.pt"
# The frozen shape encoder that made it, beside it: the policy reads the encoder's local features (shape/local_features.py).
FROZEN_ENCODER_FILE = "frozen_shape_encoder_v3.pt"
# A stored location in the data directory starts with this; located() takes any variable's name in its place.
PREFIX = f"${ENVIRONMENT}/"


def missing(what) -> FileNotFoundError:
    """The error for data that is not on this machine."""
    return FileNotFoundError(f"Missing data: {what}\nThe data directory is {DATA_ROOT}. Fill it with train/fetch_data.py "
                             f"(the set example: with --example), or set {ENVIRONMENT} to a directory that has the files. "
                             "The files of a new target set come from train/prepare.sh.")


def shape_table_path(objects: str | Path) -> Path:
    """The shape table of a target set whose objects are in ``objects``. The parent is the one of the path as written: the folder
    may be a link to a shared copy."""
    return Path(objects).parent / "shape" / SHAPE_TABLE_FILE


def stored(path: str | Path) -> str:
    """The location as a file records it: a path in the data directory relative to it, any other as it is."""
    try:
        return PREFIX + Path(path).relative_to(DATA_ROOT).as_posix()
    except ValueError:
        return str(path)


def located(value: str, base: Path) -> str:
    """The path of a recorded location; a relative one starts at ``base``."""
    if value.startswith("$"):
        return str(DATA_ROOT / value.partition("/")[2])
    return value if Path(value).is_absolute() else str((base / value).resolve())


__all__ = ["DATASETS", "DATA_ROOT", "DERIVED_CACHE", "ENVIRONMENT", "PREFIX", "REPOSITORY", "SHAPE_TABLE_FILE", "located",
           "missing", "shape_table_path", "stored"]

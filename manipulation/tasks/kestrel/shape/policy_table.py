"""The policy's shape table: every object's frozen shape code in K frames (written by train/shape_encoder/
encode_orientations.py).

A code belongs to one frame of its object: the axes it was encoded in, about the centroid of the object's surface. The table
holds for each object the codes under the same K rotations, ``feature`` (objects, K, width), with frame 0 the recorded axes, the
centroid in the recorded frame and the radius about it at scale 1, and the mean and standard deviation of the metric radius over
the encoder's training objects. core/sensing/object_frame.py picks an environment's frame and expresses its object's poses in it.

An object missing from the table is an error: a new object is encoded offline, never by the training environment.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import torch

from manipulation.tasks.kestrel.core.data_root import DATA_ROOT, shape_table_path

# The stored files carry this name: a file-format identifier.
SHAPE_ORIENTATIONS_SCHEMA = "shape_orientations/v2"
SHAPE_TABLE_PATH = shape_table_path(DATA_ROOT / "objects")
SIZE_COLUMNS = ("size_radius",)

_DIGESTS: dict[tuple[str, int, int], str] = {}
_TABLES: dict[tuple[str, int, int], dict] = {}


def _file_key(path: str | Path) -> tuple[str, int, int]:
    path = Path(path)
    stat = path.stat()
    return str(path.resolve()), stat.st_size, stat.st_mtime_ns


def load_table(path: str | Path) -> dict:
    """The table file's content (memory-mapped CPU tensors), opened once per process for an unchanged file; read-only."""
    key = _file_key(path)
    if key not in _TABLES:
        table = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        if str(table.get("schema")).split(".")[-1] != SHAPE_ORIENTATIONS_SCHEMA:
            raise ValueError(f"{path} is not a {SHAPE_ORIENTATIONS_SCHEMA} file (got {table.get('schema')!r}).")
        _TABLES.clear()
        _TABLES[key] = table
    return _TABLES[key]


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file, computed once per process for an unchanged file (path, size, mtime)."""
    key = _file_key(path)
    if key not in _DIGESTS:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 24), b""):
                digest.update(block)
        _DIGESTS[key] = digest.hexdigest()
    return _DIGESTS[key]


class PolicyShapeTable:
    """The rows of a fixed list of scene objects (``names`` with ``scales``) on one device. Objects that differ only in their
    scale share their codes: ``code_row`` maps a scene object to its row of ``codes``."""

    def __init__(self, path: str | Path, names: Sequence[str], scales: Sequence[float],
                 device: str | torch.device = "cpu") -> None:
        table = load_table(path)
        if len(names) != len(scales) or not len(names):
            raise ValueError("Every scene object needs one name and one scale.")
        row_of = {name: row for row, name in enumerate(table["names"])}
        missing = [name for name in names if name not in row_of]
        if missing:
            raise ValueError(f"Objects {missing} are not in the shape table {path}; encode them offline "
                             "(train/shape_encoder/encode_orientations.py) first.")
        scale = torch.as_tensor(scales, dtype=torch.float64)
        if not bool((torch.isfinite(scale) & (scale > 0)).all()):
            raise ValueError("Object scales must be positive and finite.")
        self.path = str(path)
        self.names = list(names)
        self.frozen_sha256 = str(table["provenance"]["frozen_sha256"])
        self.origin = str(table["origin"])
        used = list(dict.fromkeys(names))
        rows = torch.tensor([row_of[name] for name in names])
        self.codes = table["feature"][torch.tensor([row_of[name] for name in used])].to(device, torch.float32).contiguous()
        """(used objects, K, width)"""
        self.code_row = torch.tensor([used.index(name) for name in names], dtype=torch.int32, device=device)
        self.rotations = table["rotations"].to(device, torch.float32)
        """(K, 3, 3): frame k describes a point p of the recorded frame, relative to the origin, as ``rotations[k] @ p``."""
        self.centroid_m = (scale[:, None] * table["centroid_unit"][rows]).to(device, torch.float32)
        self.radius_m = (scale * table["radius_unit"][rows]).to(device, torch.float32)
        self.size_mean, self.size_std = float(table["size_mean"]), float(table["size_std"])
        for name in ("codes", "rotations", "centroid_m", "radius_m"):
            if not bool(torch.isfinite(getattr(self, name)).all()):
                raise ValueError(f"{path} gives non-finite {name}.")

    @property
    def frames(self) -> int:
        return int(self.codes.shape[1])

    @property
    def feature_width(self) -> int:
        return int(self.codes.shape[2])

    @property
    def columns(self) -> tuple[str, ...]:
        """The names of the policy's shape input: the code, then the standardized radius."""
        return tuple(f"shape_feature_{j:02d}" for j in range(self.feature_width)) + SIZE_COLUMNS


__all__ = ["PolicyShapeTable", "SHAPE_ORIENTATIONS_SCHEMA", "SHAPE_TABLE_PATH", "SIZE_COLUMNS",
           "file_sha256", "load_table"]

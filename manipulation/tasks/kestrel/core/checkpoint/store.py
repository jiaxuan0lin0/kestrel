"""Read, write and construct current-format checkpoints without changing live state."""
from __future__ import annotations

import copy
import io
import os

import kestrel_native
import numpy as np
import torch

from .schema import (
    CHECKPOINT_SCHEMA_VERSION,
    INFOS_KEY,
    CheckpointHeader,
    IncompatibleCheckpoint,
    read_header,
)


def read(path, map_location="cpu") -> tuple[dict, CheckpointHeader]:
    loaded = torch.load(path, weights_only=True, map_location=map_location)
    return loaded, read_header(loaded)


# Bytes per write() of a checkpoint file: one page. Linux's buffered write path (iomap: xfs, kernel 6.6+) sizes each new
# page-cache folio by the write, so torch.save to a path - one write() per storage - asks for 2 MiB folios, and on a node
# with fragmented free memory every failed high-order attempt goes through direct compaction before it falls back: rank
# 0 of aot_s8_B (a node, 11-19) wrote its 2 GB checkpoints CPU-bound in the kernel at ~16 MB/s, 60-450 s each. A
# page-sized write takes single pages.
WRITE_BYTES = os.sysconf("SC_PAGE_SIZE")


class _PageWrites:
    """The file object torch.save writes through: every write reaches the file in WRITE_BYTES pieces."""

    def __init__(self, fd: int):
        self._fd = fd

    def write(self, data) -> int:
        view = memoryview(data).cast("B")
        for start in range(0, len(view), WRITE_BYTES):
            piece = view[start:start + WRITE_BYTES]
            while len(piece):
                piece = piece[os.write(self._fd, piece):]
        return len(view)

    def flush(self) -> None:
        pass


def write(payload: dict, path) -> None:
    """``torch.save(payload, path)`` in page-sized writes (_PageWrites), to a temporary file that is then renamed: a
    reader never sees a partial file."""
    path = os.fspath(path)
    temporary = os.path.join(os.path.dirname(path), f".{os.path.basename(path)}.{os.getpid()}.tmp")
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o666)
        try:
            torch.save(payload, _PageWrites(fd))
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


# The entry of a write_arrays file that holds what is no tensor.
_OTHERS = "others"


def _threads() -> int:
    """A quarter of the CPUs this process may use: a training writes its rows beside its own work."""
    return max(1, len(os.sched_getaffinity(0)) // 4)


def write_arrays(payload: dict, path) -> None:
    """A flat dict of large CPU tensors and small other values in one compressed file (native/src/arrays.rs), written by
    several threads without Python's lock and renamed when it is complete."""
    others = io.BytesIO()
    torch.save({key: value for key, value in payload.items() if not isinstance(value, torch.Tensor)}, others)
    arrays = {_OTHERS: np.frombuffer(others.getbuffer(), np.uint8),
              **{key: value.contiguous().numpy() for key, value in payload.items() if isinstance(value, torch.Tensor)}}
    kestrel_native.write_arrays(os.fspath(path), [(key, array.dtype.str, array.shape, array.reshape(-1).view(np.uint8))
                                                   for key, array in arrays.items()], _threads())


def read_arrays(path) -> dict:
    """The dict write_arrays wrote."""
    arrays = {key: data.view(dtype).reshape(shape)
              for key, dtype, shape, data in kestrel_native.read_arrays(os.fspath(path), _threads())}
    others = torch.load(io.BytesIO(arrays.pop(_OTHERS).tobytes()), weights_only=True)
    return {**others, **{key: torch.from_numpy(array) for key, array in arrays.items()}}


def payload(alg_payload: dict, iteration: int, stage: str, contract: dict, state: dict, provenance: list,
            infos: dict | None) -> dict:
    information = copy.deepcopy(infos) if infos is not None else {}
    if not isinstance(information, dict):
        raise IncompatibleCheckpoint("Checkpoint infos must be a dictionary or None")
    information[INFOS_KEY] = {"schema_version": CHECKPOINT_SCHEMA_VERSION, "stage": stage,
                            "contract": copy.deepcopy(contract), "state": state,
                            "provenance": copy.deepcopy(provenance)}
    result = {**alg_payload, "iter": iteration, "infos": information}
    read_header(result)
    return result


def require_stage(header, stage_id: str) -> None:
    """A stage loads only its own checkpoints (no stage initializes from another's)."""
    if header.stage != stage_id:
        raise IncompatibleCheckpoint(f"Checkpoint stage {header.stage!r} differs from {stage_id!r}")


def require_equal(saved: dict, live: dict, sources: dict, *, what: str, skip=()) -> None:
    from .shared_contract import contract_diff

    differences = contract_diff(saved, live, sources, skip=skip)
    if differences:
        raise IncompatibleCheckpoint(what + " differs:\n" + "\n".join(differences))

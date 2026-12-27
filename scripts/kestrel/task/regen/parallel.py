"""Process pools and file helpers of the start-table regeneration (scripts/kestrel/task/regen).

The stages split their work into independent items (targets, candidate files, physics units, rows) whose results do
not depend on how the items are grouped, run them in spawned worker processes (no fork after torch / Warp / CUDA
initialisation) and combine the results in a fixed item order. ``REGEN_CPU_WORKERS`` (the regeneration's entry
script sets it) caps the CPU pools; default the process's CPU affinity.

Importing this module switches TorchScript off for the process and the processes it spawns (PYTORCH_JIT=0, read once
when torch is imported, so every regen script imports this module first). isaaclab.utils.math's scripted helpers
(quat_mul, combine_frame_transforms in arm_starts.centre_palm_targets) run unfused on their first calls in a process
and fused once the profiling executor has specialised them, 1-2 ulp apart on about half of the values (measured
12-16 on an RTX 5090), and the executor specialises again on new shapes: a candidate depended on what its process had
computed before (the shard layout, the file order). Run eagerly, every call runs the same kernels, so the offline
tables do not depend on the GPU count, the worker count, the claim order or the write timing. The physics workers
(near_hold_check.py, the training env) do not import this module and keep TorchScript.
"""

from __future__ import annotations

import io
import multiprocessing
import os
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

os.environ["PYTORCH_JIT"] = "0"

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = Path(__file__).resolve().parents[1]
for _path in (ROOT, SCRIPTS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def selected_slots(target_set, targets: str | None) -> list[int]:
    """The sorted slots of ``--targets``: all (None), ``ID,ID,...``, or ``@FILE`` with such a list in it."""
    if targets is None:
        return list(range(len(target_set.target_ids)))
    text = Path(targets[1:]).read_text() if targets.startswith("@") else targets
    slot = {int(target): i for i, target in enumerate(target_set.target_ids)}
    return sorted({slot[int(target)] for target in text.split(",")})


def cpu_workers(requested: int | None = None) -> int:
    """The CPU pool size: ``requested``, else REGEN_CPU_WORKERS, else the CPUs this process may run on."""
    if requested:
        return max(1, int(requested))
    value = os.environ.get("REGEN_CPU_WORKERS")
    return max(1, int(value)) if value else max(1, len(os.sched_getaffinity(0)))


def _cpu_only(initializer, initargs) -> None:
    """A CPU pool worker's start: no GPU before anything initialises CUDA, then ``initializer``."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if initializer is not None:
        initializer(*initargs)


def process_pool(workers: int, initializer=None, initargs=(), gpu: bool = False) -> ProcessPoolExecutor:
    """Spawned worker processes (one BLAS / OpenMP thread each; 12-16: the height table came out equal with 1 and 4).
    Without ``gpu`` the workers see no GPU: Warp initialises CUDA in every process that loads a kernel module, even
    for CPU launches, one context each (12-16 production: assemble's 128 workers filled GPU 0 and the physics worker
    whose Kit started on it then failed to create its CUDA context)."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    if not gpu:
        initializer, initargs = _cpu_only, (initializer, tuple(initargs))
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=initializer, initargs=initargs)


def split(items, parts: int) -> list:
    """``items`` in ``parts`` contiguous, nearly equal pieces (order kept; empty pieces dropped)."""
    items = list(items)
    parts = max(1, min(parts, len(items)))
    bounds = np.linspace(0, len(items), parts + 1).round().astype(int)
    return [items[a:b] for a, b in zip(bounds[:-1], bounds[1:]) if b > a]


def read_npz(path, keys=None, threads: int = 8) -> dict:
    """The members ``keys`` (default all) of an .npz, decompressed in ``threads`` threads (zlib releases the GIL; one
    archive handle per thread: zipfile refuses concurrent members of one handle)."""
    with zipfile.ZipFile(path) as archive:
        names = [name for name in archive.namelist() if name.endswith(".npy")]
    wanted = [name for name in names if keys is None or name[:-4] in keys]
    missing = set(keys or ()) - {name[:-4] for name in wanted}
    if missing:
        raise KeyError(f"{path}: no member(s) {sorted(missing)}")
    if threads <= 1 or len(wanted) <= 1:
        with zipfile.ZipFile(path) as archive:
            return {name[:-4]: _member(archive, name) for name in wanted}
    parts = split(wanted, threads)

    def run(part):
        with zipfile.ZipFile(path) as archive:
            return [(name[:-4], _member(archive, name)) for name in part]

    with ThreadPoolExecutor(len(parts)) as pool:
        return dict(item for result in pool.map(run, parts) for item in result)


def _member(archive: zipfile.ZipFile, name: str) -> np.ndarray:
    with archive.open(name) as member:
        return np.lib.format.read_array(io.BytesIO(member.read()), allow_pickle=False)

"""The exact test of a route: replay it with the simulator's own convex hulls of the fingers and of the object.

The palm is left out (its balls are, too). Each finger hull may penetrate as far as it does at the target grasp, fading
out with the finger's distance to it, plus ``MAX_DEPTH``. The geometry runs on the CPU, in C++ (``hull_check.cpp``),
outside Python's lock: a pool of threads replays while the GPU plans.

The C++ part is compiled at the first use with ``g++`` (or ``$CXX``) and needs the headers of Eigen: install the project
with the ``detour`` extra. The headers and library of Coal come with the ``coal`` package.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import tempfile
import weakref
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from .hand_model import CONTACT_MARGIN, GOAL_RAMP, HandKinematics
from .hull_balls import HAND_HULLS, finger_hulls

SOURCE = Path(__file__).with_name("hull_check.cpp")


def _boxes(parts: list[np.ndarray]) -> np.ndarray:
    """Centre and half size of each part's bounding box, (parts, 6)."""
    low = np.array([p.min(0) for p in parts])
    high = np.array([p.max(0) for p in parts])
    return np.column_stack([(low + high) * 0.5, (high - low) * 0.5])


def build(output: Path) -> None:
    """Compile hull_check.cpp against the installed Coal."""
    prefix = next((Path(p) / "cmeel.prefix" for p in sys.path if (Path(p) / "cmeel.prefix").is_dir()), None)
    if prefix is None:
        raise RuntimeError("no cmeel.prefix on the Python path: is the coal package installed?")
    eigen = next((p for p in (prefix / "include/eigen3", Path("/usr/include/eigen3")) if p.is_dir()), None)
    if eigen is None:
        raise RuntimeError("the hull check needs the Eigen headers: uv sync --extra detour")
    # Coal's headers change with the options the library was built with.
    octomap = version("cmeel-octomap").split(".")
    options = ["-DCOAL_HAS_OCTOMAP", "-DCOAL_HAVE_OCTOMAP"]
    options += [f"-DOCTOMAP_{name}_VERSION={n}" for name, n in zip(("MAJOR", "MINOR", "PATCH"), octomap)]
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        library = Path(folder) / output.name
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-DNDEBUG", "-fPIC", "-shared",
                        "-fno-math-errno", "-ffp-contract=off", f"-I{eigen}", f"-I{prefix}/include", *options,
                        str(SOURCE), "-o", str(library), f"-L{prefix}/lib", "-lcoal", f"-Wl,-rpath,{prefix}/lib"],
                       check=True)
        library.replace(output)


@lru_cache(maxsize=1)
def _library():
    folder = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "kestrel"
    folder.mkdir(parents=True, exist_ok=True)
    # One build per compiler input: this source and the installed Coal.
    name = f"hull_check-coal{version('libcoal')}-{SOURCE.stat().st_mtime_ns:x}.so"
    if not (folder / name).is_file():
        build(folder / name)
    library = ctypes.CDLL(str(folder / name))
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    library.hulls_new.argtypes, library.hulls_new.restype = [pointer, pointer, integer, pointer], pointer
    library.hulls_delete.argtypes, library.hulls_delete.restype = [pointer], None
    library.hulls_depth.argtypes = [pointer, integer, integer, integer, pointer, pointer, pointer, pointer]
    library.hulls_depth.restype = integer
    return library


class HullCheck:
    """The hulls of the hand and of one object, with the object's target grasps."""

    def __init__(self, kin: HandKinematics, pieces: list[np.ndarray], *, target_id: np.ndarray, goal: np.ndarray,
                 rotation: np.ndarray, target_nodes: np.ndarray, node_finger: np.ndarray,
                 hand_hulls: Path = HAND_HULLS):
        """kin: on the CPU. pieces: the object's convex pieces (vertices, metres). goal, rotation, target_nodes: the
        target hands (T, 28), palm rotations (T, 3, 3) and chain nodes (T, 24, 3), rows sorted by ``target_id``."""
        self.kin = kin
        hand = finger_hulls(hand_hulls)
        self.link = np.array([kin.links.index(name) for name, _ in hand], dtype=np.int64)
        self.finger = np.array([[c.finger for c in kin.chains].index(name.split("_")[1]) for name, _ in hand])
        parts = [vertices for _, vertices in hand] + [np.asarray(piece, float) for piece in pieces]
        points = np.ascontiguousarray(np.concatenate(parts), np.float64)
        count = np.array([len(p) for p in parts], np.int64)
        boxes = np.ascontiguousarray(_boxes(parts), np.float64)
        self.library = _library()
        self.hulls = self.library.hulls_new(points.ctypes.data, count.ctypes.data, len(parts), boxes.ctypes.data)
        if not self.hulls:
            raise RuntimeError("Coal could not build the collision hulls")
        weakref.finalize(self, self.library.hulls_delete, self.hulls)
        self.target_id = np.asarray(target_id)
        self.rotation = torch.as_tensor(rotation)
        self.target_nodes = torch.as_tensor(target_nodes)
        fingers = np.eye(len(kin.chains), dtype=np.float32)[node_finger]
        self.finger_mean = torch.as_tensor(fingers / fingers.sum(0))
        _, position, link_rotation = self._hand(torch.as_tensor(goal), self.rotation)
        self.at_target = self.depth(position.numpy(), link_rotation.numpy())

    def _hand(self, q: torch.Tensor, rotation: torch.Tensor):
        return self.kin.chain_nodes(self.kin.clamp(q), rotation)

    def depth(self, position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        """Penetration (poses, hand hulls) + ``CONTACT_MARGIN`` of link poses (float32), 0 when farther apart."""
        position, rotation = np.ascontiguousarray(position), np.ascontiguousarray(rotation)
        out = np.empty((len(position), len(self.link)), np.float64)
        error = self.library.hulls_depth(self.hulls, len(position), len(self.link), position.shape[1],
                                         self.link.ctypes.data, position.ctypes.data, rotation.ctypes.data,
                                         out.ctypes.data)
        if error:
            raise RuntimeError(f"Coal failed on a pair of hulls ({error})")
        return out

    def excess(self, target_id: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Hands (N, 28) -> penetration beyond the allowance (N,), at least 0."""
        t = np.searchsorted(self.target_id, target_id)
        if not np.array_equal(self.target_id[t], target_id):
            raise ValueError("a hand's target grasp is not of this object")
        out = []
        for start in range(0, len(q), 12288):
            row = t[start:start + 12288]
            chains, position, rotation = self._hand(torch.as_tensor(q[start:start + 12288]), self.rotation[row])
            gap = (torch.cat(chains, 1) - self.target_nodes[row]).square().sum(-1)
            near = (1 - (gap @ self.finger_mean).sqrt() / GOAL_RAMP).clamp(0, 1).numpy()
            depth = self.depth(position.numpy(), rotation.numpy())
            out.append((depth - CONTACT_MARGIN - self.at_target[row] * near[:, self.finger]).max(1))
        return np.concatenate(out).clip(0)

    def replay(self, target_id: np.ndarray, paths: np.ndarray, parts: int) -> tuple[np.ndarray, np.ndarray]:
        """Largest excess of every path (N, K, 28) at ``parts`` checks per segment, and the excess of its first pose."""
        count, poses, _ = paths.shape
        # Pose 0, then for every segment the points at 1 / parts, 2 / parts .. 1.
        fraction = (np.arange(1, parts + 1) / np.float32(parts)).astype(np.float32)
        before, after = paths[:, :-1, None], paths[:, 1:, None]
        dense = (before + (after - before) * fraction[None, None, :, None]).reshape(count, -1, 28)
        dense = np.concatenate([paths[:, :1], dense], 1)
        excess = self.excess(np.repeat(target_id, dense.shape[1]), dense.reshape(-1, 28)).reshape(count, -1)
        return excess.max(1), excess[:, 0]

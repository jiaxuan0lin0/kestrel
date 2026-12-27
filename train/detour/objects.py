"""What the detour labels read about an object: its grid, collision pieces, target grasps and resting poses.

The rope pack (``scripts/kestrel/targets/basic/build_rope_pack.py``) numbers the objects of the library in the order of
``<name>_s<scale>``. It holds the target grasps, and the grids and surface clouds of the objects that have some. The
collision pieces are the object library's. The resting poses are those of the rest-mode target set made from the same grasps.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from manipulation.object_names import object_key

from .hand_model import Grasp, HandKinematics, ObjectSdf


@dataclass
class ObjectInputs:
    slot: int
    name: str
    scale: float
    target_id: np.ndarray  # (T,) ascending
    grasps: list[dict]  # position, quaternion_xyzw, joints
    rests: list[list[tuple]]  # per grasp: (quaternion_xyzw, height, top height) of every resting pose
    sdf: Path
    cloud: Path
    pieces: list[np.ndarray]


class Objects:
    def __init__(self, pack: Path, assets: Path, rest_targets: Path):
        """rest_targets: a rest-mode target set's directory; its targets are numbered 32 * grasp + mode."""
        self.pack, self.assets = Path(pack), Path(assets)
        manifest = json.loads((self.assets / "manifest.json").read_text())
        pairs = {(p["object_name"], float(np.float32(p["scale"]))) for p in manifest["pairs"]}
        self.keys = sorted(pairs, key=lambda x: object_key(*x))
        with np.load(self.pack / "targets.npz") as z:
            self.targets = {k: z[k] for k in z.files}
        if self.targets["obj"].max() >= len(self.keys):
            raise ValueError(f"{self.pack} has more objects than {self.assets}")
        with np.load(Path(rest_targets) / "targets.npz") as z:
            order = np.argsort(z["target_id"])
            self.rest = {k: z[k][order] for k in ("target_id", "rest_quaternion_xyzw", "rest_height_m",
                                                  "top_height_m")}
        grasp = self.rest["target_id"] // 32
        self.rest_first = np.searchsorted(grasp, self.targets["tid"])
        self.rest_last = np.searchsorted(grasp, self.targets["tid"], side="right")
        if not (self.rest_first < self.rest_last).all():
            raise ValueError(f"{rest_targets} has no resting pose for some grasps of {self.pack}")

    @property
    def used(self) -> list[int]:
        """The numbers of the objects with target grasps."""
        return np.unique(self.targets["obj"]).tolist()

    def __getitem__(self, slot: int) -> ObjectInputs:
        name, scale = self.keys[slot]
        t = self.targets
        rows = np.flatnonzero(t["obj"] == slot)
        rows = rows[np.argsort(t["tid"][rows])]
        grasps = [dict(position=t["palm_p"][i], quaternion_xyzw=t["palm_q"][i], joints=t["q"][i]) for i in rows]
        r = self.rest
        rests = [[(r["rest_quaternion_xyzw"][j], float(r["rest_height_m"][j]), float(r["top_height_m"][j]))
                  for j in range(self.rest_first[i], self.rest_last[i])] for i in rows]
        with np.load(self.assets / "geometry" / f"{name}.npz") as g:
            points = (g["piece_points"] * np.float32(scale)).astype(float)
            pieces = np.split(points, np.cumsum(g["piece_sizes"])[:-1])
        return ObjectInputs(slot, name, scale, t["tid"][rows], grasps, rests, self.pack / f"out/sdf/obj{slot}_15.npz",
                            self.pack / f"cloud_{slot}.npz", pieces)


def load_grasps(kin: HandKinematics, item: ObjectInputs) -> tuple[ObjectSdf, list[Grasp]]:
    sdf = ObjectSdf(item.sdf, kin.device)
    return sdf, [Grasp(kin, t, **g) for t, g in zip(item.target_id.tolist(), item.grasps)]

"""Check the labelled paths and collect what the field's training reads from them."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import torch

from manipulation.tasks.kestrel.core.targets.target_set import load as load_target_set
from manipulation.tasks.kestrel.shape.policy_table import load_table

from .field import NODES
from .objects import Objects
from .paths import MAX_END_GAP, POSES

ROW = 4 * NODES  # per pose 72 node coordinates and 24 remaining lengths
CHUNK = 64 << 20


def check_labels(path: Path, target_id: np.ndarray) -> dict[str, float]:
    """Recompute the remaining lengths of one object's paths in double precision. Raises when a path does not end at its
    target, a length differs, or a target grasp has no path."""
    with np.load(path) as z:
        ok, tid, start, q = z["accepted"], z["tid"], z["Q0"], z["q"]
        nodes, remaining, target = z["y"], z["suffix"], z["ref"]
    if not np.array_equal(np.unique(tid[ok]), target_id):
        missing = np.setdiff1d(target_id, tid[ok])
        raise ValueError(f"{path}: no path for the target grasps {missing.tolist()}")
    if not np.array_equal(q[:, 0], start):
        raise ValueError(f"{path}: a path does not begin at its start")
    error = end = longest = 0.0
    rows = np.flatnonzero(ok)
    for some in np.array_split(rows, max(1, len(rows) // 256)):
        y = nodes[some].astype(np.float64)
        step = np.linalg.norm(np.diff(y, axis=1, append=target[some, None]), axis=-1)
        length = step[:, ::-1].cumsum(1)[:, ::-1]
        if not (remaining[some, :-1] >= remaining[some, 1:]).all():
            raise ValueError(f"{path}: a remaining length grows along its path")
        error = max(error, float(np.abs(length - remaining[some]).max()))
        end = max(end, float(step[:, -1].max()))
        longest = max(longest, float(length[:, 0].max()))
    if not (error < 2.0e-6 and end < MAX_END_GAP):
        raise ValueError(f"{path}: remaining lengths differ by {error} m, or a path ends {end} m from its target")
    return dict(starts=len(ok), paths=int(ok.sum()), longest=longest)


def field_inputs(labels: Path, objects: Objects, shape_table: Path, rest_targets: Path, slots: list[int]
                 ) -> dict[str, torch.Tensor]:
    """The tables of ``field.DetourField``, one row per target grasp in ascending order, and the training's target ids."""
    table = load_table(shape_table)
    shape_row = {str(name): i for i, name in enumerate(table["names"])}
    per_object = dict(ball_weights=[], ball_radius=[])
    per_target = dict(target_id=[], target_nodes=[], target_allowance=[], target_object=[])
    shapes, shared = [], None
    for row, slot in enumerate(slots):
        item = objects[slot]
        with np.load(labels / f"labels/{slot}.npz") as z:
            if not np.array_equal(z["target_id"], item.target_id):
                raise ValueError(f"object {slot}: the labels belong to other target grasps")
            for name, values in per_object.items():
                values.append(z[name])
            for name in ("target_id", "target_nodes", "target_allowance"):
                per_target[name].append(z[name])
            chains = (z["ball_finger"], z["finger_mean"])
        per_target["target_object"].append(np.full(len(item.target_id), row, np.int64))
        shared = shared or chains
        if not all(np.array_equal(a, b) for a, b in zip(shared, chains)):
            raise ValueError(f"object {slot}: the labels were made with another hand")
        # The shape encoder's code in the recorded axes, the axes of the paths, and the standardised radius.
        i = shape_row[item.name]
        size = (table["radius_unit"][i, None] * round(item.scale, 6) - table["size_mean"]) / table["size_std"]
        shapes.append(torch.cat([table["feature"][i, 0], size]).float())
    order = np.argsort(np.concatenate(per_target["target_id"]))
    out = {k: torch.as_tensor(np.stack(v)) for k, v in per_object.items()}
    out |= {k: torch.as_tensor(np.concatenate(v)[order]) for k, v in per_target.items()}
    out |= dict(objects=torch.as_tensor(slots), ball_finger=torch.as_tensor(shared[0]),
                finger_mean=torch.as_tensor(shared[1]))
    out["target_features"] = torch.cat((torch.stack(shapes)[out["target_object"]],
                                        out["target_nodes"].flatten(1) / 0.05), 1)
    # The training's targets: a target grasp in one of its resting poses.
    target_set = load_target_set(rest_targets)
    grasp_of = target_set.grasp_ids()
    known = set(out["target_id"].tolist())
    scenes = sorted(t for t in target_set.target_ids if grasp_of[t] in known)
    out["scene_id"] = torch.tensor(scenes)
    out["scene_row"] = torch.searchsorted(out["target_id"], torch.tensor([grasp_of[t] for t in scenes]))
    if not torch.isfinite(out["target_features"]).all():
        raise ValueError("a target's features are not finite")
    return out


def count_paths(path: Path) -> int:
    with np.load(path) as z:
        return int(z["accepted"].sum())


def pack_object(path: Path, file: Path, first: int, target_id: np.ndarray, target_nodes: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray]:
    """Write one object's paths into ``file`` from path ``first`` on; each path's row in ``target_id``, and whether its
    straight line is blocked."""
    with np.load(path) as z:
        ok = z["accepted"]
        row = np.searchsorted(target_id, z["tid"][ok])
        if not np.array_equal(target_nodes[row], z["ref"][ok]):
            raise ValueError(f"{path}: the paths lead to other target nodes")
        block = np.concatenate([z["y"][ok].reshape(-1, POSES, 3 * NODES), z["suffix"][ok]], 2, dtype=np.float32)
        blocked = ~z["linear_ok"][ok]
    if not np.isfinite(block).all():
        raise ValueError(f"{path}: a path is not finite")
    view = memoryview(np.ascontiguousarray(block)).cast("B")
    with open(file, "r+b", buffering=0) as out:
        out.seek(first * POSES * ROW * block.itemsize)
        for a in range(0, len(view), CHUNK):
            out.write(view[a:a + CHUNK])
    return row, blocked


def pack_paths(labels: Path, inputs: dict[str, torch.Tensor], file: Path, processes: int = 1) -> None:
    """Write the paths of all objects into one file of float32 (paths, 97, 96), and beside it each path's target row and
    whether its straight line is blocked. The training reads this in seconds instead of minutes."""
    target_id, target_nodes = inputs["target_id"].numpy(), inputs["target_nodes"].numpy()
    files = [labels / f"labels/{slot}.npz" for slot in inputs["objects"].tolist()]
    of_object = [np.flatnonzero(inputs["target_object"].numpy() == i) for i in range(len(files))]
    part = file.with_suffix(f".{os.getpid()}.part")
    with ProcessPoolExecutor(processes) as pool:
        first = np.cumsum([0, *pool.map(count_paths, files)])
        with open(part, "wb") as out:
            out.truncate(int(first[-1]) * POSES * ROW * 4)
        packed = list(pool.map(pack_object, files, repeat(part), first.tolist(), [target_id[i] for i in of_object],
                               [target_nodes[i] for i in of_object]))
    np.savez(file.with_suffix(".npz"), target=np.concatenate([i[row] for i, (row, _) in zip(of_object, packed)]),
             blocked=np.concatenate([blocked for _, blocked in packed]))
    part.replace(file)


def read_paths(file: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(paths (N, 97, 96), target row (N,), straight line blocked (N,)). The paths stay in the file, mapped into memory:
    the system keeps in its cache what fits, so a set larger than the main memory also trains."""
    with np.load(file.with_suffix(".npz")) as z:
        target, blocked = torch.from_numpy(z["target"]), torch.from_numpy(z["blocked"])
    count = len(target) * POSES * ROW
    if file.stat().st_size != 4 * count:
        raise ValueError(f"{file} is incomplete; delete it and run again")
    paths = torch.from_file(str(file), shared=False, size=count, dtype=torch.float32)
    return paths.view(-1, POSES, ROW), target, blocked


def read_rays(labels: Path, slots: list[int]) -> torch.Tensor:
    rows = []
    for slot in slots:
        with np.load(labels / f"rays/{slot}.npz") as z:
            rows.append(torch.from_numpy(z["rows"]))
    return torch.stack(rows)

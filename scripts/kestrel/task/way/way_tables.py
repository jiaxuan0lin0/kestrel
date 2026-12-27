"""The training-format way table of a grasp TargetSet (target id = grasp id): the five fingertips' table (``way_excess``
layout v2, 6 mm, D1 fill) that the task state (task/guidance/hand_nodes.HandNodeWay) reads. A rest-mode set's targets
read their grasp's rows (TargetSet.grasp_ids), so the table of a rest-mode set is built on its base grasp set.

    python scripts/kestrel/task/way/way_tables.py build --grasp-set <set> --tip <tip.npz> \\
        [--grasps <ids | @file>] [--objects a:b] [--parts <folder>] [--only-parts]
    python scripts/kestrel/task/way/way_tables.py plan --old-set <set> --new-set <set> \\
        --output <plan.json>
    python scripts/kestrel/task/way/way_tables.py merge --new-set <set> --plan <plan.json> \\
        --old-tip <tip.npz> [--update-tip <tip.npz>] --tip <tip.npz>
    python scripts/kestrel/task/way/way_tables.py check --grasp-set <set> [--rest-set <set>] \\
        --tip <tip.npz> --output <check.json> [--partial]
    python scripts/kestrel/task/way/way_tables.py bind --rest-set <set> --tip <tip.npz>

The builder (from evalbench way_tables 501ea2a1d with the winding-number sign: the basic tables of 12-20, P3-B):
- the object mesh: unit visual points x float32 scale (float32), faces;
- the places: the reference grasp's link poses (deployment URDF chain from right_hand_C_MC,
  reference_patches.link_transforms) applied to the fingertips' offsets (the DP entries of HAND_NODES_PATH), moved into
  free space at the node's own radius (native/src/way.rs free_point);
- one grid per object and clearance key round(radius x 1e4), built at the first member's clearance, the fingers in
  order. A grid depends only on the object, so a grasp's fields depend only on its object, palm pose and hand joints: a
  build on some grasps gives their fields of a build on all;
- storage: the 3 mm solve's every second cell, round(E / 0.1 mm) as uint16;
- the D1 fill (kappa 1): + round(kappa max(r - sd, 0) / unit) at the stored cells, sd the mesh signed distance at
  origin(float32) + i x 6 mm, r = the node's float32 radius.

``plan`` lists the grasps of a new grasp set whose builder inputs differ from an old set's (new ids included), ``merge``
writes the new set's table from the old table's fields of the other grasps and an update build on the listed ones
(``build --grasps``), ``check`` reads the table as HandNodeWay would, ``bind`` writes the header file that ties the
table to the training's target set (training refuses a table without it).

``build`` runs on every CPU the process may use and writes one file per object to ``--parts`` (default: next to the
table) before it puts the table together: a build that stopped goes on, and several machines share the work when each
runs ``build --only-parts`` on one shared folder.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import kestrel_native  # noqa: E402

from manipulation.tasks.kestrel.task.guidance.hand_nodes import HAND_NODE_ASSET_DIR, HAND_NODES_PATH  # noqa: E402
from scripts.kestrel.claims import claim  # noqa: E402

# The grid's cell, the table's step in cells, its unit, and its fill inside the clearance: native/src/way.rs.
VOX, STEP, UNIT, KAPPA = 0.003, 2, 1.0e-4, 1.0
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
TIP_CONSTANTS = ("focal_dp", "focal_elastomer", "clear", "dp_links", "elastomer_links")
# The per-grasp arrays (rows: grasps, columns: fingers); every other array is the table's own.
FIELD_ARRAYS = ("target_ids", "has", "origin", "shape", "offset", "data", "centre", "stats")


def fingertips() -> list[dict]:
    """The distal nodes of the node file in finger order."""
    nodes = json.loads(HAND_NODES_PATH.read_text())["nodes"]
    return [next(n for n in nodes if n["finger"] == f and n["segment"] == "DP") for f in FINGERS]


def cache_members(radii: list[float]) -> list[tuple[float, list[int]]]:
    """The grid cache: (grid clearance = the first member's radius, members) per key round(r x 1e4)."""
    groups: dict[int, tuple[float, list[int]]] = {}
    for i, r in enumerate(radii):
        groups.setdefault(round(r * 1e4), (r, []))[1].append(i)
    return list(groups.values())


def build_object(job) -> list[dict]:
    """Every fingertip field of one object's grasps: job = (geometry path, scale, [(grasp id, palm p, palm q,
    hand q dict)]). The fields are solved in native/src/way.rs, on every CPU the process may use."""
    from manipulation.robots.h22_kinematics import H22_ROOT_LINK_NAME, H22_URDF_PATH
    from manipulation.tasks.kestrel.core.mdp.reference_patches import link_transforms

    geometry, scale, grasps = job
    with np.load(geometry, allow_pickle=False) as g:
        v = g["visual_points"].astype(np.float32) * np.float32(scale)
        f = g["visual_faces"].astype(np.int32)
    nodes = fingertips()
    radii = [float(n["radius_m"]) for n in nodes]
    clearance = {a: clear for clear, members in cache_members(radii) for a in members}
    places, fields = [], []
    for gid, p, q, h in grasps:
        frames = link_transforms(H22_URDF_PATH, H22_ROOT_LINK_NAME, p, q, h)
        for a, n in enumerate(nodes):
            frame = frames[n["link"]]
            centre = frame[:3, :3] @ np.asarray(n["offset_link_m"], np.float64) + frame[:3, 3]
            places.append((gid, a))
            fields.append((clearance[a], radii[a], centre.tolist()))
    return [{"grasp": gid, "slot": a, "origin": origin, "shape": np.asarray(shape, np.int32), "data": data,
             "centre": np.asarray(centre, np.float32), "stats": list(stats)}
            for (gid, a), (origin, shape, data, centre, stats)
            in zip(places, kestrel_native.way_fields(v, f, fields), strict=True)]


def grasp_inputs(target_set) -> dict[int, tuple]:
    """Per grasp id what its fields are built from: (object geometry asset, scale, palm position, palm quaternion,
    hand joint angles by name)."""
    names = target_set.metadata["joint_names"]
    out = {}
    for s, t in enumerate(target_set.target_ids):
        o = int(target_set.arrays["object_slot"][s])
        q = np.asarray(target_set.arrays["hand_q_rad"][s])
        out[int(t)] = (json.dumps(target_set.object_content(o)["geometry"], sort_keys=True),
                       float(target_set.metadata["objects"][o]["scale"]),
                       np.asarray(target_set.arrays["palm_position_object_m"][s]).tobytes(),
                       np.asarray(target_set.arrays["palm_quaternion_object_xyzw"][s]).tobytes(),
                       tuple(sorted(zip(names, q.tolist()))))
    return out


def stale_grasps(before: dict, after: dict) -> list[int]:
    """The grasps of the new set (``after``: grasp_inputs) that are new or whose inputs differ from the old set's."""
    return sorted(g for g, inputs in after.items() if before.get(g) != inputs)


def grasp_jobs(target_set, grasp_ids=None) -> list[tuple]:
    """One job per object of a grasp TargetSet (target id = grasp id), its grasps sorted by id."""
    from manipulation.tasks.kestrel.core.targets.target_set import load

    ts = load(target_set)
    names = ts.metadata["joint_names"]
    wanted = None if grasp_ids is None else set(int(g) for g in grasp_ids)
    jobs = {}
    for s, t in enumerate(ts.target_ids):
        if wanted is not None and int(t) not in wanted:
            continue
        o = int(ts.arrays["object_slot"][s])
        jobs.setdefault(o, []).append((int(t), ts.arrays["palm_position_object_m"][s].copy(),
                                       ts.arrays["palm_quaternion_object_xyzw"][s].copy(),
                                       dict(zip(names, ts.arrays["hand_q_rad"][s].tolist()))))
    if wanted is not None and len(wanted) != sum(len(g) for g in jobs.values()):
        raise ValueError("Some of the given grasp ids are not in the grasp set.")
    return [(str(ts.resolve_asset(o, "geometry")), ts.metadata["objects"][o]["scale"], sorted(g, key=lambda x: x[0]))
            for o, g in sorted(jobs.items())]


def write_table(records: list[dict], grasp_ids: list[int], path: Path) -> dict:
    """The table in the training file's layout and keys (D1 already applied; ``fill`` keys as wr_dfill)."""
    row = {g: i for i, g in enumerate(grasp_ids)}
    T, N = len(grasp_ids), len(FINGERS)
    has = np.zeros((T, N), bool); origin = np.zeros((T, N, 3), np.float32); shape = np.zeros((T, N, 3), np.int32)
    offset = np.zeros((T, N), np.int64); centre = np.zeros((T, N, 3), np.float32)
    data, at, stats = [], 0, []
    for r in sorted(records, key=lambda r: (row[r["grasp"]], r["slot"])):
        i, a = row[r["grasp"]], r["slot"]
        has[i, a], offset[i, a] = True, at
        origin[i, a], shape[i, a], centre[i, a] = r["origin"], r["shape"], r["centre"]
        data.append(r["data"]); at += len(r["data"]); stats.append([r["grasp"], a, *r["stats"]])
    document = json.loads((HAND_NODE_ASSET_DIR / "fingertip_constants.json").read_text())
    const = {k: np.array(document[k], str if k.endswith("links") else np.float32) for k in TIP_CONSTANTS}
    arrays = dict(version=np.int32(2), target_ids=np.array(grasp_ids, np.int64), has=has, origin=origin, shape=shape,
                  offset=offset, spacing=np.float32(VOX * STEP), unit=np.float32(UNIT), data=np.concatenate(data),
                  centre=centre, stats=np.array(stats, float), fill=np.array("nearest_free_plus_kappa_depth"),
                  fill_kappa=np.float32(KAPPA), fill_source=np.array("evalbench way_tables (D1 at build)"), **const)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)
    return {"path": str(path), "fields": int(has.sum()), "cells": at, "missing": int((~has).sum())}


def read_records(path: Path, grasp_ids) -> tuple[list[dict], dict]:
    """(the given grasps' field records, as build_object returns them, the table's own arrays) of a written table."""
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    stats = {(int(s[0]), int(s[1])): [float(v) for v in s[2:]] for s in arrays["stats"]}
    row = {int(g): i for i, g in enumerate(arrays["target_ids"])}
    records = []
    for g in (int(g) for g in grasp_ids):
        i = row[g]
        if not arrays["has"][i].all():
            raise ValueError(f"{path}: grasp {g} lacks fields")
        for a in range(arrays["has"].shape[1]):
            start = int(arrays["offset"][i, a])
            records.append({"grasp": g, "slot": a, "origin": arrays["origin"][i, a],
                            "shape": arrays["shape"][i, a], "centre": arrays["centre"][i, a],
                            "data": arrays["data"][start:start + int(np.prod(arrays["shape"][i, a]))],
                            "stats": stats[(g, a)]})
    return records, {k: v for k, v in arrays.items() if k not in FIELD_ARRAYS}


def write_part(records: list[dict], path: Path) -> None:
    """One object's fields in a file of their own."""
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(temporary, "wb") as file:
        np.savez(file, data=np.concatenate([r["data"] for r in records]),
                 **{k: np.stack([r[k] for r in records])
                    for k in ("grasp", "slot", "origin", "shape", "centre", "stats")})
    temporary.replace(path)


def read_part(path: Path) -> list[dict]:
    with np.load(path, allow_pickle=False) as z:
        part = {k: z[k] for k in z.files}
    ends = np.cumsum(part["shape"].prod(1, dtype=np.int64))
    return [{"grasp": int(part["grasp"][i]), "slot": int(part["slot"][i]), "data": data,
             "stats": part["stats"][i].tolist(), **{k: part[k][i] for k in ("origin", "shape", "centre")}}
            for i, data in enumerate(np.split(part["data"], ends[:-1]))]


def run(jobs, parts: Path) -> None:
    """Every object's file in ``parts`` that is not there yet; several processes share the work (claims.py)."""
    parts.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    def one(job) -> None:
        path = part_file(parts, job)
        if not path.exists() and claim(parts, path.name):
            write_part(build_object(job), path)
            print(f"[WAY] {path.name}: {len(job[2])} grasps, {time.perf_counter() - start:.0f} s", flush=True)

    with ThreadPoolExecutor(2) as pool:  # the solver is parallel itself; the second object fills the end of the first
        list(pool.map(one, jobs))


def part_file(parts: Path, job) -> Path:
    return parts / f"{min(g[0] for g in job[2])}.npz"  # the object's first grasp names it


def _ids(text: str | None):
    if text is None:
        return None
    raw = Path(text[1:]).read_text() if text.startswith("@") else text
    return sorted({int(v) for v in raw.replace(",", " ").split()})


def build(args) -> int:
    jobs = grasp_jobs(args.grasp_set, _ids(args.grasps))
    if args.objects is not None:
        a, b = (int(v) for v in args.objects.split(":"))
        jobs = jobs[a:b]
    parts = args.parts or args.tip.with_name(args.tip.name + ".parts")
    run(jobs, parts)
    if args.only_parts:
        return 0
    ids = sorted(g[0] for j in jobs for g in j[2])
    records = [r for j in jobs for r in read_part(part_file(parts, j))]
    summary = write_table(records, ids, args.tip)
    summary.update(grasps=len(ids), objects=len(jobs))
    print(json.dumps(summary, indent=1), flush=True)
    return 0


def plan(args) -> int:
    from manipulation.tasks.kestrel.core.targets.target_set import load

    old, new = load(args.old_set), load(args.new_set)
    before, after = grasp_inputs(old), grasp_inputs(new)
    stale = stale_grasps(before, after)
    document = {"old_set": old.digest, "new_set": new.digest, "stale": stale,
                "reused": sorted(set(after) - set(stale)), "new": sorted(set(after) - set(before)),
                "removed": sorted(set(before) - set(after))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document) + "\n")
    print(f"[WAY PLAN] {json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in document.items()})}",
          flush=True)
    return 0


def merged_records(reused, stale, old: Path, update: Path | None) -> list[dict]:
    """The fields of the reused grasps from the old table and of the stale ones from the update table; the tables' own
    arrays must agree."""
    records, own = read_records(old, reused)
    if update is not None:
        fresh, update_own = read_records(update, stale)
        if own.keys() != update_own.keys() or any(not np.array_equal(own[k], update_own[k]) for k in own):
            raise ValueError("the old and the update table differ outside the grasps' fields")
        records += fresh
    return records


def merge(args) -> int:
    from manipulation.tasks.kestrel.core.targets.target_set import load

    new = load(args.new_set)
    document = json.loads(args.plan.read_text())
    if document["new_set"] != new.digest:
        raise SystemExit(f"{args.plan} plans another set")
    if (args.update_tip is None) != (not document["stale"]):
        raise SystemExit("give the update table exactly when the plan has stale grasps")
    records = merged_records(document["reused"], document["stale"], args.old_tip, args.update_tip)
    ids = sorted(int(t) for t in new.target_ids)
    if sorted(document["reused"] + document["stale"]) != ids:
        raise SystemExit(f"{args.plan}: the reused and stale grasps are not the set's")
    summary = write_table(records, ids, args.tip)
    summary.update(reused=len(document["reused"]), stale=len(document["stale"]))
    print(f"[WAY MERGE] {json.dumps(summary)}", flush=True)
    return 0


def check(args) -> int:
    """The table as HandNodeWay reads it: its DP links thumb .. pinky and focal_dp equal the training's node file
    (float32, atol 1e-8); the rows the grasp set's ids in order (``--partial``: a subset); every grid present, at least
    2 cells a side and inside the data; with ``--rest-set`` every target of the rest-mode set maps to a grasp row."""
    from manipulation.tasks.kestrel.core.targets.target_set import load
    from manipulation.tasks.kestrel.task.guidance.hand_nodes import TIP_TABLE_KEYS, load_hand_nodes

    problems = []
    with np.load(args.tip, allow_pickle=False) as z:
        missing = [k for k in TIP_TABLE_KEYS if k not in z.files]
        if missing:
            raise SystemExit(f"{args.tip} lacks {missing}")
        tip = {k: z[k] for k in TIP_TABLE_KEYS}
    nodes = load_hand_nodes()
    if [str(x) for x in tip["dp_links"]] != [f"right_{f}_DP" for f in FINGERS]:
        problems.append(f"dp_links {tip['dp_links'].tolist()}")
    for name, finger, segment, own in zip(nodes.names, nodes.fingers, nodes.segments, nodes.offsets_m):
        if segment == "DP":
            offset = np.asarray(tip["focal_dp"], np.float32)[FINGERS.index(finger)]
            if not np.allclose(np.float32(own), offset, rtol=0.0, atol=1e-8):
                problems.append(f"node {name} offset {offset} vs the node file's {own}")
    base = load(args.grasp_set)
    base_ids = np.asarray(sorted(int(t) for t in base.target_ids), np.int64)
    ids, has = np.asarray(tip["target_ids"], np.int64), np.asarray(tip["has"], bool)
    subset = np.isin(ids, base_ids).all() and (np.diff(ids) > 0).all()
    if not (subset if args.partial else np.array_equal(ids, base_ids)):
        problems.append(f"rows are not the grasp set's ids ({len(ids)} rows)")
    if not has.all():
        problems.append(f"{int((~has).sum())} (grasp, fingertip) grids absent")
    end = np.asarray(tip["offset"], np.int64) + np.asarray(tip["shape"], np.int64).prod(-1)
    if (tip["shape"] < 2).any() or end[has].max() > len(tip["data"]) or tip["data"].max() > np.iinfo(np.int16).max:
        problems.append("a grid outside the data, below 2 cells or above the lookup's int16")
    report = {"tip": str(args.tip), "grasp_set": str(base.path), "grasp_digest": base.digest, "partial": args.partial,
              "spacing": float(tip["spacing"]), "unit": float(tip["unit"]), "rows": len(ids), "grids": int(has.sum())}
    if args.rest_set is not None:
        rest = load(args.rest_set)
        grasp, rows = rest.grasp_ids(), set(ids.tolist())
        unmapped = [int(t) for t in rest.target_ids if int(grasp[int(t)]) not in rows]
        if unmapped:
            problems.append(f"{len(unmapped)} rest-mode targets without a grasp row, e.g. {unmapped[:4]}")
        report.update(rest_set=str(rest.path), rest_digest=rest.digest, rest_targets=int(len(rest.target_ids)),
                      rest_grasps=len({int(grasp[int(t)]) for t in rest.target_ids}))
    report["problems"] = problems
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)
    return 1 if problems else 0


def bind(args) -> int:
    from manipulation.tasks.kestrel.core.targets.target_set import load
    from manipulation.tasks.kestrel.task.guidance.hand_nodes import bind_way_table

    producer = {"producer": "scripts/kestrel/task/way/way_tables.py"}
    bind_way_table(load(args.rest_set).digest, args.tip, provenance=[producer])
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--grasp-set", required=True)
    b.add_argument("--tip", type=Path, required=True)
    b.add_argument("--grasps", default=None, help="grasp ids (comma or space separated, or @file): only these")
    b.add_argument("--objects", default=None, help="a:b: the grasp set's objects a..b-1 only (a dry run)")
    b.add_argument("--parts", type=Path, default=None, help="folder of the objects' files (default: TIP.parts)")
    b.add_argument("--only-parts", action="store_true", help="write the objects' files, not the table")
    p = sub.add_parser("plan")
    p.add_argument("--old-set", required=True)
    p.add_argument("--new-set", required=True)
    p.add_argument("--output", type=Path, required=True)
    m = sub.add_parser("merge")
    m.add_argument("--new-set", required=True)
    m.add_argument("--plan", type=Path, required=True)
    m.add_argument("--old-tip", type=Path, required=True)
    m.add_argument("--update-tip", type=Path, default=None)
    m.add_argument("--tip", type=Path, required=True)
    c = sub.add_parser("check")
    c.add_argument("--grasp-set", required=True)
    c.add_argument("--rest-set", default=None)
    c.add_argument("--tip", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True)
    c.add_argument("--partial", action="store_true")
    h = sub.add_parser("bind")
    h.add_argument("--rest-set", required=True)
    h.add_argument("--tip", type=Path, required=True)
    args = parser.parse_args()
    return {"build": build, "plan": plan, "merge": merge, "check": check, "bind": bind}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())

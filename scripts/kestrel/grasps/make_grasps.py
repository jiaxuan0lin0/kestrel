"""Step 4 of train/prepare.sh on all GPUs: from source grasps to grasps that hold their object in the training's
physics.

    python scripts/kestrel/grasps/make_grasps.py split GRASPS PIECES --pieces 8 --sizes "0.8 1 1.2"
    python scripts/kestrel/grasps/make_grasps.py work PIECES --assets OBJECTS --dexonomy DIR --python PYTHON
    python scripts/kestrel/grasps/make_grasps.py join PIECES OUTPUT

A piece has some of the objects with all their grasps. ``work`` takes pieces until none is left (claims.py), so start
one per GPU on every machine. For a piece it runs Dexonomy's refinement on its share of the CPUs and select_grasps.py on
its GPU, and both again, with the next seed, for the targets that are still without a grasp. A rerun continues.
OUTPUT gets dataset/ and report.csv with the rows in the order of GRASPS; dataset/ can be the source of another set and
is then taken as it is. The measurements stay in PIECES/<piece>/selected/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.kestrel.claims import claim  # noqa: E402

TARGETS_LEFT = 3  # select_grasps.py: some targets have no grasp yet
OBJECT_ARRAYS = ("object_name", "points", "rest_quat_xyzw", "rest_height")
CONTACT_ARRAYS = ("contact_link", "contact_point_object_m", "contact_normal_object", "contact_separation_m")


def take_rows(data: dict[str, np.ndarray], rows: np.ndarray) -> dict[str, np.ndarray]:
    """The grasps ``rows`` of a shard, in this order, with their contacts; the objects stay as they are."""
    offset = data["contact_offset"].astype(np.int64)
    entries = np.concatenate([np.arange(offset[row], offset[row + 1]) for row in rows])
    counts = np.diff(data["contact_offset"])[rows]
    out = {"contact_offset": np.concatenate([[0], np.cumsum(counts)]).astype(data["contact_offset"].dtype)}
    for key, value in data.items():
        if key in (*OBJECT_ARRAYS, "joint_names"):
            out[key] = value
        elif key in CONTACT_ARRAYS:
            out[key] = value[entries]
        elif key != "contact_offset":
            out[key] = value[rows]
    return out


def read_shard(folder: Path) -> dict[str, np.ndarray]:
    with np.load(folder / "shard_000.npz", allow_pickle=False) as shard:
        return {key: shard[key] for key in shard.files}


def split(args) -> None:
    data = read_shard(args.grasps)
    meta = json.loads((args.grasps / "meta.json").read_text())
    _, model = np.unique(np.stack([data["object_index"], data["obj_scale"]]), axis=1, return_inverse=True)
    model = model.reshape(-1)
    count = min(args.pieces, int(model.max()) + 1)
    for piece, models in enumerate(np.array_split(np.arange(model.max() + 1), count)):
        rows = np.flatnonzero(np.isin(model, models))
        folder = args.output / str(piece) / "source"
        folder.mkdir(parents=True)
        np.savez(folder / "shard_000.npz", **take_rows(data, rows))
        (folder / "meta.json").write_text(json.dumps(meta | {"grasps": len(rows), "sizes": args.sizes}, indent=1))
        np.save(folder.parent / "rows.npy", rows)
    print(f"{len(model)} grasps in {count} pieces: {args.output}")


def make(folder: Path, args) -> None:
    """One piece: export, then rounds of refinement and selection."""
    def run(*command, **options) -> int:
        print("+", *command, flush=True)
        return subprocess.run([str(word) for word in command], **options).returncode

    def dexonomy(*command) -> None:
        words = [args.python, "-m", "dexonomy.realistic.refine", *command]
        if run(*words, cwd=args.dexonomy, env=os.environ | {"PYTHONPATH": str(args.dexonomy)}):
            raise SystemExit(f"{folder}: Dexonomy failed")

    programs = ROOT / "scripts/kestrel/grasps"
    source, objects, out, selected = folder / "source", folder / "input/objects", folder, folder / "selected"
    cells = folder / "input/cells.json"
    if not cells.is_file() and run(sys.executable, programs / "export_dexonomy_inputs.py", "--shard",
                                   source / "shard_000.npz", "--assets", args.assets, "--output", folder / "input"):
        raise SystemExit(f"{folder}: the export failed")
    candidates = []
    for number in range(args.rounds):
        if not (out / "refined/summary.json").is_file():  # its last file
            for old in ("init", "refined"):
                shutil.rmtree(out / old, ignore_errors=True)
            dexonomy("init", "--shard", source / "shard_000.npz", "--objects", objects, "--source", "orig",
                     "--output", out / "init")
            dexonomy("run", "--init", out / "init", "--mode", "evolve", "--cells", cells, "--spring-steps", 60,
                     "--seed", number, "--workers", args.workers, "--output", out / "refined")
        candidates += ["--candidates", source, out / "refined/candidates.npz"]
        status = run(sys.executable, programs / "select_grasps.py", *candidates, "--assets", args.assets,
                     "--output", selected)
        if status == 0:
            return
        if status != TARGETS_LEFT:
            raise SystemExit(f"{folder}: select_grasps.py failed")
        out = selected / f"next_{number + 1}"
        source, objects = out / "source", out / "objects"
    raise SystemExit(f"{folder}: some targets have no grasp after {args.rounds} rounds")


def work(args) -> None:
    for name in ("assets", "dexonomy"):
        setattr(args, name, getattr(args, name).resolve())
    for folder in sorted(args.pieces.resolve().iterdir()):
        if not (folder / "source").is_dir() or (folder / "selected/report.csv").is_file():
            continue
        if claim(args.pieces, folder.name):
            make(folder, args)


def join(args) -> None:
    folders = sorted(folder.parent for folder in args.pieces.glob("*/source"))
    shards = [read_shard(folder / "selected/dataset") for folder in folders]
    rows = np.concatenate([np.load(folder / "rows.npy") for folder in folders])
    joined = {key: value if key in (*OBJECT_ARRAYS, "joint_names") else np.concatenate([shard[key] for shard in shards])
              for key, value in shards[0].items() if key != "contact_offset"}
    counts = np.concatenate([np.diff(shard["contact_offset"]) for shard in shards])
    joined["contact_offset"] = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    folder = args.output / "dataset"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "shard_000.npz", **take_rows(joined, np.argsort(rows)))
    meta = json.loads((folders[0] / "selected/dataset/meta.json").read_text())
    meta |= {"dataset_name": args.output.name, "grasps": len(rows)}
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    lines = []
    for piece in folders:
        numbers = np.load(piece / "rows.npy")
        with (piece / "selected/report.csv").open(newline="") as file:
            header, *report = csv.reader(file)
        lines += [[int(numbers[int(line[0])]), *line[1:]] for line in report]
    for path in (folder / "tested.csv", args.output / "report.csv"):
        with path.open("w", newline="") as file:
            csv.writer(file).writerows([header, *sorted(lines)])
    print(f"{len(rows)} grasps: {folder}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parts = parser.add_subparsers(required=True)
    part = parts.add_parser("split")
    part.add_argument("grasps", type=Path, help="folder with shard_000.npz and meta.json")
    part.add_argument("output", type=Path, help="a new folder")
    part.add_argument("--pieces", type=int, required=True, help="at most one per object model")
    part.add_argument("--sizes", default="1", help="the sizes of the grasps, for the record")
    part.set_defaults(run=split)
    part = parts.add_parser("work")
    part.add_argument("pieces", type=Path)
    part.add_argument("--assets", type=Path, required=True, help="object models: manifest.json and usd/")
    part.add_argument("--dexonomy", type=Path, required=True, help="the repository of Dexonomy")
    part.add_argument("--python", required=True, help="the Python of its environment")
    part.add_argument("--rounds", type=int, default=4)
    part.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    part.set_defaults(run=work)
    part = parts.add_parser("join")
    part.add_argument("pieces", type=Path)
    part.add_argument("output", type=Path)
    part.set_defaults(run=join)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

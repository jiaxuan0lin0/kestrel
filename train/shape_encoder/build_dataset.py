"""Shape-pretraining data: export the source pack (local), build the dataset from it (any GPU machine), merge shards.

    export-sources  recorded clouds + closed meshes + eligible scales -> one sources.npz (needs the local datasets)
    build           source packs -> shapes.npz + manifest.json, or one shard of it with --num-shards/--shard-index
    merge           join the shards of a sharded build into shapes.npz + manifest.json
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from manipulation.tasks.kestrel.core.data_root import DATASETS  # noqa: E402
from train.shape_encoder.dataset import (  # noqa: E402
    DEX_CUBE_NAME,
    ShapeDatasetCfg,
    assemble_shape_arrays,
    build_shape_arrays,
    collect_sources,
    file_sha256,
    read_shape_parts,
    read_source_packs,
    shard_range,
    write_shape_dataset,
    write_shape_part,
    write_source_pack,
)

# These objects always stay in the training split.
TRAINING_OBJECTS = (
    "core_mug_b811555ccf5ef6c4948fa2daa427fe1f",
    "core_bottle_75bf30ec68b8477e7099d25c8e75cf58",
    "sem_Stapler_586f90ea05f62bd36379618f01f885e3",
    DEX_CUBE_NAME,
)


def _cfg(args, names) -> ShapeDatasetCfg:
    return ShapeDatasetCfg(resamples=args.resamples, seed=args.seed,
                           force_train=tuple(n for n in TRAINING_OBJECTS if n in set(names)))


def _digest(paths: list[Path]) -> str:
    return " ".join(file_sha256(path) for path in paths)


def _provenance(paths: list[Path], pack_provenance: dict) -> dict:
    return {"sources": [{"path": str(path), "sha256": file_sha256(path)} for path in paths], "packs": pack_provenance}


def export_sources(args) -> int:
    sources, provenance = collect_sources(args.dataset, args.v2, args.dex_cube, limit=args.limit)
    write_source_pack(args.output, sources, provenance)
    print(json.dumps({"objects": len(sources), "output": str(args.output), "sha256": file_sha256(args.output)}))
    return 0


def build(args) -> int:
    sources, pack_provenance = read_source_packs(args.sources)
    cfg = _cfg(args, [s.name for s in sources])
    rows = shard_range(len(sources), args.num_shards, args.shard_index)
    print(f"[SHAPE] shard {args.shard_index}/{args.num_shards}: objects {rows.start}-{rows.stop - 1} of "
          f"{len(sources)} on {args.device}", flush=True)
    arrays = build_shape_arrays([sources[i] for i in rows], cfg, device=args.device)
    if args.num_shards == 1:
        manifest = write_shape_dataset(args.output, assemble_shape_arrays([arrays], cfg), cfg,
                                       _provenance(args.sources, pack_provenance))
        print(json.dumps({k: manifest[k] for k in ("objects", "objects_per_source", "split_counts")}))
    else:
        part = args.output / "parts" / f"part_{args.shard_index:03d}_of_{args.num_shards:03d}.npz"
        write_shape_part(part, arrays, cfg, shards=args.num_shards, index=args.shard_index,
                         sources_sha256=_digest(args.sources))
        print(f"[SHAPE] wrote {part}")
    return 0


def merge(args) -> int:
    sources, pack_provenance = read_source_packs(args.sources)
    cfg = _cfg(args, [s.name for s in sources])
    parts, meta = read_shape_parts(args.output / "parts", args.num_shards)
    if meta["sources_sha256"] != _digest(args.sources):
        raise ValueError("The shards were built from different source packs.")
    if meta["config"] != json.loads(json.dumps(asdict(cfg))):
        raise ValueError("The shards were built with different settings than this merge.")
    arrays = assemble_shape_arrays(parts, cfg)
    if arrays["object_name"].tolist() != [s.name for s in sources]:
        raise ValueError("The shards do not cover the source packs exactly once, in order.")
    manifest = write_shape_dataset(args.output, arrays, cfg, _provenance(args.sources, pack_provenance))
    print(json.dumps({k: manifest[k] for k in ("objects", "objects_per_source", "split_counts")}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    export = commands.add_parser("export-sources", help="Write sources.npz from the local datasets.")
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--dataset", type=Path, default=DATASETS / "h22_grasp_rows",
                        help="Merged dataset with the recorded per-object clouds (shard 'points').")
    export.add_argument("--v2", type=Path, default=DATASETS / "h22_grasp_rows_v2",
                        help="v2 package: objects.npz (eligible scales) and geometry/ (closed visual meshes).")
    export.add_argument("--dex-cube", type=Path,
                        default=PROJECT_ROOT / "assets" / "objects" / "dex_cube" / "dex_cube_6cm.npz")
    export.add_argument("--limit", type=int, default=None, help="Only the first N v2 objects (tests).")
    export.set_defaults(run=export_sources)

    for name, run, help_text in (("build", build, "Build the dataset (or one shard) from sources.npz."),
                                 ("merge", merge, "Join the shards of a sharded build.")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--sources", type=Path, nargs="+", required=True, help="Source packs, read in this order.")
        command.add_argument("--output", type=Path, required=True, help="Dataset directory.")
        command.add_argument("--num-shards", type=int, default=1)
        command.add_argument("--resamples", type=int, default=8)
        command.add_argument("--seed", type=int, default=42)
        if name == "build":
            command.add_argument("--shard-index", type=int, default=0)
            command.add_argument("--device", default="cuda:0")
        command.set_defaults(run=run)
    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())

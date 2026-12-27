"""Print the newest complete checkpoint of a run, or nothing.

    python train/find_checkpoint.py RUNS/NAME

A checkpoint is model_<update>.pt plus one shard per GPU in rank_shards/ next to it.
"""
import re
import sys
from pathlib import Path

SHARD = re.compile(r"it(\d+)\.rank(\d+)of(\d+)\.shard\.pt")


def complete_updates(folder: Path) -> set[int]:
    shards, sizes = {}, {}
    for path in (folder.iterdir() if folder.is_dir() else ()):
        if match := SHARD.fullmatch(path.name):
            update, rank, size = map(int, match.groups())
            shards.setdefault(update, set()).add(rank)
            sizes[update] = size
    return {update for update, size in sizes.items() if shards[update] >= set(range(size))}


def newest(run: Path) -> Path | None:
    found = []
    for folder in (run.iterdir() if run.is_dir() else ()):
        if folder.is_dir():
            models = ((folder / f"model_{update}.pt", update) for update in complete_updates(folder / "rank_shards"))
            found += [(update, model.stat().st_mtime, model) for model, update in models if model.is_file()]
    return max(found)[2] if found else None


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    if checkpoint := newest(Path(sys.argv[1])):
        print(checkpoint.resolve())

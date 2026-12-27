"""Print the newest complete checkpoint of a run, or nothing.

    python train/find_checkpoint.py RUNS/NAME

A checkpoint is model_<update>.pt plus two files per GPU in rank_shards/ next to it: the shard and the stored states of
the continuation pool. Training keeps the stored states of the newest checkpoint only, so older ones do not count.
"""
import re
import sys
from pathlib import Path

SHARD = re.compile(r"it(\d+)_[0-9a-f]+\.rank(\d+)of(\d+)\.shard\.pt")
ROWS = re.compile(r"continuation_pool_rows_it(\d+)_[0-9a-f]+\.rank(\d+)\.pt")


def complete_updates(folder: Path) -> set[int]:
    shards, rows, sizes = {}, {}, {}
    names = [path.name for path in folder.iterdir()] if folder.is_dir() else []
    for name in names:
        if match := SHARD.fullmatch(name):
            update, rank, size = map(int, match.groups())
            shards.setdefault(update, set()).add(rank)
            sizes[update] = size
        elif match := ROWS.fullmatch(name):
            update, rank = map(int, match.groups())
            rows.setdefault(update, set()).add(rank)
    return {update for update, size in sizes.items()
            if shards[update] >= set(range(size)) and rows.get(update, set()) >= set(range(size))}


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

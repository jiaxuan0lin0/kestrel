"""The near start row table of the top-row cap (user 12-21; core/mdp/arm_starts.py read_near_start_rows): per target
of the set, orientation and start level - every (orientation, level) pair of the arm start table - the ladder row h0 a
native near start of that pair starts at.

A near start puts the hand at the target's reference palm pose in the object frame with the joints at the level times
the grasp hand; its h0 is the ladder's start scan of the written pose (ladder.start_top: no contact, the palm and pad
bands, the reach criterion). ``classify`` runs the training's own reset on one rank's targets (WORLD_SIZE / RANK as
the training's rank had them): every environment pinned (ArmMountedResetMixin.pin_starts) to one pair at its first
stored cell, the cell centre and no table shift, one env.reset() per batch, then the scanned h0 (ladder.h0) where the
reset wrote that near start (-1 for the hover fallback and for a level without a pair). ``merge`` joins the ranks
per target in id order (each target's block of orientation rows, the arm start table's order).

    cd <run tree> && PYTHONPATH=<run tree> python near_start_rows.py classify --rank R --out DIR -- \
        --task Isaac-Kestrel-FR3-H22-v0 --target-set TS --num_envs 8192 --seed 42 --device cuda:0 \
        <the run's overrides>
    python near_start_rows.py merge --out TABLE.npz DIR/rank_*.npz

The reset reads a row table itself (near_start_row_table_path): any table of the set serves, since every start here is
pinned. A new set has none yet: ``blank`` writes one without any known row.

    python near_start_rows.py blank --target-set TS --arm-starts .../arm_start_columns.npz --out BLANK.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

TASK = "Isaac-Kestrel-FR3-H22-v0"
SCHEMA = "fr3_near_start_rows"


def classify(args, rest) -> None:
    import train.train as T
    from manipulation.tasks.kestrel.registry import register_gym_tasks

    targs, passthrough = T._parser().parse_known_args(rest)
    register_gym_tasks()
    T._target_arguments(targs, passthrough)
    (device,) = T._parse_devices(targs.device)
    passthrough.extend(["--device", device])
    T._set_agent_device(passthrough, device)
    os.environ["WORLD_SIZE"], os.environ["RANK"] = str(args.world_size), str(args.rank)
    upstream = ["--task", targs.task, "--external_callback", "manipulation.tasks.register_tasks_for_isaaclab",
                *passthrough]
    args_cli = T._upstream_args(upstream, play=False)
    env_cfg, agent_cfg = T._task_configs(args_cli)

    import torch
    from isaaclab.app import launch_simulation
    from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env

    from manipulation.tasks.kestrel.core.mdp.arm_starts import KIND_HOVER, START_LEVELS
    from manipulation.tasks.kestrel.task.course.ladder import START_SOURCE_NATIVE_NEAR
    from manipulation.tasks.kestrel.core.task_state.tracker import get_task_state

    with launch_simulation(env_cfg, args_cli):
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = int(agent_cfg.seed) + args.rank
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        try:
            task = env.unwrapped
            term = task.event_manager.get_term_cfg("reset_scene").func
            table, ladder = term._arm_starts, get_task_state(task).ladder
            levels = len(START_LEVELS)
            slots = len(term._target_ids)
            # Every pair's slot, first stored cell, level and orientation row (the cell's decode), on the host once.
            pair_slot = torch.repeat_interleave(torch.arange(slots, device=table.slot_pair_count.device),
                                                table.slot_pair_count)
            stored = table.pair_first
            decoded = table.cells(stored, pair_slot)
            level = np.searchsorted(np.asarray(START_LEVELS, dtype=np.float32),
                                    decoded[7].cpu().numpy().astype(np.float32))
            orientation_row = decoded[9].cpu().numpy()
            pair_slot, stored = pair_slot.cpu().numpy(), stored.cpu().numpy()
            rows_total = len(table.bank_index)
            h0 = np.full((rows_total, levels), -1, dtype=np.int8)
            count, n = len(stored), task.num_envs
            fallbacks = 0
            print(f"[ROWS] rank {args.rank}: {slots} targets, {count} pairs, {n} envs", flush=True)
            started = time.time()
            for begin in range(0, count, n):
                end = min(begin + n, count)
                ids = torch.arange(end - begin, device=task.device)
                term.pin_starts(ids, torch.as_tensor(pair_slot[begin:end], device=task.device),
                                torch.as_tensor(stored[begin:end], device=task.device),
                                torch.ones(end - begin, dtype=torch.bool, device=task.device),
                                jitter=torch.zeros(end - begin, 3, device=task.device),
                                table_shift_m=torch.zeros(end - begin, device=task.device))
                env.reset()
                written = ((term.start_kind[ids] != KIND_HOVER)
                           & (ladder.start_source[ids] == START_SOURCE_NATIVE_NEAR)).cpu().numpy()
                rows = ladder.h0[ids].cpu().numpy()
                term.unpin_starts()
                h0[orientation_row[begin:end], level[begin:end]] = np.where(written, rows, -1)
                fallbacks += int((~written).sum())
                print(f"[ROWS] {end} / {count} ({time.time() - started:.0f} s), fallbacks {fallbacks}", flush=True)
            top_row = int(ladder.layout.final_hold_row) - 1
            first = table.slot_orientation_first.cpu().numpy()
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            np.savez(out / f"rank_{args.rank}.npz", target_ids=np.asarray(term._target_ids.cpu().numpy(), np.int64),
                     orientation_count=np.diff(np.append(first, rows_total)), h0=h0, top_row=np.int64(top_row),
                     levels=np.asarray(START_LEVELS, np.float32), target_set=np.str_(term._target_set.digest),
                     fallbacks=np.int64(fallbacks))
        finally:
            close_env(env)


def merge(args) -> None:
    parts = [np.load(path) for path in args.parts]
    top_rows = {int(p["top_row"]) for p in parts}
    digests = {str(p["target_set"]) for p in parts}
    levels = parts[0]["levels"]
    if len(top_rows) != 1 or len(digests) != 1 or any(not np.array_equal(p["levels"], levels) for p in parts):
        raise SystemExit("the parts disagree on the top row, the target set or the levels")
    # Every target's block of orientation rows, in target id order.
    blocks = []
    for p in parts:
        offsets = np.concatenate(([0], np.cumsum(p["orientation_count"])))
        blocks += [(int(t), p["h0"][offsets[k]:offsets[k + 1]]) for k, t in enumerate(p["target_ids"])]
    blocks.sort(key=lambda item: item[0])
    ids = np.array([t for t, _ in blocks], dtype=np.int64)
    if len(np.unique(ids)) != len(ids):
        raise SystemExit("a target appears in two parts")
    counts = np.array([len(b) for _, b in blocks], dtype=np.int64)
    h0 = np.concatenate([b for _, b in blocks]).astype(np.int8)
    (top_row,), (digest,) = top_rows, digests
    np.savez(args.out, schema=np.str_(SCHEMA), target_set=np.str_(digest), target_ids=ids,
             orientation_count=counts, h0=h0, top_row=np.int64(top_row), levels=levels)
    known = h0 >= 0
    summary = {"targets": int(len(ids)), "orientation_rows": int(len(h0)), "pairs_with_a_row": int(known.sum()),
               "fallbacks": int(sum(int(p["fallbacks"]) for p in parts)), "top_row": top_row,
               "top_share_of_pairs": float((h0[known] == top_row).mean()) if known.any() else None,
               "top_share_per_level": [float((h0[:, j][known[:, j]] == top_row).mean()) if known[:, j].any()
                                       else None for j in range(h0.shape[1])],
               "rows": {int(r): int((h0 == r).sum()) for r in np.unique(h0)}}
    Path(str(args.out) + ".json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def blank(args) -> None:
    """A table of the set in which no pair has a known row: only for ``classify`` on a set without a table."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from manipulation.tasks.kestrel.core.mdp.arm_starts import START_LEVELS
    from manipulation.tasks.kestrel.core.targets.target_set import load

    with np.load(args.arm_starts, allow_pickle=False) as table:
        ids, first = table["target_ids"], table["orientation_first"]
    h0 = np.full((int(first[-1]), len(START_LEVELS)), -1, dtype=np.int8)
    np.savez(args.out, schema=np.str_(SCHEMA), target_set=np.str_(load(args.target_set).digest), target_ids=ids,
             orientation_count=np.diff(first), h0=h0, top_row=np.int64(0), levels=np.asarray(START_LEVELS, np.float32))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("classify")
    c.add_argument("--rank", type=int, required=True)
    c.add_argument("--world-size", type=int, default=8)
    c.add_argument("--out", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--out", required=True)
    m.add_argument("parts", nargs="+")
    b = sub.add_parser("blank")
    b.add_argument("--target-set", required=True)
    b.add_argument("--arm-starts", required=True)
    b.add_argument("--out", required=True)
    args, rest = parser.parse_known_args()
    if args.mode == "classify":
        classify(args, rest[1:] if rest and rest[0] == "--" else rest)
    elif args.mode == "blank":
        blank(args)
    else:
        merge(args)


if __name__ == "__main__":
    sys.exit(main())

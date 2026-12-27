"""CPU proxy benchmark of the rank-local log's one gather_object per update (task/course/rank_local.py): each
rank builds its real per-target parts (LadderTargetSampler.metric_part, ContinuationPool._update_part with this update's
episode groups) padded to the run's largest local target count, gather_object sends them to rank 0 (pickle, gloo
transfer, unpickle) and rank 0 merges them (KestrelRunner._merge_rank_parts: the sampler's and the pool's merges);
one_process: what one process over every target spends producing the same metrics (its sampler's metrics and its
pool's after_update) - the part of the cost that is not the rank-local log's.
The targets and their sharding are a real TargetSet's (default newton_pilot100x10_restmodes: 5,030 targets on 100
rest-mode slots), partitioned as a run partitions them (core/targets/object_sharding.partition_objects by physical
object). A proxy: gloo on a few shared CPU cores, not NCCL between GPUs.

    python -m tests.kestrel.task.bench_rank_local_log --world-sizes 2 4 8 --layouts B A
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def shards(target_set_name: str, world_size: int):
    """Per rank its targets (ascending ids) and the selection's object index of each, as a run's configure_targets
    partitions the whole selection."""
    from manipulation.tasks.kestrel.core.scene.clone_strategy import object_identity
    from manipulation.tasks.kestrel.core.targets.object_sharding import partition_objects
    from manipulation.tasks.kestrel.core.targets.target_set import load

    target_set = load(target_set_name)
    selection = target_set.select(target_set.target_ids)
    keys = tuple(object_identity(target_object) for target_object in selection.objects)
    partition = partition_objects(selection.object_target_counts, keys, world_size)
    catalog = {slot: k for k, slot in enumerate(selection.object_slots)}
    objects = target_set.arrays["object_slot"]
    per_target = [(int(t), catalog[int(objects[slot])]) for t, slot in zip(selection.target_ids, selection.slots)]
    return [sorted((t, k) for t, k in per_target if k in set(shard)) for shard in partition]


def _one_process(everything, layout, labels):
    """Rank 0's reference: one process's sampler and pool over every target (what one process - and plan C's rank 0,
    from its replicated sampler - spends producing the same per-target metrics, without any gather)."""
    from manipulation.tasks.kestrel.core.targets.target_sampling import LadderTargetSampler
    from tests.kestrel.task.pool_fakes import PoolCodec, bare

    targets = tuple(t for t, _ in everything)
    objects = sorted({k for _, k in everything})
    # Every target its own grasp (the bench's per-grasp table as large as its per-target one: the upper bound).
    sampler = LadderTargetSampler(targets, torch.tensor([objects.index(k) for _, k in everything]), len(objects),
                                  "cpu", near_share=0.5, row_labels=labels, grasp_of_target=targets, reports=True)
    pool = bare(targets, PoolCodec(layout=layout), capacity=4)
    return sampler, pool


def _worker(rank, world_size, path, layout, mine, padded, iterations, episodes, out, everything):
    from manipulation.tasks.kestrel.core.targets.target_sampling import LadderTargetSampler
    from manipulation.tasks.kestrel.task.runner import KestrelRunner
    from tests.kestrel.task.pool_fakes import ERRORS, LAYOUTS, PoolCodec, bare, batch

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=600))
    try:
        labels = LAYOUTS[layout].labels()
        rows = len(labels)
        targets = tuple(t for t, _ in mine)
        objects = sorted({k for _, k in mine})
        sampler = LadderTargetSampler(targets, torch.tensor([objects.index(k) for _, k in mine]), len(objects), "cpu",
                                      near_share=0.5, row_labels=labels, grasp_of_target=targets, reports=False)
        codec = PoolCodec(layout=layout)
        pool = bare(targets, codec, rank=rank, world_size=world_size, capacity=4)
        pool.max_local_targets = padded
        runner = KestrelRunner.__new__(KestrelRunner)
        runner._rank_layout = {"max_local_targets": padded, "max_local_grasps": padded}
        runner._reset_sampler = SimpleNamespace(_target_sampler=sampler)
        runner._continuation_pool = pool
        generator = torch.Generator().manual_seed(rank)
        ids = torch.tensor(targets)
        # Some pool rows on every target (their per-target table is dense anyway).
        uid = 1
        for _ in range(2):
            pick = ids[torch.randint(0, len(ids), (min(256, 4 * len(ids)),), generator=generator)]
            pool.candidates.append(batch(codec.rows([True] * len(pick)), torch.zeros(len(pick), ERRORS),
                                         pick.tolist(), uid_start=uid))
            uid += len(pick)
            pool.before_update()
            pool.after_update()
        times = {"build": [], "gather": [], "merge": [], "bytes": [], "one_process": []}
        if rank == 0:
            whole_sampler, whole_pool = _one_process(everything, layout, labels)
        for _ in range(iterations):
            # This update's endings: the sampler's events and the pool's episode groups.
            pick = ids[torch.randint(0, len(ids), (episodes,), generator=generator)]
            slots = torch.searchsorted(ids, pick)
            sampler.apply(torch.stack((torch.arange(episodes), torch.full((episodes,), rank), torch.arange(episodes),
                                       slots, torch.randint(0, rows + 1, (episodes,), generator=generator),
                                       torch.randint(0, 2, (episodes,), generator=generator)), 1))
            pool.episode_groups.add(
                targets=pick, start=torch.randint(0, rows, (episodes,), generator=generator),
                sources=torch.randint(0, 2, (episodes,), generator=generator),
                errors=torch.rand(episodes, ERRORS, generator=generator), limits=torch.rand(episodes, 4, generator=generator),
                successes=torch.rand(episodes, generator=generator) < 0.5,
                finals=torch.rand(episodes, generator=generator) < 0.3,
                lengths=torch.randint(1, 900, (episodes,), generator=generator),
                highest=torch.randint(0, rows + 1, (episodes,), generator=generator),
                paid=torch.randint(0, rows + 1, (episodes,), generator=generator))
            dist.barrier()
            start = time.perf_counter()
            pool.after_update()
            payload = {"status": None, "times": (0.0, 0.0), "extras": {"extras": {}}, "part": runner._rank_part()}
            built = time.perf_counter()
            gathered = [None] * world_size if rank == 0 else None
            dist.gather_object(payload, gathered, dst=0)
            arrived = time.perf_counter()
            if rank == 0:
                runner._merge_rank_parts([p["part"] for p in gathered])
            merged = time.perf_counter()
            times["build"].append(built - start)
            times["gather"].append(arrived - built)
            times["merge"].append(merged - arrived)
            if rank == 0:
                import pickle
                times["bytes"].append(sum(len(pickle.dumps(p)) for p in gathered))
                start = time.perf_counter()
                whole_sampler.metrics()
                whole_pool.after_update()
                times["one_process"].append(time.perf_counter() - start)
        if rank == 0:
            with open(out, "w") as stream:
                json.dump(times, stream)
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-set", default="newton_pilot100x10_restmodes")
    parser.add_argument("--world-sizes", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--layouts", nargs="+", default=["R"])
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--episodes", type=int, default=300, help="counted endings per rank per update")
    parser.add_argument("--workdir", default=os.path.join(os.getcwd(), "logs", "bench_rank_local_log"))
    args = parser.parse_args()
    os.makedirs(args.workdir, exist_ok=True)
    rows = []
    for world_size in args.world_sizes:
        per_rank = shards(args.target_set, world_size)
        counts = [len(mine) for mine in per_rank]
        padded = max(counts)
        for layout in args.layouts:
            tag = f"W{world_size}_{layout}"
            rendezvous = os.path.join(args.workdir, f"{tag}.rdv")
            if os.path.exists(rendezvous):
                os.remove(rendezvous)
            out = os.path.join(args.workdir, f"{tag}.json")
            context = mp.get_context("spawn")
            everything = sorted(pair for mine in per_rank for pair in mine)
            processes = [context.Process(target=_worker, args=(rank, world_size, rendezvous, layout, per_rank[rank],
                                                               padded, args.iterations, args.episodes, out,
                                                               everything if rank == 0 else None))
                         for rank in range(world_size)]
            for process in processes:
                process.start()
            for process in processes:
                process.join()
                if process.exitcode:
                    raise RuntimeError(f"{tag}: a rank exited with {process.exitcode}")
            with open(out) as stream:
                times = json.load(stream)
            skip = 2  # warm-up
            median = {name: statistics.median(values[skip:]) for name, values in times.items()}
            worst = {name: max(values[skip:]) for name, values in times.items()}
            rows.append(dict(W=world_size, layout=layout, targets=sum(counts), T_max=padded, local=counts,
                             MB=median["bytes"] / 2**20, build_ms=1e3 * median["build"],
                             gather_ms=1e3 * median["gather"], merge_ms=1e3 * median["merge"],
                             total_ms=1e3 * (median["build"] + median["gather"] + median["merge"]),
                             total_max_ms=1e3 * (worst["build"] + worst["gather"] + worst["merge"]),
                             one_process_ms=1e3 * median["one_process"],
                             overhead_ms=1e3 * (median["build"] + median["gather"] + median["merge"]
                                                - median["one_process"])))
            print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rows[-1].items()}),
                  flush=True)


if __name__ == "__main__":
    main()

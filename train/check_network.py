"""Do the GPUs of all nodes reach each other, and how fast? train/slurm.sh starts it on every GPU of the job, through
train/launch.sh, before the training: a sum over all GPUs, as the training makes one of its gradients at every step."""
import os
import statistics
import time
from datetime import timedelta

import torch
import torch.distributed as dist

MEGABYTES = 80  # the gradients of the actor and the critic


def main() -> None:
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=3))
    rank, ranks = dist.get_rank(), dist.get_world_size()
    values = torch.empty(MEGABYTES * 250_000, device=device)
    times = []
    for _ in range(12):
        values.fill_(rank + 1)
        dist.barrier()
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        dist.all_reduce(values)
        torch.cuda.synchronize(device)
        times.append(time.perf_counter() - start)
        expected = ranks * (ranks + 1) / 2
        if not bool((values == expected).all()):
            raise SystemExit(f"check_network.py: rank {rank} got a wrong sum, {values[0].item()} instead of {expected}")
    slowest = torch.tensor(statistics.median(times[2:]), device=device)  # the first ones also open the connections
    dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
    if rank == 0:
        print(f"check_network.py: {ranks} GPUs on {os.environ['GROUP_WORLD_SIZE']} nodes reach each other; "
              f"a sum of {MEGABYTES} MB over all takes {1000 * slowest.item():.0f} ms", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

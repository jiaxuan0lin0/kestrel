"""Run a command on all GPUs, or on all machines, of a Slurm job at the same time; without Slurm, of this machine.

    python scripts/kestrel/workers.py --per-gpu 3 --log LOGS/gen -- python gen.py work --threads {cpus} ...
    python scripts/kestrel/workers.py --per-gpu 1 --pieces 4 --claims DIR --log LOGS/rest -- python poses.py {piece}
    python scripts/kestrel/workers.py --per-node 1 --log LOGS/grids -- python build_sdf.py ...

Every copy sees one GPU (--per-gpu) or none (--per-node). The copies share their work through claims.py, so machines may
have different numbers of GPUs, and a faster one simply does more. With --pieces N the command does not have to know
about that: each copy runs it once for every number below N that it claims in DIR. In the command, {piece} is that
number and {cpus} the CPUs of the machine divided by its copies. The end is an error if any copy failed, once all others
have ended.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.kestrel.claims import claim  # noqa: E402


def gpus() -> list[str]:
    """The GPUs that this process may use, as CUDA_VISIBLE_DEVICES names them."""
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        return [gpu for gpu in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if gpu]
    listed = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], stdout=subprocess.PIPE,
                            text=True, check=True)
    return listed.stdout.split()


def on_every_node() -> list[str]:
    """The start of a command that runs once on every node of the Slurm job, beside the job's other steps."""
    return ["srun", f"--nodes={os.environ['SLURM_JOB_NUM_NODES']}", "--ntasks-per-node=1", "--overlap",
            "--cpu-bind=none", "--mem=0", "--wait=0", "--kill-on-bad-exit=0"]


def run_copy(args, name: str, gpu: str, cpus: int) -> bool:
    """One copy: the command, or the command for each piece it claims. Whether all of it succeeded."""
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "OMP_NUM_THREADS": str(min(cpus, 4)),
                   "OPENBLAS_NUM_THREADS": str(min(cpus, 4))}
    log = f"{args.log}.{name}.log"
    good = True
    with open(log, "w") as output:
        for piece in range(args.pieces or 1):
            if args.pieces and not claim(args.claims, piece):
                continue
            command = [word.replace("{piece}", str(piece)).replace("{cpus}", str(cpus)) for word in args.command]
            status = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, env=environment).returncode
            if status:
                print(f"workers.py: exit code {status}, see {log}", file=sys.stderr, flush=True)
                good = False
                if not args.pieces:
                    break
    return good


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    count = parser.add_mutually_exclusive_group(required=True)
    count.add_argument("--per-gpu", type=int, metavar="K", help="K copies on every GPU")
    count.add_argument("--per-node", type=int, metavar="K", help="K copies on every machine, without a GPU")
    parser.add_argument("--pieces", type=int, metavar="N", help="run the command once for every number below N")
    parser.add_argument("--claims", type=Path, metavar="DIR", help="where the copies claim the pieces")
    parser.add_argument("--log", required=True, metavar="PREFIX", help="each copy writes PREFIX.<machine>.<copy>.log")
    parser.add_argument("--here", action="store_true", help="this machine only")
    parser.add_argument("command", nargs="+")
    args = parser.parse_args()
    if (args.pieces is None) != (args.claims is None):
        parser.error("--pieces and --claims go together")
    if not args.here and int(os.environ.get("SLURM_JOB_NUM_NODES", 1)) > 1:
        options = sys.argv[1:sys.argv.index("--")]
        return subprocess.run([*on_every_node(), sys.executable, __file__, "--here", *options, "--",
                               *args.command]).returncode
    machine = os.environ.get("SLURMD_NODENAME") or socket.gethostname().split(".")[0]
    copies = [(f"{machine}.gpu{gpu}.{k}", gpu) for k in range(args.per_gpu) for gpu in gpus()] if args.per_gpu else [
        (f"{machine}.{k}", "") for k in range(args.per_node)]
    if not copies:
        print(f"workers.py: {machine} shows no GPU", file=sys.stderr)
        return 1
    cpus = max(1, len(os.sched_getaffinity(0)) // len(copies))
    with ThreadPoolExecutor(len(copies)) as pool:
        good = list(pool.map(lambda copy: run_copy(args, *copy, cpus), copies))
    return 0 if all(good) else 1


if __name__ == "__main__":
    raise SystemExit(main())

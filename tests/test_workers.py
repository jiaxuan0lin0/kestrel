"""scripts/kestrel/workers.py: a command on every GPU of every node, with stand-ins for srun and nvidia-smi."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

WORKERS = Path(__file__).resolve().parents[1] / "scripts/kestrel/workers.py"
# Two nodes: a with three GPUs, b with one.
SRUN = """#!/bin/bash
while [[ "$1" == --* ]]; do shift; done
SLURMD_NODENAME=a CUDA_VISIBLE_DEVICES=0,1,2 "$@" & first=$!
SLURMD_NODENAME=b CUDA_VISIBLE_DEVICES=5 "$@" & second=$!
status=0; wait $first || status=1; wait $second || status=1
exit $status
"""


@pytest.fixture
def start(tmp_path):
    (tmp_path / "srun").write_text(SRUN)
    (tmp_path / "srun").chmod(0o755)

    def run(*options, nodes=2, **environment):
        variables = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "SLURM_JOB_NUM_NODES": str(nodes),
                     "KESTREL_START": "1", "CUDA_VISIBLE_DEVICES": "7", **environment}
        done = subprocess.run([sys.executable, WORKERS, *options], env=variables, capture_output=True, text=True, timeout=60)
        return done, {path.name: path.read_text() for path in sorted(tmp_path.glob("log.*"))}
    return tmp_path, run


SHOW = ("bash", "-c", 'echo "$CUDA_VISIBLE_DEVICES $1 $2"', "x")


def test_every_gpu_of_every_node_gets_its_copies(start):
    folder, run = start
    done, logs = run("--per-gpu", "2", "--log", f"{folder}/log", "--", *SHOW, "--per-gpu", "{cpus}")
    assert done.returncode == 0, done.stderr
    assert sorted(logs) == sorted(f"log.{node}.gpu{gpu}.{k}.log" for node, gpu in
                                  (("a", 0), ("a", 1), ("a", 2), ("b", 5)) for k in range(2))
    cpus = len(os.sched_getaffinity(0))
    assert logs["log.a.gpu1.0.log"] == f"1 --per-gpu {max(1, cpus // 6)}\n"
    assert logs["log.b.gpu5.1.log"] == f"5 --per-gpu {max(1, cpus // 2)}\n"


def test_the_pieces_are_done_once_and_a_failed_one_ends_in_an_error(start):
    folder, run = start
    pieces = ("--per-gpu", "1", "--pieces", "9", "--claims", f"{folder}/claims", "--log", f"{folder}/log", "--")
    done, logs = run(*pieces, "echo", "{piece}")
    assert done.returncode == 0 and sorted("".join(logs.values()).split()) == list("012345678")
    done, logs = run(*pieces, "bash", "-c", "echo $0; [[ $0 != 4 ]]", "{piece}", KESTREL_START="2")
    assert done.returncode != 0 and "exit code 1" in done.stderr
    assert sorted("".join(logs.values()).split()) == list("012345678")


def test_one_machine_uses_the_gpus_it_may_and_no_srun(start):
    folder, run = start
    done, logs = run("--per-gpu", "1", "--log", f"{folder}/log", "--", *SHOW, nodes=1, SLURMD_NODENAME="c")
    assert done.returncode == 0 and logs == {"log.c.gpu7.0.log": "7  \n"}
    done, logs = run("--per-node", "1", "--log", f"{folder}/log.cpu", "--", *SHOW, nodes=1, SLURMD_NODENAME="c")
    assert done.returncode == 0 and logs["log.cpu.c.0.log"] == "  \n"
    assert run("--per-gpu", "1", "--log", f"{folder}/log", "--", *SHOW, nodes=1, CUDA_VISIBLE_DEVICES="")[0].returncode == 1

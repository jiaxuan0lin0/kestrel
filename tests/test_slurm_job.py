"""train/slurm.sh with stand-ins for Slurm and for the scripts it calls: when it trains, and when it continues."""
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

TRAIN = Path(__file__).resolve().parents[1] / "train"
# Two "nodes": the command runs twice, as host a and b.
SRUN = """#!/bin/bash
hosts="a b"
while [[ "$1" == --* ]]; do [[ "$1" == --nodes=1 ]] && hosts=a; shift; done
trap 'kill $(jobs -p) 2>/dev/null' TERM
for host in $hosts; do HOST=$host "$@" & done
status=0; for job in $(jobs -p); do wait $job || status=$?; done
for job in $(jobs -p); do wait $job || status=$?; done
exit $status
"""
PYTHON = """#!/bin/bash
case "$*" in
    *find_checkpoint*) cat "$STATE/newest" 2>/dev/null ;;
    *check_environment*) [[ "$HOST" != "$BAD_NODE" ]] && echo ok || { echo "FAIL  driver: too old"; exit 1; } ;;
    *device_count*) echo 4 ;;
esac
"""
LAUNCH = """if [[ "$KESTREL_PROGRAM" == *check_network.py ]]; then
    echo "$*" >> "$STATE/network"; exit "${NETWORK_STATUS:-0}"
fi
echo "$*" >> "$STATE/launched"
[[ -n "$SAVES" ]] && echo "$SAVES" > "$STATE/newest.$HOST" && mv "$STATE/newest.$HOST" "$STATE/newest"
[[ -n "$SLEEP" ]] && { touch "$STATE/started"; exec sleep "$SLEEP"; }
exit "${STATUS:-0}"
"""


PREPARE = """echo "$*" > "$STATE/prepared"
mkdir -p "$KESTREL_DATA/prepare/mine" && echo step >> "$KESTREL_DATA/prepare/mine/status.log"
exit "${PREPARE_STATUS:-0}"
"""


def executable(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(0o755)


@pytest.fixture
def job(tmp_path):
    root, tools, state = tmp_path / "repository", tmp_path / "bin", tmp_path / "state"
    for folder in (root / "train", tools, state):
        folder.mkdir(parents=True)
    for name in ("slurm.sh", "job.sbatch", "job_large.sbatch"):
        shutil.copy(TRAIN / name, root / "train")
    (root / "train/setup.sh").write_text('echo "$*" > "$STATE/setup"\n')
    (root / "train/launch.sh").write_text(LAUNCH)
    (root / "train/prepare.sh").write_text(PREPARE)
    executable(tools / "srun", SRUN)
    executable(tools / "hostname", '#!/bin/bash\necho "$HOST"\n')
    executable(tools / "scontrol", '#!/bin/bash\necho "$*" > "$STATE/requeued"\n')
    executable(tools / "python", PYTHON)

    def start(*arguments, script="slurm.sh", **environment):
        variables = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}", "STATE": str(state), "BAD_NODE": "",
                     "SAVES": "", "SLEEP": "", "SLURM_JOB_ID": "7", "SLURM_JOB_NODELIST": "a,b",
                     "SLURM_RESTART_COUNT": "0", "SLURM_JOB_NUM_NODES": "2", "SLURM_SUBMIT_DIR": str(root),
                     "KESTREL_ROOT": str(root), "KESTREL_PYTHON": str(tools / "python"),
                     "KESTREL_RUNS": str(tmp_path / "runs"), "KESTREL_DATA": str(tmp_path / "data"),
                     **environment}
        variables.pop("BASH_ENV", None)  # a start file that calls hostname would call the stand-in, which is bash again
        arguments = arguments or (("--name", "x") if script == "slurm.sh" else ())
        return state, subprocess.Popen(["bash", root / "train" / script, *arguments], env=variables,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return start


def test_setup_and_training_get_their_own_arguments(job):
    state, process = job("--name", "x", "--repo", "o/n", "--updates", "9", "--", "--seed", "1", "--repo", "kept")
    output = process.communicate(timeout=60)[0]
    assert process.returncode == 0, output
    assert (state / "setup").read_text() == "--repo o/n\n"
    assert (state / "launched").read_text().splitlines() == ["--name x --updates 9 -- --seed 1 --repo kept"] * 2
    assert "8 GPUs" in output and not (state / "requeued").exists()


def test_a_bad_node_stops_the_job_before_the_training(job):
    state, process = job(BAD_NODE="b")
    output = process.communicate(timeout=60)[0]
    assert process.returncode != 0 and "b.txt:FAIL  driver: too old" in output
    assert not (state / "launched").exists() and not (state / "requeued").exists()


@pytest.mark.parametrize("saves, continues", (("model_100.pt", True), ("", False)))
def test_a_failure_continues_only_after_a_new_checkpoint(job, saves, continues):
    state, process = job(STATUS="1", SAVES=saves, SLURM_RESTART_COUNT="2")
    process.communicate(timeout=60)
    assert process.returncode == 1 and (state / "requeued").exists() == continues
    assert (state / "launched").read_text().splitlines() == ["--resume --name x --"] * 2


def test_the_job_can_make_its_own_data_and_trains_on_it(job):
    state, process = job("--make-data", "mine", "--grasps", "folder", "--name", "x", "--", "--seed", "1")
    output = process.communicate(timeout=60)[0]
    assert process.returncode == 0, output
    assert (state / "setup").read_text() == "--dexonomy --source\n"
    assert (state / "prepared").read_text() == "--name mine --grasps folder\n"
    assert (state / "launched").read_text().splitlines() == ["--name x -- --target-set mine_restmodes --seed 1"] * 2


def test_only_the_data(job):
    state, process = job("--make-data", "tabletop", "--data-only")
    assert process.wait(timeout=60) == 0
    assert (state / "setup").read_text() == "--prepared\n"  # our grasps are finished: no Dexonomy
    assert (state / "prepared").exists() and not (state / "launched").exists()


def test_a_failed_data_step_continues_when_an_earlier_one_finished(job):
    state, process = job("--make-data", "mine", "--name", "x", PREPARE_STATUS="2")
    process.communicate(timeout=60)
    assert process.returncode == 2 and (state / "requeued").exists() and not (state / "launched").exists()


def test_the_time_limit_continues_the_job(job):
    state, process = job(SLEEP="50", SAVES="model_100.pt")
    while not (state / "started").exists():
        time.sleep(0.05)
    process.send_signal(signal.SIGUSR1)
    output = process.communicate(timeout=20)[0]
    assert "the time limit is near" in output and (state / "requeued").read_text() == "requeue 7\n", output


def test_nodes_that_do_not_reach_each_other_stop_the_job_before_the_training(job):
    state, process = job(NETWORK_STATUS="1")
    output = process.communicate(timeout=60)[0]
    assert process.returncode == 2 and "do not reach each other" in output, output
    assert (state / "network").read_text().splitlines() == ["--name .network --updates 1 --job-id 7.0.network"] * 2
    assert not (state / "launched").exists() and not (state / "requeued").exists()


def test_one_node_needs_no_network(job):
    state, process = job(SLURM_JOB_NUM_NODES="1")
    assert process.wait(timeout=60) == 0
    assert (state / "launched").exists() and not (state / "network").exists()


def test_the_file_to_submit_gives_its_settings_and_the_arguments_after_it(job):
    state, process = job("--name", "x", "--resume", "--", "--seed", "1", script="job.sbatch")
    output = process.communicate(timeout=60)[0]
    assert process.returncode == 0, output
    assert (state / "launched").read_text().splitlines() == [
        "--name main --updates 200000 --envs 16384 --name x --resume -- "
        "--target-set tabletop_restmodes env.object_placement=replicated "
        "env.sim.physics.solver_cfg.njmax=2048 --seed 1"] * 2
    assert (state / "setup").read_text() == "--repo GayunLam/archive-0417 --prepared\n"
    assert (state / "prepared").read_text() == "--name tabletop\n"


def test_the_file_of_the_large_network_adds_its_network(job):
    state, process = job("--resume", "--", "--seed", "1", script="job_large.sbatch")
    output = process.communicate(timeout=60)[0]
    assert process.returncode == 0, output
    assert (state / "launched").read_text().splitlines() == [
        "--name large --updates 200000 --envs 16384 --resume -- "
        "--target-set tabletop_restmodes env.object_placement=replicated "
        "env.sim.physics.solver_cfg.njmax=2048 agent.entity_token_width=512 agent.entity_token_layers=8 "
        "agent.entity_token_layers_before=2 agent.micro_batches=8 agent.entity_token_chunk_rows=8192 --seed 1"] * 2


@pytest.mark.parametrize("file", ["job.sbatch", "job_large.sbatch"])
def test_the_file_to_submit_asks_for_what_the_job_needs(file):
    def options(name):
        lines = (TRAIN / name).read_text().splitlines()
        return {line.removeprefix("#SBATCH ") for line in lines if line.startswith("#SBATCH ")}

    lines = (TRAIN / file).read_text().splitlines()
    first = next(index for index, line in enumerate(lines) if line and not line.startswith("#"))
    assert not any(line.startswith("#SBATCH") for line in lines[first:])  # sbatch reads none after the first command
    assert options("slurm.sh") - {"--job-name=kestrel"} < options(file)

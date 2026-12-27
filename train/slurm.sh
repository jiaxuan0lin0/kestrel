#!/usr/bin/env bash
# One Slurm job from a fresh clone to a trained policy, on any number of nodes: it installs the environment, downloads
# or makes the training data, checks every node, trains, and continues by itself after a failure or at its time limit.
# train/job.sbatch is this job with its settings in a file. Submit either from the repository, which all nodes must see.
# Nodes, GPUs and time are options of sbatch, never fixed here:
#
#   sbatch --nodes=4 --gpus-per-node=8 --cpus-per-gpu=14 --time=3-00:00:00 \
#       train/slurm.sh --repo OWNER/NAME --name NAME --updates 200000
#   sbatch --nodes=8 --gpus=45 --cpus-per-gpu=14 --time=3-00:00:00 train/slurm.sh --name NAME --updates 200000
#
# The second form takes 45 GPUs wherever they are free on 8 nodes, e.g. 5 on one and 6 on another.
#
#   --repo OWNER/NAME   where train/setup.sh downloads from; --example: only the example target set
#   --make-data SET     make the target set SET with train/prepare.sh on all nodes, then train on it. tabletop is ours:
#                       its finished steps are downloaded and only the others run
#   --grasps DIR        with --make-data: from these grasps instead of ours, fitted with Dexonomy
#   --sizes "0.9 1 1.1" with --make-data: every object and grasp at these multiples of its base size
#   --data-only         stop when the data is ready
#   anything else       options of train/launch.sh; after --, of train/train.py
#
# A start that neither finishes a step of the data nor saves a checkpoint is the last one, so an error at the start stops
# the job.
#SBATCH --job-name=kestrel
#SBATCH --ntasks-per-node=1
#SBATCH --mem=0
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --open-mode=append
#SBATCH --output=slurm-%x-%j.out
set -uo pipefail

say() { echo "slurm.sh: $(date '+%F %T') $*"; }
die() { say "$*" >&2; exit 2; }

ROOT="${KESTREL_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"  # Slurm runs a copy of this file, so its own place says nothing
[[ -f "$ROOT/train/launch.sh" ]] || die "submit from the repository or set KESTREL_ROOT"
[[ -n "${SLURM_JOB_ID:-}" ]] || die "submit this file with sbatch; without Slurm use train/setup.sh and train/launch.sh"
PYTHON="${KESTREL_PYTHON:-$ROOT/.venv/bin/python}"
export KESTREL_RUNS="${KESTREL_RUNS:-$ROOT/runs}" KESTREL_DATA="${KESTREL_DATA:-$ROOT/data}"
export PYTHONNOUSERSITE=1 PATH="$PATH:$ROOT/.tools"

setup=() prepare=() launch=() program=() name="" envs=8192 set="" data_only=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo|--make-data|--grasps|--sizes|--name|--envs)
            [[ $# -ge 2 ]] || die "$1 needs a value"
            case "$1" in
                --repo) setup+=("$1" "$2") ;;
                --make-data) set="$2" ;;
                --grasps) prepare+=("$1" "$2"); setup+=(--dexonomy) ;;
                --sizes) prepare+=("$1" "$2") ;;
                --name) name="$2"; launch+=("$1" "$2") ;;
                --envs) envs="$2"; launch+=("$1" "$2") ;;
            esac
            shift 2 ;;
        --example) setup+=("$1"); shift ;;
        --data-only) data_only=1; shift ;;
        --) shift; program=("$@"); break ;;
        *) launch+=("$1"); shift ;;
    esac
done
[[ "$envs" =~ ^[1-9][0-9]*$ ]] || die "--envs needs a positive number"
(( data_only )) || [[ -n "$name" ]] || die "--name NAME is missing"
if [[ -n "$set" ]]; then
    (( ${#prepare[@]} )) && setup+=(--source) || setup+=(--prepared)
    program=(--target-set "${set}_restmodes" "${program[@]}")
fi

newest() { "$PYTHON" -I "$ROOT/train/find_checkpoint.py" "$KESTREL_RUNS/$name"; }
progress() {  # what a start has to change for the job to continue
    [[ -z "$name" ]] || newest
    [[ -z "$set" ]] || cat "$KESTREL_DATA/prepare/$set/status.log" 2>/dev/null
}
finish() {  # finish STATUS: the end of this start
    say "ended with status $1"
    if (( $1 != 0 || stopped )) && [[ "$(progress)" != "$before" ]]; then
        say "back into the queue; the next start continues from here"
        scontrol requeue "$SLURM_JOB_ID" || say "this cluster does not requeue jobs: submit the same command with --resume"
    fi
    exit "$1"
}
step() {  # step COMMAND...: run it, and stop it 5 minutes before the time limit
    local status
    "$@" &
    running=$!
    wait $running; status=$?
    while kill -0 $running 2>/dev/null; do wait $running; status=$?; done  # the signal ends the first wait early
    running=""
    (( status == 0 && ! stopped )) || finish $status
}
running="" stopped=0
trap 'stopped=1; say "the time limit is near"; [[ -z "$running" ]] || kill -TERM $running 2>/dev/null' USR1

say "job $SLURM_JOB_ID, start ${SLURM_RESTART_COUNT:-0}, nodes $SLURM_JOB_NODELIST"
bash "$ROOT/train/setup.sh" "${setup[@]}" || die "the setup failed"
before="$(progress)"

# Every node: does it see this folder, and is it the environment of uv.lock with working GPUs?
mkdir -p "$KESTREL_RUNS" || die "cannot write to $KESTREL_RUNS"
checks="$(mktemp -d "$KESTREL_RUNS/.check-$SLURM_JOB_ID-XXXX")"
every_node=(srun --ntasks-per-node=1 --cpu-bind=none --kill-on-bad-exit=1)
"${every_node[@]}" bash -c '
    [[ -d "$2" ]] || { echo "$(hostname) does not see $2; all nodes must share it" >&2; exit 1; }
    "$1" "$3/train/check_environment.py" > "$2/$(hostname).txt" 2>&1; status=$?
    "$1" -c "import torch; print(torch.cuda.device_count())" > "$2/$(hostname).gpus"
    exit $status' check "$PYTHON" "$checks" "$ROOT"
status=$?
grep -H -A 8 '^FAIL' "$checks"/*.txt | sed "s#^$checks/##"
(( status == 0 )) || die "a node failed the check; full reports: $checks"
gpus=$(cat "$checks"/*.gpus | awk '{n += $1} END {print n + 0}')
rm -rf "$checks"
say "all nodes are ready: $gpus GPUs"
if (( ${SLURM_JOB_NUM_NODES:-1} > 1 )); then
    KESTREL_PROGRAM="$ROOT/train/check_network.py" "${every_node[@]}" --time=10 bash "$ROOT/train/launch.sh" \
        --name .network --updates 1 --job-id "$SLURM_JOB_ID.${SLURM_RESTART_COUNT:-0}.network" ||
        die "the GPUs of the nodes do not reach each other. NCCL_SOCKET_IFNAME and NCCL_IB_HCA name the network to use;" \
            "NCCL_DEBUG=INFO shows what was tried"
fi

if [[ -n "$set" ]]; then
    step bash "$ROOT/train/prepare.sh" --name "$set" "${prepare[@]}"
fi
(( ! data_only )) || { say "the data is ready"; exit 0; }

# Room for two checkpoints, because the newest one stays until the next is complete: 3 GB per GPU and 8,192 environments.
need=$(( 2 * 3 * gpus * envs / 8192 )) free=$(df -P -B1000000000 "$KESTREL_RUNS" | awk 'NR == 2 {print $4}')
(( free >= need )) || die "$free GB free in $KESTREL_RUNS, but the checkpoints of $gpus GPUs need $need GB"
resume=(); [[ "${SLURM_RESTART_COUNT:-0}" == 0 ]] || resume=(--resume)
step "${every_node[@]}" bash "$ROOT/train/launch.sh" "${resume[@]}" "${launch[@]}" -- "${program[@]}"
finish 0

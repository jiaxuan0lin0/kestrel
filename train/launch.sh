#!/usr/bin/env bash
# Start this node's part of a training run. On several nodes, run the same command once on each of them;
# train/slurm.sh does that under Slurm. Nothing here fixes the number of nodes or GPUs, and nodes may have
# different numbers of GPUs.
set -euo pipefail

usage() {
    cat <<'TEXT'
Usage: train/launch.sh --name NAME --updates N [options] [-- arguments of train.py]

  --name NAME        Name of the run. Its files go to $KESTREL_RUNS/NAME (default: <repository>/runs/NAME).
                     All nodes must see this folder: every GPU writes its part of a checkpoint there.
  --updates N        Update number at which training ends (the total, also after a resume).
  --envs N           Environments per GPU (default: 8192, a 32 GB card; use 16384 on a B300).
  --resume           Continue from the newest complete checkpoint of NAME; start from scratch if it has none.
  --gpus N           GPUs to use on this node (default: all visible ones). May differ between nodes.
  --bind MODE        CPU cores per GPU process, torchrun's --numa-binding: exclusive (default), node, socket,
                     core-complex, or none.
  --threads N        CPU threads per GPU process (default: 1, as in the reference run).
  --dry-run          Print the command and stop.

Several nodes (under Slurm all three are found automatically):
  --nodes N          Number of nodes (default: 1).
  --head HOST:PORT   The same node and free port in every command, e.g. the first node.
  --job-id ID        Any word, the same in every command and new for every start.
TEXT
}

die() { echo "launch.sh: $*" >&2; exit 2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${KESTREL_PYTHON:-$ROOT/.venv/bin/python}"
RUNS="${KESTREL_RUNS:-$ROOT/runs}"
PROGRAM="${KESTREL_PROGRAM:-$ROOT/train/train.py}"  # another program only for tests of this script
NAME="" UPDATES="" ENVS=8192 GPUS="" THREADS=1 BIND=exclusive RESUME=0 DRY=0
NODES="${SLURM_JOB_NUM_NODES:-1}" HEAD="" JOB_ID=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --name|--updates|--envs|--gpus|--threads|--bind|--nodes|--head|--job-id)
            [[ $# -ge 2 ]] || die "$1 needs a value"
            case "$1" in
                --name) NAME="$2" ;; --updates) UPDATES="$2" ;; --envs) ENVS="$2" ;; --gpus) GPUS="$2" ;;
                --threads) THREADS="$2" ;; --bind) BIND="$2" ;; --nodes) NODES="$2" ;; --head) HEAD="$2" ;; --job-id) JOB_ID="$2" ;;
            esac
            shift 2 ;;
        --resume) RESUME=1; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; break ;;
        *) usage >&2; die "unknown option $1 (arguments of train.py go after --)" ;;
    esac
done

[[ "$NAME" =~ ^[A-Za-z0-9._-]+$ ]] || die "--name needs letters, digits, '.', '_' or '-'"
for pair in "--updates:$UPDATES" "--envs:$ENVS" "--threads:$THREADS" "--nodes:$NODES"; do
    [[ "${pair#*:}" =~ ^[1-9][0-9]*$ ]] || die "${pair%%:*} needs a positive number"
done
[[ -x "$PYTHON" ]] || die "no Python at $PYTHON; run 'uv sync --extra cu130' or set KESTREL_PYTHON"

# This node's GPUs: what Slurm or CUDA_VISIBLE_DEVICES shows, otherwise all of the machine.
if [[ -n "${CUDA_VISIBLE_DEVICES+set}" ]]; then  # set but empty: no GPU
    visible=$(tr ',' '\n' <<<"$CUDA_VISIBLE_DEVICES" | grep -c . || true)
else
    visible=$( (nvidia-smi -L 2>/dev/null || true) | grep -c '^GPU' || true)
fi
GPUS="${GPUS:-$visible}"
[[ "$GPUS" =~ ^[1-9][0-9]*$ ]] || die "no GPU visible on $(hostname)"
if [[ "$PROGRAM" == "$ROOT/train/train.py" ]] && (( GPUS > visible )); then
    die "--gpus $GPUS, but $(hostname) shows $visible"
fi

# The meeting point of the nodes and a name for this start, equal on all of them.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    JOB_ID="${JOB_ID:-$SLURM_JOB_ID.${SLURM_RESTART_COUNT:-0}}"
    if [[ -z "$HEAD" ]] && (( NODES > 1 )); then
        HEAD="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n 1p):$((20000 + SLURM_JOB_ID % 10000))"
    fi
fi
if (( NODES > 1 )); then
    [[ -n "$HEAD" && -n "$JOB_ID" ]] || die "several nodes need --head HOST:PORT and --job-id ID"
    meet=(--nnodes="$NODES" --rdzv-backend=c10d --rdzv-endpoint="$HEAD" --rdzv-id="$NAME-$JOB_ID")
else
    JOB_ID="${JOB_ID:-$(date +%Y%m%d-%H%M%S)}"
    meet=(--standalone --nnodes=1)
fi

# Every start writes to its own folder, named after the update it begins at.
start=0 resume=()
newest="$("$PYTHON" -I "$ROOT/train/find_checkpoint.py" "$RUNS/$NAME")"
if [[ -n "$newest" ]]; then
    (( RESUME )) || die "$RUNS/$NAME already has checkpoints; add --resume or choose another --name"
    start=$(basename "$newest" .pt); start=$(( ${start#model_} + 1 ))
    resume=(--resume --checkpoint "$newest")
elif (( RESUME )); then
    echo "launch.sh: no complete checkpoint in $RUNS/$NAME, starting from scratch"
fi
(( UPDATES > start )) || die "the newest checkpoint is already at update $((start - 1)) of $UPDATES"

bind=()
if [[ "$BIND" != none ]]; then
    if command -v numactl >/dev/null; then bind=(--numa-binding="$BIND")
    else echo "launch.sh: numactl is not installed, so GPU processes are not bound to CPU cores (slower)" >&2; fi
fi
command=("$PYTHON" -m torch.distributed.run "${meet[@]}" --nproc-per-node="$GPUS" "${bind[@]}" --max-restarts=0
         "$PROGRAM" --cpu-threads "$THREADS" --num_envs "$ENVS" --max_iterations "$((UPDATES - start))"
         --experiment_name "$RUNS/$NAME" --run_timestamp="from_${start}_$JOB_ID" "${resume[@]}" "$@")

echo "launch.sh: $(hostname) | nodes $NODES | GPUs here $GPUS | $ENVS environments per GPU | updates $start to $UPDATES"
printf 'launch.sh:'; printf ' %q' "${command[@]}"; echo
(( DRY )) && exit 0

export PYTHONPATH="$ROOT" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
cd "$ROOT"
exec "${command[@]}"

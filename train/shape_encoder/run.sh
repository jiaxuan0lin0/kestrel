#!/usr/bin/env bash
# Train the object shape encoder on one machine:
#   dataset (built on all GPUs) -> training -> frozen encoder file.
# train/prepare.sh --only 3 then encodes the policy's objects with it.
# Every finished stage is skipped on a rerun; an interrupted training continues from its last evaluation
# (every 1,000 steps). The number of GPUs does not change the batches, so it may differ between reruns.
set -euo pipefail

usage() {
    cat <<'TEXT'
Usage: train/shape_encoder/run.sh --sources FILE [options]

  --sources FILE     Source pack: object clouds, closed meshes and scales. Repeat it to train on several packs, always in the
                     same order.
  --work DIR         Where the results go (default: $KESTREL_DATA/shape, or <repository>/data/shape).
  --gpus N           GPUs to use (default: all visible ones).
  --steps N          Training steps (default: 40000).
  --min-snr X        Keep latent directions with at least this signal-to-noise ratio (default: 10).
  --columns N        Keep the N leading latent directions instead. The .json beside the encoder gives the held-out error by N.
  --dry-run          Print the stages that would run and stop.

Results in DIR: shape_dataset_v1/, pretrain_v2_local/, frozen_shape_encoder_v3.pt.
TEXT
}

die() { echo "run.sh: $*" >&2; exit 2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${KESTREL_PYTHON:-$ROOT/.venv/bin/python}"
SOURCES=() WORK="${KESTREL_DATA:-$ROOT/data}/shape" GPUS="" STEPS=40000 MIN_SNR=10 COLUMNS_ARG=() DRY=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --sources|--work|--gpus|--steps|--min-snr|--columns)
            [[ $# -ge 2 ]] || die "$1 needs a value"
            case "$1" in
                --sources) SOURCES+=("$2") ;; --work) WORK="$2" ;; --gpus) GPUS="$2" ;; --steps) STEPS="$2" ;;
                --min-snr) MIN_SNR="$2" ;; --columns) COLUMNS_ARG=(--columns "$2") ;;
            esac
            shift 2 ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; die "unknown option $1" ;;
    esac
done

(( ${#SOURCES[@]} )) || die "--sources needs a source pack"
for i in "${!SOURCES[@]}"; do
    [[ -f "${SOURCES[$i]}" ]] || die "no source pack at ${SOURCES[$i]}"
    SOURCES[$i]="$(realpath "${SOURCES[$i]}")"
done
[[ -x "$PYTHON" ]] || die "no Python at $PYTHON; run 'uv sync --extra cu130' or set KESTREL_PYTHON"
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=, read -r -a DEVICES <<<"$CUDA_VISIBLE_DEVICES"
else
    mapfile -t DEVICES < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null || true)
fi
GPUS="${GPUS:-${#DEVICES[@]}}"
[[ "$GPUS" =~ ^[1-9][0-9]*$ ]] || die "no GPU visible on $(hostname)"
(( GPUS <= ${#DEVICES[@]} )) || die "--gpus $GPUS, but $(hostname) shows ${#DEVICES[@]}"
DEVICES=("${DEVICES[@]:0:GPUS}")

DATASET="$WORK/shape_dataset_v1" RUN="$WORK/pretrain_v2_local"
FROZEN="$WORK/frozen_shape_encoder_v3.pt"
state() { if [[ -e "$1" ]]; then echo done; else echo "to do"; fi; }
echo "run.sh: $(hostname) | GPUs $GPUS | results in $WORK"
echo "run.sh: dataset: $(state "$DATASET/manifest.json") | training: $(state "$RUN/COMPLETE") |" \
     "frozen encoder: $(state "$FROZEN")"
(( DRY )) && exit 0

export PYTHONPATH="$ROOT" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
# The uncapped grouping changes tensor sizes every step; expandable segments keep the allocator from fragmenting.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$WORK"
cd "$ROOT"
log() { echo "$(date '+%F %T') $*" | tee -a "$WORK/status.log"; }
code="$ROOT/train/shape_encoder"

"$PYTHON" -c "import pointnet2_ops" 2>/dev/null \
    && log "furthest-point sampling: pointnet2_ops" \
    || log "furthest-point sampling: PyTorch (pointnet2_ops is not installed; the same points, about half the speed)"

if [[ ! -f "$DATASET/manifest.json" ]]; then
    pids=()
    for i in "${!DEVICES[@]}"; do
        CUDA_VISIBLE_DEVICES=${DEVICES[$i]} "$PYTHON" "$code/build_dataset.py" build --sources "${SOURCES[@]}" \
            --output "$DATASET" --num-shards "$GPUS" --shard-index "$i" --device cuda:0 > "$WORK/build_$i.log" 2>&1 &
        pids+=($!)
    done
    for i in "${!pids[@]}"; do
        wait "${pids[$i]}" || { log "dataset part $i failed, see $WORK/build_$i.log"; exit 1; }
    done
    if (( GPUS > 1 )); then
        "$PYTHON" "$code/build_dataset.py" merge --sources "${SOURCES[@]}" --output "$DATASET" --num-shards "$GPUS" \
            > "$WORK/merge.log" 2>&1 || { log "merging the dataset failed, see $WORK/merge.log"; exit 1; }
        rm -r "$DATASET/parts"
    fi
    log "dataset written"
fi

if [[ ! -f "$RUN/COMPLETE" ]]; then
    launch=()
    if (( GPUS > 1 )); then launch=(-m torch.distributed.run --standalone --nproc-per-node "$GPUS"); fi
    CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${DEVICES[*]}")" "$PYTHON" "${launch[@]}" "$code/pretrain.py" \
        --dataset "$DATASET" --output "$RUN" --steps "$STEPS" >> "$WORK/pretrain.log" 2>&1 \
        || { log "training failed, see $WORK/pretrain.log; a rerun continues from its last checkpoint"; exit 1; }
    log "training done: $(tail -1 "$RUN/metrics.jsonl" | cut -c1-400)"
fi

if [[ ! -f "$FROZEN" ]]; then
    CUDA_VISIBLE_DEVICES=${DEVICES[0]} "$PYTHON" "$code/export_encoder.py" --checkpoint "$RUN/last.pt" \
        --dataset "$DATASET" --output "$FROZEN" --min-snr "$MIN_SNR" "${COLUMNS_ARG[@]}" > "$WORK/export.log" 2>&1 \
        || { log "export failed, see $WORK/export.log"; exit 1; }
    log "frozen encoder written"
fi

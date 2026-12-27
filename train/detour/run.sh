#!/usr/bin/env bash
# Make the detour field of a grasp set on one or more machines:
#   hull balls -> labelled paths and geometry samples (all GPUs, object by object) -> field training -> exported field.
# Finished parts are skipped on a rerun. Several machines that share --work may label at the same time.
set -euo pipefail

usage() {
    cat <<'TEXT'
Usage: train/detour/run.sh --pack DIR --assets DIR --rest-targets DIR --shape-table FILE [options]

  --pack DIR          Rope pack of the grasp set (scripts/kestrel/targets/basic/build_rope_pack.py).
  --assets DIR        Object library: manifest.json, geometry/, sdf/.
  --rest-targets DIR  Rest-mode target set of the same grasps.
  --shape-table FILE  shape_orientations.pt of the shape encoder.
  --work DIR          Where the results go (default: $KESTREL_DATA/detour, or <repository>/data/detour).
  --gpus N            GPUs to use (default: all visible ones).
  --objects "N ..."   Only these objects of the pack (default: all).
  --labels-only       Stop after the labels.
  --dry-run           Print the state of the parts and stop.

Results in DIR: hull_balls.npz, labels/, rays/, field/hand_rope_field/ (field.ts, lookup.pt, checks.json).
TEXT
}

die() { echo "run.sh: $*" >&2; exit 2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${KESTREL_PYTHON:-$ROOT/.venv/bin/python}"
PACK="" ASSETS="" REST="" SHAPES="" WORK="${KESTREL_DATA:-$ROOT/data}/detour" GPUS="" OBJECTS=() LABELS_ONLY=0 DRY=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --pack|--assets|--rest-targets|--shape-table|--work|--gpus|--objects)
            [[ $# -ge 2 ]] || die "$1 needs a value"
            case "$1" in
                --pack) PACK="$2" ;; --assets) ASSETS="$2" ;; --rest-targets) REST="$2" ;; --shape-table) SHAPES="$2" ;;
                --work) WORK="$2" ;; --gpus) GPUS="$2" ;; --objects) read -r -a OBJECTS <<<"$2" ;;
            esac
            shift 2 ;;
        --labels-only) LABELS_ONLY=1; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; die "unknown option $1" ;;
    esac
done

[[ -f "$PACK/targets.npz" ]] || die "--pack needs a rope pack"
[[ -f "$ASSETS/manifest.json" ]] || die "--assets needs the object library"
[[ -f "$REST/targets.npz" ]] || die "--rest-targets needs a target set"
(( LABELS_ONLY )) || [[ -f "$SHAPES" ]] || die "--shape-table needs shape_orientations.pt"
[[ -x "$PYTHON" ]] || die "no Python at $PYTHON; run 'uv sync --extra cu130' or set KESTREL_PYTHON"
PACK="$(realpath "$PACK")" ASSETS="$(realpath "$ASSETS")" REST="$(realpath "$REST")"
(( LABELS_ONLY )) || SHAPES="$(realpath "$SHAPES")"

labels=("$WORK"/labels/*.npz); [[ -e "${labels[0]}" ]] || labels=()
echo "run.sh: $(hostname) | results in $WORK | labelled objects: ${#labels[@]} |" \
     "field: $([[ -f "$WORK/field/hand_rope_field/checks.json" ]] && echo done || echo "to do")"
(( DRY )) && exit 0

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=, read -r -a DEVICES <<<"$CUDA_VISIBLE_DEVICES"
else
    mapfile -t DEVICES < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null || true)
fi
GPUS="${GPUS:-${#DEVICES[@]}}"
[[ "$GPUS" =~ ^[1-9][0-9]*$ ]] || die "no GPU visible on $(hostname)"
(( GPUS <= ${#DEVICES[@]} )) || die "--gpus $GPUS, but $(hostname) shows ${#DEVICES[@]}"
DEVICES=("${DEVICES[@]:0:GPUS}")

export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$WORK"
cd "$ROOT"
log() { echo "$(date '+%F %T') $*" | tee -a "$WORK/status.log"; }
code="$ROOT/train/detour"

if [[ ! -f "$WORK/hull_balls.npz" ]]; then
    "$PYTHON" "$code/hull_balls.py" --output "$WORK/hull_balls.npz"
fi

# The processes share this machine's CPUs evenly: each one replays the paths of its GPU on them.
cpus="$(nproc)"
threads=$(( cpus / GPUS > 0 ? cpus / GPUS : 1 ))
pids=()
for i in "${!DEVICES[@]}"; do
    CUDA_VISIBLE_DEVICES=${DEVICES[$i]} "$PYTHON" "$code/label_routes.py" --pack "$PACK" --assets "$ASSETS" \
        --rest-targets "$REST" --hull-balls "$WORK/hull_balls.npz" --output "$WORK" --threads "$threads" \
        ${OBJECTS[@]:+--objects "${OBJECTS[@]}"} > "$WORK/labels_$(hostname)_$i.log" 2>&1 &
    pids+=($!)
done
failed=0
for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { log "labelling process $i failed, see $WORK/labels_$(hostname)_$i.log"; failed=1; }
done
(( failed )) && exit 1
log "this machine has no object left to label"
(( LABELS_ONLY )) && exit 0

CUDA_VISIBLE_DEVICES=${DEVICES[0]} "$PYTHON" "$code/train_field.py" --labels "$WORK" --pack "$PACK" --assets "$ASSETS" \
    --rest-targets "$REST" --shape-table "$SHAPES" --output "$WORK/field" \
    ${OBJECTS[@]:+--objects "${OBJECTS[@]}"} >> "$WORK/field.log" 2>&1 \
    || { log "field training failed, see $WORK/field.log"; exit 1; }
rm -f "$WORK/field/paths.f32" "$WORK/field/paths.npz"
log "field written: $WORK/field/hand_rope_field"

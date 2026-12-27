#!/usr/bin/env bash
# Make everything a training reads, from the object models to the start tables, on all GPUs and CPUs that this shell may
# use, or on all nodes of the Slurm job that runs it (scripts/kestrel/workers.py); then every node must see the data
# directory. Every step writes a result file at its final place in the data directory and is skipped once that file exists.
set -euo pipefail

usage() {
    cat <<'TEXT'
Usage: train/prepare.sh --name NAME [options]

  --name NAME          Name of the new target set. Training then uses NAME_restmodes.
  --from N, --to N     First and last step (default: 1 and 14).
  --only N             Only this step.
  --envs N             Environments per GPU in step 13 (default: 8192, a 32 GB card).
  --grasps DIR         Source grasps of step 4: shard_000.npz and meta.json (default: datasets/source_grasps, ours).
  --rounds N           Most search rounds in step 4 (default: 10).
  --sizes "F F ..."    Make every object and grasp at these multiples of the object's base size
                       (default: 0.8 0.9 1 1.1 1.2).
  --list               Show the steps, what is done, the results and the usual times, and stop.
  --dry-run            Print the commands of the steps that would run, and stop.

To use only some GPUs or CPUs of a machine, set CUDA_VISIBLE_DEVICES or start the script with taskset.
Data directory: $KESTREL_DATA (default: <repository>/data). Results go to objects/, target_sets/ and tables/ in it;
prepare/NAME/ has the logs and intermediate files. To repeat a step, delete its result and those of the later steps.
Step 4 runs Dexonomy with its own Python: set DEXONOMY_PYTHON (default: third_party/Dexonomy/.venv/bin/python).
TEXT
}

die() { echo "prepare.sh: $*" >&2; exit 2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${KESTREL_PYTHON:-$ROOT/.venv/bin/python}"
DATA="$(realpath -m "${KESTREL_DATA:-$ROOT/data}")"
DEXONOMY="$ROOT/third_party/Dexonomy"
DEXONOMY_PYTHON="${DEXONOMY_PYTHON:-$DEXONOMY/.venv/bin/python}"
NAME="" FROM=1 TO=14 ENVS=8192 GRASPS="$DATA/datasets/source_grasps" ROUNDS=10
SIZES="0.8 0.9 1 1.1 1.2" LIST=0 DRY=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --name|--from|--to|--only|--envs|--grasps|--rounds|--sizes)
            [[ $# -ge 2 ]] || die "$1 needs a value"
            case "$1" in
                --name) NAME="$2" ;; --from) FROM="$2" ;; --to) TO="$2" ;; --only) FROM="$2" TO="$2" ;;
                --envs) ENVS="$2" ;; --grasps) GRASPS="$2" ;; --rounds) ROUNDS="$2" ;; --sizes) SIZES="$2" ;;
            esac
            shift 2 ;;
        --list) LIST=1; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; die "unknown option $1" ;;
    esac
done

[[ "$NAME" =~ ^[a-z0-9_]+$ ]] || die "--name needs small letters, digits or '_'"
for pair in "--from:$FROM" "--to:$TO" "--envs:$ENVS" "--rounds:$ROUNDS"; do
    [[ "${pair#*:}" =~ ^[1-9][0-9]*$ ]] || die "${pair%%:*} needs a positive number"
done
[[ "$SIZES" =~ ^[0-9.]+(\ [0-9.]+)*$ ]] || die "--sizes needs numbers with one space between them"
(( FROM <= TO && TO <= 14 )) || die "the steps are 1 to 14"
compgen -G "$ROOT/manipulation/tasks/kestrel/data/target_sets/$NAME-*" >/dev/null \
    && die "the repository already has a target set $NAME; choose another --name"

# Names this start in the claims of shared work (scripts/kestrel/claims.py): a restarted job takes a killed one's pieces.
export KESTREL_START="${KESTREL_START:-${SLURM_JOB_ID:-$(hostname)-$$}.${SLURM_RESTART_COUNT:-0}}"

# ------------------------------------------------------------------------------------------------------------- places

OBJECTS="$DATA/objects"
SOURCES="$DATA/datasets"           # the original object library, its point tokens and rest poses
SHAPE="$DATA/shape"                # the frozen encoder (published, or train/shape_encoder/run.sh) and the codes made with it
WORK="$DATA/prepare/$NAME"
ROBOT="$ROOT/assets/robots/fr3_h22/fr3_h22_hifi_newton.usda"

# The two target sets that step 6 reports and the folder of the tables; a placeholder before they exist.
sets() {
    local report="$WORK/targets.json"
    GRASP_SET="$(sed -n 's/^ "grasp_set": "\(.*\)",\{0,1\}$/\1/p' "$report" 2>/dev/null || true)"
    REST_SET="$(sed -n 's/^ "rest_set": "\(.*\)",\{0,1\}$/\1/p' "$report" 2>/dev/null || true)"
    : "${GRASP_SET:=$DATA/target_sets/$NAME-DIGEST}" "${REST_SET:=$DATA/target_sets/${NAME}_restmodes-DIGEST}"
    TABLES="$DATA/tables/${REST_SET##*-}"
}

TITLE=("" "robot model" "object models and distance grids" "shape codes" "target grasps" "resting poses" "target sets"
       "settled poses" "reference contacts" "arm starts" "way table" "detour labels" "detour field" "near start rows"
       "check")
TIME=("" "in git" "20 min on 12 CPUs" "1 min, 1 GPU" "25 s per grasp and CPU, 1 GPU" "2 min, 1 GPU" "1 min"
      "minutes, 1 GPU" "2 min" "not measured in full" "1 h on 56 cores" "1 min per object and GPU" "1 h, 1 GPU"
      "minutes" "1 min")
NEEDS=("" "" "" "2" "1 2" "2" "4 5" "6" "6" "7" "6" "6" "3 11" "3 7 8 9 10 12" "13")

result() {  # the file or folder whose existence means that step $1 is done
    case "$1" in
        1) echo "$ROBOT" ;;                                     2) echo "$OBJECTS/object_sdf_1p5mm.npz" ;;
        3) echo "$SHAPE/shape_orientations.pt" ;;               4) echo "$WORK/grasps/report.csv" ;;
        5) echo "$OBJECTS/rest_poses.npz" ;;                    6) echo "$WORK/targets.json" ;;
        7) echo "$TABLES/settled_poses.npz" ;;                  8) echo "$TABLES/reference_contact_patches.npz.header.json" ;;
        9) echo "$TABLES/arm_grasp_height_columns.npz" ;;       10) echo "$TABLES/hand_tip_way_table.npz.header.json" ;;
        11) echo "$WORK/detour/labels" ;;                       12) echo "$TABLES/hand_rope_field" ;;
        13) echo "$TABLES/near_start_rows.npz" ;;               14) echo "$WORK/checked" ;;
    esac
}

is_done() {
    sets
    if [[ "$1" == 11 ]]; then  # one label file per object of the pack
        local clouds labels
        clouds=$(compgen -G "$WORK/pack/cloud_*.npz" | wc -l || true)
        labels=$(compgen -G "$WORK/detour/labels/*.npz" | wc -l || true)
        (( clouds > 0 && labels == clouds ))
    else
        [[ -e "$(result "$1")" ]]
    fi
}

if (( LIST )); then
    printf '%-5s%-34s%-7s%-31s%s\n' step what state "usual time" result
    for step in $(seq 14); do
        is_done "$step" && state=done || state="to do"
        path="$(result "$step")"
        path="${path#"$DATA"/}"
        printf '%-5s%-34s%-7s%-31s%s\n' "$step" "${TITLE[$step]}" "$state" "${TIME[$step]}" "${path#"$ROOT"/}"
    done
    exit 0
fi

# ----------------------------------------------------------------------------------------------------------- commands

(( DRY )) || [[ -x "$PYTHON" ]] || die "no Python at $PYTHON; run 'uv sync --extra cu130' or set KESTREL_PYTHON"
if [[ -n "${CUDA_VISIBLE_DEVICES+set}" ]]; then  # set but empty: no GPU
    IFS=, read -r -a DEVICES <<<"$CUDA_VISIBLE_DEVICES"
else
    mapfile -t DEVICES < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null || true)
fi
GPUS=$(( ${#DEVICES[@]} * ${SLURM_JOB_NUM_NODES:-1} ))  # about, when the nodes have different numbers of them
CPUS="$(nproc)"
need_gpu() { (( DRY || GPUS > 0 )) || die "step $STEP needs a GPU"; }

export KESTREL_DATA="$DATA" PYTHONPATH="$ROOT" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
cd "$ROOT"
(( DRY )) || mkdir -p "$WORK/logs"

run() {  # run LOG COMMAND...: one command with its own log
    local log="$WORK/logs/$1.log" status=0; shift
    printf '  '; printf ' %q' "$@"; echo
    (( DRY )) && return 0
    "$@" > "$log" 2>&1 || status=$?
    (( status == 0 || status == ${ALLOW:-0} )) || die "step $STEP failed (exit code $status), see $log"
    return "$status"
}
py() { local log="$1"; shift; run "$log" "$PYTHON" "$@"; }
gpu_py() { local log="$1"; shift; run "$log" env CUDA_VISIBLE_DEVICES="${DEVICES[0]:-0}" "$PYTHON" "$@"; }
everywhere() {  # everywhere LOG OPTIONS... -- ARGUMENTS...: a Python program on every GPU or node (workers.py, its options)
    local log="$1" options=(); shift
    while [[ "$1" != -- ]]; do options+=("$1"); shift; done; shift
    run "$log" "$PYTHON" scripts/kestrel/workers.py "${options[@]}" --log "$WORK/logs/$log" -- "$PYTHON" "$@"
}
pieces() {  # pieces OBJECTS LARGEST: into how many pieces to divide the objects: one per GPU, of LARGEST objects at most
    local least=$(( ($1 + $2 - 1) / $2 )) most=$(( GPUS < $1 ? GPUS : $1 ))
    echo $(( most > least ? most : least ))
}
objects_of_set() {
    (( DRY )) && echo 1 || "$PYTHON" -c 'import json, sys; print(len(json.load(open(sys.argv[1]))["payload"]["objects"]))' \
        "$REST_SET/target_set.json"
}
publish() {  # publish SOURCE TARGET: a finished file or folder to its final place, whole or not at all
    printf '   copy %q %q\n' "$1" "$2"
    (( DRY )) && return 0
    mkdir -p "$(dirname "$2")"
    rm -rf "$2.partial"
    cp -r "$1" "$2.partial"
    mv "$2.partial" "$2"
}
clean() { (( DRY )) || rm -rf "$@"; }
move() { printf '   mv %q %q\n' "$1" "$2"; (( DRY )) || mv "$1" "$2"; }
source_file() { (( DRY )) || [[ -e "$1" ]] || die "step $STEP needs $1 ($2)"; }

# -------------------------------------------------------------------------------------------------------------- steps

step_1() {
    die "the robot model is part of the repository, but $ROBOT is missing; see assets/README.md"
}

grids() {  # every object's distance grid (20 MB each), for step 2 and the labels of step 11; training does not read them
    [[ ! -d "$WORK/grids" ]] || return 0
    everywhere "$1" --per-node 1 -- scripts/kestrel/targets/basic/build_sdf.py "$OBJECTS" "$WORK/grids.partial"
    move "$WORK/grids.partial" "$WORK/grids"
}

step_2() {
    source_file "$SOURCES/object_library/manifest.json" "the original object library"
    source_file "$SOURCES/object_surface_points/point_token_table.npz" "the point tokens of its objects"
    if [[ ! -f "$OBJECTS/manifest.json" ]]; then
        [[ ! -e "$OBJECTS" ]] || die "$OBJECTS holds only what training reads (no manifest.json); use another data directory"
        clean "$WORK/objects_v2" "$OBJECTS.partial"
        py 02_assets scripts/kestrel/targets/basic/build_assets.py --data "$SOURCES" --output "$WORK/objects_v2"
        py 02_masses scripts/kestrel/targets/basic/set_prop_masses.py "$WORK/objects_v2" "$OBJECTS.partial"
        if [[ "$SIZES" != 1 ]]; then
            clean "$WORK/objects_one_size"
            move "$OBJECTS.partial" "$WORK/objects_one_size"
            # shellcheck disable=SC2086  # one argument per size
            py 02_sizes scripts/kestrel/targets/add_sizes.py "$WORK/objects_one_size" "$OBJECTS.partial" --factors $SIZES \
                --workers "$CPUS"
        fi
        move "$OBJECTS.partial" "$OBJECTS"
    fi
    grids 02_grids
    py 02_table scripts/kestrel/task/build_object_sdf.py --source "$WORK/grids/pack/out/sdf" \
        --output "$WORK/object_sdf_1p5mm.npz"
    publish "$WORK/object_sdf_1p5mm.npz" "$OBJECTS/object_sdf_1p5mm.npz"
}

step_3() {
    need_gpu
    source_file "$SHAPE/frozen_shape_encoder_v3.pt" "the encoder; train/shape_encoder/run.sh makes a new one"
    gpu_py 03_shapes train/shape_encoder/encode_orientations.py --frozen "$SHAPE/frozen_shape_encoder_v3.pt" \
        --clouds "$OBJECTS/surface_clouds.npz" --output "$SHAPE/shape_orientations.pt"
}

refine() {  # refine ROUND SOURCE OBJECTS OUTPUT: Dexonomy's search around the grasps of SOURCE; the round is its seed
    [[ -f "$4/refined/candidates.npz" ]] && return 0
    (( DRY )) || [[ -x "$DEXONOMY_PYTHON" ]] || die "no Python at $DEXONOMY_PYTHON; install Dexonomy and set DEXONOMY_PYTHON"
    clean "$4/init" "$4/refined"
    run "04_init_$1" env -C "$DEXONOMY" PYTHONPATH="$DEXONOMY" "$DEXONOMY_PYTHON" -m dexonomy.realistic.refine init \
        --shard "$2/shard_000.npz" --objects "$3" --source orig --output "$4/init"
    run "04_refine_$1" env -C "$DEXONOMY" PYTHONPATH="$DEXONOMY" "$DEXONOMY_PYTHON" -m dexonomy.realistic.refine run \
        --init "$4/init" --mode evolve --cells "$WORK/dexonomy/input/cells.json" --spring-steps 60 --seed "$1" \
        --workers "$CPUS" --output "$4/refined"
}

step_4() {
    need_gpu
    source_file "$GRASPS/shard_000.npz" "the source grasps"
    GRASPS="$(realpath -m "$GRASPS")"
    local sizes=1  # of the source grasps; those of a folder without this entry are at the base sizes
    [[ ! -f "$GRASPS/meta.json" ]] || sizes="$("$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1])).get("sizes", 1))' \
        "$GRASPS/meta.json")"
    if [[ "$sizes" != "$SIZES" ]]; then
        [[ "$sizes" == 1 ]] || die "the source grasps are made for --sizes \"$sizes\""
        # shellcheck disable=SC2086
        [[ -f "$WORK/source/meta.json" ]] || { clean "$WORK/source"; py 04_sizes scripts/kestrel/grasps/resize_grasps.py \
            "$GRASPS" "$WORK/source" --factors $SIZES; }
        GRASPS="$WORK/source"
    elif [[ -f "$GRASPS/tested.csv" ]]; then  # these grasps passed this step before
        publish "$GRASPS" "$WORK/grasps/dataset"
        publish "$GRASPS/tested.csv" "$WORK/grasps/report.csv"
        return
    fi
    gpu_py 04_export scripts/kestrel/grasps/export_dexonomy_inputs.py --shard "$GRASPS/shard_000.npz" \
        --assets "$OBJECTS" --output "$WORK/dexonomy/input"
    local round=0 folder="$WORK/grasps" from="$GRASPS" objects="$WORK/dexonomy/input/objects" out="$WORK/dexonomy" status
    local candidates=()
    while true; do
        refine "$round" "$from" "$objects" "$out"
        candidates+=(--candidates "$from" "$out/refined/candidates.npz")
        round=$((round + 1)) status=0
        ALLOW=3 gpu_py "04_select_$round" scripts/kestrel/grasps/select_grasps.py "${candidates[@]}" \
            --assets "$OBJECTS" --output "$folder" || status=$?
        (( status == 3 )) || break  # 3: some targets need another round
        (( round < ROUNDS )) || die "some targets have no grasp after $ROUNDS rounds, see $WORK/logs/04_select_$round.log"
        echo "   some targets have no grasp yet: round $((round + 1))"
        out="$folder/next_$round" from="$folder/next_$round/source" objects="$folder/next_$round/objects"
    done
}

step_5() {
    need_gpu
    local earlier="$SOURCES/object_library/rest_poses.npz"
    local seeds="$SOURCES/source_grasps/shard_000.npz"  # first guesses of the poses, for the whole library
    source_file "$earlier" "the rest table of the original object library"
    source_file "$seeds" "the source grasps of the object library"
    # shellcheck disable=SC2086  # one argument per size
    py 05_sizes scripts/kestrel/newton_producers/resize_rest_table.py "$earlier" "$WORK/rest_earlier.npz" --factors $SIZES
    earlier="$WORK/rest_earlier.npz"
    local part parts=1 runs=()
    (( DRY )) || parts=$(pieces "$("$PYTHON" -c 'import sys, numpy as np; print(int(np.load(sys.argv[1])["train_scale"].sum()))' \
        "$earlier")" 250)  # what a card holds
    everywhere 05_rest --per-gpu 1 --pieces "$parts" --claims "$WORK/rest_claims" -- \
        scripts/kestrel/newton_producers/validate_rest_poses.py --rest-table "$earlier" --mass-root "$OBJECTS" \
        --seeds "$seeds" --geometry "$OBJECTS/geometry" --part "{piece}" "$parts" --output "$WORK/rest_run_{piece}.npz"
    for (( part = 0; part < parts; part++ )); do runs+=("$WORK/rest_run_$part.npz"); done
    py 05_table scripts/kestrel/newton_producers/write_rest_table.py --earlier "$earlier" --run "${runs[@]}" \
        --output "$OBJECTS/rest_poses.npz"
}

step_6() {
    (( DRY )) || ! compgen -G "$DATA/target_sets/$NAME-*" || die "remove these older sets of the name $NAME first"
    py 06_targets scripts/kestrel/targets/build_basic_targets.py --dataset "$WORK/grasps/dataset" --assets "$OBJECTS" \
        --rest-table "$OBJECTS/rest_poses.npz" --cache-root "$DATA/object_geometry" --output-root "$DATA/target_sets" \
        --name "$NAME" --report "$WORK/targets.json"
}

step_7() {
    need_gpu
    local objects parts
    objects=$(objects_of_set) parts=$(pieces "$(objects_of_set)" 250)  # what a card holds, with 32 worlds per object
    clean "$WORK/settled_controls.json" "$WORK/settled"
    py 07_controls scripts/kestrel/capture_derive_controls.py --parameters scripts/kestrel/settled_pose_parameters.json \
        --output "$WORK/settled_controls.json"
    local derive=(scripts/kestrel/target_set.py derive --target-set "$REST_SET" --kind settled_pose_bank
                  --dataset "$WORK/grasps/dataset" --controls "$WORK/settled_controls.json" --cache-root "$WORK/settled_cache"
                  --work "$WORK/settled" --output "$TABLES/settled_poses.npz" --num-envs $(( 32 * objects )))
    everywhere 07_settled --per-gpu 1 --pieces "$parts" --claims "$WORK/settled_claims" -- \
        "${derive[@]}" --part "{piece}" "$parts"
    py 07_table "${derive[@]}"
}

step_8() {
    py 08_labels scripts/kestrel/newton_producers/build_grasp_labels.py --dataset "$WORK/grasps/dataset" \
        --output "$WORK/labels"
    py 08_contacts scripts/kestrel/targets/build_reference_inputs.py --dataset "$WORK/grasps/dataset" \
        --labels "$WORK/labels" --grasp-set "$GRASP_SET" --rest-set "$REST_SET"
}

step_9() {
    need_gpu
    run 09_starts env RUN="$WORK/arm_starts" SET="$REST_SET" PY="$PYTHON" bash scripts/kestrel/task/regen/regen.sh
    for table in arm_start_columns arm_grasp_height_columns; do
        publish "$WORK/arm_starts/tables/$table.npz.header.json" "$TABLES/$table.npz.header.json"
        publish "$WORK/arm_starts/tables/$table.npz" "$TABLES/$table.npz"
    done
}

step_10() {
    local tip="$TABLES/hand_tip_way_table.npz"
    if [[ ! -f "$tip" ]]; then
        local way=(scripts/kestrel/task/way/way_tables.py build --grasp-set "$GRASP_SET" --parts "$WORK/way" --tip "$tip")
        everywhere 10_parts --per-node 1 -- "${way[@]}" --only-parts
        py 10_way "${way[@]}"
        clean "$WORK/way"
    fi
    py 10_bind scripts/kestrel/task/way/way_tables.py bind --rest-set "$REST_SET" --tip "$tip"
}

detour() {  # detour LOG OPTIONS...: labels, or labels and field
    local log="$1"; shift
    run "$log" train/detour/run.sh --pack "$WORK/pack" \
        --assets "$OBJECTS" --rest-targets "$REST_SET" --shape-table "$SHAPE/shape_orientations.pt" --work "$WORK/detour" "$@"
}

step_11() {
    need_gpu
    if [[ ! -d "$WORK/pack" ]]; then
        grids 11_grids
        clean "$WORK/pack.partial"
        py 11_pack scripts/kestrel/targets/basic/build_rope_pack.py "$WORK/grasps/dataset" "$WORK/pack.partial" \
            --assets "$OBJECTS" --grids "$WORK/grids/sdf"
        move "$WORK/pack.partial" "$WORK/pack"
    fi
    detour 11_labels --labels-only
}

step_12() {
    need_gpu
    detour 12_field
    publish "$WORK/detour/field/hand_rope_field" "$TABLES/hand_rope_field"
}

step_13() {
    need_gpu
    local out="$WORK/near_starts" program=scripts/kestrel/newton_producers/near_start_rows.py
    local part parts files=()
    parts=$(pieces "$(objects_of_set)" 1000)
    clean "$out"
    (( DRY )) || mkdir -p "$out"
    py 13_blank "$program" blank --target-set "$REST_SET" --arm-starts "$TABLES/arm_start_columns.npz" --out "$out/blank.npz"
    everywhere 13_rows --per-gpu 1 --pieces "$parts" --claims "$out" -- "$program" classify --rank "{piece}" \
        --world-size "$parts" --out "$out" -- --target-set "$REST_SET" --num_envs "$ENVS" --seed 42 --device cuda:0 \
        "env.events.reset_scene.params.near_start_row_table_path=\"$out/blank.npz\""
    for (( part = 0; part < parts; part++ )); do files+=("$out/rank_$part.npz"); done
    py 13_merge "$program" merge --out "$out/near_start_rows.npz" "${files[@]}"
    publish "$out/near_start_rows.npz" "$TABLES/near_start_rows.npz"
}

step_14() {
    py 14_inputs scripts/kestrel/targets/basic/check_inputs.py "$WORK/targets.json" --pack "$WORK/pack"
    py 14_training train/train.py --target-set "${NAME}_restmodes" --check-data
    (( DRY )) || touch "$WORK/checked"
}

do_step() {  # do_step N: a step that is to be done
    STEP=$1
    if (( ! DRY )); then
        local other
        for other in ${NEEDS[$STEP]}; do
            is_done "$other" || die "step $STEP needs the result of step $other (${TITLE[$other]})"
        done
    fi
    echo "step $STEP, ${TITLE[$STEP]} (usual time: ${TIME[$STEP]})"
    local started=$SECONDS
    "step_$STEP"
    (( DRY )) && return 0
    is_done "$STEP" || die "step $STEP ended without its result, $(result "$STEP")"
    echo "$(date '+%F %T') step $STEP done in $((SECONDS - started)) s: $(result "$STEP")" | tee -a "$WORK/status.log"
}
large_gpu() {  # room for the physics of step 9 (21 GB) and the field training of step 12 on one GPU
    local memory; memory=$(nvidia-smi -i "${DEVICES[0]}" --query-gpu=memory.total --format=csv,noheader,nounits) || return 1
    (( memory > 60000 ))
}

for step in 1 2 3 4 5 6 7 8 10 11 9 12 13 14; do  # the longest, 9, is late: 12 needs one GPU and may run beside it
    (( FROM <= step && step <= TO )) || continue
    if is_done "$step"; then
        (( DRY )) || echo "step $step, ${TITLE[$step]}: already done"
    elif (( step == 9 && TO >= 12 && ! DRY )) && ! is_done 12 && large_gpu; then
        do_step 9 & starts=$!
        do_step 12 & field=$!
        status=0
        wait $starts || status=$?
        wait $field || status=$?
        (( status == 0 )) || exit $status
    else
        do_step "$step"
    fi
done
if (( TO == 14 && ! DRY )); then
    echo "Start the training with: train/launch.sh --name first --updates 70000 -- --target-set ${NAME}_restmodes"
fi

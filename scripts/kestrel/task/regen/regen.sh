#!/usr/bin/env bash
# Make one target set's FR3 arm start table and grasp height table on Newton.
#
#     RUN=DIR SET=TARGET_SET scripts/kestrel/task/regen/regen.sh
#
# On the GPUs that this shell sees, or on all GPUs of all nodes of a Slurm job (scripts/kestrel/workers.py); then RUN
# is in a folder that every node sees. Every finished stage leaves RUN/done/STAGE and a rerun with the same RUN skips it;
# the generation, the posture check and the physics continue inside a stage. The tables go to RUN/tables, the logs to
# RUN/logs, one line per stage to RUN/status.log.
#
# Environment:
#   RUN, SET          required: the state directory; the target set's name or directory. Its settled_poses.npz must exist
#   TARGETS           comma list of target ids: only these
#   BASE_TABLE, BASE_HEIGHTS   the tables of the set that this one replaces: only the targets whose inputs changed are made
#                     new, the others are taken from there
#   STOP_AFTER        the name of the last stage to run
#   PY                the Python to use (default: .venv/bin/python of the repository)
#   GEN_PER_GPU 3, GEN_BATCH 12, POSTURE_PER_GPU 6, WORLDS 8192 (per GPU, 21 GB), ROWS_PER_UNIT 8000
#   SIBLINGS 4        further cells to hold per dropped group of a target that would lose all its near starts
#   PROBE             non-empty: a trial's edge probes besides the cell points, recorded only
# Stages:
#   plan        (BASE_TABLE only) the targets to make new
#   gen         gen.py: the candidates                                                   every GPU of every node
#   assemble    assemble.py -> RUN/tables/assembled.npz
#   posture     posture.py -> RUN/tables/arm_start_columns_posture.npz                   every GPU of every node
#   pairs       pairs.py and heights.py side by side
#   physics     near_start_filter.py: every candidate held in simulation                 every GPU of every node
#   siblings    the same for further cells of the targets that lost all near starts      every GPU of every node
#   fold        the results folded into the posture table -> RUN/tables/arm_start_columns.npz; the grasp heights again
#   report      report.py -> RUN/report_final.json
#   merge_tables  (BASE_TABLE only) both tables with those of the other targets -> RUN/tables/merged
set -uo pipefail
RUN=${RUN:?RUN: the state directory} SET=${SET:?SET: the target set}
CODE=$(cd "$(dirname "$0")/../../../.." && pwd)
PY=${PY:-$CODE/.venv/bin/python} TARGETS=${TARGETS:-} BASE_TABLE=${BASE_TABLE:-} BASE_HEIGHTS=${BASE_HEIGHTS:-}
export PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export KESTREL_START="${KESTREL_START:-$(hostname)-$$}"
cd "$CODE" || exit 1
mkdir -p "$RUN"/{done,logs,cand,cache,tables}
T=scripts/kestrel/task R=scripts/kestrel/task/regen FILTER=scripts/kestrel/newton_producers/near_start_filter.py
# The posture-folded table is the later stages' input and never changes after its stage.
ASSEMBLED=$RUN/tables/assembled.npz POSTURE_TABLE=$RUN/tables/arm_start_columns_posture.npz
TABLE=$RUN/tables/arm_start_columns.npz HEIGHTS=$RUN/tables/arm_grasp_height_columns.npz MERGED=$RUN/tables/merged
SIB=$RUN/siblings P=$RUN/physics

log() { echo "$(date '+%F %T') $*" | tee -a "$RUN/status.log"; }
fail() { log "FAILED: $*"; exit 1; }
todo() { STAGE=$1 STARTED=$SECONDS; [[ ! -e "$RUN/done/$1" ]]; }
finish() { touch "$RUN/done/$STAGE"; log "stage $STAGE done ($((SECONDS - STARTED)) s)"; }
stop_after() { [[ "${STOP_AFTER:-}" != "$1" ]] || { log "STOP_AFTER $1"; exit 0; }; }
one() {  # one LOG COMMAND...: a Python program on this machine, with all its CPUs and its first GPU
    local name=$1; shift
    OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 "$PY" "$@" > "$RUN/logs/$name.log" 2>&1 ||
        fail "$name (see $RUN/logs/$name.log)"
}
every_gpu() {  # every_gpu COPIES LOG COMMAND...: a Python program on every GPU of every node
    local copies=$1 name=$2; shift 2
    "$PY" scripts/kestrel/workers.py --per-gpu "$copies" --log "$RUN/logs/$name" -- "$PY" "$@" ||
        log "a worker failed (see $RUN/logs/$name.*.log)"
}
units_left() {  # of a queue folder; the new file makes a network file system read the folders again
    touch "$1/todo/.new" "$1/running/.new" && rm "$1/todo/.new" "$1/running/.new"
    find "$1/todo" "$1/running" -name '*.txt' | wc -l
}
hold() {  # hold QUEUE PAIRS OUTPUT LOG: the physics of the pairs of a file, shared by every GPU
    [[ -e "$1/.made" ]] || { rm -rf "$1"; one "$4_split" $FILTER split --pairs "$2" --queue "$1" \
        --rows-per-unit "${ROWS_PER_UNIT:-8000}"; }
    find "$1/running" -name '*.txt' -exec mv -t "$1/todo" {} +  # what a killed start had begun
    every_gpu 1 "$4" $FILTER work --target-set "$SET" --queue "$1" --output-dir "$3" --worlds "${WORLDS:-8192}" \
        ${PROBE:+--probe}
    local left; left=$(units_left "$1")
    (( left == 0 )) || fail "$STAGE: $left units left (see $RUN/logs/$4.*.log); a rerun continues"
}
count() { "$PY" -c 'import json, sys; print(int(json.load(open(sys.argv[1]))[sys.argv[2]]))' "$1" "$2"; }

if [[ ! -d "$SET" ]]; then
    found=("$CODE"/manipulation/tasks/kestrel/data/target_sets/"$SET"-*/ "${KESTREL_DATA:-$CODE/data}/target_sets/$SET"-*/)
    for folder in "${found[@]}"; do [[ ! -d "$folder" ]] || SET=${folder%/}; done
    [[ -d "$SET" ]] || fail "no target set $SET"
fi
log "arm starts of $SET in $RUN${TARGETS:+, some targets only}"

merge_tables() {
    if todo merge_tables; then
        mkdir -p "$MERGED"
        local new=(); [[ -z "$TARGETS" ]] || new=(--update-table "$TABLE" --update-heights "$HEIGHTS")
        one merge_tables $T/merge_arm_tables.py merge --target-set "$SET" --plan "$RUN/merge_plan.json" \
            --base-table "$BASE_TABLE" --base-heights "$BASE_HEIGHTS" "${new[@]}" \
            --output "$MERGED/arm_start_columns.npz" --output-heights "$MERGED/arm_grasp_height_columns.npz"
        finish
    fi
}
if [[ -n "$BASE_TABLE$BASE_HEIGHTS" ]]; then
    [[ -n "$BASE_TABLE" && -n "$BASE_HEIGHTS" ]] || fail "give both BASE_TABLE and BASE_HEIGHTS"
    [[ -z "$TARGETS" ]] || fail "BASE_TABLE chooses the targets itself: no TARGETS"
    if todo plan; then
        one plan $T/merge_arm_tables.py plan --target-set "$SET" --base-table "$BASE_TABLE" --output "$RUN/merge_plan.json"
        finish
    fi
    "$PY" -c 'import json, sys; print(*json.load(open(sys.argv[1]))["stale"], sep=",", end="")' "$RUN/merge_plan.json" \
        > "$RUN/targets.txt" || fail "plan: no list of targets"
    TARGETS=$(<"$RUN/targets.txt")
    [[ -n "$TARGETS" ]] || { merge_tables; exit 0; }
    TARGETS=@$RUN/targets.txt  # too many for a command line
fi
only=(); [[ -z "$TARGETS" ]] || only=(--targets "$TARGETS")
stop_after plan

if todo gen; then
    one gen_plan $R/gen.py plan --target-set "$SET" --cache-root "$RUN/cache" --queue "$RUN/queue_gen" \
        --batch "${GEN_BATCH:-12}" "${only[@]}"
    every_gpu "${GEN_PER_GPU:-3}" gen $R/gen.py work --target-set "$SET" --cache-root "$RUN/cache" \
        --queue "$RUN/queue_gen" --candidates "$RUN/cand" --device cuda:0
    (( $(units_left "$RUN/queue_gen") == 0 )) || fail "gen (see $RUN/logs/gen.*.log); a rerun continues"
    finish
fi
stop_after gen
if todo assemble; then
    one assemble $R/assemble.py --target-set "$SET" --cache-root "$RUN/cache" --report "$RUN/assembly.json" \
        "${only[@]}" --output "$ASSEMBLED"
    finish
fi
stop_after assemble
if todo posture; then
    every_gpu "${POSTURE_PER_GPU:-6}" posture $R/posture.py work "$SET" "$ASSEMBLED" "$RUN/cand" "$RUN/posture"
    one posture $R/posture.py collect "$SET" "$ASSEMBLED" "$RUN/cand" "$RUN/posture" "$RUN/posture_rejects.arrays" \
        "$RUN/posture_revd_rejects.arrays" --report-posture "$RUN/posture.json" --report-revd "$RUN/posture_revd.json"
    one fold_posture $T/fold_arm_start_rejects.py --target-set "$SET" --table "$ASSEMBLED" --output "$POSTURE_TABLE" \
        --reject posture="$RUN/posture_rejects.arrays" --reject posture_revd="$RUN/posture_revd_rejects.arrays"
    finish
fi
stop_after posture
if todo pairs; then
    half=$(( $(nproc) / 2 > 0 ? $(nproc) / 2 : 1 ))
    (REGEN_CPU_WORKERS=$half one pairs $R/pairs.py "$SET" "$RUN/pairs.npz" - "$POSTURE_TABLE") & first=$!
    (REGEN_CPU_WORKERS=$half one heights_posture $R/heights.py --target-set "$SET" "${only[@]}" \
        --arm-start-table "$POSTURE_TABLE" --output "$HEIGHTS") & second=$!
    wait $first && wait $second || exit 1
    finish
fi
stop_after pairs
if todo physics; then
    hold "$RUN/queue_physics" "$RUN/pairs.npz" "$P/units" physics
    one physics_merge $FILTER merge --queue "$RUN/queue_physics" --output-dir "$P/units" --merged "$P"
    finish
fi
stop_after physics
if todo siblings; then
    rm -f "$RUN/done/sib_merged" "$SIB/select.json"
    if (( ${SIBLINGS:-4} > 0 )); then
        one siblings_select $T/near_siblings.py --target-set "$SET" --table "$POSTURE_TABLE" --pairs "$RUN/pairs.npz" \
            --hold "$P/all_hold.npz" --reject "$P/physics_rejects.npz" --reject "$P/ik_rejects.npz" \
            --per-group "${SIBLINGS:-4}" --output "$SIB/cells.npz" --report "$SIB/select.json"
        cells=$(count "$SIB/select.json" siblings) || fail "siblings: no count in $SIB/select.json"
        if (( cells > 0 )); then
            [[ -e "$SIB/pairs.npz" ]] || one siblings_pairs $R/pairs.py "$SET" "$SIB/pairs.npz" "$SIB/cells.npz" "$POSTURE_TABLE"
            hold "$RUN/queue_siblings" "$SIB/pairs.npz" "$SIB/units" siblings
            one siblings_merge $FILTER merge --siblings --queue "$RUN/queue_siblings" --output-dir "$SIB/units" \
                --merged "$SIB/physics"
            touch "$RUN/done/sib_merged"
            log "siblings: $(count "$SIB/physics/summary.json" kept_cells) of $cells cells kept"
        fi
    fi
    finish
fi
stop_after siblings
if todo fold; then
    lists=(--reject physics="$P/physics_rejects.npz" --reject ik="$P/ik_rejects.npz"
           --feedforward ladder="$P/feedforward_rungs.npz")
    [[ ! -e "$RUN/done/sib_merged" ]] || lists+=(--keep siblings="$SIB/physics/keep_cells.npz"
                                                 --feedforward ladder_siblings="$SIB/physics/feedforward_rungs.npz")
    one fold_physics $T/fold_arm_start_rejects.py --target-set "$SET" --table "$POSTURE_TABLE" --output "$TABLE" "${lists[@]}"
    one heights $R/heights.py --target-set "$SET" "${only[@]}" --arm-start-table "$TABLE" --output "$HEIGHTS"
    finish
fi
stop_after fold
if todo report; then
    one report $R/report.py "$RUN/cache" "$RUN/report_final.json" "$SET=$TABLE"
    finish
fi
stop_after report
[[ -z "$BASE_TABLE" ]] || merge_tables
log "arm starts complete: $([[ -n "$BASE_TABLE" ]] && echo "$MERGED" || echo "$RUN/tables")"

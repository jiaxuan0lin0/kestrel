#!/bin/bash
# regen.sh JOB GPUS CPUS: regenerate one target set's FR3 arm start table and grasp height table on Newton (the
# PhysX pipeline of 12-16, f60ffb86 regen/regen.sh: the same stages, rules and outputs; the physics stage is the
# kit-less batched near-start filter with the suspended-start feed-forward ladder, newton_producers/near_start_filter.py).
# Resumable: every finished stage leaves RUN/done/<stage>; a rerun with the same RUN skips them (the generation keeps
# its plan and finished batches, the physics queues their finished units).
#   JOB      the Slurm job to run in (overlap steps -J ${TAG}_*), or "local": the same stages with the same arguments as
#            plain processes on this machine, without Slurm (EXTRA_HOLDERS is then not available)
#   GPUS     comma-separated GPU indices of JOB (local: of this machine), e.g. 0,1,2,3,4,5,6,7
#   CPUS     CPUs per GPU (each step asks its job for them: -c; a CPU pool step for CPUS x the GPU count; local: the
#            size of the CPU pools)
# Outputs: every table goes to RUN/tables (arm_start_columns.npz, arm_grasp_height_columns.npz, assembled.npz), never into a target
# set's derived/ (the Newton port's converted sets link their derived tables to the frozen PhysX tree). A target set
# built by the ``set`` stage is written under SET_ROOT (a Newton-marked directory).
# Environment:
#   RUN (required: the state directory); SET (the target set: a name, as the loader finds it, or a directory;
#   with SET_BUILD the name the ``set`` stage gives the new set); WT (the worktree whose code is used: default the one
#   holding this script); TARGETS (comma list of target ids: a subset run); TAG (regen_newton); PY; NICE (5);
#   STOP_AFTER (a stage name)
#   set: SET_BUILD (the target-set CLI's build arguments except --name / --output-root, e.g. "--dataset
#        data/datasets/h22_basic_hifi_newton --v2 <registry> --objects 200 ..."; empty: SET
#        exists), SET_ROOT (target_sets in the data directory), SET_CACHE
#        (RUN/set_cache); the rest-mode choice enters only through these arguments
#   generation: GEN_PER_GPU (3), GEN_BATCH (12), POSTURE_PER_GPU (6): as the PhysX pipeline
#   physics: WORLDS (worlds per filter worker, one worker per GPU: 8192), ROWS_PER_UNIT (8000), EXTRA_HOLDERS ("JOB
#            GPUS;...": more holders whose generation and filter workers join the shared queues; the CPUs per GPU as
#            CPUS), PROBE (non-empty: a trial's edge probes besides the cell points, recorded only)
#   siblings: SIBLINGS (4, per dropped group)
#   partial update: BASE_TABLE and BASE_HEIGHTS (the arm start and grasp height tables of the set this one replaces;
#            no TARGETS): the run regenerates only the targets whose inputs changed and merges them into the base tables
# Stages (logs in RUN/logs, a line per stage in RUN/status.log):
#   set        (SET_BUILD only) the target-set CLI's build into SET_ROOT
#   (inputs)   the set's derived/settled_poses.npz (P3, 12-20, beside its reference contact table and patches,
#              mapped from the base set's measured contacts) must exist (the refs stage is gone)
#   plan       (BASE_TABLE only) merge_arm_tables.py plan -> RUN/merge_plan.json; its stale targets are the run's
#              TARGETS (none stale: straight to merge_tables)
#   gen        gen.py plan + workers -> RUN/cand, RUN/cache
#   assemble   assemble.py -> RUN/tables/assembled.npz
#   posture    posture.py + fold_arm_start_rejects.py -> RUN/tables/arm_start_columns_posture.npz (the later stages' input, never
#              rewritten after this stage)
#   pairs      pairs.py -> RUN/pairs.npz; heights.py side by side
#   physics    near_start_filter.py split / one worker per GPU / merge -> RUN/physics (reject lists, keep cells,
#              feedforward_rungs.npz, all_hold.npz, summary.json)
#   siblings   near_siblings.py, pairs.py on the siblings, the filter on them (merge --siblings: one rung row per group;
#              counts read strictly from the JSON reports with jq)
#              -> RUN/siblings/physics/keep_cells.npz, RUN/siblings/physics/feedforward_rungs.npz
#   fold       the physics and IK rejects, the sibling keep list and the feed-forward rungs folded into the posture
#              table -> RUN/tables/arm_start_columns.npz (the fold refuses rung lists that do not give every surviving pair
#              exactly one rung row);
#              the grasp heights re-derived
#   report     report.py -> RUN/report_final.json
#   merge_tables (BASE_TABLE only) merge_arm_tables.py merge: the stale targets from this run's tables, the rest from
#              the base tables, loaded with the training's loaders -> RUN/tables/merged/{arm_starts,arm_grasp_heights}.npz
set -u
command -v jq > /dev/null || { echo "regen.sh: jq is required (strict JSON counts)"; exit 1; }
JOB=${1:?job}; GPUS=${2:?gpus}; CPUS=${3:?cpus per GPU}
R=$(cd "$(dirname "$0")" && pwd)
WT=${WT:-$(cd "$R/../../../.." && pwd)}
RUN=${RUN:?RUN: the state directory}
SET=${SET:?SET: the target set}
TARGETS=${TARGETS:-}
BASE_TABLE=${BASE_TABLE:-}; BASE_HEIGHTS=${BASE_HEIGHTS:-}
TAG=${TAG:-regen_newton}; NICE=${NICE:-5}
GEN_BATCH=${GEN_BATCH:-12}; GEN_PER_GPU=${GEN_PER_GPU:-3}; POSTURE_PER_GPU=${POSTURE_PER_GPU:-6}
WORLDS=${WORLDS:-8192}; ROWS_PER_UNIT=${ROWS_PER_UNIT:-8000}
EXTRA_HOLDERS=${EXTRA_HOLDERS:-}; MAIN_GRES=${MAIN_GRES:-}
SIBLINGS=${SIBLINGS:-4}
SET_BUILD=${SET_BUILD:-}; DATA=${KESTREL_DATA:-$WT/data}; SET_ROOT=${SET_ROOT:-$DATA/target_sets}
SET_CACHE=${SET_CACHE:-$RUN/set_cache}
PY=${PY:-$WT/.venv/bin/python}
IFS=, read -r -a GPU <<< "$GPUS"
N=${#GPU[@]}
NCPU=$((CPUS * N))
HALF=$(( NCPU > 1 ? NCPU / 2 : 1 ))
mkdir -p $RUN/done $RUN/logs $RUN/cand $RUN/cache $RUN/tables
S=$WT/scripts/kestrel/task
F=$WT/scripts/kestrel/newton_producers/near_start_filter.py
SUB=(); [ -n "$TARGETS" ] && SUB=(--targets "$TARGETS")
# The posture-folded table (immutable after the posture stage: the pairs, the physics and the siblings read it) and the
# published table the physics fold writes from it (a rerun of the fold rewrites it from the same input).
POSTURE_TABLE=$RUN/tables/arm_start_columns_posture.npz; TABLE=$RUN/tables/arm_start_columns.npz
HEIGHTS=$RUN/tables/arm_grasp_height_columns.npz; ASSEMBLED=$RUN/tables/assembled.npz
Q=$RUN/queue_physics; QS=$RUN/queue_siblings; SIB=$RUN/siblings; P=$RUN/physics
log() { echo "$(date '+%F %T') $*" | tee -a $RUN/status.log; }
stop_after() { [ "${STOP_AFTER:-}" = "$1" ] && { log "STOP_AFTER $1"; exit 0; }; return 0; }
unset SLURM_CPU_BIND SLURM_CPU_BIND_LIST SLURM_CPU_BIND_TYPE SLURM_CPU_BIND_VERBOSE SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
# step NAME GPUS NCPUS CMD... : one overlap step of SJOB (default JOB) with NCPUS CPUs, CUDA_VISIBLE_DEVICES=GPUS,
# niced; SGRES a --gres request; WORKERS (default NCPUS) sizes the step's CPU pools. PIN (a taskset CPU list) with
# PIN_CPUS (the job's CPU count): a step of JOB asks for every CPU of the job and pins itself to PIN (a holder
# shared by several users of its GPUs, each with its own cores).
step() {
  local name=$1 gpu=$2 cpus=$3 ask=$3 pin="" launch=(); shift 3
  if [ -n "${PIN:-}" ] && [ -z "${SJOB:-}" ]; then ask=${PIN_CPUS:-}; pin="taskset -cp $PIN \$\$ > /dev/null || exit 1;"; fi
  [ "$JOB" = local ] || launch=(srun --jobid=${SJOB:-$JOB} --overlap -n 1 -c $ask --mem=0 --cpu-bind=none --propagate=NONE \
    ${SGRES-$MAIN_GRES} -J ${SNAME:-${TAG}_$name})
  "${launch[@]}" bash -c "ulimit -Sc 0; $pin export CUDA_VISIBLE_DEVICES=$gpu OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
    PYTHONUNBUFFERED=1 REGEN_CPU_WORKERS=${WORKERS:-$cpus}; cd $WT; exec nice -n $NICE $*"
}
stage() { [ -e $RUN/done/$1 ]; }
finish() { touch $RUN/done/$1; log "stage $1 done ($(( $(date +%s) - T_STAGE )) s)"; }
fail() { log "FAILED: $*"; exit 1; }
units_left() { ls $1/todo $1/running 2>/dev/null | grep -c txt; }
# json_int FILE KEY: the non-negative integer KEY of the JSON object in FILE (fails on anything else).
json_int() { jq -er --arg k "$2" '.[$k] | select(type == "number" and . >= 0 and floor == .)' "$1"; }
requeue() { local f; for f in $1/running/*.txt; do [ -e "$f" ] && mv "$f" $1/todo/; done; return 0; }
XJOBS=()
[ "$JOB" != local ] || [ -z "$EXTRA_HOLDERS" ] || fail "EXTRA_HOLDERS needs a Slurm job"
IFS=';' read -r -a HOLDERS <<< "$EXTRA_HOLDERS"
for h in "${HOLDERS[@]}"; do
  read -r -a X <<< "$h"
  [ ${#X[@]} -ge 2 ] || continue
  [ -n "$(squeue -j ${X[0]} -h -o %b 2>/dev/null | grep -o '[0-9]*$')" ] || fail "extra holder ${X[0]} is not running"
  XJOBS+=("$h")
done
xgres() { echo "--gres=gpu:$(squeue -j $1 -h -o %b | grep -o '[0-9]*$')"; }
# filter_workers QUEUE OUTDIR LOGPREFIX: one near_start_filter.py worker per GPU of every holder, until the queue is
# empty (a worker that fails leaves its claimed unit in running/; the stage then fails and a rerun puts it back).
filter_workers() {
  local q=$1 out=$2 lp=$3 pids=() i rc=0
  local W=($PY -I $F work --target-set $SET_PATH --queue $q --output-dir $out --worlds $WORLDS ${PROBE:+--probe})
  for ((i = 0; i < N; i++)); do
    step ${lp}_$i ${GPU[$i]} $CPUS "${W[@]}" > $RUN/logs/${lp}_gpu${GPU[$i]}.log 2>&1 &
    pids+=($!)
  done
  for h in "${XJOBS[@]}"; do
    read -r -a X <<< "$h"; IFS=, read -r -a XG <<< "${X[1]}"
    for ((i = 0; i < ${#XG[@]}; i++)); do
      SJOB=${X[0]} SGRES=$(xgres ${X[0]}) SNAME=${TAG}_x${X[0]}_${lp}_$i step x ${XG[$i]} $CPUS "${W[@]}" \
        > $RUN/logs/${lp}_x${X[0]}_gpu${XG[$i]}.log 2>&1 &
      pids+=($!)
    done
  done
  for p in "${pids[@]}"; do wait $p || rc=1; done
  return $rc
}
log "regen $SET on $([ "$JOB" = local ] && echo "this machine" || echo "job $JOB") GPUs $GPUS ($NCPU CPUs)${XJOBS:+ + extra holders [$EXTRA_HOLDERS]} (worktree $WT at $(git -C $WT rev-parse --short=9 HEAD), ${TARGETS:+subset $(echo $TARGETS | tr ',' '\n' | wc -l) targets, }batches of $GEN_BATCH, gen $GEN_PER_GPU per GPU, filter $WORLDS worlds per GPU, $ROWS_PER_UNIT rows per unit)"

T_STAGE=$(date +%s)
if [ -n "$SET_BUILD" ] && ! stage set; then
  mkdir -p $SET_ROOT $SET_CACHE
  WORKERS=$NCPU step set ${GPU[0]} $NCPU $PY -I scripts/kestrel/target_set.py build $SET_BUILD --name $SET \
    --output-root $SET_ROOT --cache-root $SET_CACHE > $RUN/logs/set.log 2>&1 || fail "set (see $RUN/logs/set.log)"
  finish set
fi
if [ -n "$SET_BUILD" ]; then
  SET_PATH=$(ls -d $SET_ROOT/$SET-* 2>/dev/null)
  [ $(echo "$SET_PATH" | wc -w) -eq 1 ] || fail "SET $SET: expected one directory under $SET_ROOT, got: $SET_PATH"
elif [ -d "$SET" ]; then
  SET_PATH=$(cd $SET && pwd)
else
  SET_PATH=$(ls -d $WT/manipulation/tasks/kestrel/data/target_sets/$SET-*/ 2>/dev/null)
  [ -n "$SET_PATH" ] || SET_PATH=$(ls -d $DATA/target_sets/$SET-*/ 2>/dev/null)
  [ $(echo "$SET_PATH" | wc -w) -eq 1 ] || fail "SET $SET: expected one target set directory, got: $SET_PATH"
fi
stop_after set

# The set's own inputs (12-20: P3 builds them for the rest-mode set, with its reference contact table and patches, which
# no stage here reads; read only here): the settled pose bank (gen).
for f in settled_poses.npz; do
  T=$SET_PATH/derived; [ -d $T ] || T=$DATA/tables/$(jq -r '.header.digest[:12]' $SET_PATH/target_set.json)
  [ -e $T/$f ] || fail "$T/$f missing (the set's settled pose bank is an input)"
done

# A partial update: the plan's stale targets are the run's targets; the merge writes the set's tables from this run's and
# the base tables.
MERGED=$RUN/tables/merged
merge_tables() {
  local update=()
  [ -n "$TARGETS" ] && update=(--update-table $TABLE --update-heights $HEIGHTS)
  T_STAGE=$(date +%s)
  if ! stage merge_tables; then
    mkdir -p $MERGED
    step merge_tables ${GPU[0]} $CPUS $PY -I $S/merge_arm_tables.py merge --target-set $SET_PATH \
      --plan $RUN/merge_plan.json --base-table $BASE_TABLE --base-heights $BASE_HEIGHTS "${update[@]}" \
      --output $MERGED/arm_start_columns.npz --output-heights $MERGED/arm_grasp_height_columns.npz > $RUN/logs/merge_tables.log 2>&1 \
      || fail "merge_tables (see $RUN/logs/merge_tables.log)"
    finish merge_tables
  fi
  log "regen $SET complete (partial update): $MERGED/arm_start_columns.npz, $MERGED/arm_grasp_height_columns.npz ($(grep -h '\[MERGE\]' $RUN/logs/merge_tables.log | tail -1))"
}
if [ -n "$BASE_TABLE$BASE_HEIGHTS" ]; then
  [ -n "$BASE_TABLE" ] && [ -n "$BASE_HEIGHTS" ] || fail "a partial update needs both BASE_TABLE and BASE_HEIGHTS"
  [ -z "$TARGETS" ] || fail "a partial update takes its targets from the plan, not TARGETS"
  T_STAGE=$(date +%s)
  if ! stage plan; then
    WORKERS=$NCPU step plan ${GPU[0]} $NCPU $PY -I $S/merge_arm_tables.py plan --target-set $SET_PATH \
      --base-table $BASE_TABLE --output $RUN/merge_plan.json > $RUN/logs/plan.log 2>&1 \
      || fail "plan (see $RUN/logs/plan.log)"
    finish plan
  fi
  TARGETS=$(jq -er '.stale | map(tostring) | join(",")' $RUN/merge_plan.json) || fail "plan: no stale list"
  log "plan: $(jq -c '{stale: (.stale | length), reused: (.reused | length), new: (.new | length), removed: (.removed | length)}' $RUN/merge_plan.json)"
  # A command line cannot hold a long list: the programs read it from a file.
  printf '%s' "$TARGETS" > $RUN/targets.txt
  SUB=(); [ -n "$TARGETS" ] && SUB=(--targets "@$RUN/targets.txt")
  [ -n "$TARGETS" ] || { merge_tables; exit 0; }
fi
stop_after plan

T_STAGE=$(date +%s)
if ! stage gen; then
  WORKERS=$NCPU step gen_plan ${GPU[0]} $NCPU $PY -I $S/regen/gen.py plan --target-set $SET_PATH --cache-root $RUN/cache \
    --queue $RUN/queue_gen --batch $GEN_BATCH "${SUB[@]}" > $RUN/logs/gen_plan.log 2>&1 \
    || fail "gen_plan (see $RUN/logs/gen_plan.log)"
  GW=(work --target-set $SET_PATH --cache-root $RUN/cache --queue $RUN/queue_gen --candidates $RUN/cand --device cuda:0)
  pids=()
  for ((k = 0; k < GEN_PER_GPU; k++)); do
    for ((i = 0; i < N; i++)); do
      step gen_w${k}_$i ${GPU[$i]} $CPUS $PY -I $S/regen/gen.py "${GW[@]}" > $RUN/logs/gen_w${k}_gpu${GPU[$i]}.log 2>&1 &
      pids+=($!)
    done
    for h in "${XJOBS[@]}"; do
      read -r -a X <<< "$h"; IFS=, read -r -a XG <<< "${X[1]}"
      for ((i = 0; i < ${#XG[@]}; i++)); do
        SJOB=${X[0]} SGRES=$(xgres ${X[0]}) SNAME=${TAG}_x${X[0]}_gen${k}_$i step x ${XG[$i]} $CPUS \
          $PY -I $S/regen/gen.py "${GW[@]}" > $RUN/logs/gen_x${X[0]}_w${k}_gpu${XG[$i]}.log 2>&1 &
        pids+=($!)
      done
    done
  done
  rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
  [ $rc -eq 0 ] && [ "$(units_left $RUN/queue_gen)" -eq 0 ] || fail "gen (see $RUN/logs/gen_*.log)"
  log "gen: $(( $(date +%s) - T_STAGE )) s ($(grep -h 'GEN PLAN' $RUN/logs/gen_plan.log | tail -1))"
  finish gen
fi
stop_after gen

T_STAGE=$(date +%s)
if ! stage assemble; then
  WORKERS=$NCPU step assemble ${GPU[0]} $NCPU $PY -I $S/regen/assemble.py --target-set $SET_PATH --cache-root $RUN/cache \
    --report $RUN/assembly.json "${SUB[@]}" --output $ASSEMBLED > $RUN/logs/assemble.log 2>&1 || fail assemble
  finish assemble
fi
stop_after assemble

T_STAGE=$(date +%s)
if ! stage posture; then
  step posture $GPUS $NCPU $PY -I $S/regen/posture.py $SET_PATH $ASSEMBLED $RUN/cand $RUN/posture_rejects.npz \
    $RUN/posture_revd_rejects.npz --per-gpu $POSTURE_PER_GPU --report-posture $RUN/logs/posture.json \
    --report-revd $RUN/posture_revd.json > $RUN/logs/posture.log 2>&1 || fail "posture (see $RUN/logs/posture.log)"
  step fold_posture ${GPU[0]} $CPUS $PY -I $S/fold_arm_start_rejects.py --target-set $SET_PATH --table $ASSEMBLED \
    --output $POSTURE_TABLE --reject posture=$RUN/posture_rejects.npz --reject posture_revd=$RUN/posture_revd_rejects.npz \
    > $RUN/logs/fold_posture.log 2>&1 || fail fold_posture
  finish posture
fi
stop_after posture

T_STAGE=$(date +%s)
if ! stage pairs; then
  WORKERS=$HALF step pairs ${GPU[0]} $NCPU $PY -I $S/regen/pairs.py $SET_PATH $RUN/pairs.npz - $POSTURE_TABLE \
    > $RUN/logs/pairs.log 2>&1 &
  p1=$!
  WORKERS=$HALF step heights_pre ${GPU[0]} $NCPU $PY -I $S/regen/heights.py --target-set $SET_PATH "${SUB[@]}" \
    --arm-start-table $POSTURE_TABLE --output $HEIGHTS > $RUN/logs/heights_pre.log 2>&1 &
  p2=$!
  wait $p1 || fail "pairs (see $RUN/logs/pairs.log)"
  wait $p2 || fail "heights_pre (see $RUN/logs/heights_pre.log)"
  finish pairs
fi
stop_after pairs

T_STAGE=$(date +%s)
if ! stage physics; then
  if [ ! -e $Q/.made ]; then
    rm -rf $Q
    step split ${GPU[0]} $CPUS $PY -I $F split --pairs $RUN/pairs.npz --queue $Q --rows-per-unit $ROWS_PER_UNIT \
      > $RUN/logs/split.log 2>&1 || fail "split (see $RUN/logs/split.log)"
  fi
  requeue $Q
  filter_workers $Q $P/units filter || log "a filter worker failed (see $RUN/logs/filter_*.log)"
  left=$(units_left $Q)
  [ "$left" -eq 0 ] || fail "physics: $left units left (see $RUN/logs/filter_*.log); rerun to resume"
  log "physics: $(( $(date +%s) - T_STAGE )) s ($(grep -h 'built in' $RUN/logs/filter_*.log | sed 's/.*built in \([0-9]*\) s.*/\1/' | sort -n | tr '\n' ' ')s model builds)"
  step merge ${GPU[0]} $CPUS $PY -I $F merge --queue $Q --output-dir $P/units --merged $P \
    > $RUN/logs/merge.log 2>&1 || fail "merge (see $RUN/logs/merge.log)"
  finish physics
fi
stop_after physics

T_STAGE=$(date +%s)
if ! stage siblings; then
  rm -f $RUN/done/sib_merged
  COUNT=0
  if [ "$SIBLINGS" -gt 0 ]; then
    rm -f $SIB/select.json
    step sib_select ${GPU[0]} $CPUS $PY -I $S/near_siblings.py --target-set $SET_PATH --table $POSTURE_TABLE \
      --pairs $RUN/pairs.npz --hold $P/all_hold.npz --reject $P/physics_rejects.npz --reject $P/ik_rejects.npz \
      --per-group $SIBLINGS --output $SIB/cells.npz --report $SIB/select.json > $RUN/logs/sib_select.log 2>&1 \
      || fail "sib_select (see $RUN/logs/sib_select.log)"
    COUNT=$(json_int $SIB/select.json siblings) || fail "sib_select: no sibling count in $SIB/select.json"
    log "siblings: $(jq -c '{hover_only_targets, targets_with_siblings, groups_with_siblings, siblings}' $SIB/select.json)"
  fi
  if [ "$COUNT" -gt 0 ]; then
    if [ ! -e $RUN/done/sib_pairs ]; then
      WORKERS=$NCPU step sib_pairs ${GPU[0]} $NCPU $PY -I $S/regen/pairs.py $SET_PATH $SIB/pairs.npz $SIB/cells.npz \
        $POSTURE_TABLE > $RUN/logs/sib_pairs.log 2>&1 || fail "sib_pairs (see $RUN/logs/sib_pairs.log)"
      touch $RUN/done/sib_pairs
    fi
    if [ ! -e $QS/.made ]; then
      rm -rf $QS
      step sib_split ${GPU[0]} $CPUS $PY -I $F split --pairs $SIB/pairs.npz --queue $QS \
        --rows-per-unit $ROWS_PER_UNIT > $RUN/logs/sib_split.log 2>&1 || fail "sib_split (see $RUN/logs/sib_split.log)"
    fi
    requeue $QS
    filter_workers $QS $SIB/units sib || log "a sibling filter worker failed (see $RUN/logs/sib_*.log)"
    left=$(units_left $QS)
    [ "$left" -eq 0 ] || fail "siblings: $left units left (see $RUN/logs/sib_*.log); rerun to resume"
    step sib_merge ${GPU[0]} $CPUS $PY -I $F merge --siblings --queue $QS --output-dir $SIB/units \
      --merged $SIB/physics > $RUN/logs/sib_merge.log 2>&1 || fail "sib_merge (see $RUN/logs/sib_merge.log)"
    KEPT=$(json_int $SIB/physics/summary.json kept_cells) || fail "sib_merge: no kept_cells in $SIB/physics/summary.json"
    # The fold takes the sibling keep list and its rungs whenever the siblings were held (an empty list keeps
    # nothing; the fold reconciles every rung list with the cells it keeps).
    touch $RUN/done/sib_merged
    log "siblings: $KEPT of $COUNT sibling cells kept"
  fi
  finish siblings
fi
stop_after siblings

T_STAGE=$(date +%s)
if ! stage fold; then
  FOLD=(--reject physics=$P/physics_rejects.npz --reject ik=$P/ik_rejects.npz --feedforward ladder=$P/feedforward_rungs.npz)
  if [ -e $RUN/done/sib_merged ]; then
    FOLD+=(--keep siblings=$SIB/physics/keep_cells.npz --feedforward ladder_siblings=$SIB/physics/feedforward_rungs.npz)
  fi
  step fold ${GPU[0]} $CPUS $PY -I $S/fold_arm_start_rejects.py --target-set $SET_PATH --table $POSTURE_TABLE \
    --output $TABLE "${FOLD[@]}" > $RUN/logs/fold_physics.log 2>&1 || fail "fold (see $RUN/logs/fold_physics.log)"
  WORKERS=$NCPU step heights ${GPU[0]} $NCPU $PY -I $S/regen/heights.py --target-set $SET_PATH "${SUB[@]}" \
    --arm-start-table $TABLE --output $HEIGHTS > $RUN/logs/heights.log 2>&1 || fail heights
  finish fold
fi
stop_after fold

T_STAGE=$(date +%s)
if ! stage report; then
  WORKERS=$HALF step report_final ${GPU[0]} $NCPU $PY -I $S/regen/report.py $RUN/cache $RUN/report_final.json \
    $SET_PATH=$TABLE > $RUN/logs/report_final.log 2>&1 || fail "report (see $RUN/logs/report_final.log)"
  finish report
fi
log "regen $SET complete: $TABLE, $HEIGHTS, $RUN/report_final.json, $P/summary.json"
stop_after report
[ -n "$BASE_TABLE" ] && merge_tables
exit 0

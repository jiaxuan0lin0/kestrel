#!/usr/bin/env bash
# The large network as a Slurm job on B200 or B300 cards: tokens and memories 512 wide, two Transformer layers before the
# memories and six behind them. All else is as in train/job.sbatch. Set the values in the two blocks below, then submit it from
# the repository, a folder that all nodes see:
#
#     sbatch train/job_large.sbatch
#
# It runs train/slurm.sh: setup, a check of every node and of the network between them, the steps of our data that are not
# finished yet, training on all GPUs. Shortly before its time limit the job goes back into the queue and continues from
# where it was, until UPDATES.
# Options before the file win over its lines.

# ---- 1. What to ask the cluster for ----
#SBATCH --nodes=5
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-gpu=14
#SBATCH --time=3-00:00:00
# If your cluster needs them, remove one # and fill in the name:
##SBATCH --partition=NAME
##SBATCH --account=NAME
##SBATCH --qos=NAME

# The rest can stay as it is.
#SBATCH --job-name=kestrel-large
#SBATCH --ntasks-per-node=1
#SBATCH --mem=0
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --open-mode=append
#SBATCH --output=slurm-%x-%j.out

# ---- 2. What to train ----
NAME=large                  # the run; its files go to runs/NAME
UPDATES=200000              # its end, counted from the first start
ENVS=16384                  # environments per GPU
PARTS=8                     # a minibatch is computed in 8 parts of 8,192 rows, for the same gradient; 16 need 14 GiB less
PLACEMENT=replicated        # every GPU holds all objects; "sharded" divides them, if the memory does not suffice
SOLVER_ROWS=2048            # constraint rows of the physics per environment; an episode that needs more is discarded
REPO=GayunLam/archive-0417  # Hugging Face dataset repository of the data
MAKE_DATA=tabletop          # our target set: its finished steps are downloaded, the others run first (train/PREPARE.md)
# If the nodes have several networks, name the fast one (see "ip addr" and "ibv_devinfo" on a node):
# export NCCL_SOCKET_IFNAME=NAME NCCL_IB_HCA=NAME

cd "${SLURM_SUBMIT_DIR:?submit this file with sbatch}" || exit 2
options=(--name "$NAME" --updates "$UPDATES" --envs "$ENVS")
[[ -z "$REPO" ]] || options+=(--repo "$REPO")
[[ -z "$MAKE_DATA" || " $* " == *" --make-data "* ]] || options+=(--make-data "$MAKE_DATA")
while [[ $# -gt 0 && "$1" != -- ]]; do options+=("$1"); shift; done
# A minibatch has 4 x ENVS rows: 16 steps of a quarter of the environments. The layers are compiled for the rows of one part.
exec bash train/slurm.sh "${options[@]}" -- env.object_placement="$PLACEMENT" \
    env.sim.physics.solver_cfg.njmax="$SOLVER_ROWS" agent.entity_token_width=512 agent.entity_token_layers=8 \
    agent.entity_token_layers_before=2 agent.micro_batches="$PARTS" agent.entity_token_chunk_rows="$((4 * ENVS / PARTS))" "${@:2}"

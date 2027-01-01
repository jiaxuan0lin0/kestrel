#!/usr/bin/env bash
# One training as a Slurm job, on one node or on several connected ones. Set the values in the two blocks below,
# then submit it from the repository, a folder that all nodes see:
#
#     sbatch train/job.sbatch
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
#SBATCH --job-name=kestrel
#SBATCH --ntasks-per-node=1
#SBATCH --mem=0
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --open-mode=append
#SBATCH --output=slurm-%x-%j.out

# ---- 2. What to train ----
NAME=main                   # the run; its files go to runs/NAME
UPDATES=200000              # its end, counted from the first start
ENVS=16384                  # environments per GPU: 16384 on a B200 or B300, 8192 on a card with 32 GB
PLACEMENT=replicated        # every GPU holds all objects; "sharded" divides them, for cards with less memory
SOLVER_ROWS=2048            # constraint rows of the physics per environment; an episode that needs more is discarded. 1280 on a card with 32 GB
REPO=GayunLam/archive-0417  # Hugging Face dataset repository of the data
MAKE_DATA=tabletop          # our target set: its finished steps are downloaded, the others run first (train/PREPARE.md)
# If the nodes have several networks, name the fast one (see "ip addr" and "ibv_devinfo" on a node):
# export NCCL_SOCKET_IFNAME=NAME NCCL_IB_HCA=NAME

cd "${SLURM_SUBMIT_DIR:?submit this file with sbatch}" || exit 2
options=(--name "$NAME" --updates "$UPDATES" --envs "$ENVS")
[[ -z "$REPO" ]] || options+=(--repo "$REPO")
[[ -z "$MAKE_DATA" || " $* " == *" --make-data "* ]] || options+=(--make-data "$MAKE_DATA")
while [[ $# -gt 0 && "$1" != -- ]]; do options+=("$1"); shift; done
exec bash train/slurm.sh "${options[@]}" -- env.object_placement="$PLACEMENT" \
    env.sim.physics.solver_cfg.njmax="$SOLVER_ROWS" "${@:2}"

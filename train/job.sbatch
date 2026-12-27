#!/usr/bin/env bash
# One training as a Slurm job, on one node or on several connected ones. Set the values in the two blocks below,
# then submit it from the repository, a folder that all nodes see:
#
#     sbatch train/job.sbatch
#
# It runs train/slurm.sh: setup, a check of every node and of the network between them, training on all GPUs. Shortly
# before its time limit the job goes back into the queue and continues from the newest checkpoint, until UPDATES.
# Options before the file win over its lines. A short trial of a new cluster:
#
#     sbatch --nodes=2 --time=1:00:00 train/job.sbatch --example --name trial --updates 3 --envs 64 \
#         -- --target-set example

# ---- 1. What to ask the cluster for ----
#SBATCH --nodes=4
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
UPDATES=70000               # its end, counted from the first start
ENVS=16384                  # environments per GPU: 16384 on a B300, 8192 on a card with 32 GB
PLACEMENT=replicated        # every GPU holds all objects; "sharded" divides them, for cards with less memory
REPO=                       # Hugging Face dataset repository to download the data from; empty: it is in data/ already
MAKE_DATA=                  # a name: first make a target set of this name on all nodes (train/PREPARE.md), then train on it
# If the nodes have several networks, name the fast one (see "ip addr" and "ibv_devinfo" on a node):
# export NCCL_SOCKET_IFNAME=NAME NCCL_IB_HCA=NAME

cd "${SLURM_SUBMIT_DIR:?submit this file with sbatch}" || exit 2
options=(--name "$NAME" --updates "$UPDATES" --envs "$ENVS")
[[ -z "$REPO" ]] || options+=(--repo "$REPO")
[[ -z "$MAKE_DATA" ]] || options+=(--make-data "$MAKE_DATA")
while [[ $# -gt 0 && "$1" != -- ]]; do options+=("$1"); shift; done
exec bash train/slurm.sh "${options[@]}" -- env.object_placement="$PLACEMENT" "${@:2}"

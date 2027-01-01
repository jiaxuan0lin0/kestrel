# Training

For everyone who starts a training, on one GPU, one machine or many. On a Slurm cluster one job does everything, from a
fresh clone to the trained policy ([details](#3-train)):

```bash
git clone https://github.com/jiaxuan0lin0/kestrel.git && cd kestrel
# set the nodes, GPUs, time and name at the top of train/job.sbatch, then
sbatch train/job.sbatch
```

Without Slurm, follow steps 1 and 2; then one command trains on all GPUs of a machine:

```bash
train/launch.sh --name first --updates 200000 -- --target-set tabletop_restmodes
```

| File | Purpose |
| --- | --- |
| `check_environment.py` | Checks that this machine has our exact software versions and working GPUs |
| `fetch_data.py` | Downloads the data and checks every file |
| `job.sbatch` | The file to submit to Slurm: nodes, GPUs, time and the run's settings at the top |
| `job_large.sbatch` | The same for the large network, on B200 or B300 cards |
| `slurm.sh` | The whole way as one Slurm job: setup, check of every node, training, continuing |
| `setup.sh` | Installs the environment and downloads the data; does steps 1 and 2 |
| `launch.sh` | Starts training on one node, or one node's part of a larger run |
| `compare_curve.py` | Compares a run with our learning curve (`reference/`) |
| `find_checkpoint.py` | Finds the newest complete checkpoint; used by the two scripts |
| `train.py` | The training program itself |
| `prepare.sh`, `shape_encoder/`, `detour/` | Only to make the training data yourself: [PREPARE.md](PREPARE.md) |

## 1. Install

```bash
git clone --recurse-submodules https://github.com/jiaxuan0lin0/kestrel.git && cd kestrel
uv sync --extra cu130
source .venv/bin/activate      # do not use `uv run`: without --extra cu130 it replaces PyTorch
```

**Use this environment, not an existing Isaac Lab or Newton installation.** We use a Newton commit that is in no release, a
fixed Isaac Lab commit, and our own contact and solver code in `manipulation/physics/newton`. Other versions run without an
error and train differently. Requirements and known problems: [docs/INSTALL.md](../docs/INSTALL.md).

## 2. Data

```bash
export KESTREL_DATA=/fast/disk/kestrel_data    # without it: data/ in this repository
train/setup.sh --prepared --repo GayunLam/archive-0417  # objects, target grasps and the finished tables, 28 GB
train/prepare.sh --name tabletop                        # makes the other tables, on all GPUs of this machine
python train/check_environment.py
```

Under Slurm the job does this itself. Train on the result with `-- --target-set tabletop_restmodes`.

Every downloaded file is compared with its checksum. `check_environment.py` must end without a `FAIL` on every node.

## 3. Train

The number of nodes, GPUs per node and environments are arguments; nothing is fixed in the code. Nodes of one run may have
different numbers of GPUs. On one machine, the command at the top is all you need.

| Card | Environments per GPU | Why |
| --- | --- | --- |
| RTX 5090, 32 GB | 8,192 (default) | 26 GiB in use with 8 or 9 objects |
| B200, 180 GB | `--envs 16384` | About 140 GB with all 1,000 objects of `tabletop` on every card (estimated, not measured) |
| B300, 288 GB | `--envs 16384` | The same; memory is not the limit |
| B200, large network | `--envs 16384` | About 157 GiB with all 1,000 objects of `tabletop` on every card (estimated, not measured); 143 GiB with `PARTS=16` |

On B200 and B300 cards, let every one hold all objects and give the physics more room per environment, as `job.sbatch`
does: `-- env.object_placement=replicated env.sim.physics.solver_cfg.njmax=2048`. The sampler
then moves practice between all of them. By default the objects are divided among the cards, which suits cards with less memory; [docs/object_placement.md](../docs/object_placement.md) compares both.

**Slurm.** Set the nodes, GPUs, time and the name of the run at the top of [`job.sbatch`](job.sbatch), then submit it from
the repository:

```bash
sbatch train/job.sbatch
```

[`job_large.sbatch`](job_large.sbatch) is the same job for the large network: tokens and memories 512 wide and not 256, six
Transformer layers behind the memories and not two. Playing or continuing its checkpoints by hand needs
the same `agent.` settings as in the file.

Both call `slurm.sh`, which also takes everything as arguments, for example GPUs wherever they are free, 5 on one node and 6
on another:

```bash
sbatch --nodes=8 --gpus=45 --cpus-per-gpu=14 --time=3-00:00:00 \
    train/slurm.sh --repo GayunLam/archive-0417 --make-data tabletop --name big --updates 200000 --envs 16384
```

The job writes `slurm-kestrel-<job>.out` and goes through these steps:

1. Install the environment and download the data. What is there already is only checked.
2. Check every node: it sees the shared folder, has the environment of `uv.lock`, and its GPUs work. With several nodes,
   check that all GPUs reach each other, and print how long one sum over them takes. Then check that the disk has room for
   two checkpoints. If something is wrong, the job stops here and says what.
3. Train on all GPUs.
4. After a failure, or 5 minutes before its time limit, go back into the queue and continue from the newest checkpoint. A
   start that saved no new checkpoint is not repeated.

- **To finish our data in the job**, add `--make-data tabletop`. The job downloads the finished steps of [PREPARE.md](PREPARE.md),
  runs the others on all its GPUs, and trains on the result. With `--data-only` it stops before the training.
- **To train on grasps of your own**, add `--make-data my_set --grasps <folder>`. The job then runs all steps.
- **Where compute nodes have no internet access**, run `train/setup.sh --prepared --repo GayunLam/archive-0417` on the login
  node first (`--source --dexonomy` instead of `--prepared` for grasps of your own) and submit the same job afterwards.
- A partition or an account goes into `job.sbatch`, or before `train/slurm.sh`.

**Without Slurm.** Run the same command on every node; only `--gpus` may differ:

```bash
train/launch.sh --name big --updates 200000 --envs 16384 --nodes 3 --head node1:29500 --job-id run1            # all GPUs here
train/launch.sh --name big --updates 200000 --envs 16384 --nodes 3 --head node1:29500 --job-id run1 --gpus 5   # 5 GPUs here
```

- Files go to `runs/NAME`, or `$KESTREL_RUNS/NAME`. **All nodes must share this folder**: each GPU writes its part of a
  checkpoint there.
- Settings of `train.py` go after `--`, for example `-- --seed 43 agent.save_interval=200`.
- `--dry-run` prints the command without starting it.

What to watch, and the limits of large runs: [docs/TRAINING.md](../docs/TRAINING.md#watch-a-run).

## 4. Continue a run

Add `--resume` to the same command, with a new `--job-id` when not using Slurm. `--updates` stays the total. Under Slurm a job
that fails after saving a new checkpoint continues by itself.

The total number of GPUs must stay the same; how they are spread over nodes may change. With another total, add
`-- --amend rank_layout=fresh`: weights and optimizer continue, the sampler's statistics and stored states start again.
A run with `env.object_placement=replicated` continues on any number of GPUs and keeps the sampler's statistics; see
[docs/object_placement.md](../docs/object_placement.md).

To continue on another machine, or from a checkpoint of before the project was renamed, see
[docs/TRAINING.md](../docs/TRAINING.md#move-a-run-to-another-machine).

## 5. Compare a run with ours

Our curve comes from a small run with today's defaults: 100 grasps of 10 objects from the default target set, 4 GPUs with 8,192
environments each. In percent of finished episodes:

| Update | Reached the object (A10) | Grasp held on the table (B10) | Final success |
| --- | --- | --- | --- |
| 500 | 83.3 | 17.6 | 0.0 |
| 1,000 | 91.8 | 33.1 | 10.9 |
| 1,600 | 92.7 | 43.8 | 25.7 |

It is one run. To repeat it, with the data of the default set (they are not in the public dataset):

```bash
train/launch.sh --name reproduce --updates 1700 --gpus 4 -- \
    --targets "$(cat train/reference/targets_100grasps.txt)" env.object_placement=replicated
python train/compare_curve.py runs/reproduce
```

Two runs with the same settings, from an earlier version, differed by up to 1 point at update 900. A run on `tabletop` has 400
times as many grasps, so its curve is another one; the first sign that it learns is A10.

# Training

For everyone who starts a training, on one GPU, one machine or many. On a Slurm cluster one job does everything, from a
fresh clone to the trained policy ([details](#3-train)):

```bash
git clone https://github.com/jiaxuan0lin0/kestrel.git && cd kestrel
# set the nodes, GPUs, time, name and data repository at the top of train/job.sbatch, then
sbatch train/job.sbatch
```

Without Slurm, follow steps 1 and 2; then one command trains on all GPUs of a machine:

```bash
train/launch.sh --name first --updates 70000
```

| File | Purpose |
| --- | --- |
| `check_environment.py` | Checks that this machine has our exact software versions and working GPUs |
| `fetch_data.py` | Downloads the training data and checks it against `data_manifest.txt`, or `example_manifest.txt` |
| `job.sbatch` | The file to submit to Slurm: nodes, GPUs, time and the run's settings at the top |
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

The data repository is private, so log in first with `hf auth login`.

```bash
export KESTREL_DATA=/fast/disk/kestrel_data    # without it: data/ in this repository
python train/fetch_data.py --repo <data repository>
python train/check_environment.py
```

`fetch_data.py` downloads what is missing and compares every file with `data_manifest.txt`; without `--repo` it only
compares. `check_environment.py` must end without a `FAIL` on every node.

To try the installation first, download only the example set (two objects) and start a few updates with it:

```bash
python train/fetch_data.py --repo <data repository> --example
train/launch.sh --name try --updates 3 --envs 64 --gpus 1 -- --target-set example
```

## 3. Train

The number of nodes, GPUs per node and environments are arguments; nothing is fixed in the code. Nodes of one run may have
different numbers of GPUs. On one machine, the command at the top is all you need.

| Card | Environments per GPU | Why |
| --- | --- | --- |
| RTX 5090, 32 GB | 8,192 (default) | 27.5 GB in use |
| B300, 288 GB | `--envs 16384` | Fills the GPU's computing power; memory is not the limit |

With many cards, let every one hold all objects: `-- env.object_placement=replicated`. By default the objects are divided
among the cards, which suits cards with less memory; [docs/object_placement.md](../docs/object_placement.md) compares both.

**Slurm.** Set the nodes, GPUs, time and the name of the run at the top of [`job.sbatch`](job.sbatch), then submit it from
the repository:

```bash
sbatch train/job.sbatch
```

It calls `slurm.sh`, which also takes everything as arguments, for example GPUs wherever they are free, 5 on one node and 6
on another:

```bash
sbatch --nodes=8 --gpus=45 --cpus-per-gpu=14 --time=3-00:00:00 \
    train/slurm.sh --repo <data repository> --name big --updates 70000 --envs 16384
```

The job writes `slurm-kestrel-<job>.out` and goes through these steps:

1. Install the environment and download the data. What is there already is only checked.
2. Check every node: it sees the shared folder, has the environment of `uv.lock`, and its GPUs work. With several nodes,
   check that all GPUs reach each other, and print how long one sum over them takes. Then check that the disk has room for
   two checkpoints. If something is wrong, the job stops here and says what.
3. Train on all GPUs.
4. After a failure, or 5 minutes before its time limit, go back into the queue and continue from the newest checkpoint. A
   start that saved no new checkpoint is not repeated.

- **To make the training data in the job instead of downloading it**, add `--make-data my_set`. The job then downloads only the
  source files (103 MB), runs all steps of [PREPARE.md](PREPARE.md) on its first node, and trains on the result. Making the data
  takes hours and uses one node, so for a large run make it first in a job of one node, with `--data-only` added.
- **Where compute nodes have no internet access**, run `train/setup.sh --repo <data repository>` on the login node first (with
  `--source` if the job makes the data) and submit the same job afterwards.
- **To try a new cluster**, take the example set: `sbatch --nodes=2 --time=1:00:00 train/job.sbatch --example --name trial
  --updates 3 --envs 64 -- --target-set example`.
- A partition or an account goes into `job.sbatch`, or before `train/slurm.sh`.

**Without Slurm.** Run the same command on every node; only `--gpus` may differ:

```bash
train/launch.sh --name big --updates 70000 --envs 16384 --nodes 3 --head node1:29500 --job-id run1            # all GPUs here
train/launch.sh --name big --updates 70000 --envs 16384 --nodes 3 --head node1:29500 --job-id run1 --gpus 5   # 5 GPUs here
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

## 5. Check that it reproduces our results

Do this once on a new cluster, with 65,536 environments in total, whatever the number of GPUs (for example 8 x 8,192 or
4 x 16,384):

```bash
train/launch.sh --name reproduce --updates 2100
python train/compare_curve.py runs/reproduce
```

The reference run used today's defaults, so no options are needed. Our curve, in percent of finished episodes:

| Update | Reached the object (A10) | Grasp held on the table (B10) | Final success |
| --- | --- | --- | --- |
| 500 | 85.8 | 10.5 | 4.0 |
| 1,000 | 89.5 | 16.5 | 9.3 |
| 1,500 | 90.0 | 25.1 | 15.5 |
| 2,000 | 90.2 | 29.2 | 19.2 |

Two runs with the same settings, from an earlier version, differed by up to 1 point at update 900. Differences above 3
points at update 2,000 are a reason to look for a cause before a long run. More environments learn faster per update, so
the curve only holds for 65,536.

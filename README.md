# Kestrel

Training code. Runs on one GPU, one machine or a Slurm cluster.

## Installation

Linux, an NVIDIA GPU with driver 580 or newer, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/jiaxuan0lin0/kestrel.git && cd kestrel
train/setup.sh --repo <data repository> --example     # the environment and a small example set
```

## Train

```bash
train/launch.sh --name smoke --updates 2 --envs 64 --gpus 1 -- --target-set example     # a first try
sbatch train/job.sbatch                                                                 # the full training under Slurm
```

Set the nodes, GPUs, time and data repository at the top of [train/job.sbatch](train/job.sbatch).

| You want to | Read |
| --- | --- |
| Solve an installation problem | [docs/INSTALL.md](docs/INSTALL.md) |
| Train on several machines, continue a run, compare it with ours | [train/README.md](train/README.md) |
| Watch a run, change settings, play a checkpoint | [docs/TRAINING.md](docs/TRAINING.md) |
| Know what the data files are | [docs/DATA.md](docs/DATA.md) |

Please do not pass this repository on. Sources and licences of the parts by others: [assets/README.md](assets/README.md).

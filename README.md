# Kestrel

Training code. Runs on one GPU, one machine or a Slurm cluster.

## Installation

Linux, an NVIDIA GPU with driver 580 or newer, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/jiaxuan0lin0/kestrel.git && cd kestrel
```

## Train

```bash
hf auth login             # once: the data repository is private
sbatch train/job.sbatch   # installs, downloads the data, computes the missing tables, trains
```

Set the nodes, GPUs and time at the top of [train/job.sbatch](train/job.sbatch). Without Slurm: [train/README.md](train/README.md).

| You want to | Read |
| --- | --- |
| Solve an installation problem | [docs/INSTALL.md](docs/INSTALL.md) |
| Train on several machines, continue a run, compare it with ours | [train/README.md](train/README.md) |
| Watch a run, change settings, play a checkpoint | [docs/TRAINING.md](docs/TRAINING.md) |
| Know what the data files are | [docs/DATA.md](docs/DATA.md) |

Sources and licences of the parts by others: [assets/README.md](assets/README.md).

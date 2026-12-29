# Installation

For everyone who runs the code on a new machine or cluster, or has a problem with the installation. Most people need only this,
from the repository root:

```bash
uv sync --extra cu130
source .venv/bin/activate
python train/fetch_data.py --prepared --repo GayunLam/archive-0417
python train/check_environment.py
```

The rest of this page explains the requirements, the versions, the check and the known problems. The [data](DATA.md) has its
own page.

## Requirements

- Linux with glibc 2.35 or newer (Ubuntu 22.04 or newer), on x86_64 or aarch64.
- An NVIDIA GPU with driver 580 or newer (CUDA 13).
- [uv](https://docs.astral.sh/uv/) (tested with 0.12) and `git`.
- A C compiler (`cc`) and [Rust](https://rustup.rs) with `rustup`: `uv` compiles `native/`, the CPU-heavy parts of this
  project.

`train/setup.sh` runs the commands of the first box except the last one. Where `uv` or Rust is missing, it installs them into
`.tools/` of the repository, without administrator rights.

More requirements:

- About 9 GB of disk space for the environment, and about as much for the download cache of `uv`. For the runs, 100 GB of free
  space; checkpoints are large.
- `numactl`, so that `train/launch.sh` can bind each GPU process to its CPU cores.
- Only to [make the training data yourself](../train/PREPARE.md): `g++` and the extra `detour`
  (`uv sync --extra cu130 --extra detour`).

Isaac Sim, Omniverse Kit and PhysX are not needed.

| Hardware | Command | Status |
| --- | --- | --- |
| GeForce RTX 5090, x86_64 | `uv sync --extra cu130` | Tested: training runs on it with these package versions |
| B200 or B300, x86_64 | `uv sync --extra cu130` | Not tested yet |
| GB300, aarch64 | `uv sync --extra cu130` | Not tested yet |
| No GPU, x86_64 | `uv sync --extra cpu` | Tested; for unit tests and tools, not for training |
| Container, x86_64 or aarch64 | `docker/Dockerfile`, see [its page](../docker/README.md) | Not built yet |

There is one GPU stack for all cards. PyTorch has binaries for compute capability 12.0 (RTX 5090) and 10.0; the B200 (10.0) and
the B300 (10.3) run the latter. Warp compiles its kernels for the installed GPU at the first start.

| Package | Version |
| --- | --- |
| Python | 3.12 |
| Isaac Lab | commit `f6d892f922cc1ec56e0853d05c366d01d8d9b350` (`VERSION` 3.1.0), the submodule `third_party/IsaacLab` |
| Newton | 1.10.0.dev0, commit `dbba5bd94cf10e3a68d162abbf340aae617eeefe`, the open pull request 6147 (support for MuJoCo 4.2) |
| Warp | 1.20.1 |
| MuJoCo / MuJoCo Warp | 4.2.0 / 4.2.0 |
| PyTorch / torchvision | 2.11.0 / 0.26.0, CUDA 13.0 builds |
| rsl_rl (`rsl-rl-lib`) | 5.0.1 |

`uv.lock` pins every package. A checkpoint records the versions of Newton, MuJoCo Warp and Warp, and it does not load with
other versions.

## Steps

### 1. Clone the repository with Isaac Lab

```bash
git clone --recurse-submodules https://github.com/jiaxuan0lin0/kestrel.git
cd kestrel
```

If you cloned without `--recurse-submodules`, run `git submodule update --init`.

### 2. Create the environment

```bash
uv sync --extra cu130      # or: uv sync --extra cpu
source .venv/bin/activate
```

This downloads Python 3.12, installs all packages into `.venv`, and builds Newton from source. Isaac Lab and this project are
installed in editable mode. Run the same command again after an update of the repository.

Always name one of the two extras. `uv sync` or `uv run` without an extra replaces PyTorch by the build from PyPI. Use the
activated environment and plain `python`, or `uv run --no-sync`.

### 3. Put the data in place

See [Data](DATA.md). Training does not start without it, and the check below fails without it.

### 4. Check the machine

```bash
export PYTHONNOUSERSITE=1
python train/check_environment.py
```

The script compares this machine with the repository and prints every difference:

- the installed packages are exactly those of `uv.lock`;
- Newton is installed from the locked commit, and Isaac Lab is the clean commit of the submodule;
- no installed file of Newton, MuJoCo Warp, Warp or rsl_rl was changed;
- a PyTorch and a Warp kernel run on every visible GPU;
- the driver is new enough, there is free disk space for a run, and the data directory is not empty.

Each line starts with `ok` or `FAIL`. The exit code is 0 if every check passes and 1 otherwise. On a cluster, run it once on
every node. `--no-gpu` skips the GPU checks and runs the kernels on the CPU.

The packages are the unmodified public releases and commits. Our own changes to the physics are in
`manipulation/physics/newton/` in this repository.

### 5. Run a smoke test

Run the first command of the [Quick start](../README.md#quick-start) before any real training.

## Known problems

- **`compute capability ... has no PyTorch binary` or `no kernel image is available`.** The locked PyTorch build does not
  support this GPU.
- **`Failed to build kestrel-native`.** Rust or `cc` is missing or too old: run `train/setup.sh`, which installs the version of
  `native/rust-toolchain.toml`.
- **aarch64.** `psutil` and `PyOpenGL-accelerate` have no wheel there, so `uv sync` compiles them and needs a C compiler. Open3D
  is 0.20.0 instead of 0.19.0. All other packages have the same version as on x86_64.
- **`Distribution not found at: .../third_party/IsaacLab/source/isaaclab` during `uv sync`.** The Isaac Lab submodule is
  empty. Run `git submodule update --init`.
- **`uv sync` cannot fetch Newton.** The commit belongs to a pull request that is not merged. If GitHub no longer has it, use
  the backup file `newton-dbba5bd9.bundle`, which has the same commit. The lock file and the check stay the same:

  ```bash
  GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=url.<path>/newton-dbba5bd9.bundle.insteadOf \
    GIT_CONFIG_VALUE_0=https://github.com/newton-physics/newton.git uv sync --extra cu130
  ```
- **`CachedLaunch replays CUDA launches only`.** Training and playback need a GPU; `--device cpu` does not work.
- **A system with glibc older than 2.35.** Some wheels (for example `ovstage`) are built for glibc 2.35 and do not
  install. Use a container or a newer system.

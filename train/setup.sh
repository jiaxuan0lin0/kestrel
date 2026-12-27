#!/usr/bin/env bash
# Install the environment and download the training data, on one machine without a GPU. What is there already is only
# checked, so it can run again at any time. train/slurm.sh calls it first; call it yourself where the compute nodes have
# no internet access, on the login node before submitting.
set -euo pipefail

usage() {
    cat <<'TEXT'
Usage: train/setup.sh [--repo OWNER/NAME] [--example | --source | --prepared] [--dexonomy]

  --repo OWNER/NAME  Hugging Face dataset repository of the training data. Without it the data must be there already.
  --example          Only the small example target set.
  --source           Not the training data but what train/prepare.sh makes it from, and the programs for that.
  --prepared         The same with the finished steps of our target set tabletop.
  --dexonomy         Also Dexonomy, which only new target grasps need (step 4 of train/prepare.sh).

Environment: <repository>/.venv, or the Python in KESTREL_PYTHON, which is then left as it is; with --dexonomy also
             third_party/Dexonomy/.venv, or the Python in DEXONOMY_PYTHON.
Data:        $KESTREL_DATA (default: <repository>/data).
TEXT
}

die() { echo "setup.sh: $*" >&2; exit 2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV_VERSION=0.12.18  # installed only where there is no uv
RUST_VERSION="$(sed -n 's/^channel = "\(.*\)"$/\1/p' "$ROOT/native/rust-toolchain.toml")"  # only where there is no rustup
SOURCE=0 DEXONOMY=0 fetch=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo) [[ $# -ge 2 ]] || die "--repo needs a value"; fetch+=(--repo "$2"); shift 2 ;;
        --example) fetch+=(--example); shift ;;
        --source|--prepared) SOURCE=1; fetch+=("$1"); shift ;;
        --dexonomy) DEXONOMY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; die "unknown option $1" ;;
    esac
done
if (( SOURCE )); then
    command -v g++ >/dev/null || die "making the training data needs the program g++"
fi

cd "$ROOT"
export PYTHONNOUSERSITE=1 PATH="$PATH:$ROOT/.tools"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$ROOT/.tools/python}"  # in the repository, so every node sees it
exec 9> "$ROOT/.setup.lock"
flock 9  # two jobs of one repository: the second waits and then finds everything done

need_uv() {
    command -v uv >/dev/null && return
    echo "setup.sh: uv $UV_VERSION into .tools/"
    curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_UNMANAGED_INSTALL="$ROOT/.tools" sh
}
need_rust() {  # for native/ here and in Dexonomy, which uv compiles
    command -v cc >/dev/null || die "compiling native/ needs a C compiler (cc)"
    command -v rustup >/dev/null && return
    export RUSTUP_HOME="$ROOT/.tools/rust/rustup" CARGO_HOME="$ROOT/.tools/rust/cargo"
    export PATH="$CARGO_HOME/bin:$PATH"
    [[ -x "$CARGO_HOME/bin/rustup" ]] && return
    echo "setup.sh: Rust $RUST_VERSION into .tools/rust"
    curl -LsSf https://sh.rustup.rs | sh -s -- -y --quiet --no-modify-path --profile minimal --default-toolchain "$RUST_VERSION"
}
locked() { uv sync --check --frozen --offline "$@" >/dev/null 2>&1; }

if [[ -z "${KESTREL_PYTHON:-}" ]]; then
    [[ -e third_party/IsaacLab/source ]] || git submodule update --init --depth 1 third_party/IsaacLab
    need_uv
    extras=(--extra cu130)
    (( SOURCE )) && extras+=(--extra detour)
    if locked "${extras[@]}" || locked --extra cu130 --extra detour; then
        echo "setup.sh: the environment is as in uv.lock"
    else
        echo "setup.sh: installing the environment (about 9 GB)"
        need_rust
        uv sync --frozen "${extras[@]}"
        locked "${extras[@]}" || die "the installed environment is not the one of uv.lock"
    fi
fi
(( DEXONOMY == 0 )) || [[ -n "${DEXONOMY_PYTHON:-}" ]] || die "new target grasps need DEXONOMY_PYTHON, the Python of a grasp optimiser"
"${KESTREL_PYTHON:-$ROOT/.venv/bin/python}" train/fetch_data.py "${fetch[@]}"

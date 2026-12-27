#!/usr/bin/env bash
# Install the environment and download the training data, on one machine without a GPU. What is there already is only
# checked, so it can run again at any time. train/slurm.sh calls it first; call it yourself where the compute nodes have
# no internet access, on the login node before submitting.
set -euo pipefail

usage() {
    cat <<'TEXT'
Usage: train/setup.sh [--repo OWNER/NAME] [--example | --source]

  --repo OWNER/NAME  Hugging Face dataset repository of the training data. Without it the data must be there already.
  --example          Only the small example target set.
  --source           Not the training data but what train/prepare.sh makes it from, and the programs for that.

Environment: <repository>/.venv, or the Python in KESTREL_PYTHON, which is then left as it is; with --source also
             third_party/Dexonomy/.venv, or the Python in DEXONOMY_PYTHON.
Data:        $KESTREL_DATA (default: <repository>/data).
TEXT
}

die() { echo "setup.sh: $*" >&2; exit 2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV_VERSION=0.12.18  # installed only where there is no uv
SOURCE=0 fetch=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo) [[ $# -ge 2 ]] || die "--repo needs a value"; fetch+=(--repo "$2"); shift 2 ;;
        --example) fetch+=(--example); shift ;;
        --source) SOURCE=1; fetch+=(--source); shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; die "unknown option $1" ;;
    esac
done
if (( SOURCE )); then
    for program in g++ jq; do
        command -v $program >/dev/null || die "making the training data needs the program $program"
    done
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
        uv sync --frozen "${extras[@]}"
    fi
fi
if (( SOURCE )) && [[ -z "${DEXONOMY_PYTHON:-}" ]]; then
    [[ -e third_party/Dexonomy/pyproject.toml ]] || git submodule update --init --checkout --depth 1 third_party/Dexonomy
    need_uv
    if (cd third_party/Dexonomy && locked); then
        echo "setup.sh: the environment of Dexonomy is as in its uv.lock"
    else
        echo "setup.sh: installing the environment of Dexonomy"
        (cd third_party/Dexonomy && uv sync --frozen)
    fi
fi
"${KESTREL_PYTHON:-$ROOT/.venv/bin/python}" train/fetch_data.py "${fetch[@]}"

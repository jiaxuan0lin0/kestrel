#!/usr/bin/env bash
# Run the project Python with an optional compatible runtime on older cluster nodes.
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
python_bin="${NEWTON_PYTHON:-$project_root/.venv/bin/python}"
runtime_root="${NEWTON_RUNTIME_ROOT:-$project_root/../Ego/envs/sim_eval/glibc235}"
export PYTHON_EXEC="$project_root/scripts/newton/python.sh"

if [[ -x "$runtime_root/ld-linux-x86-64.so.2" ]]; then
    python_root="$(dirname -- "$(dirname -- "$(readlink -f -- "$python_bin")")")"
    runtime_libraries="$runtime_root:$HOME/miniconda3/lib:$python_root/lib"
    exec "$runtime_root/ld-linux-x86-64.so.2" --library-path "$runtime_libraries" "$python_bin" "$@"
fi

exec "$python_bin" "$@"

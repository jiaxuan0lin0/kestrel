"""Check that this machine reproduces the training environment: packages, Newton, Isaac Lab, GPUs, free disk and data.

    python train/check_environment.py            # a machine with GPUs
    python train/check_environment.py --no-gpu   # without a GPU: the kernels run on the CPU

It compares the installed environment with uv.lock and prints one line per check, with the differences. The exit code is 0
if every check passes and 1 otherwise.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import platform
import shutil
import site
import socket
import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path

import torch
import warp as wp

REPOSITORY = Path(__file__).resolve().parents[1]
ISAACLAB = REPOSITORY / "third_party" / "IsaacLab"
UNMODIFIED = ("newton", "mujoco-warp", "warp-lang", "rsl-rl-lib")  # Isaac Lab is checked with git
MIN_DRIVER = 580  # CUDA 13
MIN_FREE_GB = 100  # a checkpoint takes about 4 GB per GPU, and the last one stays until the next is complete


@wp.kernel
def square(x: wp.array(dtype=wp.float32), y: wp.array(dtype=wp.float32)):
    i = wp.tid()
    y[i] = x[i] * x[i]


def run(*command: str, **options) -> str:
    result = subprocess.run(command, capture_output=True, text=True, **options)
    if result.returncode:
        raise RuntimeError(f"{' '.join(command)}\n{(result.stdout + result.stderr).strip()}")
    return result.stdout


def packages() -> str:
    """The environment has exactly the packages of uv.lock: uv would install, change and remove nothing."""
    base = "cu130" if torch.version.cuda else "cpu"
    where = {"UV_PROJECT_ENVIRONMENT": sys.prefix,
             "UV_PYTHON_INSTALL_DIR": str(Path(sys.base_prefix).parent)}  # setup.sh does not use uv's own directory
    problem = None
    for extras in ((base,), (base, "detour")):  # detour: one more package, only to make the training data
        try:
            run("uv", "sync", "--check", "--frozen", "--offline", *(f"--extra={extra}" for extra in extras),
                cwd=REPOSITORY, env={**os.environ, **where})
            return f"{len(list(metadata.distributions()))} packages as in uv.lock, extra {' and '.join(extras)}"
        except RuntimeError as error:  # uv's own advice leaves out the extra, which would install another PyTorch
            problem = problem or f"{error}\nto repair: uv sync --extra {base}"
    raise RuntimeError(problem)


def newton_commit() -> str:
    locked = next(p for p in tomllib.loads((REPOSITORY / "uv.lock").read_text())["package"] if p["name"] == "newton")
    expected = locked["source"]["git"].rpartition("#")[2]
    source = json.loads(metadata.distribution("newton").read_text("direct_url.json") or "{}")
    commit = source.get("vcs_info", {}).get("commit_id")
    if commit != expected:
        raise RuntimeError(f"installed from {commit or source.get('url')}, uv.lock has {expected}")
    return commit


def isaaclab_commit() -> str:
    """The submodule is at the commit of this repository and nothing in it is changed."""
    status = run("git", "submodule", "status", "third_party/IsaacLab", cwd=REPOSITORY)
    changes = run("git", "status", "--porcelain", cwd=ISAACLAB)
    if status[0] != " " or changes:
        raise RuntimeError(f"not the clean commit of this repository\n{status}{changes}".rstrip())
    return status.split()[0]


def unmodified(name: str) -> str:
    """Every installed file has the hash of the package's own record."""
    files = [file for file in metadata.distribution(name).files if file.hash]
    changed = []
    for file in files:
        path = file.locate()
        digest = hashlib.new(file.hash.mode, path.read_bytes()).digest() if path.is_file() else b""
        if base64.urlsafe_b64encode(digest).decode().rstrip("=") != file.hash.value:
            changed.append(str(file))
    if changed:
        raise RuntimeError("\n".join([f"{len(changed)} of {len(files)} files changed", *changed[:20]]))
    return f"{metadata.version(name)}, {len(files)} files unchanged"


def driver() -> str:
    version = run("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader").split()[0]
    if int(version.split(".")[0]) < MIN_DRIVER:
        raise RuntimeError(f"{version}, but CUDA 13 needs {MIN_DRIVER} or newer")
    return version


def gpu_count() -> str:
    count = torch.cuda.device_count()
    if not count or count != wp.get_cuda_device_count():
        raise RuntimeError(f"PyTorch (CUDA {torch.version.cuda}) sees {count}, Warp sees {wp.get_cuda_device_count()}")
    return f"{count}, PyTorch binaries for {' '.join(torch.cuda.get_arch_list())}"


def gpu_binaries(index: int) -> str:
    """PyTorch has a binary for the GPU: the same major compute capability and no newer minor one."""
    major, minor = torch.cuda.get_device_capability(index)
    built = [int(arch[3:]) for arch in torch.cuda.get_arch_list() if arch.startswith("sm_")]
    usable = [arch for arch in built if arch // 10 == major and arch % 10 <= minor]
    if not usable:
        raise RuntimeError(f"compute capability {major}.{minor} has no PyTorch binary")
    return f"{torch.cuda.get_device_name(index)}, compute capability {major}.{minor}, runs sm_{max(usable)}"


def kernels(device: str) -> str:
    """A PyTorch and a Warp kernel give the right numbers. Warp compiles its kernel for this device."""
    values = torch.arange(1024, dtype=torch.float32)
    x = values.to(device)
    if not torch.equal((x * x).cpu(), values * values):
        raise RuntimeError("wrong PyTorch result")
    y = wp.zeros(1024, dtype=wp.float32, device=device)
    wp.launch(square, dim=1024, inputs=[wp.from_torch(x), y], device=device)
    if not torch.equal(wp.to_torch(y).cpu(), values * values):
        raise RuntimeError("wrong Warp result")
    return "PyTorch and Warp"


def disk() -> str:
    """Free space where train/launch.sh writes the runs."""
    directory = Path(os.environ.get("KESTREL_RUNS", REPOSITORY))
    free = shutil.disk_usage(directory).free / 1e9
    if free < MIN_FREE_GB:
        raise RuntimeError(f"{free:.0f} GB in {directory}, need {MIN_FREE_GB} GB")
    return f"{free:.0f} GB in {directory}"


def data() -> str:
    directory = Path(os.environ.get("KESTREL_DATA") or REPOSITORY / "data")  # as core/data_root.py
    if not directory.is_dir() or not any(directory.iterdir()):
        raise RuntimeError(f"no data in {directory}; set KESTREL_DATA and see train/fetch_data.py")
    return str(directory)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-gpu", action="store_true", help="skip the GPU checks and run the kernels on the CPU")
    args = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    print(f"{socket.gethostname()}, {platform.machine()}, Python {platform.python_version()}")
    if site.ENABLE_USER_SITE:
        print(f"warn  packages in {site.getusersitepackages()} are visible; set PYTHONNOUSERSITE=1")

    checks = [("repository", lambda: run("git", "describe", "--always", "--dirty", cwd=REPOSITORY).strip()),
              ("packages", packages), ("Newton commit", newton_commit), ("Isaac Lab commit", isaaclab_commit)]
    checks += [(name, lambda name=name: unmodified(name)) for name in UNMODIFIED]
    if args.no_gpu:
        checks.append(("kernels on the CPU", lambda: kernels("cpu")))
    else:
        checks += [("driver", driver), ("GPUs", gpu_count)]
        for i in range(torch.cuda.device_count()):
            checks += [(f"cuda:{i}", lambda i=i: gpu_binaries(i)), (f"cuda:{i} kernels", lambda i=i: kernels(f"cuda:{i}"))]
    checks += [("free disk", disk), ("data", data)]

    failed = 0
    for name, check in checks:
        try:
            print(f"ok    {name}: {check()}")
        except Exception as error:  # noqa: BLE001 - every check reports, whatever goes wrong in it
            failed += 1
            print(f"FAIL  {name}: {error}".replace("\n", "\n      "))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

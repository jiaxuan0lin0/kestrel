# syntax=docker/dockerfile:1
# The training environment for x86_64 and aarch64, without Isaac Sim. Build it from the repository root, with the Isaac Lab
# submodule checked out:
#
#     docker build -f docker/Dockerfile -t kestrel:cu130 .
#
# The image has the code and the packages of uv.lock. The data and the logs are mounted (docker/README.md).
FROM ubuntu:24.04

COPY --from=ghcr.io/astral-sh/uv:0.12.18 /uv /usr/local/bin/uv

# A compiler for the few packages without a wheel, OpenGL / EGL for the viewer and videos, RDMA for NCCL over InfiniBand.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential ca-certificates git \
        libegl1 libgl1 libgomp1 libopengl0 libsm6 libtbb12 libx11-6 libxext6 libxt6t64 numactl \
        ibverbs-providers libibverbs1 librdmacm1t64 \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory '*'

# Outside /root, so that the image also works for another user (Apptainer).
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    KESTREL_PYTHON=/opt/venv/bin/python \
    PYTHONNOUSERSITE=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility,video

WORKDIR /opt/kestrel

# The packages first: this layer is reused until pyproject.toml, uv.lock, native/ or Isaac Lab changes.
COPY pyproject.toml uv.lock ./
COPY native native
COPY third_party/IsaacLab third_party/IsaacLab
# Rust compiles native/ and does not stay in the image; the version is the one of native/rust-toolchain.toml.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,from=rust:1.100.1-slim,source=/usr/local,target=/rust,rw \
    PATH=/rust/cargo/bin:$PATH RUSTUP_HOME=/rust/rustup CARGO_HOME=/rust/cargo \
    uv sync --frozen --extra cu130 --no-install-project

COPY . .
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --extra cu130 \
    && mkdir -p logs runs /data

ENV PATH=/opt/venv/bin:$PATH
CMD ["python", "train/check_environment.py"]

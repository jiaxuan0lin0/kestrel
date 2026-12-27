# Container

For clusters and machines where you cannot install packages. **Nobody has built this image yet**; expect to fix something.
From the repository root, with the Isaac Lab submodule checked out:

```bash
docker build -f docker/Dockerfile -t kestrel:cu130 .
docker run --rm --gpus all --ipc=host -e KESTREL_DATA=/data \
  -v "$KESTREL_DATA":/data -v "$PWD/runs":/opt/kestrel/runs kestrel:cu130
```

The image has the code and the packages of `uv.lock`; the data and the runs are mounted. Without a command, the container runs
`train/check_environment.py`. Append a command of [train/README.md](../train/README.md) to train. Build on a machine with the
architecture of the target machine.

## Apptainer

Many clusters run Apptainer instead of Docker. Convert the image and run it like this:

```bash
docker save -o kestrel.tar kestrel:cu130
apptainer build kestrel.sif docker-archive:kestrel.tar
apptainer exec --nv --writable-tmpfs --pwd /opt/kestrel --env KESTREL_DATA=/data \
  --bind "$KESTREL_DATA":/data,"$PWD/runs":/opt/kestrel/runs \
  kestrel.sif python train/check_environment.py
```

Create `runs/` before you run it. The code runs from the image, not from your clone, so build the image again after a change.

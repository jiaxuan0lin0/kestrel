# Make the training data yourself

For people who want to train on their own target grasps on our objects, or who changed the hand, the arm or the physics. To train
on our data you need none of this: [download it](README.md#2-data).

```bash
export KESTREL_DATA=<new directory>          # not the directory of the downloaded training data
train/setup.sh --source --dexonomy --repo <data repository>
train/prepare.sh --name my_set --grasps <folder>    # all steps, on all GPUs; finished steps are skipped
train/launch.sh --name first --updates 200000 -- --target-set my_set_restmodes
```

`train/prepare.sh --name my_set --list` shows what is done. `--from`, `--to` and `--only` choose steps, `--dry-run` prints the
commands. To repeat a step, delete its result and the results of the later steps.

**Under Slurm, one job does all of this and trains**: [`slurm.sh --make-data my_set`](README.md#3-train). Every long step then
runs on all GPUs or CPUs of all nodes of the job; the nodes may have different numbers of GPUs, but all must see
`$KESTREL_DATA`. The parts of a step are shared through files in that folder ([`workers.py`](../scripts/kestrel/workers.py),
[`claims.py`](../scripts/kestrel/claims.py)), so a job that was stopped continues where it was.

| Step | Makes | In `$KESTREL_DATA` | Usual time for our data | Details |
| --- | --- | --- | --- | --- |
| 1 | Robot model | in git | - | [assets](../assets/README.md#build-the-robot-again) |
| 2 | Object models with prop masses, at every size, and their distance grids | `objects/` | 20 min on 12 CPUs | [objects and target sets](../scripts/kestrel/targets/basic/README.md) |
| 3 | Shape codes in 1,024 frames per object, for all sizes | `shape/shape_orientations.pt` | 8 min, 1 GPU | [shape encoder](shape_encoder/README.md) |
| 4 | Target grasps that hold in this simulation | `prepare/my_set/grasps/` | 25 s per grasp and CPU, all GPUs | [target grasps](../scripts/kestrel/grasps/README.md) |
| 5 | Resting poses of the objects | `objects/rest_poses.npz` | 2 min per 250 objects and GPU | [physics tables](../scripts/kestrel/newton_producers/README.md) |
| 6 | Target sets: grasps, and grasps on every resting pose | `target_sets/` | 1 min | [objects and target sets](../scripts/kestrel/targets/basic/README.md) |
| 7 | Settled poses on the table | `tables/<digest>/` | 3 min per 250 objects and GPU | [physics tables](../scripts/kestrel/newton_producers/README.md) |
| 8 | Reference contacts | `tables/<digest>/` | 2 min | [physics tables](../scripts/kestrel/newton_producers/README.md) |
| 9 | Arm starts and grasp heights | `tables/<digest>/` | about 120 GPU hours on RTX 5090, by far the longest | [arm starts](../scripts/kestrel/task/regen/README.md) |
| 10 | Way table: detours of single fingertips | `tables/<digest>/` | 1 h on 56 CPU cores, divided over the nodes | [way tables](../scripts/kestrel/task/way/README.md) |
| 11 | Detour labels: paths of the whole hand | `prepare/my_set/detour/` | 1 min per object and GPU | [detour field](detour/README.md) |
| 12 | Detour field | `tables/<digest>/` | 1 h, 1 GPU | [detour field](detour/README.md) |
| 13 | Ladder rows of the near starts | `tables/<digest>/` | minutes, all GPUs | [physics tables](../scripts/kestrel/newton_producers/README.md) |
| 14 | Check of all files | - | 1 min | [objects and target sets](../scripts/kestrel/targets/basic/README.md) |

## Sizes of the objects

Every object has a base size (`assets/objects/basic/base_sizes.json` lists the changed ones) and is made at 0.8, 0.9, 1, 1.1
and 1.2 times that size: the model with its mass, which grows with the third power, and its distance grid. `--sizes` chooses
other multiples; give it in the first call, because steps 2 and 4 read it.

Our source grasps are already fitted to the five sizes. Grasps of your own at the base sizes are carried over to every size, and
step 4 fits them, so its time grows with the number of sizes. The shape encoder is not trained again: it reads an object at unit
size, and the policy reads the size as a number. Everything from step 5 on is made for each size, because the hand does not grow
with the object.

## What you need first

`train/setup.sh --source --dexonomy` installs and downloads all of it, except `g++` (step 11):

- The environment of [train/README.md](README.md#1-install), with one more package for step 11:
  `uv sync --extra cu130 --extra detour`.
- Dexonomy for step 4, the submodule `third_party/Dexonomy` with its own environment. Only grasps of your own need it: ours are
  already fitted and tested, and step 4 takes them as they are. To use another environment, set `DEXONOMY_PYTHON` to its Python.
- The source data, 103 MB (`source_manifest.txt`). `--prepared` instead of `--source` also downloads the finished steps of our set
  `tabletop`; `train/prepare.sh --name tabletop` then makes the rest:

| In `$KESTREL_DATA` | Contents | Used by step |
| --- | --- | --- |
| `datasets/object_library/` | Original object models: USD, meshes, convex pieces, resting poses | 2, 5 |
| `datasets/object_surface_points/` | Surface points of these objects | 2 |
| `datasets/source_grasps/` | Our target grasps at the five sizes for step 4, or your own with `--grasps DIR`; first guesses for step 5 | 4, 5 |
| `shape/frozen_shape_encoder_v3.pt` | The trained shape encoder; [`shape_encoder/run.sh`](shape_encoder/README.md) trains one | 3 |

## What works and what does not

- **Other grasps on our objects** work without a change of the code. They may cover only some of the objects.
- **Other objects** do not. Steps 2 and 6 check the object library against our mesh repairs and prop masses, and the step from
  a bare mesh to the first USD is not in this repository.
- **Disk**: steps 11 and 12 need about 600 GB in `$KESTREL_DATA/prepare` for all 1,000 objects: 320 GB of detour labels and a
  packed copy of 260 GB. Both can be deleted after step 12.
- **All steps ran in one job on four objects with two grasps each**, and a short training on the result. Not yet on all
  objects. Each step was also compared with our published files where that was possible; the pages say how.
- **The published tables cannot be made again exactly.** Their grasps come from several search rounds with older programs, and
  most of their arm starts were taken over from an earlier version of the set.

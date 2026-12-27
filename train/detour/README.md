# Detour field (steps 11 and 12)

For people who made new target grasps. The field tells the training how far each finger node still has to travel to the target
grasp if the whole hand moves around the object. It is a small network, trained on collision-free paths.

```bash
train/prepare.sh --name my_set --from 11 --to 12
```

Step 11 plans the paths (the labels), step 12 trains the field and writes `tables/<digest>/hand_rope_field/`.

## Step 11: labels

For every object the program samples hands around each target grasp, plans a path to the grasp for each of them, and replays it
with the exact convex hulls of the simulator. It tries simple paths first and more expensive ones for the rest. Every path that
is stored has passed the replay.

- One GPU needs about one minute per object, 6 GB of memory and 8 to 10 CPU cores. The labels of our set take about 35 GB.
- Finished objects are skipped. Several machines that share the folder may work at the same time:
  `train/detour/run.sh --labels-only` with the arguments that `prepare.sh --dry-run` prints.
- The replay is C++ and is compiled at the first use. It needs `g++` and the extra `detour`.

## Step 12: field

One GPU, about 6 minutes. All paths are packed into one file, about 0.26 GB per object, that stays on the disk; the training is
fast if the folder is on a local disk and the file fits into the free main memory. `train_field.py` first trains the layer for
the object's geometry, then the paths, then the final value. Files of finished parts are kept, so a rerun continues.

## Files

| File | Part |
| --- | --- |
| `run.sh` | Both steps on one machine |
| `starts.py`, `planner.py`, `paths.py`, `world.py` | Sampling and planning on the GPU; `kernels.cu` has its CUDA kernels |
| `hull_check.py`, `hull_check.cpp` | Replay with the exact hulls |
| `hand.json`, `hand_model.py`, `hull_balls.py` | The hand: joints, finger nodes, and balls that cover its hulls |
| `label_routes.py`, `train_field.py` | The programs of steps 11 and 12 |

## Compared with the published field

The published field was trained by older programs. The paths are planned by the same rules, but the network starts from other
random weights, so a new field is not equal number by number. For a few rows of the published labels an extra repair was
spliced in by hand; here a second linking round does this for every object. Both comparisons on a GPU are still open.

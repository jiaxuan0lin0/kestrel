# Target grasps (step 4)

For people who want new target grasps, or who changed the hand or the contact settings. A target grasp must hold its object in
the physics of the training; this step searches for such grasps and tests them.

```bash
export DEXONOMY_PYTHON=<python of the Dexonomy environment>
train/prepare.sh --name my_set --only 4 --grasps <folder with shard_000.npz and meta.json>
```

The result is `prepare/my_set/grasps/dataset/`, one grasp for every row of the source folder, in the same order.

[`make_grasps.py`](make_grasps.py) divides the objects over all GPUs of all nodes of a Slurm job. For its objects, each GPU runs:

| Part | Program | Runs on |
| --- | --- | --- |
| Export the objects and the conditions of the training | `export_dexonomy_inputs.py` | its GPU |
| Search many candidates around every source grasp | `dexonomy.realistic.refine` in `third_party/Dexonomy` | its share of the CPUs |
| Test the candidates in Newton and choose | `select_grasps.py` | its GPU |

If some targets have no good candidate, the search runs again for these targets only, with another seed. `--rounds` limits the
number of rounds. A round needs about 25 seconds of one CPU for each of its targets. The refinement itself is described in
Dexonomy's `docs/REFINEMENT.md`.

## What a chosen grasp has passed

1. **Geometry.** Hand and object overlap by at most 0.3 mm, two parts of the hand by at most 1 mm, and two fingers touch the
   object. The last arm link and the adapter stay 3 mm away from it.
2. **Holding.** The object is pulled with its own weight in six directions, one after the other in separate scenes. The hand
   holds it with the feed-forward torques of the grasp.
3. **Choice.** It is not nearly equal to the grasp of another target of the same object.
4. **Second test.** Geometry and holding again in new scenes, and the *pose at rest*: without feed-forward, gravity or pull the
   closed hand must not push the object away. This does not test holding.
5. **Repeats.** The holding test 32 more times, mixed with other grasps. One failure is allowed.

The tests use the mass and the friction without randomisation. They say nothing about reaching the grasp on a table.

## Files

| In `prepare/my_set/` | Contents |
| --- | --- |
| `grasps/dataset/` | The grasps with contacts and feed-forward torques; input of step 6. As `--grasps` of another set it is taken as it is |
| `grasps/report.csv` | One line per target: how many candidates were tested, how far the palm moved, clearances |
| `pieces/<n>/selected/evidence.npz` | Every measurement of the chosen grasps of one piece, the limits, the settings and the seed |
| `pieces/<n>/selected/state.npz` | Results of all tested candidates; a rerun continues from here |
| `pieces/<n>/selected/next_<k>/` | The targets of round k + 1, as a source folder for Dexonomy |

## Check an existing set

```bash
python scripts/kestrel/grasps/select_grasps.py --check <dataset> --assets $KESTREL_DATA/objects --output <folder>
```

It runs the tests on the grasps of a dataset, lists the rows that fail each one, and replaces nothing.

If you change the contact settings of the training, also export the hand's physics for Dexonomy:
`export_dexonomy_inputs.py --training-physics third_party/Dexonomy/assets/hand/h22_hifi/training_physics`.

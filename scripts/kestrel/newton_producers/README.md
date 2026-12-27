# Physics tables (steps 5, 7, 8 and 13)

For people who made new target grasps or changed the physics. These programs run many small scenes in the simulation of the
training and store what the training needs from them. `train/prepare.sh` calls them in the right order:

```bash
train/prepare.sh --name my_set --only 5     # or 7, 8, 13
```

## Step 5: resting poses

Which side can an object rest on? `validate_rest_poses.py` drops every object from many orientations, waits until it stops and
groups the results. It then places the object in each pose again and keeps the poses that stay. `write_rest_table.py` writes
`objects/rest_poses.npz`; the first usable pose is the default one.

The step starts from an earlier table, which lists the objects and the limits. It needs 3,072 constraint rows per scene, more
than the training, and stops if a buffer is too small.

## Step 7: settled poses

A training episode starts with the object already at rest. `../build_settled_bank.py` lets each object settle in each resting
pose and stores 64 poses. The settings are in `scripts/kestrel/settled_pose_parameters.json`. Use 32 scenes per object, as
`prepare.sh` does: another number gives other random poses.

## Step 8: reference contacts

Which finger parts touch the object in a target grasp, and where? `build_grasp_labels.py` takes the contacts that step 4
measured. `scripts/kestrel/targets/build_reference_inputs.py` writes them for the two target sets: the contact table for the
rewards and the contact patches for the observations. This step needs no GPU.

## Step 13: ladder rows of the near starts

A near start may already fulfil most of the task. The training limits how many of its starts do, so it must know the row of the
[ladder](../../../manipulation/tasks/kestrel/task/README.md) on which each near start begins. `near_start_rows.py` has three
parts:

1. `blank` writes an empty table, because the environment needs one to start;
2. `classify` builds the training environment, resets it to every near start once and reads the row;
3. `merge` joins the parts of the GPUs.

It needs the results of all earlier steps. `--envs` of `prepare.sh` sets the environments per GPU.

## Other programs here

| File | Purpose |
| --- | --- |
| `hold_test.py`, `measure_contacts.py` | Tests of a grasp, used by step 4 |
| `near_start_filter.py`, `start_hold_scene.py` | Physics filter of the arm starts, used by step 9 |
| `producer_scene.py` | The scene that all of them share |
| `check_hold_graph.py`, `grip_probe.py`, `measure_grasp_squeeze.py` | Single checks and measurements, not part of the steps |

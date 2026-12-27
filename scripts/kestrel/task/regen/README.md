# Arm starts (step 9)

For people who made a new target set or changed the arm, the table or the safety limits. This step finds, for every target, arm
poses from which an episode can start: near the grasp, or above the object.

```bash
train/prepare.sh --name my_set --only 9
```

It writes `arm_start_columns.npz` and `arm_grasp_height_columns.npz` to `tables/<digest>/`. The work and the logs are in
`prepare/my_set/arm_starts/`; `status.log` has one line per stage. A rerun continues after the last finished stage,
and inside the long ones.

| Stage | What it does | Runs on |
| --- | --- | --- |
| gen, assemble | Inverse kinematics for a grid of object positions and rotations, collision checks | All GPUs of all nodes, then the CPU |
| posture | Drops arm postures that the joint limits make useless | All GPUs of all nodes |
| pairs, heights | Lists the starts to test; heights of the grasps | CPU |
| physics | Holds every near start in simulation, with rising feed-forward, and drops those that slip or press too hard | All GPUs of all nodes, 95 % of the time |
| siblings | Looks for replacements where all near starts of a target were dropped | All GPUs of all nodes |
| fold, report | Writes the final tables and a summary | CPU |

## Run it by hand

```bash
RUN=<work folder> SET=<target set> scripts/kestrel/task/regen/regen.sh
```

It uses the GPUs that the shell sees (`CUDA_VISIBLE_DEVICES`), or all nodes of the Slurm job in which it runs. The other settings
are at the top of the script.

## Update an existing table

If only some grasps changed, `BASE_TABLE` and `BASE_HEIGHTS` name the old tables. The run then computes the changed targets and
takes the others from the old tables. The results are in `RUN/tables/merged/`.

**The published table was made this way**: most of its targets were taken over from an earlier version of the set. A full new run
was never compared with it, so a small difference in the taken-over part would not have been noticed.

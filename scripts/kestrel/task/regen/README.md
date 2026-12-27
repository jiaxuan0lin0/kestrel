# Arm starts (step 9)

For people who made a new target set or changed the arm, the table or the safety limits. This step finds, for every target, arm
poses from which an episode can start: near the grasp, or above the object.

```bash
train/prepare.sh --name my_set --only 9
```

It writes `arm_start_columns.npz` and `arm_grasp_height_columns.npz` to `tables/<digest>/`. The work and the logs are in
`prepare/my_set/arm_starts/`; `status.log` has one line per stage. A rerun continues after the last finished stage. The step
needs `jq`.

| Stage | What it does | Runs on |
| --- | --- | --- |
| gen, assemble | Inverse kinematics for a grid of object positions and rotations, collision checks | GPUs and CPU |
| posture | Drops arm postures that the joint limits make useless | GPUs |
| pairs, heights | Lists the starts to test; heights of the grasps | CPU |
| physics | Holds every near start in simulation, with rising feed-forward, and drops those that slip or press too hard | GPUs |
| siblings | Looks for replacements where all near starts of a group were dropped | GPUs |
| fold, report | Writes the final tables and a summary | CPU |

## Run it by hand

```bash
RUN=<work folder> SET=<target set> PY=.venv/bin/python bash scripts/kestrel/task/regen/regen.sh local 0,1,2,3 12
```

The arguments are the place, the GPUs and the CPU cores per GPU. `local` starts plain processes on this machine. A Slurm job
number instead of `local` starts the same stages with the same arguments as steps of that job.

## Update an existing table

If only some grasps changed, `BASE_TABLE` and `BASE_HEIGHTS` name the old tables. The run then computes the changed targets and
takes the others from the old tables. The results are in `RUN/tables/merged/`.

**The published table was made this way**: most of its targets were taken over from an earlier version of the set. A full new run
was never compared with it, so a small difference in the taken-over part would not have been noticed.

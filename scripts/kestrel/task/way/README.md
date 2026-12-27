# Way table (step 10)

For people who made new target grasps or changed the fingertip balls. For every grasp and every fingertip (a ball on the last
finger link), the way table stores how much longer the way around the object is than the straight line to the target. The check
whether the fingertips are at their places reads it, and the critic.

```bash
train/prepare.sh --name my_set --only 10
```

It writes `hand_tip_way_table.npz` to `tables/<digest>/`. It runs on the CPU, on all cores of all
nodes of a Slurm job. Every object's part is stored on its own, so a run that stopped goes on.

| Command of `way_tables.py` | Purpose |
| --- | --- |
| `build` | The table of a grasp set, or of some grasps with `--grasps` |
| `plan`, `merge` | Take unchanged grasps from an older table and add newly built ones |
| `check` | Read the table as the training does |
| `bind` | Write the header file that ties the table to the training's target set |

The nodes are in `assets/robots/h22_wave/hand_nodes/`. The solver on a 3 mm grid is written in Rust
(`native/src/way.rs`); every second cell is stored. The result does not depend on the number of cores.

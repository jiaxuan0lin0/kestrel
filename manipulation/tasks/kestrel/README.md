# The Kestrel package

For everyone who changes the code or adds a target set. This page shows where things are; the rewards, observations and starts
are in the [recipe](task/README.md). To see what a target set holds:

```bash
python scripts/kestrel/target_set.py inspect <target_set>
```

## The repository

```text
assets/                  robot, hand, table and scene assets
docker/                  container recipe, not built yet
docs/                    installation, data, settings, and notes on single topics
manipulation/
  controllers/           FR3 and H22 command controllers, FR3 kinematics
  physics/newton/        solver settings, contact materials, per-contact friction
  robots/                robot configurations, joint limits and gains
  tasks/kestrel/        this package
motion_planning/         a separate package: finger motions to target poses
scripts/kestrel/        target_set.py and the tools that build the tables of a target set
tests/                   unit tests; most of them run on the CPU
train/                   check a machine, fetch the data, start and compare a training
```

The branch `physx` holds the last PhysX version. The tag `archive/main-before-kestrel-20261223` holds the earlier training
stages and task packages.

## This package

```text
registry.py       registers the Gym task
core/             what does not depend on the recipe
  env.py          the environment class
  env_cfg.py      shared environment configuration; binds the target set to the scene
  constants.py    physics and policy rate, discount, force limits
  scene/          robot, table and object assets; friction, mass, gain and stiffness draws
  newton/         solver configuration, contact streams, solver health
  control/        arm and hand actions
  sensing/        contact sensing, delays and noise, hand kinematics
  mdp/            resets, start tables, observations and rewards shared by the recipe
  task_state/     per-environment task state, updated at every physics step
  targets/        target sets, derived tables, the grasp sampler
  rl/             PPO, networks, split head, runner, logging, playback
  checkpoint/     checkpoint format and contract
  kernels/        Warp helpers
task/             the recipe
  course/         the ladder, the lift rows, their tolerances
  guidance/       progress measures between the rows: path length, contact memory, target grasp
  state/          the task state and its per-step kernels
  safety/         forces, table contact, out of bounds
  mdp/            rewards, observations, resets and terminations
  pool/           the continuation pool
  tools/          environments for offline checks
  env_cfg.py, runner_cfg.py, runner.py, contract.py
shape/            shape codes, hand keypoints, object surface tokens
data/target_sets/ the default target set and the grasps it comes from
```

`core/` provides mechanisms. `task/` decides what is rewarded, when an episode ends and which values are used. Change a
number of the recipe in `task/`; change `core/` only for a new mechanism.

## Target sets

A target set is a directory `<name>-<digest>`. It lists objects and target grasps, and every run trains on one of them.
`--target-set` takes its directory or its name. A name is searched first in `data/target_sets/` here, then in `target_sets/`
of the data directory.

| File | Content |
| --- | --- |
| `target_set.json` | Joint names, objects (USD, geometry, mass, scale), filters, digest |
| `targets.npz` | One row per target: object, palm pose in the object frame, 22 joint angles, resting pose |
| `asset_locations.json` | Directories of the object assets: `v3_mass` the objects, `derived` their geometry. Relative paths start at the target set, `$KESTREL_DATA/` stands for the data directory |
| `derived/` | Optional: the tables of this target set. Without it they are in `tables/<digest>/` of the data directory |

The digest covers the content of the first two files, so it does not change when the assets move. Loading fails if the
content and the digest differ.

`scripts/kestrel/target_set.py` works on target sets:

| Command | Does |
| --- | --- |
| `inspect <set>` | Prints the content; `--verify-assets` also checks every asset file |
| `subset <set> --targets <ids> --name <name> --output-root <dir>` | Writes a smaller set |
| `build ...` | Builds a set from a grasp dataset |
| `import-manifest ...` | Converts an older target list |
| `derive ...` | Builds or converts one derived table |

To train on a few targets, pass `--targets` to `train.py`. A set written by `subset` has a new digest and needs its own
derived tables. `targets/build_example_set.py` cuts a small set out of the default one together with all its tables; the set
`example` was made with it.

## Derived tables

Training reads tables that are computed once per target set. A `<file>.header.json` next to a table names its kind and the
digest of its target set. A table of another target set is refused.

| Table | Used for | Built by |
| --- | --- | --- |
| `settled_poses.npz` | Resting poses of the objects | `target_set.py derive` with `build_settled_bank.py` |
| `reference_contacts.json`, `reference_contact_patches.npz` | Which fingers touch the object in the target grasp | `targets/build_reference_inputs.py` |
| `arm_start_columns.npz` | Near and hover starts | `task/regen/regen.sh` |
| `arm_grasp_height_columns.npz` | Arm height of each grasp | `task/regen/regen.sh` |
| `hand_tip_way_table.npz` | Detour lengths of the fingertips around the object | `task/way/way_tables.py` |
| `hand_rope_field/` | Learned path length of the whole hand to the target grasp | `train/detour/` |
| `near_start_rows.npz` | Limits near starts that are almost finished | `newton_producers/near_start_rows.py` |

Paths without `train/` are in `scripts/kestrel/`. `train/prepare.sh` runs all of them in order:
[Make the training data yourself](../../../train/PREPARE.md).

The objects have three more tables. Surface tokens (`point_token_table.npz`) and signed distance fields (`object_sdf_1p5mm.npz`)
are in the object directory that `asset_locations.json` names, shape codes (`shape_orientations.pt`) and their encoder in the folder `shape/` beside it.

### Paths for a new target set

For a set on the published objects, the code finds all tables by itself. `target_set.json` marks such a set with
`train200_asset_version` in its filters; `targets/build_basic_targets.py` and `target_set.py subset` write the mark. For a set on
other objects, pass the paths:

| Option | File |
| --- | --- |
| `env.actions.task_state.hand_tip_way_table_path` | `hand_tip_way_table.npz` |
| `env.actions.task_state.hand_rope_field_path` | `hand_rope_field/` |
| `env.actions.task_state.hand_rope_sdf_path` | `object_sdf_1p5mm.npz` |
| `env.events.reset_scene.params.near_start_row_table_path` | `near_start_rows.npz` |
| `env.point_token_table_path` | `point_token_table.npz` |
| `env.shape_table_path` | `shape_orientations.pt`, with `frozen_shape_encoder_v3.pt` beside it |

The settled poses, the arm start table, the grasp heights and the reference contacts are always found by the kind in their
header.

[docs/DATA.md](../../../docs/DATA.md) shows where every file goes.

## Checkpoints

A checkpoint has a model file `model_<update>.pt` and one file per rank in `rank_shards/`.

| Part | Content |
| --- | --- |
| Model file | Networks, optimiser, normalisation statistics, exploration blocks, contract, history of the run |
| Rank files | The rank's target sampler (one for all ranks in the model file with [`object_placement=replicated`](../../../docs/object_placement.md)), continuation pool and random generators |

The contract records the training setup: targets, objects, robot, actions, observations, reward rules, starts, network and
PPO settings. A run that resumes compares its own contract with the saved one and stops at the first load if they differ. The
error lists each difference. `--amend` accepts named exceptions; see
[docs/TRAINING.md](../../../docs/TRAINING.md#checkpoint-contract).

The format has one version number (`CHECKPOINT_SCHEMA_VERSION` in `core/checkpoint/schema.py`). Checkpoints of another
version are refused. Raise it with every change that makes old checkpoints invalid, and describe the change next to it.

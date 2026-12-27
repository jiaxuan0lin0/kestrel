# H22 Finger Motion Planning

## Default grasp dataset

The default source for new motion-planning work is
`datasets/h22_grasp_rows`, downloaded from the private Hugging Face
dataset `OWNER/h22_grasp_rows` at revision
`79e024ddd82f8a5f18e2d3f33f1e44b08ebd9065`. Download it with:

```bash
python3 scripts/setup/download_grasp_rows_dataset.py
```

The download is 3.82 GB and is ignored by Git. The dataset has 65 shards and
6,365,987 grasp rows. For a row, `hand_qpos_pregrasp_rad` is the nominally
non-contact hand state; `hand_qpos_grasp_rad` is the measured state after
squeeze and is the default hand target. Both use the same object-relative palm
pose. `motion_planning.load_grasp_rows(shard_id, row_index)` reads a row
and checks the joint order against the project's H22 hand. Shard 64 holds
the four DexCube targets.

The existing worklist pipeline below still uses its four explicit target-pose
JSON files and validated reset pools. New dataset poses require matching
object assets and fresh reset validation before using them for training.

This package has two motion-preparation workflows:

1. construct one home-to-target trajectory for every listed target-pose ID;
2. extract exact source frames from every listed trajectory ID.

They do not launch Isaac Sim. They own only the 22-DoF hand
shape: they do not plan the palm, wrist, or floating base, and they do not run
collision, contact, or grasp-feasibility checks. Section 3 describes the
reset pools that were made from them earlier.

## Managed files

```text
motion_planning/
├── plan/                       # trajectory generation
├── sample/                     # 22-joint frame selection
├── validate/                   # format of the validated reset pools
├── target_poses/
│   ├── example.json
│   ├── 1.json
│   ├── 2.json
│   └── ...
└── worklists/
    ├── trajectory_planning.json
    ├── trajectory_sampling.json
    └── trajectory_validation.json

outputs/motion_planning/
├── trajectories/
│   ├── 1.npz
│   ├── 2.npz
│   └── ...
├── sampled_frames/
│   ├── 1.npz
│   ├── 2.npz
│   └── ...
└── validated_reset_pools/
    ├── 1.json
    └── ...
```

`example.json` documents the target-pose format. Actual inputs must use a
positive integer filename such as `1.json`, `2.json`, and `3.json`. The same
numeric ID follows that target through its generated trajectory, sampled-frame,
and default validated-pool output names.

## 1. Construct trajectories

Copy the example to the next numeric ID and edit its joint values:

```bash
cp motion_planning/target_poses/example.json \
  motion_planning/target_poses/2.json
```

Each target must provide all 22 joint angles in radians. A named mapping is
recommended because it is reordered to the canonical `H22_JOINT_NAMES`
order automatically:

```json
{
  "description": "My second grasp target.",
  "units": "radians",
  "hand_qpos_rad": {
    "right_thumb_CMC_FE": 1.204,
    "right_thumb_CMC_AA": -0.31415
  }
}
```

The abbreviated mapping above is documentation only; a real file must contain
all 22 names shown in `target_poses/example.json`. Root-pose fields are neither
needed nor used.

List every ID that should be planned in
`worklists/trajectory_planning.json`:

```json
{
  "schema": "h22_trajectory_planning_worklist",
  "target_pose_ids": [1, 2, 3],
  "duration_s": 3.0,
  "sample_dt_s": 0.004166666666666667
}
```

Then run one command from the repository root:

```bash
python3 motion_planning/plan/plan_h22_fingers.py
```

The command reads the worklist, validates every target before writing the
batch, and creates `outputs/motion_planning/trajectories/<ID>.npz` for each ID.
An existing output with the same ID is replaced. `duration_s` is a minimum:
per-joint velocity, acceleration, and jerk limits may extend it.

Every trajectory archive contains exactly:

| Field | Shape | Meaning |
| --- | --- | --- |
| `q_rad` | `(T, 22)` | Uniformly sampled joint positions in radians |
| `dt_s` | scalar | Time between adjacent source frames |

The first frame is the canonical all-zero home state; the final frame is the
exact requested target. Targets are not clipped to USD joint limits.

## 2. Extract frames

Frame extraction has its own independent worklist,
`worklists/trajectory_sampling.json`:

```json
{
  "schema": "h22_trajectory_sampling_worklist",
  "trajectory_ids": [1, 3],
  "sample_count": 16,
  "progress_range": [0.0, 1.0],
  "include_progress_bounds": false
}
```

Run:

```bash
python3 motion_planning/sample/sample_h22_trajectory_frames.py
```

For each ID, the command reads
`outputs/motion_planning/trajectories/<ID>.npz` and writes
`outputs/motion_planning/sampled_frames/<ID>.npz`.

Frames are distributed by cumulative RMS distance in 22-D joint space rather
than by source frame number. They are always exact frames from the source
trajectory; the workflow does not interpolate new poses. Set
`include_progress_bounds` to `true` to explicitly include the first and final
source frames. `progress_range` can restrict selection to a normalized portion
of the path.

Each sampled-frame archive contains:

| Field | Shape | Meaning |
| --- | --- | --- |
| `q_rad` | `(K, 22)` | Selected exact source-frame poses |
| `source_indices` | `(K,)` | Indices in the original trajectory |
| `path_progress` | `(K,)` | Normalized joint-space arc progress |
| `time_s` | `(K,)` | Original source timestamps |
| `source_dt_s` | scalar | Original trajectory timestep |

The selected timestamps are generally non-uniform, so a sampled-frame archive
must not be treated as a `FingerTrajectory` with a uniform timestep.

## 3. Validated reset pools

Sampled-frame archives are kinematic data products; they are not automatically
safe training reset states. The files in
`outputs/motion_planning/validated_reset_pools/` hold the states that passed a
contact and drift check in PhysX. The program that made them needed Isaac Sim
and a task package that was removed, so it is gone too; the worklist
`worklists/trajectory_validation.json` and the pool format
(`validate/reset_pool.py`, `validate/reset_pool_builder.py`) remain.

## Tests

```bash
python3 -m pytest -q tests/motion_planning
```

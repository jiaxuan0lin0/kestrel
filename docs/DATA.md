# Data

For everyone who trains or plays a policy, or wants to know what a file is for. Two commands fetch the data and check it:

```bash
export KESTREL_DATA=<directory>       # without it: data/ in the repository
train/setup.sh --prepared --repo GayunLam/archive-0417
train/prepare.sh --name tabletop       # makes the tables that are not finished
```

The data are a public [dataset on Hugging Face](https://huggingface.co/datasets/GayunLam/archive-0417).

## What is in git and what is not

In git are the code, the robot, the hand (USD, URDF and meshes), the table, and the definition of the default target set: its
objects, target grasps and digest. Not in git, and fetched by the script:

| Files | Used for |
| --- | --- |
| Object USD files, with mass and collision pieces | Simulation |
| Object geometry files | Reset, surface points, clearance |
| Surface points and shape codes of the objects, and the frozen shape encoder | Policy and critic input |
| Signed distance fields of the objects | Finger progress reward |
| Tables of the target set | Start poses, contacts, detour lengths, see below |
| Whole-hand path field | Finger progress reward |

The shape codes are computed in advance. The encoder's local features are computed once at the start of a run, 64 MB per shape;
after that the policy only looks them up.

## Where the files go

`train/data_manifest.txt` lists every file with its checksum. The script keeps this layout:

```text
$KESTREL_DATA/
  objects/
    usd/s<scale>/<object>.usd            simulation assets, one file per object and scale
    point_token_table.npz                surface points
    object_sdf_1p5mm.npz                 signed distance fields
  shape/
    shape_orientations.pt                shape codes in 1,024 frames per object
    frozen_shape_encoder_v3.pt           the encoder that made them
  object_geometry/
    geometry/<digest>/payload.npz        object geometry
  tables/<digest>/                       tables of one target set; the first 12 digits of its digest
    settled_poses.npz                    resting poses of the objects
    arm_start_columns.npz                near and hover starts of the arm
    arm_grasp_height_columns.npz         arm height of each grasp
    reference_contacts.json              fingers that touch the object in each target grasp
    reference_contact_patches.npz        the same contacts as surface patches
    hand_tip_way_table.npz               detour lengths of the fingertips around the object
    <file>.header.json                   one for each file above; required
    hand_rope_field/                     whole-hand path field: field.ts, lookup.pt, checks.json
    near_start_rows.npz                  ladder row of each near start
  target_sets/<name>-<digest>/           more target sets, found by name (optional)
```

`example` is such a target set in `target_sets/`. It keeps its objects, geometry and tables in its own directory, so it needs
nothing else; `train/example_manifest.txt` lists its files.

`core/data_root.py` in `manipulation/tasks/kestrel/` is the code behind this layout. The
[package README](../manipulation/tasks/kestrel/README.md#target-sets) describes the files of a target set.

## Check the data

```bash
python train/fetch_data.py --prepared          # every downloaded file against its checksum
python train/train.py --list-targets           # the targets of the default set
```

A file that differs from the manifest is reported, never overwritten. Remove it and fetch again.

## Messages when a file is missing

Training checks its inputs before the simulator starts. If something is missing, it stops with
`train.py: error: Missing data: inputs of <target set>`, the list of the missing files, the data directory it looked in, and
what to do. An unknown name of a target set gives `Missing data: no target set named ...` with the places it searched.

`python train/train.py --target-set <name> --check-data` does only this check and needs no GPU. It covers every target set on
the published objects. For a set on other objects, see
[Paths for a new target set](../manipulation/tasks/kestrel/README.md#paths-for-a-new-target-set).

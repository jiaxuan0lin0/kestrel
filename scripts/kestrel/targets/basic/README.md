# Objects and target sets (steps 2, 6 and 14)

For people who made new target grasps on our objects, or who rebuild the object models. The object library is one folder with
the simulation model, the geometry and the distance grid of every object. A target set joins this library with a list of target
grasps.

```bash
train/prepare.sh --name my_set --only 2      # object models and distance grids
train/prepare.sh --name my_set --only 6      # target sets, after steps 4 and 5
train/prepare.sh --name my_set --only 14     # check of all files, after all other steps
```

## Step 2: object models

It starts from the object USDs and point tokens in `$KESTREL_DATA/datasets/`. The step from a bare mesh to such a USD is not in
this repository.

| Program | What it does |
| --- | --- |
| `build_assets.py` | Repairs meshes and collision pieces where they differed too much, and updates the surface points. The repairs are in `assets/objects/basic/` |
| `set_prop_masses.py` | Gives every object the mass of the real or printed prop, and scales its inertia. [How the masses were chosen](../basic_mass/README.md) |
| `build_sdf.py` | Signed distance grids of 1.5 mm. The sign comes from the winding number, so open meshes work too |
| `../../task/build_object_sdf.py` | Packs the grids into the one file that the training reads |

`assets/objects/basic/base_sizes.json` lists the objects whose base size differs from the source, with the mass at that
size and the reason: a real tennis ball, objects that the hand cannot hold at 1.2 times their size, and tight holes. The other
sizes multiply the base size, and the mass grows with its cube.

The result is `$KESTREL_DATA/objects/`. A rebuild gave the same grids and the same models as the published library, byte for
byte.

## Step 6: target sets

`../build_basic_targets.py` writes two target sets into `$KESTREL_DATA/target_sets/`:

- `my_set`: one row per target grasp. The contacts, way tables and detour labels are made for this set.
- `my_set_restmodes`: every grasp once for each resting pose in which it can start. **Training uses this set.**

The ID of a target tells its grasp: `target ID = grasp ID * 32 + resting pose + 1`. In code, use `TargetSet.grasp_ids()`.

The grasps may cover only some of the objects. Both sets carry a mark that they use this object library. Because of it, the
training takes the prop masses and finds all tables in `tables/<digest>/` without further options.

## Step 14: check

`check_inputs.py` compares the grasps, the two target sets, the objects and the inputs of the detour labels with each other.
Then `train.py --check-data` looks for every file that a training needs:

```bash
python train/train.py --target-set my_set_restmodes --check-data
```

## Input of the detour labels

`build_rope_pack.py` collects the target hands, surface points and grids of all objects in one folder. Step 11 runs it.

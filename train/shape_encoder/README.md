# Shape encoder (step 3)

For people who add objects or want other shape features. The policy sees an object as a short code; this encoder computes it
once per object, before the training. To use the published encoder, run only the step:

```bash
train/prepare.sh --name my_set --only 3
```

It reads the frozen encoder from `$KESTREL_DATA/shape/`, encodes every object in 1,024 frames and writes
`shape/shape_orientations.pt` beside it.

## Train a new encoder

**A new encoder is a new feature basis.** Its codes mean something else, so build the table again and train the policy from
scratch. A policy checkpoint of the old encoder cannot use it.

```bash
hf download OWNER/kestrel-object-shapes --repo-type dataset --local-dir object_shapes
train/shape_encoder/run.sh --work <new directory> --sources object_shapes/sources/dexgraspnet.npz \
    --sources object_shapes/sources/objaverse_5k.npz --sources object_shapes/sources/graspxl.npz
```

The script builds the dataset, trains and freezes the encoder, on all GPUs of one machine. Without
`--work`, results go to `$KESTREL_DATA/shape/`, where step 3 looks for them. A finished stage is skipped.

A source pack holds surface points, closed meshes, scales and splits of its objects. For your own objects,
`build_dataset.py export-sources` writes one from the object datasets.

## What the published encoder was trained on

| Part | Objects | Licence |
| --- | --- | --- |
| Our source pack | 4,561 | as the object datasets it comes from |
| Closed meshes of Dexonomy's Objaverse selection and of GraspXL | 23,100 | CC BY-NC 4.0 for both collections; single assets may differ |

Both parts are in the dataset `kestrel-object-shapes`. Its page describes the files, the splits and the licences.

## Frames, surface errors and scales

The frame of a mesh is the choice of whoever made it, so the encoder does not rely on it:

- **Origin:** the centroid of the surface. It is a rule that needs no axes, so every mesh of an object gets nearly the same one.
  The training moves it by up to 5 % of the radius, as a reconstruction without the inner wall of a mug does.
- **Axes:** the training turns every drawn cloud, and its distance queries, by a random rotation about that origin.

On a robot the cloud comes from a mesh reconstructed from RGB-D views, whose surface is slightly off. Most training clouds
therefore get a smooth displacement of the surface (up to 2 % of the radius) and noise per point (0.5 to 3 mm); the distances stay
those of the true shape. `corruption.py` holds the sizes. `--no-surface-errors` trains with 1 mm of noise per point only.

The metrics give the held-out error in turned frames (`val`), in the recorded axes (`val_recorded_frame`) and with all surface
errors (`val_surface_errors`).

A code still belongs to one frame, and the policy sees each object in a random one per episode. `encode_orientations.py` therefore
writes the codes of the policy's objects in many frames, with the rotation of each frame and each object's centroid and radius:

```bash
python train/shape_encoder/encode_orientations.py --frozen frozen_shape_encoder_v3.pt \
    --clouds surface_clouds.npz --output shape_orientations.pt --orientations 1024
```

Frame 0 has the recorded axes. The clouds are scaled to unit radius, so a larger object has the same code and another radius input,
the only size the policy reads. `scale_factor_max` (1.3) says how much larger than its library scales the policy uses an object;
it enters the noise and the statistics of the radius.

## Settings

40,000 steps, 64 shapes per step, seed 42. The code keeps the latent directions with a signal-to-noise ratio of at least 10, or the
`--columns` leading ones; the policy takes its input width from the table. The `.json` beside the frozen encoder gives the held-out
error by the number of columns. The batches do not depend on the number of GPUs.

`pointnet2_ops` is optional. Without it, furthest point sampling runs in PyTorch; the codes then differ from the published ones
by about 2e-4.

# Assets

Everything here is read by the task, its tools or its tests. The large files
(training objects, start tables, fields) are not in git: `train/fetch_data.py`
puts them into the data directory (`manipulation/tasks/kestrel/core/data_root.py`).

| Folder | Content | Source, version, licence | Used by |
| --- | --- | --- | --- |
| `robots/franka3` | FR3 arm (USD, meshes, joint limits) | Isaac Sim's FR3 asset, localized 2026-08; NVIDIA asset terms | the composed robot |
| `robots/h22_hifi_newton` | Right H22 hand, high-fidelity colliders, MIT-mode gains | converted from [sharpa-urdf-usd-xml](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) `8007f8aba499` by `scripts/kestrel/build_h22_hifi_newton_asset.py`; Apache-2.0 | the composed robot, tests |
| `robots/fr3_h22` | **The robot of the task**: `fr3_h22_hifi_newton.usda` (arm, bracket and hand) and its collider hulls; the two bracket adapters; the arm compositions they are built from; `flange/` the drawings of the lab flange | built by `scripts/kestrel/build_fr3_h22_hifi_newton_asset.py`; the adapters by `convert_fr3_adapter.py` from the bracket design; the flange drawings come from its manufacturer | training, reset IK, start tools |
| `robots/h22_wave/wave_01` | URDFs of the hand and its collision meshes, unchanged, at their upstream paths | sharpa-urdf-usd-xml `6eea427eb241`; Apache-2.0 (`LICENSE.txt`, `NOTICE.txt`) | hand kinematics, tools |
| `robots/h22_wave/joint_limits` | Joint limits and the coupled side tables | decoded from the hand's firmware v3.0.11 (`docs/h22_joint_limits.md`) | controller, contract |
| `robots/h22_wave/hand_keypoints` | 18 points that query the object's shape | this project | observations |
| `robots/h22_wave/hand_nodes` | 14 finger nodes | this project | guidance, way tables |
| `robots/h22_wave/contact_surfaces` | Palmar / dorsal labels of the hand's colliders; hull vertices per body | this project, reviewed by hand | contact sensing, reference tables |
| `robots/h22_floating` | Two layers over the upstream floating-base hand, whose USD is not in git | this project | the base scene configuration, `motion_planning/`, the arm compositions; training never opens them |
| `scenes/grid`, `scenes/oak` | Floor, and the oak material of the base scene | NVIDIA Isaac 6.0 assets, URLs and digests in `scenes/sources.json`; NVIDIA asset terms | scene |
| `objects/dex_cube` | The example cube | NVIDIA Isaac 6.0; `scenes/sources.json` | base scene, tests |
| `objects/basic` | Mesh repairs applied to the training objects | this project | `scripts/kestrel/targets/basic` |

## Build the robot again

Only needed after a change of the hand, the bracket or the arm. The finished robot is in git. With a checkout of
sharpa-urdf-usd-xml at the commit in the table:

```bash
python scripts/kestrel/build_h22_hifi_newton_asset.py --source <sharpa-urdf-usd-xml>
python scripts/kestrel/build_fr3_h22_hifi_newton_asset.py
```

The first command converts the maker's MuJoCo model of the hand and adds the official gains. The second joins it to the arm and
the bracket of `robots/fr3_h22/fr3_h22_arm_v3_axialnut.usda`, and writes the collider hulls. All tables of a target set
belong to one robot, so [make them again](../train/PREPARE.md) afterwards.

The composed robot names `../franka3` and `../h22_hifi_newton`, and a checkpoint
records its sha256: keep the three folders siblings under these names.

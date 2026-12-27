"""A grasp set on some objects of the library: the pack keeps the library's object numbers (the distance fields of the
training are looked up by them)."""
import json

import numpy as np

from scripts.kestrel.targets.basic.build_rope_pack import build
from train.detour.objects import Objects


def test_objects_keep_their_library_numbers(tmp_path):
    assets, dataset, rest = (tmp_path / name for name in ("assets", "dataset", "rest"))
    for folder in (assets / "geometry", assets / "sdf", dataset, rest):
        folder.mkdir(parents=True)
    names = ["a", "b", "c"]
    (assets / "manifest.json").write_text(json.dumps(
        {"pairs": [{"object_name": name, "scale": 0.1} for name in reversed(names)]}))
    for name in names:
        np.savez(assets / f"geometry/{name}.npz", visual_points=np.eye(3), visual_faces=np.array([[0, 1, 2]]))
        np.savez(assets / f"sdf/{name}_s0.10.npz", grid=np.zeros(1))
    np.savez(dataset / "shard_000.npz", object_name=np.array(["c", "a"]), object_index=np.array([0, 1, 0]),
             obj_scale=np.full(3, 0.1, np.float32), done=np.ones(3, bool), palm_position_object_m=np.zeros((3, 3)),
             palm_quaternion_object_xyzw=np.zeros((3, 4)), hand_qpos_grasp_rad=np.zeros((3, 22)))
    build(dataset, tmp_path / "pack", assets, assets / "sdf")

    grasp = 900_000_001 + np.arange(3)
    np.savez(rest / "targets.npz", target_id=np.concatenate([grasp * 32 + 1, grasp * 32 + 2]),
             rest_quaternion_xyzw=np.zeros((6, 4)), rest_height_m=np.zeros(6), top_height_m=np.zeros(6))
    objects = Objects(tmp_path / "pack", assets, rest)
    assert objects.targets["obj"].tolist() == [2, 0, 2]
    assert objects.used == [0, 2]
    assert sorted(path.name for path in (tmp_path / "pack").glob("cloud_*.npz")) == ["cloud_0.npz", "cloud_2.npz"]
    assert (tmp_path / "pack/out/sdf/obj2_15.npz").resolve() == (assets / "sdf/c_s0.10.npz").resolve()

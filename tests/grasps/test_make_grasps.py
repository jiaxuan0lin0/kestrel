"""scripts/kestrel/grasps/make_grasps.py: the pieces of a set of grasps and the set made from their results."""
import csv
import json
from types import SimpleNamespace

import numpy as np

from scripts.kestrel.grasps import make_grasps


def test_the_pieces_hold_whole_objects_and_come_back_in_order(tmp_path):
    rng = np.random.default_rng(0)
    model = np.array([2, 0, 1, 2, 0, 1, 0, 2])  # object 0 at two sizes, object 1 at one
    count = rng.integers(1, 5, len(model))
    data = dict(object_name=np.array(["a", "b"]), points=np.zeros((2, 4, 3)), rest_height=np.zeros((2, 1)),
                rest_quat_xyzw=np.zeros((2, 1, 4)), joint_names=np.array(["j"]),
                object_index=np.array([0, 0, 1])[model],
                obj_scale=np.array([0.8, 1.0, 1.0], np.float32)[model], hand_qpos_grasp_rad=rng.random((len(model), 1)),
                contact_offset=np.concatenate([[0], np.cumsum(count)]).astype(np.int32),
                contact_link=rng.integers(0, 9, count.sum()), contact_point_object_m=rng.random((count.sum(), 3)))
    grasps, pieces, output = tmp_path / "grasps", tmp_path / "pieces", tmp_path / "output"
    grasps.mkdir()
    np.savez(grasps / "shard_000.npz", **data)
    (grasps / "meta.json").write_text(json.dumps({"grasps": len(model)}))
    make_grasps.split(SimpleNamespace(grasps=grasps, output=pieces, pieces=2, sizes="0.8 1"))
    rows = [np.load(pieces / str(piece) / "rows.npy") for piece in range(2)]
    assert sorted(np.concatenate(rows)) == list(range(len(model))) and not set(model[rows[0]]) & set(model[rows[1]])
    for piece in range(2):  # the grasps of a piece pass as they are
        folder = pieces / str(piece)
        (folder / "selected").mkdir()
        (folder / "source").rename(folder / "selected/dataset")
        (folder / "source").mkdir()
        lines = [["row", "object"], *([i, model[row]] for i, row in enumerate(rows[piece]))]
        with (folder / "selected/report.csv").open("w", newline="") as file:
            csv.writer(file).writerows(lines)
    make_grasps.join(SimpleNamespace(pieces=pieces, output=output))
    joined = make_grasps.read_shard(output / "dataset")
    assert set(joined) == set(data) and all(np.array_equal(joined[key], value) for key, value in data.items())
    meta = json.loads((output / "dataset/meta.json").read_text())
    assert meta == {"grasps": len(model), "sizes": "0.8 1", "dataset_name": "output"}
    for report in (output / "report.csv", output / "dataset/tested.csv"):
        assert report.read_text().split() == ["row,object", *(f"{row},{m}" for row, m in enumerate(model))]

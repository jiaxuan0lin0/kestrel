import json

import numpy as np

from scripts.kestrel.newton_producers.resize_rest_table import resize
from scripts.kestrel.newton_producers.write_rest_table import join


def test_every_entry_gets_every_size():
    train = np.array([[True, False], [True, True]])
    height = np.where(train[..., None], np.arange(12.0).reshape(2, 2, 3) + 1.0, np.nan).astype(np.float32)
    table = {"object_name": np.array(["a", "b"]), "scales": np.array([0.1, 0.2]), "spawn_clearance_m": np.float32(0.0),
             "rule": np.array(json.dumps({})), "train_scale": train, "start_height_m": height,
             "present": np.repeat(train[..., None], 3, -1), "default_rest_index": np.where(train, 1, -1).astype(np.int16)}
    out = resize(table, [1.0, 1.5])
    assert out["scales"].round(6).tolist() == [0.1, 0.15, 0.2, 0.3]
    assert out["scales"][0] == 0.1 and out["scales"][1] == float(np.float32(0.1 * 1.5))
    assert out["train_scale"].tolist() == [[True, True, False, False], [True, True, True, True]]
    np.testing.assert_allclose(out["start_height_m"][1, 3], 1.5 * height[1, 1], rtol=1e-6)
    np.testing.assert_array_equal(out["start_height_m"][1, 2], height[1, 1])
    assert np.isnan(out["start_height_m"][0, 2]).all() and out["default_rest_index"][0].tolist() == [1, 1, -1, -1]


def test_an_object_with_another_base_size_starts_from_that_size():
    table = {"object_name": np.array(["a", "b"]), "scales": np.array([0.1, 0.2]), "spawn_clearance_m": np.float32(0.0),
             "rule": np.array("{}"), "train_scale": np.array([[True, False], [False, True]]),
             "start_height_m": np.array([[[1.0], [np.nan]], [[np.nan], [2.0]]])}
    out = resize(table, [1.0, 1.5], {"b_s0.20": 0.05})
    first = float(np.float32(0.05))
    assert out["scales"].tolist() == [first, float(np.float32(first * 1.5)), 0.1, float(np.float32(0.1 * 1.5))]
    assert out["train_scale"].tolist() == [[False, False, True, True], [True, True, False, False]]
    np.testing.assert_allclose(out["start_height_m"][1, :2, 0], [0.5, 0.75], rtol=1e-6)


def test_the_parts_of_a_run_are_joined():
    def part(names, columns):
        n = len(names)
        return {"object_name": np.array(names), "rule": np.array("{}"), "releases_m": np.zeros(2), "scale": np.ones(n),
                "mode_id": np.arange(n * columns).reshape(n, columns), "mode_usable": np.ones((n, columns), bool),
                "mode_quat_xyzw": np.ones((n, columns, 4))}

    out = join([part(["a", "b", "c"], 3), part(["d"], 1)])
    assert out["object_name"].tolist() == ["a", "b", "c", "d"] and "releases_m" not in out
    assert out["mode_id"][3].tolist() == [0, -1, -1] and out["mode_usable"][3].tolist() == [True, False, False]
    assert out["mode_quat_xyzw"].shape == (4, 3, 4) and np.isnan(out["mode_quat_xyzw"][3, 1:]).all()

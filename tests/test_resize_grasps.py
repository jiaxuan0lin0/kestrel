"""Grasps at other sizes: contacts follow the surface, the hand keeps its place relative to their middle."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/kestrel/grasps"))

from resize_grasps import OBJECTS, resize  # noqa: E402


def test_resize():
    rng = np.random.default_rng(0)
    offset = np.array([0, 3, 5], np.int32)
    data = {key: np.zeros(1) for key in OBJECTS} | {
        "object_index": np.array([4, 7], np.int16), "done": np.ones(2, bool), "obj_scale": np.float32([0.11, 1.0]),
        "hand_qpos_grasp_rad": rng.random((2, 22)), "hand_qpos_pregrasp_rad": rng.random((2, 22)),
        "palm_quaternion_object_xyzw": rng.random((2, 4)), "squeeze_joint_torque_nm": rng.random((2, 22)),
        "palm_position_object_m": rng.random((2, 3)), "contact_offset": offset,
        "contact_point_object_m": rng.random((5, 3)), "contact_normal_object": rng.random((5, 3)),
        "contact_link": np.arange(5, dtype=np.uint8)}
    out = resize(data, [1.0, 1.3])
    np.testing.assert_allclose(out["obj_scale"], [0.11, 1.0, 0.143, 1.3], rtol=1e-6)
    np.testing.assert_array_equal(out["contact_offset"], [0, 3, 5, 8, 10])
    np.testing.assert_array_equal(out["parent_row"], [0, 1, 0, 1])
    np.testing.assert_allclose(out["contact_point_object_m"][5:], 1.3 * data["contact_point_object_m"], rtol=1e-6)
    np.testing.assert_allclose(out["palm_position_object_m"][:2], data["palm_position_object_m"], rtol=1e-6)
    for row, (a, b) in enumerate(((0, 3), (3, 5))):
        near = data["palm_position_object_m"][row] - data["contact_point_object_m"][a:b].mean(0)
        far = out["palm_position_object_m"][2 + row] - out["contact_point_object_m"][5 + a : 5 + b].mean(0)
        np.testing.assert_allclose(near, far, atol=1e-6)

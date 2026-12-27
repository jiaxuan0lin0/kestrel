"""The arm start generator's orientations of a row (scripts/kestrel/task/derive_arm_starts.py
target_orientations): the arm cells take the row's rest pose and only its rest mode's bank poses; the grasp-height table
takes the rest pose and every bank pose in bank order, so its lookup (bank index + 1) stays inside the row's block
(Codex review 11-26)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from scripts.kestrel.task.derive_arm_starts import target_orientations

UPRIGHT, UPSIDE_DOWN = [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]
# Small yaws of each (same mode), and a 30 deg tilt about x (another mode).
TILTED = [np.sin(np.radians(15.0)), 0.0, 0.0, np.cos(np.radians(15.0))]
YAWED = [0.0, 0.0, np.sin(0.3), np.cos(0.3)]


def _target_set(tmp_path, rest):
    geometry = tmp_path / "box.npz"
    corners = np.array([[x, y, z] for x in (-0.02, 0.02) for y in (-0.03, 0.03) for z in (-0.01, 0.01)])
    np.savez(geometry, hull_points_m=corners, piece_points_m=corners, piece_sizes=np.array([8]))
    content = {"target_id": 7, "object": {"object_key": "box", "spawn_clearance_m": 0.0}, "rest_quaternion_xyzw": rest,
               "rest_height_m": 0.01, "palm_position_object_m": [0.0, 0.0, 0.1],
               "palm_quaternion_object_xyzw": UPRIGHT}
    return SimpleNamespace(target_content=lambda slot: content, arrays={"object_slot": np.array([0])},
                           resolve_asset=lambda slot, kind: geometry)


def test_the_arm_cells_keep_the_rows_mode_and_the_heights_every_bank_pose_in_order(tmp_path):
    bank = {"box": np.array([UPSIDE_DOWN, YAWED, TILTED, UPRIGHT])}
    target_set = _target_set(tmp_path, UPRIGHT)
    wrap = {7: {"bank_index": np.array([-1, 0, 1, 2, 3])}}
    cells = target_orientations(target_set, 0, bank, wrap)
    assert cells["bank_index"].tolist() == [-1, 1, 3]  # rest pose, the yawed and the upright bank poses; not 0 or 2
    starts = target_orientations(target_set, 0, bank, wrap, every_settled_pose=True)
    assert starts["bank_index"].tolist() == [-1, 1, 3]
    heights = target_orientations(target_set, 0, bank, wrap, every_settled_pose=True, in_mode=False)
    assert heights["bank_index"].tolist() == [-1, 0, 1, 2, 3]
    # Row k + 1 of the height block is bank pose k: every in-mode cell's lookup lands on its own pose.
    for index in cells["bank_index"].tolist():
        if index >= 0:
            np.testing.assert_allclose(heights["quaternion"][index + 1], bank["box"][index])
    # The upside-down row keeps only its own mode.
    flipped = target_orientations(_target_set(tmp_path, UPSIDE_DOWN), 0, bank, wrap)
    assert flipped["bank_index"].tolist() == [-1, 0]

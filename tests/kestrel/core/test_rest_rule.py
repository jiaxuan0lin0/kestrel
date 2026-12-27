"""The lenient rest rule's pieces (core/targets/rest_rule.py): the two-window stop decision on synthetic pose histories
(resting jitter, rolling, in-place rocking), the rest-mode assignment (own face, another seed's face, a new face, a
bistable seed) and the admission at the exact (training) placement."""
from __future__ import annotations

import math

import numpy as np
import torch

from manipulation.tasks.kestrel.core.targets.rest_rule import (
    DATASET_SEED_SLOTS,
    admitted,
    assign_modes,
    stopped,
    up_axes,
    window_motion,
)

THRESHOLDS = {"centre_shift_m": 0.5e-3, "centre_rotation_rad": math.radians(1.0), "excursion_m": 3e-3,
              "excursion_rad": math.radians(7.5)}


def _yaw(angle):
    angle = torch.as_tensor(angle, dtype=torch.float64)
    return torch.stack((torch.zeros_like(angle), torch.zeros_like(angle), torch.sin(angle / 2), torch.cos(angle / 2)), -1)


def test_jitter_stops_rolling_and_rocking_are_told_apart():
    t = torch.arange(60, dtype=torch.float64) / 60.0  # two 0.5 s windows at 60 Hz
    g = torch.Generator().manual_seed(0)
    # Resting: ~1 mm/s and ~1 deg/s jitter about a fixed pose.
    jitter_p = 0.3e-3 * torch.randn(60, 3, generator=g, dtype=torch.float64)
    jitter_q = _yaw(math.radians(0.3) * torch.randn(60, generator=g, dtype=torch.float64))
    # Rolling: 5 mm/s along x and 6 deg/s about z.
    roll_p = torch.stack((5e-3 * t, 0 * t, 0 * t), -1)
    roll_q = _yaw(math.radians(6.0) * t)
    # Rocking in place: +-3 deg at 2 Hz (the centre stays), and a wider +-10 deg rocking.
    rock_q = _yaw(math.radians(3.0) * torch.sin(2 * math.pi * 2 * t))
    wide_q = _yaw(math.radians(10.0) * torch.sin(2 * math.pi * 2 * t))
    positions = torch.stack((jitter_p, roll_p, torch.zeros(60, 3, dtype=torch.float64), torch.zeros(60, 3, dtype=torch.float64)))
    quaternions = torch.stack((jitter_q, roll_q, rock_q, wide_q))
    motion = window_motion(positions, quaternions, 30)
    assert stopped(motion, THRESHOLDS).tolist() == [True, False, True, False]
    # The rolling row's window centres are 0.5 s apart: 2.5 mm and 3 deg.
    assert abs(float(motion["centre_shift_m"][1]) - 2.5e-3) < 1e-9
    assert abs(math.degrees(float(motion["centre_rotation_rad"][1])) - 3.0) < 1e-6
    # In-place rocking: centres agree, the spread is the amplitude.
    assert float(motion["centre_rotation_rad"][2]) < math.radians(0.05)
    assert abs(math.degrees(float(motion["excursion_rad"][2])) - 3.0) < 0.1


def _axis_quaternion(axis, angle):
    axis = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    return np.concatenate((np.sin(angle / 2) * axis, [np.cos(angle / 2)]))


def test_modes_own_face_other_seed_new_face_and_bistable():
    # Seeds 0..2 on three faces (table normal in the object frame +z, +x, +y); slot 3 unused.
    seeds = np.stack([_axis_quaternion([1, 0, 0], 0.0), _axis_quaternion([0, 1, 0], -np.pi / 2),
                      _axis_quaternion([1, 0, 0], np.pi / 2), _axis_quaternion([1, 0, 0], 0.0)])
    valid = np.array([True, True, True, False])
    up = up_axes(seeds)
    np.testing.assert_allclose(up[:3], [[0, 0, 1], [1, 0, 0], [0, 1, 0]], atol=1e-12)
    # Release 0 of each seed / release 1: seed 0 stays (yaw does not matter); seed 1 topples onto seed 0's face and,
    # in its other release, stays (bistable); seed 2 settles onto a face no seed has (-z) in both releases.
    yawed = np.array([0.0, 0.0, np.sin(0.7), np.cos(0.7)])
    settled = np.zeros((4, 2, 3))
    settled[0] = up_axes(np.stack([yawed, seeds[0]]))
    settled[1] = [[0.02, 0.0, 1.0], up[1]]
    settled[2] = [[0.0, 0.0, -1.0], [0.05, 0.0, -1.0]]
    ok = np.array([[True, True], [True, True], [True, True], [False, False]])
    ids = assign_modes(up, valid, settled, ok, np.radians(10.0))
    assert ids[0].tolist() == [0, 0]
    assert ids[1].tolist() == [0, 1]
    assert ids[2].tolist() == [DATASET_SEED_SLOTS, DATASET_SEED_SLOTS]
    assert ids[3].tolist() == [-1, -1]
    # A release that did not come to rest gets no mode.
    ok[2, 1] = False
    assert assign_modes(up, valid, settled, ok, np.radians(10.0))[2].tolist() == [DATASET_SEED_SLOTS, -1]


def test_admission_at_the_exact_placement():
    # Stored poses placed exactly where they are stored: rests; ends 3 cm away; moves off within the first window and
    # comes back; never stops; unsupported.
    tol_m, tol_rad = 0.02, np.radians(10.0)
    replace = {"stopped": np.array([1, 1, 1, 0, 1], float), "supported": np.array([1, 1, 1, 1, 0], float),
               "anomaly": np.zeros(5), "final_shift_m": np.array([0.004, 0.03, 0.0, 0.0, 0.0]),
               "final_turn_rad": np.radians([2, 1, 0, 0, 0]), "early_m": np.array([0.005, 0.0, 0.03, 0.0, 0.0]),
               "early_rad": np.radians([3, 0, 4, 0, 0])}
    assert admitted(replace, tol_m, tol_rad).tolist() == [True, False, False, False, False]
    # A missing mode (NaN rows) is never admitted.
    nan = {key: np.full(2, np.nan) for key in replace}
    assert not admitted(nan, tol_m, tol_rad).any()



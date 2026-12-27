"""The choice of one grasp per target from tested candidates (scripts/kestrel/grasps/select_grasps.py)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/kestrel/grasps"))

import select_grasps as sg  # noqa: E402

ht = sg.ht

TARGETS, EACH = 6, 5


def grasp(rng) -> np.ndarray:
    x = np.zeros(51, np.float32)
    x[ht.HAND], x[ht.PALM], x[ht.TORQUE] = rng.uniform(0, 1, 22), rng.uniform(-0.1, 0.1, 3), rng.uniform(0.1, 1, 22)
    q = rng.normal(size=4)
    x[ht.QUAT] = q / np.linalg.norm(q) * np.sign(q[3])
    return x


class FakeBench:
    """Looks the results up: ``good`` holds, ``unstable`` fails the repeat test."""

    def __init__(self, good, unstable, room: int) -> None:
        self.good, self.unstable = {g.tobytes() for g in good}, {g.tobytes() for g in unstable}
        self.test = SimpleNamespace(grasps_per_batch=room)

    def geometry(self, target, x):
        return np.zeros((len(x), 7), np.float32), np.full(len(x), 0.01, np.float32)

    def geometry_state(self, separation, tool):
        return np.full(len(tool), sg.CLEAR)

    def hold(self, target, x):
        out = np.zeros((len(x), 6, len(ht.FIELDS)), np.float32)
        out[:, :, 0] = np.asarray([g.tobytes() in self.good for g in x])[:, None]
        return out

    def rest(self, target, x):
        return np.zeros((len(x), len(ht.REST_FIELDS)), np.float32)

    def repeats(self, target, x, others, others_x):
        return np.asarray([32 * (g.tobytes() in self.unstable) for g in x])


class Table:
    """EACH candidates for every target, in the order in which they are tried."""

    def __init__(self, x: np.ndarray) -> None:
        n = len(x)
        self.target, self.x, self.first = np.repeat(np.arange(TARGETS), EACH), x, np.arange(0, n + 1, EACH)
        self.package, self.index, self.feedforward = np.zeros(n, np.int64), np.arange(n), np.zeros(n, np.int64)

    def __len__(self) -> int:
        return len(self.target)


def select(tmp_path, x, good, unstable, room) -> np.ndarray:
    source = SimpleNamespace(targets=TARGETS, variant=np.asarray([0, 0, 0, 1, 1, 1]), specs=[None, None])
    args = SimpleNamespace(output=tmp_path, candidates=[("a", "b")], copies=32, allowed_failures=1, worlds=6 * room,
                           seed=0, tool_clearance_mm=3.0)
    s = sg.Selection(source, Table(x), FakeBench(x[good], x[unstable], room), args)
    s.run()
    return s.chosen


def test_first_good_candidate_whatever_the_batch_size(tmp_path):
    rng = np.random.default_rng(0)
    x = np.stack([grasp(rng) for _ in range(TARGETS * EACH)])
    good = np.asarray([2, 3, 5, 14, 16, 19, 20, 21, 22])  # target 5 has none
    x[5] = x[2]  # target 1's only good candidate repeats the grasp that target 0 takes
    x[5, ht.HAND.start] += 0.01
    unstable = np.asarray([16, 20])  # targets 3 and 4 fall back to their next good candidate
    for room in (2, 7, 100):
        chosen = select(tmp_path, x, good, unstable, room)
        assert chosen.tolist() == [2, -1, 14, 19, 21, -1]


def test_a_dropped_grasp_frees_its_neighbour(tmp_path):
    rng = np.random.default_rng(1)
    x = np.stack([grasp(rng) for _ in range(TARGETS * EACH)])
    x[5] = x[0]
    x[5, ht.HAND.start] += 0.01
    good = np.asarray([0, 1, 5, 10, 15, 20, 25])
    chosen = select(tmp_path, x, good, np.asarray([0]), 4)
    assert chosen.tolist() == [1, 5, 10, 15, 20, 25]


def test_nearly_equal_needs_all_three_differences_to_be_small():
    rng = np.random.default_rng(2)
    a = grasp(rng)
    for part, change in ((ht.PALM.start, 0.0049), (ht.HAND.start, 0.049)):
        b = a.copy()
        b[part] += change
        assert sg.near(a[None], b)
        b[part] += change
        assert not sg.near(a[None], b)
    half = np.radians(4.9) / 2
    for angle, expected in ((half, True), (1.1 * half, False)):
        b = a.copy()
        x, y, z, w = a[ht.QUAT]
        s, c = np.sin(angle), np.cos(angle)  # a turn about the object's x axis
        b[ht.QUAT] = c * x + s * w, c * y - s * z, c * z + s * y, c * w - s * x
        assert sg.near(a[None], b) is expected


def test_old_dexonomy_output_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="third_party/Dexonomy"):
        sg.Candidates._read(None, 0, tmp_path, tmp_path / "candidates.npz")

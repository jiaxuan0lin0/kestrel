"""Kestrel's out-of-bounds ending and its causes (task/safety/out_of_bounds.py; the user 11-27): the box is
the table footprint expanded by 0.20 m, the fall rule unchanged; each ending is classified (a physics anomaly, a drop
from the hand within 0.2 s, a fall from the table, outside the box held / free) on synthetic states; the Warp kernel
against its torch reference bit for bit; the update's log (one transfer, shares of the endings) and its console line.
CPU (Warp's CPU device) and CUDA."""
from __future__ import annotations

import math

import pytest
import torch

from manipulation.tasks.kestrel.task.safety import out_of_bounds as oob
from manipulation.tasks.kestrel.task.guidance.reference_guidance import KernelLaunch

WINDOW = 12
CONTACT = 0.1


def _devices():
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def _args(objects, velocity, origins, force, since, device, above=None):
    n = len(objects)
    above = torch.ones(n, dtype=torch.bool) if above is None else above
    return [objects.to(device), velocity.to(device), origins.to(device), above.to(device), force.to(device), CONTACT,
            WINDOW,
            oob.MINIMUM_CENTER_Z_M, *oob.OUT_OF_BOUNDS_X_M, *oob.OUT_OF_BOUNDS_Y_M, oob.ANOMALY_SPEED_M_S,
            since.to(device), torch.zeros(n, dtype=torch.bool, device=device),
            torch.zeros(len(oob.CAUSES), dtype=torch.float64, device=device)]


def _run(args, kernel=True, device="cpu"):
    a = [x.clone() if isinstance(x, torch.Tensor) else x for x in args]
    if kernel:
        KernelLaunch(oob._out_of_bounds_step, device)(len(a[0]), a)
    else:
        oob.out_of_bounds_reference(*a)
    return a


def test_the_box_is_the_table_footprint_expanded_by_the_margin():
    from manipulation.tasks.kestrel.core.scene.scene_cfg import ARM_TABLE_X_BOUNDS_M, ARM_TABLE_Y_BOUNDS_M

    m = oob.OUT_OF_BOUNDS_MARGIN_M
    assert oob.OUT_OF_BOUNDS_X_M == pytest.approx((ARM_TABLE_X_BOUNDS_M[0] - m, ARM_TABLE_X_BOUNDS_M[1] + m))
    assert oob.OUT_OF_BOUNDS_Y_M == pytest.approx((ARM_TABLE_Y_BOUNDS_M[0] - m, ARM_TABLE_Y_BOUNDS_M[1] + m))
    assert oob.MINIMUM_CENTER_Z_M == -0.005 and oob.CAUSES[-1] == "physics_anomaly"


@pytest.mark.parametrize("device", _devices())
def test_each_ending_has_its_cause(device):
    """One environment per case, the origins away from zero: just inside the box held (no ending), fell from the
    table (no contact for 0.2 s), dropped from the hand (contact 3 steps ago), outside held, outside free, a NaN
    velocity outside, 25 m/s below the table, a NaN pose (no ending: it compares false)."""
    names = ("held_over_edge", "fell", "dropped", "outside_held", "outside_free", "nan_velocity", "fast", "nan_pose")
    n = len(names)
    origins = torch.tensor([[2.0, -1.0, 0.4]]).repeat(n, 1)
    (x0, x1), (y0, y1) = oob.OUT_OF_BOUNDS_X_M, oob.OUT_OF_BOUNDS_Y_M
    local = torch.tensor([[x1 - 0.05, 0.0, 0.10], [0.0, 0.0, -0.05], [0.10, 0.10, -0.03], [x1 + 0.05, 0.0, 0.20],
                          [0.0, y0 - 0.05, 0.05], [x1 + 0.10, 0.0, 0.1], [0.0, 0.0, -0.5], [math.nan, 0.0, 0.1]])
    objects = torch.zeros(n, 7)
    objects[:, :3] = origins + local
    objects[:, 6] = 1.0
    velocity = torch.zeros(n, 6)
    velocity[5, 3] = math.nan
    velocity[6, 2] = -25.0
    force = torch.tensor([3.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0])
    since = torch.tensor([0, WINDOW, 2, 0, WINDOW, WINDOW, WINDOW, WINDOW], dtype=torch.int32)
    out = _run(_args(objects, velocity, origins, force, since, device), device=device)
    ended, counts, steps = out[-2].cpu(), out[-1].cpu(), out[-3].cpu()
    assert ended.tolist() == [False, True, True, True, True, True, True, False]
    assert dict(zip(oob.CAUSES, counts.tolist())) == {"fell_from_table": 1.0, "dropped_from_hand": 1.0,
                                                      "outside_held": 1.0, "outside_free": 1.0, "physics_anomaly": 2.0}
    # The steps since contact: 0 at a contact step, +1 otherwise, capped at the window.
    assert steps.tolist() == [0, WINDOW, 3, 0, WINDOW, WINDOW, WINDOW, WINDOW]


@pytest.mark.parametrize("device", _devices())
def test_a_centre_5mm_below_the_top_at_any_tick_ends_the_episode(device):
    """The user 11-30 ("一旦触发就锁住到回合结束，那直接锁住结束掉回合不就行了"): the object's centre more than 5 mm below the table
    top ends the episode as the out-of-bounds failure - at the control step (-6 mm; -4 mm does not) or at any earlier tick
    of the step (ladder.LadderState.interval_above False although the centre is back above at the boundary) - a drop past
    the edge included (fell from the table)."""
    origins = torch.zeros(4, 3)
    objects = torch.zeros(4, 7)
    objects[:, 6] = 1.0
    objects[:, 2] = torch.tensor([-0.004, -0.006, 0.01, 0.01])
    objects[3, 0] = oob.OUT_OF_BOUNDS_X_M[1] - 0.01                      # past the table's edge, inside the box
    above = torch.tensor([True, True, False, False])
    out = _run(_args(objects, torch.zeros(4, 6), origins, torch.zeros(4), torch.full((4,), WINDOW, dtype=torch.int32),
                     device, above), device=device)
    assert out[-2].cpu().tolist() == [False, True, True, True]
    assert dict(zip(oob.CAUSES, out[-1].cpu().tolist()))["fell_from_table"] == 3.0


@pytest.mark.parametrize("device", _devices())
def test_the_kernel_equals_its_torch_reference_bit_for_bit(device):
    g = torch.Generator().manual_seed(4)
    n = 4096
    origins = torch.rand(n, 3, generator=g) * 4.0 - 2.0
    local = torch.stack((torch.rand(n, generator=g) * 1.4 - 0.7, torch.rand(n, generator=g) * 1.6 - 0.8,
                         torch.rand(n, generator=g) * 0.4 - 0.1), -1)
    objects = torch.zeros(n, 7)
    objects[:, :3] = origins + local
    objects[:, 3:] = torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=-1)
    velocity = torch.randn(n, 6, generator=g) * 8.0
    for tensor in (objects, velocity):
        tensor[torch.rand(tensor.shape, generator=g) < 0.003] = math.nan
    force = torch.where(torch.rand(n, generator=g) < 0.4, torch.rand(n, generator=g) * 5.0, torch.zeros(n))
    force[:7] = math.nan
    since = torch.randint(0, WINDOW + 1, (n,), generator=g, dtype=torch.int32)
    args = _args(objects, velocity, origins, force, since, device, torch.rand(n, generator=g) < 0.9)
    fused, reference = _run(args, device=device), _run([x.cpu() if isinstance(x, torch.Tensor) else x for x in args],
                                                       kernel=False)
    for i in (-3, -2, -1):
        assert torch.equal(fused[i].cpu(), reference[i])
    counts = reference[-1]
    assert int(counts.sum()) == int(reference[-2].sum()) and (counts > 0).all()


def test_the_log_drains_shares_once_and_the_console_line():
    term = object.__new__(oob.ObjectOutOfBounds)
    term.counts = torch.tensor([3.0, 1.0, 0.0, 4.0, 0.0], dtype=torch.float64)
    log = object.__new__(oob.OutOfBoundsLog)
    log._term = term
    entries = log.drain()
    assert entries["Metrics/out_of_bounds/outside_free"] == [4.0, 8.0] and set(entries) == {
        f"Metrics/out_of_bounds/{cause}" for cause in oob.CAUSES}
    assert term.counts.sum() == 0.0 and log.drain()["Metrics/out_of_bounds/fell_from_table"] == [0.0, 0.0]
    line = oob.console_line({key: pair[0] / 8.0 for key, pair in entries.items()})
    assert line.startswith("Out of bounds causes | fell from table 38%") and "outside free 50%" in line
    assert oob.console_line({}) is None

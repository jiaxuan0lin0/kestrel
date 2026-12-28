"""M11's control-step quantities as physical time (merge of the 60 Hz line into main, 2026-11-17).

The lift-off latch (lift.LIFT_CARRY_WINDOW_S) is 50 ms = 12 physics ticks at any control rate: one 20 Hz control step
(main's values, bit for bit) and three 60 Hz steps (P's verification window went with C on 12-02). No simulator."""
import pytest
import torch

from manipulation.tasks.kestrel.core.constants import DECIMATION, PHYSICS_FREQUENCY_HZ
from manipulation.tasks.kestrel.core.task_state.tracker import duration_to_physics_steps
from manipulation.tasks.kestrel.task.course.lift import LIFT_CARRY_WINDOW_S, LiftState
from tests.kestrel.task.test_contract import tracker
from tests.kestrel.task.ladder_helpers import lift_band, shifted

DT = 1 / PHYSICS_FREQUENCY_HZ
HOLD, WINDOW = 48, 12
TICKS_60HZ = 4


def _b(value, n=1):
    return torch.as_tensor(value, dtype=torch.bool).expand(n).clone()


def test_the_carry_window_is_50ms_of_physics_ticks_and_the_line_runs_at_60hz():
    assert LIFT_CARRY_WINDOW_S == 0.05 and duration_to_physics_steps(LIFT_CARRY_WINDOW_S, DT) == WINDOW
    assert DECIMATION == TICKS_60HZ and WINDOW == 3 * TICKS_60HZ
    assert tracker(1).lift.carry_ticks == WINDOW


class Episode:
    """A lift row's physics ticks at a given control step length (physics ticks per control step)."""

    def __init__(self, control_ticks):
        self.control = control_ticks
        self.lift = LiftState(1, "cpu", DT, hold_steps=HOLD, carry_ticks=WINDOW, control_ticks=control_ticks)
        lift_band(self.lift, slice(None), _b(True), _b(False))
        self.lift.grasp_height[:] = 0.10
        self.index = 0

    def tick(self, *, object_off=False, height=0.10):
        f = lambda v: torch.tensor([float(v)])
        self.lift.update(final_grasp_held=_b(True), window_grasp_held=_b(True), window_goal_band=f(0.05),
                         hand_off_table=_b(True), possession=_b(True), running=_b(True), base_height=f(height),
                         goal_error=shifted(f(height - 0.10)), base_quat=torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
                         object_table_contact=_b(not object_off), table_force_n=f(0.0 if object_off else 1.0),
                         weight_n=f(1.0), hand_object_force_n=f(1.0), arm_object_force_n=f(0.0))
        self.index += 1


@pytest.mark.parametrize("start", [0, 1, 3])
def test_at_60hz_the_lift_off_latches_after_50ms_off_the_table_across_control_steps(start):
    episode = Episode(TICKS_60HZ)
    for _ in range(start):
        episode.tick()
    for _ in range(WINDOW - 1):                                  # 11 ticks: a contact hop, no lift-off
        episode.tick(object_off=True)
    assert not episode.lift.lifted_off.item()
    episode.tick(object_off=False)
    for _ in range(WINDOW - 1):
        episode.tick(object_off=True)
    assert not episode.lift.lifted_off.item()
    episode.tick(object_off=True)                                # the 12th consecutive tick, mid control step
    assert episode.lift.lifted_off.item()

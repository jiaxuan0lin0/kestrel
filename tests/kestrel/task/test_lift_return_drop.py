"""The lift's return / drop charge (task/course/lift.py, LiftState.return_drop_tick; the user 12-07): LIFTED
latches after 50 ms (12 ticks) off the table with robot contact (a hand body's or the summed arm / bracket object force
above 0.1 N); while LIFTED, 50 ms back on the table charge one RETURN and clear it, 50 ms off the table without robot
contact one DROP, once per LIFTED period. Runs restart when their condition breaks; a reset clears everything. A drop
onto the table nets 2, a fall off the edge 1; a graze or a short release charges nothing. The fused tick computes the
same (test_lift_tick_kernel.py)."""
import torch

from manipulation.tasks.kestrel.core.task_state.tracker import duration_to_physics_steps
from manipulation.tasks.kestrel.task.course.lift import (
    EVENT_COLUMNS, LIFT_EVENT_WINDOW_S, ROBOT_CONTACT_FORCE_N, LiftState)

DT, CONTROL = 1.0 / 240.0, 4
WINDOW = 12


class Episode:
    """One environment's ticks in control steps of four (begin_control_step at each start); ``charged`` sums the
    control steps' charges as the reward term reads them at each step's end (money: weight -1)."""

    def __init__(self, active: bool = False) -> None:
        self.state = LiftState(1, "cpu", DT, hold_steps=48, carry_ticks=WINDOW, control_ticks=CONTROL,
                               event_ticks=duration_to_physics_steps(LIFT_EVENT_WINDOW_S, DT))
        self.state.active[:] = active
        self.ticks = 0
        self.charged = 0.0
        self.steps = []

    def run(self, count: int, *, on_table: bool, hand: float = 0.0, arm: float = 0.0) -> None:
        for _ in range(count):
            if self.ticks % CONTROL == 0:
                self.state.begin_control_step()
            self.state.return_drop_tick(torch.tensor([on_table]), torch.tensor([hand]), torch.tensor([arm]))
            self.ticks += 1
            if self.ticks % CONTROL == 0:
                self.charged += self.state.step_charge.item()
                self.steps.append(self.state.step_charge.item())

    def lift(self, **contact) -> None:
        """Off the table with robot contact for the window: LIFTED from its last tick."""
        self.run(WINDOW - 1, on_table=False, **contact)
        assert not self.lifted
        self.run(1, on_table=False, **contact)
        assert self.lifted

    @property
    def lifted(self) -> bool:
        return bool(self.state.lifted.item())

    def events(self) -> dict[str, float]:
        return dict(zip(EVENT_COLUMNS, self.state.events[0].tolist()))


def test_the_window_is_50ms_and_the_contact_force_0p1n():
    assert duration_to_physics_steps(LIFT_EVENT_WINDOW_S, DT) == WINDOW and ROBOT_CONTACT_FORCE_N == 0.1


def test_lifted_latches_after_50ms_held_off_the_table_a_graze_back_charges_nothing_a_return_one():
    e = Episode()
    e.run(WINDOW - 1, on_table=False, hand=5.0)
    e.run(1, on_table=True, hand=5.0)                      # back on the table: the latch's run restarts
    e.run(WINDOW, on_table=False, hand=ROBOT_CONTACT_FORCE_N)       # at 0.1 N: no robot contact
    assert not e.lifted
    e.lift(arm=0.2)                                        # the arm / bracket alone is robot contact
    e.run(WINDOW - 1, on_table=True, hand=5.0)             # a graze of 11 ticks back on the table
    e.run(40, on_table=False, hand=5.0)
    assert e.lifted and e.charged == 0.0
    e.run(WINDOW - 1, on_table=True, hand=5.0)             # set down while held: a RETURN at the 12th tick
    assert e.lifted and e.charged == 0.0
    e.run(1, on_table=True, hand=5.0)
    assert not e.lifted
    e.run(3, on_table=True, hand=5.0)
    assert e.charged == 1.0 and e.events() == {"returns_table": 1.0, "returns_lift": 0.0, "drops_table": 0.0,
                                                "drops_lift": 0.0}
    e.run(100, on_table=True)                              # resting on the table: nothing more
    assert e.charged == 1.0


def test_a_hold_through_a_short_release_charges_nothing():
    e = Episode(active=True)
    e.lift(hand=3.0)
    for _ in range(5):
        e.run(WINDOW - 1, on_table=False)                  # released 11 ticks in the air, caught again
        e.run(WINDOW, on_table=False, hand=3.0)
    e.run(480, on_table=False, hand=3.0)                   # carried for 2 s
    assert e.lifted and e.charged == 0.0 and not e.state.drop_charged.item()
    assert sum(e.events().values()) == 0.0


def test_a_drop_onto_the_table_charges_two_and_the_drop_once_per_lift():
    e = Episode(active=True)
    e.lift(hand=3.0)
    e.run(WINDOW - 1, on_table=False)
    assert e.charged == 0.0
    e.run(1, on_table=False)                               # the DROP: at the 12th tick without contact
    e.run(3, on_table=False)
    assert e.charged == 1.0 and e.state.drop_charged.item() and e.lifted
    e.run(30, on_table=False)                              # still falling: once per LIFTED period
    e.run(5, on_table=True)                                # a bounce off the table
    e.run(20, on_table=False)
    assert e.charged == 1.0
    e.run(WINDOW, on_table=True)                           # landed: the RETURN
    e.run(4, on_table=True)
    assert e.charged == 2.0 and not e.lifted and not e.state.drop_charged.item()
    assert e.events() == {"returns_table": 0.0, "returns_lift": 1.0, "drops_table": 0.0, "drops_lift": 1.0}
    # Lifted and dropped onto the table again: another 2; the charges of each control step sum to the events.
    e.lift(hand=3.0)
    e.run(WINDOW + 40, on_table=False)
    e.run(WINDOW + 4, on_table=True)
    assert e.charged == 4.0 and sum(e.events().values()) == 4.0 and sum(e.steps) == 4.0


def test_a_fall_off_the_edge_charges_one_drop_and_a_reset_clears_everything():
    e = Episode()
    e.lift(hand=3.0)
    e.run(600, on_table=False)                             # off the edge: never back on the table
    assert e.charged == 1.0 and e.lifted and e.state.drop_charged.item()
    assert e.events()["drops_table"] == 1.0
    e.state.reset()
    for name in ("lifted", "drop_charged", "lift_ticks", "return_ticks", "drop_ticks", "events", "step_charge"):
        assert not getattr(e.state, name).any(), name

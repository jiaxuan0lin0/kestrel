"""The lift phase's reward landscape along the way through the goal (the user 11-27: going ever higher must never pay more than
staying in the band). A scripted held object, not turned, below its goal at the height T after B10's confirmation at the lift
rows, through the real lift qualification (LiftState), the ladder's control boundary (task_state.ladder_step: the lift rows'
15, row 12's spread 100) and the position error's best-so-far (best_progress: 75 per m of each new best): held at fixed heights
below, inside and above the band, and moved straight up from the height at B10's confirmation to T + 15 cm.

The other terms do not read the goal once the object is held off the table (no table unloading H and no load record
since 11-28): K (the contact patches' side), the palm / finger
progress (the hand relative to the object), the costs (the grip, the clamped push into the table, the object press: 0
in the air) - the held states below are the same at every height but the object's z, so their payments are equal at
every height and cannot make a higher state pay more."""
from __future__ import annotations

import pytest
import torch

from manipulation.tasks.kestrel.task.guidance import best_progress as bp
from manipulation.tasks.kestrel.task.course import ladder
from manipulation.tasks.kestrel.task.course.lift import LiftState
from tests.kestrel.task.ladder_helpers import shifted
from tests.kestrel.task.test_best_progress import DT, I, _one, _step
from tests.kestrel.task.test_ladder_event import _tracker

T = 0.30           # the height of the goal [m], straight above the object
WAY = 0.08         # the way to the goal at B10's confirmation [m] (the start of the ascent below)
RATE = 75.0        # what a metre nearer the goal pays
TICKS = 4          # physics ticks per control step
HEIGHT = bp.TERMS.index("object_goal_progress")


class Scripted:
    """One held environment after B10's confirmation at the lift rows: per control step 4 lift ticks at the object
    height z, the ladder's boundary and the position error's best-so-far, its record registered at B10's confirmation (WAY
    there: the object left the table at T - WAY; Codex round 1 - a pending record would make every first step pay 0
    by construction); the object steady at its first height for the 0.2 s before (the qualification's ring full);
    ``step(z)`` returns the step's reward of the terms that read the goal."""

    def __init__(self, row: str = "11", fused: bool = False) -> None:
        t = _tracker(1, fused=fused, seed=3)
        for value in (t.safety.current_table_contacting, t.safety.severe_table_collision_latched,
                      t.safety.excessive_object_contact_latched, t.lifecycle.drop_latched):
            value.fill_(False)
        for name in t._env.termination_manager.values:
            t._env.termination_manager.values[name].fill_(False)
        layout = t.ladder.layout
        k = [r.name for r in layout.rows].index(row) + 1
        t.ladder.start(torch.arange(1), torch.tensor([k - 1]), ladder.START_SOURCE_POOL)
        t.lift = LiftState(1, "cpu", 1.0 / 240.0, hold_steps=48, carry_ticks=12, control_ticks=TICKS)
        t.bind_row(torch.arange(1))
        lift = t.lift
        lift.goal_pose_w[:, 2] = T
        lift.reference_quat[:, 3] = 1.0
        self.t, self.layout = t, layout
        self.progress = _one("T", row)
        self.progress[I["lift_started"]] = torch.tensor([True])
        self.progress[I["goal_pose"]] = lift.goal_pose_w.clone()
        for name in ("best", "shadow"):                               # the errors at B10
            self.progress[I[name]][0, bp.GOAL_QUANTITIES] = torch.tensor([WAY, 0.0])
        self.progress[I["goal_origin"]] = torch.tensor([[WAY, 0.0]])
        self.counter = 8

    def step(self, z: float) -> dict:
        t, lift = self.t, self.t.lift
        ones = torch.ones(1, dtype=torch.bool)
        row, table = t.episode_course_level - 1, t._ladder_table
        band = torch.stack((table.window_goal_position_m[row], table.window_goal_rotation_rad[row]), -1)
        for tick in range(TICKS):
            lift.update(final_grasp_held=ones, window_grasp_held=ones,
                        window_goal_band=band, hand_off_table=ones, possession=ones, running=ones,
                        base_height=torch.tensor([0.5]), goal_error=shifted(torch.tensor([z - T])),
                        base_quat=torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
                        object_table_contact=~ones, table_force_n=torch.zeros(1), weight_n=torch.ones(1),
                        hand_object_force_n=torch.ones(1), arm_object_force_n=torch.zeros(1))
        t._env.common_step_counter = self.counter
        self.counter += 1
        t.ladder_step()
        rows = float(t.ladder.step_payment[0]) * ladder.ROW_PAYMENT
        pose = lift.goal_pose_w.clone()
        pose[0, 2] = z
        self.progress[I["object_pose"]] = pose
        self.progress[I["level"]] = t.episode_course_level.clone()
        height = float(_step(self.progress)[HEIGHT])
        return {"rows": rows, "height": height, "total": rows + height, "band": float(band[0, 0]),
                "row": int(t.episode_course_level[0])}


@pytest.mark.parametrize("row", ("11", "11.6", "12"))
def test_at_a_fixed_height_above_the_band_never_pays_more_than_inside(row):
    """(a) Per step: every height above the row's band pays at most what the goal pays - no row; the progress record
    pays its arrival, 75 max(0, WAY - |z - T|), less than the goal's 6, and nothing while hovering -, and
    the hold inside the band completes the row (15, or row 12's 100)."""
    inside = Scripted(row)
    band = inside.step(T)["band"]
    totals = {}
    for offset in (-0.03, 0.0, 0.5 * band, band + 0.005, 0.03, 0.09, 0.15):
        run = Scripted(row)
        rewards = [run.step(T + offset) for _ in range(30)]
        totals[offset] = rewards
        assert rewards[0]["height"] == pytest.approx(RATE * max(0.0, WAY - abs(offset)), abs=1e-4)
        assert all(r["height"] == 0.0 for r in rewards[1:])                 # a hover pays nothing
        if offset > band:
            assert all(r["rows"] == 0.0 for r in rewards)
    reference = totals[0.0]
    for offset, rewards in totals.items():
        if offset > band:
            for k in range(30):
                assert rewards[k]["total"] <= reference[k]["total"] + 1e-6, (offset, k)
            assert sum(r["total"] for r in rewards) < sum(r["total"] for r in reference)
    paid = sum(r["rows"] for r in reference)
    assert paid == pytest.approx(100.0, abs=1e-3) if row == "12" else paid >= 15.0 - 1e-3


def test_the_monotone_ascent_pays_less_above_the_current_rows_band():
    """(b) From the height at B10's confirmation (T - 8 cm) straight up to T + 15 cm at 0.5 mm per control step: the rows are
    confirmed one by one while z is inside their bands (11 ... 11.8 at 15, row 12's 100 spread); the progress record pays 75 per
    m of the way up to T (6 in all) and nothing beyond T, where the error grows - 2.5 cm past T its claw-back returns that
    regress once (75 x 2.5 cm), then nothing more; a step above the current row's band pays no row; the starting height itself
    pays 0."""
    run = Scripted("11")
    z, cumulative, above, rows, height = T - WAY, 0.0, [], 0.0, 0.0
    first = None
    while z <= T + 0.15 + 1e-9:
        band = run.t._ladder_table.window_goal_position_m[run.t.episode_course_level[0] - 1].item()
        reward = run.step(z)
        first = reward["height"] if first is None else first
        cumulative += reward["total"]
        rows += reward["rows"]
        height += reward["height"]
        if z > T + band:
            above.append(reward["height"])
            assert reward["rows"] == 0.0 and reward["height"] <= 0.0, (z, reward)
        z += 0.0005
    assert first == pytest.approx(0.0, abs=1e-7)
    lumps = [value for value in above if value < 0.0]
    assert len(lumps) == 1 and lumps[0] == pytest.approx(-RATE * 0.025, rel=0.03)
    assert height == pytest.approx(RATE * WAY + lumps[0], rel=2e-3)
    # The slow ascent passed every row inside its band: 9 x 15 + 100, nothing above.
    assert int(run.t.ladder.h[0]) == run.layout.K and rows == pytest.approx(9 * 15.0 + 100.0, abs=1e-3)


def test_a_hold_inside_the_band_beats_every_above_band_trajectory_of_the_same_duration():
    """(c) 0.2 s (12 control steps) held at T at row 11 pays the row's 15; any trajectory of the same 12 steps kept above
    the band (fixed, rising or random) pays nothing from the rows and nothing from the progress (row 11's 29.6 cm are beyond
    the whole way), never the row's 15."""
    hold = Scripted("11")
    held = sum(hold.step(T)["total"] for _ in range(12))
    assert held >= 15.0 - 1e-3
    g = torch.Generator().manual_seed(1)
    band = hold.t._ladder_table.window_goal_position_m[hold.layout.lift_row - 1].item()
    for trial in range(20):
        run = Scripted("11")
        heights = (T + band + 0.001 + 0.12 * torch.rand(12, generator=g)).tolist()
        if trial % 3 == 0:
            heights = sorted(heights)
        rewards = [run.step(z) for z in heights]
        total = sum(r["total"] for r in rewards)
        assert all(r["rows"] == 0.0 for r in rewards) and total < held, (trial, total)

"""Test helpers that put a task state or a lift state at a ladder row directly (the episode start binds the row from the
geometry, task_state.start_ladder; a test of a row's rules wants it fixed)."""
import torch

from manipulation.tasks.kestrel.task.course.ladder import FINAL_STAGE_TICK, TICKS_PER_LEVEL


def bind_row(tracker, ids, k) -> None:
    """Bind ``tracker``'s environments ``ids`` at row id ``k`` (rows 1 .. k - 1 confirmed, nothing paid), as a restore at
    donor h = k - 1 would."""
    rows = torch.arange(len(tracker.ladder.h))[ids]
    row = torch.as_tensor(k, dtype=torch.long).to(tracker.ladder.h.device).expand(len(rows))
    tracker.ladder.h[rows] = row - 1
    tracker.ladder.h0[rows] = row - 1
    tracker.bind_row(rows)


def row_of_level(level, layout) -> torch.Tensor:
    """Layout T's row id of an old course level: band b = round(9 level) + 1 at levels through 1 (band 10), then 11 and
    12 - bands 1 .. 9 the phase-B rows "B1" .. "B9" (palm and pads at band b), band 10 the final hold "B10", band 11 the
    first lift row "11" and band 12 the strict row "12"."""
    names = [row.name for row in layout.rows]
    ids = torch.tensor([names.index(name) + 1 for name in (*(f"B{j}" for j in range(1, 11)), "11", "12")])
    level = torch.as_tensor(level, dtype=torch.float64)
    geometric = torch.round(level.clamp(0.0, 1.0) * 9).long() + 1
    final = torch.where(level * TICKS_PER_LEVEL > FINAL_STAGE_TICK + 512, 12, 11)
    band = torch.where(level > 1.0 + 1e-6, final, geometric)
    return ids[band - 1]


def bind_level(tracker, ids, level) -> None:
    """bind_row at layout T's row of the old course ``level``."""
    bind_row(tracker, ids, row_of_level(level, tracker.ladder.layout))


def lift_band(lift, ids, active, strict=None) -> None:
    """The lift state's row flags (the lift / strict rows: ``active``; the strict row: ``strict``)."""
    lift.active[ids] = active
    lift.strict[ids] = False if strict is None else strict


def shifted(gap, turn=0.0) -> torch.Tensor:
    """LiftState.update's ``goal_error`` (N, 2) of an object ``gap`` (N,) [m] off its goal along one axis and ``turn`` [rad]
    off its orientation."""
    return torch.stack((gap.abs(), torch.as_tensor(turn, dtype=gap.dtype, device=gap.device).expand_as(gap)), -1)


def goal_band(position, rotation=float("inf"), n=1) -> torch.Tensor:
    """LiftState.update's ``window_goal_band`` (N, 2): ``position`` [m] and ``rotation`` [rad] in every environment."""
    return torch.tensor([position, rotation], dtype=torch.float32).expand(n, 2)

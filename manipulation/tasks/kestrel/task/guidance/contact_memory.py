"""The contact memory.

Physical S2 (any two fingers loaded) held for 0.2 s qualifies the memory; a gap shorter than GRACE_S keeps it, at
GRACE_S it expires; re-acquiring S2 for 0.2 s restores it. It runs on every live safe tick of the episode, is cleared on
every reset and restore (the continuation pool never stores it) and never substitutes for current physical S2 in
success.

On the coupled rows (ladder.LadderRow.coupled: B1 .. B10) the palm's and the fingers' progress payments are multiplied
by BACKGROUND + (1 - BACKGROUND) q (best_progress.py). The value of the memory is also the contact hold's quantity,
except while A0 is the current row. The critic alone reads the memory (CRITIC_COLUMNS).
"""
from __future__ import annotations

import math

import torch

from manipulation.tensor_rows import fill_rows, row_index

HOLD_S = 0.2
GRACE_S = 1.0
# The non-contact share of the geometry potential on the coupled rows ("1:9").
BACKGROUND = 0.1
CRITIC_COLUMNS = ("possession", "qualified", "hold_fraction", "missing_fraction")
CONTRACT = {"kind": "contact_qualified_memory", "hold_s": HOLD_S, "grace_s": GRACE_S,
            "active": "every_row_from_row_0_live_safe_ticks_the_whole_episode",
            "reset": "every_reset_and_restore_never_pooled",
            "coupled": "the_ladder_rows_with_the_coupled_flag", "geometry": "background_plus_qualified_share",
            "background": BACKGROUND, "contact_column": "gated_memory_potential_full_through_the_grace",
            "terminal": "contact_kept_with_current_S2_released_qualified_geometry_background_only",
            "critic": list(CRITIC_COLUMNS)}


def _ticks(duration_s: float, physics_dt: float) -> int:
    steps = round(duration_s / physics_dt)
    if steps < 1 or abs(steps * physics_dt - duration_s) > 1e-8:
        raise ValueError("Contact memory durations must be whole physics ticks")
    return steps


class ContactMemory:

    def __init__(self, num_envs: int, device, physics_dt: float) -> None:
        if not math.isfinite(physics_dt) or physics_dt <= 0.0:
            raise ValueError("physics_dt must be positive and finite")
        self.hold_ticks = _ticks(HOLD_S, physics_dt)
        self.grace_ticks = _ticks(GRACE_S, physics_dt)
        self.s2_run = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.missing_s2 = torch.zeros_like(self.s2_run)
        self.qualified = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.ever_qualified = torch.zeros_like(self.qualified)

    def reset_rows(self) -> list:
        """The (buffer, value) row fills of a reset (the tracker's reset writes them in one launch)."""
        return [(value, 0) for value in (self.s2_run, self.missing_s2, self.qualified, self.ever_qualified)]

    def reset(self, ids) -> None:
        ids = row_index(ids)
        for buffer, value in self.reset_rows():
            fill_rows(buffer, ids, value)

    @torch.no_grad()
    def update(self, *, s2: torch.Tensor, safe: torch.Tensor, running: torch.Tensor) -> None:
        """One physics tick, before this tick's potential (every row)."""
        observe = running & safe
        contact = observe & s2
        run = torch.where(contact, (self.s2_run + 1).clamp_max(self.hold_ticks), 0)
        missing = torch.where(observe & self.ever_qualified & ~s2, self.missing_s2 + 1, 0)
        self.s2_run.copy_(torch.where(running, run, self.s2_run))
        self.missing_s2.copy_(torch.where(running, missing, self.missing_s2))
        expired = running & self.qualified & (self.missing_s2 >= self.grace_ticks)
        qualified = observe & ((self.qualified & ~expired) | (self.s2_run >= self.hold_ticks))
        self.qualified.copy_(torch.where(running, qualified, self.qualified))
        self.ever_qualified |= self.qualified

    def potential(self, ids=slice(None)) -> torch.Tensor:
        """1 once qualified (also through the grace), else the current S2 run's share of the hold."""
        return torch.where(self.qualified[ids], 1.0, self.s2_run[ids].float() / self.hold_ticks)

    def observation(self, s2: torch.Tensor) -> torch.Tensor:
        return torch.stack((s2.float(), self.qualified.float(), self.s2_run.float() / self.hold_ticks,
                            (self.missing_s2.float() / self.grace_ticks).clamp_max(1.0)), -1)


def geometry_factor(coupled: torch.Tensor, qualified: torch.Tensor) -> torch.Tensor:
    """The geometry potential's factor: BACKGROUND + (1 - BACKGROUND) q on the coupled rows, 1 elsewhere."""
    return torch.where(coupled, BACKGROUND + (1.0 - BACKGROUND) * qualified.float(), 1.0)


__all__ = ["BACKGROUND", "CONTRACT", "CRITIC_COLUMNS", "ContactMemory", "GRACE_S", "HOLD_S", "geometry_factor"]

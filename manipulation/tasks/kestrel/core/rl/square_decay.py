# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""The square decay of the network's weights: W <- W * (1 - kappa * (rate / r0)^2) for every optimizer step, r0 a weight's rms at
the start (KestrelPPO.configure_*_square_decay).

The factor of one step is 1 - 1e-5 to 1 - 1e-8, and the float32 numbers next to 1 are 6e-8 apart: multiplied at every step, a small
decay is lost and a larger one is off by several percent. So the shrink is summed in float64 and the weights are multiplied once it
has reached ``SMALLEST_SHRINK``; what the rounding of that factor adds or leaves out stays in the sum. A weight is at most
``SMALLEST_SHRINK`` of itself away from the exact decay."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

SMALLEST_SHRINK = 2.0 ** -18


class SquareDecay:
    """The decayed weights by optimizer group and by kappa / r0^2; ``step`` is the optimizer's hook before every step. The sums are
    the group's option ``pending_shrink``, by kappa / r0^2, so they are saved and loaded with the optimizer. Every rank has the same
    rates and so the same factors. No host read."""

    def __init__(self) -> None:
        self._weights: dict[str, dict[float, list[Tensor]]] = {}

    def add(self, group: str, weight: Tensor, per_rate: float) -> None:
        """``weight`` (or a part of one, as a view) of the optimizer's group ``group`` shrinks by ``per_rate`` * rate^2 a step."""
        self._weights.setdefault(group, {}).setdefault(float(per_rate), []).append(weight.detach())

    @torch.no_grad()
    def step(self, optimizer: torch.optim.Optimizer, args=None, kwargs=None) -> None:
        for group in optimizer.param_groups:
            if group["name"] not in self._weights:
                continue
            before, pending, weights, factors = group.get("pending_shrink", {}), {}, [], []
            for per_rate, members in self._weights[group["name"]].items():
                shrink = before.get(per_rate, 0.0) - math.log1p(-per_rate * group["lr"] ** 2)
                if shrink >= SMALLEST_SHRINK:
                    factor = float(np.float32(math.exp(-shrink)))
                    weights += members
                    factors += [factor] * len(members)
                    shrink += math.log(factor)
                pending[per_rate] = shrink
            group["pending_shrink"] = pending
            if weights:
                torch._foreach_mul_(weights, factors)

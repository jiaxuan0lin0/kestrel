# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Which parameters of a network the square decay shrinks, and which not (KestrelPPO.configure_token_square_decay).

Adam changes a weight by about the learning rate whatever its size, so a matrix that grows is changed by ever less of itself. The
decay lets every matrix come to rest at a multiple of its own size at the start. A new parameter must be put into one of the
classes below; tests/kestrel/core/test_token_square_decay.py finds the ones in none."""

from __future__ import annotations

import math
import re

import torch
from torch import Tensor, nn

# Of the modules ``entity_tokens`` and ``surface_tokens``: matrices, and the learned queries and codes that start small and grow.
TOKEN_DECAYED = (
    r"entity_tokens\.(column_weight|keypoint_weight)",
    r"entity_tokens\.layers\.\d+\.(query_key_value|surface_key_value|attention_out|mlp_in|mlp_out)\.weight",
    r"entity_tokens\.fusion\.(mlp_in|mlp_out)\.weight",
    r"surface_tokens\.(patch_in|patch_out|patch_key|patch_value|patch_projection|join)\.weight",
    r"surface_tokens\.(now|target)\.(token_in|token_out|query|key|value|output_projection)\.weight",
    r"surface_tokens\.(now|target)\.(keypoint_query|level_embedding)",
)
# Decayed by the other square decays: the memories, the heads, the tokens' readout, the split head.
DECAYED_ELSEWHERE = (
    r"lstm\.(\d+\.)?weight_(ih|hh)_l\d+",
    r"mlp\.0\.linear\.weight",
    r"mlp\.\d+\.(gate|up|down)\.weight",
    r"entity_tokens\.project\.weight",
    r"split_head\.net\.(0|3|6)\.weight",
)
# Never decayed. One number per channel (bias, norm, LayerScale) and the exploration std are what they do: smaller is another
# function, not the same one learned faster. The output layer's size is the size of the action and of the value. The other learned
# vectors start at 0.5 to 1, hardly change, and would only be pulled to 0.
NOT_DECAYED = (
    r".*bias(_(ih|hh)_l\d+)?",
    r"(.*\.)?[a-z_]*norm\.weight",
    r"split_head\.net\.(1|4)\.weight",
    r"entity_tokens\.(layers\.\d+|fusion)\.(attention|mlp)_scale",
    r"(block_log_std|distribution\.log_std_param)",
    r"mlp\.3\.weight",
    r"(block_embedding|surface_tokens\.(patch_query|point_embedding))",
)


def decay_class(name: str) -> str | None:
    """The class of a network's parameter ``name``: "token", "elsewhere", "none"; None for one that nobody has decided on."""
    classes = {"token": TOKEN_DECAYED, "elsewhere": DECAYED_ELSEWHERE, "none": NOT_DECAYED}
    found = [kind for kind, patterns in classes.items() if any(re.fullmatch(pattern, name) for pattern in patterns)]
    return found[0] if len(found) == 1 else None


def token_decay_sizes(model: nn.Module) -> dict[str, float | Tensor]:
    """The rms at the start of every parameter that the token decay shrinks, by name: of a Linear's uniform initialization
    1 / sqrt(3 inputs), of the tokens' joint matrices the same for each token's own number of inputs (tokens, 1, 1), of the small
    learned vectors their std."""
    sizes: dict[str, float | Tensor] = {}
    for name, parameter in model.named_parameters():
        if decay_class(name) != "token":
            continue
        if name.startswith("entity_tokens.") and name.endswith(("column_weight", "keypoint_weight")):
            tokens = model.entity_tokens
            rows = tokens.inputs_per_token[:len(parameter), None, None]
            sizes[name] = (3.0 * rows).rsqrt()
        elif name.endswith((".keypoint_query", ".level_embedding")):
            sizes[name] = model.get_submodule(name.rpartition(".")[0]).embedding_init_std
        else:
            sizes[name] = 1.0 / math.sqrt(3.0 * parameter.shape[1])
    return sizes


class TokenSquareDecay:
    """W <- W * (1 - kappa * (rate / size at the start)^2) for one network's ``token_decay_sizes``, in place. Without other
    forces than Adam's a weight rests at sqrt(c / (2 kappa)) of its start whatever the rate, c being how fast it grows."""

    def __init__(self, model: nn.Module, kappa: float) -> None:
        self.kappa = float(kappa)
        self.sizes = token_decay_sizes(model)
        parameters = dict(model.named_parameters())
        plain = [name for name, size in self.sizes.items() if not isinstance(size, Tensor)]
        self._weights = [parameters[name] for name in plain]
        self._per_rate = [self.kappa / self.sizes[name] ** 2 for name in plain]
        self._rows = [(parameters[name], self.kappa / size.to(parameters[name]) ** 2)
                      for name, size in self.sizes.items() if isinstance(size, Tensor)]

    @torch.no_grad()
    def shrink(self, rate: float) -> None:
        torch._foreach_mul_(self._weights, [1.0 - per_rate * rate ** 2 for per_rate in self._per_rate])
        for weight, per_rate in self._rows:
            weight.mul_(1.0 - per_rate * rate ** 2)

    def contract(self) -> dict:
        return {"kappa": self.kappa, "parameters": sorted(self.sizes)}

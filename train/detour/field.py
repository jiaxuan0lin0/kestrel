"""The detour field: how much farther than a straight line every chain node has to travel to a target grasp.

    e = field(nodes, target row)      (B, 24) metres, zero at the target

An object-specific layer estimates the clearance of the hand's 68 chain balls from the object, now and a little way
ahead. A shared trunk turns it, the node positions and a code of the target into e. The field is a deterministic flow:
the trunk refines a sample in 6 Euler steps that start from zero.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

CHAIN_BALLS = 68
NODES = 24
EULER_STEPS = 6
TABLES = ("ball_radius", "ball_weights", "ball_finger", "finger_mean", "target_allowance", "target_nodes",
          "target_object", "target_features")


class ObjectClearance(nn.Module):
    """One small network per object: (point, direction) to the smallest distance on the way ahead, in metres."""

    def __init__(self, objects: int, width: int = 24):
        super().__init__()
        self.weights = nn.ParameterList()
        sizes = [6, width, width, width, 1]
        for a, b in zip(sizes, sizes[1:]):
            self.weights.append(nn.Parameter(torch.randn(objects, a, b) * (1.6 / math.sqrt(a))))
            self.weights.append(nn.Parameter(torch.randn(objects, 1, b) * 0.3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (objects, points, 6)."""
        y = x / 0.08
        for j in range(0, 8, 2):
            y = torch.baddbmm(self.weights[j + 1], y, self.weights[j])
            if j < 6:
                y = F.silu(y)
        return y[..., 0] * 0.035


class DetourField(nn.Module):
    """Stem 298 -> 1024 -> 640, two pre-LN residual blocks, one output per node. A second code of the target scales and
    shifts three hidden layers (FiLM). Both codes are computed once per target."""

    def __init__(self, inputs: dict[str, torch.Tensor], clearance: list[torch.Tensor], stem: int = 1024,
                 width: int = 640, code: int = 256):
        super().__init__()
        for name in TABLES:
            self.register_buffer(name, inputs[name], persistent=False)
        features = self.target_features.shape[1]
        self.encoder = nn.Sequential(nn.Linear(features, 128), nn.SiLU(), nn.Linear(128, 64), nn.LayerNorm(64))
        self.film_encoder = nn.Sequential(nn.Linear(features, code), nn.SiLU(), nn.Linear(code, code), nn.SiLU())
        self.clearance = nn.ParameterList([nn.Parameter(p.detach().clone()) for p in clearance])
        # Input: 72 node coordinates, distance, code 64, clearance 2 x 68; then the sample 24 and the flow time.
        self.state_size = 3 * NODES + 1 + 64 + 2 * CHAIN_BALLS
        self.stem = nn.Linear(self.state_size + NODES + 1, stem)
        self.down = nn.Linear(stem, width)
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(2)])
        self.widen = nn.ModuleList([nn.Linear(width, width) for _ in range(2)])
        self.narrow = nn.ModuleList([nn.Linear(width, width) for _ in range(2)])
        self.last_norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, NODES)
        self.film = nn.ModuleList([nn.Linear(code, 2 * width) for _ in range(3)])
        for layer in self.film:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def codes(self) -> torch.Tensor:
        """Per target the trunk's code (64) and the FiLM code (256)."""
        return torch.cat((self.encoder(self.target_features), self.film_encoder(self.target_features)), 1)

    def clearances(self, x, distance, square, target) -> torch.Tensor:
        """Per chain ball how far it would be inside the object, as tanh and softplus (B, 136). Near the target every
        ball may be as deep as it is in the target grasp."""
        obj = self.target_object.index_select(0, target)
        points = torch.cat((self.target_nodes.index_select(0, target) + x,
                            x * (0.064 / (distance + 0.008))[:, :, None]), 2)
        a = (self.ball_weights.index_select(0, obj) @ points) / 0.08
        for j in range(4):
            a = torch.baddbmm(self.clearance[2 * j + 1].index_select(0, obj), a,
                              self.clearance[2 * j].index_select(0, obj))
            if j < 3:
                a = F.silu(a)
        finger_distance = (square @ self.finger_mean + 1.0e-14).sqrt().index_select(1, self.ball_finger)
        limit = (self.ball_radius.index_select(0, obj)
                 - (1 - finger_distance / 0.015).relu() * self.target_allowance.index_select(0, target)
                 + 0.006 * (distance / 0.04).clamp(0, 1))
        gap = (limit - a.reshape(-1, CHAIN_BALLS) * 0.035) / 0.025
        return torch.cat((gap.tanh(), F.softplus(5 * gap) / 5), 1)

    def state(self, x, target, codes) -> tuple:
        """What does not change between Euler steps. x (B, 24, 3) nodes minus the target's nodes, codes (B, 320)."""
        square = x.square().sum(2)
        distance = (square.mean(1, keepdim=True) + 1.0e-14).sqrt()
        geometry = self.clearances(x, distance, square, target)
        inputs = torch.cat(((x / (distance[:, :, None] + 0.012)).flatten(1), torch.log1p(100 * distance), codes[:, :64],
                            geometry), 1)
        film = [layer(codes[:, 64:]).chunk(2, 1) for layer in self.film]
        return (inputs, distance, (square + 1.0e-14).sqrt(), [1 + scale for scale, _ in film],
                [shift for _, shift in film])

    def trunk(self, hidden: torch.Tensor, state: tuple) -> torch.Tensor:
        """The detours from the stem's linear output."""
        _, distance, straight, scale, shift = state
        h = F.silu(self.down(F.silu(hidden)) * scale[0] + shift[0])
        for j in range(2):
            h = h + self.narrow[j](F.silu(self.widen[j](self.norms[j](h)) * scale[j + 1] + shift[j + 1]))
        raw = self.head(self.last_norm(h))
        return F.softplus(raw - 2.6) * (distance - 1.0e-7) + 0.5 * (straight - distance).square() / distance

    def endpoint(self, state: tuple, sample: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        """The detours predicted from a sample (B, 24) at a flow time (B, 1)."""
        return self.trunk(self.stem(torch.cat((state[0], sample, time), 1)), state)

    def flow(self, state: tuple) -> torch.Tensor:
        """The field's value: the Euler steps from zero, differentiable through all of them."""
        sample = torch.zeros(len(state[0]), NODES, device=state[0].device)
        time = sample[:, :1]
        for j in range(EULER_STEPS):
            detour = self.endpoint(state, sample, time + j / EULER_STEPS)
            if j != EULER_STEPS - 1:
                sample = torch.lerp(sample, detour / (state[1] + 0.01), 1.0 / (EULER_STEPS - j))
        return detour


class ExportedField(nn.Module):
    """forward(nodes (B, 24, 3) in the object frame [m], rows (B,) target rows, noise (B, 24)) -> detours (B, 24) [m].
    The training environment passes a noise; this field does not use it. The codes are stored, and the part of the stem
    that does not change between the Euler steps is computed once."""

    def __init__(self, field: DetourField):
        super().__init__()
        self.field = field
        with torch.no_grad():
            self.register_buffer("codes", field.codes().clone())
            split = field.state_size
            self.register_buffer("stem_state", field.stem.weight[:, :split].detach().clone())
            self.register_buffer("stem_step", field.stem.weight[:, split:].detach().clone())
            self.register_buffer("stem_bias", field.stem.bias.detach().clone())

    def forward(self, nodes: torch.Tensor, rows: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        state = self.field.state(nodes - self.field.target_nodes.index_select(0, rows), rows,
                                 self.codes.index_select(0, rows))
        base = F.linear(state[0], self.stem_state, self.stem_bias)
        sample = torch.zeros_like(state[2])
        time = sample[:, :1]
        detour = sample
        for j in range(EULER_STEPS):
            step = F.linear(torch.cat((sample, time + j / EULER_STEPS), 1), self.stem_step)
            detour = self.field.trunk(base + step, state)
            if j != EULER_STEPS - 1:
                sample = torch.lerp(sample, detour / (state[1] + 0.01), 1.0 / (EULER_STEPS - j))
        return detour

"""Hands around an object from which a route to each target grasp is planned.

Per target grasp:
    hover  the reset of the training: the palm above the table, tilted and turned, the object in one of its resting
           poses anywhere on the table
    B      backed off from the target by 2 to 15 cm, turned by up to 30 degrees, the fingers partly open
    A      between such a hand and the target: first the palm arrives, then the fingers close, with noise
Hands that touch the object are dropped; the rest is pushed out to a small clearance.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .hand_model import Grasp, HandKinematics

SEED = 176231
HOVER_STARTS = 128  # per target grasp, over its resting poses
BACKED_OFF_STARTS = 40  # per target grasp and kind (B, A)


def unit_vectors(n: int, g: torch.Generator, device) -> torch.Tensor:
    v = torch.randn(n, 3, generator=g, device=device)
    return v / torch.linalg.norm(v, dim=-1, keepdim=True)


def log_uniform(n: int, low: float, high: float, g: torch.Generator, device) -> torch.Tensor:
    return torch.exp(math.log(low) + (math.log(high) - math.log(low)) * torch.rand(n, generator=g, device=device))


def backed_off(kin: HandKinematics, grasp: Grasp, n: int, g: torch.Generator, cone_deg: float = 70.0) -> torch.Tensor:
    device = kin.device
    away = -grasp.rotation[:, 2]
    directions = []
    while sum(len(u) for u in directions) < n:
        u = unit_vectors(4 * n, g, device)
        directions.append(u[(u @ away) >= math.cos(math.radians(cone_deg))])
    direction = torch.cat(directions)[:n]
    distance = 0.02 + 0.13 * torch.rand(n, generator=g, device=device)
    q = grasp.hand.expand(n, -1).clone()
    q[:, :3] += distance[:, None] * direction
    q[:, 3:6] = unit_vectors(n, g, device) * (math.radians(30.0) * torch.rand(n, 1, generator=g, device=device))
    # Every flexion joint opened by the same share of its way to the lower limit.
    share = 0.9 * torch.rand(n, generator=g, device=device)
    opened = grasp.joints[None] + torch.where(kin.flexes[None], share[:, None] * (kin.lower - grasp.joints)[None],
                                              torch.zeros_like(grasp.joints)[None])
    q[:, 6:] = opened + 0.05 * torch.randn(n, 22, generator=g, device=device)
    return q


def approaching(grasp: Grasp, away: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    n, device = len(away), away.device
    progress = torch.rand(n, generator=g, device=device)
    palm = torch.clamp(progress / 0.5, max=1.0)[:, None]
    fingers = torch.clamp((progress - 0.5) / 0.5, min=0.0)[:, None]
    q = away.clone()
    q[:, :6] = (1 - palm) * away[:, :6] + palm * grasp.hand[:, :6]
    q[:, 6:] = (1 - fingers) * away[:, 6:] + fingers * grasp.hand[:, 6:]
    size = log_uniform(n, 0.001, 0.01, g, device)[:, None]
    out = q.clone()
    out[:, :3] += size * torch.randn(n, 3, generator=g, device=device)
    out[:, 3:6] += (size / 0.01) * math.radians(3.0) * torch.randn(n, 3, generator=g, device=device)
    out[:, 6:] += (size / 0.01) * 0.06 * torch.randn(n, 22, generator=g, device=device)
    return out


def palm_axes(kin: HandKinematics) -> tuple[torch.Tensor, torch.Tensor]:
    """(finger direction, direction the palm faces) in the palm frame, from an open and a slightly closed hand."""
    q = torch.zeros(2, 28, device=kin.device)
    q[1, 6:] = torch.where(kin.flexes, torch.full_like(kin.lower, 0.5), torch.zeros_like(kin.lower))
    points = kin.link_points(kin.clamp(q), torch.eye(3, device=kin.device))[0]
    distal = [k for k, node in enumerate(kin.node_info) if node["segment"] == "DP" and node["finger"] != "thumb"]
    tip, closed = points[0, distal].mean(0), points[1, distal].mean(0)
    along = tip / torch.linalg.norm(tip)
    facing = closed - tip
    facing = facing - (facing @ along) * along
    return along, facing / torch.linalg.norm(facing)


def hovering(kin: HandKinematics, grasp: Grasp, n: int, rest_quaternion, rest_height: float, top_height: float,
             g: torch.Generator) -> torch.Tensor:
    """The training's hover resets as hands in the object frame (open hand, joints zero)."""
    rng = np.random.default_rng(int(torch.randint(1 << 30, (1,), generator=g, device=kin.device)))
    along, facing = (a.cpu().numpy().astype(np.float64) for a in palm_axes(kin))
    palm_frame = np.stack([along, np.cross(along, facing), facing], 1)
    home = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]) @ palm_frame.T  # fingers ahead, palm down
    u = rng.random((n, 6))
    zero = np.zeros(n)
    axis = np.stack([np.cos(2 * np.pi * u[:, 0]), np.sin(2 * np.pi * u[:, 0]), zero], -1)
    tilt = np.arccos(1.0 - u[:, 1] * (1.0 - math.cos(math.radians(30.0))))
    turn = (Rotation.from_rotvec(np.stack([zero, zero, (2 * u[:, 2] - 1) * math.radians(60.0)], -1))
            * Rotation.from_rotvec(axis * tilt[:, None]))
    palm_rotation = turn.as_matrix() @ home
    height = np.maximum(0.15 + 0.25 * u[:, 5], top_height + 0.05 + 0.10)
    palm = np.stack([-0.25 + 0.40 * u[:, 3], -0.25 + 0.50 * u[:, 4], height], -1)
    yaw = Rotation.from_rotvec(np.stack([zero, zero, rng.uniform(-np.pi, np.pi, n)], -1))
    object_rotation = (yaw * Rotation.from_quat(rest_quaternion)).as_matrix()
    position = np.stack([rng.uniform(-0.10, 0.10, n), rng.uniform(-0.15, 0.15, n), np.full(n, rest_height)], -1)
    # Into the object frame.
    palm_rotation = np.einsum("nji,njk->nik", object_rotation, palm_rotation)
    palm = np.einsum("nji,nj->ni", object_rotation, palm - position)
    target = grasp.rotation.cpu().numpy().astype(np.float64)
    turn = Rotation.from_matrix(np.einsum("ji,njk->nik", target, palm_rotation)).as_rotvec()
    q = torch.zeros(n, 28, device=kin.device)
    q[:, :3] = torch.as_tensor(palm, device=kin.device, dtype=torch.float32)
    q[:, 3:6] = torch.as_tensor(turn, device=kin.device, dtype=torch.float32)
    return q


def sample_starts(kin: HandKinematics, grasp: Grasp, rests: list[tuple], g: torch.Generator
                  ) -> tuple[torch.Tensor, list[str]]:
    """Start hands (N, 28) of one target grasp and their kinds."""
    hands, kinds = [], []
    for i, rest in enumerate(rests):
        n = HOVER_STARTS // len(rests) + (1 if i < HOVER_STARTS % len(rests) else 0)
        if n:
            hands.append(hovering(kin, grasp, n, *rest, g))
            kinds += ["hover"] * n
    hands.append(backed_off(kin, grasp, BACKED_OFF_STARTS, g))
    kinds += ["B"] * BACKED_OFF_STARTS
    hands.append(approaching(grasp, backed_off(kin, grasp, BACKED_OFF_STARTS, g), g))
    kinds += ["A"] * BACKED_OFF_STARTS
    return kin.clamp(torch.cat(hands)), kinds

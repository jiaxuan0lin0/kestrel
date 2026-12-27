"""Collision-free routes from a hand's start to its target grasp, by a series of proposals of rising cost.

    direct     the straight line, pushed out of the object and shortened
    bridge     enter the nearby part of a route that is already accepted for the same grasp
    arc        palm arcs in 146 directions, five ways of timing the fingers
    link       go to the start of an accepted route of the same grasp and follow it
    clearance  the best rejected arc and link routes again, with four larger clearances

Every proposal is relaxed with the hull balls in the world and measured; the caller replays the measured ones with the
exact hulls and keeps the first that passes.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .paths import (POSES, cost, measure, pin_ends, relax, remaining_length, resample, straight, tighten, unit)
from .world import World

ARC_DIRECTIONS = 144
LIBRARY_ROUTES = 32  # accepted routes per grasp that bridge and link may use
CLEARANCES = (0.0038, 0.005, 0.0065, 0.008)


def optimize(world: World, paths: torch.Tensor) -> torch.Tensor:
    """Relax every path of (B, N, 97, 28) with a wide and then a narrow clearance."""
    row = torch.arange(len(paths), device=world.device).repeat_interleave(paths.size(1))
    some = world.rows(row)
    x = relax(some, pin_ends(some, paths.flatten(0, 1).contiguous()), 78, 0.0038, 10.0)
    x = pin_ends(some, resample(x, some.scale))
    return relax(some, x, 48, 0.0024, 3.0).detach().view_as(paths)


@torch.no_grad()
def cheapest(world: World, paths: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``count`` paths of (B, N, 97, 28) with the lowest cost and their places in N."""
    row = torch.arange(len(paths), device=world.device)
    some = world.rows(row.repeat_interleave(paths.size(1)))
    price = cost(some, paths.flatten(0, 1)).view(len(paths), paths.size(1))
    index = price.topk(count, largest=False).indices
    return paths[row[:, None], index], index


@torch.no_grad()
def arcs(world: World, tried: torch.Tensor) -> torch.Tensor:
    """25 palm arcs per hand: around the path already ``tried`` and around the straight line with four timings."""
    batch, device = len(tried), world.device
    i = torch.arange(ARC_DIRECTIONS, device=device) + 0.5
    z = 1 - 2 * i / ARC_DIRECTIONS
    a = i * (math.pi * (3 - 5**0.5))
    sphere = torch.stack([(1 - z * z).sqrt() * a.cos(), (1 - z * z).sqrt() * a.sin(), z], 1)
    axis = unit(world.goal[:, :3] - world.target_nodes.mean(1))
    direction = torch.cat([sphere[None].expand(batch, -1, 3), axis[:, None], -axis[:, None]], dim=1)
    u = torch.linspace(0, 1, 33, device=device)[None, None, :, None]
    start, goal = world.start[:, None, None], world.goal[:, None, None]

    def timed(rotation: torch.Tensor, joints: torch.Tensor) -> torch.Tensor:
        return torch.cat((line[..., :3], torch.lerp(start[..., 3:6], goal[..., 3:6], rotation),
                          torch.lerp(start[..., 6:], goal[..., 6:], joints)), dim=-1)

    line = torch.lerp(start, goal, u)
    families = ((tried[:, None, ::3], 0.095, 1),
                (line, 0.16, 1),
                (timed((u * 1.4).clamp_max(1), u**3), 0.205, 2),
                (timed(u**2, u**2), 0.18, 1),
                (timed((u * 2).clamp_max(1), (u * 1.5).clamp_max(1)), 0.17, 1))
    out = []
    for template, radius, shape in families:
        arc = radius * direction
        profile = (4 * u * (1 - u)) if shape == 1 else 6.75 * u**2 * (1 - u)
        score = []
        for chunk in arc.split(8, 1):
            seed = template + F.pad(chunk[:, :, None, :] * profile, (0, 25))
            depth = world.penetration(seed.flatten(1, 2))[3].view(batch, chunk.shape[1], 33, -1).amax(-1)
            hit = (depth[:, :, 1:-1] + 0.002).relu()
            score.append(hit.amax(2) + hit.sum(2) * 0.10)
        best = torch.cat(score, 1).topk(5, largest=False).indices
        shift = F.pad(arc[torch.arange(batch, device=device)[:, None], best][:, :, None, :] * profile, (0, 25))
        path = template + shift
        path[:, :, -1] = goal[:, :, 0]
        out.append(path)
    return resample(torch.cat(out, dim=1).flatten(0, 1), world.scale).reshape(batch, 25, POSES, 28)


class Library:
    """Accepted routes to bridge or link to, the same number for every grasp that has any."""

    def __init__(self, world: World, target_id: np.ndarray, accepted: np.ndarray, q: np.ndarray):
        index = np.flatnonzero(accepted)
        index = index[np.argsort(target_id[index], kind="stable")]
        self.targets, count = np.unique(target_id[index], return_counts=True)
        if not len(count):
            return
        spread = np.arange(LIBRARY_ROUTES) * count[:, None] // LIBRARY_ROUTES
        pick = index[((np.cumsum(count) - count)[:, None] + spread).flatten()]
        self.q = torch.as_tensor(q[pick], device=world.device)
        self.target_id = torch.as_tensor(target_id[pick], device=world.device)
        _, self.left = remaining_length(world.rows(torch.as_tensor(pick, device=world.device)), self.q)


@torch.no_grad()
def bridges(world: World, target_id: torch.Tensor, library: Library) -> torch.Tensor:
    """Straight from the start into an accepted route of the same grasp: the three shortest and the clearest entry,
    and the straight line to the target."""
    q, left = library.q, library.left
    batch, device = len(world), world.device
    entry = torch.arange(0, POSES, 8, device=device)
    distance = torch.cdist((world.start * world.scale)[None], q[:, entry].transpose(0, 1) * world.scale).transpose(0, 1)
    distance.masked_fill_(library.target_id[None, None] != target_id[:, None, None], 1.0e4)
    distance, route = distance.topk(8, largest=False)
    pose = entry[None, :, None].expand_as(route).flatten(1)
    route = route.flatten(1)
    to = q[route, pose]
    length = left[route, pose].mean(-1) + distance.flatten(1)
    u = torch.arange(1, 33, device=device) / 32.0
    peaks = []
    for chunk in to.split(16, 1):
        line = torch.lerp(world.start[:, None, None], chunk[:, :, None], u[None, None, :, None])
        depth = world.penetration(line.flatten(1, 2))[3].view(batch, chunk.shape[1], 32, -1)
        peaks.append(depth.amax((2, 3)))
    peak = torch.cat(peaks, 1)
    score = length + 30 * (peak + 0.00035).relu() + 1.5 * (peak > 0.00045)
    score, nearest = score.view(batch, -1, 8).min(2)
    i = score.topk(3, largest=False).indices
    clearest = (peak + length * 0.0001).argmin(1, keepdim=True)
    pick = torch.cat((i * 8 + nearest.gather(1, i), clearest), 1)
    route, pose = route.gather(1, pick).flatten(), pose.gather(1, pick).flatten()
    tail = q[route[:, None], (pose[:, None] + torch.arange(POSES, device=device)).clamp_max(POSES - 1)]
    start = world.start.repeat_interleave(4, 0)
    x = resample(torch.cat([start[:, None], tail], 1), world.scale)
    x[:, 0] = start
    return torch.cat((x.reshape(batch, 4, POSES, 28), straight(world)[:, None]), 1)


@torch.no_grad()
def links(world: World, target_id: torch.Tensor, library: Library) -> torch.Tensor:
    """To the start of 16 accepted routes of the same grasp, straight or in an outward arc, then along them."""
    batch, device = len(target_id), world.device
    distance = torch.cdist(world.start * world.scale, library.q[:, 0] * world.scale)
    distance.masked_fill_(target_id[:, None] != library.target_id[None], 1.0e6)
    index = distance.argsort(1)[:, ::2][:, :16]
    routes = library.q[index.flatten()]
    u = torch.linspace(0, 1, 49, device=device)[None, :, None]
    line = torch.lerp(world.start.repeat_interleave(16, 0)[:, None], routes[:, :1], u)
    lifted = line.clone()
    lifted[..., :3] += 0.13 * 4 * u * (1 - u) * unit(line[..., :3])
    x = torch.cat([torch.cat([z[:, :-1], routes], 1).view(batch, 16, -1, 28) for z in (line, lifted)], 1)
    x = resample(x.flatten(0, 1), world.scale).view(batch, 32, POSES, 28)
    x[:, :, 0] = world.start[:, None]
    x[:, :, -1] = world.goal[:, None]
    return x


@torch.no_grad()
def check(world: World, paths: torch.Tensor, rank: torch.Tensor) -> dict[str, torch.Tensor]:
    """Measure the paths (B, N, 97, 28) with the 68 balls: ``q``, ``rank`` and ``measure``'s results as (B, N)."""
    batch = len(paths)
    some = world.rows(torch.arange(batch, device=world.device).repeat_interleave(paths.size(1)))
    q = paths.flatten(0, 1)
    fixed = torch.equal(some.start, q[:, 0]) and torch.equal(some.goal, q[:, -1])
    if not (fixed and torch.isfinite(q).all() and torch.equal(some.clamp(q), q)):
        raise RuntimeError("the planner moved a start or a target, or left the joint limits")
    return dict(q=paths, rank=rank, **{k: v.view(batch, -1) for k, v in measure(some, q).items()})


def plan(world: World, hull_world: World, proposal: str, target_id: torch.Tensor, library: Library | None,
         seed: torch.Tensor | None) -> dict[str, torch.Tensor]:
    """The proposals of one kind for every row of ``world``, best first (``check``'s result).

    ``hull_world`` is ``world`` with the hull balls. ``seed``: for ``arc`` the path tried before (B, 97, 28), for
    ``clearance`` the rejected paths (B, N, 97, 28).
    """
    batch = len(world)
    if proposal == "direct":
        line = straight(world)
        pushed = relax(hull_world, line.clone(), 78, 0.0038, 10.0).detach()
        short = tighten(hull_world, pushed.clone(), 35, 0.0024).detach()
        paths, rank = cheapest(hull_world, torch.stack([line, pushed, short], 1), 3)
    elif proposal == "bridge":
        paths, rank = cheapest(hull_world, optimize(hull_world, bridges(hull_world, target_id, library)), 3)
    elif proposal == "arc":
        proposals = torch.cat((seed[:, None], arcs(hull_world, seed)), 1)
        paths, rank = cheapest(hull_world, torch.cat((seed[:, None], optimize(hull_world, proposals)), 1), 4)
    elif proposal == "link":
        x = links(hull_world, target_id, library)
        paths, rank = cheapest(hull_world, torch.cat((x, optimize(hull_world, x.clone())), 1), 8)
    elif proposal == "clearance":
        some = hull_world.rows(torch.arange(batch, device=world.device).repeat_interleave(seed.size(1)))
        paths = []
        for margin in CLEARANCES:
            p = relax(some, seed.flatten(0, 1).clone(), 113, margin, 4.0)
            paths.append(pin_ends(some, resample(p, some.scale)).detach().view_as(seed))
        paths = torch.cat(paths, 1)
        rank = torch.arange(paths.size(1), device=world.device)[None].expand(batch, -1)
    else:
        raise ValueError(proposal)
    return check(world, paths, rank)

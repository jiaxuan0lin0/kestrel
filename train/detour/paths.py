"""Hand paths of a fixed number of poses: resample, push out of the object, shorten, measure."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import kernels
from .world import World

POSES = 97
# A route is valid when, at 16 checks per segment, no ball is deeper than MAX_DEPTH, no ball moves more than MAX_STEP
# between checks, every node ends within MAX_END_GAP of the target and the policy could follow it in MAX_STEPS control
# steps.
MAX_DEPTH = 0.0005
MAX_STEP = 0.008
MAX_END_GAP = 0.004
MAX_STEPS = 600


def straight(world: World) -> torch.Tensor:
    u = torch.linspace(0, 1, POSES, device=world.device)[None, :, None]
    return torch.lerp(world.start[:, None], world.goal[:, None], u)


def resample(q: torch.Tensor, scale: torch.Tensor, poses: int = POSES) -> torch.Tensor:
    """The same path with poses at equal spacing (in ``scale``'s metric)."""
    length = (q.diff(dim=1) * scale).norm(dim=-1)
    s = torch.cat([length[:, :1] * 0, length.cumsum(1)], 1)
    wanted = s[:, -1:] * torch.linspace(0, 1, poses, device=q.device)[None]
    j = torch.searchsorted(s.contiguous(), wanted.contiguous()).clamp(1, q.size(1) - 1)
    row = torch.arange(len(q), device=q.device)[:, None]
    f = (wanted - s[row, j - 1]) / (s[row, j] - s[row, j - 1]).clamp_min(1.0e-10)
    return torch.lerp(q[row, j - 1], q[row, j], f[..., None].clamp(0, 1))


def pin_ends(world: World, q: torch.Tensor) -> torch.Tensor:
    q[:, 0] = world.start
    q[:, -1] = world.goal
    return q


def subdivide(q: torch.Tensor, parts: int) -> torch.Tensor:
    """Every segment cut into ``parts``."""
    u = torch.arange(parts, device=q.device)[None, None, :, None] / parts
    v = torch.lerp(q[:, :-1, None], q[:, 1:, None], u)
    return torch.cat([v.flatten(1, 2), q[:, -1:]], 1)


def _smoother(poses: int, stiffness: float, device) -> torch.Tensor:
    """The inverse of (1 + stiffness * second difference) over the free poses, unit diagonal."""
    eye = torch.eye(poses, device=device)
    side = torch.ones(poses - 1, device=device)
    second = 2 * eye - side.diag(1) - side.diag(-1)
    g = torch.linalg.inv_ex(eye + stiffness * second)[0]
    return g / g.diagonal()[:, None]


def _repulsion(distance, near, allowance, radius, margin):
    """0.5 * relu(depth + margin)^2 of every ball of every free pose: its gradient for the distance and for ``near``
    (the share of the contact allowance), and the relu."""
    batch, poses, _ = distance.shape
    raw = radius - distance
    push = ((raw - allowance[:, None] * near) + margin).relu()
    fixed = torch.arange(poses, device=distance.device) % (poses - 1) == 0
    push = push.masked_fill(fixed[None, :, None], 0.0)
    return -push, -push * allowance[:, None], push


def relax(world: World, q: torch.Tensor, steps: int, margin, stiffness: float) -> torch.Tensor:
    """Push the free poses of the paths out of the object, moving neighbouring poses along (the ends stay).

    margin: clearance wanted beyond the allowance, a number or (B, 1, 1); it shrinks to zero at the target.
    """
    poses = q.shape[1]
    smooth = _smoother(poses - 2, stiffness, q.device)
    momentum = 0
    with torch.no_grad():
        gap = (world.nodes(q) - world.target_nodes[:, None]).norm(dim=-1).amax(-1, keepdim=True)
        margin = margin * (gap / 0.012).clamp(max=1)
    repulsion = kernels.repulsion if q.is_cuda else _repulsion
    for i in range(steps):
        q.requires_grad_(True)
        _, centres, _, near = world.balls(q)
        distance = world.distance(centres)
        grad_distance, grad_near, push = repulsion(distance, near, world.allowance, world.radius, margin)
        grad, = torch.autograd.grad((distance, near), q, (grad_distance, grad_near))
        with torch.no_grad():
            # One step size for all hands: a unit direction per pose, scaled by its deepest ball, then smoothed.
            g = grad[:, 1:-1] / world.scale
            deepest = push[:, 1:-1].amax(-1, keepdim=True)
            g = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-9) * deepest.clamp_max(0.007)
            momentum = 0.25 * momentum + smooth @ g
            cap = 0.004 if i < steps * 0.68 else 0.001
            q = q.detach().clone()
            size = momentum.norm(dim=-1, keepdim=True).div(cap).clamp_min(1)
            q[:, 1:-1] -= momentum * ((0.48 / (stiffness**0.5 + 1)) / size) / world.scale
            q = world.clamp(q)
    return q


def tighten(world: World, q: torch.Tensor, steps: int, margin: float) -> torch.Tensor:
    """Shorten the paths of all nodes while keeping them out of the object."""
    smooth = _smoother(q.shape[1] - 2, 50.0, q.device)
    z = q.detach()
    momentum = 0.0
    for i in range(steps):
        z.requires_grad_(True)
        nodes, _, gap, depth = world.penetration(z)
        wanted = margin * (gap.amax(2).detach() / 0.010).clamp_max(1.0)
        hit = (depth[:, 1:-1] + wanted[:, 1:-1, None]).relu()
        length = (nodes.diff(dim=1).square().sum(3) + 1e-6).sqrt()
        late = i >= steps * 0.72
        loss = length.sum() * (0.000012 if late else 0.000055) + hit.square().sum() * 2.0
        grad, = torch.autograd.grad(loss, z)
        with torch.no_grad():
            g = grad[:, 1:-1] / world.scale
            g = g / (g.norm(dim=2, keepdim=True) / 0.003).clamp_min(1.0)
            momentum = 0.45 * momentum + smooth @ g
            cap = 0.0004 if late else 0.0018
            z = z.detach().clone()
            z[:, 1:-1] -= momentum / (momentum.norm(dim=-1, keepdim=True) / cap).clamp_min(1.0) / world.scale
            z = world.clamp(z)
    z = resample(z, world.scale)
    z[:, 0] = q[:, 0]
    z[:, -1] = q[:, -1]
    return relax(world, z, 18, margin, 3.0)


def remaining_length(world: World, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Nodes (B, K, 24, 3) of the paths and how far each node still travels from every pose to the target."""
    nodes = world.nodes(q)
    travel = nodes.diff(dim=1).norm(dim=3)
    end = (nodes[:, -1] - world.target_nodes).norm(dim=2)
    left = torch.cat([travel.flip(1).cumsum(1).flip(1), torch.zeros_like(travel[:, :1])], 1) + end[:, None]
    return nodes, left


@torch.no_grad()
def measure(world: World, q: torch.Tensor, parts: int = 16) -> dict[str, torch.Tensor]:
    """Depth, spacing, length and control steps of the paths, and whether they are valid (constants above)."""
    full = subdivide(q, parts)
    centres, depth, gap = [], [], []
    for chunk in full.split(90, 1):
        _, c, d, p = world.penetration(chunk)
        centres.append(c)
        depth.append(p.amax(2))
        gap.append(d.amax(2))
    centres, depth, gap = torch.cat(centres, 1), torch.cat(depth, 1), torch.cat(gap, 1)
    step = centres.diff(dim=1).norm(dim=-1).amax(2)
    # The policy's speed: 5 % of the farthest node's distance per control step, 1 to 4 mm, at most 0.08 rad.
    speed = (0.05 * gap[:, :-1]).clamp(0.001, 0.004)
    steps = torch.maximum(step / speed, full[:, :, 3:].diff(dim=1).abs().amax(2) / 0.08).sum(1)
    nodes, left = remaining_length(world, q)
    end = (nodes[:, -1] - world.target_nodes).norm(dim=-1)
    travel = nodes.diff(dim=1).norm(dim=3).sum(1) + end
    # No node can travel less than its straight line, at any pose.
    slack = left - (nodes - world.target_nodes[:, None]).norm(dim=-1)
    out = dict(depth=depth.amax(1), step=step.amax(1), steps=steps, end=end.amax(1), length=travel.mean(1),
               slack=slack.amin((1, 2)))
    out["valid"] = ((out["depth"] <= MAX_DEPTH) & (out["end"] < MAX_END_GAP) & (out["step"] <= MAX_STEP)
                    & (steps <= MAX_STEPS) & (out["slack"] >= -2.0e-6))
    return out


@torch.no_grad()
def cost(world: World, q: torch.Tensor) -> torch.Tensor:
    """A quick price of the paths (8 checks per segment): length, plus penalties for what ``measure`` would reject.
    ``world`` carries the hull balls; the first 68 balls count at every pose, the hull balls after the start."""
    main, hull, risk = [], [], []
    for chunk in subdivide(q, 8).split(72, dim=1):
        _, _, gap, depth = world.penetration(chunk)
        extra = depth[:, :, 68:].amax(2)
        main.append(depth[:, :, :68].amax(2))
        hull.append(extra)
        fade = (gap.amax(2) / 0.015).clamp_max(1.0)
        risk.append((extra + fade * 0.0015).relu())
    risk = torch.cat(risk, 1)[:, 1:].amax(1)
    nodes = world.nodes(q)
    flight = (world.ball_weights @ nodes).diff(dim=1).norm(dim=3).amax(2)
    gap = (nodes[:, :-1] - world.target_nodes[:, None]).norm(dim=3)
    speed = (0.05 * gap.amax(2)).clamp(0.001, 0.004)
    steps = torch.maximum(flight / speed, q[:, :, 3:].diff(dim=1).abs().amax(2) / 0.08).ceil().sum(1)
    end = (nodes[:, -1] - world.target_nodes).norm(dim=2)
    length = nodes.diff(dim=1).norm(dim=3).sum(1).mean(1) + end.mean(1)
    main, hull = torch.cat(main, 1).amax(1), torch.cat(hull, 1)[:, 1:].amax(1)
    return (length + 200 * (main > 0.00045) + 100 * (steps > 590) + 20 * (hull > 0.00045)
            + 40 * (main + 0.00005).relu() + 45 * risk + 300 * hull.relu())


def unit(v: torch.Tensor) -> torch.Tensor:
    return F.normalize(v, dim=-1)

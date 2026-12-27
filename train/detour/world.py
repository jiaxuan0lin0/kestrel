"""Paths of whole hands around one object: every pose's nodes, balls and penetration, for thousands of poses at once.

A path is (K, 28), a batch (B, K, 28). ``World`` holds one row per path: its start, its target grasp and the target's
contact allowances. The plain world checks the 68 balls that define a valid route; ``with_hull_balls`` adds balls fitted
into the simulator's collision hulls, which steer the planner clear of what the exact hull check will test afterwards.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F

from . import kernels
from .hand_model import CONTACT_MARGIN, FINGERS, GOAL_RAMP, NUM_NODES, HandKinematics, ObjectSdf, so3_exp

# How a path's length is measured: metres of palm travel, metres per radian of palm rotation and of a joint.
HAND_SCALE = [1.0] * 3 + [0.115] * 3 + [0.055] * 22


class HandTree:
    """The kinematic tree as matrices: all links of a pose at once, in three rounds of parent lookups."""

    def __init__(self, kin: HandKinematics):
        self.kin = kin
        device = kin.device
        eye, zero = torch.eye(3, device=device), torch.zeros(3, device=device)
        self.fixed_rotation = torch.stack([eye] + [step[2] for step in kin.steps])
        self.fixed_offset = torch.stack([zero] + [step[3] for step in kin.steps])
        self.axes = torch.stack([zero] + [step[4] if step[4] is not None else zero for step in kin.steps])
        self.joint_column = torch.as_tensor([6] + [6 + (step[5] or 0) for step in kin.steps], device=device)
        parents = np.array([0] + [step[0] for step in kin.steps])
        self.parent_rounds = []
        while parents.any():
            self.parent_rounds.append(torch.as_tensor(parents, device=device))
            parents = parents[parents]
        self.scale = torch.tensor(HAND_SCALE, device=device)
        links, offsets, node_finger = [], [], []
        for f, chain in enumerate(kin.chains):
            links += [chain.base_link] + kin.node_link[chain.points].tolist() + [chain.tip_link]
            offsets += [torch.zeros(1, 3, device=device), kin.node_offset[chain.points], chain.tip_offset.view(1, 3)]
            node_finger += [f] * len(chain.node_radius)
        self.node_links = torch.as_tensor(links, device=device)
        self.node_offsets = torch.cat(offsets)
        self.node_finger = torch.as_tensor(node_finger, device=device)
        # The mean over a finger's nodes, (nodes, fingers).
        self.finger_mean = F.one_hot(self.node_finger, len(FINGERS)).float()
        self.finger_mean = self.finger_mean / self.finger_mean.sum(0)

    def points(self, q: torch.Tensor, links: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        """Points on links in the palm frame, (B, K, 28) -> (B, K, points, 3)."""
        rotation = self.fixed_rotation @ so3_exp(q[..., self.joint_column, None] * self.axes)
        position = self.fixed_offset.expand(*q.shape[:2], -1, -1)
        for parent in self.parent_rounds:
            turn = rotation[:, :, parent]
            position = position[:, :, parent] + (turn @ position[..., None]).squeeze(-1)
            rotation = turn @ rotation
        return position[:, :, links] + (rotation[:, :, links] @ offsets[..., None]).squeeze(-1)


class World:
    """Paths around one object, one start and target grasp per row (module docstring)."""

    ROWS = ("start", "goal", "rotation", "target_nodes", "allowance")

    def __init__(self, tree: HandTree, sdf: ObjectSdf, *, start, goal, rotation, target_nodes, allowance,
                 ball_weights, ball_radius, ball_finger):
        self.tree, self.sdf = tree, sdf
        self.start, self.goal, self.rotation = start, goal, rotation  # hands, and the targets' palm rotations
        self.target_nodes = target_nodes  # (B, 24, 3)
        self.allowance = allowance  # (B, balls) penetration allowed at the target
        self.ball_weights = ball_weights  # (68, 24): ball centres from nodes
        self.radius, self.finger = ball_radius, ball_finger  # per ball
        self._use_points(tree.node_links, tree.node_offsets)

    def _use_points(self, links: torch.Tensor, offsets: torch.Tensor) -> None:
        self.links, self.offsets = links, offsets
        self.hand_points = kernels.HandPoints(self.tree, links, offsets) if links.is_cuda else None

    @property
    def scale(self) -> torch.Tensor:
        return self.tree.scale

    @property
    def device(self) -> torch.device:
        return self.start.device

    def __len__(self) -> int:
        return len(self.start)

    def rows(self, index) -> "World":
        out = copy.copy(self)
        for name in self.ROWS:
            setattr(out, name, getattr(self, name)[index])
        return out

    def with_hull_balls(self, balls: dict[str, np.ndarray]) -> "World":
        """This world with the hull balls (``hull_balls.py``) as further obstacles, each with its own allowance."""
        out = copy.copy(self)
        kin, device = self.tree.kin, self.device
        link = torch.as_tensor([kin.links.index(name) for name in balls["link"].tolist()], device=device)
        offset = torch.as_tensor(balls["offset"].astype(np.float32), device=device)
        radius = torch.as_tensor(balls["radius"].astype(np.float32), device=device)
        finger = torch.as_tensor([FINGERS.index(name.split("_")[1]) for name in balls["link"].tolist()], device=device)
        position, rotation = kin.fk(self.goal, self.rotation)
        centres = position[:, link] + (rotation[:, link] @ offset[..., None]).squeeze(-1)
        allowance = (radius - self.sdf(centres) + CONTACT_MARGIN).clamp_min(0)
        out.allowance = torch.cat([self.allowance, allowance], 1)
        out.radius = torch.cat([self.radius, radius])
        out.finger = torch.cat([self.finger, finger])
        out._use_points(torch.cat([self.links, link]), torch.cat([self.offsets, offset]))
        return out

    def clamp(self, q: torch.Tensor) -> torch.Tensor:
        return torch.cat((q[..., :6], q[..., 6:].clamp(self.tree.kin.lower, self.tree.kin.upper)), dim=-1)

    def _points(self, q: torch.Tensor) -> torch.Tensor:
        q = self.clamp(q)
        if self.hand_points is not None:
            points = self.hand_points(q)
        else:
            points = self.tree.points(q, self.links, self.offsets)
        palm = self.rotation[:, None] @ so3_exp(q[..., 3:6])
        return points @ palm.transpose(-1, -2) + q[..., None, :3]

    def nodes(self, q: torch.Tensor) -> torch.Tensor:
        """The 24 chain nodes (B, K, 24, 3) in the object frame."""
        return self._points(q)[:, :, :NUM_NODES]

    def distance(self, p: torch.Tensor) -> torch.Tensor:
        """Signed distance to the object."""
        return kernels.sdf(self.sdf, p) if p.is_cuda else self.sdf(p)

    def balls(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Nodes, ball centres, the nodes' distances to the target and every ball's share of its allowance."""
        points = self._points(q)
        nodes = points[:, :, :NUM_NODES]
        centres = self.ball_weights @ nodes
        if points.shape[2] > NUM_NODES:
            centres = torch.cat([centres, points[:, :, NUM_NODES:]], 2)
        gap = (nodes - self.target_nodes[:, None]).norm(dim=-1)
        rms = ((gap.square() @ self.tree.finger_mean) + 1.0e-20).sqrt()
        near = (1 - rms / GOAL_RAMP).clamp(0, 1)[:, :, self.finger]
        return nodes, centres, gap, near

    def penetration(self, q: torch.Tensor):
        """(nodes, ball centres, node distances to the target, every ball's penetration beyond its allowance)."""
        nodes, centres, gap, near = self.balls(q)
        return nodes, centres, gap, self.radius - self.distance(centres) - self.allowance[:, None] * near

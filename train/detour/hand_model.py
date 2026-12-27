"""The hand of the detour labels: its kinematic tree, the 24 chain nodes the policy's guidance uses, and the balls on
them that a route has to keep out of the object.

A hand is a row of 28 numbers: palm position in the object frame (3), rotation vector to the target grasp's palm
rotation (3), joints (22). Every finger is a chain of nodes: its root joint, the points on its links from the hand
description (``hand.json``) and a point near the fingertip. Balls sit on the nodes, on the joints between them
and along the links; their centres are a fixed linear map of the chain's nodes, so 24 nodes carry 68 balls.

A target grasp touches the object, so its own balls may lie inside it. Each ball is allowed the penetration it has at the
target plus ``CONTACT_MARGIN``; the allowance fades out over ``GOAL_RAMP`` of the finger's distance to the target.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

HAND = Path(__file__).with_name("hand.json")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
PALM_LINK = "right_hand_C_MC"
VOXEL = 0.0015  # metres, the object grids
GOAL_RAMP = 0.015  # metres, the RMS node distance of a finger at which its contact allowance is gone
CONTACT_MARGIN = 0.0005  # metres on top of the target's own penetration
ROOT_RADIUS = 0.007
TIP_RADIUS = 0.0062
TIP_OFFSET_MM = {"thumb": (24.482, -4.191, 0.0)}  # in the distal link's frame; the other fingers below
TIP_OFFSET_LONG_MM = (20.941, -2.256, 0.014)
JOINT_BALL = 0.9  # radius of a joint's ball / the smaller neighbouring node radius
LINK_BALL = 0.8  # radius of a ball along a link / the smaller end radius
LINK_BALL_SPACING = 0.008  # metres, largest distance between neighbouring balls of a straight finger
NUM_NODES = 24
NUM_BALLS = 68


def so3_exp(r: torch.Tensor) -> torch.Tensor:
    """Rotation vectors (..., 3) -> rotation matrices."""
    th2 = (r * r).sum(-1, keepdim=True)[..., None]
    th = torch.sqrt(th2 + 1e-20)
    small = th2 < 1e-6
    a = torch.where(small, 1.0 - th2 / 6.0, torch.sin(th) / th)
    b = torch.where(small, 0.5 - th2 / 24.0, (1.0 - torch.cos(th)) / torch.where(small, torch.ones_like(th2), th2))
    z = torch.zeros_like(r[..., 0])
    skew = torch.stack([torch.stack([z, -r[..., 2], r[..., 1]], -1), torch.stack([r[..., 2], z, -r[..., 0]], -1),
                        torch.stack([-r[..., 1], r[..., 0], z], -1)], -2)
    eye = torch.eye(3, dtype=r.dtype, device=r.device).expand(skew.shape)
    return eye + a * skew + b * (skew @ skew)


class HandKinematics:
    """Batched forward kinematics of the hand in ``hand.json``."""

    def __init__(self, device: str | torch.device):
        hand = json.loads(HAND.read_text())
        self.device = device
        self.joint_names = hand["joint_names"]
        self.node_info = hand["nodes"]
        known, order = {PALM_LINK}, []
        while True:
            grown = False
            for joint in hand["joints"]:
                if joint["child"] in known or joint["parent"] not in known:
                    continue
                order.append(joint)
                known.add(joint["child"])
                grown = True
            if not grown:
                break
        self.links = [PALM_LINK] + [joint["child"] for joint in order]
        index = {link: i for i, link in enumerate(self.links)}
        # (parent link, link, rotation and position in the parent, joint axis or None, joint column)
        self.steps = []
        for joint in order:
            fixed = joint["type"] == "fixed"
            axis = None if fixed else self.tensor(np.asarray(joint["axis"], float) / np.linalg.norm(joint["axis"]))
            rotation = Rotation.from_euler("xyz", joint["rpy"]).as_matrix()
            self.steps.append((index[joint["parent"]], index[joint["child"]], self.tensor(rotation),
                               self.tensor(joint["xyz"]), axis,
                               None if fixed else self.joint_names.index(joint["name"])))
        limits = hand["limits"]
        self.lower = self.tensor([limits[name][0] for name in self.joint_names])
        self.upper = self.tensor([limits[name][1] for name in self.joint_names])
        self.flexes = torch.tensor(["AA" not in name for name in self.joint_names], device=device)
        self.node_link = torch.tensor([index[node["link"]] for node in self.node_info], device=device)
        self.node_offset = self.tensor([node["offset_link_m"] for node in self.node_info])
        self.chains = [FingerChain(self, finger) for finger in FINGERS]

    def tensor(self, values) -> torch.Tensor:
        return torch.as_tensor(np.asarray(values, np.float64), dtype=torch.float32, device=self.device)

    def clamp(self, q: torch.Tensor) -> torch.Tensor:
        """The hands with their joints inside the limits."""
        return torch.cat([q[..., :6], torch.minimum(torch.maximum(q[..., 6:], self.lower), self.upper)], -1)

    def fk(self, q: torch.Tensor, palm_rotation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Hands (N, 28) -> link positions (N, L, 3) and rotations (N, L, 3, 3) in the object frame."""
        position = [None] * len(self.links)
        rotation = [None] * len(self.links)
        position[0] = q[:, :3]
        rotation[0] = palm_rotation @ so3_exp(q[:, 3:6])
        joints = q[:, 6:]
        for parent, link, fixed_rotation, offset, axis, column in self.steps:
            turned = rotation[parent] @ fixed_rotation
            if axis is not None:
                turned = turned @ so3_exp(joints[:, column:column + 1] * axis)
            position[link] = position[parent] + rotation[parent] @ offset
            rotation[link] = turned
        return torch.stack(position, 1), torch.stack(rotation, 1)

    def link_points(self, q: torch.Tensor, palm_rotation: torch.Tensor):
        """The points on the finger links (N, 14, 3), link positions and link rotations."""
        position, rotation = self.fk(q, palm_rotation)
        points = position[:, self.node_link] + torch.einsum("nkij,kj->nki", rotation[:, self.node_link],
                                                            self.node_offset)
        return points, position, rotation

    def chain_nodes(self, q: torch.Tensor, palm_rotation: torch.Tensor):
        """The five fingers' chain nodes [(N, n, 3)], link positions and link rotations. Joints are used as given."""
        points, position, rotation = self.link_points(q, palm_rotation)
        return [chain.nodes(points, position, rotation) for chain in self.chains], position, rotation


class FingerChain:
    """The nodes of one finger, from its root joint to the fingertip, and the balls on them."""

    def __init__(self, kin: HandKinematics, finger: str):
        self.kin = kin
        self.finger = finger
        self.base_link = kin.links.index("right_thumb_MC" if finger == "thumb" else f"right_{finger}_PP")
        self.points = [k for k, node in enumerate(kin.node_info) if node["finger"] == finger]
        distal = [k for k in self.points if kin.node_info[k]["segment"] == "DP"]
        if self.points[-1:] != distal:
            raise ValueError(f"{finger}: the last point of the hand description is not the one on the distal link")
        self.tip_link = int(kin.node_link[distal[0]])
        offset = TIP_OFFSET_MM.get(finger, TIP_OFFSET_LONG_MM)
        self.tip_offset = torch.tensor(offset, dtype=torch.float32, device=kin.device) * 1e-3
        radii = [ROOT_RADIUS] + [kin.node_info[k]["radius_m"] for k in self.points] + [TIP_RADIUS]
        self.node_radius = torch.tensor(radii, dtype=torch.float32, device=kin.device)

    def nodes(self, points: torch.Tensor, position: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
        tip = position[:, self.tip_link] + torch.einsum("nij,j->ni", rotation[:, self.tip_link], self.tip_offset)
        return torch.cat([position[:, self.base_link][:, None], points[:, self.points], tip[:, None]], 1)

    def ball_map(self, palm_rotation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(weights (B, n), radii (B,)) of the joint and link balls: their centres are ``weights @ nodes``.

        The points between a finger's nodes are linear in them: for a long finger the first node past the root is the
        middle of the proximal link and the next one the middle of the middle link, so both joints follow; the thumb's
        last joint lies on the extension of its distal nodes. The balls are spaced on the straight finger.
        """
        q = torch.zeros(1, 28, dtype=torch.float32, device=self.kin.device)
        points, position, rotation = self.kin.link_points(q, palm_rotation)
        straight = self.nodes(points, position, rotation)[0]
        r = self.node_radius.tolist()
        eye = torch.eye(len(r), dtype=torch.float32, device=self.kin.device)
        # (weights, radius, is a joint) along the finger
        if self.finger == "thumb":
            root, proximal, distal, tip = eye
            u = straight[2] - straight[3]
            back = float(torch.dot(position[0, self.tip_link] - straight[2], u) / torch.dot(u, u))
            last_joint = (1 + back) * distal - back * tip
            middle_joint = 2 * proximal - last_joint
            line = [(root, r[0], False), (middle_joint, min(r[0], r[1]), True), (proximal, r[1], False),
                    (last_joint, min(r[1], r[2]), True), (distal, r[2], False), (tip, r[3], False)]
            bare = {0}  # the metacarpal runs beside this segment: balls on it would lie outside the hand
        else:
            root, proximal, middle, distal, tip = eye
            middle_joint = 2 * proximal - root
            last_joint = 2 * middle - middle_joint
            line = [(root, r[0], False), (proximal, r[1], False), (middle_joint, min(r[1], r[2]), True),
                    (middle, r[2], False), (last_joint, min(r[2], r[3]), True), (distal, r[3], False),
                    (tip, r[4], False)]
            bare = set()
        weights, radii = [], []
        for row, radius, joint in line:
            if joint:
                weights.append(row)
                radii.append(JOINT_BALL * radius)
        for k, ((wa, ra, _), (wb, rb, _)) in enumerate(zip(line[:-1], line[1:])):
            if k in bare:
                continue
            length = float(torch.linalg.norm((wb - wa) @ straight))
            count = max(0, math.ceil(length / LINK_BALL_SPACING - 1e-9) - 1)
            for j in range(count):
                t = (j + 1) / (count + 1)
                weights.append((1 - t) * wa + t * wb)
                radii.append(LINK_BALL * min(ra, rb))
        return torch.stack(weights), self.node_radius.new_tensor(radii)


def apply_ball_map(weights: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
    """Ball centres (N, B, 3) of chains (N, n, 3), summed node by node: a row does not depend on the batch around it."""
    return sum(weights[None, :, k, None] * nodes[:, None, k] for k in range(nodes.shape[1]))


class ObjectSdf:
    """An object's signed distance grid. Outside the grid: the value at its edge plus the distance to the edge."""

    def __init__(self, path: str | Path, device: str | torch.device):
        with np.load(path) as data:
            grid, lower = data["sd"], data["lo"]
        self.lower = torch.as_tensor(lower.astype(np.float32), device=device)
        shape = torch.as_tensor(np.asarray(grid.shape, np.float32), device=device)
        self.upper = self.lower + (shape - 1) * VOXEL
        self.grid = torch.as_tensor(grid.astype(np.float32, copy=False), device=device)[None, None]
        self.order = torch.tensor([2, 1, 0], device=device)

    def __call__(self, p: torch.Tensor) -> torch.Tensor:
        inside = torch.minimum(torch.maximum(p, self.lower), self.upper)
        g = 2.0 * (inside - self.lower) / (self.upper - self.lower) - 1.0
        g = g.reshape(1, -1, 1, 1, 3)[..., self.order]
        value = F.grid_sample(self.grid, g, mode="bilinear", padding_mode="border", align_corners=True)
        return value.reshape(p.shape[:-1]) + torch.linalg.norm(p - inside, dim=-1)


class Grasp:
    """One target grasp of an object."""

    def __init__(self, kin: HandKinematics, target_id: int, position, quaternion_xyzw, joints):
        self.target_id = int(target_id)
        self.position = kin.tensor(position)
        self.rotation = kin.tensor(Rotation.from_quat(quaternion_xyzw).as_matrix())
        self.joints = kin.tensor(joints)
        self.hand = torch.cat([self.position, torch.zeros(3, device=kin.device), self.joints])[None]


class FingerRows:
    """One finger of many hands: every row has its own target chain and contact allowance."""

    def __init__(self, chain: FingerChain, sdf: ObjectSdf, grasps: list[Grasp]):
        self.sdf = sdf
        weights = []
        targets, node_allowance, ball_allowance = [], [], []
        for grasp in grasps:
            ball_weights, ball_radius = chain.ball_map(grasp.rotation)
            weights.append((ball_weights, ball_radius))
            points, position, rotation = chain.kin.link_points(chain.kin.clamp(grasp.hand), grasp.rotation)
            nodes = chain.nodes(points, position, rotation)
            targets.append(nodes[0])
            node_allowance.append((chain.node_radius - sdf(nodes)[0] + CONTACT_MARGIN).clamp_min(0))
            balls = apply_ball_map(ball_weights, nodes)
            ball_allowance.append((ball_radius - sdf(balls)[0] + CONTACT_MARGIN).clamp_min(0))
        # The map of the first target for all rows: the others differ from it by rounding only.
        self.ball_weights, ball_radius = weights[0]
        for other, _ in weights[1:]:
            if float((other - self.ball_weights).abs().max()) > 1e-5:
                raise ValueError(f"{chain.finger}: the ball map depends on the target")
        self.radius = torch.cat([chain.node_radius, ball_radius])
        self.target = torch.stack(targets)
        self.allowance = torch.cat([torch.stack(node_allowance), torch.stack(ball_allowance)], 1)

    def rows(self, index) -> "FingerRows":
        out = object.__new__(FingerRows)
        out.__dict__.update(self.__dict__)
        out.target, out.allowance = self.target[index], self.allowance[index]
        return out

    def centres(self, nodes: torch.Tensor) -> torch.Tensor:
        return torch.cat([nodes, apply_ball_map(self.ball_weights, nodes)], 1)

    def excess(self, nodes: torch.Tensor) -> torch.Tensor:
        """Every ball's penetration beyond its allowance (N, balls) for the finger's nodes (N, n, 3)."""
        distance = torch.sqrt(((nodes - self.target) ** 2).sum(-1).mean(-1))
        near = torch.clamp(1.0 - distance / GOAL_RAMP, 0.0, 1.0)[:, None]
        return self.radius[None] - self.sdf(self.centres(nodes)) - near * self.allowance


class Hands:
    """Many hands around one object, one target grasp per row: collision with the object and pushing out of it."""

    def __init__(self, kin: HandKinematics, sdf: ObjectSdf, grasps: list[Grasp]):
        self.kin = kin
        self.sdf = sdf
        self.rotation = torch.stack([grasp.rotation for grasp in grasps])
        self.fingers = [FingerRows(chain, sdf, grasps) for chain in kin.chains]

    def rows(self, index) -> "Hands":
        out = object.__new__(Hands)
        out.__dict__.update(self.__dict__)
        out.rotation = self.rotation[index]
        out.fingers = [finger.rows(index) for finger in self.fingers]
        return out

    def chains(self, q: torch.Tensor) -> list[torch.Tensor]:
        return self.kin.chain_nodes(self.kin.clamp(q), self.rotation)[0]

    def centres(self, chains: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat([finger.centres(nodes) for finger, nodes in zip(self.fingers, chains)], 1)

    def excess(self, chains: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat([finger.excess(nodes) for finger, nodes in zip(self.fingers, chains)], 1)

    def jacobian(self, q: torch.Tensor, step: float = 1e-4) -> torch.Tensor:
        """d ball centres / d hand (N, balls, 3, 28) by central differences, joint limits ignored."""
        count, width = q.shape
        delta = step * torch.cat([torch.eye(width, device=q.device), -torch.eye(width, device=q.device)])
        moved = (q[:, None] + delta[None]).reshape(count * 2 * width, width)
        rotation = self.rotation[:, None].expand(count, 2 * width, 3, 3).reshape(count * 2 * width, 3, 3)
        chains = self.kin.chain_nodes(moved, rotation)[0]
        centres = self.centres(chains).reshape(count, 2 * width, -1, 3)
        return ((centres[:, :width] - centres[:, width:]) / (2 * step)).permute(0, 2, 3, 1)

    def solve(self, jacobian, wanted, weight, q, damping: float) -> torch.Tensor:
        """The smallest hand change that moves the weighted balls as wanted; a joint at its limit stays there."""
        weighted = jacobian * weight[:, :, None, None]
        a = torch.einsum("bpij,bpik->bjk", weighted, jacobian)
        b = torch.einsum("bpij,bpi->bj", weighted, wanted)
        eye = torch.eye(q.shape[1], device=q.device)[None]
        x = torch.linalg.solve(a + damping * eye, b[..., None])[..., 0]
        joints, change = q[:, 6:], x[:, 6:]
        held = torch.cat([torch.zeros(len(q), 6, dtype=torch.bool, device=q.device),
                          ((joints <= self.kin.lower + 1e-5) & (change < 0))
                          | ((joints >= self.kin.upper - 1e-5) & (change > 0))], 1)
        if bool(held.any()):
            keep = (~held).float()
            a = a * keep[:, :, None] * keep[:, None, :] + torch.diag_embed(held.float())
            x = torch.linalg.solve(a + damping * eye, (b * keep)[..., None])[..., 0] * keep
        return x

    def push_out(self, q: torch.Tensor, iterations: int, margin: float = 0.0002) -> torch.Tensor:
        """Move the hands whose balls touch the object along the distance gradient until none does."""
        for _ in range(iterations):
            with torch.no_grad():
                excess = self.excess(self.chains(q)) + margin
                touching = excess > 0
                index = torch.nonzero(touching.any(-1)).flatten()
            if len(index) == 0:
                break
            some = self.rows(index)
            hands = q[index]
            centres = some.centres(some.chains(hands)).detach().requires_grad_(True)
            normal, = torch.autograd.grad(self.sdf(centres).sum(), centres)
            with torch.no_grad():
                normal = normal / torch.linalg.norm(normal, dim=-1, keepdim=True).clamp_min(1e-9)
                wanted = torch.relu(excess[index])[..., None] * normal
                change = some.solve(some.jacobian(hands), wanted, touching[index].float(), hands, 1e-7)
                q = q.clone()
                q[index] = self.kin.clamp(hands + change)
        return q

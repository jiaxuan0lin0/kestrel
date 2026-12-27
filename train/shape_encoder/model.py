"""Shape encoder (PointNet++ on unit-radius clouds), its local shape field, and the signed-distance decoders used for
pretraining."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .geometry import SHAPE_CLOUD_POINTS
from .set_abstraction import FPS_BACKENDS, GlobalSetAbstraction, SetAbstraction, resolve_fps_backend

SHAPE_LATENT_DIM = 128
"""Width of the shape latent."""

SHAPE_BALL_RADII = (0.14, 0.40)
"""SA1 / SA2 ball radii in units of the object radius: the current metric 1.4 cm / 4 cm balls on the 9.8 cm-radius
training mug (scale 0.11), now the same relative resolution at every object size."""

SHAPE_TOKEN_DIM = 256
"""Width of the second set-abstraction level's features (the local tokens)."""

SHAPE_LOCAL_DIM = 32
"""Width of the local shape feature at a query point."""

SHAPE_LOCAL_NEIGHBOURS = 8
"""Nearest second-level centres a query point attends to."""

SHAPE_LOCAL_HIDDEN = 64
"""Width of the local field's projected tokens and of its score / value layers."""


class ShapeEncoder(nn.Module):
    """PointNet++ SSG encoder of a unit-radius object cloud into a shape latent.

    Three set-abstraction levels with the policy encoder's centre counts and MLP widths: 512 furthest-point centres
    over the cloud, 128 over those, then all 128 pooled into 1024 features. Each ball groups every point within its
    radius (no neighbour cap, see ``set_abstraction``); the radii are relative to the object radius and the head has
    no per-sample normalization. ``fps_backend`` only selects the furthest-point sampling implementation; the
    parameters are the same for both. :meth:`encode` also returns the 128 second-level centres and their features,
    the tokens of the local shape field.
    """

    def __init__(self, *, latent_dim: int = SHAPE_LATENT_DIM, ball_radii: tuple[float, float] = SHAPE_BALL_RADII,
                 fps_backend: str = "auto"):
        super().__init__()
        if latent_dim <= 0:
            raise ValueError("latent_dim must be positive.")
        self.fps_backend = resolve_fps_backend(fps_backend)
        self.latent_dim = int(latent_dim)
        self.ball_radii = tuple(float(r) for r in ball_radii)
        self.sa1 = SetAbstraction(npoint=512, radius=self.ball_radii[0], in_channels=0, widths=(64, 64, 128),
                                  fps_backend=self.fps_backend)
        self.sa2 = SetAbstraction(npoint=128, radius=self.ball_radii[1], in_channels=128,
                                  widths=(128, 128, SHAPE_TOKEN_DIM), fps_backend=self.fps_backend)
        self.sa3 = GlobalSetAbstraction(in_channels=SHAPE_TOKEN_DIM, widths=(256, 512, 1024))
        self.head = nn.Sequential(nn.Linear(1024, 512), nn.ReLU(inplace=True), nn.Linear(512, self.latent_dim))

    def encode(self, points: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Latent (B, D), second-level centres (B, 128, 3) and their features (B, 128, 256) of float32 clouds of shape
        (B, N, 3), N >= 512, unit radius about the object-frame origin."""
        if points.ndim != 3 or points.shape[-1] != 3 or points.shape[1] < 512:
            raise ValueError(f"ShapeEncoder expects (B, N >= 512, 3) clouds; got {tuple(points.shape)}.")
        if points.dtype != torch.float32 or (self.fps_backend == "cuda" and not points.is_cuda):
            raise ValueError("ShapeEncoder needs float32 clouds (on CUDA for the pointnet2_ops sampling).")
        xyz, features = self.sa1(points, None)
        centres, tokens = self.sa2(xyz, features)
        return self.head(self.sa3(centres, tokens)), centres, tokens

    def forward(self, points: Tensor) -> Tensor:
        """The latent (B, D) alone, see :meth:`encode`."""
        return self.encode(points)[0]


class FourierFeatures(nn.Module):
    """[x, sin(2^k pi x), cos(2^k pi x)] for k = 0 .. frequencies - 1, per coordinate."""

    def __init__(self, frequencies: int = 6):
        super().__init__()
        self.register_buffer("scales", math.pi * 2.0 ** torch.arange(frequencies, dtype=torch.float32),
                             persistent=False)
        self.out_dim = 3 + 6 * frequencies

    def forward(self, x: Tensor) -> Tensor:
        angles = x[..., None] * self.scales
        return torch.cat((x, angles.sin().flatten(-2), angles.cos().flatten(-2)), dim=-1)


class LocalField(nn.Module):
    """Local shape feature at query points, from the encoder's second-level centres and features.

    A query attends over its ``neighbours`` nearest centres; a centre's score and value come from its projected
    feature and the query's offset from it, so the feature depends on the geometry near the query and changes smoothly
    with the query position. :meth:`project` depends on the object alone, so the projected tokens can be tabulated
    once per object; :meth:`forward` takes them.
    """

    def __init__(self, *, token_dim: int = SHAPE_TOKEN_DIM, local_dim: int = SHAPE_LOCAL_DIM,
                 neighbours: int = SHAPE_LOCAL_NEIGHBOURS, hidden: int = SHAPE_LOCAL_HIDDEN, frequencies: int = 4):
        super().__init__()
        if min(token_dim, local_dim, neighbours, hidden) <= 0:
            raise ValueError("LocalField sizes must be positive.")
        self.local_dim, self.neighbours, self.hidden = int(local_dim), int(neighbours), int(hidden)
        self.proj = nn.Linear(token_dim, hidden)
        self.offset_embed = FourierFeatures(frequencies)
        width = hidden + self.offset_embed.out_dim
        # No bias on the last score layer: the softmax over the neighbours ignores a shift shared by all of them.
        self.score = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 1, bias=False))
        self.value = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, local_dim))

    def project(self, tokens: Tensor) -> Tensor:
        """Projected tokens (B, M, hidden) of second-level features (B, M, token_dim)."""
        return self.proj(tokens)

    def forward(self, centres: Tensor, projected: Tensor, query: Tensor) -> Tensor:
        """Local features (B, Q, local_dim) at queries (B, Q, 3), for centres (B, M, 3) and projected tokens."""
        count = min(self.neighbours, centres.shape[1])
        with torch.no_grad():
            # Exact pairwise distances (the matrix-product form rounds differently with the batch size), so a query
            # gets the same neighbours in training, in evaluation and from the exported per-object tables.
            distance = torch.cdist(query, centres, compute_mode="donot_use_mm_for_euclid_dist")
            nearest = distance.topk(count, dim=-1, largest=False).indices                          # (B, Q, k)
        rows = torch.arange(len(query), device=query.device)[:, None, None]
        offset = query[:, :, None, :] - centres[rows, nearest]                                      # (B, Q, k, 3)
        hidden = torch.cat((projected[rows, nearest], self.offset_embed(offset)), dim=-1)
        weight = torch.softmax(self.score(hidden).squeeze(-1), dim=-1)
        return (weight[..., None] * self.value(hidden)).sum(-2)


class SdfDecoder(nn.Module):
    """MLP decoding (latent, query point) to a signed distance, with the input re-injected halfway (DeepSDF).

    The latent is one per shape, (B, D), or one per query, (B, Q, D) (the joint decoder's [latent, local feature]).
    """

    def __init__(self, *, latent_dim: int = SHAPE_LATENT_DIM, width: int = 512, frequencies: int = 6):
        super().__init__()
        self.embed = FourierFeatures(frequencies)
        in_dim = latent_dim + self.embed.out_dim
        self.first = nn.Sequential(nn.Linear(in_dim, width), nn.ReLU(inplace=True),
                                   nn.Linear(width, width), nn.ReLU(inplace=True))
        self.second = nn.Sequential(nn.Linear(width + in_dim, width), nn.ReLU(inplace=True),
                                    nn.Linear(width, width), nn.ReLU(inplace=True), nn.Linear(width, 1))

    def forward(self, latent: Tensor, query: Tensor) -> Tensor:
        """Signed distances, shape (B, Q), for latents (B, D) or (B, Q, D) and query points (B, Q, 3) in unit-radius
        space."""
        if latent.ndim == 2:
            latent = latent[:, None].expand(-1, query.shape[1], -1)
        inputs = torch.cat((latent, self.embed(query)), dim=-1)
        return self.second(torch.cat((self.first(inputs), inputs), dim=-1)).squeeze(-1)


def joint_latent(latent: Tensor, local: Tensor) -> Tensor:
    """The joint decoder's per-query input [latent, local feature], shape (B, Q, D + local_dim)."""
    return torch.cat((latent[:, None].expand(-1, local.shape[1], -1), local), dim=-1)


__all__ = [
    "FPS_BACKENDS",
    "SHAPE_BALL_RADII",
    "SHAPE_CLOUD_POINTS",
    "SHAPE_LATENT_DIM",
    "SHAPE_LOCAL_DIM",
    "SHAPE_LOCAL_HIDDEN",
    "SHAPE_LOCAL_NEIGHBOURS",
    "SHAPE_TOKEN_DIM",
    "LocalField",
    "SdfDecoder",
    "ShapeEncoder",
    "joint_latent",
    "resolve_fps_backend",
]

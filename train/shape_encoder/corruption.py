"""Small errors of a reconstructed object surface, and the frame origin, for batches of unit-radius clouds on the GPU.

On a robot the cloud of a new object is sampled from a mesh reconstructed from RGB-D views. That mesh is complete, but its
surface is slightly off. ``corrupt`` draws these errors; the training compares the result with the distances of the true shape.
A wrong size cannot be seen in a unit-radius cloud: it belongs to the noise of the policy's size input.

The origin of an object frame is the centroid of its surface (``to_centroid``): a rule that needs no axes, so a mesh made by
someone else gets nearly the same origin. Nearly: a reconstruction without the inner wall of a mug has another centroid. The
training therefore draws a small offset around it (``draw_offset``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class CorruptionCfg:
    """Every cloud draws one severity in [0, 1] that scales its errors; the share ``clean`` has severity 0."""

    clean: float = 0.2
    jitter_m: tuple[float, float] = (0.0005, 0.003)
    """Independent noise per point: standard deviation in metres at severity 0 and 1."""
    wave: float = 0.02
    """Largest root mean square of a smooth displacement of the surface, in object radii."""
    wave_cycles: tuple[float, float] = (0.5, 2.0)
    """Range of its wave numbers' standard deviation, cycles per radius, drawn per cloud."""
    offset: float = 0.05
    """Largest distance of the frame origin from the surface centroid, in object radii; also drawn for clean clouds."""


def smooth_field(points: Tensor, cycles: Tensor, generator: torch.Generator | None = None, terms: int = 8) -> Tensor:
    """A random smooth vector field at ``points`` (B, N, 3), root mean square length about 1, with wave numbers of standard
    deviation ``cycles`` (B,)."""
    b, device = len(points), points.device
    wave = torch.randn(b, 3, terms, device=device, generator=generator) * cycles[:, None, None] * 2.0 * math.pi
    phase = torch.rand(b, 1, terms, device=device, generator=generator) * 2.0 * math.pi
    amplitude = torch.randn(b, terms, 3, device=device, generator=generator) * math.sqrt(2.0 / (3.0 * terms))
    return torch.sin(points @ wave + phase) @ amplitude


def corrupt(points: Tensor, metres_per_unit: Tensor, severity: Tensor, cfg: CorruptionCfg,
            generator: torch.Generator | None = None) -> Tensor:
    """``points`` (B, N, 3) with surface errors of ``severity`` (B,), in the same frame and unit."""
    low, high = cfg.wave_cycles
    cycles = low + (high - low) * torch.rand(len(points), device=points.device, generator=generator)
    out = points + (cfg.wave * severity)[:, None, None] * smooth_field(points, cycles, generator)
    low, high = cfg.jitter_m
    sigma = (low + (high - low) * severity) / metres_per_unit
    return out + torch.randn(out.shape, device=points.device, generator=generator) * sigma[:, None, None]


def to_centroid(points: Tensor, offset: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
    """The clouds (B, N, 3) with their centroid at the origin, or at ``offset`` (B, 3) from it in the unit of ``points``, and
    with unit radius. Also what was done: ``shift`` (B, 3), then
    division by ``radius`` (B,). A query x is ``(x + shift) / radius`` in the new frame, a distance d is ``d / radius``. The
    points are furthest-point samples, evenly spread over the surface, so their mean is its centroid."""
    shift = -points.mean(1) if offset is None else offset - points.mean(1)
    out = points + shift[:, None]
    radius = out.norm(dim=-1).amax(1)
    return out / radius[:, None, None], shift, radius


def draw_offset(count: int, cfg: CorruptionCfg, generator: torch.Generator | None = None,
                device: torch.device | str = "cpu") -> Tensor:
    """Offsets (count, 3) in random directions, their lengths uniform in [0, ``cfg.offset``]."""
    way = torch.nn.functional.normalize(torch.randn(count, 3, device=device, generator=generator), dim=-1)
    return way * cfg.offset * torch.rand(count, 1, device=device, generator=generator)


def draw_severity(count: int, cfg: CorruptionCfg, generator: torch.Generator | None = None,
                  device: torch.device | str = "cpu") -> Tensor:
    """Severities (count,): 0 for the share ``clean``, otherwise uniform in (0, 1]."""
    drawn = 1.0 - torch.rand(count, device=device, generator=generator)
    return torch.where(torch.rand(count, device=device, generator=generator) < cfg.clean, 0.0, drawn)


__all__ = ["CorruptionCfg", "corrupt", "draw_offset", "draw_severity", "smooth_field", "to_centroid"]

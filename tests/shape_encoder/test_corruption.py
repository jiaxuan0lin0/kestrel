"""Surface errors and the centroid origin."""
import math
from dataclasses import replace

import pytest
import torch

from train.shape_encoder.corruption import (
    CorruptionCfg,
    corrupt,
    draw_offset,
    draw_severity,
    smooth_field,
    to_centroid,
)

NONE = CorruptionCfg(clean=0.0, jitter_m=(0.0, 0.0), wave=0.0)
RADII = torch.tensor([1.0, 0.8, 0.6])


def _rng(seed=0):
    return torch.Generator().manual_seed(seed)


def _spheres(points=2048):
    """Points on spheres of the radii RADII; the farthest point of a cloud with radius 1 is at distance 1."""
    direction = torch.nn.functional.normalize(torch.randn(3, points, 3, generator=_rng(5)), dim=-1)
    return direction * RADII[:, None, None]


def _run(cfg, severity=1.0, seed=1, metres=0.1):
    return corrupt(_spheres(), torch.full((3,), metres), torch.full((3,), severity), cfg, _rng(seed))


def test_severity_zero_leaves_the_smallest_point_noise():
    out = _run(replace(CorruptionCfg(), jitter_m=(0.0, 0.003)), severity=0.0)
    torch.testing.assert_close(out, _spheres())


def test_point_noise_is_metric_and_grows_with_the_severity():
    for severity, metres in ((0.0, 0.0005), (0.5, 0.00175), (1.0, 0.003)):
        off_sphere = _run(replace(CorruptionCfg(), wave=0.0), severity).norm(dim=-1) - RADII[:, None]
        torch.testing.assert_close(off_sphere.std(1), torch.full((3,), metres / 0.1), rtol=0.1, atol=0.0)


def test_the_wave_moves_the_surface_by_the_stated_amount():
    moved = (_run(replace(NONE, wave=0.02), severity=0.5) - _spheres()).square().sum(-1).mean(1).sqrt()
    assert bool((moved > 0.004).all()) and bool((moved < 0.02).all())      # 0.01 on average over fields


def test_the_origin_is_the_centroid_in_any_frame():
    """A cloud whose frame was moved, turned and scaled gets the same centred cloud, turned."""
    cloud = _run(CorruptionCfg()) * torch.tensor([1.0, 0.5, 0.2])
    turn = torch.linalg.qr(torch.randn(3, 3, 3, generator=_rng(8))).Q
    out, shift, radius = to_centroid(cloud)
    other = to_centroid((cloud @ turn.mT + 0.3) * 1.7)[0]
    torch.testing.assert_close(other, out @ turn.mT, atol=1e-5, rtol=0)
    torch.testing.assert_close(out.mean(1), torch.zeros(3, 3), atol=1e-6, rtol=0)
    torch.testing.assert_close(out.norm(dim=-1).amax(1), torch.ones(3))
    torch.testing.assert_close(out * radius[:, None, None] - shift[:, None], cloud)


def test_an_offset_moves_the_centroid_and_the_queries_follow():
    offset = draw_offset(3, CorruptionCfg(), _rng(4))
    out, shift, radius = to_centroid(_spheres(), offset)
    torch.testing.assert_close(out.mean(1) * radius[:, None], offset, atol=1e-6, rtol=0)
    torch.testing.assert_close((_spheres() + shift[:, None]) / radius[:, None, None], out)
    length = draw_offset(100_000, CorruptionCfg(), _rng(7)).norm(dim=-1)
    assert float(length.max()) <= 0.05 + 1e-6 and float(length.mean()) == pytest.approx(0.025, abs=2e-4)


def test_the_smooth_field_has_the_stated_size_and_is_smooth():
    points, cycles = torch.rand(256, 64, 3, generator=_rng(2)) * 2 - 1, torch.full((256,), 1.5)
    field = smooth_field(points, cycles, _rng(4))
    assert float(field.square().sum(-1).mean().sqrt()) == pytest.approx(1.0, abs=0.08)
    near = smooth_field(points + 1e-3, cycles, _rng(4))
    assert float((near - field).norm(dim=-1).max()) < 0.1


def test_severity_is_zero_for_the_clean_share_and_uniform_otherwise():
    severity = draw_severity(200_000, CorruptionCfg(clean=0.2), _rng(6))
    assert float((severity == 0).float().mean()) == pytest.approx(0.2, abs=0.01)
    drawn = severity[severity > 0]
    assert float(drawn.mean()) == pytest.approx(0.5, abs=0.01) and math.isclose(float(drawn.max()), 1.0, abs_tol=1e-3)

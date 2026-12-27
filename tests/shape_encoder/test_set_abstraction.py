"""Set abstraction without a neighbour cap: every in-radius pair, exact pooling, order invariance, gradients."""
import torch

from train.shape_encoder.set_abstraction import (
    GlobalSetAbstraction,
    SetAbstraction,
    ball_pairs,
)


def _surface(batch, points, seed):
    """Random directions at radii in [0.4, 1] (no point near the origin)."""
    generator = torch.Generator().manual_seed(seed)
    cloud = torch.randn(batch, points, 3, generator=generator)
    return cloud / cloud.norm(dim=-1, keepdim=True) * (0.4 + 0.6 * torch.rand(batch, points, 1, generator=generator))


def _rod(points, seed=0):
    """A 2-long rod of radius 0.01 along x: a 0.14 ball holds over a hundred of 2048 points, above the old caps."""
    generator = torch.Generator().manual_seed(seed)
    along = 2.0 * torch.rand(points, generator=generator) - 1.0
    angle = 2.0 * torch.pi * torch.rand(points, generator=generator)
    return torch.stack((along, 0.01 * angle.cos(), 0.01 * angle.sin()), dim=-1)


def _eval_with_random_statistics(module, seed):
    """Eval mode with non-trivial batch-norm statistics, so the per-pair maps are fixed affine + ReLU layers."""
    generator = torch.Generator().manual_seed(seed)
    for layer in module.modules():
        if isinstance(layer, torch.nn.BatchNorm1d):
            layer.running_mean.copy_(torch.rand(layer.num_features, generator=generator) - 0.5)
            layer.running_var.copy_(0.5 + torch.rand(layer.num_features, generator=generator))
    return module.eval()


def test_ball_pairs_are_every_pair_inside_the_radius_without_a_cap():
    points = torch.stack((_surface(1, 2048, 0)[0], _rod(2048)))
    centres = points[:, ::7]
    count = centres.shape[1]
    pair_centre, pair_point = ball_pairs(centres, points, 0.14)
    expected = set()
    for b in range(2):
        for s in range(count):
            inside = ((points[b] - centres[b, s]).square().sum(-1) < 0.14**2).nonzero().flatten()
            expected |= {(b * count + s, b * 2048 + int(n)) for n in inside}
    assert set(zip(pair_centre.tolist(), pair_point.tolist())) == expected
    per_centre = torch.bincount(pair_centre, minlength=2 * count)
    assert per_centre.min() >= 1
    # Every rod ball keeps all of its neighbours, far more than the 32 / 64 of the capped ball query.
    assert per_centre[count:].min() > 64 and per_centre[count:].max() > 128


def test_set_abstraction_pools_every_neighbour_like_a_per_centre_loop():
    torch.manual_seed(0)
    layer = SetAbstraction(npoint=40, radius=0.3, in_channels=5, widths=(16, 24), fps_backend="torch").double()
    layer = _eval_with_random_statistics(layer, 1)
    xyz = torch.cat((_surface(1, 512, 2), _rod(512)[None])).double()
    features = torch.randn(2, 512, 5, dtype=torch.float64)
    with torch.no_grad():
        centres, pooled = layer(xyz, features)
        assert centres.shape == (2, 40, 3) and pooled.shape == (2, 40, 24)
        for b in range(2):
            for s in range(40):
                inside = ((xyz[b] - centres[b, s]).square().sum(-1) < 0.3**2).nonzero().flatten()
                pair_inputs = torch.cat((xyz[b, inside] - centres[b, s], features[b, inside]), dim=1)
                torch.testing.assert_close(pooled[b, s], layer.mlp(pair_inputs).amax(0), rtol=1e-12, atol=1e-12)


def test_point_order_only_moves_the_sampling_start():
    torch.manual_seed(0)
    layer = _eval_with_random_statistics(
        SetAbstraction(npoint=64, radius=0.25, in_channels=4, widths=(8, 16), fps_backend="torch"), 3)
    xyz = _surface(2, 700, 4)
    features = torch.randn(2, 700, 4)
    order = torch.cat((torch.zeros(1, dtype=torch.long), 1 + torch.randperm(699)))
    with torch.no_grad():
        centres, pooled = layer(xyz, features)
        centres_reordered, pooled_reordered = layer(xyz[:, order], features[:, order])
    torch.testing.assert_close(centres_reordered, centres, rtol=0, atol=0)
    torch.testing.assert_close(pooled_reordered, pooled, rtol=1e-6, atol=1e-6)


def test_gradients_reach_the_features_and_every_parameter():
    torch.manual_seed(0)
    layer = SetAbstraction(npoint=32, radius=0.3, in_channels=4, widths=(8, 8), fps_backend="torch").double()
    features = torch.randn(2, 300, 4, dtype=torch.float64, requires_grad=True)
    _, pooled = layer(_surface(2, 300, 5).double(), features)
    pooled.square().sum().backward()
    assert features.grad.abs().sum() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
               for p in layer.parameters())


def test_pooled_gradient_matches_finite_differences():
    torch.manual_seed(0)
    layer = _eval_with_random_statistics(
        SetAbstraction(npoint=12, radius=0.4, in_channels=3, widths=(6,), fps_backend="torch").double(), 6)
    xyz = _surface(1, 80, 7).double()
    features = torch.randn(1, 80, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda f: layer(xyz, f)[1], (features,))


def test_global_abstraction_pools_over_all_points():
    torch.manual_seed(0)
    layer = _eval_with_random_statistics(GlobalSetAbstraction(in_channels=4, widths=(8, 16)).double(), 8)
    xyz = torch.randn(3, 20, 3, dtype=torch.float64)
    features = torch.randn(3, 20, 4, dtype=torch.float64)
    with torch.no_grad():
        expected = torch.stack([layer.mlp(torch.cat((xyz[b], features[b]), dim=1)).amax(0) for b in range(3)])
        torch.testing.assert_close(layer(xyz, features), expected, rtol=1e-12, atol=1e-12)

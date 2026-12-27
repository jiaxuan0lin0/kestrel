"""Furthest-point sampling of the pure-PyTorch port against the pointnet2_ops CUDA extension, and the encoder on both."""
import pytest
import torch

from train.shape_encoder import pointnet2_torch
from train.shape_encoder.model import ShapeEncoder

try:
    import pointnet2_ops.pointnet2_utils as cuda_utils
except ImportError:  # pragma: no cover - depends on the installation
    cuda_utils = None

needs_cuda_ops = pytest.mark.skipif(cuda_utils is None or not torch.cuda.is_available(),
                                    reason="needs CUDA and the pointnet2_ops extension")


def _clouds(batch=4, points=2048, seed=0):
    generator = torch.Generator().manual_seed(seed)
    cloud = torch.randn(batch, points, 3, generator=generator)
    # Surface-like: radii in [0.4, 1] so no point is near the origin (the kernels skip |p|^2 <= 1e-3).
    return cloud / cloud.norm(dim=-1, keepdim=True) * (0.4 + 0.6 * torch.rand(batch, points, 1, generator=generator))


def test_port_skips_points_near_the_origin_and_starts_at_point_zero():
    cloud = _clouds(batch=1, points=256)
    cloud[0, 5:9] = 1e-3
    indices = pointnet2_torch.furthest_point_sample(cloud, 64)
    assert indices[0, 0] == 0 and not torch.isin(indices, torch.arange(5, 9)).any()
    assert len(set(indices[0].tolist())) == 64


@needs_cuda_ops
def test_sampling_indices_match_the_extension():
    cloud = _clouds().cuda()
    assert torch.equal(cuda_utils.furthest_point_sample(cloud, 512).long(),
                       pointnet2_torch.furthest_point_sample(cloud, 512))


@needs_cuda_ops
def test_encoder_outputs_match_between_sampling_backends():
    torch.manual_seed(0)
    cuda_encoder = ShapeEncoder(fps_backend="cuda").cuda().eval()
    torch_encoder = ShapeEncoder(fps_backend="torch").cuda().eval()
    torch_encoder.load_state_dict(cuda_encoder.state_dict())
    cloud = _clouds().cuda()
    with torch.no_grad():
        torch.testing.assert_close(torch_encoder(cloud), cuda_encoder(cloud), rtol=1e-6, atol=1e-6)

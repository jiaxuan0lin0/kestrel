import pytest
import torch

from train.shape_encoder.model import (
    SHAPE_LATENT_DIM,
    SHAPE_LOCAL_DIM,
    LocalField,
    SdfDecoder,
    ShapeEncoder,
    joint_latent,
)


def test_decoder_maps_latent_and_queries_to_one_distance_each():
    decoder = SdfDecoder()
    out = decoder(torch.randn(3, SHAPE_LATENT_DIM), torch.rand(3, 17, 3))
    assert out.shape == (3, 17)


def test_decoder_distance_depends_on_the_latent():
    torch.manual_seed(0)
    decoder = SdfDecoder()
    query = torch.rand(1, 5, 3).expand(2, -1, -1)
    out = decoder(torch.randn(2, SHAPE_LATENT_DIM), query)
    assert not torch.allclose(out[0], out[1])


def test_encoder_gives_one_latent_per_cloud_and_is_order_insensitive_in_eval():
    torch.manual_seed(0)
    encoder = ShapeEncoder(fps_backend="torch").eval()
    cloud = torch.nn.functional.normalize(torch.randn(2, 2048, 3), dim=-1)
    with torch.no_grad():
        z = encoder(cloud)
        # Furthest-point sampling starts at the first point; the same set reordered keeps that start fixed.
        perm = torch.cat((torch.zeros(1, dtype=torch.long), torch.randperm(2047) + 1))
        z_perm = encoder(cloud[:, perm])
    assert z.shape == (2, SHAPE_LATENT_DIM)
    torch.testing.assert_close(z, z_perm, rtol=1e-5, atol=1e-6)


def test_encoder_rejects_other_inputs():
    encoder = ShapeEncoder(fps_backend="torch")
    with pytest.raises(ValueError):
        encoder(torch.zeros(1, 100, 3))
    with pytest.raises(ValueError):
        encoder(torch.zeros(1, 2048, 3, dtype=torch.float64))
    with pytest.raises(ValueError):
        ShapeEncoder(fps_backend="pointnet")


def test_encode_returns_the_latent_and_the_local_tokens():
    torch.manual_seed(0)
    encoder = ShapeEncoder(fps_backend="torch").eval()
    cloud = torch.nn.functional.normalize(torch.randn(2, 2048, 3), dim=-1)
    with torch.no_grad():
        latent, centres, tokens = encoder.encode(cloud)
        torch.testing.assert_close(encoder(cloud), latent, rtol=0, atol=0)
    assert latent.shape == (2, SHAPE_LATENT_DIM) and centres.shape == (2, 128, 3) and tokens.shape == (2, 128, 256)
    # The centres are furthest-point samples of the cloud itself (exact distances: the matrix-product form of cdist
    # leaves ~5e-4 at zero distance).
    exact = torch.cdist(centres, cloud, compute_mode="donot_use_mm_for_euclid_dist")
    assert exact.min(-1).values.max() == 0


def test_local_field_reads_only_the_nearest_centres():
    torch.manual_seed(0)
    field = LocalField(neighbours=4).eval()
    centres = torch.tensor([[[0.0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1], [0.9, 0.9, 0.9], [-0.9, 0, 0]]])
    projected = torch.randn(1, 6, field.hidden)
    query = torch.tensor([[[0.02, 0.02, 0.02]]])
    with torch.no_grad():
        before = field(centres, projected, query)
        far, near = projected.clone(), projected.clone()
        far[0, 4] += 10.0                                    # not among the 4 nearest centres
        near[0, 1] += 10.0
        assert before.shape == (1, 1, SHAPE_LOCAL_DIM)
        torch.testing.assert_close(field(centres, far, query), before, rtol=0, atol=0)
        assert not torch.allclose(field(centres, near, query), before)


def test_decoder_takes_one_latent_per_shape_or_per_query():
    torch.manual_seed(0)
    decoder = SdfDecoder(latent_dim=SHAPE_LATENT_DIM + SHAPE_LOCAL_DIM)
    latent, local = torch.randn(2, SHAPE_LATENT_DIM), torch.randn(2, 7, SHAPE_LOCAL_DIM)
    query = torch.rand(2, 7, 3)
    per_query = joint_latent(latent, local)
    assert per_query.shape == (2, 7, SHAPE_LATENT_DIM + SHAPE_LOCAL_DIM)
    torch.testing.assert_close(per_query[:, 3, :SHAPE_LATENT_DIM], latent)
    shared = SdfDecoder()
    torch.testing.assert_close(shared(latent, query), shared(latent[:, None].expand(-1, 7, -1), query))
    assert decoder(per_query, query).shape == (2, 7)

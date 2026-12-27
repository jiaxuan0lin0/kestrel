"""Check the installed Newton cone Hessian against the contact-cost objective."""
import numpy as np
import pytest
import torch
import warp as wp
from mujoco_warp._src import solver, types


def _cone_hessian(backend, dim, residual, friction, device):
    def array(value, dtype=wp.float32):
        return wp.array(np.asarray(value), dtype=dtype, device=device)

    jacobian = np.eye(dim, dtype=np.float32)
    impedance = array(np.ones((1, dim)))
    state = array(np.full((1, dim), int(types.ConstraintState.CONE)), wp.int32)
    done = array([False], wp.bool)
    jaref = array(residual[None])
    output = wp.zeros((1, dim, dim), device=device)
    if backend == "dense":
        row, col = np.triu_indices(dim)
        addresses = np.full((1, 6), -1, dtype=np.int32)
        addresses[0, :dim] = np.arange(dim)
        wp.launch(
            solver._update_gradient_JTCJ_dense, (1, len(row)),
            inputs=[array([1.0]), array(row, wp.int32), array(col, wp.int32),
                    array([-0.001]), array([0.0]), array([friction], types.vec5), array([dim], wp.int32),
                    array(addresses, wp.int32), array([0], wp.int32), array(jacobian[None]), impedance,
                    state, 1, array([1], wp.int32), jaref, done, 1, 1], outputs=[output], device=device,
        )
    else:
        compact = backend == "compact"
        wp.launch(
            solver._JTDACJ_sparse(compact, types.ConeType.ELLIPTIC, dim), (1, 1, 32),
            inputs=[array([1.0]), array([friction], types.vec5), array([dim], wp.int32),
                    array(np.zeros((1, dim)), wp.int32), array([[0]], wp.int32), array([[dim]], wp.int32),
                    array([1], wp.int32), array(np.full((1, dim), dim), wp.int32),
                    array((np.arange(dim) * dim)[None], wp.int32),
                    array(np.tile(np.arange(dim), dim)[None, None], wp.int32),
                    array(jacobian.reshape(1, 1, -1)), impedance, state,
                    array(np.arange(dim)[None], wp.int32), jaref, done, 1],
            outputs=[output], device=device, block_dim=32,
        )
    upper = np.triu(output.numpy()[0].astype(np.float64))
    return upper + np.triu(upper, 1).T


@pytest.mark.skipif(not torch.cuda.is_available(), reason="MuJoCo-Warp cone kernels require a GPU")
@pytest.mark.parametrize("backend", ["dense", "sparse", "compact"])
@pytest.mark.parametrize("dim", [3, 4, 6])
@pytest.mark.parametrize("magnitude", [1.0e-8, 1.0e-6, 1.0e-3])
@pytest.mark.parametrize("normal_fraction", [-0.5, 0.5])
def test_newton_elliptic_hessian_matches_cost_near_apex(backend, dim, magnitude, normal_fraction):
    friction = np.array([0.6, 0.4, 0.02, 0.03, 0.04])
    mu = friction[0]
    direction = np.arange(1, dim, dtype=np.float64)
    direction /= np.linalg.norm(direction)
    scales = np.r_[mu, friction[:dim - 1]]
    scaled = np.r_[normal_fraction * mu * magnitude, direction * magnitude]
    residual = scaled / scales
    actual = _cone_hessian(backend, dim, residual, friction, "cuda:0")

    # Differentiate the scalar cone-distance cost, independently of the
    # implementation's curvature formula and its sparse/dense assembly.
    def cost(offset):
        value = scales * (residual + offset)
        gap = value[0] - mu * np.linalg.norm(value[1:])
        return 0.5 * gap * gap / (mu * mu * (1.0 + mu * mu))

    steps = np.eye(dim) * (magnitude * 1.0e-3)
    expected = np.empty((dim, dim))
    zero = np.zeros(dim)
    for i in range(dim):
        for j in range(dim):
            if i == j:
                expected[i, i] = (cost(steps[i]) - 2 * cost(zero) + cost(-steps[i])) / (magnitude * 1.0e-3)**2
            else:
                expected[i, j] = (cost(steps[i] + steps[j]) - cost(steps[i] - steps[j])
                                  - cost(-steps[i] + steps[j]) + cost(-steps[i] - steps[j])) / (4 * (magnitude * 1.0e-3)**2)
    np.testing.assert_allclose(actual, expected, rtol=5.0e-4, atol=2.0e-5)
    assert np.linalg.eigvalsh(actual).min() >= -5.0e-6
    np.linalg.cholesky(actual + np.eye(dim) * 1.0e-4)

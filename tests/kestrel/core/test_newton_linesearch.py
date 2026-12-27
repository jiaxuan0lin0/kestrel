"""Exercise the actual line search against a piecewise-quadratic analytic optimum."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp
from mujoco_warp._src import solver, types


@pytest.mark.skipif(not torch.cuda.is_available(), reason="MuJoCo-Warp line search requires a GPU")
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("cone", [types.ConeType.ELLIPTIC, types.ConeType.PYRAMIDAL])
@pytest.mark.parametrize("budget", [1, 15])
@pytest.mark.parametrize("direction", [-1.0, 1.0])
def test_linesearch_accepts_stationary_candidate(sparse, cone, budget, direction):
    def array(value, dtype=wp.float32):
        return wp.array(np.asarray(value), dtype=dtype, device="cuda:0")

    model = SimpleNamespace(
        nv=1, is_sparse=sparse,
        opt=SimpleNamespace(
            ls_iterations=budget, solver=types.SolverType.NEWTON, cone=cone,
            tolerance=array([1.0e-6]), ls_tolerance=array([0.01]),
            impratio_invsqrt=array([1.0]), warn_overflow=False,
        ),
        stat=SimpleNamespace(meaninertia=array([1.0])),
        block_dim=SimpleNamespace(linesearch_iterative=32),
    )
    data = SimpleNamespace(
        nworld=1, njmax=1, ne=array([0], wp.int32), nf=array([0], wp.int32),
        nefc=array([1], wp.int32), nacon=array([0], wp.int32),
        qfrc_smooth=array([[2.0 * direction]]), qacc=array([[0.0]]),
        overflow=wp.zeros(1, dtype=wp.int32, device="cuda:0"),
        contact=SimpleNamespace(
            friction=wp.zeros(0, dtype=types.vec5, device="cuda:0"),
            dim=wp.zeros(0, dtype=wp.int32, device="cuda:0"),
            efc_address=wp.zeros((0, 6), dtype=wp.int32, device="cuda:0"),
        ),
        efc=SimpleNamespace(
            type=array([[int(types.ConstraintType.LIMIT_JOINT)]], wp.int32),
            id=array([[0]], wp.int32), J_rownnz=array([[1]], wp.int32),
            J_rowadr=array([[0]], wp.int32), J_colind=array([[[0]]], wp.int32),
            J=array([[[-direction]]]), D=array([[3.0]]), frictionloss=array([[0.0]]), Ma=array([[0.0]]),
        ),
    )
    context = SimpleNamespace(
        Jaref=array([[1.0]]), search=array([[direction]]), search_dot=array([1.0]),
        mv=array([[direction]]), jv=array([[-1.0]]),
        quad=wp.zeros((1, 1), dtype=wp.vec3, device="cuda:0"),
        done=array([False], wp.bool), search_unchanged=array([False], wp.bool),
        improvement=array([0.0]), alpha=array([0.0]), ls_exhausted=array([False], wp.bool),
    )
    solver._linesearch_iterative(model, data, context, fuse_jv=True)
    alpha = float(context.alpha.numpy()[0])

    # Along this ray, the cost is 0.5*a^2 - 2*a + 1.5*min(1-a, 0)^2.
    # Its initial Newton step is 2. The next candidate is the exact optimum
    # 5/4, whose zero derivative must be accepted before strict bracketing.
    assert alpha == pytest.approx(1.25, abs=1.0e-6)
    assert alpha - 2.0 - 3.0 * min(1.0 - alpha, 0.0) == pytest.approx(0.0, abs=1.0e-6)
    assert float(context.improvement.numpy()[0]) == pytest.approx(1.625)
    assert not (int(data.overflow.numpy()[0]) & int(types.OverflowType.LS_ITERATIONS))

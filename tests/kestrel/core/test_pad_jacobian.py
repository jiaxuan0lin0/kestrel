"""The pad Jacobian (core/control/pad_jacobian.py): the derivative of its own pad points, finger by finger."""

from __future__ import annotations

import torch

from manipulation.robots import H22_JOINT_NAMES
from manipulation.tasks.kestrel.core.control.pad_jacobian import FINGERS, PadJacobian


def test_the_jacobian_is_the_pad_points_derivative_and_a_finger_moves_only_its_own_pad():
    model = PadJacobian().double()
    generator = torch.Generator().manual_seed(0)
    q = 1.2 * torch.rand(6, 22, generator=generator, dtype=torch.float64) - 0.2
    jacobian = model(q)
    assert jacobian.shape == (6, 5, 3, 22)
    for row in range(len(q)):
        reference = torch.autograd.functional.jacobian(model.pads, q[row])
        # The URDF's axes are stored in single precision (unit to 1e-8).
        torch.testing.assert_close(jacobian[row], reference, rtol=0, atol=1e-8)
    # Each joint moves its own finger's pad, no other.
    moves = jacobian.abs().amax(dim=(0, 2)) > 1e-6
    owner = torch.tensor([[finger in name for name in H22_JOINT_NAMES] for finger in FINGERS])
    assert torch.equal(moves, owner) and bool(owner.sum(0).eq(1).all())
    # Lever arms of a finger's size: the pads sit 2 ... 20 cm from the palm frame, a joint moves its pad by < 0.2 m/rad.
    reach = model.pads(q).norm(dim=-1)
    assert bool((reach > 0.02).all() and (reach < 0.2).all()) and float(jacobian.abs().max()) < 0.2
    # Leading dimensions pass through.
    torch.testing.assert_close(model(q.reshape(2, 3, 22)), jacobian.reshape(2, 3, 5, 3, 22))

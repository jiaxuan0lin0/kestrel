from __future__ import annotations

from types import SimpleNamespace

import torch
import warp as wp
from isaaclab.utils.math import matrix_from_quat, quat_inv

from manipulation.controllers.palm_jacobian import CachedPalmJacobian
from manipulation.tasks.kestrel.core.control.actions import (
    BaseDeltaPoseAction,
)


class Data:

    def __init__(self):
        wp.init()
        generator = torch.Generator().manual_seed(73)
        self.poses = torch.randn(17, 5, 7, generator=generator)
        self.poses[..., 3:] = torch.nn.functional.normalize(self.poses[..., 3:], dim=-1)
        self.com = torch.randn(17, 5, 3, generator=generator) * 0.2
        self.root = torch.nn.functional.normalize(torch.randn(17, 4, generator=generator), dim=-1) * 1.7
        self.jac = torch.randn(17, 4, 6, 9, generator=generator)
        self.body_link_pose_w = SimpleNamespace(warp=wp.from_torch(self.poses, dtype=wp.transformf))
        self.root_quat_w = SimpleNamespace(warp=wp.from_torch(self.root, dtype=wp.quatf), torch=self.root)
        self.body_com_jacobian_w = SimpleNamespace(warp=wp.from_torch(self.jac))
        self.com_reads = 0

    @property
    def body_com_pos_b(self):
        self.com_reads += 1
        return SimpleNamespace(torch=self.com, warp=wp.from_torch(self.com, dtype=wp.vec3f))

    def reference(self):
        jac = self.jac[:, 1, :, [6, 1, 8]].clone()
        q = self.poses[:, 2, 3:]
        xyz = q[:, :3]
        cross = 2 * torch.linalg.cross(xyz, self.com[:, 2])
        offset = self.com[:, 2] + q[:, 3:] * cross + torch.linalg.cross(xyz, cross)
        jac[:, :3, :] -= torch.linalg.cross(jac[:, 3:, :].transpose(1, 2), offset[:, None, :].expand(-1, 3, -1)).transpose(1, 2)
        rotation = matrix_from_quat(quat_inv(self.root))
        return torch.cat((rotation @ jac[:, :3, :], rotation @ jac[:, 3:, :]), dim=1)

def test_selected_jacobian_handles_rotated_frames_offsets_and_reordered_joints():
    data = Data()
    calculator = CachedPalmJacobian(17, 2, 1, [6, 1, 8], 'cpu')
    torch.testing.assert_close(calculator.compute(data), data.reference(), rtol=2e-05, atol=2e-06)
    data.jac.mul_(0.4)
    data.poses[..., 3:] = torch.roll(data.poses[..., 3:], shifts=1, dims=-1)
    torch.testing.assert_close(calculator.compute(data), data.reference(), rtol=2e-05, atol=2e-06)
    assert data.com_reads == 1

def test_com_cache_is_independent_and_refreshes_after_invalidation():
    data = Data()
    calculator = CachedPalmJacobian(17, 2, 1, [6, 1, 8], 'cpu')
    before = calculator.compute(data).clone()
    data.com[3, 2] += torch.tensor([0.1, -0.2, 0.3])
    torch.testing.assert_close(calculator.compute(data), before, rtol=0, atol=0)
    action = BaseDeltaPoseAction.__new__(BaseDeltaPoseAction)
    action._cached_palm_jacobian = calculator
    action.invalidate_palm_jacobian_cache()
    torch.testing.assert_close(calculator.compute(data), data.reference(), rtol=2e-05, atol=2e-06)
    assert data.com_reads == 2
    assert not torch.equal(calculator.output[3], before[3])

def test_partial_environment_reset_invalidates_the_com_cache():
    from tests.kestrel.core.test_actions import _action_terms
    base, _ = _action_terms(3)
    invalidations = []
    base._cached_palm_jacobian = SimpleNamespace(invalidate=lambda: invalidations.append(True))
    base.reset([1])
    assert invalidations == [True]

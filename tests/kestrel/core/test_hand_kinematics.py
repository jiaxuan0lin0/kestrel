"""The batched hand forward kinematics (core/sensing/hand_kinematics.py) equals the deployment URDF's float64 link
frames (robots/h22_hand_geometry.H22HandGeometry) on a palm pose, within float32 rounding."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from manipulation.robots import FLOATING_BASE_JOINT_NAMES, H22_JOINT_NAMES, H22_PALM_BODY_NAME
from manipulation.robots.h22_hand_geometry import H22HandGeometry, quaternion_matrix
from manipulation.tasks.kestrel.core.sensing.hand_kinematics import HandLinkKinematics
from manipulation.tasks.kestrel.shape.keypoints import load_hand_keypoints


class _Robot:
    """find_joints over an articulation order with the base joints first and the hand joints shuffled."""

    def __init__(self, order):
        self.order = list(order)

    def find_joints(self, names, preserve_order=True):
        assert preserve_order
        return [self.order.index(name) for name in names], list(names)


@pytest.mark.parametrize("device", ["cpu", *(["cuda:0"] if torch.cuda.is_available() else [])])
def test_link_poses_equal_the_urdf_link_frames_on_the_palm(device):
    rng = np.random.default_rng(5)
    hand = list(H22_JOINT_NAMES)
    order = list(FLOATING_BASE_JOINT_NAMES) + [hand[k] for k in rng.permutation(len(hand))]
    _, links, _ = load_hand_keypoints()
    links = sorted(set(links) | {H22_PALM_BODY_NAME})
    n = 32
    kinematics = HandLinkKinematics(_Robot(order), links, n, device)
    joints = rng.uniform(-0.6, 1.6, (n, len(order))).astype(np.float32)
    position = rng.uniform(-0.5, 0.5, (n, 3))
    rotation = rng.normal(size=(n, 4))
    rotation[:, 3] = np.abs(rotation[:, 3]) + 0.5
    rotation /= np.linalg.norm(rotation, axis=1, keepdims=True)
    palm = np.concatenate((position, rotation), 1).astype(np.float32)
    out = kinematics(torch.as_tensor(joints, device=device), torch.as_tensor(palm, device=device)).cpu().numpy()
    geometry = H22HandGeometry()
    worst_position = worst_rotation = 0.0
    for env in range(n):
        frames = geometry.link_frames(joints[env, [order.index(name) for name in hand]].astype(np.float64))
        palm_r = quaternion_matrix(palm[env, 3:].astype(np.float64))
        for k, link in enumerate(links):
            link_r, link_t = frames[link]
            expected_p = palm[env, :3].astype(np.float64) + palm_r @ link_t
            expected_r = palm_r @ link_r
            worst_position = max(worst_position, float(np.abs(out[env, k, :3] - expected_p).max()))
            cosine = (np.trace(quaternion_matrix(out[env, k, 3:].astype(np.float64)).T @ expected_r) - 1.0) / 2.0
            worst_rotation = max(worst_rotation, math.acos(min(1.0, max(-1.0, cosine))))
    # The palm itself is the reading, bit for bit.
    assert np.array_equal(out[:, links.index(H22_PALM_BODY_NAME)], palm)
    assert worst_position < 2e-6 and worst_rotation < 2e-6, (worst_position, worst_rotation)

from __future__ import annotations

from manipulation.tasks.kestrel.core.checkpoint.store import require_equal


def _roundtrip_shared(shared, stage='contact_sapg'):
    import io

    from manipulation.tasks.kestrel.core.checkpoint import schema, store
    actor = {'weight': torch.tensor([0.25, -0.75])}
    contract = {'shared': shared, 'stage': {}, 'training': {}}
    state = {'target_sampler': {}}
    payload = store.payload({'actor_state_dict': actor, 'critic_state_dict': {}, 'optimizer_state_dict': {}}, 7, stage, contract, state, [], None)
    stream = io.BytesIO()
    torch.save(payload, stream)
    stream.seek(0)
    restored = torch.load(stream, weights_only=True)
    header = schema.read_header(restored)
    require_equal(header.contract, contract, {}, what='fresh shared contract')
    assert header.stage == stage and restored['iter'] == 7
    torch.testing.assert_close(restored['actor_state_dict']['weight'], actor['weight'], rtol=0, atol=0)
import math
from types import SimpleNamespace

import pytest
import torch

from tests.kestrel.fakes import LiveSensing

from manipulation.controllers import H22MITController, H22MITControllerCfg
from manipulation.robots.h22_common import h22_urdf_joint_limits_rad
from manipulation.h22_hand import H22_JOINT_NAMES
from manipulation.h22_joint_limits import h22_joint_limits_rad
from manipulation.tasks.kestrel.core.control.actions import H22MITAction
from tests.kestrel.core.test_observations import _TensorProperty

THUMB_CMC_AA = H22_JOINT_NAMES.index('right_thumb_CMC_AA')
BASE = 6
MECHANICAL = torch.tensor(h22_joint_limits_rad(kind="hard"), dtype=torch.float64)
SOFT = torch.tensor(h22_joint_limits_rad(kind="soft"), dtype=torch.float64)

def test_vendor_urdf_keeps_its_historical_ranges_in_canonical_order():
    limits = h22_urdf_joint_limits_rad()
    assert len(limits) == len(H22_JOINT_NAMES)
    assert limits[THUMB_CMC_AA] == pytest.approx((math.radians(-20.0), math.radians(20.0)), abs=0.0001)
    index_dip = limits[H22_JOINT_NAMES.index('right_index_DIP')]
    assert index_dip == pytest.approx((0.0, math.radians(80.0)), abs=0.0001)
    with pytest.raises(ValueError, match='no limits'):
        h22_urdf_joint_limits_rad(('right_thumb_CMC_AA', 'not_a_joint'))

class _Articulation:
    """Articulation stand-in: like Isaac Lab, the limit write updates the joint and soft limit buffers."""

    def __init__(self, working):
        self.data = SimpleNamespace(joint_pos_limits=_TensorProperty(working.clone()), soft_joint_pos_limits=_TensorProperty(working.clone()), joint_pos=_TensorProperty(torch.zeros(working.shape[:2], dtype=working.dtype)))

    def write_joint_position_limit_to_sim_index(self, *, limits, joint_ids, warn_limit_violation):
        self.data.joint_pos_limits.torch[:, joint_ids] = limits
        self.data.soft_joint_pos_limits.torch[:, joint_ids] = limits

def _working(n=3):
    """Base joints +-2 rad; hand joints start with the old authored working limits."""
    working = torch.zeros(n, BASE + 22, 2, dtype=torch.float64)
    working[:, :BASE] = torch.tensor([-2.0, 2.0], dtype=torch.float64)
    working[:, BASE:] = SOFT
    return working

def _hand_owner(working):
    return SimpleNamespace(_asset=_Articulation(working), _joint_ids=list(range(BASE, BASE + 22)), _joint_names=list(H22_JOINT_NAMES),
                           _sensor_model=LiveSensing)

def test_physx_uses_hard_limits_and_commands_and_soft_buffers_keep_soft_limits():
    working = _working()
    owner = _hand_owner(working)
    commands = H22MITAction._apply_mechanical_stops(owner)
    torch.testing.assert_close(commands, working[:, BASE:])
    limits = owner._asset.data.joint_pos_limits.torch
    torch.testing.assert_close(limits[:, BASE:], MECHANICAL.expand(len(working), -1, -1))
    torch.testing.assert_close(limits[:, :BASE], working[:, :BASE], msg='the floating base keeps its limits')
    torch.testing.assert_close(owner._asset.data.soft_joint_pos_limits.torch[:, BASE:], commands)
    torch.testing.assert_close(owner._asset.data.soft_joint_pos_limits.torch[:, :BASE], working[:, :BASE])
    assert commands[0, 17, 1] == pytest.approx(math.radians(15.0))
    assert limits[0, BASE + 17, 1] == pytest.approx(math.radians(25.0))
    for index in (5, 9, 13, 18):
        assert commands[0, index, 0] == pytest.approx(math.radians(-10.0))
        assert limits[0, BASE + index, 0] == commands[0, index, 0]

def test_commands_clamp_at_the_working_range_inside_the_mechanical_stops():
    n = 2
    owner = _hand_owner(_working(n))
    owner._command_joint_limits = H22MITAction._apply_mechanical_stops(owner)
    owner._controller = H22MITController(H22MITControllerCfg(), num_envs=n, num_joints=22, device='cpu')
    owner._raw_actions = torch.zeros(n, 44)
    owner._fixed_feedforward_increment = torch.ones(n, 22)
    owner._fixed_feedforward_scale = torch.full((n, 22), 2.0)
    owner._feedforward_discard = SimpleNamespace(value=torch.zeros(n, 22))
    owner._asset.data.joint_pos =_TensorProperty(torch.zeros(n, BASE + 22))
    owner._asset.data.joint_pos_limits = _TensorProperty(owner._asset.data.joint_pos_limits.torch.float())
    owner._command_joint_limits = owner._command_joint_limits.float()
    owner.command_joint_limits = H22MITAction.command_joint_limits.fget(owner)
    owner._fixed_coupled_limits = None  # the scalar soft range: coupled side soft limits off, as on main
    owner.command_joint_limits_at = lambda q: H22MITAction.command_joint_limits_at(owner, q)
    torch.testing.assert_close(owner.command_joint_limits, owner._command_joint_limits)
    owner._controller.reset(torch.zeros(n, 22))
    pushes = torch.zeros(n, 44)
    pushes[:, THUMB_CMC_AA] = -50.0
    for _ in range(40):
        H22MITAction.process_actions(owner, pushes)
    target = owner._controller.joint_pos_target[:, THUMB_CMC_AA]
    torch.testing.assert_close(target, owner._command_joint_limits[:, THUMB_CMC_AA, 0], atol=1e-06, rtol=0.0)
    assert target.max().item() == pytest.approx(math.radians(-18.0), abs=0.001), 'the working-range bound'
    assert (target > owner._asset.data.joint_pos_limits.torch[:, BASE + THUMB_CMC_AA, 0] + math.radians(1.5)).all()
    pushes.zero_()
    pushes[:, 17] = 50.0
    pushes[:, (5, 9, 13, 18)] = -50.0
    for _ in range(40):
        H22MITAction.process_actions(owner, pushes)
    assert owner._controller.joint_pos_target[0, 17] == pytest.approx(math.radians(15.0), abs=1e-6)
    for index in (5, 9, 13, 18):
        assert owner._controller.joint_pos_target[0, index] == pytest.approx(math.radians(-10.0), abs=1e-6)

def test_shared_contract_storage_round_trip():
    _roundtrip_shared({"supplemental": {"value": 1}})

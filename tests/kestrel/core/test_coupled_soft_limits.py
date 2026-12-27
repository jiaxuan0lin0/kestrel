"""Firmware coupled soft limits of the side (AA) joints, without starting Isaac Sim.

They are opt-in (H22MITActionCfg.coupled_side_soft_limits); off, the hand keeps the scalar soft range of main.
"""

import hashlib
import math
from types import SimpleNamespace

import pytest
import torch

from tests.kestrel.fakes import LiveSensing, attach_target_command

from manipulation.controllers import H22MITController, H22MITControllerCfg
from manipulation.h22_coupled_limits import (
    H22_COUPLED_JOINT_LIMIT_PROFILE,
    H22_COUPLED_LIMITS_PATH,
    CoupledSoftLimits,
    h22_coupled_limits_contract,
    h22_coupled_side_tables,
    side_limits,
)
from manipulation.h22_hand import H22_JOINT_NAMES
from manipulation.h22_joint_limits import H22_JOINT_LIMIT_PROFILE, h22_joint_limits_rad
from manipulation.tasks.kestrel.core.checkpoint.shared_contract import hand_stops_contract
from manipulation.tasks.kestrel.core.control.actions import H22MITAction, H22MITActionCfg
from tests.kestrel.core.test_observations import _TensorProperty

PAIRS = {"THUMB_CMC": ("right_thumb_CMC_FE", "right_thumb_CMC_AA"), "THUMB_MCP": ("right_thumb_MCP_FE", "right_thumb_MCP_AA"),
         "INDEX_MCP": ("right_index_MCP_FE", "right_index_MCP_AA"), "MIDDLE_MCP": ("right_middle_MCP_FE", "right_middle_MCP_AA"),
         "RING_MCP": ("right_ring_MCP_FE", "right_ring_MCP_AA"), "PINKY_MCP": ("right_pinky_MCP_FE", "right_pinky_MCP_AA")}
SOFT = torch.tensor(h22_joint_limits_rad(kind="soft"))
SIDES = [H22_JOINT_NAMES.index(side) for _, side in PAIRS.values()]
BASE = 6


def firmware_replica(partner_rad, entries, soft_lo, soft_hi):
    """Scalar replica of the firmware's calculateDifferentialLimitsFromLookupTable plus its soft-range clamp."""
    x = math.degrees(partner_rad) + 49.0
    if x < 0.0:
        lo, hi = entries[0]
    elif x >= 179.0:
        lo, hi = entries[179]
    else:
        i = int(x)
        f = x - i
        lo = entries[i][0] + f * (entries[i + 1][0] - entries[i][0])
        hi = entries[i][1] + f * (entries[i + 1][1] - entries[i][1])
    return max(lo, soft_lo), min(hi, soft_hi)


def test_tables_are_the_decoded_firmware_pairs_and_values():
    pairs = {p["key"]: p for p in h22_coupled_side_tables()["pairs"]}
    assert set(pairs) == set(PAIRS)
    for key, (partner, side) in PAIRS.items():
        assert (pairs[key]["partner_joint"], pairs[key]["side_joint"]) == (partner, side)
        assert pairs[key]["side_id"] == pairs[key]["partner_id"] + 1 == H22_JOINT_NAMES.index(side)
    rad = math.radians
    assert pairs["THUMB_CMC"]["entries"][0] == pytest.approx([rad(-18.0), 0.0175], abs=1e-4)
    assert pairs["THUMB_CMC"]["entries"][105] == pytest.approx([rad(-18.0), rad(18.0)], abs=1e-4)
    assert pairs["INDEX_MCP"]["entries"][30] == pytest.approx([rad(-18.0), 0.1299], abs=1e-4)
    assert pairs["RING_MCP"]["entries"][120] == pytest.approx([-0.2638, rad(18.0)], abs=1e-4)
    assert pairs["RING_MCP"]["entries"] == pairs["PINKY_MCP"]["entries"]
    # The firmware stores +-0.3142 rad (18.002 deg); the soft range (+-18 deg) clamps it afterwards.
    assert all(e == pytest.approx([rad(-18.0), rad(18.0)], abs=1e-4) for e in pairs["THUMB_MCP"]["entries"])
    for side in SIDES:
        assert SOFT[side].tolist() == pytest.approx([rad(-18.0), rad(18.0)], abs=1e-6), "the side joints' soft range"


@pytest.mark.parametrize("key", sorted(PAIRS))
def test_vectorized_rule_equals_the_firmware_replica(key):
    entries = {p["key"]: p for p in h22_coupled_side_tables()["pairs"]}[key]["entries"]
    side = H22_JOINT_NAMES.index(PAIRS[key][1])
    lo_soft, hi_soft = float(SOFT[side, 0]), float(SOFT[side, 1])
    generator = torch.Generator().manual_seed(42)
    partner = torch.cat((torch.rand(4096, 1, generator=generator, dtype=torch.float64) * 220.0 - 70.0,
                         torch.arange(-49, 131, dtype=torch.float64).unsqueeze(-1),
                         torch.tensor([[-180.0], [179.0], [130.0], [-49.0]], dtype=torch.float64)))
    partner = torch.deg2rad(partner)
    lower, upper = side_limits(partner, torch.tensor([entries], dtype=torch.float64))
    expected = torch.tensor([firmware_replica(float(x), entries, lo_soft, hi_soft) for x in partner[:, 0]],
                            dtype=torch.float64)
    torch.testing.assert_close(lower[:, 0].clamp_min(lo_soft), expected[:, 0], rtol=0, atol=1e-9)
    torch.testing.assert_close(upper[:, 0].clamp_max(hi_soft), expected[:, 1], rtol=0, atol=1e-9)


def test_limits_replace_only_the_side_joints_and_clip_uses_the_commanded_partner():
    limits = CoupledSoftLimits(H22_JOINT_NAMES, SOFT)
    generator = torch.Generator().manual_seed(7)
    q = SOFT[:, 0] + torch.rand(256, len(H22_JOINT_NAMES), generator=generator) * (SOFT[:, 1] - SOFT[:, 0])
    out = limits.limits(q)
    others = [j for j in range(len(H22_JOINT_NAMES)) if j not in SIDES]
    torch.testing.assert_close(out[:, others], SOFT[others].expand(len(q), -1, -1))
    tables = {p["side_joint"]: p["entries"] for p in h22_coupled_side_tables()["pairs"]}
    for partner, side in PAIRS.values():
        j, k = H22_JOINT_NAMES.index(partner), H22_JOINT_NAMES.index(side)
        expected = torch.tensor([firmware_replica(float(x), tables[side], float(SOFT[k, 0]), float(SOFT[k, 1]))
                                 for x in q[:, j]])
        torch.testing.assert_close(out[:, k], expected, rtol=0, atol=2e-6)
        assert (out[:, k, 0] <= 0.0).all() and (out[:, k, 1] >= 0.0).all(), "every coupled range contains zero"
    command = q * 3.0
    clipped = limits.clip(command)
    scalar = torch.minimum(torch.maximum(command, SOFT[:, 0]), SOFT[:, 1])
    torch.testing.assert_close(clipped[:, others], scalar[:, others])
    bound = limits.limits(clipped)
    assert ((clipped >= bound[..., 0] - 1e-6) & (clipped <= bound[..., 1] + 1e-6)).all()


class _Articulation:
    def __init__(self, n):
        working = torch.zeros(n, BASE + len(H22_JOINT_NAMES), 2)
        working[:, :BASE] = torch.tensor([-2.0, 2.0])
        working[:, BASE:] = SOFT
        self.data = SimpleNamespace(joint_pos_limits=_TensorProperty(working.clone()),
                                    soft_joint_pos_limits=_TensorProperty(working.clone()),
                                    joint_pos=_TensorProperty(torch.zeros(n, BASE + len(H22_JOINT_NAMES))))
        self.written = {}
        attach_target_command(self, self.written)

    def write_joint_position_limit_to_sim_index(self, *, limits, joint_ids, warn_limit_violation):
        self.data.joint_pos_limits.torch[:, joint_ids] = limits
        self.data.soft_joint_pos_limits.torch[:, joint_ids] = limits


def _action(n, coupled=True):
    """The real action methods on CPU stand-ins, with the coupled side soft limits on (as the action term builds them
    for ``cfg.coupled_side_soft_limits``) or off (main)."""
    owner = SimpleNamespace(_asset=_Articulation(n), _joint_ids=list(range(BASE, BASE + len(H22_JOINT_NAMES))),
                            _joint_names=list(H22_JOINT_NAMES), _sensor_model=LiveSensing)
    owner._command_joint_limits = H22MITAction._apply_mechanical_stops(owner)
    owner._joint_ids = torch.arange(BASE, BASE + len(H22_JOINT_NAMES))  # tensor ids: no Warp setter arrays on CPU
    owner._fixed_coupled_limits = (CoupledSoftLimits(tuple(H22_JOINT_NAMES), owner._command_joint_limits[0])
                                   if coupled else None)
    owner.command_joint_limits_at = lambda q: H22MITAction.command_joint_limits_at(owner, q)
    owner.command_joint_limits = H22MITAction.command_joint_limits.fget(owner)
    owner._controller = H22MITController(H22MITControllerCfg(), num_envs=n, num_joints=len(H22_JOINT_NAMES),
                                            device="cpu")
    owner._controller.record_discarded_requests()
    owner._controller.reset(torch.zeros(n, len(H22_JOINT_NAMES)))
    owner._raw_actions = torch.zeros(n, 2 * len(H22_JOINT_NAMES))
    owner._fixed_feedforward_increment = torch.ones(n, len(H22_JOINT_NAMES))
    # The held feed-forward bound (effort limit E) and its discard record; far beyond this test's torques.
    owner._fixed_feedforward_scale = torch.full((n, len(H22_JOINT_NAMES)), 1.0e3)
    owner._feedforward_discard = SimpleNamespace(value=torch.zeros(n, len(H22_JOINT_NAMES)))
    owner._reset_command = torch.zeros(n, len(H22_JOINT_NAMES))
    owner._reset_feedforward = torch.zeros_like(owner._reset_command)
    owner._reset_command_pending = torch.zeros(n, dtype=torch.bool)
    return owner


def test_the_hand_action_clamps_held_and_sent_targets_to_the_coupled_range():
    n = 2
    owner = _action(n)
    names = H22_JOINT_NAMES
    cmc_fe, cmc_aa = names.index("right_thumb_CMC_FE"), names.index("right_thumb_CMC_AA")
    ring_aa, thumb_ip = names.index("right_ring_MCP_AA"), names.index("right_thumb_IP")
    q = owner._asset.data.joint_pos.torch
    q[:, BASE + cmc_fe] = torch.tensor([math.radians(-5.0), math.radians(60.0)])
    pushes = torch.zeros(n, 2 * len(names))
    pushes[:, cmc_aa] = 50.0
    pushes[:, ring_aa] = -50.0
    pushes[:, thumb_ip] = 50.0
    for _ in range(60):
        H22MITAction.process_actions(owner, pushes)
    held = owner._controller.joint_pos_target
    bounds = owner._fixed_coupled_limits.limits(q[:, BASE:])
    torch.testing.assert_close(held[:, cmc_aa], bounds[:, cmc_aa, 1])
    assert math.degrees(float(held[0, cmc_aa])) == pytest.approx(2.7, abs=0.3), "FE -5 deg: the coupled upper bound"
    assert math.degrees(float(held[1, cmc_aa])) == pytest.approx(18.0, abs=1e-4), "FE 60 deg: the scalar soft bound"
    torch.testing.assert_close(held[:, ring_aa], bounds[:, ring_aa, 0])
    assert math.degrees(float(held[0, ring_aa])) == pytest.approx(-2.0, abs=0.2), "ring MCP FE 0 deg"
    torch.testing.assert_close(held[:, thumb_ip], SOFT[thumb_ip, 1].expand(n))
    discarded = owner._controller.discarded_request
    assert (discarded[:, cmc_aa] > 0).all() and (discarded[:, ring_aa] > 0).all(), "the over-limit cost sees the push"
    torch.testing.assert_close(owner._controller.safe_joint_pos_limits[:, cmc_aa], bounds[:, cmc_aa])

    # Every physics step the sent side targets are clamped at the joints measured then; the held target is kept.
    owner._controller._joint_pos_target[:, cmc_aa] = math.radians(15.0)
    owner._controller._joint_pos_target[:, ring_aa] = math.radians(-12.0)
    held_before = owner._controller.joint_pos_target.clone()
    H22MITAction.apply_actions(owner)
    sent = owner._asset.written["set_position_index"]["value"]
    torch.testing.assert_close(sent[0, cmc_aa], bounds[0, cmc_aa, 1])
    assert sent[1, cmc_aa] == pytest.approx(math.radians(15.0)), "inside the coupled range at FE 60 deg"
    torch.testing.assert_close(sent[:, ring_aa], bounds[:, ring_aa, 0])
    others = [j for j in range(len(names)) if j not in (cmc_aa, ring_aa)]
    torch.testing.assert_close(sent[:, others], held_before[:, others])
    torch.testing.assert_close(owner._controller.joint_pos_target, held_before)
    torch.testing.assert_close(owner._asset.written["set_effort_index"]["value"], owner._controller.feedforward_effort)


def test_reset_commands_must_lie_in_the_coupled_range_they_define():
    owner = _action(2)
    names = H22_JOINT_NAMES
    cmc_fe, cmc_aa = names.index("right_thumb_CMC_FE"), names.index("right_thumb_CMC_AA")
    command = torch.zeros(1, len(names))
    command[0, cmc_fe] = math.radians(-5.0)
    command[0, cmc_aa] = math.radians(2.0)
    H22MITAction.set_reset_command(owner, torch.tensor([0]), command)
    assert bool(owner._reset_command_pending[0])
    command[0, cmc_aa] = math.radians(9.0)
    with pytest.raises(ValueError, match="command range"):
        H22MITAction.set_reset_command(owner, torch.tensor([1]), command)
    command[0, cmc_fe] = math.radians(60.0)
    H22MITAction.set_reset_command(owner, torch.tensor([1]), command)


def test_the_hand_stops_contract_records_the_coupled_tables():
    entry = hand_stops_contract(None, coupled_side_soft_limits=True)
    coupled = entry["coupled_soft_limits"]
    assert coupled == h22_coupled_limits_contract()
    assert coupled["sha256"] == hashlib.sha256(H22_COUPLED_LIMITS_PATH.read_bytes()).hexdigest()
    assert coupled["kind"] == "firmware_coupled_side_soft_limits" and coupled["firmware_release"] == "v3.0.11"
    assert coupled["pairs"] == [list(pair) for pair in PAIRS.values()]
    assert entry["profile"] == H22_COUPLED_JOINT_LIMIT_PROFILE and entry["profile"].endswith("_coupled_side_v3")


def test_the_coupling_is_off_by_default_and_the_default_contract_is_the_scalar_one():
    assert H22MITActionCfg(asset_name="robot").coupled_side_soft_limits is False
    scalar, coupled = hand_stops_contract(None), hand_stops_contract(None, coupled_side_soft_limits=True)
    assert scalar["profile"] == H22_JOINT_LIMIT_PROFILE and "coupled_soft_limits" not in scalar
    # Same tables otherwise; the profile keeps checkpoints of the two kinds from loading into each other.
    assert coupled["profile"] != scalar["profile"]
    assert {k: v for k, v in coupled.items() if k not in ("profile", "coupled_soft_limits")} == \
        {k: v for k, v in scalar.items() if k != "profile"}


def test_without_the_coupling_side_targets_saturate_at_the_scalar_soft_range():
    n = 2
    owner = _action(n, coupled=False)
    names = H22_JOINT_NAMES
    cmc_fe, cmc_aa = names.index("right_thumb_CMC_FE"), names.index("right_thumb_CMC_AA")
    ring_aa = names.index("right_ring_MCP_AA")
    q = owner._asset.data.joint_pos.torch
    q[:, BASE + cmc_fe] = torch.tensor([math.radians(-5.0), math.radians(60.0)])
    torch.testing.assert_close(owner.command_joint_limits_at(q[:, BASE:]), owner._command_joint_limits)
    pushes = torch.zeros(n, 2 * len(names))
    pushes[:, cmc_aa] = 50.0
    pushes[:, ring_aa] = -50.0
    for _ in range(60):
        H22MITAction.process_actions(owner, pushes)
    held = owner._controller.joint_pos_target
    # 18 deg at FE -5 deg too, where the coupled range would end near 2.7 deg.
    torch.testing.assert_close(held[:, cmc_aa], SOFT[cmc_aa, 1].expand(n))
    torch.testing.assert_close(held[:, ring_aa], SOFT[ring_aa, 0].expand(n))
    H22MITAction.apply_actions(owner)
    torch.testing.assert_close(owner._asset.written["set_position_index"]["value"], held)
    # A reset command outside the coupled range (9 deg at FE -5 deg) but inside the scalar one is accepted.
    command = torch.zeros(1, len(names))
    command[0, cmc_fe] = math.radians(-5.0)
    command[0, cmc_aa] = math.radians(9.0)
    H22MITAction.set_reset_command(owner, torch.tensor([1]), command)
    assert bool(owner._reset_command_pending[1])

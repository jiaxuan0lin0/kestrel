"""Firmware scalar bounds and canonical name mapping, without starting Isaac Sim."""

import math

import pytest

from manipulation.h22_hand import H22_JOINT_NAMES
from manipulation.h22_joint_limits import h22_firmware_joint_limits_rad, h22_joint_limits_rad


def test_current_wave_bounds_keep_soft_margins_and_expand_pinky_cmc():
    soft = h22_joint_limits_rad(kind="soft")
    hard = h22_joint_limits_rad(kind="hard")
    assert len(soft) == len(hard) == 22
    assert soft[17] == pytest.approx((0.0, math.radians(15.0)), abs=1e-7)
    assert hard[17] == pytest.approx((0.0, math.radians(25.0)), abs=1e-7)
    for index in (5, 9, 13, 18):
        assert soft[index] == pytest.approx((math.radians(-10.0), math.radians(84.0)), abs=1e-7)
        assert hard[index] == pytest.approx((math.radians(-10.0), math.radians(90.0)), abs=1e-7)
        assert hard[index][0] == soft[index][0]
    for (soft_lo, soft_hi), (hard_lo, hard_hi) in zip(soft, hard):
        assert hard_lo <= soft_lo < soft_hi <= hard_hi


def test_project_override_preserves_raw_firmware_evidence_and_every_other_bound():
    raw_soft = h22_firmware_joint_limits_rad(kind="soft")
    raw_hard = h22_firmware_joint_limits_rad(kind="hard")
    soft = h22_joint_limits_rad(kind="soft")
    hard = h22_joint_limits_rad(kind="hard")
    for index in range(22):
        if index == 17:
            assert raw_soft[index][1] == pytest.approx(math.radians(25.0), abs=1e-7)
            assert soft[index] == (raw_soft[index][0], math.radians(15.0))
        else:
            assert soft[index] == raw_soft[index]
        if index in (5, 9, 13, 18):
            assert raw_hard[index][0] == pytest.approx(math.radians(-50.0), abs=1e-7)
            assert hard[index] == (soft[index][0], raw_hard[index][1])
        else:
            assert hard[index] == raw_hard[index]


def test_bounds_follow_joint_names_when_reordered_or_subset():
    names = ("right_pinky_CMC", "right_thumb_CMC_AA", "right_index_MCP_FE")
    for kind in ("soft", "hard"):
        source = dict(zip(H22_JOINT_NAMES, h22_joint_limits_rad(kind=kind)))
        assert h22_joint_limits_rad(names, kind=kind) == tuple(source[name] for name in names)
    with pytest.raises(ValueError, match="No H22 firmware limits"):
        h22_joint_limits_rad(("not_a_joint",))
    with pytest.raises(ValueError, match="kind"):
        h22_joint_limits_rad(kind="demo")

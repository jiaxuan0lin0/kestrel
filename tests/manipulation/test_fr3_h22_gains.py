"""The gains the simulated robot runs with are the real robot's: the arm's drive table and the hand's MIT gains, equal in
the two joints of each coupled pair (the hand's SDK refuses unequal ones)."""

from __future__ import annotations

import pytest
import warp as wp

import newton
from newton.solvers import SolverMuJoCo

from manipulation.robots import H22_JOINT_NAMES
from manipulation.robots.fr3_h22_cfg import FR3_H22_CFG, FR3_H22_USD_PATH
from manipulation.robots.fr3_h22_geometry import FR3_JOINT_NAMES

HAND_GAINS = {  # Kp [N m/rad], Kd [N m s/rad]
    "thumb_CMC": (13.375, 0.355), "thumb_MCP": (23.49, 0.38), "thumb_IP": (1.623, 0.0454), "pinky_CMC": (1.75, 0.0254),
    **{f"{finger}_{joint}": gains for finger in ("index", "middle", "ring", "pinky")
       for joint, gains in (("MCP", (4.017, 0.157)), ("PIP", (1.623, 0.0454)), ("DIP", (0.62, 0.012)))},
}


def test_the_arm_drive_is_the_robots_table():
    drive = FR3_H22_CFG.actuators["fr3_arm"]
    assert [drive.stiffness[name] for name in FR3_JOINT_NAMES] == [600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 60.0]
    assert [drive.damping[name] for name in FR3_JOINT_NAMES] == [50.0, 50.0, 50.0, 50.0, 10.0, 10.0, 5.0]


def test_the_composed_asset_carries_the_hands_gains():
    """Read from the Newton model of the composed asset, what the hand's explicit PD runs with."""
    builder = newton.ModelBuilder()
    SolverMuJoCo.register_custom_attributes(builder)
    builder.add_usd(str(FR3_H22_USD_PATH), floating=False, load_visual_shapes=False)
    with wp.ScopedDevice("cpu"):
        model = builder.finalize()
    dof = {label.split("/")[-1]: model.joint_qd_start.numpy()[j] for j, label in enumerate(model.joint_label)}
    found = {}
    for actuator in model.actuators:
        indices = actuator.indices.numpy().tolist()
        kp, kd = actuator.control.kp.numpy(), actuator.control.kd.numpy()
        found.update({int(i): (float(p), float(d)) for i, p, d in zip(indices, kp, kd)})
    for name in H22_JOINT_NAMES:
        joint = name.removeprefix("right_").removesuffix("_FE").removesuffix("_AA")
        assert found[int(dof[name])] == pytest.approx(HAND_GAINS[joint], rel=1e-5), name

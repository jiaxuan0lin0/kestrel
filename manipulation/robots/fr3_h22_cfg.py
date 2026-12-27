"""The right H22 hand (MIT mode) on a Franka FR3 through the 90-degree L-bracket.

The composed Newton asset (the mount's, fr3_h22_geometry.HAND_MOUNT.usd: for the default V3 AxialNut adapter
assets/robots/fr3_h22/fr3_h22_hifi_newton.usda; built by scripts/kestrel/build_fr3_h22_hifi_newton_asset.py)
is one articulation of 29 DOF: the FR3's seven joints and the hand converted from the official high-fidelity MJCF, with
the official MIT USD's effort and velocity limits and Kp / Kd as its angular drives; the asset sets the two joints of a
coupled pair to equal gains, as the hand's SDK demands (the build script's HAND_PAIR_GAINS).
"""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

from .fr3_h22_geometry import (
    FR3_ARMATURE_KG_M2,
    FR3_DAMPING_NM_S_RAD,
    FR3_EFFORT_LIMITS_NM,
    FR3_FRICTION_NM,
    FR3_JOINT_NAMES,
    FR3_STIFFNESS_NM_RAD,
    FR3_VELOCITY_LIMITS_RAD_S,
    HAND_MOUNT,
)
from .h22_common import PROJECT_ROOT, H22_HOME_JOINT_POS, H22_JOINT_NAMES

FR3_H22_USD_PATH = PROJECT_ROOT / HAND_MOUNT.usd
FR3_H22_ALL_JOINT_NAMES: tuple[str, ...] = FR3_JOINT_NAMES + H22_JOINT_NAMES

# The FR3 base (link0) in the environment frame: 0.50 m behind the object's nominal start, identity orientation (+x
# toward the object), its mounting face at the table-top height (z = 0). Until 11-25 0.40 m (the user moved the table
# and the object region 10 cm farther from the base; the table and every rule stay in the environment frame).
FR3_BASE_POSITION_M: tuple[float, float, float] = (-0.50, 0.0, 0.0)
FR3_BASE_QUATERNION_XYZW: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

# The home configuration (user, 11-19): the FR3 ready pose of the user's earlier composed asset. With the
# S2 bracket the palm is at (0.382, 0, 0.545) m in the base frame, palm straight down, fingers +x; smallest joint margin
# 0.69 rad (J4).
FR3_HOME_JOINT_POS_RAD: tuple[float, ...] = (0.0, -math.pi / 4.0, 0.0, -3.0 * math.pi / 4.0, 0.0, math.pi / 2.0,
                                             math.pi / 4.0)
FR3_HOME_JOINT_POS: dict[str, float] = dict(zip(FR3_JOINT_NAMES, FR3_HOME_JOINT_POS_RAD))
FR3_H22_HOME_JOINT_POS: dict[str, float] = FR3_HOME_JOINT_POS | H22_HOME_JOINT_POS


def _per_joint(values: tuple[float, ...]) -> dict[str, float]:
    return dict(zip(FR3_JOINT_NAMES, values))


FR3_H22_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(FR3_H22_USD_PATH),
        # Contact margin, gap, stiffness and friction are the Newton scene's (the asset's authored values and the
        # scene's NewtonShapeCfg); the per-contact friction is written by the pair-table kernel.
        # Self-collisions on: the asset filters only the FR3 link pairs Franka's SRDF disables and the bracket against
        # link7 (fr3_h22_geometry).
        articulation_props=[NewtonArticulationCfg(self_collision_enabled=True)],
        activate_contact_sensors=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=FR3_BASE_POSITION_M,
        rot=FR3_BASE_QUATERNION_XYZW,
        joint_pos=FR3_H22_HOME_JOINT_POS.copy(),
        joint_vel={".*": 0.0},
    ),
    actuators={
        # The joint PD: an implicit MuJoCo position actuator at the calibrated K / D (fr3_h22_geometry), its force
        # within the effort limits; the arm action (core/control/arm_actions.py) writes its position and velocity
        # targets (the controller's ramp) and the gravity compensation as the joint effort every physics tick. MJWarp
        # does not enforce joint velocity limits; the action's speed limits stay the task-level ones.
        "fr3_arm": ImplicitActuatorCfg(
            joint_names_expr=list(FR3_JOINT_NAMES),
            stiffness=_per_joint(FR3_STIFFNESS_NM_RAD),
            damping=_per_joint(FR3_DAMPING_NM_S_RAD),
            armature=_per_joint(FR3_ARMATURE_KG_M2),
            friction=_per_joint(FR3_FRICTION_NM),
            joint_effort_limit=_per_joint(FR3_EFFORT_LIMITS_NM),
            joint_velocity_limit=_per_joint(FR3_VELOCITY_LIMITS_RAD_S),
        ),
        "h22_hand": IdealPDActuatorCfg(
            joint_names_expr=list(H22_JOINT_NAMES),
            # The asset's per-joint Kp/Kd and effort/velocity limits.
            stiffness=None,
            damping=None,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)


__all__ = [
    "FR3_BASE_POSITION_M",
    "FR3_BASE_QUATERNION_XYZW",
    "FR3_HOME_JOINT_POS",
    "FR3_HOME_JOINT_POS_RAD",
    "FR3_H22_ALL_JOINT_NAMES",
    "FR3_H22_CFG",
    "FR3_H22_HOME_JOINT_POS",
    "FR3_H22_USD_PATH",
]

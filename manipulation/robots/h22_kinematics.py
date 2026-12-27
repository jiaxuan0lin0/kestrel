"""Deployment URDF of the right H22 hand and its kinematic root link, the palm frame ``right_hand_C_MC``."""

from __future__ import annotations

from .h22_common import PROJECT_ROOT


H22_URDF_PATH = (
    PROJECT_ROOT
    / "assets"
    / "robots"
    / "h22_wave"
    / "wave_01"
    / "right_h22_wave"
    / "right_h22_wave.urdf"
)
H22_ROOT_LINK_NAME = "right_hand_C_MC"


__all__ = [
    "H22_ROOT_LINK_NAME",
    "H22_URDF_PATH",
]

"""Versioned H22 firmware defaults and the project's joint-limit profile.

The public simulation assets retain older ranges. Use the published firmware's
named soft/hard fields, with pinky CMC soft/hard maxima of 15/25 degrees and
the four-finger MCP FE minimum of -10 degrees in both layers. Keep the raw
firmware table and vendor assets intact.
SDK sample movement amplitudes are not joint limits. See docs/h22_joint_limits.md.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Literal

from .h22_hand import H22_JOINT_NAMES


H22_FIRMWARE_RELEASE = "v3.0.11"
H22_FIRMWARE_LIMITS_SOURCE = "assets/robots/h22_wave/joint_limits/wave_v3.0.11.json"
H22_FIRMWARE_LIMITS_PATH = Path(__file__).resolve().parents[1] / H22_FIRMWARE_LIMITS_SOURCE
H22_JOINT_LIMIT_PROFILE = "wave_v3.0.11_cmc_soft15_hard25_mcp_min_minus10_v2"
H22_MCP_FE_JOINT_NAMES = tuple(f"right_{finger}_MCP_FE" for finger in ("index", "middle", "ring", "pinky"))


@lru_cache(maxsize=1)
def _firmware_limits() -> tuple[tuple[float, float, float, float], ...]:
    data = json.loads(H22_FIRMWARE_LIMITS_PATH.read_text())
    if (data["schema_version"] != 1 or data["firmware_release"] != H22_FIRMWARE_RELEASE
            or data["source_plugin"] != "libwave_control_plugin.so" or data["units"] != "rad"):
        raise ValueError("Unsupported H22 firmware joint-limit source.")
    rows = data["joints"]
    if ([row["joint_name"] for row in rows] != list(H22_JOINT_NAMES)
            or [row["joint_id"] for row in rows] != list(range(len(H22_JOINT_NAMES)))):
        raise ValueError("H22 firmware joint limits must use the canonical 22-joint order.")
    limits = tuple(tuple(float(row[field]) for field in (
        "soft_min_position", "soft_max_position", "hard_min_position", "hard_max_position")) for row in rows)
    for soft_lo, soft_hi, hard_lo, hard_hi in limits:
        if (not all(math.isfinite(value) for value in (soft_lo, soft_hi, hard_lo, hard_hi))
                or not hard_lo <= soft_lo < soft_hi <= hard_hi):
            raise ValueError("H22 firmware hard limits must contain finite, ordered soft limits.")
    return limits


def h22_firmware_joint_limits_rad(
    names: tuple[str, ...] = H22_JOINT_NAMES, *, kind: Literal["soft", "hard"] = "soft"
) -> tuple[tuple[float, float], ...]:
    """Return firmware bounds in the requested joint order, in radians."""
    if kind not in ("soft", "hard"):
        raise ValueError("H22 joint-limit kind must be 'soft' or 'hard'.")
    source = dict(zip(H22_JOINT_NAMES, _firmware_limits()))
    start = 0 if kind == "soft" else 2
    try:
        return tuple(source[name][start:start + 2] for name in names)
    except KeyError as error:
        raise ValueError(f"No H22 firmware limits for joint {error.args[0]!r}.") from error


def h22_joint_limits_rad(
    names: tuple[str, ...] = H22_JOINT_NAMES, *, kind: Literal["soft", "hard"] = "soft"
) -> tuple[tuple[float, float], ...]:
    """Project bounds: pinky CMC soft/hard maxima 15/25 degrees; MCP FE minima -10."""
    limits = h22_firmware_joint_limits_rad(names, kind=kind)
    if kind == "soft":
        return tuple((limit[0], math.radians(15.0)) if name == "right_pinky_CMC" else limit
                     for name, limit in zip(names, limits))
    soft = h22_firmware_joint_limits_rad(names, kind="soft")
    return tuple((working[0], limit[1]) if name in H22_MCP_FE_JOINT_NAMES else limit
                 for name, limit, working in zip(names, limits, soft))

"""Deterministic home-to-grasp motion for the 22-DoF H22 hand.

The planner owns only the hand shape. The palm, wrist, object, contacts, and
collision checking are deliberately outside this module. Every trajectory
starts from the canonical all-zero H22 home configuration and ends at the
requested 22-dimensional grasp target without clipping it to joint limits.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from manipulation.h22_hand import H22_HOME_JOINT_POS, H22_JOINT_NAMES


HAND_DOF = len(H22_JOINT_NAMES)

# Exact peak magnitudes of the first three derivatives of smootherstep7 on
# u in [0, 1]. They let us time-scale without storing derivative trajectories.
_SMOOTHERSTEP7_MAX_D1 = 2.1875
_SMOOTHERSTEP7_MAX_D2 = 7.513188404399293
_SMOOTHERSTEP7_MAX_D3 = 52.5

DEFAULT_MAX_JOINT_VELOCITY_RAD_S: tuple[float, ...] = (1.25,) * HAND_DOF
DEFAULT_MAX_JOINT_ACCELERATION_RAD_S2: tuple[float, ...] = (3.5,) * HAND_DOF
DEFAULT_MAX_JOINT_JERK_RAD_S3: tuple[float, ...] = (30.0,) * HAND_DOF


def load_hand_qpos(path: str | Path) -> np.ndarray:
    """Load a canonical 22-D hand target from a pose JSON.

    Both ``{"hand_qpos_rad": ...}`` and the grasp-report form
    ``{"reference_grasp_pose": {"hand_qpos_rad": ...}}`` are accepted. A
    named mapping is reordered to :data:`H22_JOINT_NAMES`; root pose fields
    are ignored because this planner is hand-only.
    """

    input_path = Path(path).expanduser().resolve()
    payload = json.loads(input_path.read_text())
    pose_payload = payload.get("reference_grasp_pose", payload)
    if "hand_qpos_rad" not in pose_payload:
        raise ValueError("Hand-pose JSON is missing 'hand_qpos_rad'.")

    hand_payload = pose_payload["hand_qpos_rad"]
    if isinstance(hand_payload, dict):
        expected = set(H22_JOINT_NAMES)
        actual = set(hand_payload)
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        if missing or unknown:
            raise ValueError(
                "Hand joint mapping does not match the canonical contract; "
                f"missing={missing}, unknown={unknown}."
            )
        hand_q = [hand_payload[name] for name in H22_JOINT_NAMES]
    else:
        hand_q = hand_payload
    return _finite_vector("hand_qpos_rad", hand_q)


@dataclass(frozen=True)
class FingerTrajectory:
    """Minimal uniformly sampled finger trajectory used by replay and sampling."""

    q_rad: np.ndarray
    dt_s: float

    def __post_init__(self) -> None:
        q_rad = np.asarray(self.q_rad, dtype=np.float64)
        if q_rad.ndim != 2 or q_rad.shape[1] != HAND_DOF or q_rad.shape[0] < 2:
            raise ValueError(
                f"q_rad must have shape (T, {HAND_DOF}) with T >= 2; "
                f"got {q_rad.shape}."
            )
        if not np.isfinite(q_rad).all():
            raise ValueError("q_rad contains a non-finite value.")
        if isinstance(self.dt_s, bool):
            raise ValueError("dt_s must be finite and positive.")
        dt_s = float(self.dt_s)
        if not math.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError("dt_s must be finite and positive.")
        object.__setattr__(self, "q_rad", np.ascontiguousarray(q_rad))
        object.__setattr__(self, "dt_s", dt_s)

    @property
    def duration_s(self) -> float:
        return (self.q_rad.shape[0] - 1) * self.dt_s

    def save_npz(self, path: str | Path) -> Path:
        """Save only ``q_rad`` and ``dt_s`` to a compressed NumPy archive."""

        output_path = Path(path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("wb") as output_file:
            np.savez_compressed(output_file, q_rad=self.q_rad, dt_s=self.dt_s)
        return output_path

    @classmethod
    def load_npz(cls, path: str | Path) -> "FingerTrajectory":
        """Load the two-field trajectory format used by the Isaac viewer."""

        input_path = Path(path).expanduser().resolve()
        with np.load(input_path, allow_pickle=False) as payload:
            missing = {"q_rad", "dt_s"} - set(payload.files)
            if missing:
                raise ValueError(f"Trajectory NPZ is missing fields: {sorted(missing)}.")
            q_rad = np.asarray(payload["q_rad"], dtype=np.float64)
            dt_value = np.asarray(payload["dt_s"], dtype=np.float64)
        if dt_value.shape != ():
            raise ValueError(f"dt_s must be a scalar; got shape {dt_value.shape}.")
        return cls(q_rad=q_rad, dt_s=float(dt_value))


@dataclass(frozen=True)
class FingerMotionPlannerCfg:
    """Natural closing schedule and per-joint derivative limits."""

    duration_s: float = 3.0
    sample_dt_s: float = 1.0 / 240.0
    spread_window: tuple[float, float] = (0.04, 0.42)
    palm_cup_window: tuple[float, float] = (0.10, 0.55)
    thumb_opposition_window: tuple[float, float] = (0.16, 0.86)
    proximal_flexion_window: tuple[float, float] = (0.20, 0.78)
    pip_flexion_window: tuple[float, float] = (0.32, 0.90)
    thumb_mcp_window: tuple[float, float] = (0.32, 0.92)
    thumb_ip_window: tuple[float, float] = (0.48, 1.00)
    dip_flexion_window: tuple[float, float] = (0.42, 1.00)
    max_joint_velocity_rad_s: tuple[float, ...] = DEFAULT_MAX_JOINT_VELOCITY_RAD_S
    max_joint_acceleration_rad_s2: tuple[float, ...] = (
        DEFAULT_MAX_JOINT_ACCELERATION_RAD_S2
    )
    max_joint_jerk_rad_s3: tuple[float, ...] = DEFAULT_MAX_JOINT_JERK_RAD_S3

    def __post_init__(self) -> None:
        if (
            isinstance(self.duration_s, bool)
            or not math.isfinite(float(self.duration_s))
            or self.duration_s <= 0.0
        ):
            raise ValueError("duration_s must be finite and positive.")
        if (
            isinstance(self.sample_dt_s, bool)
            or not math.isfinite(float(self.sample_dt_s))
            or self.sample_dt_s <= 0.0
        ):
            raise ValueError("sample_dt_s must be finite and positive.")

        windows = (
            self.spread_window,
            self.palm_cup_window,
            self.thumb_opposition_window,
            self.proximal_flexion_window,
            self.pip_flexion_window,
            self.thumb_mcp_window,
            self.thumb_ip_window,
            self.dip_flexion_window,
        )
        for window in windows:
            if (
                len(window) != 2
                or not np.isfinite(window).all()
                or not 0.0 <= window[0] < window[1] <= 1.0
            ):
                raise ValueError(f"Invalid normalized motion window: {window}.")

        object.__setattr__(
            self,
            "max_joint_velocity_rad_s",
            _positive_joint_vector(
                "max_joint_velocity_rad_s", self.max_joint_velocity_rad_s
            ),
        )
        object.__setattr__(
            self,
            "max_joint_acceleration_rad_s2",
            _positive_joint_vector(
                "max_joint_acceleration_rad_s2",
                self.max_joint_acceleration_rad_s2,
            ),
        )
        object.__setattr__(
            self,
            "max_joint_jerk_rad_s3",
            _positive_joint_vector(
                "max_joint_jerk_rad_s3", self.max_joint_jerk_rad_s3
            ),
        )


class NaturalFingerMotionPlanner:
    """Generate fixed-home, naturally staggered H22 grasp trajectories."""

    def __init__(self, cfg: FingerMotionPlannerCfg | None = None) -> None:
        self.cfg = FingerMotionPlannerCfg() if cfg is None else cfg
        self.joint_names = H22_JOINT_NAMES
        self.home_q_rad = np.asarray(
            [H22_HOME_JOINT_POS[name] for name in H22_JOINT_NAMES],
            dtype=np.float64,
        )
        self._windows = tuple(self._joint_window(name) for name in self.joint_names)

    def plan_grasp(
        self,
        target_q_rad: Sequence[float] | np.ndarray,
    ) -> FingerTrajectory:
        """Plan from canonical home to one requested, unclipped grasp target."""

        target = _finite_vector("target_q_rad", target_q_rad)
        delta = target - self.home_q_rad
        duration_s = max(float(self.cfg.duration_s), self._required_duration_s(delta))
        interval_count = max(1, int(math.ceil(duration_s / self.cfg.sample_dt_s)))
        dt_s = duration_s / interval_count
        progress = np.linspace(0.0, 1.0, interval_count + 1, dtype=np.float64)
        joint_progress = np.empty((interval_count + 1, HAND_DOF), dtype=np.float64)
        for joint_index, window in enumerate(self._windows):
            joint_progress[:, joint_index] = _window_profile(progress, window)

        q_rad = self.home_q_rad[None, :] + joint_progress * delta[None, :]
        # Preserve exact public endpoint semantics despite floating-point polynomial
        # evaluation near the boundaries.
        q_rad[0] = self.home_q_rad
        q_rad[-1] = target
        return FingerTrajectory(q_rad=q_rad, dt_s=dt_s)

    def plan_batch(
        self,
        target_q_batch_rad: Sequence[Sequence[float]] | np.ndarray,
    ) -> tuple[FingerTrajectory, ...]:
        """Plan an ordered batch; trajectories may have different frame counts."""

        targets = np.asarray(target_q_batch_rad, dtype=np.float64)
        if targets.ndim != 2 or targets.shape[1] != HAND_DOF:
            raise ValueError(
                f"target_q_batch_rad must have shape (B, {HAND_DOF}); "
                f"got {targets.shape}."
            )
        if not np.isfinite(targets).all():
            raise ValueError("target_q_batch_rad contains a non-finite value.")
        return tuple(self.plan_grasp(target) for target in targets)

    def _required_duration_s(self, delta: np.ndarray) -> float:
        displacement = np.abs(delta)
        window_width = np.asarray(
            [end - start for start, end in self._windows], dtype=np.float64
        )
        velocity_limit = np.asarray(self.cfg.max_joint_velocity_rad_s)
        acceleration_limit = np.asarray(self.cfg.max_joint_acceleration_rad_s2)
        jerk_limit = np.asarray(self.cfg.max_joint_jerk_rad_s3)

        velocity_duration = (
            displacement
            * _SMOOTHERSTEP7_MAX_D1
            / (velocity_limit * window_width)
        )
        acceleration_duration = np.sqrt(
            displacement
            * _SMOOTHERSTEP7_MAX_D2
            / (acceleration_limit * window_width**2)
        )
        jerk_duration = np.cbrt(
            displacement
            * _SMOOTHERSTEP7_MAX_D3
            / (jerk_limit * window_width**3)
        )
        return float(
            max(
                velocity_duration.max(initial=0.0),
                acceleration_duration.max(initial=0.0),
                jerk_duration.max(initial=0.0),
            )
        )

    def _joint_window(self, name: str) -> tuple[float, float]:
        # Both axes of each thumb joint move together as part of opposition.
        if name.endswith("thumb_CMC_AA"):
            return self.cfg.thumb_opposition_window
        if name.endswith("thumb_MCP_AA"):
            return self.cfg.thumb_mcp_window
        if name.endswith("_AA"):
            return self.cfg.spread_window
        if name.endswith("pinky_CMC"):
            return self.cfg.palm_cup_window
        if name.endswith("thumb_CMC_FE"):
            return self.cfg.thumb_opposition_window
        if name.endswith("thumb_MCP_FE"):
            return self.cfg.thumb_mcp_window
        if name.endswith("thumb_IP"):
            return self.cfg.thumb_ip_window
        if name.endswith("_DIP"):
            return self._stagger_radial_window(name, self.cfg.dip_flexion_window)
        if name.endswith("_PIP"):
            return self._stagger_radial_window(name, self.cfg.pip_flexion_window)
        return self._stagger_radial_window(name, self.cfg.proximal_flexion_window)

    @staticmethod
    def _stagger_radial_window(
        name: str,
        window: tuple[float, float],
    ) -> tuple[float, float]:
        lead = {
            "pinky": -0.040,
            "ring": -0.025,
            "middle": -0.012,
            "index": 0.0,
        }
        offset = next((value for finger, value in lead.items() if finger in name), 0.0)
        return max(0.0, window[0] + offset), min(1.0, window[1] + offset)


def _finite_vector(
    name: str,
    value: Sequence[float] | np.ndarray,
) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (HAND_DOF,):
        raise ValueError(f"{name} must have shape ({HAND_DOF},); got {array.shape}.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains a non-finite value.")
    return array.copy()


def _positive_joint_vector(name: str, value: Sequence[float]) -> tuple[float, ...]:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (HAND_DOF,):
        raise ValueError(f"{name} must contain exactly {HAND_DOF} values.")
    if not np.isfinite(array).all() or np.any(array <= 0.0):
        raise ValueError(f"Every {name} value must be finite and positive.")
    return tuple(float(item) for item in array)


def _smootherstep7(value: np.ndarray) -> np.ndarray:
    """Seventh-order step with zero velocity, acceleration, and jerk at its ends."""

    u = np.clip(value, 0.0, 1.0)
    return u**4 * (35.0 - 84.0 * u + 70.0 * u**2 - 20.0 * u**3)


def _window_profile(progress: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    start, end = window
    return _smootherstep7((progress - start) / (end - start))


__all__ = [
    "DEFAULT_MAX_JOINT_ACCELERATION_RAD_S2",
    "DEFAULT_MAX_JOINT_JERK_RAD_S3",
    "DEFAULT_MAX_JOINT_VELOCITY_RAD_S",
    "FingerMotionPlannerCfg",
    "FingerTrajectory",
    "HAND_DOF",
    "NaturalFingerMotionPlanner",
    "load_hand_qpos",
]

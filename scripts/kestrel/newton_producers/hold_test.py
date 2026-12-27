"""Does a grasp hold its object? The six-direction test of the reference grasps in the training's physics, and the
distances between hand and object at the grasp.

One world per (grasp, direction). The hand base is fixed, gravity is off and the object is free at its grasp pose. The
hand is commanded to the grasp's joints; the grasp's feed-forward torque, clamped to the actuators' limits, is ramped
in over RAMP_S and held for HOLD_S. Then the object's weight acts on its centre of mass along one of +-x, +-y, +-z of
the object's initial frame for PULL_S. The pose is checked every CHECK_S against the initial one.

The pose at rest is a separate, shorter test: the same closed hand without feed-forward, gravity or pull for RAMP_S +
HOLD_S. It shows whether the grasp pose by itself pushes the object away. It says nothing about holding.

A grasp is one vector x (51): hand joints (22) [rad], palm position in the object frame (3) [m], palm quaternion in the
object frame (4, xyzw), feed-forward torque (22) [N m].
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import producer_scene as ps  # noqa: E402

DIRECTIONS = np.array([[1.0, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
RAMP_S, HOLD_S, PULL_S, CHECK_S = 0.25, 0.25, 2.0, 0.2
MAX_SHIFT_M, MAX_TURN_RAD = 0.05, math.radians(15.0)
EXPLODED_RAD_S = 100.0  # a hand joint faster than this at a check exploded (the joints' speed limits are ~10 rad/s)
MAX_OBJECT_PENETRATION_M, MAX_SELF_PENETRATION_M = 0.0003, 0.001
TOUCH_M, MIN_FINGERS = 0.002, 2
HAND, PALM, QUAT, TORQUE = slice(0, 22), slice(22, 25), slice(25, 29), slice(29, 51)
# Per (grasp, direction): the columns of ``HoldTest.hold``.
FIELDS = ("passed", "peak_shift_m", "peak_turn_rad", "hold_shift_m", "hold_turn_rad", "exploded", "untrusted_overflow",
          "overflow_bits", "failed_at_check", "object_mass_kg", "non_finite")
# Per grasp: the columns of ``HoldTest.rest``.
REST_FIELDS = ("shift_m", "turn_rad", "exploded", "untrusted_overflow", "overflow_bits", "non_finite")
# Per grasp: the columns of ``HoldTest.geometry`` (separations [m], negative: penetration, +inf: not near).
SEPARATIONS = ("hand_object", "hand_hand", "thumb", "index", "middle", "ring", "pinky")
ANNOTATION = ps.REPO / "assets/robots/h22_wave/contact_surfaces/palmar_contact_surfaces.json"


def geometry_ok(separation: np.ndarray) -> np.ndarray:
    """At most MAX_*_PENETRATION_M deep, and at least MIN_FINGERS fingers within TOUCH_M of the object."""
    return ((separation[:, 0] >= -MAX_OBJECT_PENETRATION_M) & (separation[:, 1] >= -MAX_SELF_PENETRATION_M)
            & ((separation[:, 2:] <= TOUCH_M).sum(1) >= MIN_FINGERS) & ~np.isnan(separation).any(1))


def hold_ok(o: np.ndarray) -> np.ndarray:
    """All six directions: the object within MAX_SHIFT_M and MAX_TURN_RAD at every check, no invalid physics."""
    return (np.isfinite(o).all(-1) & (o[..., 0] == 1) & (o[..., 1] < MAX_SHIFT_M) & (o[..., 2] < MAX_TURN_RAD)
            & (o[..., 5] == 0) & (o[..., 6] == 0) & (o[..., 10] == 0)).all(-1)


def rest_ok(o: np.ndarray) -> np.ndarray:
    """The pose at rest: the object within MAX_SHIFT_M and MAX_TURN_RAD at the end, no invalid physics."""
    return (np.isfinite(o).all(-1) & (o[..., 0] < MAX_SHIFT_M) & (o[..., 1] < MAX_TURN_RAD)
            & (o[..., 2] == 0) & (o[..., 3] == 0) & (o[..., 5] == 0))


@wp.kernel
def finger_separation_kernel(
    count: wp.array(dtype=wp.int32),
    shape0: wp.array(dtype=wp.int32),
    shape1: wp.array(dtype=wp.int32),
    point0: wp.array(dtype=wp.vec3),
    point1: wp.array(dtype=wp.vec3),
    normal: wp.array(dtype=wp.vec3),
    margin0: wp.array(dtype=wp.float32),
    margin1: wp.array(dtype=wp.float32),
    shape_body: wp.array(dtype=wp.int32),
    shape_world: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    shape_finger: wp.array(dtype=wp.int32),
    shape_object: wp.array(dtype=wp.int32),
    out: wp.array2d(dtype=wp.float32),
):
    """Smallest separation per (world, finger) between the finger's shapes and the object (+inf without a row)."""
    i = wp.tid()
    if i >= count[0]:
        return
    a = shape0[i]
    b = shape1[i]
    if a < 0 or b < 0:
        return
    hand = int(-1)
    if shape_object[b] != 0 and shape_finger[a] >= 0:
        hand = a
    elif shape_object[a] != 0 and shape_finger[b] >= 0:
        hand = b
    if hand < 0:
        return
    xa = wp.transform_identity()
    xb = wp.transform_identity()
    if shape_body[a] >= 0:
        xa = body_q[shape_body[a]]
    if shape_body[b] >= 0:
        xb = body_q[shape_body[b]]
    sep = (wp.dot(normal[i], wp.transform_point(xb, point1[i]) - wp.transform_point(xa, point0[i]))
           - margin0[i] - margin1[i])
    wp.atomic_min(out, shape_world[hand], shape_finger[hand], sep)


class HoldTest:
    """One model of ``worlds`` worlds, used for every batch. ``specs`` are the objects; a batch picks one per world."""

    def __init__(self, specs: list[ps.ObjectSpec], library: ps.ObjectLibrary, contact_links: list[str], *, worlds: int,
                 device: str = "cuda:0", eager: bool = False) -> None:
        started = time.time()
        self.worlds, self.device = worlds, torch.device(device)
        template = ps.new_builder(0.0)
        ps.add_hand(template, floating=False)
        ps.add_object(template, library.variants(specs), kinematic=False)
        self.model = ps.replicate(template, worlds, 0.0, device)
        self.layout = ps.Layout(template, self.model, contact_links)
        self.stepper = ps.Stepper(self.model, eager=eager, contact_forces=False)
        self.object_body = wp.from_torch(self.layout.object.to(torch.int32).contiguous())
        self.variant = torch.zeros(worlds, dtype=torch.int32, device=self.device)
        hand_qd = self.layout.hand_qd[0].cpu().numpy()
        self.effort_nm = ps.hand_effort_bound(self.model, hand_qd).astype(np.float32)
        self.effort = torch.as_tensor(self.effort_nm, device=self.device)
        self.joint_q = wp.to_torch(self.stepper.state_0.joint_q)
        self.joint_qd = wp.to_torch(self.stepper.state_0.joint_qd)
        palm = wp.to_torch(self.stepper.state_0.body_q)[self.layout.palm]
        self.r_home, self.p_home = ps.quat_matrix(palm[:, 3:7]).clone(), palm[:, :3].clone()
        self.q_home = self.joint_q.clone()
        self.target_q = wp.to_torch(self.stepper.control.joint_target_q)
        self.act = wp.to_torch(self.stepper.control.joint_act)
        self.forces = [wp.to_torch(self.stepper.state_0.body_f), wp.to_torch(self.stepper.state_1.body_f)]
        self.steps = {k: max(1, round(s / ps.DT)) for k, s in (("ramp", RAMP_S), ("hold", HOLD_S), ("check", CHECK_S))}
        self.checks = round(PULL_S / CHECK_S)

        shape_object = self.layout.shape_object
        self.hand_object = ps.PairSeparation(self.stepper, 1 - shape_object, shape_object)
        self.hand_hand = ps.PairSeparation(self.stepper, 1 - shape_object, 1 - shape_object)
        finger_of = {b["body_name"]: int(b["finger_index"]) for b in json.loads(ANNOTATION.read_text())["bodies"]}
        fingers = np.asarray([finger_of.get(name, -1) for name in contact_links] + [-1], np.int32)
        self.shape_finger = wp.array(fingers[self.layout.shape_link], dtype=wp.int32, device=self.model.device)
        self.shape_object = wp.array(shape_object, dtype=wp.int32, device=self.model.device)
        self.finger_separation = wp.zeros((worlds, 5), dtype=wp.float32, device=self.model.device)
        self.built_s = time.time() - started

    @property
    def grasps_per_batch(self) -> int:
        return self.worlds // len(DIRECTIONS)

    def batches(self, grasps: int) -> int:
        """The number of simulated batches of ``hold`` for so many grasps."""
        return math.ceil(grasps * len(DIRECTIONS) / self.worlds)

    def _place(self, variant: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select the objects and write the grasps; the object's initial rotation, position and quaternion."""
        self.variant.copy_(variant)
        flags = self.model.select_body_variants(wp.from_torch(self.variant), bodies=self.object_body)
        self.stepper.solver.notify_model_changed(flags)
        self.stepper.solver.reset(self.stepper.state_0, flags=0)
        rotation = self.r_home @ ps.quat_matrix(x[:, QUAT]).transpose(-1, -2)
        position = self.p_home - (rotation @ x[:, PALM].unsqueeze(-1)).squeeze(-1)
        quaternion = ps.matrix_quat_t(rotation)
        q = self.q_home.clone()
        q[self.layout.hand_q] = x[:, HAND]
        q[self.layout.object_q] = torch.cat([position, quaternion], -1)
        self.stepper.write_joint_state(q, torch.zeros_like(self.joint_qd))
        return rotation, position, quaternion

    def _close(self, variant: torch.Tensor, x: torch.Tensor, torque: torch.Tensor):
        """Place the grasps, ramp ``torque`` in and hold it; the object's initial rotation, position and quaternion."""
        rotation, position, quaternion = self._place(variant, x)
        self.target_q[self.layout.hand_q] = x[:, HAND]
        self.stepper.overflow_seen.zero_()
        self.act.zero_()
        for force in self.forces:
            force.zero_()
        for i in range(self.steps["ramp"] + self.steps["hold"]):
            self.act[self.layout.hand_qd] = min(1.0, (i + 1) / self.steps["ramp"]) * torque
            self.stepper.step()
        return rotation, position, quaternion

    def _pose_error(self, position: torch.Tensor, quaternion: torch.Tensor):
        """The object's shift and turn, and whether its pose is non-finite (which counts as infinitely far)."""
        pose = self.joint_q[self.layout.object_q]
        shift = torch.linalg.vector_norm(pose[:, :3] - position, dim=-1)
        turn = 2 * torch.acos(torch.abs((pose[:, 3:] * quaternion).sum(-1)).clamp(0, 1))
        return (torch.nan_to_num(shift, nan=math.inf), torch.nan_to_num(turn, nan=math.inf),
                ~torch.isfinite(pose).all(-1))

    def _exploded(self) -> torch.Tensor:
        return ~(self.joint_qd[self.layout.hand_qd].abs().amax(-1) <= EXPLODED_RAD_S)  # NaN counts

    def _overflow(self) -> tuple[torch.Tensor, torch.Tensor]:
        seen = wp.to_torch(self.stepper.overflow_seen)
        bits = seen[: self.worlds] | seen[-1]  # the last row: the buffers that all worlds share
        return (bits & ps.UNTRUSTED_OVERFLOW) != 0, bits

    def _pull(self, variant: torch.Tensor, x: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
        torque = torch.clamp(x[:, TORQUE], -self.effort, self.effort)
        rotation, position, quaternion = self._close(variant, x, torque)
        exploded = self._exploded()
        hold_shift, hold_turn, non_finite = self._pose_error(position, quaternion)
        mass = wp.to_torch(self.model.body_mass)[self.layout.object].clone()
        weight = (mass * 9.81)[:, None] * (rotation @ direction.unsqueeze(-1)).squeeze(-1)
        for force in self.forces:
            force[self.layout.object, :3] = weight
        failed_at = torch.full((self.worlds,), -1, dtype=torch.int64, device=self.device)
        peak_shift, peak_turn = hold_shift.clone(), hold_turn.clone()
        for k in range(self.checks):
            self.stepper.step(self.steps["check"])
            shift, turn, lost = self._pose_error(position, quaternion)
            non_finite = non_finite | lost
            peak_shift, peak_turn = torch.maximum(peak_shift, shift), torch.maximum(peak_turn, turn)
            exploded = exploded | self._exploded()
            bad = (shift >= MAX_SHIFT_M) | (turn >= MAX_TURN_RAD)
            failed_at = torch.where((failed_at < 0) & bad, k, failed_at)
        for force in self.forces:
            force.zero_()
        return torch.stack([v.to(torch.float32) for v in (
            failed_at < 0, peak_shift, peak_turn, hold_shift, hold_turn, exploded | non_finite, *self._overflow(),
            failed_at, mass, non_finite)], 1)

    def hold(self, variant: np.ndarray, x: np.ndarray) -> np.ndarray:
        """The test of every grasp: (grasps, 6, FIELDS). The last batch is filled with copies of the last world."""
        n = len(DIRECTIONS) * len(x)
        variant = torch.as_tensor(variant, dtype=torch.int32, device=self.device)
        x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        directions = torch.as_tensor(DIRECTIONS, dtype=torch.float32, device=self.device)
        out = []
        for a in range(0, n, self.worlds):
            world = torch.arange(a, a + self.worlds, device=self.device).clamp(max=n - 1)
            grasp = world // len(DIRECTIONS)
            out.append(self._pull(variant[grasp], x[grasp], directions[world % len(DIRECTIONS)])[: n - a].cpu().numpy())
        return np.concatenate(out).reshape(len(x), len(DIRECTIONS), len(FIELDS))

    def rest(self, variant: np.ndarray, x: np.ndarray) -> np.ndarray:
        """The pose at rest of every grasp, one world each: (grasps, REST_FIELDS)."""
        out = []
        for a in range(0, len(x), self.worlds):
            i = np.minimum(np.arange(a, a + self.worlds), len(x) - 1)
            grasp = torch.as_tensor(x[i], dtype=torch.float32, device=self.device)
            _, position, quaternion = self._close(torch.as_tensor(variant[i], dtype=torch.int32, device=self.device),
                                                  grasp, torch.zeros_like(grasp[:, TORQUE]))
            shift, turn, non_finite = self._pose_error(position, quaternion)
            columns = (shift, turn, self._exploded() | non_finite, *self._overflow(), non_finite)
            out.append(torch.stack([v.to(torch.float32) for v in columns], 1)[: len(x) - a].cpu().numpy())
        return np.concatenate(out)

    def geometry(self, variant: np.ndarray, x: np.ndarray) -> np.ndarray:
        """The separations at the grasp: (grasps, SEPARATIONS); one collision pass per batch, no simulation."""
        out = []
        s, c = self.stepper, self.stepper.contacts
        for a in range(0, len(x), self.worlds):
            i = np.minimum(np.arange(a, a + self.worlds), len(x) - 1)
            self._place(torch.as_tensor(variant[i], dtype=torch.int32, device=self.device),
                        torch.as_tensor(x[i], dtype=torch.float32, device=self.device))
            s.pipeline.collide(s.state_0, c)
            self.finger_separation.fill_(math.inf)
            wp.launch(finger_separation_kernel, dim=c.rigid_contact_max,
                      inputs=[c.rigid_contact_count, c.rigid_contact_shape0, c.rigid_contact_shape1,
                              c.rigid_contact_point0, c.rigid_contact_point1, c.rigid_contact_normal,
                              c.rigid_contact_margin0, c.rigid_contact_margin1, self.model.shape_body,
                              self.model.shape_world, s.state_0.body_q, self.shape_finger, self.shape_object],
                      outputs=[self.finger_separation], device=self.model.device)
            columns = torch.cat([self.hand_object.read()[:, None], self.hand_hand.read()[:, None],
                                 wp.to_torch(self.finger_separation)], 1)
            out.append(columns[: len(x) - a].cpu().numpy())
        return np.concatenate(out)

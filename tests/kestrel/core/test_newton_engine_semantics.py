"""The engine semantics the FR3 / H22 controllers rely on, on Newton + MuJoCo Warp (kit-less, CUDA graph on).

One 8-world scene: the FR3 + H22 hi-fi asset (FR3_H22_CFG, joint wrenches on for the reference), a table and a
basic object. Checked: the fixed-base Jacobian layout (the root row dropped), gravity compensation, the arm's
implicit drive honouring its velocity target, the Newton-executed hand PD + feed-forward and its clamp, the fixed-base
root write, the projected joint force reader, and the broadphase after a mass teleport (no priming).
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.core.data_root import DATASETS

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Newton scene needs a GPU")

OBJECT_USD = str(DATASETS / "object_library/usd/s0.11/0cccfa31993d4397856cc17a0f734405.usd")
NUM_ENVS = 8


@pytest.fixture(scope="module")
def scene():
    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    args = parser.parse_args(["--device", "cuda:0"])

    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim import SimulationContext
    from isaaclab.utils import configclass, instantiate
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg

    from manipulation.robots.fr3_h22_cfg import FR3_H22_CFG

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        robot = FR3_H22_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot", enable_joint_wrench=True)
        table = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            spawn=sim_utils.CuboidCfg(size=(0.9, 1.2, 0.05), collision_props=sim_utils.CollisionPropertiesCfg()),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.05, 0.0, -0.025)))
        object = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Object", spawn=sim_utils.UsdFileCfg(usd_path=OBJECT_USD),
                                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.15, 0.25, 0.10)))

    solver = MJWarpSolverCfg(use_mujoco_contacts=False, solver="newton", integrator="implicitfast", cone="elliptic",
                             impratio=10.0, iterations=50, ls_iterations=50, nconmax=192, njmax=1024)
    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / 240.0, physics=NewtonCfg(
        solver_cfg=solver, collision_cfg=NewtonCollisionPipelineCfg(broad_phase="sap"),
        default_shape_cfg=NewtonShapeCfg(margin=0.0, gap=0.002), use_cuda_graph=True))
    scene_cfg = SceneCfg(num_envs=NUM_ENVS, env_spacing=2.0)
    with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), args):
        sim = SimulationContext(sim_cfg)
        built = instantiate(scene_cfg, sim)
        sim.reset()
        yield _Scene(sim, built)


class _Scene:
    """The scene and a hold helper: PD targets at the given joints, the arm's gravity compensation as joint effort."""

    def __init__(self, sim, scene):
        from manipulation.robots.fr3_h22_geometry import FR3_JOINT_NAMES

        self.sim, self.scene = sim, scene
        self.robot, self.object = scene["robot"], scene["object"]
        names = list(self.robot.joint_names)
        self.names = names
        self.arm = torch.tensor([names.index(j) for j in FR3_JOINT_NAMES], device=sim.device)
        self.hand = torch.tensor([i for i, j in enumerate(names) if j.startswith("right_")], device=sim.device)
        self.home = self.robot.data.default_joint_pos.torch.clone()
        self.zeros = torch.zeros_like(self.home)
        self.effort = torch.zeros_like(self.home)
        self.set_state(self.home)
        self.step(48)

    def set_state(self, q, qd=None, hold=True):
        self.robot.write_joint_position_to_sim_index(position=q.contiguous())
        self.robot.write_joint_velocity_to_sim_index(velocity=(self.zeros if qd is None else qd).contiguous())
        if hold:
            self.robot.actuators.target_command.set_position_index(value=q.contiguous())
            self.robot.actuators.target_command.set_velocity_index(value=self.zeros)

    def step(self, ticks, gravity=True, hand_effort=None):
        robot = self.robot
        for _ in range(ticks):
            self.effort.zero_()
            if gravity:
                tau_g = robot.data.gravity_compensation_forces.torch
                self.effort[:, self.arm] = tau_g[:, self.arm + robot.num_base_dofs]
            if hand_effort is not None:
                self.effort[:, self.hand] = hand_effort
            robot.actuators.target_command.set_effort_index(value=self.effort)
            self.scene.write_data_to_sim()
            self.sim.step()
            self.scene.update(self.sim.get_physics_dt())

    def joint(self, suffix):
        return self.names.index(next(j for j in self.names if j.endswith(suffix)))


def test_fixed_base_jacobian_drops_the_root_row(scene):
    """BaseDeltaPoseAction's ``body_id - 1`` row: J[:, b - 1] qd is body b's COM velocity (PhysX's layout)."""
    robot = scene.robot
    generator = torch.Generator(scene.home.device).manual_seed(1)
    qd = torch.rand(scene.home.shape, device=scene.home.device, generator=generator) - 0.5
    q = robot.data.joint_pos.torch.clone()
    scene.set_state(q, qd, hold=False)
    jacobian = robot.data.body_com_jacobian_w.torch
    velocity = robot.data.body_com_vel_w.torch
    assert jacobian.shape[1] == len(robot.body_names) - 1 and robot.num_base_dofs == 0
    torch.testing.assert_close(torch.einsum("nbkd,nd->nbk", jacobian, qd), velocity[:, 1:], atol=2e-5, rtol=0)
    scene.set_state(q)
    scene.step(24)


def test_gravity_compensation_holds_random_arm_poses(scene):
    """The arm action's per-tick effort g(q): the implicit drive then holds any pose without a steady error."""
    q = scene.home.clone()
    generator = torch.Generator(q.device).manual_seed(2)
    q[:, scene.arm] += (torch.rand(q.shape[0], len(scene.arm), device=q.device, generator=generator) - 0.5) * 0.6
    drift = {}
    for gravity in (True, False):
        scene.set_state(q)
        scene.step(240, gravity=gravity)
        drift[gravity] = (scene.robot.data.joint_pos.torch[:, scene.arm] - q[:, scene.arm]).abs().max().item()
    assert drift[True] < 1e-4 < 1e-2 < drift[False]
    scene.set_state(scene.home)
    scene.step(48)


def test_arm_drive_tracks_its_velocity_target(scene):
    """The implicit FR3 drive is K (q* - q) + D (qd* - qd) (MuJoCo position + velocity actuators): a ramp with its rate
    as the velocity target has no D v / K lag."""
    from manipulation.robots.fr3_h22_geometry import FR3_DAMPING_NM_S_RAD, FR3_STIFFNESS_NM_RAD

    robot, dt, speed = scene.robot, scene.sim.get_physics_dt(), 0.2
    lag = {}
    for use_velocity in (True, False):
        start = robot.data.joint_pos.torch.clone()
        scene.set_state(start)
        velocity = scene.zeros.clone()
        if use_velocity:
            velocity[:, scene.arm] = speed
        for tick in range(1, 121):
            target = start.clone()
            target[:, scene.arm] += speed * tick * dt
            robot.actuators.target_command.set_position_index(value=target.contiguous())
            robot.actuators.target_command.set_velocity_index(value=velocity.contiguous())
            scene.step(1)
        lag[use_velocity] = (target - robot.data.joint_pos.torch)[:, scene.arm].mean(0).cpu()
        scene.set_state(robot.data.joint_pos.torch.clone())
        scene.step(24)
    expected = torch.tensor(FR3_DAMPING_NM_S_RAD) * speed / torch.tensor(FR3_STIFFNESS_NM_RAD)
    assert lag[True].abs().max() < 2e-3
    torch.testing.assert_close(lag[False], expected, atol=2e-3, rtol=0.1)


def test_hand_pd_adds_the_feedforward_then_clamps_the_sum(scene):
    """The Newton-executed hand PD: Kp (q* - q) - Kd qd + tau_ff, the sum clamped to the effort limit."""
    from manipulation.tasks.kestrel.core.control.joint_index import NewtonPDGroup

    robot = scene.robot
    group = NewtonPDGroup(robot, "h22_hand")
    joint = scene.joint("index_MCP_FE")
    column = int((group.joint_indices == joint).nonzero()[0, 0])
    hand_column = int((scene.hand == joint).nonzero()[0, 0])
    kp, kd, limit = (float(x[0, column]) for x in (group.stiffness, group.damping, group.effort_limit))
    for offset, feedforward in ((0.0, 0.5 * limit), (0.05, 0.0), (0.0, 3.0 * limit)):
        q = robot.data.joint_pos.torch.clone()
        target = q.clone()
        target[:, joint] += offset
        robot.actuators.target_command.set_position_index(value=target.contiguous())
        robot.actuators.target_command.set_velocity_index(value=scene.zeros)
        effort = torch.zeros(q.shape[0], len(scene.hand), device=q.device)
        effort[:, hand_column] = feedforward
        qd = robot.data.joint_vel.torch[:, joint].clone()
        scene.step(1, hand_effort=effort)
        expected = kp * offset - kd * qd + feedforward
        torch.testing.assert_close(group.computed_effort[:, column], expected, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(robot.actuators.applied_effort.torch[:, joint], expected.clamp(-limit, limit),
                                   atol=1e-4, rtol=1e-4)
        robot.actuators.target_command.set_position_index(value=q.contiguous())
        scene.step(48)


def test_fixed_base_root_write_moves_the_arm_and_it_keeps_holding(scene):
    """The table-height draw and the pool restore write the fixed base's root pose: the world-joint anchor moves, FK and
    the next steps follow, the joints hold."""
    robot, n = scene.robot, scene.scene.num_envs
    q = robot.data.joint_pos.torch.clone()
    scene.set_state(q)
    palm = robot.body_names.index("right_hand_C_MC")
    before = robot.data.body_link_pose_w.torch[:, palm, 2].clone()
    even = torch.arange(0, n, 2, device=q.device)
    root = robot.data.root_link_pose_w.torch[even].clone()
    root[:, 2] -= 0.01
    robot.write_root_pose_to_sim_index(root_pose=root, env_ids=even)
    scene.step(48)
    shift = robot.data.body_link_pose_w.torch[:, palm, 2] - before
    torch.testing.assert_close(shift[0::2], torch.full_like(shift[0::2], -0.01), atol=1e-5, rtol=0)
    torch.testing.assert_close(shift[1::2], torch.zeros_like(shift[1::2]), atol=1e-5, rtol=0)
    assert (robot.data.joint_pos.torch - q)[:, scene.arm].abs().max() < 1e-4
    root[:, 2] += 0.01
    robot.write_root_pose_to_sim_index(root_pose=root, env_ids=even)
    scene.step(24)


def _solve_time_wrench(scene, reader):
    """Per output joint the incoming joint wrench of the last solve projected on the DOF, ``cdof . cfrc_int`` (MuJoCo
    Warp's post-constraint RNE at the solve's own state and frames, which the wrench observable needs enabled), and the
    armature's share ``armature x qacc`` of the joint-space forces."""
    import warp as wp

    solver = scene.sim.backend_manager.backend.solver
    data, mj_model = solver.mjw_data, solver.mj_model
    device = scene.home.device
    cdof, cfrc = wp.to_torch(data.cdof), wp.to_torch(data.cfrc_int)
    body = torch.as_tensor(mj_model.dof_bodyid, dtype=torch.long, device=device)
    wrench = (cdof * cfrc[:, body]).sum(-1)
    share = torch.as_tensor(mj_model.dof_armature, dtype=torch.float32, device=device) * wp.to_torch(data.qacc)
    newton = wp.to_torch(solver.mjc_dof_to_newton_dof).long()
    rows = wp.to_torch(reader._newton_dof_to_output).long()[newton.clamp(min=0)]
    keep = (newton >= 0) & (rows >= 0)
    out = [torch.zeros(reader._shape[0] * reader._shape[1], device=device) for _ in range(2)]
    out[0][rows[keep]], out[1][rows[keep]] = wrench[keep], share[keep]
    return out[0].view(reader._shape), out[1].view(reader._shape)


def test_projected_joint_force_is_the_joint_wrench_about_the_axis(scene):
    """ProjectedJointForce (MJWarp joint-space rows less armature x acceleration) equals the incoming joint wrench
    projected on the joint axis: at rest and with a finger driven into its stop (where the stop takes the motor's
    torque) against the wrench observable; in motion - every joint accelerating from a commanded step, a finger arriving
    at its stop at speed - against ``cdof . cfrc_int`` of the same solve (the observable is expressed with the
    integrated poses, a frame rotation of w dt off), where the armature's share of the drive is not the link's."""
    import numpy as np

    from manipulation.controllers.projected_joint_force import ProjectedJointForce

    robot = scene.robot
    model = scene.sim.backend_manager.backend.model
    reader = ProjectedJointForce(robot)
    labels, bodies = list(model.joint_label), list(model.body_label)
    axis, start, child = model.joint_axis.numpy(), model.joint_qd_start.numpy(), model.joint_child.numpy()
    prefix = scene.scene.env_prim_paths[0] + "/"
    rows = [next(i for i, label in enumerate(labels) if label.startswith(prefix) and label.endswith("/" + name))
            for name in scene.names]
    axes = torch.tensor(np.asarray([axis[start[i]] for i in rows]), dtype=torch.float32, device=scene.home.device)
    children = torch.tensor([robot.body_names.index(bodies[child[i]].split("/")[-1]) for i in rows],
                            device=scene.home.device)
    pip = scene.joint("index_PIP")
    limits = robot.data.joint_pos_limits.torch
    upper = limits[:, pip, 1]
    q = robot.data.joint_pos.torch.clone()
    for into_stop in (False, True):
        target = q.clone()
        if into_stop:
            target[:, pip] = upper + 0.3
        robot.actuators.target_command.set_position_index(value=target.contiguous())
        scene.step(120)
        reference = (robot.data.body_joint_wrench.torch[:, children, 3:] * axes).sum(-1)
        torch.testing.assert_close(reader.read(), reference, atol=2e-4, rtol=1e-4)
    assert robot.actuators.applied_effort.torch[:, pip].min() > 0.3  # the PD presses into the stop
    # In motion: a 0.3 rad step on every joint, read on each of the first ticks, the PIP sent past its stop from 0.6 rad
    # below it (arriving at speed).
    target = torch.maximum(torch.minimum(q + 0.3, limits[..., 1]), limits[..., 0])
    target[:, pip] = upper + 0.3
    begin = q.clone()
    begin[:, pip] = upper - 0.6
    scene.set_state(begin)
    robot.actuators.target_command.set_position_index(value=target.contiguous())
    speed, share_max = torch.zeros_like(upper), 0.0
    for _ in range(12):
        scene.step(1)
        reference, share = _solve_time_wrench(scene, reader)
        torch.testing.assert_close(reader.read(), reference, atol=2e-4, rtol=1e-4)
        speed = torch.maximum(speed, robot.data.joint_vel.torch[:, pip].abs())
        share_max = max(share_max, float(share.abs().max()))
    assert speed.min() > 1.0  # the PIP was moving fast
    assert share_max > 1e-2  # the armature's share is far above the tolerance
    scene.set_state(q)
    scene.step(48)


def test_a_mass_teleport_keeps_every_contact_without_priming(scene):
    """Every object 5 m up for two ticks, all back in one tick: the next tick has every contact again, objects rest."""
    scene.step(120)
    counter = scene.sim.backend_manager.backend.contacts.rigid_contact_count
    resting = int(counter.numpy()[0])
    pose = scene.object.data.root_link_pose_w.torch.clone()
    lifted = pose.clone()
    lifted[:, 2] += 5.0
    still = torch.zeros(pose.shape[0], 6, device=pose.device)
    scene.object.write_root_pose_to_sim_index(root_pose=lifted)
    scene.object.write_root_velocity_to_sim_index(root_velocity=still)
    scene.step(2)
    assert int(counter.numpy()[0]) < resting
    scene.object.write_root_pose_to_sim_index(root_pose=pose)
    scene.object.write_root_velocity_to_sim_index(root_velocity=still)
    scene.step(1)
    assert int(counter.numpy()[0]) == resting > 0
    scene.step(60)
    assert (scene.object.data.root_link_pose_w.torch[:, :3] - pose[:, :3]).norm(dim=-1).max() < 1e-3


def test_joint_speed_excess_counts_the_joint_ticks_above_each_limit(scene):
    """JointSpeedExcess (Newton enforces no velocity limit): one tick with a DIP at 1.6x and an arm joint at -2.5x
    their limits counts every environment's DIP in the hand's 1x and 1.5x shares and its arm joint in all three."""
    from manipulation.tasks.kestrel.core.sensing.joint_speed_excess import JointSpeedExcess

    robot = scene.robot
    meter = JointSpeedExcess(robot)
    q = robot.data.joint_pos.torch.clone()
    limit = robot.data.joint_vel_limits.torch
    qd = torch.zeros_like(q)
    dip, arm = scene.joint("index_DIP"), scene.arm[0]
    qd[:, dip], qd[:, arm] = 1.6 * limit[:, dip], -2.5 * limit[:, arm]
    scene.set_state(q, qd)
    meter(None, None, 0)
    totals = meter.drain()
    n = robot.num_instances
    expected = {"arm_1x": n, "arm_1.5x": n, "arm_2x": n, "hand_1x": n, "hand_1.5x": n, "hand_2x": 0}
    assert {key.rsplit("/", 1)[1]: value[0] for key, value in totals.items()} == expected
    assert totals["Metrics/joint_speed_over_limit/arm_1x"][1] == n * 7
    assert totals["Metrics/joint_speed_over_limit/hand_1x"][1] == n * (robot.num_joints - 7)
    scene.set_state(q)
    scene.step(48)

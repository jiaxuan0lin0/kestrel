"""Shared CPU doubles; stage recipes are imported only by explicit stage helpers."""
from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import ClassVar

import torch
from rsl_rl.models import MLPModel
from torch import nn

from manipulation.robots import FLOATING_ALL_JOINT_NAMES, H22_JOINT_NAMES


class TensorProperty:

    def __init__(self, value: torch.Tensor) -> None:
        self.torch = value

class FakeRobot:

    def __init__(self, num_envs: int) -> None:
        root_pose = torch.zeros(num_envs, 7)
        root_pose[:, 6] = 1.0
        self.data = SimpleNamespace(root_pose_w=TensorProperty(root_pose), default_joint_pos=TensorProperty(torch.zeros(num_envs, len(FLOATING_ALL_JOINT_NAMES))), default_joint_vel=TensorProperty(torch.zeros(num_envs, len(FLOATING_ALL_JOINT_NAMES))))
        self.written_position: torch.Tensor | None = None
        self.written_velocity: torch.Tensor | None = None
        self.written_env_ids: torch.Tensor | None = None
        self.position_history: list[torch.Tensor] = []

    def find_joints(self, joint_names: list[str], *, preserve_order: bool) -> tuple[list[int], list[str]]:
        assert preserve_order
        return (list(range(len(joint_names))), list(joint_names))

    def write_joint_position_to_sim_index(self, *, position: torch.Tensor, env_ids: torch.Tensor) -> None:
        self.written_position = position.clone()
        self.position_history.append(position.clone())
        self.written_env_ids = env_ids.clone()

    def write_joint_velocity_to_sim_index(self, *, velocity: torch.Tensor, env_ids: torch.Tensor) -> None:
        self.written_velocity = velocity.clone()
        self.written_env_ids = env_ids.clone()

class FakeObject:

    def __init__(self, num_envs: int) -> None:
        root_pose = torch.zeros(num_envs, 7)
        root_pose[:, 6] = 1.0
        self.data = SimpleNamespace(default_root_pose=TensorProperty(root_pose), default_root_vel=TensorProperty(torch.zeros(num_envs, 6)))
        self.written_pose: torch.Tensor | None = None
        self.pose_history: list[torch.Tensor] = []
        self.pose_env_ids_history: list[torch.Tensor] = []
        self.written_velocity: torch.Tensor | None = None

    def write_root_pose_to_sim_index(self, *, root_pose: torch.Tensor, env_ids: torch.Tensor,
                                     skip_forward: bool = False) -> None:
        self.written_pose = root_pose.clone()
        self.pose_history.append(root_pose.clone())
        self.pose_env_ids_history.append(torch.as_tensor(env_ids).clone())

    def write_root_velocity_to_sim_index(self, *, root_velocity: torch.Tensor, env_ids: torch.Tensor,
                                         skip_forward: bool = False) -> None:
        self.written_velocity = root_velocity.clone()

class FakeScene(dict):

    def __init__(self, num_envs: int, robot: FakeRobot, object_: FakeObject) -> None:
        super().__init__(robot=robot, object=object_)
        self.env_origins = torch.zeros(num_envs, 3)

class FakeActionManager:

    def __init__(self, tracker) -> None:
        self._tracker = tracker

    def get_term(self, name: str):
        assert name == 'task_state'
        return self._tracker

CONTROL_DT_S = 0.05

def fake_hand(num_envs: int) -> SimpleNamespace:
    """Per-joint position step s [rad], increment Kp s and effort limit [N m], alike in every environment, as
    H22MITAction resolves them."""
    joints = len(H22_JOINT_NAMES)
    return SimpleNamespace(controller=SimpleNamespace(action_scale_rad=torch.full((joints,), 0.02)), feedforward_increment=torch.linspace(0.05, 1.7, joints).repeat(num_envs, 1), _fixed_feedforward_scale=torch.linspace(0.19, 3.3, joints).repeat(num_envs, 1), _joint_names=list(H22_JOINT_NAMES))

def fake_reward_manager(rewards_cfg) -> SimpleNamespace:
    """The configured terms as RewardManager holds them: class terms become (unconstructed) instances."""
    terms = {}
    for name, term in vars(rewards_cfg).items():
        if term is None or not hasattr(term, 'func'):
            continue
        runtime = copy.copy(term)
        if isinstance(term.func, type):
            runtime.func = term.func.__new__(term.func)
        terms[name] = runtime
    return SimpleNamespace(active_terms=list(terms), get_term_cfg=terms.__getitem__)

def attach_hand(env, num_envs: int, other=lambda name: None) -> SimpleNamespace:
    """Give ``env`` (with its ``cfg``) the hand term (``action_manager.get_term("hand")``), the control step and a
    reward manager over ``env.cfg.rewards``; every other action term name resolves through ``other``."""
    env.hand = fake_hand(num_envs)
    env.step_dt = CONTROL_DT_S
    env.action_manager = SimpleNamespace(get_term=lambda name: env.hand if name == 'hand' else other(name))
    env.reward_manager = fake_reward_manager(env.cfg.rewards)
    return env.hand

def dex_cube_env(device='cpu') -> SimpleNamespace:
    """An environment without dataset objects (the DexCube scene): no catalog configured, none built yet."""
    env = SimpleNamespace(device=torch.device(device), cfg=SimpleNamespace(actions=SimpleNamespace(task_state=SimpleNamespace(object_catalog=()))))
    env._object_catalog = None
    return env

HAND_STIFFNESS = 4.0
HAND_EFFORT = 0.5          # E = 3 full feed-forward increments Kp s (s = 1/24 rad)


def attach_target_command(asset, written: dict | None = None):
    """Give an asset double Isaac Lab 3.1's ``actuators.target_command`` setters, where the action terms write their
    joint targets (8c2f8f1). With ``written`` each setter records its last call's keywords there (tensors cloned)."""
    def setter(name):
        def write(**kwargs):
            if written is not None:
                written[name] = {key: value.clone() if isinstance(value, torch.Tensor) else value
                                 for key, value in kwargs.items()}
        return write

    asset.actuators = SimpleNamespace(target_command=SimpleNamespace(
        **{name: setter(name) for name in ("set_position_index", "set_velocity_index", "set_effort_index")}))
    return asset


def h22_hand_term(n: int, *, limit: float = 1.0):
    """A H22MITAction on its real methods: 22 joints, command range +-``limit`` rad, effort bound HAND_EFFORT; the
    asset's target_command setters record their last write (``asset.written``)."""
    from manipulation.controllers.h22_mit import H22MITController, H22MITControllerCfg
    from manipulation.tasks.kestrel.core.control.actions import H22MITAction

    hand = H22MITAction.__new__(H22MITAction)
    hand._sensors = LiveSensing()
    controller = H22MITController(H22MITControllerCfg(), num_envs=n, num_joints=22, device="cpu")
    controller.record_discarded_requests()
    limits = torch.tensor([-limit, limit]).repeat(n, 22, 1)
    asset = SimpleNamespace(data=SimpleNamespace(joint_pos=SimpleNamespace(torch=torch.zeros(n, 22)),
                                                 joint_pos_limits=SimpleNamespace(torch=limits)), written={})
    attach_target_command(asset, asset.written)
    hand.__dict__.update(
        _asset=asset, _joint_ids=list(range(22)), _controller=controller, _command_joint_limits=limits.clone(),
        _fixed_coupled_limits=None, _fixed_feedforward_scale=torch.full((n, 22), HAND_EFFORT),
        _fixed_feedforward_increment=torch.full((n, 22), HAND_STIFFNESS) * controller.action_scale_rad,
        _feedforward_discard=SimpleNamespace(value=torch.zeros(n, 22)), _raw_actions=torch.zeros(n, 44),
        _reset_command=torch.zeros(n, 22), _reset_feedforward=torch.zeros(n, 22),
        _reset_command_pending=torch.zeros(n, dtype=torch.bool))
    controller.reset(torch.zeros(n, 22))
    return hand


class StdMLPModel(MLPModel):
    """rsl_rl's MLP model naming its state-independent std parameter the way the task actors name theirs
    (exploration_std_parameters, KestrelPPO's 'std' group); upstream PPO ignores the name."""

    def exploration_std_parameters(self):
        return tuple(getattr(self.distribution, name) for name in ("std_param", "log_std_param")
                     if isinstance(getattr(self.distribution, name, None), nn.Parameter))

def complete_tracker(tracker, num_envs: int | None = None):
    """Supply shared hook state without constructing any stage-specific recipe."""
    own = vars(tracker)
    if num_envs is None:
        num_envs = int(tracker.episode_goal_index.shape[0])
    template = own.get('_final_target_hand_q', own.get('object_clearance_m'))
    device = template.device if template is not None else (tracker.episode_goal_index.device if 'episode_goal_index' in own else torch.device('cpu'))
    dtype = template.dtype if template is not None else torch.float32
    for name in ('_sampled_relative_object_height_m', 'object_clearance_m', 'object_table_contact_force_n',
                 'object_table_excess_impulse_n_s'):
        if name not in own:
            setattr(tracker, name, torch.zeros(num_envs, dtype=dtype, device=device))
    for name in ('object_table_contacting', 'airborne_ready', 'prelift_airborne_ready', 'current_possession'):
        if name not in own:
            setattr(tracker, name, torch.zeros(num_envs, dtype=torch.bool, device=device))
    for name in ('_hand_over_limit', '_hand_feedforward_fight', '_palmar_contact_tracker',
                 '_fixed_reference_table', '_fixed_reference_finger_mask'):
        if name not in own:
            setattr(tracker, name, None)
    if 'current_contact_signature' not in own:
        tracker.current_contact_signature = torch.zeros(num_envs, 5, dtype=torch.bool, device=device)
    for name, value in (('_endpoint_sample', False), ('_last_palmar_health_step', -1),
                        ('_last_sample_step', -1), ('_tick_observers', [])):
        if name not in own:
            setattr(tracker, name, value)
    return tracker


def complete_env(env, num_envs: int):
    """Bind the shared episode channels on an environment double."""
    if not hasattr(env, 'episode_length_buf'):
        env.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=env.device)
    if not hasattr(env, 'max_episode_length'):
        # 15 s episodes at the 20 Hz control rate.
        env.max_episode_length = 300
    if not hasattr(env, 'common_step_counter'):
        # An environment that has stepped: its resets end episodes (a reset before the first step records none,
        # TaskStateTracker.reset).
        env.common_step_counter = 1
    return env


def _reset_tracker(env):
    from manipulation.tasks.kestrel.core.task_state.tracker import (
        TaskStateTracker,
    )

    class ResetTrackerDouble(TaskStateTracker):
        """The shared goal/reset hooks, with no simulation-backed action constructor."""

        def __init__(self):
            self._env, self._asset, self._robot = env, env.object, env.robot
            self.cfg = env.cfg.actions.task_state
            self._object_catalog = None
            n = env.num_envs
            self._fixed_target_hand_q = torch.zeros(len(H22_JOINT_NAMES))
            self._target_hand_q = self._fixed_target_hand_q.repeat(n, 1)
            self._fixed_final_target_hand_q = self._fixed_target_hand_q.clone()
            self._final_target_hand_q = self._target_hand_q.clone()
            self._fixed_final_target_palm_position_object = torch.zeros(n, 3)
            self._final_target_palm_position_object = torch.zeros(n, 3)
            self._fixed_final_target_palm_quaternion_object = torch.zeros(n, 4)
            self._fixed_final_target_palm_quaternion_object[:, 3] = 1.0
            self._final_target_palm_quaternion_object = self._fixed_final_target_palm_quaternion_object.clone()
            self.episode_goal_index = torch.full((n,), -1, dtype=torch.long)
            self._init_object_reset_state(torch.zeros(n, 3), palm_body_id=0)
            complete_tracker(self)

    return ResetTrackerDouble()


class FakeSim:
    """Counts physics ticks performed by the first-full-reset broadphase priming."""

    def __init__(self):
        self.steps = 0

    def step(self, render=True):
        assert not render
        self.steps += 1


class FakeEnv:
    """Robot/object state and a genuine shared tracker for CPU reset-hook tests."""

    _object_catalog = None

    def __init__(self, num_envs: int):
        self.num_envs, self.device = num_envs, 'cpu'
        self.robot, self.object = FakeRobot(num_envs), FakeObject(num_envs)
        self.robot.data.root_link_pose_w = self.robot.data.root_pose_w
        self.object.data.root_link_pose_w = self.object.data.default_root_pose
        self.robot.data.joint_pos = self.robot.data.default_joint_pos
        self.robot.data.joint_vel = self.robot.data.default_joint_vel
        self.scene = FakeScene(num_envs, self.robot, self.object)
        self.sim = FakeSim()
        self.scene.sensors = {}
        self.cfg = SimpleNamespace(actions=SimpleNamespace(task_state=SimpleNamespace(
            table_surface_height_m=0.0, object_catalog=())))
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
        self.termination_manager = SimpleNamespace(
            terminated=torch.zeros(num_envs, dtype=torch.bool), time_outs=torch.zeros(num_envs, dtype=torch.bool),
            dones=torch.zeros(num_envs, dtype=torch.bool))
        self.physics_dt, self.step_dt = 1.0 / 240.0, 0.05
        self._sim_step_counter, self._physics_handles_decimation = 0, False
        # Past its first step (TaskStateTracker.reset records the ending episodes).
        self.common_step_counter = 1
        self.action_manager = FakeActionManager(_reset_tracker(self))


def logging_tracker(num_envs, *, task_class, cfg_class, reset_term=None, dtype=torch.float64):
    """A task state of ``task_class`` on fake simulator buffers, built through its own construction hooks."""
    from manipulation.tasks.kestrel.core.scene.scene_cfg import ARM_CONTACT_BODY_NAMES
    from manipulation.tasks.kestrel.core.sensing.safety import ContactSafetyState
    from manipulation.tasks.kestrel.core.task_state.tracker import GraspTargetCfg, TaskStateTracker

    tracker = object.__new__(task_class)
    tracker.cfg = cfg = cfg_class(
        grasp_targets=(
            GraspTargetCfg(
                palm_position_object_m=(0.0, 0.0, 0.0),
                palm_quaternion_object_xyzw=(0.0, 0.0, 0.0, 1.0),
                hand_q_rad=(0.0,) * 22,
            ),
        )
    )
    tracker._env = env = SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        physics_dt=1 / 240,
        step_dt=1 / 20,
        _sim_step_counter=0,
        extras={},
        scene=SimpleNamespace(env_origins=torch.zeros(num_envs, 3)),
        # The simulation's gravity (Kestrel's start-window log reads it at construction).
        cfg=SimpleNamespace(sim=SimpleNamespace(gravity=(0.0, 0.0, -9.81))),
    )
    if reset_term is not None:
        # The reset event term, there at construction (Kestrel's start window resolves it then).
        env.event_manager = SimpleNamespace(get_term_cfg={"reset_scene": SimpleNamespace(func=reset_term)}.__getitem__)
    complete_env(env, num_envs)
    tracker._fixed_target_hand_q = torch.zeros(22, dtype=dtype)
    tracker._target_hand_q = tracker._fixed_target_hand_q.repeat(num_envs, 1)
    tracker.episode_goal_index = torch.full((num_envs,), -1, dtype=torch.long)
    tracker._episode_metrics_goal_index = tracker.episode_goal_index.clone()
    tracker._hand_joint_ids = list(range(6, 28))
    pose = torch.zeros(num_envs, 7, dtype=dtype)
    pose[:, 6] = 1
    tracker._asset = SimpleNamespace(
        data=SimpleNamespace(
            root_link_pose_w=TensorProperty(pose.clone()),
            default_root_pose=TensorProperty(pose.clone()),
            body_mass=TensorProperty(torch.full((num_envs, 1), 0.1, dtype=dtype)),  # one 0.1 kg body
        )
    )
    tracker._robot = SimpleNamespace(
        find_bodies=lambda name, preserve_order: ([0], [name]),
        data=SimpleNamespace(
            joint_pos_limits=TensorProperty(
                torch.tensor([-10.0, 10.0], dtype=dtype).repeat(num_envs, 28, 1)
            ),
            joint_pos=TensorProperty(torch.zeros(num_envs, 28, dtype=dtype)),
            body_link_pose_w=TensorProperty(pose[:, None].clone()),
            # The robot base (the FR3's fr3_link0 in Kestrel, the lift's end-effector height reference).
            root_link_pose_w=TensorProperty(pose.clone()),
        ),
    )
    tracker._object_catalog = None
    tracker._init_final_targets(env, dtype)
    complete_tracker(tracker, num_envs)
    # The contact sensing's outputs the stages' monitors bind at construction (Kestrel's arm contacts:
    # core/sensing/contact_sensing.py), without a Newton model: no contact.
    arms, hands = len(ARM_CONTACT_BODY_NAMES), len(cfg.hand_contact_sensor_names)
    tracker.contact_sensing = SimpleNamespace(
        num_envs=num_envs, layout=SimpleNamespace(arm_rows=arms), arm_table_n=torch.zeros(num_envs, arms),
        arm_object_total_n=torch.zeros(num_envs), arm_totals=torch.zeros(2, dtype=torch.float64),
        hand_force_n=torch.zeros(num_envs, hands, 2), contact_fault=torch.zeros(num_envs, 2, dtype=torch.bool),
        _safety_force_n=torch.zeros(num_envs, hands, 2), health_sources=[], reset=lambda env_ids: None)
    # The physics step's health counters (Kestrel's startup event term), registered with the contact sensing.
    env.solver_health_source = SimpleNamespace()
    # Every environment's SAPG block (the policy block observation's; the start window counts per block).
    env.policy_block_ids = torch.zeros(num_envs, dtype=torch.long)
    # No solver fault term: no ending episode is faulted (core/newton/solver_health.fault_mask).
    env.termination_manager = SimpleNamespace(active_terms=[], dones=torch.zeros(num_envs, dtype=torch.bool))
    tracker._init_stage(env, dtype)
    tracker.lifecycle = tracker._make_lifecycle(env)
    # A stage's own safety (Kestrel's object_safety.py, which its fused safety tick binds), else core's with a
    # one-tick sustained window.
    if type(tracker)._make_safety is not TaskStateTracker._make_safety:
        tracker.safety = tracker._make_safety(env, cfg)
    else:
        tracker.safety = ContactSafetyState(
            num_envs,
            "cpu",
            physics_dt=env.physics_dt,
            hand_table_allowance_n=cfg.hand_table_allowance_n,
            hand_table_duration_cost_rate=cfg.hand_table_duration_cost_rate,
            hand_table_excess_force_cost_rate=cfg.hand_table_excess_force_cost_rate,
            hand_table_max_cost_rate=cfg.hand_table_max_cost_rate,
            hand_table_sustained_limit_n=cfg.hand_table_sustained_limit_n,
            sustained_limit_window_steps=1,
            hand_table_instant_limit_n=cfg.hand_table_instant_limit_n,
            hand_object_instant_limit_n=cfg.hand_object_instant_limit_n,
        )
    tracker._init_object_reset_state(
        torch.zeros(num_envs, 3, dtype=dtype), palm_body_id=0
    )
    tracker.initial_object_z = tracker._default_object_z().clone()
    tracker._after_object_reset_state(env, dtype)
    return tracker


def wrap_reset_env_cfg(target_set, targets=None, *, rank_local=False, **fields):
    """The shared tabletop configuration under the settled-wrap reset (core/mdp/settled_wrap.py), without a task: what
    the tests of the shared reset, target selection and sampling configure."""
    from isaaclab.managers import EventTermCfg
    from isaaclab.utils.configclass import configclass
    from manipulation.tasks.kestrel.core.constants import HAND_TILT_LIMIT_RAD, OBJECT_XY_OFFSET_M
    from manipulation.tasks.kestrel.core.env_cfg import TabletopHandEnvCfg, configure_targets
    from manipulation.tasks.kestrel.core.mdp.reset import OBJECT_YAW_RANGE_RAD
    from manipulation.tasks.kestrel.core.mdp.settled_wrap import SettledWrapReset

    @configclass
    class Events:
        reset_scene = EventTermCfg(func=SettledWrapReset, mode="reset", params={
            "object_yaw_range_rad": OBJECT_YAW_RANGE_RAD, "target_set_path": "", "selected_target_ids": (0,),
            "update_statistics": True, "failure_weighted_target_sampling": False, "object_xy_offset_m": OBJECT_XY_OFFSET_M,
            "hand_xy_offset_m": 0.02, "hand_height_range_m": (0.0, 0.0), "hand_tilt_limit_rad": HAND_TILT_LIMIT_RAD,
            "dataset_rest_pose_share": 0.10, "settled_pose_bank_path": None, "hand_object_clearance_m": 0.06,
            "wrap_start_table_path": None})

    @configclass
    class WrapResetEnvCfg(TabletopHandEnvCfg):
        RANK_LOCAL_TARGETS: ClassVar[bool] = rank_local
        events: Events = Events()
        episode_length_s: float = 10.0
        target_artifacts: dict[str, str] = {"settled_pose_bank_path": "derived_input/settled_pose_bank",
                                            "wrap_start_table_path": "derived_input/wrap_start_table"}

        def __post_init__(self) -> None:
            configure_targets(self)

    return WrapResetEnvCfg(target_set=str(target_set), targets=targets, **fields)


def contract_state(**fields):
    from manipulation.tasks.kestrel.core.task_state.tracker import (
        TaskStateCfg,
    )
    values = vars(TaskStateCfg()).copy()
    values.update(fields)
    return SimpleNamespace(**values)


__all__ = ['FakeActionManager', 'FakeEnv', 'FakeObject', 'FakeRobot', 'FakeScene', 'TensorProperty', '_reset_tracker', 'attach_hand', 'complete_env', 'complete_tracker', 'contract_state', 'dex_cube_env', 'fake_hand', 'fake_reward_manager', 'logging_tracker', 'wrap_reset_env_cfg']


def attach_hand_limit_doubles(tracker, num_envs: int, *, soft=(-1.0, 1.0), hard=(-1.5, 1.5)):
    """Give a tracker double the hand term, robot joints and contact sensing its per-tick hand-limit sampling reads:
    canonical joints, scalar soft / hard ranges, zero held target and feed-forward, no finger support. Returns the hand
    term and the sensing's ``finger_support`` (N, 5) (core/sensing/contact_sensing.py; True also for unknown data)."""
    joints = len(H22_JOINT_NAMES)
    hand = SimpleNamespace(
        _joint_ids=torch.arange(joints), _joint_names=list(H22_JOINT_NAMES),
        feedforward_torque=torch.zeros(num_envs, joints),
        soft_limits=torch.tensor([list(soft)] * joints).expand(num_envs, -1, -1).clone(),
        controller=SimpleNamespace(joint_pos_target=torch.zeros(num_envs, joints),
                                   cfg=SimpleNamespace(joint_limit_scale=1.0)))
    hand.command_joint_limits = hand.soft_limits  # the same tensor: in-place edits of soft_limits apply
    hand.command_joint_limits_at = lambda joint_pos: hand.soft_limits  # scalar soft range (no coupled side limits)
    tracker._env = SimpleNamespace(num_envs=num_envs, device='cpu',
                                   action_manager=SimpleNamespace(get_term=lambda name: {'hand': hand}[name]))
    tracker._robot = SimpleNamespace(data=SimpleNamespace(
        joint_pos=TensorProperty(torch.zeros(num_envs, joints)),
        joint_pos_limits=TensorProperty(torch.tensor([list(hard)] * joints).expand(num_envs, -1, -1).clone())))
    tracker.contact_sensing = SimpleNamespace(finger_support=torch.zeros(num_envs, 5, dtype=torch.bool))
    return hand, tracker.contact_sensing.finger_support


class LiveSensing:
    """The sensor model (core/sensing/sensor_model.py) with zero draws, for observation and action doubles built
    without their constructors: every read is the owner's live robot / object state, every command passes through."""

    records = False
    delays_commands = False

    def __init__(self, owner=None) -> None:
        self._owner = owner

    def robot_state(self, measured: bool = True):
        data, palm = self._owner._robot.data, getattr(self._owner, "_palm_body_id", 0)

        class _Live:
            joint_pos = property(lambda self: data.joint_pos.torch)
            joint_vel = property(lambda self: data.joint_vel.torch)
            palm_pose_w = property(lambda self: data.body_link_pose_w.torch[:, palm])
            palm_vel_w = property(lambda self: data.body_link_vel_w.torch[:, palm])

        return _Live()

    def object_pose_w(self, measured: bool = True):
        return self._owner._object.data.root_link_pose_w.torch

    # The doubles have no shape table: the policy sees the objects in their recorded frames.
    object_frames = SimpleNamespace(pose_in_object=lambda position, quaternion: torch.cat((position, quaternion), -1))
    object_frame_pose_w = object_pose_w

    def object_pose_age_s(self):
        pose = self._owner._object.data.root_link_pose_w.torch
        return pose.new_zeros(pose.shape[0], 1)

    def hand_begin(self, *held) -> None:
        pass

    def base_begin(self, *held) -> None:
        pass

    def hand_command(self, target, feedforward):
        return target, feedforward

    def base_command(self, position, orientation, ready):
        return position, orientation, ready

    def arm_begin(self, target) -> None:
        pass

    def arm_command(self, target, first):
        return target, torch.full((target.shape[0],), int(bool(first)), dtype=torch.int32, device=target.device)


def write_shape_table(path, clouds, *, frames: int = 6, width: int = 5, seed: int = 0) -> dict:
    """A shape table file (shape/policy_table.py) with random codes for ``clouds``, name -> surface points (P, 3) at scale 1."""
    from manipulation.tasks.kestrel.shape.policy_table import SHAPE_ORIENTATIONS_SCHEMA
    from train.shape_encoder.training import random_rotations

    generator = torch.Generator().manual_seed(seed)
    points = [torch.as_tensor(cloud, dtype=torch.float64) for cloud in clouds.values()]
    centroid = torch.stack([p.mean(0) for p in points])
    table = {"schema": SHAPE_ORIENTATIONS_SCHEMA, "names": list(clouds), "origin": "surface_centroid",
             "rotations": torch.cat((torch.eye(3)[None], random_rotations(frames - 1, generator))),
             "feature": torch.randn(len(points), frames, width, generator=generator), "centroid_unit": centroid,
             "radius_unit": torch.stack([(p - c).norm(dim=-1).max() for p, c in zip(points, centroid)]),
             "size_mean": 0.1, "size_std": 0.04, "provenance": {"frozen_sha256": "encoder"}}
    torch.save(table, path)
    return table


class InlineLogWriter:
    """TaskLogger's writer process run in the test's own process: each report (the payload TaskLogger.log queues,
    pickled as the queue pickles it) goes to TaskLogger.write_log on the writer-side logger, which writes into
    ``writer`` (a TensorBoard writer or a double). Attributes not defined here are ``writer``'s."""

    dropped_updates = 0
    """It writes every report (LogWriter's count of the dropped ones)."""

    def __init__(self, logger, writer):
        self._logger, self.writer, self._written = logger, writer, None

    def submit(self, payload: dict) -> None:
        import pickle

        from manipulation.tasks.kestrel.core.rl.task_logger import TaskLogger

        if self._written is None:
            # The writer starts with the training logger's state at its first report (init_logging_writer).
            self._written = TaskLogger.writer_process_logger(self._logger.writer_state(), self.writer)
        payload["dropped_updates"] = self.dropped_updates
        self._written.write_log(pickle.loads(pickle.dumps(payload)))

    def request_flush(self) -> None:
        """Its files are written in place: nothing to copy."""

    @property
    def logger(self):
        """The writer-side logger (its tot_time, layout flag, ...)."""
        return self._written

    def close(self) -> None:
        # The writer process writes the open target_metrics interval and closes its TensorBoard writer when it stops.
        if hasattr(self.writer, "close"):
            (self.writer.close if self._written is None else self._written.finish)()

    def __getattr__(self, name):
        return getattr(self.__dict__["writer"], name)


def inline_writer(logger, writer):
    """``logger.writer`` for a test that runs TaskLogger.log: the writer process's work, in process, into ``writer``."""
    logger.writer = InlineLogWriter(logger, writer)
    return writer


def attach_sensor_model(env, hand, joints: int = 29, **cfg):
    """A real sensing model (core/sensing/sensor_model.py; ``cfg`` its configuration, the defaults otherwise) on an
    environment double with ``scene.env_origins`` whose action manager returns ``hand`` (a hand term double: its
    controller's joint count and ``_joint_ids`` are set here); ``joints`` the articulation's (the FR3-mounted hand's 29
    by default), body 1 the end effector with ``end_effector_body_name``. Its episode state (layout, capture, restore)
    needs no kernel launch, so it runs on the CPU too."""
    from manipulation.tasks.kestrel.core.sensing.sensor_model import SensorModelAction, SensorModelActionCfg

    hand.controller.num_joints = len(H22_JOINT_NAMES)
    hand._joint_ids = list(range(joints - len(H22_JOINT_NAMES), joints))
    env.cfg = getattr(env, "cfg", None) or SimpleNamespace()
    env.cfg.decimation = getattr(env.cfg, "decimation", 4)
    env.physics_dt = getattr(env, "physics_dt", 1.0 / 240.0)
    term = SensorModelAction.__new__(SensorModelAction)
    term.cfg = SensorModelActionCfg(asset_name="robot", **cfg)
    term._env = env
    term._asset = SimpleNamespace(data=SimpleNamespace(joint_pos=SimpleNamespace(
        torch=torch.zeros(env.num_envs, joints, device=env.device))))
    term._object, term._palm_body_id = None, 0
    term._end_effector_body_id = 1 if term.cfg.end_effector_body_name is not None else -1
    term._setup()
    if torch.device(env.device).type != "cuda":
        # The buffers without the CUDA launches (none of them runs here).
        from manipulation.tasks.kestrel.core.kernels import launch

        cached, launch.CachedLaunch = launch.CachedLaunch, lambda kernel, device: None
        try:
            term._ensure()
        finally:
            launch.CachedLaunch = cached
    return term

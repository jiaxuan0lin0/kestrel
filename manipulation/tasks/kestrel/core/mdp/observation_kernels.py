"""The policy group's and the palm progress's observation columns, one Warp launch per term.

The formulas are the terms' (observations.py, final_band_progress.py), the same float32 operations in the same order without
contracted multiply-adds and with PyTorch's row reductions (kernels/warp_math.py). Isaac Lab's quaternion helpers contract some:
their TorchScript is fused after its first calls, and torch.cross is compiled with contraction. Against them the poses differ by
rounding (up to about 5e-7); with the cross products written out and run eagerly they are bit-identical."""

from __future__ import annotations

import warp as wp

from manipulation.tasks.kestrel.core.kernels.launch import KernelLaunch
from manipulation.tasks.kestrel.core.kernels.warp_math import (
    lanes16,
    nan_to_num_t,
    torch_clamp_min_t,
    torch_lane_add_t,
    torch_norm3_t,
    torch_sum4_t,
    torch_tree16_t,
)
from manipulation.tasks.kestrel.core.sensing.reference_pose_kernel import axis_angle_t, geodesic_error_t, palm_in_object_t

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})


def launch(owner, kernel, dim: int, args) -> None:
    """``kernel`` through the launch ``owner`` (a term) keeps for it: its arguments are packed again only when they change."""
    launches = owner.__dict__.setdefault("_launches", {})
    if kernel not in launches:
        launches[kernel] = KernelLaunch(kernel, args[-1].device)
    launches[kernel](dim, args)


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    return ::asinhf(x);
#else
    float a = x < 0.0f ? -x : x;
    float y = wp::log(a + wp::sqrt(a * a + 1.0f));
    return x < 0.0f ? -y : y;
#endif
""")
def asinh_t(x: float) -> float:
    """``torch.asinh``."""
    ...


@wp.func
def vec3_of(a: wp.array2d(dtype=float), n: int, first: int):
    return wp.vec3(a[n, first], a[n, first + 1], a[n, first + 2])


@wp.func
def vec4_of(a: wp.array2d(dtype=float), n: int, first: int):
    return wp.vec4(a[n, first], a[n, first + 1], a[n, first + 2], a[n, first + 3])


@wp.func
def sum3_t(v: wp.vec3):
    """``torch.sum`` of a row of three on CUDA (the lanes of torch_norm3_t)."""
    return (v[0] + v[2]) + v[1]


@wp.func
def write3(out: wp.array2d(dtype=float), n: int, first: int, v: wp.vec3, factor: float):
    out[n, first] = v[0] * factor
    out[n, first + 1] = v[1] * factor
    out[n, first + 2] = v[2] * factor


@wp.func
def write_rotation_6d(out: wp.array2d(dtype=float), n: int, first: int, q: wp.vec4):
    """observations._rotation_6d_from_quat: the first two columns of isaaclab's matrix_from_quat."""
    i = q[0]
    j = q[1]
    k = q[2]
    r = q[3]
    two_s = (1.0 / torch_sum4_t(wp.vec4(i * i, j * j, k * k, r * r))) * 2.0
    out[n, first] = 1.0 - two_s * (j * j + k * k)
    out[n, first + 1] = two_s * (i * j + k * r)
    out[n, first + 2] = two_s * (i * k - j * r)
    out[n, first + 3] = two_s * (i * j - k * r)
    out[n, first + 4] = 1.0 - two_s * (i * i + k * k)
    out[n, first + 5] = two_s * (j * k + i * r)


@wp.func
def quat_apply_inverse_t(q: wp.vec4, v: wp.vec3):
    """isaaclab.utils.math.quat_apply_inverse (x, y, z, w): v - w t + xyz x t with t = 2 xyz x v."""
    tx = (q[1] * v[2] - q[2] * v[1]) * 2.0
    ty = (q[2] * v[0] - q[0] * v[2]) * 2.0
    tz = (q[0] * v[1] - q[1] * v[0]) * 2.0
    return wp.vec3(v[0] - q[3] * tx + (q[1] * tz - q[2] * ty), v[1] - q[3] * ty + (q[2] * tx - q[0] * tz),
                   v[2] - q[3] * tz + (q[0] * ty - q[1] * tx))


@wp.func
def encode_stage_progress_t(raw: float):
    """observations.encode_stage_progress: linear in [0, 1], tanh tails."""
    if raw < 0.0:
        return wp.tanh(raw)
    if raw <= 1.0:
        return raw
    return 1.0 + wp.tanh(raw - 1.0)


@wp.func
def stage_progress_t(error: float, end_tolerance: float, width: float):
    """observations.stage_progress_from_error."""
    if width == 0.0:
        return 1.0
    return encode_stage_progress_t(1.0 + (end_tolerance - error) / width)


@wp.func
def hand_stage_progress_t(error: float, tolerance: float, width: float):
    """observations.hand_stage_progress_from_error."""
    denominator = tolerance
    if width > 0.0:
        denominator = width
    return encode_stage_progress_t(1.0 + (tolerance - error) / denominator)


@wp.kernel
def arm_proprioception(
    root_pose: wp.array2d(dtype=float), root_vel: wp.array2d(dtype=float), palm_pose: wp.array2d(dtype=float),
    palm_vel: wp.array2d(dtype=float), joint_pos: wp.array2d(dtype=float), joint_vel: wp.array2d(dtype=float),
    joint_vel_limits: wp.array2d(dtype=float), arm_ids: wp.array(dtype=wp.int64), hand_ids: wp.array(dtype=wp.int64),
    arm_limits: wp.array3d(dtype=float), hand_limits: wp.array3d(dtype=float), held_target: wp.array2d(dtype=float),
    arm_velocity: wp.array2d(dtype=float), arm_max_speed: wp.array2d(dtype=float), hand_target: wp.array2d(dtype=float),
    inverse_position: float, inverse_linear: float, inverse_angular: float, out: wp.array2d(dtype=float),
):
    n = wp.tid()
    root_position = vec3_of(root_pose, n, 0)
    root_quaternion = vec4_of(root_pose, n, 3)
    palm_position = vec3_of(palm_pose, n, 0)
    position, quaternion = palm_in_object_t(root_position, root_quaternion, palm_position, vec4_of(palm_pose, n, 3))
    write3(out, n, 0, position, inverse_position)
    write_rotation_6d(out, n, 3, quaternion)
    # observations._relative_twist
    offset = wp.vec3(palm_position[0] - root_position[0], palm_position[1] - root_position[1],
                     palm_position[2] - root_position[2])
    turn = vec3_of(root_vel, n, 3)
    linear = wp.vec3(palm_vel[n, 0] - root_vel[n, 0] - (turn[1] * offset[2] - turn[2] * offset[1]),
                     palm_vel[n, 1] - root_vel[n, 1] - (turn[2] * offset[0] - turn[0] * offset[2]),
                     palm_vel[n, 2] - root_vel[n, 2] - (turn[0] * offset[1] - turn[1] * offset[0]))
    angular = wp.vec3(palm_vel[n, 3] - turn[0], palm_vel[n, 4] - turn[1], palm_vel[n, 5] - turn[2])
    write3(out, n, 9, quat_apply_inverse_t(root_quaternion, linear), inverse_linear)
    write3(out, n, 12, quat_apply_inverse_t(root_quaternion, angular), inverse_angular)
    arm = arm_ids.shape[0]
    for j in range(arm):
        c = int(arm_ids[j])
        q = joint_pos[n, c]
        low = arm_limits[n, j, 0]
        span = torch_clamp_min_t(arm_limits[n, j, 1] - low, 1.0e-6)
        out[n, 15 + j] = 2.0 * (q - low) / span - 1.0
        out[n, 15 + arm + j] = joint_vel[n, c] / torch_clamp_min_t(wp.abs(joint_vel_limits[n, c]), 1.0e-6)
        out[n, 15 + 2 * arm + j] = (held_target[n, j] - q) / span
        out[n, 15 + 3 * arm + j] = arm_velocity[n, j] / arm_max_speed[n, j]
    first = 15 + 4 * arm
    hand = hand_ids.shape[0]
    for j in range(hand):
        c = int(hand_ids[j])
        q = joint_pos[n, c]
        low = hand_limits[n, j, 0]
        span = torch_clamp_min_t(hand_limits[n, j, 1] - low, 1.0e-6)
        out[n, first + j] = 2.0 * (q - low) / span - 1.0
        out[n, first + hand + j] = joint_vel[n, c] / torch_clamp_min_t(wp.abs(joint_vel_limits[n, c]), 1.0e-6)
        out[n, first + 2 * hand + j] = (hand_target[n, j] - q) / span


@wp.kernel
def pose_in_frame(frame: wp.array2d(dtype=float), pose: wp.array2d(dtype=float), inverse_position: float,
                  out: wp.array2d(dtype=float)):
    """The world pose ``pose`` in the frame of the world pose ``frame``: the position over its scale, the 6-D rotation."""
    n = wp.tid()
    position, quaternion = palm_in_object_t(vec3_of(frame, n, 0), vec4_of(frame, n, 3), vec3_of(pose, n, 0),
                                            vec4_of(pose, n, 3))
    write3(out, n, 0, position, inverse_position)
    write_rotation_6d(out, n, 3, quaternion)


@wp.func
def target_in_palm(object_pose: wp.array2d(dtype=float), palm_pose: wp.array2d(dtype=float),
                   target_position: wp.array2d(dtype=float), target_quaternion: wp.array2d(dtype=float), n: int):
    """The target palm pose (in the object frame) in the palm frame: the palm in the object frame, then the target in the palm."""
    position, quaternion = palm_in_object_t(vec3_of(object_pose, n, 0), vec4_of(object_pose, n, 3), vec3_of(palm_pose, n, 0),
                                            vec4_of(palm_pose, n, 3))
    way, turn = palm_in_object_t(position, quaternion, vec3_of(target_position, n, 0), vec4_of(target_quaternion, n, 0))
    return way, axis_angle_t(turn)


@wp.func
def finite_t(v: wp.vec3):
    return wp.vec3(nan_to_num_t(v[0], 0.0, 0.0, 0.0), nan_to_num_t(v[1], 0.0, 0.0, 0.0), nan_to_num_t(v[2], 0.0, 0.0, 0.0))


@wp.kernel
def goal_pose_error_at(object_pose: wp.array2d(dtype=float), palm_pose: wp.array2d(dtype=float),
                       target_position: wp.array2d(dtype=float), target_quaternion: wp.array2d(dtype=float),
                       position_error: wp.array2d(dtype=float), rotation_error: wp.array2d(dtype=float)):
    n = wp.tid()
    way, turn = target_in_palm(object_pose, palm_pose, target_position, target_quaternion, n)
    write3(position_error, n, 0, finite_t(way), 1.0)
    write3(rotation_error, n, 0, finite_t(turn), 1.0)


@wp.kernel
def goal_error(position_error: wp.array2d(dtype=float), rotation_error: wp.array2d(dtype=float),
               joint_pos: wp.array2d(dtype=float), joint_limits: wp.array3d(dtype=float), hand_ids: wp.array(dtype=wp.int64),
               target_hand_q: wp.array2d(dtype=float), position_square: float, rotation_square: float,
               out: wp.array2d(dtype=float)):
    n = wp.tid()
    p = vec3_of(position_error, n, 0)
    length = wp.sqrt(sum3_t(wp.vec3(p[0] * p[0], p[1] * p[1], p[2] * p[2])) + position_square)
    out[n, 0] = p[0] / length
    out[n, 1] = p[1] / length
    out[n, 2] = p[2] / length
    # observations.rotation_error_6d
    v = vec3_of(rotation_error, n, 0)
    angle = torch_norm3_t(v)
    unit = torch_clamp_min_t(angle, 1.0e-12)
    x = v[0] / unit
    y = v[1] / unit
    z = v[2] / unit
    sine = wp.sin(angle)
    half = wp.sin(0.5 * angle)
    versine = 2.0 * (half * half)
    length = wp.sqrt(sum3_t(wp.vec3(v[0] * v[0], v[1] * v[1], v[2] * v[2])) + rotation_square)
    out[n, 3] = versine * (x * x - 1.0) / length
    out[n, 4] = (sine * z + versine * y * x) / length
    out[n, 5] = (versine * z * x - sine * y) / length
    out[n, 6] = (versine * x * y - sine * z) / length
    out[n, 7] = versine * (y * y - 1.0) / length
    out[n, 8] = (sine * x + versine * z * y) / length
    for j in range(hand_ids.shape[0]):
        c = int(hand_ids[j])
        span = torch_clamp_min_t(joint_limits[n, c, 1] - joint_limits[n, c, 0], 1.0e-6)
        out[n, 9 + j] = (target_hand_q[n, j] - joint_pos[n, c]) / span


@wp.kernel
def target_condition(object_index: wp.array(dtype=wp.int64), target: wp.array2d(dtype=float),
                     target_hand_q: wp.array2d(dtype=float), hand_limits: wp.array3d(dtype=float), inverse_position: float,
                     finite: wp.array(dtype=wp.bool), out: wp.array2d(dtype=float)):
    """``finite`` (1,) stays True while every column is."""
    n = wp.tid()
    out[n, 0] = float(object_index[n])
    write3(out, n, 1, vec3_of(target, n, 0), inverse_position)
    write_rotation_6d(out, n, 4, vec4_of(target, n, 3))
    for j in range(target_hand_q.shape[1]):
        low = hand_limits[n, j, 0]
        span = torch_clamp_min_t(hand_limits[n, j, 1] - low, 1.0e-6)
        out[n, 10 + j] = 2.0 * (target_hand_q[n, j] - low) / span - 1.0
    for j in range(out.shape[1]):
        if not wp.isfinite(out[n, j]):
            finite[0] = False


@wp.kernel
def goal_error_magnitude(object_pose: wp.array2d(dtype=float), palm_pose: wp.array2d(dtype=float),
                         target_position: wp.array2d(dtype=float), target_quaternion: wp.array2d(dtype=float),
                         inverse_position_fine: float, inverse_position_span: float, inverse_rotation_fine: float,
                         inverse_rotation_span: float, out: wp.array2d(dtype=float)):
    n = wp.tid()
    way, turn = target_in_palm(object_pose, palm_pose, target_position, target_quaternion, n)
    out[n, 0] = asinh_t(torch_norm3_t(way) * inverse_position_fine) * inverse_position_span
    out[n, 1] = asinh_t(torch_norm3_t(turn) * inverse_rotation_fine) * inverse_rotation_span


@wp.kernel
def final_band_pose_progress(
    object_pose: wp.array2d(dtype=float), palm_pose: wp.array2d(dtype=float), joint_pos: wp.array2d(dtype=float),
    hand_ids: wp.array(dtype=wp.int64), target_position: wp.array2d(dtype=float), target_quaternion: wp.array2d(dtype=float),
    target_hand_q: wp.array2d(dtype=float), given_position_error: wp.array(dtype=float), given: int, tiny: float,
    inverse_joints: float, position_epsilon: float, rotation_epsilon: float, pending: wp.array(dtype=wp.bool),
    reset_position: wp.array(dtype=float), reset_rotation: wp.array(dtype=float), reset_hand_rms: wp.array(dtype=float),
    reset_hand_joint: wp.array2d(dtype=float), out: wp.array2d(dtype=float),
):
    """final_band.FinalBandReference.errors and observe (a pending episode's first finite errors are kept), then the palm's
    two progress columns; ``given`` != 0: the palm position error is ``given_position_error``."""
    n = wp.tid()
    position, quaternion = palm_in_object_t(vec3_of(object_pose, n, 0), vec4_of(object_pose, n, 3), vec3_of(palm_pose, n, 0),
                                            vec4_of(palm_pose, n, 3))
    if given != 0:
        distance = given_position_error[n]
    else:
        distance = torch_norm3_t(wp.vec3(position[0] - target_position[n, 0], position[1] - target_position[n, 1],
                                         position[2] - target_position[n, 2]))
    angle = geodesic_error_t(quaternion, vec4_of(target_quaternion, n, 0), tiny)
    joints = hand_ids.shape[0]
    if pending[n]:
        squares = lanes16()
        finite = wp.isfinite(distance) and wp.isfinite(angle)
        for j in range(joints):
            error = wp.abs(joint_pos[n, int(hand_ids[j])] - target_hand_q[n, j])
            squares = torch_lane_add_t(squares, j, error * error)
            finite = finite and wp.isfinite(error)
        rms = wp.sqrt(torch_tree16_t(squares) * inverse_joints)
        if finite and wp.isfinite(rms):
            pending[n] = False
            reset_position[n] = distance
            reset_rotation[n] = angle
            reset_hand_rms[n] = rms
            for j in range(joints):
                reset_hand_joint[n, j] = wp.abs(joint_pos[n, int(hand_ids[j])] - target_hand_q[n, j])
    if pending[n]:
        out[n, 0] = 0.0
        out[n, 1] = 0.0
    else:
        out[n, 0] = stage_progress_t(distance, position_epsilon, torch_clamp_min_t(reset_position[n] - position_epsilon, 0.0))
        out[n, 1] = stage_progress_t(angle, rotation_epsilon, torch_clamp_min_t(reset_rotation[n] - rotation_epsilon, 0.0))


__all__ = ["arm_proprioception", "asinh_t", "encode_stage_progress_t", "final_band_pose_progress", "goal_error",
           "goal_error_magnitude", "goal_pose_error_at", "hand_stage_progress_t", "launch", "pose_in_frame",
           "quat_apply_inverse_t", "stage_progress_t", "target_condition", "target_in_palm"]

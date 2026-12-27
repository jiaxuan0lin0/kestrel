"""The FR3 reset's starts from a small synthetic v8 arm start table (core/mdp/arm_reset.py, CPU Warp IK): a
self-stable and a hand-supported (lifted) composite near start, a near draw whose IK fails (a hover cell of its row,
KIND_HOVER) and a hover start are placed and solved consistently with their cells; a pinned start (the filter hook) runs
the same reset at the pinned cell's centre; the held-up near start stages its initial hand feed-forward. The hover
arm (hover_palm_targets, its IK) is stubbed: test_arm_hover_start.py."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from isaaclab.utils.math import combine_frame_transforms, quat_error_magnitude, quat_mul, subtract_frame_transforms

from manipulation.tasks.kestrel.core.mdp import arm_starts as starts
from manipulation.tasks.kestrel.core.scene.object_density import target_set_mass_contract  # noqa: E402
from manipulation.tasks.kestrel.core.mdp.arm_reset import ArmMountedResetMixin, ArmStartLog
from manipulation.tasks.kestrel.core.mdp.start_bins import FEEDFORWARD_LADDER, START_BINS
from manipulation.tasks.kestrel.core.targets.derived_inputs import write_assembled_header

DIGEST = "ab" * 32
HAND = 22
LEVELS = len(starts.START_LEVELS)
TILT = (math.sin(math.radians(10.0)), 0.0, 0.0, math.cos(math.radians(10.0)))
REST = {7: [0.02], 8: [0.02, 0.03], 9: [0.025]}
SPAWN = torch.tensor([0.005, 0.004])
LIFT = 0.031
# (target, orientation, level index, cell) of each near pair and (target, orientation, cell) of each hover cell.
NEAR = {7: (0, LEVELS - 1, 77), 8: (1, 4, 130), 9: (0, LEVELS - 1, 200)}
HOVER = {7: (0, 5), 8: (0, 300), 9: (0, 101)}
# The near pairs' initial feed-forward scales (table v8: their rung in every physics bin): target 7's pair rests on the
# table (none), target 8's lifted hand-supported pair 1.5, target 9's pair - lifted too, its IK fails (the fallback
# holds none) - 2.0.
SCALE = {7: 0.0, 8: 1.5, 9: 2.0}


def _bins(count):
    """The environments' physics bins (the stub's native_start_bin)."""
    return torch.arange(count) * 4 % START_BINS


def _direction(target):
    return np.linspace(-0.1, 0.2, HAND, dtype=np.float32) * (1 + target % 3)


class _Hand:
    """The hand action term's staging call (H22MITAction.set_reset_feedforward), recorded."""

    def __init__(self):
        self.staged = []

    def set_reset_feedforward(self, env_ids, feedforward):
        self.staged.append((env_ids.clone(), feedforward.clone()))


def _entry(target):
    grid = starts.generation_parameters()
    per = starts.cells_per_orientation(grid)
    count = len(REST[target])
    kinds = [starts.KIND_SELF_STABLE] + [starts.KIND_HAND_SUPPORTED] * (count - 1)
    near, hover = np.zeros((count, LEVELS, per), np.uint8), np.zeros((count, per), np.uint8)
    orientation, level, cell = NEAR[target]
    near[orientation, level, cell] = 1
    hover[HOVER[target]] = 1
    lift, rung = np.zeros((count, LEVELS)), np.zeros((count, LEVELS, START_BINS), np.uint8)
    if kinds[orientation] == starts.KIND_HAND_SUPPORTED or SCALE[target] > 0.0:
        lift[orientation, level] = LIFT
    rung[orientation, level] = FEEDFORWARD_LADDER.index(SCALE[target])
    hand_supported = np.asarray(kinds) == starts.KIND_HAND_SUPPORTED
    # The generator's dtypes (arm_starts.entry_bytes): float32 orientations, heights and lifts.
    return {"bank_index": np.full(count, -1), "orientation_xyzw": np.array([[0, 0, 0, 1.0], TILT][:count], np.float32),
            "rest_height_m": np.asarray(REST[target], np.float32), "orientation_kind": np.asarray(kinds),
            "tilt_from": np.where(hand_supported, 0, -1), "tilt_feature": np.where(hand_supported, 0, -1),
            "tilt_deg": np.where(hand_supported, 20.0, 0.0), "lift_m": lift.astype(np.float32), "touching": np.ones((count, LEVELS)),
            "near_mask": np.packbits(near, axis=-1), "hover_mask": np.packbits(hover, axis=-1),
            "feedforward_rung": rung, "feedforward_direction_nm": _direction(target),
            "level_penetration_m": np.zeros(LEVELS), "counts": np.zeros(3)}


def _table(tmp_path):
    path = tmp_path / "arm_starts.npz"
    placement = starts.placement()
    starts.write_arm_start_table(path, {t: _entry(t) for t in REST}, {
        **starts.feedforward_metadata(target_set_mass_contract(False)),
        "target_set": DIGEST, "controls": {"robot": {"base_position_m": placement["base_position_m"]},
                                           "table": {"x_bounds_m": placement["x_bounds_m"],
                                                     "y_bounds_m": placement["y_bounds_m"]}}})
    write_assembled_header(path, starts.ARM_START_COLUMNS_KIND, target_set=DIGEST)
    return starts.ArmStartTable(path, list(REST), "cpu", target_set=DIGEST,
                                rest_quaternion_xyzw=np.tile([0, 0, 0, 1.0], (len(REST), 1)),
                                near_top=np.zeros((starts.stored_orientation_rows(path, list(REST)), len(starts.START_LEVELS)), bool))


class _Reset(ArmMountedResetMixin):
    """The mixin's reset path on stubs: the rule-甲 draw, the hover arm and the grasp heights."""


class _Posture:
    """The posture rule's stub (test_arm_start_posture.py checks the rule itself): every solution keeps it unless
    ``result`` (2n,) - the jittered solutions', then the centre solutions' - says otherwise; it records its inputs."""

    def __init__(self):
        self.result, self.calls = None, []

    def check(self, q, table_offset, object_position_base, object_quaternion_xyzw, object_slot, palm_position_base,
              palm_quaternion_xyzw):
        self.calls.append((q, object_position_base, object_quaternion_xyzw, object_slot, palm_position_base,
                           palm_quaternion_xyzw))
        keeps = torch.ones(len(q), dtype=torch.bool) if self.result is None else self.result.clone()
        return torch.where(keeps, 0, 4).to(torch.int32)


def _reset(table, kinematics, slots, coin, palm_position_object, palm_quaternion_object):
    count = len(coin)
    term = _Reset.__new__(_Reset)
    root = torch.tensor([[*starts.placement()["base_position_m"], 0.0, 0.0, 0.0, 1.0]]).repeat(count, 1)
    term.__dict__.update(
        _arm_starts=table, start_override=None, _device="cpu", _native_start_bins=lambda env_ids: _bins(count)[env_ids],
        start_held_up=torch.zeros(count, dtype=torch.bool),
        _env=SimpleNamespace(num_envs=count), table_height_dr_m=0.0,
        table_height_shift_m=torch.zeros(count), start_kind=torch.full((count,), starts.KIND_HOVER),
        start_cell=torch.full((count,), -1), contact_start=torch.zeros(count, dtype=torch.bool),
        _object_catalog=SimpleNamespace(env_object_index=torch.tensor([0, 0, 1, 0]), spawn_clearance_m=SPAWN),
        _target_slot_object=torch.tensor([0, 0, 1]),
        _final_palm_position_object=palm_position_object, _final_palm_quaternion_object=palm_quaternion_object,
        _final_hand_q=torch.linspace(0.1, 0.9, 3 * HAND).view(3, HAND), _arm_base=starts.base_position("cpu"),
        _robot=SimpleNamespace(data=SimpleNamespace(default_root_pose=SimpleNamespace(torch=root)),
                               write_root_pose_to_sim_index=lambda root_pose, env_ids: None),
        arm_kinematics=kinematics, _arm_seeds=starts.seed_tensors("cpu"), _arm_home_seed=starts.home_joints("cpu"),
        _arm_posture=_Posture(),
        arm_start_log=ArmStartLog("cpu"), _arm_grasp_heights=SimpleNamespace(lookup=lambda s, b: torch.zeros(len(s))),
        _arm_orientation_height_m=torch.full((len(table.bank_index),), 0.05),
        _fixed_base_joint_columns=torch.arange(7), _fixed_hand_joint_columns=torch.arange(7, 7 + HAND),
        _draw_grasp_rows=lambda n, share: (slots.clone(), coin.clone()),
        _near_rows=lambda hover, coin, weight, bins: hover, _near_coin_shares=lambda share: share,
        _record_start_types=lambda coin, near: None,
        _arm_hover_start=lambda env_ids, joints, top: (joints + 0.25, torch.ones(len(env_ids), dtype=torch.bool)))
    # The reset's object swap (ArmMountedResetMixin._swap_objects) on the stub catalog: its live index only.
    term._swap_objects = lambda env_ids, objects: term._object_catalog.env_object_index.index_copy_(0, env_ids, objects)
    return term


def _home_palms(table, kinematics):
    """Each near pair's reference palm: the FR3 home palm pose at the composite's cell-centre placement (so the cell
    centre solves); target 9's palm 2 m away (no solution: the near fallback)."""
    grid = table.grid
    nx, ny = starts.grid_bins(grid)
    home_p, home_q, _ = kinematics.fk(starts.home_joints("cpu")[None])
    home_p = home_p + starts.base_position("cpu")
    palm_p, palm_q = torch.zeros(3, 3), torch.zeros(3, 4)
    for slot, target in enumerate(REST):
        orientation, level, cell = NEAR[target]
        row = int(table.slot_orientation_first[slot]) + orientation
        offset = SPAWN[0] + (LIFT if target == 8 else 0.0)
        _, _, position, quaternion, *_ = starts.centre_palm_targets(
            table.orientation_xyzw[row][None], table.rest_height_m[row][None], offset[None],
            torch.tensor([cell // (nx * ny)]), torch.tensor([(cell // ny) % nx]), torch.tensor([cell % ny]), grid,
            torch.zeros(1, 3), torch.tensor([[0.0, 0.0, 0.0, 1.0]]), starts.base_position("cpu"))
        palm_p[slot], palm_q[slot] = (t[0] for t in subtract_frame_transforms(position, quaternion, home_p, home_q))
    palm_p[2] = torch.tensor([2.0, 0.0, 0.0])
    return palm_p, palm_q


def test_composite_near_and_hover_starts_follow_their_cells(tmp_path):
    torch.manual_seed(5)
    table, kinematics = _table(tmp_path), starts.cell_kinematics("cpu")
    grid = table.grid
    nx, ny = starts.grid_bins(grid)
    palm_p, palm_q = _home_palms(table, kinematics)
    slots, coin = torch.tensor([0, 1, 2, 0]), torch.tensor([True, True, True, False])
    term = _reset(table, kinematics, slots, coin, palm_p, palm_q)
    hand = _Hand()
    env = SimpleNamespace(scene=SimpleNamespace(env_origins=torch.zeros(4, 3)),
                          action_manager=SimpleNamespace(get_term=lambda name: {"hand": hand}[name]))
    env_ids = torch.arange(4)

    def run():
        pose = torch.zeros(4, 7)
        start = term._sample_start(env, env_ids, pose, (-math.pi, math.pi))
        joints = term._hand_start(env, env_ids, torch.zeros(4, 7 + HAND), pose, start)
        return pose, start, joints

    pose, start, joints = run()
    expected_kind = [starts.KIND_SELF_STABLE, starts.KIND_HAND_SUPPORTED, starts.KIND_HOVER, starts.KIND_HOVER]
    assert term.start_kind.tolist() == expected_kind and start.kind.tolist() == expected_kind
    assert term.contact_start.tolist() == [True, True, False, False]
    assert torch.equal(term.start_cell, start.cell)
    bank, orientation, rest, yaw_bin, x_bin, y_bin, kind, level, lift, row = table.cells(start.cell, slots)
    cell = (yaw_bin * nx + x_bin) * ny + y_bin
    # The near starts' own cells; the fallback and the hover start a hover cell of their row (level 0, no lift).
    assert cell.tolist() == [NEAR[7][2], NEAR[8][2], HOVER[9][1], HOVER[7][1]]
    assert torch.equal(start.cell[2:], torch.stack((table.slot_hover_first[2], table.slot_hover_first[0])))
    near = term.contact_start
    # Placement: the cell's orientation turned about z by a yaw in its bin, the centre in its square, at rest height +
    # spawn clearance (+ the composite's lift for a near start) above the top; the reset pose the written one.
    turn = quat_mul(pose[:, 3:7], torch.cat((-orientation[:, :3], orientation[:, 3:]), -1))
    assert float(turn[:, :2].abs().max()) < 1e-6
    yaw = 2.0 * torch.atan2(turn[:, 2], turn[:, 3])
    width = 2.0 * math.pi / grid["yaw_bins"]
    offset = torch.remainder(yaw - (-math.pi + yaw_bin * width) + 1e-5, 2.0 * math.pi) - 1e-5
    assert bool(((offset >= -1e-5) & (offset <= width + 1e-5)).all())
    (x0, _), (y0, _) = grid["region_m"]
    low = torch.stack((x0 + x_bin * grid["cell_m"], y0 + y_bin * grid["cell_m"]), -1)
    assert bool((((pose[:, :2] - low) >= -1e-6) & ((pose[:, :2] - low) <= grid["cell_m"] + 1e-6)).all())
    spawn = SPAWN[torch.tensor([0, 0, 1, 0])]
    lifted = torch.where(near, lift, 0.0)
    assert lifted.tolist() == pytest.approx([0.0, LIFT, 0.0, 0.0])
    torch.testing.assert_close(pose[:, 2], rest + spawn + lifted)
    # The tracker's reset pose is the written placement, lift and spawn clearance included (no free lift).
    assert torch.equal(start.settled_position, pose[:, :3])
    # The near starts' arms reach the reference palm at the written object pose (the reset IK's 2 mm / 1 deg) and
    # their hands are the level times the grasp hand; the others keep the (stubbed) hover joints.
    target_p, target_q = (t[near] for t in subtract_frame_transforms(
        starts.base_position("cpu").expand(4, 3), torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(4, 4),
        *combine_frame_transforms(pose[:, :3], pose[:, 3:7], palm_p[slots], palm_q[slots])))
    fk_p, fk_q, clearance = kinematics.fk(joints[near][:, :7])
    assert float((fk_p - target_p).norm(dim=-1).max()) < 2.0e-3
    assert float(quat_error_magnitude(fk_q, target_q).max()) < math.radians(1.0)
    assert float(clearance.min()) >= 0.0
    torch.testing.assert_close(joints[near][:, 7:], level[near][:, None] * term._final_hand_q[slots[near]])
    assert level[:2].tolist() == pytest.approx([1.0, starts.START_LEVELS[4]])
    torch.testing.assert_close(joints[~near], torch.full((2, 7 + HAND), 0.25))
    log = term.arm_start_log.drain()
    assert log["Reset/arm_start_hover_fallback_rate"] == [1.0, 3.0]
    assert log["Reset/arm_hover_ik_rate"] == [2.0, 2.0]
    # The initial hand feed-forward (v7): target 8's held-up start requests its pair's scale times its direction; the
    # on-table start, the fallback of target 9's held-up but unsolved pair and the hover start none. Staged for the
    # hand's reset in one call over the reset environments.
    expected = torch.zeros(4, HAND)
    expected[1] = SCALE[8] * torch.from_numpy(_direction(8))
    torch.testing.assert_close(start.hand_feedforward, expected)
    assert len(hand.staged) == 1 and torch.equal(hand.staged[0][0], env_ids)
    torch.testing.assert_close(hand.staged[0][1], expected)

    # The filter hook: environment 2 (drawn object 1's target 9) pinned to target 8's near cell at the cell centre runs
    # the same reset there, on target 8's object (the swap follows the pinned slot).
    orientation8, level8, cell8 = NEAR[8]
    stored = table.stored_index(torch.tensor([1]), torch.tensor([orientation8]), torch.tensor([level8]),
                                torch.tensor([cell8]))
    term.pin_starts(torch.tensor([2]), torch.tensor([1]), stored, True, jitter=torch.zeros(1, 3))
    pose, start, joints = run()
    assert term._object_catalog.env_object_index.tolist() == [0, 0, 0, 0]
    assert int(term.start_kind[2]) == starts.KIND_HAND_SUPPORTED and int(start.slots[2]) == 1
    assert int(term.start_cell[2]) == int(stored)
    centre_yaw, centre_xy = starts.cell_centres(*(torch.tensor([v]) for v in (cell8 // (nx * ny), (cell8 // ny) % nx,
                                                                                 cell8 % ny)), grid)
    torch.testing.assert_close(pose[2, :2], centre_xy[0])
    torch.testing.assert_close(float(start.yaw[2]), float(centre_yaw[0]))
    torch.testing.assert_close(float(pose[2, 2]), float(table.rest_height_m[2] + SPAWN[0] + LIFT))
    torch.testing.assert_close(start.hand_feedforward[2], SCALE[8] * torch.from_numpy(_direction(8)))
    term.unpin_starts()
    assert term.start_override is None


def test_the_reset_writes_only_a_solution_that_keeps_the_posture_rule(tmp_path):
    """Review 12-01 item 1: the jittered placement is solved from the centre's solution and written only where it keeps
    the posture rule; else the cell centre where its solution keeps it; else a hover cell. A pinned zero jitter writes
    the cell centre's own solution (the generator's)."""
    torch.manual_seed(7)
    table, kinematics = _table(tmp_path), starts.cell_kinematics("cpu")
    grid = table.grid
    nx, ny = starts.grid_bins(grid)
    palm_p, palm_q = _home_palms(table, kinematics)
    slots, coin = torch.tensor([0, 1, 0, 1]), torch.ones(4, dtype=torch.bool)
    term = _reset(table, kinematics, slots, coin, palm_p, palm_q)
    term._object_catalog.env_object_index = torch.tensor([0, 0, 0, 0])
    hand = _Hand()
    env = SimpleNamespace(scene=SimpleNamespace(env_origins=torch.zeros(4, 3)),
                          action_manager=SimpleNamespace(get_term=lambda name: {"hand": hand}[name]))
    env_ids = torch.arange(4)
    # The jittered solutions keep the rule only in environment 1, the centre's in 0, 1 and 3.
    term._arm_posture.result = torch.tensor([False, True, False, False, True, True, False, True])
    pose = torch.zeros(4, 7)
    start = term._sample_start(env, env_ids, pose, (-math.pi, math.pi))
    kinds = [starts.KIND_SELF_STABLE, starts.KIND_HAND_SUPPORTED]
    assert start.kind.tolist() == [kinds[0], kinds[1], starts.KIND_HOVER, kinds[1]]
    # Environments 0 and 3 at their cell centres exactly, 1 jittered inside its cell.
    cells = torch.tensor([NEAR[7][2], NEAR[8][2], NEAR[7][2], NEAR[8][2]])
    centre_yaw, centre_xy = starts.cell_centres(cells // (nx * ny), (cells // ny) % nx, cells % ny, grid)
    torch.testing.assert_close(pose[[0, 3], :2], centre_xy[[0, 3]])
    torch.testing.assert_close(start.yaw[[0, 3]], centre_yaw[[0, 3]])
    assert float((pose[1, :2] - centre_xy[1]).abs().max()) > 1e-4
    # The rule saw both solutions at their placements and palm targets in the base frame: the written arm is the one it
    # passed, the palm target the reference palm at the written object pose.
    q, position_base, quaternion, slot, palm_base, palm_quaternion = term._arm_posture.calls[-1]
    base = starts.base_position("cpu")
    torch.testing.assert_close(position_base[[4, 7]] + base, pose[[0, 3], :3])
    torch.testing.assert_close(position_base[1] + base, pose[1, :3])
    torch.testing.assert_close(quaternion[[4, 1, 7]], pose[[0, 1, 3], 3:7])
    assert torch.equal(start.arm_q[[0, 3]], q[[4, 7]].to(start.arm_q.dtype))
    assert torch.equal(start.arm_q[1], q[1].to(start.arm_q.dtype))
    assert slot.tolist() == [0] * 8
    target_p, target_q = combine_frame_transforms(pose[[0, 1, 3], :3], pose[[0, 1, 3], 3:7], palm_p[slots[[0, 1, 3]]],
                                                  palm_q[slots[[0, 1, 3]]])
    torch.testing.assert_close(palm_base[[4, 1, 7]] + base, target_p, atol=1e-6, rtol=0)
    assert float(quat_error_magnitude(palm_quaternion[[4, 1, 7]], target_q).max()) < 1e-5
    log = term.arm_start_log.drain()
    assert log["Reset/arm_start_jittered_rate"] == [1.0, 4.0]
    assert log["Reset/arm_start_centre_rate"] == [2.0, 4.0]
    assert log["Reset/arm_start_hover_fallback_rate"] == [1.0, 4.0]
    assert log["Reset/arm_start_jittered_posture_fail_rate"] == [3.0, 4.0]
    assert log["Reset/arm_start_centre_posture_fail_rate"] == [1.0, 4.0]

    # A pinned zero jitter: the cell centre's own solution (grasp_seeds, nearest home), even where the jittered
    # problem - the same palm pose - would keep the rule.
    term._arm_posture.result = None
    stored = table.stored_index(torch.tensor([1]), torch.tensor([NEAR[8][0]]), torch.tensor([NEAR[8][1]]),
                                torch.tensor([NEAR[8][2]]))
    term.pin_starts(torch.tensor([1]), torch.tensor([1]), stored, True, jitter=torch.zeros(1, 3))
    pose = torch.zeros(4, 7)
    start = term._sample_start(env, env_ids, pose, (-math.pi, math.pi))
    q = term._arm_posture.calls[-1][0]
    assert torch.equal(start.arm_q[1], q[4 + 1].to(start.arm_q.dtype))
    torch.testing.assert_close(pose[1, :2], centre_xy[1])
    assert term.arm_start_log.drain()["Reset/arm_start_centre_rate"] == [1.0, 4.0]


def test_a_pinned_feedforward_scale_changes_only_the_pinned_written_near_starts(tmp_path):
    """The filter's ladder hook (pin_starts(feedforward_scale=...)): a pinned near start the reset writes holds the
    pinned scale times its slot's direction instead of its pair's; everything else of the reset, the unpinned lanes, a
    pinned fallback (none) and a pin without a scale (the table's) stay bit-identical; with no pin (the training) the
    feed-forward is the table's own product."""
    table, kinematics = _table(tmp_path), starts.cell_kinematics("cpu")
    palm_p, palm_q = _home_palms(table, kinematics)
    slots, coin = torch.tensor([0, 1, 2, 0]), torch.tensor([True, True, True, False])
    term = _reset(table, kinematics, slots, coin, palm_p, palm_q)
    hand = _Hand()
    env = SimpleNamespace(scene=SimpleNamespace(env_origins=torch.zeros(4, 3)),
                          action_manager=SimpleNamespace(get_term=lambda name: {"hand": hand}[name]))
    env_ids = torch.arange(4)

    def run():
        torch.manual_seed(11)
        pose = torch.zeros(4, 7)
        start = term._sample_start(env, env_ids, pose, (-math.pi, math.pi))
        joints = term._hand_start(env, env_ids, torch.zeros(4, 7 + HAND), pose, start)
        return pose, start, joints

    def near_cell(slot, target):
        orientation, level, cell = NEAR[target]
        return table.stored_index(torch.tensor([slot]), torch.tensor([orientation]), torch.tensor([level]),
                                  torch.tensor([cell]))

    def same_reset(a, b):
        for x, y in zip(a, b, strict=True):
            if isinstance(x, torch.Tensor):
                assert torch.equal(x, y)
        for name in ("slots", "yaw", "settled_position", "arm_q", "hand_q", "kind", "cell", "grasp_height"):
            assert torch.equal(getattr(a[1], name), getattr(b[1], name)), name

    # The training path: no pin, the table's product on the written near starts (target 8's held-up one), else none.
    base = run()
    started = base[1].kind != starts.KIND_HOVER
    assert started.tolist() == [True, True, False, False]
    table_feedforward = torch.where(started[:, None], table.initial_feedforward(base[1].cell, slots, _bins(4)), 0.0)
    assert torch.equal(base[1].hand_feedforward, table_feedforward)
    assert float(table_feedforward[1].abs().max()) > 0.0

    # Pinned: environment 1 (target 8's held-up cell) at rung 0.75, 2 (target 9's, its IK fails) at 3.0, 0 (target 7's
    # on-table cell) without a scale; 3 unpinned. Only environment 1's feed-forward moves, to 0.75 x its direction.
    term.pin_starts(torch.tensor([1, 2]), torch.tensor([1, 2]), torch.cat((near_cell(1, 8), near_cell(2, 9))), True,
                    feedforward_scale=torch.tensor([0.75, 3.0]))
    term.pin_starts(torch.tensor([0]), torch.tensor([0]), near_cell(0, 7), True)
    hand.staged.clear()
    pinned = run()
    same_reset(base, pinned)
    expected = base[1].hand_feedforward.clone()
    expected[1] = torch.tensor(0.75, dtype=torch.float32) * table.feedforward_direction_nm[1]
    assert torch.equal(pinned[1].hand_feedforward, expected)
    assert len(hand.staged) == 1 and torch.equal(hand.staged[0][1], expected)

    # The pinned scale equal to the pair's own: bit-identical to the table's; re-pinned without a scale: the table's.
    term.pin_starts(torch.tensor([1]), torch.tensor([1]), near_cell(1, 8), True,
                    feedforward_scale=torch.tensor([SCALE[8]]))
    assert torch.equal(run()[1].hand_feedforward, base[1].hand_feedforward)
    term.pin_starts(torch.tensor([1]), torch.tensor([1]), near_cell(1, 8), True)
    assert torch.equal(run()[1].hand_feedforward, base[1].hand_feedforward)
    for bad in (-0.25, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="feed-forward scale"):
            term.pin_starts(torch.tensor([1]), torch.tensor([1]), near_cell(1, 8), True,
                            feedforward_scale=torch.tensor([bad]))
    # A refused pin leaves the pins as they were (environment 2 keeps its rung, 1 the table's).
    assert term.start_override.feedforward_pinned.tolist() == [False, False, True, False]
    term.unpin_starts()
    same_reset(base, run())
    assert torch.equal(run()[1].hand_feedforward, base[1].hand_feedforward)


def test_a_pin_is_checked_whole_and_a_near_start_on_the_table_holds_no_feedforward(tmp_path):
    """Codex p3b2 Medium 12: a pinned scale on a written near start resting on the table (lift 0, target 7's pair)
    holds none; a pin with a repeated, negative or out-of-range environment id or a length that does not match is
    refused before anything is written (no override appears, an existing one keeps its pins)."""
    table, kinematics = _table(tmp_path), starts.cell_kinematics("cpu")
    palm_p, palm_q = _home_palms(table, kinematics)
    slots, coin = torch.tensor([0, 1, 2, 0]), torch.tensor([True, True, True, False])
    term = _reset(table, kinematics, slots, coin, palm_p, palm_q)
    hand = _Hand()
    env = SimpleNamespace(scene=SimpleNamespace(env_origins=torch.zeros(4, 3)),
                          action_manager=SimpleNamespace(get_term=lambda name: {"hand": hand}[name]))
    env_ids = torch.arange(4)

    def run():
        torch.manual_seed(11)
        return term._sample_start(env, env_ids, torch.zeros(4, 7), (-math.pi, math.pi))

    def near_cell(slot, target):
        orientation, level, cell = NEAR[target]
        return table.stored_index(torch.tensor([slot]), torch.tensor([orientation]), torch.tensor([level]),
                                  torch.tensor([cell]))

    base = run()
    assert (base.kind != starts.KIND_HOVER).tolist()[0] and float(base.hand_feedforward[0].abs().max()) == 0.0
    for ids, scale in ((torch.tensor([0, 0]), [1.0, 1.0]), (torch.tensor([-1]), [1.0]), (torch.tensor([4]), [1.0]),
                       (torch.tensor([0]), [1.0, 2.0])):
        with pytest.raises(ValueError):
            term.pin_starts(ids, torch.zeros(len(ids), dtype=torch.long), near_cell(0, 7).repeat(len(ids)), True,
                            feedforward_scale=torch.tensor(scale))
        assert term.start_override is None
    term.pin_starts(torch.tensor([0]), torch.tensor([0]), near_cell(0, 7), True, feedforward_scale=torch.tensor([1.0]))
    pinned = run()
    assert torch.equal(pinned.hand_feedforward, base.hand_feedforward)
    with pytest.raises(ValueError):
        term.pin_starts(torch.tensor([1, 2]), torch.tensor([1, 2]), torch.cat((near_cell(1, 8), near_cell(2, 9))),
                        True, feedforward_scale=torch.tensor([0.5]))
    assert term.start_override.active.tolist() == [True, False, False, False]
    assert term.start_override.feedforward_pinned.tolist() == [True, False, False, False]

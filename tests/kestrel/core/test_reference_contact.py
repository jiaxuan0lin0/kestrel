"""Reference-contact guidance (core/mdp/reference_contact.py; user 11-06: arm D of the r16e2 line, Kestrel)."""

import json
import math
from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.core.constants import DISCOUNT
from manipulation.tasks.kestrel.core.mdp import reference_contact as rc
from manipulation.tasks.kestrel.core.sensing.palmar_contacts import ANNOTATION_PATH
from manipulation.tasks.kestrel.core.targets.defaults import DEFAULT_TARGET_SET
from manipulation.tasks.kestrel.core.targets.reference_contacts import read_reference_table
from manipulation.tasks.kestrel.core.targets.target_set import load, resolve

TARGETS = [111, 112, 113, 114, 211, 212, 213, 214, 311, 312, 313, 314, 401, 402, 403, 404]


def _payload():
    return read_reference_table(resolve(DEFAULT_TARGET_SET))[0]


def _table():
    names, _, _ = rc.geometry_arrays(ANNOTATION_PATH)
    return rc.ReferenceTable(_payload(), names), names


def test_the_v3_table_covers_every_target_and_was_built_for_this_geometry_and_target_set():
    table, _ = _table()
    assert table.target_ids.tolist() == TARGETS
    assert table.covered.all()  # v3 (11-10): 212 too (thumb, index, middle)
    assert table.coverage_fingers[TARGETS.index(212)] == [0, 1, 2]
    payload = _payload()
    assert payload["validation"]["kind"] == "v3_grasp_label_contact_valid"
    assert rc._sha256(ANNOTATION_PATH) == payload["geometry_sha256"]
    # The table is the default TargetSet's derived input, bound to its digest.
    assert payload["target_set"] == load(DEFAULT_TARGET_SET).digest
    slots, covered = table.slots(torch.tensor([213, 212, 999, 111]))
    assert slots[[0, 1, 3]].tolist() == [TARGETS.index(213), TARGETS.index(212), 0]
    assert covered.tolist() == [True, True, False, True]


def test_the_recall_is_the_mean_over_reference_fingers_of_load_and_distance():
    # Episode 0: thumb (two points, the nearer counts, loaded) and index; the middle point is not validated.
    # Episode 1: only the thumb is validated - fewer than two reference fingers recall nothing.
    distance = torch.tensor([[0.02, 0.005, 0.01, 0.3], [0.0, 0.0, 0.0, 0.0]])
    fingers = torch.tensor([[0, 0, 1, 2], [0, 0, 1, -1]])
    valid = torch.tensor([[True, True, True, False], [True, True, False, False]])
    loaded = torch.tensor([[True, False, False, False, False], [True] * 5])
    recall = rc.reference_recall(distance, fingers, valid, loaded, torch.tensor([0.01, 0.01]))
    expected = (1.0 * 0.01 / (0.01 + 0.005) + 0.5 * 0.01 / (0.01 + 0.01)) / 2
    torch.testing.assert_close(recall, torch.tensor([expected, 0.0]))
    # Non-reference fingers neither pay nor cost: loading the middle and ring fingers changes nothing.
    loaded_more = loaded.clone()
    loaded_more[0, 2:4] = True
    torch.testing.assert_close(rc.reference_recall(distance, fingers, valid, loaded_more, torch.tensor([0.01, 0.01])),
                               recall)


def test_the_ledger_settles_gamma_next_minus_previous_with_zero_endpoints():
    credit = rc.SignedAuxiliaryCredit(3, discount=0.9)
    first = credit.settle(1, torch.tensor([1.0, 2.0, 0.5]), torch.tensor([False, False, True])).clone()
    torch.testing.assert_close(first, torch.tensor([0.9, 1.8, 0.0]))
    assert credit.settle(1, torch.tensor([5.0, 5.0, 5.0]), torch.zeros(3, dtype=torch.bool)) is credit.cached
    second = credit.settle(2, torch.tensor([1.5, 2.0, 1.0]), torch.tensor([True, False, False])).clone()
    torch.testing.assert_close(second, torch.tensor([-1.0, 0.9 * 2.0 - 2.0, 0.9 * 1.0]))
    with pytest.raises(ValueError):
        credit.settle(1, torch.zeros(3), torch.zeros(3, dtype=torch.bool))
    credit.reset([1])
    credit.install([0], torch.tensor([0.7]))
    assert credit.previous.tolist() == pytest.approx([0.7, 0.0, 1.0])


def test_an_episode_of_the_auxiliary_sums_to_zero_discounted():
    # A_0 = 0 at the reset and A = 0 at the ending: sum_t gamma^t (gamma A_{t+1} - A_t) telescopes to zero.
    torch.manual_seed(0)
    values = torch.rand(30)
    credit = rc.SignedAuxiliaryCredit(1, discount=DISCOUNT)
    total = 0.0
    for t in range(30):
        increment = credit.settle(t + 1, values[t:t + 1], torch.tensor([t == 29]))
        total += DISCOUNT ** t * increment.item()
    assert total == pytest.approx(0.0, abs=1e-5)


def test_point_triangle_distances_cover_the_face_the_edges_and_the_vertices():
    tri = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    points = torch.tensor([[0.2, 0.2, 0.5], [0.5, -0.3, 0.0], [-0.3, -0.4, 0.0], [1.0, 1.0, 0.0]])
    distance = rc.point_triangle_distances(points, tri)[:, 0]
    torch.testing.assert_close(distance, torch.tensor([0.5, 0.3, 0.5, math.sqrt(0.5)]))


def _identity_poses(count, bodies):
    pose = torch.zeros(count, bodies, 7)
    pose[..., 6] = 1.0
    return pose


def test_the_cpu_distance_finds_a_reference_point_on_its_link_surface():
    table, names = _table()
    distance = rc.ReferenceDistance(ANNOTATION_PATH)
    slot = TARGETS.index(213)
    k = int(torch.nonzero(table.valid[slot]).flatten()[0])
    body = int(table.bodies[slot, k])
    start, count = distance.ranges[body].tolist()
    vertex = distance.triangles[start, 0]
    # Place the object so that its reference point lands on a vertex of the link's first accepted triangle.
    obj = torch.zeros(1, 7)
    obj[0, 6] = 1.0
    obj[0, :3] = vertex - table.points[slot, k]
    d = distance(table, torch.tensor([slot]), _identity_poses(1, len(names)), obj)
    assert d[0, k].item() == pytest.approx(0.0, abs=1e-6)
    far = obj.clone()
    far[0, :3] += torch.tensor([0.0, 0.0, 1.0])
    assert distance(table, torch.tensor([slot]), _identity_poses(1, len(names)), far)[0, k].item() > 0.5
    assert torch.isinf(d[0, ~table.valid[slot]]).all()


class _Tracker(SimpleNamespace):
    def sync_latest(self):
        self.synced += 1

    def reference_contact_scope(self, ids):
        return self.scope(ids)

    def reference_contact_endpoint_scope(self, ids):
        # K11's kept episodes: none unless a test sets a ``kept`` (N,) mask.
        kept = getattr(self, "kept", None)
        return torch.zeros(len(ids), dtype=torch.bool) if kept is None else kept[ids]


def _guidance(n, goals, scope, name="episode"):
    """The term without IsaacLab: its runtime fields only (the constructor's checks are tested above). ``name``: the
    term's scope key ("episode": the plain recall; "practice_through_final": Kestrel's direction-aware Q_new)."""
    table, names = _table()
    term = rc.ReferenceContactGuidance.__new__(rc.ReferenceContactGuidance)
    poses = _identity_poses(n, len(names))
    tracker = _Tracker(episode_goal_index=torch.tensor(goals), scope=scope, synced=0,
                       _robot=SimpleNamespace(data=SimpleNamespace(body_link_pose_w=SimpleNamespace(torch=poses))),
                       _asset=SimpleNamespace(data=SimpleNamespace(root_link_pose_w=SimpleNamespace(torch=_identity_poses(n, 1)[:, 0]))),
                       current_contact_signature=torch.zeros(n, 5, dtype=torch.bool),
                       current_direction_score=torch.zeros(n, 5),
                       current_direction_valid=torch.zeros(n, 5, dtype=torch.bool))
    env = SimpleNamespace(num_envs=n, device="cpu", step_dt=0.05, common_step_counter=1,
                          termination_manager=SimpleNamespace(dones=torch.zeros(n, dtype=torch.bool)))
    term._env, term.cfg, term.scope = env, None, name
    term.table, term.distance, term.tracker = table, rc.ReferenceDistance(ANNOTATION_PATH), tracker
    term._fixed_body_ids = torch.arange(len(names))
    term._init_runtime(n, "cpu")
    return term, env, tracker


def test_the_potential_is_twice_the_recall_minus_the_preview_where_the_scope_and_the_table_apply():
    def scope(ids):
        active = torch.tensor([True, True, False, True])[ids]
        preview = torch.tensor([0.25, 0.0, 0.0, 0.5])[ids]
        return active, preview, torch.full((len(ids),), 0.01)

    term, env, tracker = _guidance(4, [213, 111, 213, 999], scope)  # 999: no table row
    value = term.value()
    rows, covered = term.table.slots(tracker.episode_goal_index)
    d = term.distance(term.table, rows[:2], tracker._robot.data.body_link_pose_w.torch[:2],
                      tracker._asset.data.root_link_pose_w.torch[:2])
    recall = rc.reference_recall(d, term.table.fingers[rows[:2]], term.table.valid[rows[:2]],
                                 torch.zeros(2, 5, dtype=torch.bool), torch.full((2,), 0.01))
    torch.testing.assert_close(value, torch.cat((2.0 * (recall - torch.tensor([0.25, 0.0])), torch.zeros(2))))
    assert term.diagnostics.active.tolist() == [True, True, False, False]
    # Settled: gamma A - 0 at the first step, A = 0 for an episode that ended.
    env.termination_manager.dones = torch.tensor([False, True, False, False])
    reward = term(env) * env.step_dt
    torch.testing.assert_close(reward, torch.stack((DISCOUNT * value[0], torch.tensor(0.0), value[2], value[3])))
    assert tracker.synced == 1


def test_a_restore_installs_the_restored_state_where_progress_is_supported():
    term, _, _ = _guidance(3, [213, 213, 111], lambda ids: (torch.ones(len(ids), dtype=torch.bool),
                                                            torch.zeros(len(ids)), torch.full((len(ids),), 0.01)))
    expected = term.value(torch.tensor([0, 2]))
    term.install(torch.tensor([0, 2]), torch.tensor([True, False]))
    torch.testing.assert_close(term.credit.previous, torch.stack((expected[0], torch.tensor(0.0), torch.tensor(0.0))))
    term.reset([0])
    assert term.credit.previous[0].item() == 0.0


def test_the_term_keeps_its_ledger_and_diagnostics_out_of_continuation_snapshots():
    term, _, _ = _guidance(2, [213, 111], lambda ids: (torch.ones(len(ids), dtype=torch.bool), torch.zeros(len(ids)),
                                                       torch.full((len(ids),), 0.01)))
    per_env = [name for name, value in vars(term).items()
               if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == 2 and not name.startswith("_fixed")]
    assert per_env == []


def test_contact_guides_the_whole_episode_at_the_final_tolerance():
    from manipulation.tasks.kestrel.core.task_state.tracker import TaskStateTracker

    stub = SimpleNamespace(episode_goal_index=torch.zeros(3, dtype=torch.long),
                           cfg=SimpleNamespace(final_position_tolerance_m=0.01))
    active, value, tolerance = TaskStateTracker.reference_contact_scope(stub, torch.arange(3))
    assert active.all() and not value.any()
    torch.testing.assert_close(tolerance, torch.full((3,), 0.01))


def test_the_contract_records_the_table_the_geometry_and_the_scope_from_the_configuration():
    from isaaclab.managers import RewardTermCfg

    def env(term):
        return SimpleNamespace(cfg=SimpleNamespace(
            rewards=SimpleNamespace(reference_contact_auxiliary=term),
            events=SimpleNamespace(reset_scene=SimpleNamespace(params={"target_set_path": str(resolve(DEFAULT_TARGET_SET))}))))

    contract = rc.reference_contact_contract(env(RewardTermCfg(func=rc.ReferenceContactGuidance, weight=1.0,
                                                               params={"scope": "practice_through_final"})))
    payload = _payload()
    assert contract["table_digest"] == read_reference_table(resolve(DEFAULT_TARGET_SET))[1]
    assert (contract["geometry_sha256"], contract["target_set"]) == (payload["geometry_sha256"], payload["target_set"])
    assert contract["covered_targets"] == TARGETS
    assert (contract["scope"], contract["reference_weight"], contract["gamma"]) == ("practice_through_final", 2.0,
                                                                                    DISCOUNT)
    assert rc.reference_contact_contract(env(None)) is None
    with pytest.raises(ValueError, match="scope"):
        rc.reference_contact_contract(env(RewardTermCfg(func=rc.ReferenceContactGuidance, weight=1.0,
                                                        params={"scope": "everywhere"})))


def test_the_stage_trackers_name_their_scope():
    from manipulation.tasks.kestrel.core.task_state.tracker import TaskStateTracker

    assert TaskStateTracker.reference_contact_scope_name(None) == "episode"
    assert set(rc.SCOPES) == {"episode", "practice_through_final"}


def test_the_reward_manager_can_call_the_term_with_its_params():
    term, env, _ = _guidance(2, [213, 111], lambda ids: (torch.ones(len(ids), dtype=torch.bool), torch.zeros(len(ids)),
                                                         torch.full((len(ids),), 0.01)))
    # RewardManager.compute calls func(env, **params).
    assert term(env, **{"scope": "practice_through_final"}).shape == (2,)


# -- the direction-aware recall Q_new (Kestrel, N8; SPEC section 7 with the round-8 review) ----------------------
def test_q_new_matches_a_hand_computed_case():
    # Thumb: two rows (D 0.004, 0.02), loaded, c = 0.6. Index: one row (D 0.01), loaded, c = -0.2. Middle: one row
    # (D 0.03), unloaded (its NaN score is never read). l = 0.01.
    distance = torch.tensor([[0.004, 0.02, 0.01, 0.03]])
    fingers = torch.tensor([[0, 0, 1, 2]])
    valid = torch.ones(1, 4, dtype=torch.bool)
    loaded = torch.tensor([[True, True, False, False, False]])
    scores = torch.tensor([[0.6, -0.2, math.nan, 0.0, 0.0]])
    recall = rc.direction_reference_recall(distance, fingers, valid, loaded, scores, loaded.clone(),
                                           torch.tensor([0.01]))
    expected = ((0.5 + 0.25 * 1.6) / 1.4 + (0.5 + 0.25 * 0.8) / 2.0 + 0.5 / 4.0) / 3
    assert recall.item() == pytest.approx(expected) and math.isfinite(recall.item())


def test_q_new_is_the_plain_recall_for_aligned_faces_and_fully_agreeing_loaded_fingers():
    # Unequal row counts per finger, unloaded fingers, an unvalidated row and the coverage fallback (< 2 fingers).
    distance = torch.tensor([[0.02, 0.005, 0.01, 0.3, 0.1], [0.0, 0.0, 0.0, 0.0, 0.0], [0.004, 0.05, 0.02, 0.0, 0.0]])
    fingers = torch.tensor([[0, 0, 1, 2, 2], [0, 0, 1, -1, -1], [0, 1, 1, 1, 4]])
    valid = torch.tensor([[True, True, True, False, True], [True, True, False, False, False], [True] * 5])
    loaded = torch.tensor([[True, False, True, False, False], [True] * 5, [False, True, False, False, True]])
    length = torch.tensor([0.01, 0.01, 0.02])
    plain = rc.reference_recall(distance, fingers, valid, loaded, length)
    # c_f = 1 wherever loaded; unloaded scores are anything, also NaN.
    scores = torch.where(loaded, torch.ones(3, 5), torch.full((3, 5), math.nan))
    torch.testing.assert_close(rc.direction_reference_recall(distance, fingers, valid, loaded, scores, loaded, length),
                               plain)
    assert plain[1].item() == 0.0


def test_an_invalid_loaded_score_earns_no_direction_credit():
    distance = torch.tensor([[0.0, 0.0]])
    fingers, valid = torch.tensor([[0, 1]]), torch.ones(1, 2, dtype=torch.bool)
    loaded = torch.tensor([[True, True, False, False, False]])
    scores = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]])
    measured = rc.direction_reference_recall(distance, fingers, valid, loaded, scores, loaded, torch.tensor([0.01]))
    assert measured.item() == pytest.approx((1.0 + 0.75) / 2)
    # The index's score is not a valid measurement: its base 0.5, never the 0.75 of a zero score; a NaN likewise.
    invalid = torch.tensor([[True, False, False, False, False]])
    assert rc.direction_reference_recall(distance, fingers, valid, loaded, scores, invalid,
                                         torch.tensor([0.01])).item() == pytest.approx((1.0 + 0.5) / 2)
    nan = scores.clone()
    nan[0, 1] = math.nan
    assert rc.direction_reference_recall(distance, fingers, valid, loaded, nan, loaded,
                                         torch.tensor([0.01])).item() == pytest.approx((1.0 + 0.5) / 2)


def _point_normal_case(normal_sign):
    """213's first validated row placed on a vertex of its link's first accepted triangle, the row normal along
    ``normal_sign`` times that triangle's outward normal (object and bodies at identity)."""
    import copy

    table, names = _table()
    table = copy.deepcopy(table)
    distance = rc.ReferenceDistance(ANNOTATION_PATH)
    slot = TARGETS.index(213)
    k = int(torch.nonzero(table.valid[slot]).flatten()[0])
    body = int(table.bodies[slot, k])
    start, count = distance.ranges[body].tolist()
    table.normals[slot, k] = normal_sign * distance.triangle_normals[start]
    obj = torch.zeros(1, 7)
    obj[0, 6] = 1.0
    obj[0, :3] = distance.triangles[start, 0] - table.points[slot, k]
    return table, names, distance, slot, k, body, start, count, obj


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_the_point_normal_distance_minimises_point_and_normal_over_the_same_candidate(sign):
    table, names, distance, slot, k, body, start, count, obj = _point_normal_case(sign)
    length = torch.tensor([0.01])
    d = distance(table, torch.tensor([slot]), _identity_poses(1, len(names)), obj, length_m=length)[0, k].item()
    # Brute force over every candidate (a triangle of the row's body): its own point distance and its own normal term.
    local = (obj[0, :3] + table.points[slot, k])[None]
    point = rc.point_triangle_distances(local, distance.triangles[start:start + count])[0]
    term = 0.01 ** 2 * (1.0 + distance.triangle_normals[start:start + count] @ table.normals[slot, k]) / 2.0
    best = float((point.square() + term.clamp_min(0.0)).sqrt().min())
    assert d == pytest.approx(best, abs=1e-6)
    if sign < 0:
        assert d == pytest.approx(0.0, abs=1e-6)      # the touching face opposes the row normal: D = d = 0
    else:
        # Minimised apart, the point (distance 0) and some other face's normal would give less than the same-candidate D.
        apart = math.sqrt(0.01 ** 2 * max(0.0, float((1.0 + distance.triangle_normals[start:start + count]
                                                        @ table.normals[slot, k]).min()) / 2.0))
        assert d > apart + 1e-4


def test_the_warp_point_normal_kernel_matches_the_torch_path():
    import warp as wp

    from manipulation.tasks.kestrel.core.mdp.reference_contact_warp import contact_point_normal_distances

    table, names = _table()
    distance = rc.ReferenceDistance(ANNOTATION_PATH)
    rng = torch.Generator().manual_seed(7)
    n = 6
    slots = torch.tensor([TARGETS.index(t) for t in (111, 213, 214, 402, 112, 311)], dtype=torch.int32)
    poses = _identity_poses(n, len(names))
    poses[..., :3] = 0.02 * torch.randn(n, len(names), 3, generator=rng)
    quat = torch.randn(n, len(names), 4, generator=rng)
    poses[..., 3:] = quat / quat.norm(dim=-1, keepdim=True)
    obj = torch.zeros(n, 7)
    obj[:, :3] = 0.03 * torch.randn(n, 3, generator=rng)
    q = torch.randn(n, 4, generator=rng)
    obj[:, 3:] = q / q.norm(dim=-1, keepdim=True)
    length = torch.tensor([0.01, 0.02, 0.015, 0.01, 0.03, 0.012])
    expected = distance(table, slots, poses, obj, length_m=length)
    out = torch.empty_like(expected)
    wp.launch(contact_point_normal_distances, dim=out.shape, device="cpu",
              inputs=[wp.from_torch(slots, dtype=wp.int32), wp.from_torch(table.points.contiguous(), dtype=wp.vec3),
                      wp.from_torch(table.normals.contiguous(), dtype=wp.vec3),
                      wp.from_torch(table.bodies.to(torch.int32).contiguous(), dtype=wp.int32),
                      wp.from_torch(table.valid.to(torch.int32).contiguous(), dtype=wp.int32),
                      wp.from_torch(poses.contiguous(), dtype=wp.float32), wp.from_torch(obj, dtype=wp.float32),
                      wp.from_torch(distance.triangles.contiguous(), dtype=wp.vec3),
                      wp.from_torch(distance.triangle_normals.contiguous(), dtype=wp.vec3),
                      wp.from_torch(distance.ranges, dtype=wp.int32), wp.from_torch(length, dtype=wp.float32),
                      wp.from_torch(out, dtype=wp.float32)])
    finite = torch.isfinite(expected)
    assert torch.equal(finite, torch.isfinite(out)) and finite.any()
    torch.testing.assert_close(out[finite], expected[finite], atol=2e-6, rtol=1e-5)


def test_kestrel_uses_q_new_and_contact_the_plain_recall():
    def scope(ids):
        return torch.ones(len(ids), dtype=torch.bool), torch.zeros(len(ids)), torch.full((len(ids),), 0.01)

    plain, _, tracker = _guidance(2, [213, 111], scope)
    direction, _, other = _guidance(2, [213, 111], scope, name="practice_through_final")
    for t in (tracker, other):
        t.current_contact_signature[:, :3] = True
        t.current_direction_valid[:, :3] = True
    other.current_direction_score[:, :3] = -1.0           # every loaded finger pushes against its rows
    q_plain, q_new = plain.value(), direction.value()
    assert (q_new < q_plain).all()
    events = SimpleNamespace(reset_scene=SimpleNamespace(params={"target_set_path": str(resolve(DEFAULT_TARGET_SET))}))
    contract = rc.reference_contact_contract(SimpleNamespace(cfg=SimpleNamespace(rewards=SimpleNamespace(
        reference_contact_auxiliary=SimpleNamespace(func=rc.ReferenceContactGuidance, weight=1.0,
                                                    params={"scope": "practice_through_final"})), events=events)))
    assert contract["kernel"] == rc.DIRECTION_KERNEL and "direction_score" in contract
    contact = rc.reference_contact_contract(SimpleNamespace(cfg=SimpleNamespace(rewards=SimpleNamespace(
        reference_contact_auxiliary=SimpleNamespace(func=rc.ReferenceContactGuidance, weight=1.0,
                                                    params={"scope": "episode"})), events=events)))
    assert "direction_score" not in contact and contact["kernel"].startswith("mean_reference_fingers")

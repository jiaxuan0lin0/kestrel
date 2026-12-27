"""The ladder target sampler's reset contract (core/mdp/reset.py LadderTargetSampling; plan B, A8 / A12; plan C: the
stage's layout rows): native endings (hover and near) queued at the resets, applied at the update boundary; resets
draw within their object without a host read."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.core.mdp import reset as reset_module
from manipulation.tasks.kestrel.core.mdp.reset import LadderTargetSampling, ResetScene
from manipulation.tasks.kestrel.core.targets.target_sampling import LadderTargetSampler
from manipulation.tasks.kestrel.core.mdp.settled_wrap import SettledWrapReset
from tests.kestrel.task.pool_fakes import LAYOUTS
from tests.kestrel.core.test_dataset_objects import _dataset_env

ROWS = LAYOUTS["T"].labels()
K = len(ROWS)


class _LadderReset(LadderTargetSampling, SettledWrapReset):
    """A settled-wrap reset with the ladder sampler (Kestrel's reset takes the mixin the same way; its rows are its
    task state configuration's layout, here layout T's)."""

    def _ladder_row_labels(self, env):
        return ROWS

    def _near_capable_slots(self):
        # Every slot near-capable: every grasp has a near item (test_unified_start_pool.py: other near items).
        return torch.ones(len(self._selected_target_ids), dtype=torch.bool)


def _ladder_term(monkeypatch, tmp_path, object_index):
    env, cfg, _, tracker = _dataset_env(monkeypatch, tmp_path, object_index)
    env.extras = {"log": {}}
    env.common_step_counter = 0
    n = len(object_index)
    tracker.ladder = SimpleNamespace(ended_target=torch.zeros(n, dtype=torch.long),
                                     ended_h=torch.zeros(n, dtype=torch.long),
                                     ended_source=torch.zeros(n, dtype=torch.long))
    params = dict(cfg.events.reset_scene.params)
    return env, _LadderReset(SimpleNamespace(params=params), env), params, tracker


def _end(env, term, tracker, *, step, slots, done, length, ready, source, bands):
    env.common_step_counter = step
    env.reset_buf = torch.tensor(done)
    env.episode_length_buf = torch.tensor(length)
    term._episode_target_slot[:] = torch.tensor(slots)
    term._target_outcome_ready[:] = torch.tensor(ready)
    tracker.ladder.ended_source[:] = torch.tensor(source)
    tracker.ladder.ended_h[:] = torch.tensor(bands)
    tracker.ladder.ended_target[:] = term._target_ids[term._episode_target_slot.clamp_min(0)]
    # The start monitor (monitoring only) reads the success termination: the strict row.
    final = tracker.ladder.ended_h == K
    # No solver fault termination here (solver_health.fault_mask: all False without it).
    env.termination_manager = SimpleNamespace(get_term=lambda name: final, active_terms=(),
                                              dones=torch.zeros(len(done), dtype=torch.bool))


def test_the_reset_queues_the_native_endings_and_the_update_boundary_applies_them(monkeypatch, tmp_path):
    # Objects 0 / 1 per environment; slots 0, 1 are object 0's targets (111, 112), slots 2, 3 object 1's (211, 212).
    env, term, _, tracker = _ladder_term(monkeypatch, tmp_path, [0, 1] * 4)
    assert isinstance(term._target_sampler, LadderTargetSampler) and term._target_ids.tolist() == [111, 112, 211, 212]
    assert term._target_sampler.row_labels == ROWS
    cold = term._target_sampler.probability.clone()
    _end(env, term, tracker, step=7, slots=[0, 2, 1, 3, 0, 2, 1, -1],
         done=[True, True, True, True, True, True, False, True], length=[9, 9, 9, 9, 0, 9, 9, 9],
         ready=[True, True, True, False, False, True, True, True], source=[0, 0, 1, 0, 0, 2, 0, 0],
         bands=[3, 12, 5, 7, 9, 2, 4, 6])
    term._record_target_outcomes(env, torch.arange(8))
    # Counted: completed (done, length > 0), ready, a target, a native start (hover or near, not a pool restore):
    # environments 0, 1 and 2 (near).
    assert term._target_sampler.outcomes.tolist() == [0, 0, 0, 0]
    assert torch.equal(term._target_sampler.probability, cold)
    assert term._target_outcome_ready.tolist() == [True, True, True, True, False, True, True, True]
    _end(env, term, tracker, step=9, slots=[1, 2, 1, 3, 0, 3, 1, 0],
         done=[True] * 8, length=[5] * 8, ready=[True] * 8, source=[0] * 8, bands=[12, 1, 0, 6, 4, 11, 8, 2])
    term._record_target_outcomes(env, torch.tensor([6, 3]))
    expected = torch.tensor([[7, 0, 0, 0, 3, 0], [7, 0, 1, 2, 12, 0], [7, 0, 2, 1, 5, 1], [9, 0, 6, 1, 8, 0],
                             [9, 0, 3, 3, 6, 0]])
    packet = term.target_outcome_packet()
    # The counted endings in queue order; an uncounted one keeps its row with target slot -1 (no host selection).
    assert torch.equal(packet[packet[:, 3] >= 0], expected) and len(packet) == 10
    assert bool((packet[:, 3] >= -1).all()) and term.target_outcome_packet().shape == (0, 6)
    reference = LadderTargetSampler((111, 112, 211, 212), term._target_slot_object, 2, "cpu",
                                    near_share=0.5, row_labels=ROWS,
                                    grasp_of_target=(111, 112, 211, 212))
    reference.set_near_items(torch.ones(4, dtype=torch.bool))
    reference.apply(expected)
    term._target_outcome_queue.append(torch.cat((expected, torch.ones(5, 1, dtype=torch.long)), 1))
    term.synchronize_target_outcomes()
    assert torch.equal(term._target_sampler.row_reach, reference.row_reach)
    assert torch.equal(term._target_sampler.probability, reference.probability)
    # A snapshot naming another target than the ending episode's is refused.
    tracker.ladder.ended_target[0] = 999
    with pytest.raises(RuntimeError, match="another target"):
        term._record_target_outcomes(env, torch.tensor([0]))
    # A load drops the queued endings with the in-flight episodes.
    tracker.ladder.ended_target[0] = term._target_ids[term._episode_target_slot[0]]
    term._record_target_outcomes(env, torch.tensor([5]))
    term.load_state_dict(term.state_dict())
    assert term.target_outcome_packet().shape == (0, 6)


def test_resets_draw_within_their_object_by_the_published_probabilities(monkeypatch, tmp_path):
    env, term, params, tracker = _ladder_term(monkeypatch, tmp_path, [0, 1] * 4096)
    sampler = term._target_sampler
    # Rule Q (user 12-18): target 112 (slot 1) solved (s = 1), the others at s = 0 (211's lower rows reached, no
    # progress term): x = (1, 0, 1, 1), mu = 0.75, scale 0.75 / 0.45 - the solved target at the 0.55 floor, the others
    # at 1.15 times the uniform 1 / 4. This settled-wrap reset draws within the environment's object by them.
    sampler.row_reach[1] = 1.0
    sampler.row_reach[2, :6] = 1.0
    sampler.outcomes[1:3] = 20
    sampler._publish()
    probability = sampler.probability
    torch.testing.assert_close(probability, torch.tensor([1.15, 0.55, 1.15, 1.15], dtype=torch.float64) / 4, rtol=0,
                               atol=1e-15)
    torch.manual_seed(3)
    term(env, None, **params)
    objects = torch.tensor([0, 1] * 4096)
    goal = tracker.episode_goal_index
    assert set(goal[objects == 0].tolist()) <= {111, 112} and set(goal[objects == 1].tolist()) <= {211, 212}
    assert (goal[objects == 0] == 112).double().mean().item() == pytest.approx(0.55 / 1.7, abs=0.02)
    assert (goal[objects == 1] == 211).double().mean().item() == pytest.approx(0.5, abs=0.02)
    # Without statistics (playback) the draw is rule Q at equal reaches: every grasp of the sampler alike, then its
    # rows (here four grasps of one row each).
    term._update_statistics = False
    torch.testing.assert_close(term._target_sampling_probabilities(), torch.full((4,), 0.25, dtype=torch.float64))


@contextmanager
def _no_host_reads(monkeypatch):
    """Every tensor-to-host read a CUDA run would synchronize on raises (on CUDA: torch's sync debug mode)."""
    def refuse(*args, **kwargs):
        raise AssertionError("host read")

    with monkeypatch.context() as patch:
        for name in ("item", "tolist", "cpu", "numpy", "nonzero", "__bool__", "__int__", "__float__", "__index__"):
            patch.setattr(torch.Tensor, name, refuse)
        getitem = torch.Tensor.__getitem__

        def selection_free(self, index):
            if any(isinstance(part, torch.Tensor) and part.dtype == torch.bool
                   for part in (index if isinstance(index, tuple) else (index,))):
                raise AssertionError("boolean-mask selection")
            return getitem(self, index)

        patch.setattr(torch.Tensor, "__getitem__", selection_free)
        # require() checks on the device on CUDA (torch._assert_async); on CPU it reads the condition.
        patch.setattr(reset_module, "require", lambda condition, error, message: torch._assert_async(condition.all()))
        yield


def test_the_ladder_reset_path_reads_nothing_on_the_host(monkeypatch, tmp_path):
    env, term, _, tracker = _ladder_term(monkeypatch, tmp_path, [0, 1] * 4)
    _end(env, term, tracker, step=3, slots=[0, 2, 1, 3, 0, 2, 1, 3], done=[True] * 8, length=[4] * 8,
         ready=[True] * 8, source=[0, 1, 0, 2, 0, 0, 1, 0], bands=[1, 2, 3, 4, 5, 6, 7, 8])
    ids = torch.tensor([1, 4, 6, 7])
    with _no_host_reads(monkeypatch):
        # The guard catches a host selection: the success sampler's path selects the counted rows.
        with pytest.raises(AssertionError, match="host read"):
            ResetScene._observe_target_outcomes(term, env, ids, term._episode_target_slot[ids],
                                                torch.ones(4, dtype=torch.bool))
        term._record_target_outcomes(env, ids)
        probabilities = term._target_sampling_probabilities()
    # The existing categorical draw (torch.multinomial; its one-sample path checks the rows on the host) reads them.
    slots = term._sample_target_slots(len(ids), ids)
    assert torch.equal(term._target_slot_object[slots], term._object_catalog.env_object_index[ids])
    assert probabilities is term._target_sampler.probability
    packet = term.target_outcome_packet()
    assert packet[:, 2].tolist() == [1, 4, 6, 7] and packet[packet[:, 3] >= 0][:, 2].tolist() == [1, 4, 6, 7]


def test_the_update_boundary_reads_nothing_on_the_host(monkeypatch, tmp_path):
    """The boundary's own-sampler update (synchronize_target_outcomes: the packet, the ordered update, the publication)
    without a host read - the rank-local boundary's only host read is its fail-together reduction
    (task/course/rank_local.py) - and with the counted endings' table."""
    from manipulation.tasks.kestrel.core.targets import target_sampling as sampling_module

    env, term, _, tracker = _ladder_term(monkeypatch, tmp_path, [0, 1] * 4)
    _end(env, term, tracker, step=3, slots=[0, 2, 1, 3, 0, 2, 1, 3], done=[True] * 8, length=[4] * 8,
         ready=[True] * 8, source=[0, 1, 0, 2, 0, 0, 1, 0], bands=[1, 2, 3, 4, 5, 6, 7, 8])
    term._record_target_outcomes(env, torch.arange(8))
    packet = term._target_outcome_queue[0].clone()
    reference = LadderTargetSampler((111, 112, 211, 212), term._target_slot_object, 2, "cpu",
                                    near_share=0.5, row_labels=ROWS,
                                    grasp_of_target=(111, 112, 211, 212))
    reference.apply(packet[packet[:, -1] == 1][:, :-1])
    with _no_host_reads(monkeypatch):
        monkeypatch.setattr(sampling_module, "require",
                            lambda condition, error, message: torch._assert_async(condition.all()))
        term.synchronize_target_outcomes()
    for name in ("row_reach", "outcomes", "probability"):
        assert torch.equal(getattr(term._target_sampler, name), getattr(reference, name)), name
    assert int(term._target_sampler.applied_events) == int(reference.applied_events) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_the_ladder_reset_path_does_not_synchronize_on_cuda(monkeypatch):
    """The mixin's reset-time code on CUDA tensors under torch's synchronization debug mode (an error on any
    synchronizing call): the counted endings, the outcome rows, the published probabilities and rule 甲's start draw
    (ResetScene._draw_grasp_rows and _near_rows, their tables' first build included). The existing draw
    (torch.multinomial) runs outside: its one-sample path reads its validity checks on the host."""
    device = torch.device("cuda")
    n = 64
    term = object.__new__(_LadderReset)
    objects = (torch.arange(n, device=device) % 2)
    term._target_slot_object = torch.tensor([0, 0, 1, 1], device=device)
    term._object_slot_mask = torch.stack([term._target_slot_object == k for k in range(2)])
    term._object_catalog = SimpleNamespace(env_object_index=objects, count=2)
    term._target_ids = torch.tensor([111, 112, 211, 212], device=device)
    term._selected_target_ids = (111, 112, 211, 212)
    term._target_sampler = LadderTargetSampler(term._selected_target_ids, term._target_slot_object, 2, device,
                                               near_share=0.5, row_labels=ROWS,
                                               grasp_of_target=term._selected_target_ids)
    term._update_statistics = True
    term._target_outcome_queue, term._outcome_rank, term._device = [], 0, device
    term._episode_target_slot = (objects * 2 + torch.arange(n, device=device) // 2 % 2)
    term._target_outcome_ready = torch.ones(n, dtype=torch.bool, device=device)
    ladder = SimpleNamespace(ended_target=term._target_ids[term._episode_target_slot],
                             ended_h=torch.arange(n, device=device) % (K + 1),
                             ended_source=torch.arange(n, device=device) % 3)
    monkeypatch.setattr(reset_module, "get_task_state", lambda env: SimpleNamespace(ladder=ladder))
    env = SimpleNamespace(reset_buf=torch.ones(n, dtype=torch.bool, device=device),
                          episode_length_buf=torch.full((n,), 5, device=device), common_step_counter=11,
                          termination_manager=SimpleNamespace(active_terms=(), dones=torch.zeros(n, dtype=torch.bool,
                                                                                                   device=device)))
    term._env = env
    ids = torch.arange(0, n, 3, device=device)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        counted = term._sampler_counts(ids)
        term._observe_target_outcomes(env, ids, term._episode_target_slot[ids], counted)
        probabilities = term._target_sampling_probabilities()
        # Rule 甲's start draw in two physics bins: the tables' first build and a draw.
        near_weight = torch.stack((term._target_slot_object == 0, term._target_slot_object == 1)).double()
        hover, coin = term._draw_grasp_rows(len(ids), 0.5)
        drawn = term._near_rows(hover, coin, near_weight, ids % 2)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    slots = term._sample_target_slots(len(ids), ids)
    assert torch.equal(term._target_slot_object[slots], objects[ids]) and probabilities.is_cuda
    assert torch.equal(term._target_slot_object[drawn], term._target_slot_object[hover]) and coin.is_cuda
    assert term.target_outcome_packet()[:, 2].tolist() == [i for i in ids.tolist() if i % 3 == 0]


def test_rule_jia_draws_the_row_by_the_probabilities_then_a_fair_coin_per_target(monkeypatch, tmp_path):
    """Start-type rule 甲 (user 11-27) on the ladder sampler's probabilities (a grasp per row here): per reset the row
    among all of the rank's rows by their share of them (user 12-18: the environment then takes the row's object), then a
    coin with WRAP_START_SHARE independent of it - the near-capable target's own resets are near at the wrap share
    whatever its probability; (i) an object without a near-capable row draws its rows by the same table and starts
    hover (its coin ignored); (ii) the row marginal is the same after a near and after a hover coin. Inside PPO's
    inference mode, without a host read; the row table is rebuilt only when the sampler publishes new probabilities,
    the near table never."""
    from manipulation.tasks.kestrel.core.mdp.settled_wrap import WRAP_START_SHARE

    n = 40000
    env, term, _, _ = _ladder_term(monkeypatch, tmp_path, [0, 1] * (n // 2))
    sampler = term._target_sampler
    # Non-uniform probabilities: 111 reached every row, 112 none, 211 half of them.
    sampler.apply(torch.tensor([[1, 0, 0, 0, K, 0], [1, 0, 1, 1, 0, 0], [1, 0, 2, 2, K // 2, 0], [1, 0, 3, 3, 1, 0]]))
    probability = sampler.probability.clone()
    assert probability[0] != probability[1]
    # Object 0 (slots 0, 1): only slot 0 is near-capable; object 1 (slots 2, 3): none (one physics bin).
    capable = torch.tensor([[True, False, False, False]])
    torch.manual_seed(11)
    ids = torch.arange(n)
    with torch.inference_mode():
        hover, coin = term._draw_grasp_rows(n, WRAP_START_SHARE)
        slots = term._near_rows(hover, coin, capable, torch.zeros(n, dtype=torch.long))
        tables = term._start_tables(capable)
        assert all(a is b for a, b in zip(term._start_tables(capable), tables))
    assert coin.double().mean().item() == pytest.approx(WRAP_START_SHARE, abs=0.01)
    # Every row by its share of the rank's probabilities after either coin (whatever the environment held before); the
    # near-capable row's resets near at the wrap share.
    share = probability / probability.sum()
    for given in (coin, ~coin):
        for row in range(4):
            assert (slots[given] == row).double().mean().item() == pytest.approx(share[row].item(), abs=0.015)
    assert coin[slots == 0].double().mean().item() == pytest.approx(WRAP_START_SHARE, abs=0.015)
    # (i) Object 1 has no near-capable row: none of its resets starts near (the arm reset's near = coin & near-capable
    # row).
    second = slots >= 2
    assert not bool((coin & second & capable[0][slots]).any())
    # New published probabilities rebuild the row table and keep the near tables.
    sampler.apply(torch.tensor([[2, 0, 0, 1, K, 0]]))
    rebuilt = term._start_tables(capable)
    assert rebuilt[0] is not tables[0] and rebuilt[1] is tables[1] and rebuilt[2] is tables[2]


def test_rule_jia_takes_the_near_rows_of_the_environments_physics_bin(monkeypatch, tmp_path):
    """Start choice v8: the near table per physics bin - a reset in bin b starts near only on a row near-capable in b
    (slot 0 in bin 0, slot 1 in bin 1, both in bin 2), its row marginal unchanged, the coin at the wrap share."""
    from manipulation.tasks.kestrel.core.mdp.settled_wrap import WRAP_START_SHARE

    n = 60000
    env, term, _, _ = _ladder_term(monkeypatch, tmp_path, [0] * n)
    capable = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]], dtype=torch.float64)
    bins = torch.arange(n) % 3
    torch.manual_seed(5)
    with torch.inference_mode():
        hover, coin = term._draw_grasp_rows(n, WRAP_START_SHARE)
        slots = term._near_rows(hover, coin, capable, bins)
    near = coin & (capable[bins, slots] > 0)
    # Object 1's rows (slots 2, 3) have no near-capable row in any bin.
    assert not bool((near & (slots >= 2)).any())
    for b, rows in ((0, {0}), (1, {1}), (2, {0, 1})):
        mine = bins == b
        assert set(slots[mine & near].tolist()) == rows
        # A grasp per row: the near coin on a row near-capable in the bin, the row marginal the sampler's.
        for row in rows:
            assert near[mine & (slots == row)].double().mean().item() == pytest.approx(WRAP_START_SHARE, abs=0.02)
    assert (slots[bins == 0] == 0).double().mean().item() == pytest.approx(
        (slots[bins == 1] == 0).double().mean().item(), abs=0.02)


def _sapg(n, device="cpu"):
    from manipulation.tasks.kestrel.core.rl.sapg import BlockLayout, SapgConfig

    layout = BlockLayout(n, SapgConfig(), device)
    recorded = []
    sapg = SimpleNamespace(layout=layout, record_outcomes=lambda ids, success, terms, mask=None: recorded.append(
        (ids.clone(), success.clone(), mask.clone())))
    return sapg, recorded


def test_the_reset_outcomes_count_every_lane_without_host_reads(monkeypatch, tmp_path):
    """The reset hands the resetting environments' ending episodes to the block monitor (its valid rows as a mask) and
    to the target sampler without a host read (Codex r11). Every environment is a training lane (2026-12-18: no
    reserved smoothness lanes): the counted rows come from every block, the last lanes included."""
    n = 16
    env, term, _, tracker = _ladder_term(monkeypatch, tmp_path, [0, 1] * (n // 2))
    sapg, recorded = _sapg(n)
    env.sapg = sapg
    generator = torch.Generator().manual_seed(4)
    done = torch.rand(n, generator=generator) < 0.8
    ready = torch.rand(n, generator=generator) < 0.8
    done[-2:] = True
    ready[-2:] = True
    _end(env, term, tracker, step=5, slots=[k % 4 for k in range(n)], done=done.tolist(), length=[3] * n,
         ready=ready.tolist(), source=[0] * n, bands=torch.randint(0, K + 1, (n,), generator=generator).tolist())
    final = env.termination_manager.get_term("success")
    env.termination_manager = SimpleNamespace(get_term=lambda name: final, active_terms=("success",),
                                              dones=torch.zeros(n, dtype=torch.bool))
    with _no_host_reads(monkeypatch):
        term._record_outcomes(env, torch.arange(n))
    packet = torch.cat(term._target_outcome_queue)
    counted = packet[packet[:, -1] == 1][:, :-1]
    expected = torch.arange(n)[done & ready].tolist()
    assert counted[:, 2].tolist() == expected and len(expected) < n
    block_ids, _, mask = recorded[0]
    assert block_ids[mask].tolist() == expected
    blocks = set(sapg.layout.train_block[counted[:, 2]].tolist())
    assert len(blocks) > 1 and sapg.layout.config.leader in blocks and {n - 2, n - 1} <= set(expected)


def test_a_changed_list_of_call_parameters_is_validated_again(monkeypatch, tmp_path):
    """Codex r11 (P3): the reset's validation cache kept a reference to a mutable list - changing its first target from
    111 to 999 in place was accepted. A list is compared as a snapshot of its items; the configuration's tuples keep
    the identity fast path."""
    env, term, params, _ = _ladder_term(monkeypatch, tmp_path, [0, 1] * 4)
    calls = []
    monkeypatch.setattr(term, "_apply_reset", lambda *args: calls.append(args))
    targets = list(params["selected_target_ids"])
    call = {**params, "selected_target_ids": targets}
    term(env, None, **call)
    term(env, None, **call)
    targets[0] = 999
    with pytest.raises(ValueError):
        term(env, None, **call)
    assert len(calls) == 2


def test_a_changed_listconfig_or_item_type_of_call_parameters_is_validated_again(monkeypatch, tmp_path):
    """Codex r13 (P3): an OmegaConf ListConfig of targets changed in place (111 -> 999) passed the second call (it was
    kept by reference), and a list changed from 111 to 111.0 passed through tuple equality (normalize_labels refuses a
    float label). Every parameter but an immutable one (validated as such: the identity fast path) is compared as a
    typed snapshot of its items."""
    from omegaconf import OmegaConf

    env, term, params, _ = _ladder_term(monkeypatch, tmp_path, [0, 1] * 4)
    calls = []
    monkeypatch.setattr(term, "_apply_reset", lambda *args: calls.append(args))
    targets = OmegaConf.create(list(params["selected_target_ids"]))
    call = {**params, "selected_target_ids": targets}
    term(env, None, **call)
    term(env, None, **call)
    targets[0] = 999
    with pytest.raises(ValueError):
        term(env, None, **call)
    plain = list(params["selected_target_ids"])
    call["selected_target_ids"] = plain
    term(env, None, **call)
    plain[0] = float(plain[0])
    with pytest.raises(ValueError):
        term(env, None, **call)
    # The configuration's tuple: validated once, then the same object, without a snapshot of its items.
    from manipulation.tasks.kestrel.core.mdp import settled_wrap

    validated, snapshots = [], []
    monkeypatch.setattr(term, "_validate_call", lambda *args: validated.append(args))
    snapshot = settled_wrap._typed_snapshot
    monkeypatch.setattr(settled_wrap, "_typed_snapshot", lambda value: snapshots.append(value) or snapshot(value))
    term.__dict__.pop("_validated_call_parameters")
    call["selected_target_ids"] = tuple(params["selected_target_ids"])
    for _ in range(3):
        term(env, None, **call)
    assert len(calls) == 6 and len(validated) == 1 and call["selected_target_ids"] not in snapshots

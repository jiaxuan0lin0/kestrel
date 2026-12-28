"""The balanced failure tail with the in-episode ladder (core/mdp/balanced_failure.py; plan B A7 / A14 (3), K-generic and
paid-based since plan C, PLAN_C_v2.md 4.5): g's share counts the native-hover cohort's episodes that PAID a row and did
not fail (a row-0 confirmation followed by a failure, or no contact at all, adds to the starts only); c_hat keeps the
pure time-outs; the ladder diagnostics share the cohorts and read the start block's top g and the highest PAID row."""

from types import SimpleNamespace

import pytest
import torch
from isaaclab.managers import RewardTermCfg

from manipulation.tasks.kestrel.core.constants import DISCOUNT
from manipulation.tasks.kestrel.core.mdp import balanced_failure as bf
from manipulation.tasks.kestrel.core.mdp.absorbing_failure import discounted_tail_table
from tests.kestrel.task.pool_fakes import LAYOUTS
from tests.kestrel.core.test_balanced_failure import _Terms

N, H, U, DT = 8, 200, 4, 0.05
LONG = dict(dtype=torch.long)
LAYOUT = LAYOUTS["T"]
K, LABELS = LAYOUT.K, LAYOUT.labels()


def _rows(*rows):
    """The int64 paid mask of the 1-based rows ``rows``."""
    return sum(1 << (k - 1) for k in rows)


def _ladder_env(monkeypatch, layout=LAYOUT, blocks=None, **params):
    ladder = SimpleNamespace(layout=layout, K=layout.K,
                             **{name: torch.zeros(N, **LONG) for name in
                                ("ended_target", "ended_h", "ended_h0", "ended_paid", "ended_paid_mask",
                                 "ended_source", "ended_given")},
                             switch_due=torch.zeros(N, dtype=torch.bool),
                             ended_final=torch.zeros(N, dtype=torch.bool), ended_failed=torch.zeros(N, dtype=torch.bool),
                             ended_timeout=torch.zeros(N, dtype=torch.bool))
    tracker = SimpleNamespace(ladder=ladder)
    monkeypatch.setattr(bf, "get_task_state", lambda env: tracker)
    terms = _Terms(N)
    rewards = SimpleNamespace(active_terms=["fight_cost", "pose_potential", bf.TERM_NAME], _step_reward=torch.zeros(N, 3))
    env = SimpleNamespace(num_envs=N, device="cpu", cfg=SimpleNamespace(is_finite_horizon=True), max_episode_length=H,
                          step_dt=DT, termination_manager=terms, reward_manager=rewards, action_manager=object(),
                          episode_length_buf=torch.ones(N, dtype=torch.long), extras={"log": {}})
    if blocks is not None:
        env.policy_block_ids = torch.tensor(blocks)
        env.cfg.observations = SimpleNamespace(policy_block=SimpleNamespace(block=SimpleNamespace(
            params={"blocks": max(blocks) + 1})))
    cfg = RewardTermCfg(func=bf.BalancedFailureTail, weight=1.0,
                        params={"update_steps": U, "delta": bf.early_failure_rate(DISCOUNT, DT), **params})
    term = bf.BalancedFailureTail(cfg, env)
    columns = bf.cohort.TailColumns(layout.K)
    assert term._ladder is ladder and term.counters.cohorts.shape[2] == columns.count
    assert columns.count == 6 + 2 * (layout.K + 1) + 2 * layout.K + len(bf.cohort.FAILURE_TIME_EDGES_S) + 1
    term.reset(None)
    return env, term, ladder, cfg


def _step(env, term, ladder=None, cost_rate=0.0, **flags):
    env.reward_manager._step_reward[:, 0] = -cost_rate
    terms = env.termination_manager
    for name in terms.values:
        terms.values[name] = torch.tensor(flags.get(name, [False] * N))
    terms.dones = torch.zeros(N, dtype=torch.bool)
    for value in terms.values.values():
        terms.dones |= value
    reward = term(env, update_steps=U) * env.step_dt
    done = terms.dones
    if bool(done.any()):
        term.reset(done.nonzero().flatten())
        env.episode_length_buf[done] = 0
        if ladder is not None:
            # The next episodes start at row 0 with nothing confirmed or paid.
            for name in ("ended_h", "ended_h0", "ended_paid", "ended_paid_mask"):
                getattr(ladder, name)[done] = 0
    env.episode_length_buf += 1
    return reward


def _set(ladder, **values):
    for name, value in values.items():
        getattr(ladder, name)[:] = torch.tensor(value)


def test_g_counts_paid_unfailed_native_hover_episodes_and_the_diagnostics_share_the_cohort(monkeypatch):
    # Every lane latches kappa at the reset; every episode starts in update 0.
    env, term, ladder, cfg = _ladder_env(monkeypatch, initial_g=1.0, initial_cost_rate=1.5)
    kappa = 1.0 * (1.5 - term.delta)
    # Lanes 0-3, 6, 7 native hover starts; 4 a near start, 5 a pool restore.
    source = [0, 0, 0, 0, 1, 2, 0, 0]
    # Step at elapsed 5: lanes 0 and 7 have paid their first rows (not ending yet).
    env.episode_length_buf[:] = 5
    _set(ladder, ended_source=source, ended_paid=[1, 0, 0, 0, 0, 0, 0, 1],
         ended_paid_mask=[_rows(1), 0, 0, 0, 0, 0, 0, _rows(1)])
    _step(env, term, ladder)
    assert term.episodes.first_paid.tolist() == [5, -1, -1, -1, -1, -1, -1, 5]
    # Every lane ends at elapsed 35 (30 steps = 1.5 s after lanes 0 and 7 first paid):
    # 0 paid rows 1-3 and fails; 1 never touched and times out; 2 (started at row 5: rows 1-5 passed unpaid) paid
    # rows 6-10 and times out; 3 paid every row (the final success); 4 / 5 (near, pool) pay and time out; 6
    # confirmed row 0 only (paid at this step) and fails; 7 (started at row 3) paid row 4 and fails.
    env.episode_length_buf[:] = 35
    masks = [_rows(1, 2, 3), 0, _rows(6, 7, 8, 9, 10), (1 << K) - 1, _rows(1, 2), _rows(8), _rows(1), _rows(4)]
    _set(ladder, ended_h=[3, 0, 10, K, 2, 8, 1, 4], ended_h0=[0, 0, 5, 0, 0, 7, 0, 3],
         ended_paid_mask=masks, ended_paid=[bin(mask).count("1") for mask in masks],
         ended_final=[False, False, False, True] + [False] * 4,
         ended_failed=[True, False, False, False, False, False, True, True])
    failed = [True, False, False, False, False, False, True, True]
    reward = _step(env, term, ladder, cost_rate=0.4, hand_object_overload=failed,
                   success=[False, False, False, True, False, False, False, False],
                   time_out=[False, True, True, False, True, True, False, False])
    # The tail is the latched kappa's, to the environment's horizon.
    tail = discounted_tail_table(H, DT, DISCOUNT, 1.0)[H - 35].item()
    for lane in (0, 6, 7):
        assert reward[lane].item() == pytest.approx(kappa * tail, rel=1e-6)
    # c_hat's samples: the pure time-outs of every start kind (lanes 1, 2, 4, 5).
    assert term.counters.waits[:, 1].sum().item() == 4.0
    c, columns = bf.cohort, term._ladder_counts.columns
    row = term.counters.cohorts[0, 0]
    counts = {name: row[getattr(c, name)].item() for name in
              ("NUMERATOR", "STARTS", "EARNED", "FINAL_HOLD", "FINAL", "EARNED_FAILED")}
    # The numerator: lanes 2 and 3 (lane 6 paid row 0 and failed, lane 1 never paid).
    assert counts == {"NUMERATOR": 2.0, "STARTS": 6.0, "EARNED": 5.0, "FINAL_HOLD": 1.0, "FINAL": 1.0,
                      "EARNED_FAILED": 3.0}
    by_start = row[columns.earned_by_start:columns.earned_by_start + K + 1]
    assert by_start.nonzero().flatten().tolist() == [0, 3, 5] and by_start[[0, 3, 5]].tolist() == [3.0, 1.0, 1.0]
    failed_start = row[columns.failed_by_start:columns.failed_by_start + K + 1]
    assert failed_start.nonzero().flatten().tolist() == [0, 3] and failed_start[[0, 3]].tolist() == [2.0, 1.0]
    earned_row = row[columns.earned_by_row:columns.earned_by_row + K].nonzero().flatten().tolist()
    failed_row = row[columns.failed_by_row:columns.failed_by_row + K].nonzero().flatten().tolist()
    assert earned_row == [0, 2, 3, 9, K - 1] and failed_row == [0, 2, 3]  # highest paid rows 1, 3, 4, 10, K / 1, 3, 4
    # Lanes 0 / 7: 1.5 s from the first paid row (the 1-2 s bin; edges 0.25, 0.5, 1, 2, 4, 8 s); lane 6 paid and
    # failed on the same step (0 s).
    assert row[columns.failed_by_time:columns.failed_by_time + 7].tolist() == [1, 0, 0, 2, 0, 0, 0]
    # The cohort completes cohort_delay updates after it started; then S = 2 / 6 (the final success alone: 1 / 6).
    while term.schedule.update < term.cohort_delay:
        _step(env, term, ladder)
    assert term.schedule.success_share.item() == pytest.approx(2 / 6, rel=1e-12)
    assert term.schedule.g.item() == pytest.approx(1.0)  # already 1 (monotone ramp)
    assert term.schedule.failure_tail.item() == pytest.approx(kappa * -tail, rel=1e-6)
    assert term.schedule.failure_kappa.item() == pytest.approx(kappa, rel=1e-6)
    log = env.extras["log"]
    term.reset(torch.tensor([0]))
    prefix = "Metrics/balanced_failure/"
    expected = {"success_share": 2 / 6, "share_earned": 5 / 6, "share_final_hold": 1 / 6, "share_final": 1 / 6,
                "failed_given_earned": 3 / 5, "failed_given_earned_start_h0_none": 2 / 3,
                f"failed_given_earned_start_h0_{LABELS[2]}": 1.0,
                f"failed_given_earned_start_h0_{LABELS[4]}": 0.0,
                f"failed_given_earned_highest_paid_row_{LABELS[0]}": 1.0,
                f"failed_given_earned_highest_paid_row_{LABELS[2]}": 1.0,
                f"failed_given_earned_highest_paid_row_{LABELS[9]}": 0.0,
                "earned_failure_time_1_2s": 2 / 3, "earned_failure_time_0_0.25s": 1 / 3}
    for name, value in expected.items():
        assert log[prefix + name] == pytest.approx(value, rel=1e-12), name
    assert prefix + f"failed_given_earned_highest_paid_row_{LABELS[4]}" not in log  # no paid episode ended there
    assert not any("band" in key for key in log)
    assert log[prefix + "failure_kappa"] == pytest.approx(kappa, rel=1e-6)
    contract = bf.balanced_failure_contract(SimpleNamespace(cfg=SimpleNamespace(rewards=SimpleNamespace(
        balanced_failure_tail=cfg)), action_manager=object()))
    assert "paid-row" in contract["g"]["statistic"] and "native-hover" in contract["g"]["statistic"]


def test_the_highest_paid_row_reads_the_paid_mask_and_the_start_split_reads_h0(monkeypatch):
    """A native episode that started at row k 9 (rows 1 .. 9 passed unpaid at the reset), paid row 10 and failed: its
    highest PAID row is row 10 (the paid mask), its start row h0 = 9."""
    env, term, ladder, _ = _ladder_env(monkeypatch, LAYOUT)
    K = LAYOUT.K
    _set(ladder, ended_h=[10] + [0] * 7, ended_h0=[9] + [0] * 7, ended_paid_mask=[_rows(10)] + [0] * 7,
         ended_paid=[1] + [0] * 7, ended_failed=[True] + [False] * 7)
    env.episode_length_buf[:] = 40
    _step(env, term, ladder, hand_object_overload=[True] + [False] * 7)
    columns = term._ladder_counts.columns
    row = term.counters.cohorts[0, 0]
    assert row[columns.failed_by_row:columns.failed_by_row + K].nonzero().flatten().tolist() == [9]
    assert row[columns.failed_by_start + 9].item() == 1.0


def test_an_ended_episode_counts_in_its_own_block_and_an_unfinished_one_nowhere(monkeypatch):
    env, term, ladder, _ = _ladder_env(monkeypatch, blocks=[0, 0, 0, 0, 1, 1, 1, 1])  # lanes 4-7 the leader
    _set(ladder, ended_h=[5] * N, ended_paid=[5] * N, ended_paid_mask=[_rows(1, 2, 3, 4, 5)] * N)
    flags = [True, True, True, True, False, False, False, False]
    _step(env, term, ladder, success=flags)
    row = term.counters.cohorts[0]
    assert row[0, bf.cohort.STARTS].item() == 4.0 and row[0, bf.cohort.NUMERATOR].item() == 4.0
    assert row[1].sum().item() == 0.0 and term.counters.cohorts[1:].sum().item() == 0.0
    assert term.episodes.first_paid.tolist() == [-1] * 4 + [1] * 4  # the leader's running episodes latched it


def test_an_episode_with_later_goals_is_settled_once_where_it_reaches_the_first(monkeypatch):
    """Lanes 0 - 4 reach their first goal 150 steps after their start. 0 is given later goals and ends about 2,000 steps
    after its start, 1 fails and 2 times out on the way to a later goal; at the first arrival the solver fault ends 3 and
    the time is up for 4. Each of 0, 1, 2 and 4 is one start and one success of its own cohort and no waiting path; the
    ends of 0 - 2 add to no cohort and no failure, also not to the cohort whose slot is in use then; 1 pays its tail."""
    env, term, ladder, _ = _ladder_env(monkeypatch, initial_g=1.0, initial_cost_rate=1.5)
    terms = env.termination_manager
    terms.values["solver_fault"] = torch.zeros(N, dtype=torch.bool)
    terms.active_terms = list(terms.values)
    kappa, lane = 1.5 - term.delta, lambda *lanes: [n in lanes for n in range(N)]
    counts = lambda: term.counters.cohorts.sum((0, 1))[:bf.cohort.EARNED_FAILED + 1].tolist()
    # The other lanes' episodes do not end in this test (their clocks stand still).
    others = torch.tensor(lane(5, 6, 7))

    def step(**flags):
        reward = _step(env, term, **flags)
        env.episode_length_buf[others] = 1
        return reward

    for _ in range(149):
        step(cost_rate=0.4)
    assert env.episode_length_buf[:5].tolist() == [150] * 5 and counts() == [0.0] * 6
    # The first arrival: every row paid; the rows' snapshot stays as it is from here on.
    arrived = torch.tensor(lane(0, 1, 2, 3, 4))
    for name, value in (("ended_h", K), ("ended_paid", K), ("ended_paid_mask", (1 << K) - 1), ("ended_final", True)):
        getattr(ladder, name)[arrived] = value
    ladder.switch_due[:4] = True
    step(solver_fault=lane(3), time_out=lane(4))
    # In the cohort of update 0: numerator, starts, earned, final hold, final, earned and failed.
    assert term.counters.cohorts[0, 0, :6].tolist() == counts() == [4.0, 4.0, 4.0, 4.0, 4.0, 0.0]
    assert term.counters.waits.sum().item() == 0.0
    ladder.switch_due[:] = False
    ladder.ended_given[:3] = 1
    for name in ("ended_h", "ended_paid", "ended_paid_mask", "ended_final"):
        getattr(ladder, name)[3:5] = 0
    others[3:5] = True
    # The switch leaves 60 steps for the next goal; it is given again and again to lane 0.
    clock = H - 60
    env.episode_length_buf[:3] = clock
    for _ in range(9):
        step(cost_rate=0.4)
    reward = step(hand_object_overload=lane(1))
    tail = discounted_tail_table(H, DT, DISCOUNT, 1.0)[H - (clock + 9)].item()
    assert reward[1].item() == pytest.approx(kappa * tail, rel=1e-6) and reward[[0, 2]].tolist() == [0.0, 0.0]
    assert counts() == [4.0, 4.0, 4.0, 4.0, 4.0, 0.0] and term.counters.failures.sum().item() == 0.0
    others[1] = True
    step(time_out=lane(2))
    assert term.counters.waits.sum().item() == 0.0 and term.schedule.time_out_window.sum().item() == 0.0
    others[2] = True
    while term.schedule.steps < 2001:
        env.episode_length_buf[0] = clock
        step()
    # The own cohort was read long ago (four starts, four successes), its slot is in use again.
    assert term.schedule.update == 500 and term.cohort_slots < 60
    assert term.schedule.success_share.item() == pytest.approx(1.0) and counts() == [0.0] * 6
    ladder.ended_given[0] = 10
    step(success=lane(0))
    assert counts() == [0.0] * 6 and term.counters.waits.sum().item() == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("arm", ["T"])
def test_the_cuda_kernel_equals_the_cpu_kernel(arm):
    generator = torch.Generator().manual_seed(9)
    layout = LAYOUTS[arm]
    n, slots, K = 512, 7, layout.K
    inputs = dict(done=torch.rand(n, generator=generator) < 0.3, block=torch.randint(-1, 3, (n,), generator=generator),
                  source=torch.randint(0, 3, (n,), generator=generator),
                  confirmed=torch.randint(0, K + 1, (n,), generator=generator),
                  start=torch.randint(0, K + 1, (n,), generator=generator),
                  paid_mask=torch.randint(0, 1 << K, (n,), generator=generator),
                  final=torch.rand(n, generator=generator) < 0.1, ended_failed=torch.rand(n, generator=generator) < 0.3,
                  elapsed=torch.randint(1, 900, (n,), generator=generator),
                  start_update=torch.randint(0, 100, (n,), generator=generator),
                  tail=-torch.rand(n, generator=generator), kappa=torch.rand(n, generator=generator))
    inputs["paid_mask"][torch.rand(n, generator=generator) < 0.3] = 0
    inputs["paid"] = torch.tensor([bin(int(mask)).count("1") for mask in inputs["paid_mask"]])
    inputs["failure"] = inputs["ended_failed"].clone()
    first = torch.where(torch.rand(n, generator=generator) < 0.5, inputs["elapsed"] - 30, -1)
    results = []
    for device in ("cpu", "cuda"):
        counts = bf.cohort.LadderTailCounts(device, 1.0 / 60.0, K, layout.final_hold_row)
        state = dict(first_paid=first.clone().to(device), cohorts=torch.zeros(slots, 3, counts.columns.count,
                                                                             device=device),
                     failures=torch.zeros(n, 3, device=device))
        counts(**{name: value.to(device) for name, value in inputs.items()}, native_hover=0, cohort_slots=slots,
               **state)
        results.append({name: value.cpu() for name, value in state.items()})
    for name in results[0]:
        assert torch.equal(results[0][name], results[1][name]), name
    assert results[0]["cohorts"].sum() > 0

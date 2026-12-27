"""The fall claw-back (task/mdp/rewards.FallClawback; arm B's of 11-30, agreed with Codex; layout T's arm
runs without it, the region-guidance arm's rules - the user 11-30, "以后在区域引导基础上"): the balance S of every counted term since the episode's start or restore - the costs net, the ending prices
and the balanced tail not counted, the failure step's own reward included - taken back at its positive part on an
out-of-bounds or overload ending in any phase, the step's ending prices set to the one fall price (an out-of-bounds ending on the time limit's
step pays one price), never on a time-out alone or a success; the critic's signed balance; nothing in an arm without
it (arm T's)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from isaaclab.managers import RewardTermCfg as RewTerm

from manipulation.tasks.kestrel.task.mdp import rewards
from manipulation.tasks.kestrel.task.guidance.best_progress import ARMS

DT = 1.0 / 60.0
# An arm with the claw-back (arm B's entry of 11-30): the mechanism's own tests.
CLAWBACK_ARM = {"layout": "T", "finger_rows": "layout_node_rows", "coupled_payment": True, "support_rule": False,
                "fall_clawback": True, "fall_clawback_endings": ("object_out_of_bounds", "hand_table_overload",
                                                                 "hand_object_overload"),
                "fall_price": 10.0, "table_region": False}
TERMS = ("ladder_milestone", "table_contact_cost", "palm_progress", "time_out", "overload", "object_out_of_bounds",
         "balanced_failure_tail", "fall_clawback")
ENDINGS = ("time_out", "hand_table_overload", "hand_object_overload", "object_out_of_bounds", "success")


class Terminations:
    active_terms = ENDINGS

    def __init__(self, n):
        self.values = {name: torch.zeros(n, dtype=torch.bool) for name in ENDINGS}

    def get_term(self, name):
        return self.values[name]

    def get_term_cfg(self, name):
        return SimpleNamespace(time_out=name == "time_out")

    @property
    def dones(self):
        return torch.stack(list(self.values.values())).any(0)


def _term(monkeypatch, arm, n, terms=TERMS):
    monkeypatch.setitem(ARMS, "clawback", CLAWBACK_ARM)
    tracker = SimpleNamespace(cfg=SimpleNamespace(shaping_arm=arm), fall_clawback_balance=torch.zeros(n))
    monkeypatch.setattr(rewards, "get_task_state", lambda env: tracker)
    env = SimpleNamespace(num_envs=n, device="cpu", step_dt=DT, termination_manager=Terminations(n),
                          reward_manager=SimpleNamespace(active_terms=terms, _step_reward=torch.zeros(n, len(terms))))
    term = rewards.FallClawback(RewTerm(func=rewards.FallClawback, weight=1.0), env)
    return term, env, tracker


def _step(term, env, values, endings=None):
    """One step: ``values`` {term: (n,) weighted reward of the step}; ``endings`` {termination: (n,) bool}. Returns the
    claw-back's weighted reward of the step."""
    step = env.reward_manager._step_reward
    step.zero_()
    n = step.shape[0]
    for name, value in values.items():
        step[:, TERMS.index(name)] = torch.as_tensor(value, dtype=torch.float32) / DT
    for name in ENDINGS:
        env.termination_manager.values[name] = torch.as_tensor((endings or {}).get(name, [False] * n))
    return term(env) * DT


def test_a_failure_ending_takes_back_the_positive_balance_at_one_fall_price(monkeypatch):
    price = 10.0
    n = 8
    term, env, tracker = _term(monkeypatch, "clawback", n)
    # 0 earns rows and guidance and pays costs; 1 pays more costs than it earns; the others earn.
    first = _step(term, env, {"ladder_milestone": [7.5, 0.0, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5],
                              "palm_progress": [1.0, 0.5, 2.5, 0.5, 0.5, 0.5, 0.5, 0.5],
                              "table_contact_cost": [-1.0, -3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                              # Not counted: the ending prices and the failure settlement.
                              "time_out": [-5.0] * n, "balanced_failure_tail": [-2.0] * n})
    assert torch.equal(first, torch.zeros(n))
    earned = torch.tensor([7.5, -2.5, 10.0, 8.0, 8.0, 8.0, 8.0, 8.0])
    assert torch.allclose(term.earned, earned) and torch.allclose(tracker.fall_clawback_balance, earned)
    # The ending step (its own counted reward is taken back too): 0 / 1 out of bounds, 2 a time-out, 3 / 4 the
    # overloads, 5 a success, 6 out of bounds on the time limit's step, 7 out of bounds with an overload.
    ending = {"object_out_of_bounds": [1, 1, 0, 0, 0, 0, 1, 1], "time_out": [0, 0, 1, 0, 0, 0, 1, 0],
              "hand_table_overload": [0, 0, 0, 1, 0, 0, 0, 1], "hand_object_overload": [0, 0, 0, 0, 1, 0, 0, 0],
              "success": [0, 0, 0, 0, 0, 1, 0, 0]}
    ending = {name: [bool(v) for v in values] for name, values in ending.items()}
    prices = {"object_out_of_bounds": [-5.0 * v for v in ending["object_out_of_bounds"]],
              "time_out": [-5.0 * v for v in ending["time_out"]],
              "overload": [-5.0 * (a or b) for a, b in zip(ending["hand_table_overload"],
                                                           ending["hand_object_overload"])]}
    last = _step(term, env, {"palm_progress": [0.5] * n, **prices}, ending)
    total = earned + 0.5
    fixed = torch.tensor(prices["object_out_of_bounds"]) + torch.tensor(prices["time_out"]) + torch.tensor(prices["overload"])
    episode = total + fixed + last            # the episode's counted reward, its ending prices and the claw-back
    failed = torch.tensor([True, True, False, True, True, False, True, True])
    # Every claw-back ending nets min(S, 0) - the one fall price; a time-out alone or a success keeps its earnings.
    assert torch.allclose(episode[failed], total[failed].clamp_max(0.0) - price, atol=1e-5)
    assert float(episode[1]) == pytest.approx(-2.0 - price, abs=1e-5)
    assert torch.equal(last[~failed], torch.zeros(2))
    assert float(episode[2]) == pytest.approx(float(total[2]) - 5.0, abs=1e-5)
    # A reset (and a restore after it) starts the balance again.
    term.reset(torch.tensor([0, 3]))
    assert term.earned[[0, 3]].tolist() == [0.0, 0.0] and float(term.earned[2]) == pytest.approx(10.5)


def test_arm_t_pays_no_claw_back_and_the_term_must_be_last(monkeypatch):
    assert not ARMS["T"]["fall_clawback"] and ARMS["T"]["support_rule"]
    term, env, tracker = _term(monkeypatch, "T", 3)
    value = _step(term, env, {"ladder_milestone": [7.5] * 3}, {"object_out_of_bounds": [True] * 3})
    assert torch.equal(value, torch.zeros(3)) and torch.equal(tracker.fall_clawback_balance, torch.zeros(3))
    order = ("fall_clawback",) + TERMS[:-1]
    term, env, _ = _term(monkeypatch, "clawback", 3, order)
    with pytest.raises(ValueError, match="last reward term"):
        term(env)

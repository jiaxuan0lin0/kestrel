from __future__ import annotations
import math
import pytest
import torch
from manipulation.tasks.kestrel.core.mdp.potential import (
    AbsolutePotentialCredit,
)
from manipulation.tasks.kestrel.core.mdp.potential import log_potential

GAMMA = 0.99


def test_log_potential_is_capped_monotone_and_worth_the_same_per_error_ratio():
    errors = torch.tensor(
        [0.0, 0.005, 0.01, 0.02, 0.04, 0.05, 0.1, 0.2, 0.5, math.nan, math.inf, -1.0]
    )
    phi = log_potential(errors, scale=0.2, epsilon=0.01)
    assert phi[:3].tolist() == [1.0, 1.0, 1.0]
    assert phi[7:].tolist() == [0.0] * 5
    assert (phi[2:8].diff() < 0).all()
    halving = math.log(2) / math.log(20)
    assert (phi[3] - phi[4]).item() == pytest.approx(halving)
    assert (phi[5] - phi[6]).item() == pytest.approx(halving)
    for scale, epsilon in ((0.01, 0.01), (0.2, 0.0), (math.inf, 0.1), (True, 0.1)):
        with pytest.raises(ValueError):
            log_potential(errors, scale=scale, epsilon=epsilon)


def _settle(credit, step, terminal=False, failed=False):
    n = len(credit.current_potential)
    flag = lambda value: torch.as_tensor(value, dtype=torch.bool).expand(n).clone()
    return credit.settle(step, flag(terminal), flag(failed)).clone()


def test_first_activation_pays_success_and_timeout_keep_the_potential_and_failures_lose_it():
    credit = AbsolutePotentialCredit(4, "cpu", discount=GAMMA)
    potential = torch.tensor([[0.5, 0.25]]).repeat(4, 1)
    credit.sample(potential, gate=torch.zeros(4, dtype=torch.bool))
    torch.testing.assert_close(_settle(credit, 0), torch.zeros(4, 2))
    credit.sample(potential, gate=torch.ones(4, dtype=torch.bool))
    torch.testing.assert_close(_settle(credit, 1), GAMMA * potential)
    assert _settle(credit, 1).data_ptr() != 0
    credit.sample(potential, gate=torch.ones(4, dtype=torch.bool))
    reward = credit.settle(
        2,
        torch.tensor([False, True, True, True]),
        torch.tensor([False, False, False, True]),
    )
    kept = (GAMMA - 1) * potential[0]
    for row in range(3):
        torch.testing.assert_close(reward[row], kept)
    torch.testing.assert_close(reward[3], -potential[3])
    credit.sample(potential, gate=torch.tensor([False, True, True, True]))
    assert (_settle(credit, 3)[0] < 0).all()
    with pytest.raises(ValueError, match="failure must be a terminal"):
        _settle(credit, 4, terminal=False, failed=True)
    with pytest.raises(ValueError, match="backwards"):
        _settle(credit, 1)


@pytest.mark.parametrize("ending", ["success", "time_out", "drop"])
def test_discounted_return_telescopes_to_the_endpoint_potential(ending):
    torch.manual_seed(0)
    credit = AbsolutePotentialCredit(1, "cpu", discount=GAMMA)
    steps = 40
    potentials = torch.rand(steps, 1, 2)
    gates = torch.rand(steps) > 0.3
    ret = torch.zeros(1, 2)
    for t in range(steps):
        credit.sample(potentials[t], gate=gates[t : t + 1])
        terminal = t == steps - 1
        ret += GAMMA**t * _settle(
            credit, t, terminal=terminal, failed=terminal and ending == "drop"
        )
    final = potentials[-1] * gates[-1] if ending != "drop" else torch.zeros(1, 2)
    torch.testing.assert_close(ret, GAMMA**steps * final)


def test_restored_episode_starts_from_its_own_potential_and_reset_clears_it():
    credit = AbsolutePotentialCredit(2, "cpu", discount=GAMMA)
    restored = torch.tensor([[0.7, 0.4]])
    credit.install(torch.tensor([1]), restored)
    credit.sample(
        torch.cat((torch.zeros(1, 2), restored)), gate=torch.tensor([False, True])
    )
    reward = _settle(credit, 0)
    torch.testing.assert_close(reward[1], (GAMMA - 1) * restored[0])
    credit.reset(torch.tensor([1]))
    assert not credit.previous_potential.any() and (not credit.current_potential.any())

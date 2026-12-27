"""The 60 Hz line (2026-11-15): the control rate, the per-step discount and what must not depend on them.

Physics at 240 Hz, the policy at 60 Hz (decimation 4), gamma 0.998 per control step with the 16-step rollout and
lambda 0.95 unchanged. Every physical quantity is defined in seconds, Hz or per second; these tests evaluate the
converted formulas at 20 and 60 Hz (or at (gamma, dt) pairs of the same physical discount) and require agreement.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from manipulation.controllers import ArmDeltaPoseController, ArmDeltaPoseControllerCfg
from manipulation.controllers.h22_mit import H22MITController, H22MITControllerCfg
from manipulation.tasks.kestrel.core.checkpoint.shared_contract import (
    CONTROL_RATE_KIND,
    contract_diff,
    control_rate_contract,
)
from manipulation.tasks.kestrel.core.constants import (
    DECIMATION,
    DISCOUNT,
    PHYSICS_FREQUENCY_HZ,
    POLICY_FREQUENCY_HZ,
    control_decimation,
)
from manipulation.tasks.kestrel.core.control.actions import H22_GRASP_JOINT_VELOCITY_LIMITS_RAD_S
from manipulation.tasks.kestrel.core.mdp.absorbing_failure import discounted_tail_table
from manipulation.tasks.kestrel.core.mdp.balanced_failure import FAILURE_PENALTY, early_failure_rate
from manipulation.tasks.kestrel.core.mdp.potential import AbsolutePotentialCredit
from manipulation.tasks.kestrel.core.rl.runner_cfg import RunnerCfg
from manipulation.tasks.kestrel.core.rl.sequence_storage import SEQUENCE_LENGTH
from manipulation.tasks.kestrel.core.rl.split_head import FEATURE_SCALE, FEATURE_SCALE_S
from manipulation.tasks.kestrel.core.rl.split_teacher import TEACHER_HALF_WIDTH, teacher_half_width

# Two (gamma, dt) pairs of one physical discount (the 20 Hz recipe's 0.999 per 0.05 s), and the run's pair.
SAME_DISCOUNT = ((0.999, 1.0 / 20.0), (0.999 ** (1.0 / 3.0), 1.0 / 60.0))


def test_the_policy_runs_at_60_hz_on_240_hz_physics_with_gamma_0998():
    assert (PHYSICS_FREQUENCY_HZ, POLICY_FREQUENCY_HZ, DECIMATION) == (240.0, 60.0, 4)
    assert DISCOUNT == 0.998
    # gamma per control step: an e-folding time of 8.3 s (0.999 at 20 Hz: 50 s).
    assert 1.0 / (POLICY_FREQUENCY_HZ * -math.log(DISCOUNT)) == pytest.approx(8.325, abs=1e-3)
    assert control_decimation(240.0, 20.0) == 12 and control_decimation(240.0, 120.0) == 2
    for bad in (70.0, 0.0, 480.0, float("nan")):
        with pytest.raises(ValueError):
            control_decimation(240.0, bad)
    # The PPO update structure stays: 16-step rollouts and TBPTT, lambda 0.95 and gamma from the constant.
    cfg = RunnerCfg()
    assert cfg.algorithm.gamma == DISCOUNT and cfg.algorithm.lam == 0.95 and SEQUENCE_LENGTH == 16


def test_the_contract_records_the_control_rate_and_gamma_so_a_20_hz_checkpoint_differs():
    def runner(physics_dt, decimation, gamma):
        return SimpleNamespace(task_env=SimpleNamespace(physics_dt=physics_dt, step_dt=physics_dt * decimation,
                                                        cfg=SimpleNamespace(decimation=decimation)),
                               alg=SimpleNamespace(gamma=gamma))

    live = control_rate_contract(runner(1.0 / 240.0, 4, 0.998))
    assert live == {"kind": CONTROL_RATE_KIND, "physics_dt_s": 1.0 / 240.0, "decimation": 4,
                    "control_dt_s": 1.0 / 60.0, "policy_frequency_hz": 60.0, "gamma": 0.998}
    old = control_rate_contract(runner(1.0 / 240.0, 12, 0.999))
    differences = contract_diff({"shared": {"control": old}}, {"shared": {"control": live}}, {})
    assert {line.split(":")[0] for line in differences} == {
        "contract.shared.control.decimation", "contract.shared.control.control_dt_s",
        "contract.shared.control.policy_frequency_hz", "contract.shared.control.gamma"}


@pytest.mark.parametrize("rate_hz", (20.0, 60.0))
def test_the_command_limits_are_speeds_times_the_control_step(rate_hz):
    dt = 1.0 / rate_hz
    wrist = ArmDeltaPoseController(ArmDeltaPoseControllerCfg(control_dt=dt, translational_limit_fraction=0.2,
                                                             rotational_limit_fraction=0.6,
                                                             max_translational_velocity_m_s=2.0,
                                                             max_rotational_velocity_rad_s=2.0), 1, "cpu")
    assert wrist.max_translation_step_m == pytest.approx(0.4 * dt) and wrist.max_rotation_step_rad == pytest.approx(1.2 * dt)
    # The hand: the per-step target increment is the velocity limit times dt (H22MITAction): one second at full
    # command moves the held target by 1.2 rad at either rate; the feed-forward increment Kp s follows it (Kp x 1.2 N m/s).
    scale = tuple(velocity * dt for velocity in H22_GRASP_JOINT_VELOCITY_LIMITS_RAD_S[:2])
    hand = H22MITController(H22MITControllerCfg(action_scale_rad=scale), num_envs=1, num_joints=2, device="cpu")
    q, limits = torch.zeros(1, 2), torch.tensor([[[-5.0, 5.0], [-5.0, 5.0]]])
    hand.reset(q)
    for _ in range(int(rate_hz)):
        hand.set_bounded_command(torch.tensor([[1.0, -0.5]]), q, limits)
    torch.testing.assert_close(hand.joint_pos_target, torch.tensor([[1.2, -0.6]]))


@pytest.mark.parametrize("remaining_s", (0.5, 3.0, 15.0))
def test_the_failure_tail_depends_on_the_physical_discount_only(remaining_s):
    """-kappa dt sum_{k=1..N} gamma^k over the same remaining time agrees at two (gamma, dt) of one physical discount
    (a Riemann sum of the continuous tail; relative difference ~ rho (dt_20 - dt_60) / 2 = 3e-4)."""
    tails = [float(discounted_tail_table(round(remaining_s / dt), dt, gamma, 2.0, dtype=torch.float64)[-1])
             for gamma, dt in SAME_DISCOUNT]
    assert tails[0] == pytest.approx(tails[1], rel=1e-3)
    rho = -20.0 * math.log(0.999)
    assert tails[1] == pytest.approx(-2.0 * (1.0 - math.exp(-rho * remaining_s)) / rho, rel=1e-3)


def test_the_early_failure_rate_is_exact_at_any_gamma_and_dt():
    for gamma, dt in (*SAME_DISCOUNT, (DISCOUNT, 1.0 / POLICY_FREQUENCY_HZ)):
        delta = early_failure_rate(gamma, dt)
        for steps in (1, 7, 300, 900):
            waiting = -float(discounted_tail_table(steps, dt, gamma, 1.0, dtype=torch.float64)[-1])  # dt sum gamma^k
            assert delta * waiting == pytest.approx(FAILURE_PENALTY * (1.0 - gamma ** steps), rel=1e-9)
    # The same physical discount, the same rate per second (6e-4 apart); the run's gamma is a faster discount.
    rates = [early_failure_rate(gamma, dt) for gamma, dt in SAME_DISCOUNT]
    assert rates[0] == pytest.approx(rates[1], rel=1e-3) and rates[0] == pytest.approx(0.1001, abs=1e-4)
    assert early_failure_rate(DISCOUNT, 1.0 / POLICY_FREQUENCY_HZ) == pytest.approx(0.6012, abs=1e-4)


def test_potential_shaping_returns_depend_on_the_physical_discount_and_the_endpoints_only():
    """gamma P' - P per control step telescopes: the discounted shaping return of one potential trajectory P(t) is
    gamma^N P(T) - P(0) - the same at both rates when the discount per second is the same."""
    returns = []
    for gamma, dt in SAME_DISCOUNT:
        credit = AbsolutePotentialCredit(1, "cpu", discount=gamma, components=1)
        steps = round(2.0 / dt)
        total = 0.0
        for step in range(steps):
            t = (step + 1) * dt
            credit.sample(torch.tensor([[0.5 + 0.4 * math.sin(3.0 * t)]]), gate=torch.tensor([True]))
            reward = credit.settle(step, torch.tensor([False]), torch.tensor([False]))
            total += gamma ** step * float(reward)
        returns.append(total)
        assert total == pytest.approx(gamma ** steps * (0.5 + 0.4 * math.sin(6.0)), rel=1e-5)
    assert returns[0] == pytest.approx(returns[1], rel=1e-5)


def test_the_split_head_feature_scale_and_the_teacher_fir_are_physical():
    # The head's feature scale: 0.1 s at the velocity limit (2 increments at 20 Hz, 6 at 60 Hz).
    assert FEATURE_SCALE_S == 0.1 and FEATURE_SCALE == pytest.approx(FEATURE_SCALE_S * POLICY_FREQUENCY_HZ) == 6.0
    # The teacher's FIR: the hand FIR at 20 Hz (4 taps each side); at 60 Hz cut to fit a 16-step trajectory (7).
    assert teacher_half_width(20.0) == 4 and teacher_half_width(60.0) == TEACHER_HALF_WIDTH == 7
    assert 2 * TEACHER_HALF_WIDTH + 1 <= SEQUENCE_LENGTH

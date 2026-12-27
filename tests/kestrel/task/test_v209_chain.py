"""The v209 chain on Kestrel: the contact memory (plan C 5.2: observed at every row, coupling the palm and finger
payments on the ladder's coupled rows - test_best_progress.py checks the factor 0.1 + 0.9 q at pay time; until 11-27 the
potential Phi = (0.1 + 0.9 q) G + 2 c) and the advantage scale."""
from __future__ import annotations

import math

import pytest
import torch
from tensordict import TensorDict
from torch import nn

from manipulation.tasks.kestrel.task.advantage_scale import (
    AdvantageScale,
    AdvantageScaleConfig,
)
from manipulation.tasks.kestrel.task.guidance.contact_memory import (
    BACKGROUND,
    ContactMemory,
    geometry_factor,
)
from manipulation.tasks.kestrel.task.course.tolerances import CourseToleranceBounds
from manipulation.tasks.kestrel.task.course.ladder import ladder_layout

DT = 1.0 / 240.0


def test_the_coupled_rows_are_the_finger_requirement_rows_through_the_final_hold():
    """Plan C 1.6 / 5.2: the memory couples layout T's rows B1 .. B10, never ladder A, B0 or the lift / strict rows;
    the completion contact (the success hold's reference possession) from the final hold on; the factor 0.1 + 0.9 q
    there, 1 elsewhere."""
    bounds = CourseToleranceBounds(final_position_m=0.02, final_rotation_rad=math.radians(10.0))
    for name, first, last in (("T", "B1", "B10"),):
        layout = ladder_layout(name, bounds)
        names = [row.name for row in layout.rows]
        start, end = names.index(first), names.index(last)
        assert [row.coupled for row in layout.rows] == [start <= k <= end for k in range(layout.K)], name
        assert [row.completion_contact for row in layout.rows] == [k >= end for k in range(layout.K)], name
    coupled = torch.tensor([False, False, True, True])
    qualified = torch.tensor([False, True, False, True])
    factor = geometry_factor(coupled, qualified)
    assert factor.tolist() == pytest.approx([1.0, 1.0, BACKGROUND, 1.0]) and factor[3].item() == 1.0


def test_memory_qualifies_after_the_hold_keeps_through_the_grace_and_expires():
    memory = ContactMemory(1, "cpu", DT)
    safe, running = torch.tensor([True]), torch.tensor([True])
    on, off = torch.tensor([True]), torch.tensor([False])
    for _ in range(47):
        memory.update(s2=on, safe=safe, running=running)
    assert not bool(memory.qualified) and float(memory.potential()) == pytest.approx(47 / 48)
    memory.update(s2=on, safe=safe, running=running)
    assert bool(memory.qualified) and float(memory.potential()) == 1.0
    for _ in range(239):
        memory.update(s2=off, safe=safe, running=running)
    assert bool(memory.qualified) and float(memory.potential()) == 1.0
    memory.update(s2=off, safe=safe, running=running)
    memory.update(s2=off, safe=safe, running=running)
    assert not bool(memory.qualified) and float(memory.potential()) == 0.0
    observation = memory.observation(off)
    assert observation.shape == (1, 4) and float(observation[0, 3]) == 1.0
    memory.reset(torch.tensor([0]))
    assert int(memory.missing_s2) == 0 and not bool(memory.ever_qualified)


def test_memory_runs_at_every_row_but_not_while_unsafe_or_dropped():
    """Plan C 5.2: observed from row 0 on (no row mask); an unsafe tick does not count, a dropped episode freezes it."""
    memory = ContactMemory(3, "cpu", DT)
    for _ in range(60):
        memory.update(s2=torch.tensor([True, True, True]), safe=torch.tensor([True, False, True]),
                      running=torch.tensor([True, True, False]))
    assert memory.qualified.tolist() == [True, False, False] and memory.s2_run.tolist() == [48, 0, 0]


class _Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("calls", torch.zeros(()))
        self.mlp = nn.Sequential(nn.Linear(3, 5), nn.ELU(), nn.Linear(5, 1))

    def hidden_output(self, obs):
        self.calls.add_(1)
        return self.mlp[1](self.mlp[0](obs["x"]))

    def hidden_output_dim(self):
        return 5


def test_scale_starts_as_the_global_rms_and_fits_without_the_policy_rng():
    torch.manual_seed(0)
    critic = _Critic()
    scale = AdvantageScale(critic, AdvantageScaleConfig(chunk=7), "cpu")
    obs = TensorDict({"x": torch.randn(40, 3)}, batch_size=[40])
    raw = torch.randn(40) * 3.0
    controlled = torch.ones(40, dtype=torch.bool)
    weighted, stats = scale.weights(obs, raw, controlled)
    m2 = float(raw.double().square().mean())
    torch.testing.assert_close(weighted, raw / (1.0 + 0.01 * m2) ** 0.5)
    assert stats["advantage_scale_r2"] == m2 and float(critic.calls) == 0.0
    state = torch.get_rng_state()
    report = scale.fit(obs)
    assert torch.equal(state, torch.get_rng_state())
    assert set(report) == {"advantage_scale_fit_nll", "advantage_scale_fit_grad_norm_mean"} and scale.fits == 1
    again = AdvantageScale(critic, AdvantageScaleConfig(chunk=7), "cpu")
    again.load_state_dict(scale.state_dict())
    torch.testing.assert_close(again.weights(obs, raw, controlled)[0], scale.weights(obs, raw, controlled)[0])


def test_scale_fits_only_the_controlled_rows():
    torch.manual_seed(1)
    scale = AdvantageScale(_Critic(), AdvantageScaleConfig(), "cpu")
    obs = TensorDict({"x": torch.randn(30, 3)}, batch_size=[30])
    rows = TensorDict({"x": torch.cat((obs["x"], torch.randn(10, 3)))}, batch_size=[40])
    controlled = torch.zeros(40, dtype=torch.bool)
    controlled[:30] = True
    scale.weights(rows, torch.randn(40), controlled)
    pending, keep = scale._pending
    assert pending.shape == (40,) and int(keep.sum()) == 30
    scale.fit(obs)
    assert scale._pending is None


def test_the_scale_switch_builds_a_config_or_nothing():
    from dataclasses import asdict

    from manipulation.tasks.kestrel.task.advantage_scale import (AdvantageScaleConfig,
                                                                  advantage_scale_config)
    from manipulation.tasks.kestrel.task.runner_cfg import KestrelRunnerCfg

    entry = KestrelRunnerCfg().advantage_scale
    assert entry == {"enabled": False, **asdict(AdvantageScaleConfig())}
    assert advantage_scale_config({**entry, "enabled": True}) == AdvantageScaleConfig()
    assert advantage_scale_config({**entry, "enabled": False}) is None
    with pytest.raises(ValueError, match="enabled must be a bool"):
        advantage_scale_config({**entry, "enabled": 1})

"""The reset IK's seed selection in one Warp kernel (FR3ArmKinematics.select, fr3_select_kernel) chooses what the
earlier tensor rule chose: the same seed, joints, success flag, errors, clearance and margin, with and without a home
seed, on ties (the first seed) and on problems without a success."""

from __future__ import annotations

import math

import pytest
import torch

from manipulation.tasks.kestrel.core.mdp import arm_starts as starts


def _tensor_select(kinematics, q, position_error, rotation_error, clearance, home):
    """The tensor rule the kernel replaces (fr3_kinematics.py before the kernel)."""
    settings = kinematics.settings
    margin = torch.minimum(q - kinematics.lower, kinematics.upper - q).amin(dim=-1)
    ok = ((position_error < settings.position_tolerance_m) & (rotation_error < settings.rotation_tolerance_rad)
          & (clearance >= 0.0))
    q6 = q[..., 5]
    preferred = ok & ((q6 - math.pi).abs() >= settings.wrist_singular_margin_rad) & (
        q6 >= kinematics.lower[5] + settings.j6_lower_margin_rad)
    miss = (position_error / settings.position_tolerance_m + rotation_error / settings.rotation_tolerance_rad
            + clearance.clamp(max=0.0).neg() / 0.01)
    preference = margin if home is None else -torch.linalg.vector_norm(q - home, dim=-1)
    score = torch.where(preferred, preference + 1.0e2, torch.where(ok, preference, -1.0e3 - miss))
    best = score.argmax(dim=-1, keepdim=True)
    pick = lambda value: value.gather(1, best).squeeze(1)  # noqa: E731
    return (q.gather(1, best.unsqueeze(-1).expand(-1, 1, 7)).squeeze(1), pick(ok), pick(position_error),
            pick(rotation_error), pick(clearance), pick(margin))


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("with_home", [False, True])
def test_the_select_kernel_chooses_what_the_tensor_rule_chose(device, with_home):
    kinematics = starts.cell_kinematics(device)
    settings = kinematics.settings
    generator = torch.Generator().manual_seed(11)
    count, seeds = 4096, 9
    lower, upper = kinematics.lower.cpu(), kinematics.upper.cpu()
    q = lower + (upper - lower) * torch.rand(count, seeds, 7, generator=generator)
    # J6 near pi and near its lower limit (the wrist preference), the rest anywhere.
    q[:, :, 5] = torch.where(torch.rand(count, seeds, generator=generator) < 0.3,
                             math.pi + 0.2 * (torch.rand(count, seeds, generator=generator) - 0.5), q[:, :, 5])
    position_error = settings.position_tolerance_m * 2.0 * torch.rand(count, seeds, generator=generator)
    rotation_error = settings.rotation_tolerance_rad * 2.0 * torch.rand(count, seeds, generator=generator)
    clearance = 0.02 * (torch.rand(count, seeds, generator=generator) - 0.3)
    # Ties: problems whose seeds repeat one seed (the first must win), and problems without a success.
    q[:64] = q[:64, :1]
    position_error[:64], rotation_error[:64], clearance[:64] = (
        value[:64, :1].expand(64, seeds).clone() for value in (position_error, rotation_error, clearance))
    position_error[64:128] = 1.0
    home = (lower + upper) / 2.0 if with_home else None
    inputs = [value.to(device) for value in (q, position_error, rotation_error, clearance)]
    home = None if home is None else home.to(device)
    result = kinematics.select(*inputs, home=home)
    expected = _tensor_select(kinematics, *inputs, home)
    for name, got, want in zip(("q", "ok", "position_error", "rotation_error", "clearance", "margin"),
                               (result.q, result.ok, result.position_error_m, result.rotation_error_rad,
                                result.clearance_m, result.margin_rad), expected):
        assert torch.equal(got, want), name
    assert bool(result.ok.any()) and not bool(result.ok[64:128].any())

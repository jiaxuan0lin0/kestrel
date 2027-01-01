"""The start draw's launches (core/mdp/start_draw_kernels.py) against the torch steps they stand for: bit for bit."""

import pytest
import torch

from manipulation.tasks.kestrel.core.mdp import start_bins as sb
from manipulation.tasks.kestrel.core.mdp.reset import ResetScene
from manipulation.tasks.kestrel.core.mdp.start_draw_kernels import choose_start

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the launches run on CUDA")


def test_the_row_search_draws_the_torch_steps_rows():
    generator = torch.Generator().manual_seed(3)
    sizes = torch.randint(1, 9, (400,), generator=generator)
    offsets = torch.cat((torch.zeros(1, dtype=torch.long), sizes.cumsum(0)))
    rows = torch.randperm(int(offsets[-1]), generator=generator)
    weight = torch.rand(len(rows), dtype=torch.float64, generator=generator)
    weight[torch.rand(len(rows), generator=generator) < 0.4] = 0.0
    cdf = weight.cumsum(0)
    groups = torch.randint(400, (20000,), generator=generator)
    uniform = torch.rand(20000, dtype=torch.float64, generator=generator)
    uniform[:400], uniform[400:800], groups[:400], groups[400:800] = 0.0, 1.0 - 2.0 ** -53, torch.arange(400), torch.arange(400)
    expected = ResetScene._search_rows(cdf, (offsets, rows), groups, uniform)
    drawn = ResetScene._search_rows(cdf.cuda(), (offsets.cuda(), rows.cuda()), groups.cuda(), uniform.cuda())
    assert torch.equal(drawn.cpu(), expected)


def test_the_physics_bins_are_the_torch_steps_bins():
    generator = torch.Generator().manual_seed(4)
    spec = {"mass_edges_u": sb.MASS_EDGES_U, "friction_edges_g": sb.FRICTION_EDGES_G,
            "pairs": [(0.9, 0, 0.6, 2), (0.7, 1, 0.6, 2)]}
    place = torch.rand(20000, dtype=torch.float64, generator=generator)
    place[:len(sb.MASS_EDGES_U)] = torch.tensor(sb.MASS_EDGES_U, dtype=torch.float64)
    factors = 0.5 + torch.rand(20000, 3, generator=generator)
    expected = sb.native_start_bins(place, factors, dict(spec))
    assert len(expected.unique()) == sb.START_BINS
    assert torch.equal(sb.native_start_bins(place.cuda(), factors.cuda(), dict(spec)).cpu(), expected)


def torch_choice(totals, root, inputs):
    """choose_start in torch operations."""
    (near, jittered_ok, centre_ok, posture, jitter, yaw_j, position, quaternion, yaw_c, centre_position, centre_quaternion,
     jittered_q, centre_q, stored, kind, row, bank_index, offset, lift, level, origin, height, slots, final_hand_q,
     feedforward, hover_kind, table_top) = inputs
    count = len(root)
    n, h = slice(0, count), slice(count, 2 * count)
    zero_jitter = (jitter[n] == 0.0).all(-1)
    use_jittered = ~zero_jitter & jittered_ok & posture[n]
    use_centre = ~use_jittered & centre_ok & posture[h]
    totals[:7] += torch.stack((near, near & use_jittered, near & use_centre, near & ~use_jittered & ~use_centre,
                               near & ~centre_ok, near & ~zero_jitter & jittered_ok & ~posture[n],
                               near & centre_ok & ~posture[h])).sum(-1)
    started = near & (use_jittered | use_centre)

    def pick(near_value, hover_value):
        return torch.where(started.view(-1, *([1] * (near_value.dim() - 1))), near_value, hover_value)

    root[:, :3] = pick(torch.where(use_jittered[:, None], position[n], centre_position), position[h]) + origin
    root[:, 3:7] = pick(torch.where(use_jittered[:, None], quaternion[n], centre_quaternion), quaternion[h])
    held_up = started & (lift[n] > 0.0)
    return (root[:, :3].clone(), pick(torch.where(use_jittered, yaw_j[n], yaw_c), yaw_j[h]),
            torch.where(started, kind[n], torch.full_like(kind[n], hover_kind)), pick(bank_index[n], bank_index[h]),
            pick(stored[n], stored[h]), held_up,
            origin[:, 2] + (table_top + pick(offset[n], offset[h]) + height[pick(row[n], row[h])]),
            level[n][:, None] * final_hand_q[slots], torch.where(held_up[:, None], feedforward, 0.0),
            torch.where(use_jittered[:, None], jittered_q, centre_q))


def test_the_chosen_start_is_the_torch_steps_start():
    generator = torch.Generator("cuda").manual_seed(6)
    n, device = 4096, "cuda:0"

    def real(*shape):
        return torch.randn(*shape, device=device, generator=generator)

    def flag(count, share):
        return torch.rand(count, device=device, generator=generator) < share

    def index(count, high):
        return torch.randint(high, (count,), device=device, generator=generator)

    jitter = real(2 * n, 3)
    jitter[flag(2 * n, 0.3)] = 0.0
    lift = real(2 * n).clamp_min(0.0)
    inputs = (flag(n, 0.7), flag(n, 0.6), flag(n, 0.6), flag(2 * n, 0.6), jitter, real(2 * n), real(2 * n, 3), real(2 * n, 4),
              real(n), real(n, 3), real(n, 4), real(n, 7), real(n, 7), index(2 * n, 10**9), index(2 * n, 2), index(2 * n, 50),
              index(2 * n, 40) - 1, real(2 * n), lift, real(2 * n), real(n, 3), real(50), index(n, 60), real(60, 22),
              real(n, 22), 2, 0.7431)
    results = []
    for choice in (torch_choice, choose_start):
        totals, root = torch.arange(11, dtype=torch.float64, device=device), torch.zeros(n, 7, device=device)
        results.append((*choice(totals, root, inputs), root, totals))
    for expected, value in zip(*results):
        assert value.dtype == expected.dtype and torch.equal(value, expected)

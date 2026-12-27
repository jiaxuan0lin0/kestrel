"""D2 split (core/rl/split_head.py, rule B): the fixed unit, the drive's conservation, retire-first, the hand-over under
load, no drain at a low estimate, the load band and the rated bound, the unexecutable drive on the joint-target request;
the load label, the head's initialization and its input (p and f only). The environment executes each request
unchanged (no command filter since 2026-12-18)."""

import torch

from manipulation.tasks.kestrel.core.rl.split_head import (
    FEATURE_SCALE,
    SplitHead,
    SplitHeadConfig,
    bounded,
    load_label,
    ownership_split,
    split_commands,
)


def _state(n=4096, joints=22, seed=0):
    gen = torch.Generator().manual_seed(seed)
    rand = lambda *s: torch.rand(*s, generator=gen, dtype=torch.float64)  # noqa: E731
    p_lo = -rand(n, joints) * 20.0
    p_hi = rand(n, joints) * 20.0
    f_max = 0.5 + rand(n, joints) * 3.0
    p = p_lo + (p_hi - p_lo) * rand(n, joints)
    f = (2.0 * rand(n, joints) - 1.0) * f_max
    return p, f, p_lo, p_hi, f_max, gen


def _joint(**values):
    """One joint at rest in a wide range: p, f, the bounds and the load estimate as given; the executed increments of
    the joint target and the feed-forward (the requests themselves)."""
    state = {"load": 0.0, "d": 0.0, "p": 0.0, "f": 0.0, "p_lo": -50.0, "p_hi": 50.0, "f_max": 10.0, **values}
    args = [torch.tensor([state[name]], dtype=torch.float64)
            for name in ("load", "d", "p", "f", "p_lo", "p_hi", "f_max")]
    x, y = ownership_split(*args)
    return x.item(), y.item()


def test_one_unit_of_net_drive_is_one_increment_whatever_the_load_estimate():
    """Away from every bound the executed drive is the net request d at any load estimate: a free and a loaded joint
    answer the same request with the same drive."""
    p, f, p_lo, p_hi, f_max, gen = _state()
    d = 2.0 * torch.rand(p.shape, generator=gen, dtype=torch.float64) - 1.0
    wide, rated = 100.0 * torch.ones_like(p), 100.0 * torch.ones_like(p)
    for load in (0.0, 0.3, 1.0):
        u_q, u_f = ownership_split(load * torch.ones_like(p), d, 0.2 * p, 0.2 * f, -wide, wide, rated)
        torch.testing.assert_close(u_q + u_f, d, rtol=0, atol=1e-12)
        assert bool((u_q.abs() <= 1.0).all() and (u_f.abs() <= 1.0).all())


def test_the_held_feedforward_stays_in_the_load_band_and_the_target_in_its_range():
    """At random states and requests: the feed-forward after the step lies in [min(f, -lam F), max(f, lam F)] within
    +-F, the executed joint-target increment keeps the target in its range unless the drive cannot be executed (then
    the request points beyond the range and both channels stand at their reach), and the executed drive never exceeds
    the net request nor opposes it."""
    p, f, p_lo, p_hi, f_max, gen = _state()
    load = torch.rand(p.shape, generator=gen, dtype=torch.float64)
    d = 3.0 * (2.0 * torch.rand(p.shape, generator=gen, dtype=torch.float64) - 1.0)
    d = d.clamp(-1.0, 1.0)
    x, y = ownership_split(load, d, p, f, p_lo, p_hi, f_max)
    held = f + y
    band = load * f_max
    assert bool((held <= torch.minimum(f_max, torch.maximum(band, f)) + 1e-12).all())
    assert bool((held >= torch.maximum(-f_max, torch.minimum(-band, f)) - 1e-12).all())
    target = (p + x).clamp(p_lo, p_hi)
    drive = target + held - (p + f)
    assert bool((drive * d >= -1e-12).all() and (drive.abs() <= d.abs() + 1e-12).all())
    beyond = (p + x > p_hi + 1e-12) | (p + x < p_lo - 1e-12)
    assert bool(beyond.any() and (~beyond).any())
    # Beyond the range only what could not be executed: the drive falls short of the request there, nowhere else.
    short = (drive - d).abs() > 1e-9
    assert bool((short | ~beyond).all())


def test_a_request_against_the_held_feedforward_retires_it_first():
    # Free estimate, a held feed-forward of 0.3: the request -0.8 takes 0.3 from the feed-forward and the rest from the
    # joint target.
    x, y = _joint(load=0.0, d=-0.8, f=0.3)
    assert abs(y + 0.3) < 1e-12 and abs(x + 0.5) < 1e-12
    # With it: the joint target of a free joint, the feed-forward of a loaded one.
    assert _joint(load=0.0, d=0.8, f=0.3) == (0.8, 0.0)
    x, y = _joint(load=1.0, d=0.8, f=0.3)
    assert abs(x) < 1e-12 and abs(y - 0.8) < 1e-12


def test_a_low_estimate_never_drains_the_feedforward_and_a_loaded_joint_hands_the_offset_over():
    # No request: a free estimate leaves a held feed-forward and a PD offset where they are.
    assert _joint(load=0.0, f=4.0, p=3.0) == (0.0, 0.0)
    assert _joint(load=0.0, f=-4.0, p=-3.0) == (0.0, 0.0)
    # Under load the PD offset moves into the feed-forward at one increment per step; the drive p + f stays.
    x, y = _joint(load=1.0, f=4.0, p=3.0)
    assert abs(x + 1.0) < 1e-12 and abs(y - 1.0) < 1e-12
    # Never beyond the offset there is, nor beyond the rated bound.
    x, y = _joint(load=1.0, f=4.0, p=0.2)
    assert abs(x + 0.2) < 1e-12 and abs(y - 0.2) < 1e-12
    x, y = _joint(load=1.0, f=9.9, p=3.0, f_max=10.0)
    assert abs(x + 0.1) < 1e-12 and abs(y - 0.1) < 1e-12
    # A partial estimate hands over lam (lam e - f): 0.5 (0.5 x 7 - 4) < 0 moves nothing back (the offset's sign).
    assert _joint(load=0.5, f=4.0, p=3.0) == (0.0, 0.0)


def test_the_drive_beyond_the_rated_feedforward_goes_to_the_target_and_beyond_the_range_is_issued_on_it():
    # A loaded joint at its rated feed-forward: the request moves the joint target.
    x, y = _joint(load=1.0, d=1.0, f=10.0, f_max=10.0)
    assert abs(x - 1.0) < 1e-12 and abs(y) < 1e-12
    # A free joint at its range bound: nothing can execute; the request stands on the joint-target channel (beyond the
    # range, where the environment's range clamp discards it and the over-limit cost charges it).
    one = torch.ones(1, dtype=torch.float64)
    u_q, u_f = ownership_split(0.0 * one, one, 5.0 * one, 0.0 * one, -5.0 * one, 5.0 * one, 10.0 * one)
    assert u_q.item() == 1.0 and u_f.item() == 0.0
    # The same joint moving off its bound executes at once.
    x, y = _joint(load=0.0, d=-1.0, p=5.0, p_lo=-5.0, p_hi=5.0)
    assert abs(x + 1.0) < 1e-12 and y == 0.0


def test_the_split_is_continuous_and_differentiable_in_the_net_drive():
    p, f, p_lo, p_hi, f_max, gen = _state(n=2048)
    load = torch.rand(p.shape, generator=gen, dtype=torch.float64)
    d = (2.0 * torch.rand(p.shape, generator=gen, dtype=torch.float64) - 1.0).requires_grad_()
    u_q, u_f = ownership_split(load, d, p, f, p_lo, p_hi, f_max)
    (gradient,) = torch.autograd.grad((u_q + u_f).sum(), d)
    assert bool(torch.isfinite(gradient).all() and (gradient >= -1e-12).all() and (gradient <= 1.0 + 1e-12).all())
    assert bool((gradient == 1.0).any())
    step = 1.0e-6
    moved = ownership_split(load, d.detach() + step, p, f, p_lo, p_hi, f_max)
    for before, after in zip((u_q, u_f), moved):
        assert float((after - before.detach()).abs().max()) <= 3.0 * step


def test_split_commands_shapes():
    p, f, p_lo, p_hi, f_max, gen = _state(n=8)
    state = torch.cat((p, f, p_lo, p_hi, f_max, torch.zeros_like(p)), dim=-1)
    u_q, u_f = split_commands(torch.randn(8, 22, generator=gen, dtype=torch.float64),
                              torch.rand(8, 22, generator=gen, dtype=torch.float64), state)
    assert u_q.shape == u_f.shape == (8, 22)


def test_load_label_soft_and_hard():
    force = torch.tensor([0.0, 0.05, 0.1, 0.25, 0.5, 2.0])
    assert torch.allclose(load_label(force, SplitHeadConfig()), torch.tensor([0.0, 0.1, 0.2, 0.5, 1.0, 1.0]))
    hard = load_label(force, SplitHeadConfig(label="hard"))
    assert torch.equal(hard, torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 1.0]))


def test_new_head_starts_free():
    head = SplitHead(16, 22, SplitHeadConfig(hidden_dims=(8,)))
    lam = head(torch.randn(5, 16), torch.randn(5, 132))
    assert lam.shape == (5, 22) and bool((lam - torch.sigmoid(torch.tensor(-3.0))).abs().max() < 1e-6)


def test_the_head_learns_from_p_and_f_while_the_split_reads_five_features():
    """The user 12-08: the head's network reads the latent and the split state's p and f (2 x 22 = 44 columns); the
    other features (the state's last 4 x 22 columns) never reach it. The analytic split reads the first five features
    of the same 132-column state (not the joint reading)."""
    torch.manual_seed(0)
    head = SplitHead(16, 22, SplitHeadConfig(hidden_dims=(8,)))
    head.net[-1].weight.data.normal_(0.0, 0.5)
    assert head.net[0].in_features == 16 + 44
    p, f, p_lo, p_hi, f_max, _ = _state(n=64)
    full_state = torch.cat((p, f, p_lo, p_hi, f_max, torch.zeros_like(p)), dim=-1)
    state = full_state.float()
    latent = torch.randn(64, 16)
    logits = head.logits(latent, state)
    torch.testing.assert_close(logits, head.net(torch.cat((latent, bounded(state[:, :44] / FEATURE_SCALE)), dim=-1)),
                               rtol=0, atol=0)
    bounds_moved = state.clone()
    bounds_moved[:, 44:] = torch.randn(64, 88) * 10.0
    assert torch.equal(head.logits(latent, bounds_moved), logits)
    p_moved = state.clone()
    p_moved[:, :22] += 3.0
    f_moved = state.clone()
    f_moved[:, 22:44] += 1.0
    assert not torch.allclose(head.logits(latent, p_moved), logits)
    assert not torch.allclose(head.logits(latent, f_moved), logits)
    # The split: the ownership formula of the first five features.
    net, load = torch.randn(64, 22, dtype=torch.float64), torch.rand(64, 22, dtype=torch.float64)
    state = full_state
    # The net drive is the clipped net latent (12-11).
    reference = ownership_split(load, net.clamp(-1.0, 1.0), p, f, p_lo, p_hi, f_max)
    for command, expected in zip(split_commands(net, load, state), reference):
        torch.testing.assert_close(command, expected, rtol=0, atol=0)
    for block in range(2, 5):
        changed = state.clone()
        changed[:, 22 * block:22 * (block + 1)] *= 0.25
        assert any(not torch.equal(command, expected)
                   for command, expected in zip(split_commands(net, load, changed), reference)), block
    reading_moved = state.clone()
    reading_moved[:, 110:] = torch.randn(64, 22, dtype=torch.float64)
    for command, expected in zip(split_commands(net, load, reading_moved), reference):
        assert torch.equal(command, expected)

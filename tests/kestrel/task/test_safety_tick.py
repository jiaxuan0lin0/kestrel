"""The fused safety tick (task/safety/safety_tick.py) against the separate readers it replaces, tick by tick:
core's torch table part with the stage's object kernel (ContactSafetyState.update), the table force cost's and the
start window's kernels and the first-contact rule, on random rows with contact faults, non-finite and negative forces,
both table backstops, resets and control-step boundaries; and the first-contact rule's fault cases."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.task.safety.object_safety import KestrelContactSafety
from manipulation.tasks.kestrel.task.safety.safety_tick import SafetyTick
from manipulation.tasks.kestrel.task.state.start_window import StartWindowLog
from manipulation.tasks.kestrel.task.safety.table_force_cost import TableForceExcess

N, HAND, ARM, TICKS, PER_STEP, WINDOW, TOUCH_N = 64, 6, 3, 32, 4, 6, 1.0
# The held-up starts' short window (check tick, support / free runs), physics bins and SAPG blocks.
HELD = dict(check_ticks=4, run_ticks=2, bins=3, blocks=2)
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

# Bit for bit: everything but core's table sum (a torch row reduction, its own order) and its EMA (torch.lerp, a fused
# multiply-add), within a few float32 ulps; and the start window's float64 atomics (their order).
EXACT = {
    "safety": ("table_peak_force_n", "object_peak_force_n", "step_table_force_max_n", "step_object_force_max_n",
               "table_contact_events", "table_sustained_force_steps", "object_sustained_force_steps",
               "_table_was_contacting", "severe_table_collision_latched", "excessive_object_contact_latched",
               "table_contact_duration_s", "table_trigger_seen", "old_object_trigger_seen", "object_trigger_counts",
               "object_trigger_bodies", "table_trigger_counts", "table_trigger_bodies", "hand_object_peak_n",
               "object_force_ema_n", "cumulative_object_force_cost"),
    "excess": ("step_excess", "_log"),
    "window": ("ticks", "kind", "base", "peaks"),
}
ROUNDED = ("cumulative_table_cost", "table_excess_impulse_n_s", "table_force_ema_n")


def _sensing(device):
    return SimpleNamespace(hand_force_n=torch.zeros(N, HAND, 2, device=device),
                           contact_fault=torch.zeros(N, 2, dtype=torch.bool, device=device),
                           arm_table_n=torch.zeros(N, ARM, device=device),
                           arm_object_total_n=torch.zeros(N, device=device),
                           object_table_force_n=torch.zeros(N, device=device),
                           _safety_force_n=torch.zeros(N, HAND, 2, device=device))


def _parts(sensing, device, ema: bool):
    hand = tuple(f"hand{i}" for i in range(HAND))
    safety = KestrelContactSafety(
        hand_body_names=hand, table_body_names=hand + tuple(f"arm{i}" for i in range(ARM)),
        arm_object_total=sensing.arm_object_total_n, backstop_force_n=100.0, backstop_ema_alpha=0.1, soft_force_n=25.0,
        soft_cost_rate=0.05, soft_max_cost_rate=3.0, num_envs=N, device=device, physics_dt=1.0 / 240.0,
        hand_table_allowance_n=5.0, hand_table_duration_cost_rate=0.0 if ema else 0.5,
        hand_table_excess_force_cost_rate=0.0 if ema else 0.05, hand_table_max_cost_rate=3.0,
        hand_table_sustained_limit_n=25.0, sustained_limit_window_steps=3, hand_table_instant_limit_n=45.0,
        hand_object_instant_limit_n=45.0, hand_object_sustained_limit_n=25.0,
        table_force_ema_limit_n=100.0 if ema else None, table_force_ema_alpha=0.1)
    excess = TableForceExcess(N, device, 20.0, PER_STEP, 45.0)
    window = StartWindowLog(N, device, window_ticks=WINDOW, table_limit_n=5.0, gravity=-9.81, **HELD)
    first = torch.zeros(N, dtype=torch.bool, device=device)
    return SimpleNamespace(safety=safety, excess=excess, window=window, first=first)


def _separate(sensing, p, pose, mass):
    """The tick as the readers ran before the fusion (task_state._safety_partner_forces, core's update with the
    stage's _update_object, task_state._after_partner_forces)."""
    forces = torch.where(sensing.contact_fault[:, None, :], torch.full_like(sensing.hand_force_n, math.inf),
                         sensing.hand_force_n)
    obj, table = forces[..., 0], forces[..., 1]
    table_all = torch.cat((table, sensing.arm_table_n), dim=1)
    p.excess.sample(table_all)
    obj_all = torch.cat((obj, torch.zeros_like(sensing.arm_table_n)), dim=1)
    p.safety.update(table_all, obj_all)
    touched = (torch.isfinite(obj) & (obj >= TOUCH_N)).any(dim=1)
    table_touched = p.safety.current_table_contacting & torch.isfinite(table_all).all(dim=1)
    p.first |= touched | table_touched
    p.window.tick(table_all, obj_all, pose, mass, p.safety.severe_table_collision_latched,
                  p.safety.excessive_object_contact_latched, sensing.object_table_force_n, sensing.arm_object_total_n,
                  TOUCH_N)
    return table, obj


def _rows(generator, device):
    """A tick's sensing rows: per row a force scale (0, contact, overload), contact faults, a few NaN, +-inf and
    negative forces (the sanitisation), arm table forces and the arm's summed object force."""
    def scaled(*shape):
        scale = torch.tensor([0.0, 4.0, 30.0, 80.0], device=device)
        pick = torch.randint(0, 4, shape, generator=generator, device=device)
        return torch.rand(*shape, generator=generator, device=device) * scale[pick]

    hand = scaled(N, HAND, 2)
    special = torch.rand(N, HAND, 2, generator=generator, device=device)
    hand = torch.where(special < 0.01, math.nan, hand)
    hand = torch.where((special >= 0.01) & (special < 0.02), math.inf, hand)
    hand = torch.where((special >= 0.02) & (special < 0.03), -math.inf, hand)
    hand = torch.where((special >= 0.03) & (special < 0.05), -hand, hand)
    fault = torch.rand(N, 2, generator=generator, device=device) < 0.08
    return hand, fault, scaled(N, ARM), scaled(N)


def _assert_states(new, old, label):
    for part, names in EXACT.items():
        for name in names:
            a, b = getattr(getattr(new, part), name), getattr(getattr(old, part), name)
            torch.testing.assert_close(a, b, rtol=0.0, atol=0.0, equal_nan=True, msg=lambda m: f"{label} {name}: {m}")
    for name in ROUNDED:
        torch.testing.assert_close(getattr(new.safety, name), getattr(old.safety, name), rtol=1.0e-5, atol=1.0e-5,
                                   msg=lambda m: f"{label} {name}: {m}")
    torch.testing.assert_close(new.window.totals, old.window.totals, rtol=1.0e-12, atol=1.0e-12)
    assert torch.equal(new.window.held, old.window.held), label
    assert torch.equal(new.window.held_totals, old.window.held_totals), label  # integer counts
    assert torch.equal(new.first, old.first), label
    assert new.excess.log_ticks == old.excess.log_ticks and new.safety._ticks == old.safety._ticks


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ema", [True, False], ids=["ema_backstop", "per_body_rules"])
def test_the_fused_tick_equals_the_separate_readers(device, ema):
    generator = torch.Generator(device=device).manual_seed(7 if ema else 11)
    sensing = _sensing(device)
    new, old = _parts(sensing, device, ema), _parts(sensing, device, ema)
    fused = SafetyTick(sensing, new.safety, new.excess, new.window, new.first, TOUCH_N)
    # The object's pose as a strided view (a column block of a wider buffer) and its masses.
    wide = torch.zeros(N, 10, device=device)
    wide[:, 6] = 1.0
    pose = wide[:, :7]
    mass = 0.05 + 0.45 * torch.rand(N, 1, generator=generator, device=device)
    kinds = torch.randint(0, 3, (N,), generator=generator, device=device, dtype=torch.int64)
    pool = torch.zeros(N, dtype=torch.int64, device=device)
    pool[:3] = 1
    held_up = torch.rand(N, generator=generator, device=device) < 0.6
    bins = torch.randint(0, HELD["bins"], (N,), generator=generator, device=device, dtype=torch.int64)
    blocks = torch.randint(0, HELD["blocks"], (N,), generator=generator, device=device, dtype=torch.int64)
    some = torch.arange(0, N, 5, device=device)
    for tick in range(TICKS):
        if tick in (0, 2, 13):  # tick 2: before the held-up check
            ids = slice(None) if tick == 0 else some
            for p in (new, old):
                p.window.reset(ids, kinds, pool, pose, mass, p.safety.severe_table_collision_latched,
                               p.safety.excessive_object_contact_latched, held_up, bins, blocks)
                p.safety.reset(None if tick == 0 else ids)
                p.first[ids] = False
        if tick % PER_STEP == 0:
            for p in (new, old):
                p.safety.begin_control_step()
                p.excess.begin_control_step()
        hand, fault, arm_table, arm_object = _rows(generator, device)
        sensing.hand_force_n.copy_(hand)
        sensing.contact_fault.copy_(fault)
        sensing.arm_table_n.copy_(arm_table)
        sensing.arm_object_total_n.copy_(arm_object)
        # The object-table force: about the weight (0.5 - 5 N) or nothing, a few non-finite (a faulted table partner).
        support = torch.rand(N, generator=generator, device=device)
        sensing.object_table_force_n.copy_(torch.where(support < 0.5, 5.0 * support, 0.0))
        sensing.object_table_force_n[support > 0.97] = math.inf
        wide[:, :3] += 0.004 * torch.randn(N, 3, generator=generator, device=device)
        wide[:, 3:7] = torch.nn.functional.normalize(
            wide[:, 3:7] + 0.03 * torch.randn(N, 4, generator=generator, device=device), dim=1)
        table, obj = fused(pose, mass)
        table_old, obj_old = _separate(sensing, old, pose, mass)
        torch.testing.assert_close(table, table_old, rtol=0.0, atol=0.0, equal_nan=True)
        torch.testing.assert_close(obj, obj_old, rtol=0.0, atol=0.0, equal_nan=True)
        _assert_states(new, old, f"tick {tick}")
    # The inputs reach every branch: both latches, the triggers, closed windows and first contacts.
    for p in (new, old):
        assert p.safety.severe_table_collision_latched.any() and p.safety.excessive_object_contact_latched.any()
        assert p.safety.object_trigger_counts.sum() > 0 and p.safety.table_trigger_counts.sum() > 0
        assert p.window.totals[:, 0].sum() > 0 and p.first.any()
        # Held-up, not-held and ended-before-check counts.
        assert (p.window.held_totals[..., 1:].sum((0, 1)) > 0).all()


@pytest.mark.parametrize("device", DEVICES)
def test_a_faulted_reading_is_no_first_contact(device):
    """first_contact_latched takes a measured touch only: an object row of a faulted partner (its force above the
    touch force) or a faulted table row (the safety's table contact reads it as its instant force and latches) is a
    contact fault, not a contact."""
    sensing = _sensing(device)
    p = _parts(sensing, device, ema=True)
    fused = SafetyTick(sensing, p.safety, p.excess, p.window, p.first, TOUCH_N)
    pose = torch.zeros(N, 7, device=device)
    pose[:, 6] = 1.0
    mass = torch.full((N, 1), 0.2, device=device)
    sensing.hand_force_n[0, 1, 0] = 10.0
    sensing.contact_fault[0, 0] = True
    sensing.contact_fault[1, 1] = True
    table, obj = fused(pose, mass)
    assert math.isinf(obj[0, 1]) and math.isinf(table[1, 0])
    assert p.first[:2].tolist() == [False, False]
    assert p.safety.current_table_contacting[:2].tolist() == [False, True]
    assert p.safety.excessive_object_contact_latched[:2].tolist() == [True, False]
    assert p.safety.severe_table_collision_latched[:2].tolist() == [False, True]
    sensing.contact_fault[0, 0] = False
    sensing.hand_force_n[0, 1, 0] = TOUCH_N
    fused(pose, mass)
    assert p.first[:2].tolist() == [True, False]
    assert not p.first[2:].any()

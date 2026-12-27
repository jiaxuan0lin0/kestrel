"""Object mass per environment in its object's range (core/scene/object_density.py): the startup draw gives every
environment a mass place u ~ U[0, 1) and its object the mass m_lo + (m_hi - m_lo) u, uniform in [m_lo, m_hi] (user
12-15) (m_hi = min(2700 V, 0.5 kg), m_lo = min(300 V, m_hi / 3)), the density mass / V and the inertia of the same mass
(the object's authored inertia per unit mass x the mass), for objects of different volumes, a scaled one among them; a
reset's object swap recomputes the mass for the new object from the same place (``refresh``); a continuation-pool
restore's record and playback rebuild the inertia from the authored values; the critic's physics context reads the
density."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.core.scene import physics_draws
from manipulation.tasks.kestrel.core.scene.object_density import (
    LOG_UNIFORM_MASS,
    TRAINING_DENSITY_RANGE_KG_M3,
    TRAINING_OBJECT_MASS_MAX_KG,
    UNIFORM_MASS,
    ObjectDensityRandomization,
    mass_at_place,
    object_density,
    object_density_event,
    place_of_mass,
)
from manipulation.tasks.kestrel.core.scene.physics_context import PhysicsContextObservation


class _Object:
    """A rigid object view holding (N, 1) masses and (N, 1, 9) inertias, applying the index writes."""

    def __init__(self, masses, inertias):
        self.data = SimpleNamespace(body_mass=SimpleNamespace(torch=masses), body_inertia=SimpleNamespace(torch=inertias))

    def set_masses_index(self, *, masses, body_ids, env_ids):
        self.data.body_mass.torch[env_ids.long(), 0] = masses[:, 0]

    def set_inertias_index(self, *, inertias, body_ids, env_ids):
        self.data.body_inertia.torch[env_ids.long(), 0] = inertias[:, 0]


def _authored(volume):
    """Per object: the authored mass (min(450 V, 0.5 kg)) and an authored inertia (a symmetric positive tensor with
    off-diagonal terms, per unit mass ~1e-4 m^2) times it."""
    mass = torch.clamp(450.0 * volume, max=0.5)
    shape = torch.rand(len(volume), 3, 3)
    per_mass = (shape @ shape.transpose(1, 2) + 0.1 * torch.eye(3)) * 1e-4
    return mass, per_mass * mass[:, None, None]


def _range(volume):
    low, high = TRAINING_DENSITY_RANGE_KG_M3
    m_hi = torch.clamp(high * volume, max=0.5)
    return torch.minimum(low * volume, m_hi / 3.0), m_hi


def _draw(monkeypatch, volume, n, *, props_mass=None):
    env_object = torch.arange(n) % len(volume)
    mass, inertia = _authored(volume)
    if props_mass is not None:
        inertia = inertia / mass[:, None, None] * props_mass[:, None, None]
        mass = props_mass
    catalog = SimpleNamespace(volume_m3=volume, mass_kg=mass, inertia_kg_m2=inertia, env_object_index=env_object)
    monkeypatch.setattr("manipulation.tasks.kestrel.core.scene.object_catalog.object_catalog",
                        lambda env: catalog)
    # No Newton solver here: the model-update graphs are not bound.
    monkeypatch.setattr(physics_draws, "graph_model_updates", lambda sim: None)
    # The spawn: the authored values.
    obj = _Object(mass[env_object].unsqueeze(-1).clone(), inertia[env_object].reshape(n, 1, 9).clone())
    env = SimpleNamespace(num_envs=n, device="cpu", scene={"object": obj}, sim=None)
    cfg = object_density_event()
    if props_mass is not None:
        # The published basic sets (core/env_cfg._configure_basic_inputs).
        cfg.params["use_props_mass"] = True
    term = ObjectDensityRandomization(cfg, env)
    term(env, None, **cfg.params)
    return term, env, obj, env_object, catalog


def test_the_mass_sets_the_density_and_the_inertia_of_the_same_solid(monkeypatch):
    torch.manual_seed(0)
    n = 3000
    # Three objects: a unit-scale one, the same mesh at scale 0.5 (volume x 0.125) and another shape.
    unit_volume = 3.6e-4
    volume = torch.tensor([unit_volume, unit_volume * 0.5 ** 3, 2.16e-4])
    term, env, obj, env_object, catalog = _draw(monkeypatch, volume, n)
    mass = obj.data.body_mass.torch[:, 0]
    assert torch.equal(mass, term.mass) and torch.equal(object_density(env), mass / volume[env_object])
    # The same solid's inertia: the authored inertia per unit mass times the new mass.
    per_mass = (catalog.inertia_kg_m2 / catalog.mass_kg[:, None, None]).reshape(-1, 9)
    torch.testing.assert_close(obj.data.body_inertia.torch[:, 0], per_mass[env_object] * mass[:, None])
    assert not torch.allclose(mass, catalog.mass_kg[env_object])
    # The critic's physics context: log(density / 900 kg/m^3), then the log friction factors (none here).
    same = term.density.new_full((n,), 1000.0)
    term.density.copy_(same)
    context = PhysicsContextObservation.__call__(SimpleNamespace(_context=None), SimpleNamespace(
        num_envs=n, device="cpu", _object_density=term, _friction_randomization=None))
    torch.testing.assert_close(context[:, 0], torch.log(same / 900.0))
    assert not bool(context[:, 1:].any())


def test_each_objects_mass_is_uniform_in_its_range(monkeypatch):
    """User 11-20: m_hi = min(2700 V, 0.5 kg), m_lo = min(300 V, m_hi / 3); no environment's mass outside its object's
    range, each object's mass uniform in it (user 12-15)."""
    torch.manual_seed(1)
    n = 80000
    # A small object (m_hi = 2700 V, m_lo = 300 V), a 1 L and a 1.51 L one (m_hi = 0.5 kg; the largest also m_lo =
    # m_hi / 3 < 300 V) and a 0.4 L one (m_hi = 0.5 kg, m_lo = 300 V).
    volume = torch.tensor([1.0e-4, 1.0e-3, 1.5118e-3, 4.0e-4])
    term, _, obj, env_object, _ = _draw(monkeypatch, volume, n)
    assert term.max_object_mass_kg == TRAINING_OBJECT_MASS_MAX_KG == 0.5
    mass = obj.data.body_mass.torch[:, 0]
    lows, highs = _range(volume)
    for k in range(len(volume)):
        m_lo, m_hi = float(lows[k]), float(highs[k])
        drawn = mass[env_object == k].double()
        assert float(drawn.min()) >= m_lo * (1 - 1e-6) and float(drawn.max()) <= m_hi * (1 + 1e-6)
        # Uniform on [m_lo, m_hi]: the normalized mass against U[0, 1] (Kolmogorov-Smirnov distance; 20000 draws:
        # 0.0115 at the 1 % level), reaching both ends.
        u = ((drawn - m_lo) / (m_hi - m_lo)).sort().values
        ks = torch.maximum((torch.arange(1, len(u) + 1, dtype=torch.float64) / len(u) - u).abs(),
                           (u - torch.arange(len(u), dtype=torch.float64) / len(u)).abs()).max()
        assert float(ks) < 0.0115 and float(u.min()) < 1e-3 and float(u.max()) > 1 - 1e-3
    assert float(mass.max()) <= TRAINING_OBJECT_MASS_MAX_KG


def test_an_object_swap_takes_the_new_objects_mass_at_the_same_place(monkeypatch):
    """A reset's object swap (the catalog's live index changed, then ``refresh``): the swapped environments' mass is the
    same place in the NEW object's range, their inertia its authored inertia per unit mass x that mass, their density
    over its volume; the others and every place unchanged."""
    torch.manual_seed(3)
    volume = torch.tensor([1.0e-4, 1.0e-3, 1.5118e-3, 4.0e-4])
    n = 16
    term, env, obj, env_object, catalog = _draw(monkeypatch, volume, n)
    per_mass = (catalog.inertia_kg_m2 / catalog.mass_kg[:, None, None]).reshape(-1, 9)
    place, before = term.place.clone(), term.mass.clone()
    ids = torch.tensor([1, 6, 11])
    catalog.env_object_index[ids] = torch.tensor([2, 3, 0])
    term.refresh(ids)
    objects = catalog.env_object_index
    lows, highs = _range(volume)
    expected = (lows[objects].double() + (highs[objects] - lows[objects]).double() * place).float()
    torch.testing.assert_close(term.mass[ids], expected[ids])
    assert torch.equal(term.place, place)
    rest = torch.ones(n, dtype=torch.bool)
    rest[ids] = False
    assert torch.equal(term.mass[rest], before[rest])
    assert torch.equal(obj.data.body_mass.torch[:, 0], term.mass)
    torch.testing.assert_close(obj.data.body_inertia.torch[:, 0], per_mass[objects] * term.mass[:, None])
    torch.testing.assert_close(term.density, term.mass / volume[objects])


def test_basic_prop_masses_are_log_uniform_from_half_to_twice_capped(monkeypatch):
    """The published basic sets (main 12-19): the authored prop mass m sets [m / 2, min(2 m, 0.5 kg)], drawn
    log-uniformly (m_lo (m_hi / m_lo)^u); an object swap keeps the place, so the new object's mass is the same quantile
    of its own range."""
    torch.manual_seed(4)
    n = 80000
    volume = torch.tensor([1.0e-4, 1.0e-3, 1.5118e-3, 4.0e-4])
    # A light prop, one whose doubled mass passes the 0.5 kg cap, one at the cap and a mid one.
    props = torch.tensor([0.05, 0.3127254, 0.5, 0.12])
    term, _, obj, env_object, catalog = _draw(monkeypatch, volume, n, props_mass=props)
    mass = obj.data.body_mass.torch[:, 0].double()
    lows, highs = 0.5 * props.double(), torch.clamp(2.0 * props.double(), max=0.5)
    for k in range(len(props)):
        drawn = mass[env_object == k]
        m_lo, m_hi = float(lows[k]), float(highs[k])
        assert float(drawn.min()) >= m_lo * (1 - 1e-6) and float(drawn.max()) <= m_hi * (1 + 1e-6)
        # Log-uniform: log(m / m_lo) / log(m_hi / m_lo) against U[0, 1] (KS distance, 20000 draws, 1 % level).
        u = (torch.log(drawn / m_lo) / math.log(m_hi / m_lo)).sort().values
        ks = torch.maximum((torch.arange(1, len(u) + 1, dtype=torch.float64) / len(u) - u).abs(),
                           (u - torch.arange(len(u), dtype=torch.float64) / len(u)).abs()).max()
        assert float(ks) < 0.0115
    ids = torch.tensor([1, 6, 11])
    place = term.place.clone()
    catalog.env_object_index[ids] = torch.tensor([2, 3, 0])
    term.refresh(ids)
    objects = catalog.env_object_index[ids]
    expected = (lows[objects] * (highs[objects] / lows[objects]) ** place[ids]).float()
    torch.testing.assert_close(term.mass[ids], expected)


def test_a_drawn_mass_comes_back_to_its_place_under_both_rules(monkeypatch):
    """One mapping each way (12-20): place -> mass (the draw) -> place (place_of, the start bins' u) returns the drawn
    place within float32 rounding, for the volume rule's uniform draw and the basic props' log-uniform draw; masses
    at or past the range ends map to 0 and 1."""
    torch.manual_seed(5)
    n = 4000
    volume = torch.tensor([1.0e-4, 1.0e-3, 1.5118e-3, 4.0e-4])
    for props in (None, torch.tensor([0.05, 0.3127254, 0.5, 0.12])):
        term, _, _, env_object, _ = _draw(monkeypatch, volume, n, props_mass=props)
        assert term.distribution == (UNIFORM_MASS if props is None else LOG_UNIFORM_MASS)
        place = term.place_of(term.mass, env_object)
        assert place.dtype == torch.float64
        assert float((place - term.place).abs().max()) < 1e-6
        low, high = term._tables[3].double(), term._tables[4].double()
        for k in range(len(volume)):
            m = torch.tensor([float(low[k]) * 0.99, float(low[k]), float(high[k]), float(high[k]) * 1.01],
                             dtype=torch.float64)
            u = place_of_mass(m, low[k].expand(4), high[k].expand(4), term.distribution)
            assert u.tolist() == pytest.approx([0.0, 0.0, 1.0, 1.0], abs=1e-12)
    # The functions alone, in float64: exact inverses; an unknown distribution is refused.
    u = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    low, high = torch.full_like(u, 0.02), torch.full_like(u, 0.35)
    for distribution in (UNIFORM_MASS, LOG_UNIFORM_MASS):
        torch.testing.assert_close(place_of_mass(mass_at_place(u, low, high, distribution), low, high, distribution), u,
                                   rtol=0.0, atol=1e-12)
    with pytest.raises(ValueError, match="Unknown object mass distribution"):
        place_of_mass(low, low, high, "normal")


def test_the_start_bins_read_the_randomizations_own_place(monkeypatch):
    """ArmMountedResetMixin._native_start_bins (core/mdp/arm_reset.py): an environment's physics bin from its own mass
    place - the basic log-uniform draw's place, not a uniform reading of the mass - and its friction factors."""
    from manipulation.physics.newton.pair_friction import PairFrictionCfg
    from manipulation.tasks.kestrel.core.mdp.arm_reset import ArmMountedResetMixin
    from manipulation.tasks.kestrel.core.mdp.arm_starts import feedforward_metadata
    from manipulation.tasks.kestrel.core.mdp.start_bins import native_start_bins, start_bin_spec
    from manipulation.tasks.kestrel.core.scene.friction import (CLASS_SURFACE, SURFACES,
                                                                 TRAINING_FRICTION_RANGES)
    from manipulation.tasks.kestrel.core.scene.object_density import object_density_contract

    torch.manual_seed(6)
    n = 3000
    volume = torch.tensor([1.0e-4, 1.0e-3, 4.0e-4])
    term, env, _, env_object, catalog = _draw(monkeypatch, volume, n, props_mass=torch.tensor([0.05, 0.3, 0.12]))
    contract = object_density_contract(SimpleNamespace(events=SimpleNamespace(object_density=term.cfg)))
    spec = start_bin_spec(feedforward_metadata(contract), PairFrictionCfg().class_mu, contract,
                          TRAINING_FRICTION_RANGES, CLASS_SURFACE)
    factors = 0.5 + torch.rand(n, len(SURFACES), dtype=torch.float64)
    env._object_density = term
    env._friction_randomization = SimpleNamespace(draw_fields={"factors": factors})
    reset = SimpleNamespace(_env=env, _object_catalog=catalog, _start_bin_spec=spec,
                            native_start_bin=torch.full((n,), -1, dtype=torch.int64))
    ids = torch.arange(n)
    bins = ArmMountedResetMixin._native_start_bins(reset, ids)
    expected = native_start_bins(term.place, factors, spec)
    # Places within float32 rounding of an edge may fall either side.
    edge = torch.stack([(term.place - e).abs() for e in (1.0 / 3.0, 2.0 / 3.0)]).min(0).values < 1e-6
    assert torch.equal(bins[~edge], expected[~edge]) and torch.equal(reset.native_start_bin, bins)
    # A uniform reading of the log-uniform masses would put many environments in another mass bin.
    low, high = term._tables[3].double()[env_object], term._tables[4].double()[env_object]
    uniform = native_start_bins(((term.mass.double() - low) / (high - low)).clamp(0, 1), factors, spec)
    assert int((uniform != expected).sum()) > n // 10


def test_a_restore_and_playback_rebuild_the_inertia_from_the_authored_values(monkeypatch):
    """A continuation-pool restore sets the mass record and ``write`` puts the authored inertia per unit mass x it into
    the model; playback sets every environment's authored mass and inertia - inside its object's training range (the
    0.5 kg cap is the authored masses' cap too) - and keeps them through a later swap."""
    torch.manual_seed(2)
    volume = torch.tensor([1.0e-4, 1.0e-3, 1.5118e-3, 4.0e-4])
    term, env, obj, env_object, catalog = _draw(monkeypatch, volume, 8)
    per_mass = (catalog.inertia_kg_m2 / catalog.mass_kg[:, None, None]).reshape(-1, 9)
    ids = torch.tensor([1, 6])
    term.mass[ids] = torch.tensor([0.123, 0.0456])
    term.write(ids)
    torch.testing.assert_close(obj.data.body_mass.torch[ids, 0], term.mass[ids])
    torch.testing.assert_close(obj.data.body_inertia.torch[ids, 0], per_mass[env_object[ids]] * term.mass[ids, None])
    torch.testing.assert_close(term.density[ids], term.mass[ids] / volume[env_object[ids]])
    term.restore_nominal(env)
    assert torch.equal(term.mass, obj.data.body_mass.torch[:, 0])
    torch.testing.assert_close(term.mass, catalog.mass_kg[env_object])
    torch.testing.assert_close(obj.data.body_inertia.torch[:, 0], catalog.inertia_kg_m2[env_object].reshape(-1, 9))
    torch.testing.assert_close(term.density, term.mass / volume[env_object])
    assert float(catalog.mass_kg.max()) == TRAINING_OBJECT_MASS_MAX_KG
    catalog.env_object_index[ids] = torch.tensor([3, 2])
    term.refresh(ids)
    torch.testing.assert_close(term.mass[ids], catalog.mass_kg[torch.tensor([3, 2])])

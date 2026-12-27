"""The held-up near starts' physics cells (core/mdp/start_bins.py, arm start table v8, user 12-18): an environment's cell
from its mass place and friction factors (every bin closed at its left end, g the smallest material-weighted pair
factor), the cells' middle points the filter holds at (the median of each bin under the training's randomization), and
the table record that binds a table to the randomization it was filtered with."""
import numpy as np
import pytest
import torch

from manipulation.physics.newton.contact_materials import SurfaceClass
from manipulation.physics.newton.pair_friction import PairFrictionCfg
from manipulation.tasks.kestrel.core.mdp import start_bins as sb
from manipulation.tasks.kestrel.core.mdp.arm_starts import feedforward_metadata
from manipulation.tasks.kestrel.core.scene import object_density as od
from manipulation.tasks.kestrel.core.scene.friction import (CLASS_SURFACE, SURFACES,
                                                             TRAINING_FRICTION_RANGES)


def _spec(ranges=TRAINING_FRICTION_RANGES, class_mu=None):
    record = feedforward_metadata(od.target_set_mass_contract(False))
    return sb.start_bin_spec(record, class_mu or PairFrictionCfg().class_mu, record["start_bins"]["mass_range"],
                             ranges, CLASS_SURFACE)


def _factors(**surface):
    """(1, surfaces) factors in SURFACES order, 1 where not given."""
    return torch.tensor([[surface.get(s, 1.0) for s in SURFACES]], dtype=torch.float64)


def test_a_value_on_an_edge_falls_in_the_upper_bin_and_g_is_the_smallest_weighted_pair_factor():
    spec = _spec()
    mu = PairFrictionCfg().class_mu
    # Every g surface at the value: g is the value (exactly at 1). On an inner edge: the upper bin; below: the lower.
    for u, g, cell in ((1.0 / 3.0, 1.0, 5), (np.nextafter(1.0 / 3.0, 0.0), 1.0 - 1e-9, 1), (2.0 / 3.0, 0.75 + 1e-9, 7),
                       (0.0, 0.75 - 1e-9, 0), (0.5, 0.5, 3), (1.0, 2.0, 8)):
        f = _factors(hand_pad=g, hand_shell=g, object=g)
        assert sb.native_start_bins(torch.tensor([u], dtype=torch.float64), f, spec).tolist() == [cell]
    # Mixed factors: g = min over (pad, object), (skin, object), (metal, object) of (m_a f_a + m_b f_b) / (m_a + m_b);
    # the table factor plays no part.
    pad, shell, obj = 1.8, 0.6, 1.1
    m_o = mu[SurfaceClass.OBJECT]
    expected = min((mu[c] * f + m_o * obj) / (mu[c] + m_o)
                   for c, f in ((SurfaceClass.PAD, pad), (SurfaceClass.SKIN, shell), (SurfaceClass.METAL, shell)))
    for table in (0.5, 2.0):
        g = sb.friction_scalar(_factors(hand_pad=pad, hand_shell=shell, object=obj, table=table), spec)
        assert g.item() == pytest.approx(expected, abs=1e-12)


def test_the_middle_points_are_each_bins_median_under_the_training_randomization():
    """The stored medians equal the numeric integration for the running materials and ranges (to their 4 decimals),
    and a Monte Carlo of the training's draws through the environment's own g (friction_scalar) agrees per bin."""
    medians = sb.friction_bin_medians(PairFrictionCfg().class_mu, TRAINING_FRICTION_RANGES, CLASS_SURFACE)
    assert np.allclose(medians, sb.FRICTION_MEDIANS_G, rtol=0.0, atol=5e-5)
    gen = torch.Generator().manual_seed(0)
    lo = torch.tensor([TRAINING_FRICTION_RANGES[s][0] for s in SURFACES], dtype=torch.float64)
    hi = torch.tensor([TRAINING_FRICTION_RANGES[s][1] for s in SURFACES], dtype=torch.float64)
    draws = lo + (hi - lo) * torch.rand((2_000_000, len(SURFACES)), generator=gen, dtype=torch.float64)
    g = sb.friction_scalar(draws, _spec())
    edges = (-np.inf,) + sb.FRICTION_EDGES_G + (np.inf,)
    for b in range(sb.FRICTION_BINS):
        inside = g[(g >= edges[b]) & (g < edges[b + 1])]
        assert inside.median().item() == pytest.approx(sb.FRICTION_MEDIANS_G[b], abs=1e-3)
    assert sb.MASS_MEDIANS_U == pytest.approx([(a + b) / 2 for a, b in zip((0.0,) + sb.MASS_EDGES_U,
                                                                             sb.MASS_EDGES_U + (1.0,))])


def test_a_table_filtered_under_another_randomization_is_refused():
    """The record binds the table to the materials, the friction ranges and the mass model; the key order of the
    running ranges does not matter, a missing or extra surface is refused."""
    _spec(dict(reversed(list(TRAINING_FRICTION_RANGES.items()))))
    other = dict(TRAINING_FRICTION_RANGES, hand_pad=(0.6, 2.0))
    with pytest.raises(ValueError, match="differ from the running randomization"):
        _spec(other)
    mu = dict(PairFrictionCfg().class_mu)
    mu[SurfaceClass.PAD] = mu[SurfaceClass.PAD] + 0.1
    with pytest.raises(ValueError, match="differ from the running randomization"):
        _spec(class_mu=mu)
    with pytest.raises(ValueError, match="exactly the surfaces"):
        _spec({s: r for s, r in TRAINING_FRICTION_RANGES.items() if s != "table"})


def _run_contract(props_mass: bool) -> dict:
    """The running configuration's mass contract (object_density_contract), as ArmMountedResetMixin reads it."""
    from types import SimpleNamespace

    event = od.object_density_event()
    if props_mass:
        event.params["use_props_mass"] = True  # core/env_cfg._configure_basic_inputs on a published basic set
    return od.object_density_contract(SimpleNamespace(events=SimpleNamespace(object_density=event)))


def test_a_basic_table_binds_the_log_uniform_prop_model_and_an_old_table_keeps_the_volume_rule():
    """12-20: a published basic set's table records the prop-mass model (props base, x [0.5, 2], 0.5 kg cap,
    log-uniform; its place ln(m / m_lo) / ln(m_hi / m_lo)) and the training on that set accepts it; a table of any other
    set records the volume rule's uniform model exactly as the v8 tables before (so they load unchanged); each is refused
    under the other model."""
    mu = PairFrictionCfg().class_mu
    basic = feedforward_metadata(od.target_set_mass_contract(True))
    assert basic["start_bins"]["mass_range"] == {"mass_range": "train200_v3_props_base", "multipliers": [0.5, 2.0],
                                                    "max_object_mass_kg": 0.5,
                                                    "distribution": "log_uniform_mass_in_the_objects_range"}
    assert basic["start_bins"]["mass_u"] == "ln(m / m_lo) / ln(m_hi / m_lo) in the object's own range"
    old = feedforward_metadata(od.target_set_mass_contract(False))
    # The record every v8 table before 12-20 holds.
    assert old["start_bins"]["mass_range"] == {"density_range_kg_m3": [300.0, 2700.0], "max_object_mass_kg": 0.5,
                                               "mass_range_min_ratio": 3.0,
                                               "distribution": "uniform_mass_in_the_objects_range"}
    assert old["start_bins"]["mass_u"] == "(m - m_lo) / (m_hi - m_lo) in the object's own range"
    for record, props_mass in ((basic, True), (old, False)):
        sb.start_bin_spec(record, mu, _run_contract(props_mass), TRAINING_FRICTION_RANGES, CLASS_SURFACE)
        with pytest.raises(ValueError, match="differ from the running randomization"):
            sb.start_bin_spec(record, mu, _run_contract(not props_mass), TRAINING_FRICTION_RANGES, CLASS_SURFACE)

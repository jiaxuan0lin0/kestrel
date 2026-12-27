"""The frozen object-shape input (core/mdp/object_shape.py, shape/policy_table.py): every environment reads its current object's code
in the frame of its episode and its standardized radius, and a table that does not fit the scene is an error."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.core.mdp.object_shape import (
    ObjectShapeObservation, ObjectShapeObservationCfg, object_shape_contract, policy_shape_table, shape_object_name)
from manipulation.tasks.kestrel.core.scene.object_catalog import ObjectCatalog, dataset_object_cfgs
from manipulation.tasks.kestrel.core.sensing.object_frame import ObjectFrames
from manipulation.tasks.kestrel.core.targets.target_set import load
from manipulation.tasks.kestrel.shape.policy_table import PolicyShapeTable, load_table
from tests.kestrel.fakes import write_shape_table


def _env(path, slots, shift=0.0):
    """Four objects of a target set and a table made of their own surfaces, moved by ``shift`` radii."""
    target = load("newton_pilot100x10_v3mass")
    specs = dataset_object_cfgs(target.select(target.target_ids).objects)[:4]
    catalog = ObjectCatalog(specs, torch.as_tensor(slots), device="cpu")
    clouds = {shape_object_name(spec.usd_path): points / spec.scale
              for spec, points in zip(specs, catalog.surface_points_m.double())}
    write_shape_table(path, {name: p + shift * (p - p.mean(0)).norm(dim=-1).max() / 3**0.5 for name, p in clouds.items()})
    n = len(slots)
    env = SimpleNamespace(_object_catalog=catalog, device="cpu", num_envs=n, cfg=SimpleNamespace(
        shape_table_path=str(path), observations=SimpleNamespace(object_shape=ObjectShapeObservationCfg())))
    env.sensors = SimpleNamespace(object_frame=torch.arange(n, dtype=torch.int32), object_origin_offset=torch.zeros(n, 3),
                                  object_size_factor=torch.linspace(0.9, 1.1, n))
    return env, specs


def test_rows_are_the_codes_and_radii_of_each_environments_current_object(tmp_path):
    env, specs = _env(tmp_path / "table.pt", (2, 0, 3, 3, 1))
    term = ObjectShapeObservation.__new__(ObjectShapeObservation)
    term._frames = ObjectFrames(env, env.sensors)
    table = load_table(tmp_path / "table.pt")
    rows = [table["names"].index(shape_object_name(spec.usd_path)) for spec in specs]

    def expected(slots):
        radius = torch.stack([table["radius_unit"][rows[s]] * specs[s].scale for s in slots]).float()
        size = (radius * env.sensors.object_size_factor - table["size_mean"]) / table["size_std"]
        return torch.cat((torch.stack([table["feature"][rows[s], k] for k, s in enumerate(slots)]), size[:, None]), -1)

    torch.testing.assert_close(term(env), expected((2, 0, 3, 3, 1)), rtol=0, atol=1e-5)
    # After a reset's object swap (ObjectCatalog.assign) the swapped environments read their new object.
    env._object_catalog.assign(torch.tensor([0, 4]), torch.tensor([1, 2]))
    torch.testing.assert_close(term(env), expected((1, 0, 3, 3, 2)), rtol=0, atol=1e-5)


def test_the_contract_records_the_width_and_the_frames_of_the_table(tmp_path):
    env, _ = _env(tmp_path / "table.pt", (0, 1, 2, 3))
    contract = object_shape_contract(env)
    assert (contract["frames"], contract["feature_width"], contract["width"]) == (6, 5, 6)
    assert contract["origin"] == "surface_centroid" and contract["frozen_encoder_sha256"] == "encoder"
    assert policy_shape_table(env) is policy_shape_table(env)


def test_a_table_that_does_not_fit_the_scene_is_an_error(tmp_path):
    env, _ = _env(tmp_path / "moved.pt", (0, 1), shift=0.1)
    with pytest.raises(ValueError, match="origin or radius differs"):
        policy_shape_table(env)
    with pytest.raises(ValueError, match="not_a_dataset_object.*encode them offline"):
        PolicyShapeTable(tmp_path / "moved.pt", ["not_a_dataset_object"], [0.1])

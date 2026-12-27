"""Regression checks for the versioned basic meshes and launch defaults."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from train import train
from manipulation.tasks.kestrel.core.data_root import DATA_ROOT
from manipulation.tasks.kestrel.core.targets.defaults import (
    KESTREL_TARGET_SET, NEAR_START_ROWS_FILE, NEAR_START_ROWS_PARAMETER, BASIC_DIGESTS, BASIC_HAND_TABLES, BASIC_ROOT, BASIC_TARGET_SET,
    BASIC_TARGET_POSITION_INPUT_SCALE_M,
)
from manipulation.tasks.kestrel.core.targets.target_set import load

ASSETS = Path(__file__).resolve().parents[1] / "assets/objects/basic"


def test_basic_repair_payload():
    spec = json.loads((ASSETS / "repairs.json").read_text())
    path = ASSETS / "repairs.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == spec["repairs_sha256"]
    priors = ASSETS.parents[2] / "scripts/kestrel/targets/basic_mass/mass_plan.json"
    objects = json.loads(priors.read_text())["objects"]
    changed = [key.rsplit("_s", 1)[0] for key in objects if key.rsplit("_s", 1)[0] in spec["objects"]]
    assert len(changed) == 100 and set(changed) == set(spec["objects"])
    assert sum(spec["objects"][name]["visual"] for name in changed) == 8
    with np.load(path) as patch:
        for row in spec["objects"].values():
            prefix = f"s{row['slot']:03}_"
            pieces = patch[prefix + "piece_points"]
            sizes = patch[prefix + "piece_sizes"]
            assert np.isfinite(pieces).all() and pieces.shape == (sizes.sum(), 3)
            assert np.all((sizes >= 4) & (sizes <= 64))
            assert (prefix + "visual_points" in patch) == row["visual"]
            if row["visual"]:
                assert row["pla_g"] > 0
                assert patch[prefix + "points"].shape == (2048, 3)
                vertices = patch[prefix + "visual_points"]
                faces = patch[prefix + "visual_faces"]
                assert np.isfinite(vertices).all() and 0 <= faces.min() <= faces.max() < len(vertices)


def test_objects_with_another_base_size_keep_their_number_and_get_its_mass():
    from scripts.kestrel.targets.basic.mass import BASE, BASE_SIZES, base_plan

    before, after = json.loads(BASE.read_text())["objects"], base_plan()["objects"]
    changed = {old: new for old, new in zip(before, after, strict=True) if before[old] != after[new]}
    assert list(changed) == list(json.loads(BASE_SIZES.read_text())) and sorted(after) == list(after)
    assert all(before[old]["slot"] == after[new]["slot"] for old, new in changed.items())
    assert changed["ddg_ycb_056_tennis_ball_s0.14"] == "ddg_ycb_056_tennis_ball_s0.058"
    ball = after["ddg_ycb_056_tennis_ball_s0.058"]
    assert [ball["props"][key] for key in ("min_g", "base_g", "max_g")] == [29.0, 58.0, 116.0]


def test_the_mass_plan_covers_every_size_of_an_object_and_keeps_the_mass_cap():
    from scripts.kestrel.targets.basic.mass import base_plan, sized_plan

    plan = base_plan()
    (light, a), (heavy, b) = (sorted(plan["objects"].items(), key=lambda x: x[1]["props"]["raw_g"])[i] for i in (0, -1))
    pairs = []
    for key in (light, heavy):
        name, scale = key.rsplit("_s", 1)
        pairs.append({"object_name": name, "scale": float(scale)})
        pairs.append({"object_name": name, "scale": float(np.float32(float(scale) * 1.2)), "size_factor": 1.2})
    objects = sized_plan(plan, pairs)["objects"]
    assert [obj["slot"] for obj in objects.values()] == [0, 1, 2, 3]
    larger = {name: next(o for k, o in objects.items() if k not in plan["objects"] and k.startswith(name))["props"]
              for name in (light.rsplit("_s", 1)[0], heavy.rsplit("_s", 1)[0])}
    first, last = larger.values()
    assert first["base_g"] == pytest.approx(a["props"]["base_g"] * 1.2**3, rel=1e-6)
    assert last["raw_g"] == pytest.approx(b["props"]["raw_g"] * 1.2**3, rel=1e-6)
    assert last["base_g"] == last["max_g"] == 500


@pytest.mark.parametrize("props,added", [(True, 5), (False, 0)])
def test_basic_cli_tables(monkeypatch, tmp_path, props, added):
    target = SimpleNamespace(
        path=tmp_path / "targets", derived_directory=tmp_path / "tables", has_prop_masses=props,
        asset_roots={"v3_mass": str(tmp_path)} if props else {},
    )
    monkeypatch.setattr(train, "_load_selection", lambda name, labels: (target, (4,)))
    args = SimpleNamespace(target_set=str(target.path), targets=None)
    overrides = ['env.shape_table_path="custom.pt"']
    train._target_arguments(args, overrides)
    fields = dict(item.split("=", 1) for item in overrides)
    assert len(overrides) == len(fields) == 3 + added
    assert json.loads(fields["env.shape_table_path"]) == "custom.pt"
    if props:
        assert json.loads(fields["env.point_token_table_path"]) == str(tmp_path / "point_token_table.npz")
        assert json.loads(fields["env.actions.task_state.hand_rope_sdf_path"]) == str(
            tmp_path / "object_sdf_1p5mm.npz"
        )


@pytest.fixture(scope="module")
def published_sets():
    return load(BASIC_TARGET_SET), load(KESTREL_TARGET_SET)


def test_basic_grasp_and_rest_identity(published_sets):
    base, rest = published_sets
    assert base.digest == BASIC_DIGESTS[BASIC_TARGET_SET] == rest.metadata["parent_digest"]
    assert rest.digest == BASIC_DIGESTS[KESTREL_TARGET_SET]
    assert len(base.target_ids) == 4000 and len(rest.target_ids) == 18640
    np.testing.assert_array_equal(np.bincount(base.arrays["object_slot"]), np.full(200, 20))
    with np.load(BASIC_ROOT / "target_list.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["target_id"], np.arange(900000001, 900004001))
        assert data["pass_ordered"].shape == (4000, 6)
        assert all(data[key].all() for key in ("pass_search", "pass_retest", "pass_ordered", "independent_pass"))
        assert (data["friction_factor"] == 1).all()
        assert data["squeeze_joint_torque_nm"].shape == (4000, 22)
        assert np.isfinite(data["squeeze_joint_torque_nm"]).all()
        reach = np.max(abs(data["palm_position_object_m"]), axis=-1)
        assert np.count_nonzero(reach > 0.25) == 16
        assert reach.max() <= BASIC_TARGET_POSITION_INPUT_SCALE_M == 0.50
        for target_set in (base, rest):
            ids = target_set.arrays["target_id"]
            parent = ids if target_set is base else (ids - 1) // 32
            np.testing.assert_array_equal(np.unique(parent), data["target_id"])
            rows = parent - 900000001
            for key in ("object_slot", "hand_q_rad", "palm_position_object_m", "palm_quaternion_object_xyzw"):
                source = "hand_qpos_grasp_rad" if key == "hand_q_rad" else key
                np.testing.assert_array_equal(target_set.arrays[key], data[source][rows])
        mass = np.array([o["mass_kg"] for o in base.metadata["objects"]])
        np.testing.assert_allclose(data["reference_mass_kg"], mass[data["object_slot"]])
        assert mass[69] == pytest.approx(0.312725412)


def test_basic_plans_and_startup_ranges(published_sets):
    import torch
    from scripts.kestrel.targets.basic_mass.mass_plan import basicPlan, plan_path

    for target_set in published_sets:
        records = target_set.metadata["objects"]
        keys = [o["object_key"] for o in records]
        kg = torch.tensor([o["mass_kg"] for o in records], dtype=torch.float64)
        plan = basicPlan(keys, target_set.digest, "props", "cpu")
        assert plan_path(target_set.digest) == target_set.path.with_suffix(".mass_plan.json")
        low = plan.params[:, 0].exp()
        high = plan.params.sum(1).exp()
        torch.testing.assert_close(low, 0.5 * kg)
        torch.testing.assert_close(high, (2 * kg).clamp_max(0.5))
        variants = torch.arange(200).repeat_interleave(5)
        quantiles = torch.tensor([0, 0.1, 0.5, 0.9, 1], dtype=torch.float64).repeat(200)
        draws = torch.empty(1000, dtype=torch.float32)
        plan.sample_kg(variants, quantiles, draws)
        expected = low[variants] * (high / low)[variants] ** quantiles
        torch.testing.assert_close(draws.double(), expected, rtol=0, atol=2e-8)
    with pytest.raises(ValueError, match="Wrong basic plan"):
        basicPlan(keys, target_set.digest, "props", "cpu", path=plan_path(published_sets[0].digest))


def test_kestrel_basic_defaults_and_overrides(tmp_path, published_sets):
    args = SimpleNamespace(target_set=None, targets=None)
    custom = tmp_path / "custom_way.npz"
    custom.touch()
    prefix = "env.actions.task_state."
    overrides = [f"{prefix}hand_tip_way_table_path={json.dumps(str(custom))}"]
    target_set, ids = train._target_arguments(args, overrides)
    assert target_set.digest == published_sets[1].digest and ids == target_set.target_ids
    fields = dict(arg.split("=", 1) for arg in overrides)
    assert Path(json.loads(fields["env.point_token_table_path"])) == DATA_ROOT / "objects/point_token_table.npz"
    for field, filename in BASIC_HAND_TABLES.items():
        wanted = custom if field == "hand_tip_way_table_path" else target_set.derived_directory / filename
        assert Path(json.loads(fields[prefix + field])) == wanted
    rows = json.loads(fields["env.events.reset_scene.params." + NEAR_START_ROWS_PARAMETER])
    assert Path(rows) == target_set.derived_directory / NEAR_START_ROWS_FILE
    empty = SimpleNamespace(derived_directory=tmp_path, digest=target_set.digest, has_prop_masses=True,
                            metadata=target_set.metadata,
                            asset_roots=dict.fromkeys(target_set.asset_roots, str(tmp_path)))
    missing = train._missing_basic_inputs(empty, overrides)
    assert "derived_input/arm_start_columns" in missing
    assert any(s.startswith("400 object files") for s in missing)
    assert not any("hand_tip_way_table_path" in s for s in missing)
    args.target_set = "newton_pilot100x10_restmodes"
    legacy, _ = train._target_arguments(args, [])
    assert legacy.digest != target_set.digest and train._missing_basic_inputs(legacy, []) == []


def test_kestrel_native_configuration(published_sets):
    import torch
    from manipulation.tasks.kestrel.core.env_cfg import _configure_basic_inputs
    from manipulation.tasks.kestrel.core.scene.object_density import object_density_contract, prop_mass_ranges
    from manipulation.tasks.kestrel.task.env_cfg import KestrelEnvCfg

    cfg = KestrelEnvCfg()
    assert cfg.target_set == KESTREL_TARGET_SET
    state = cfg.actions.task_state
    original_field = state.hand_rope_field_path
    original_contract = object_density_contract(cfg)
    state.hand_tip_way_table_path = "explicit.npz"
    _configure_basic_inputs(cfg, published_sets[1])
    assert Path(state.hand_rope_field_path).parent == published_sets[1].derived_directory
    params = cfg.events.reset_scene.params
    assert Path(params[NEAR_START_ROWS_PARAMETER]) == published_sets[1].derived_directory / NEAR_START_ROWS_FILE
    assert state.hand_tip_way_table_path == "explicit.npz"
    assert object_density_contract(cfg)["authored"]["mass"] == "props.base_g/1000"
    kg = torch.tensor([o["mass_kg"] for o in published_sets[1].metadata["objects"]])
    low, high = prop_mass_ranges(kg)
    torch.testing.assert_close(low, 0.5 * kg)
    torch.testing.assert_close(high, (kg * 2).clamp_max(0.5))
    _configure_basic_inputs(cfg, SimpleNamespace(has_prop_masses=False))
    assert state.hand_rope_field_path == original_field
    assert params[NEAR_START_ROWS_PARAMETER] is None
    assert object_density_contract(cfg) == original_contract

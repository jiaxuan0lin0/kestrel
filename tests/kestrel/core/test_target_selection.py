from __future__ import annotations

import pytest

from manipulation.robots import H22_JOINT_NAMES
from manipulation.tasks.kestrel.core.targets.target_set import load, resolve


def test_historical_cube_set_lists_four_targets_with_their_hand_poses() -> None:
    manifest = load("dex_cube")
    assert manifest.path == resolve("dex_cube")
    assert manifest.target_ids == (1, 2, 3, 4)
    for target in manifest.select(manifest.target_ids):
        assert manifest.arrays["target_id"][target.slot] == target.target_id
        assert tuple(manifest.arrays["hand_q_rad"][target.slot]) == target.hand_q_rad
        assert len(target.hand_q_rad) == len(H22_JOINT_NAMES)

def test_target4_is_the_palm_up_goal() -> None:
    target = load("dex_cube").select((4,))[0]
    assert target.palm_position_object_m == pytest.approx((-0.08782575096860888, 0.0007290857991317131, -0.07360720108844979))
    assert target.palm_quaternion_object_xyzw == pytest.approx((0.7071067811865476, 0.0, 0.7071067811865476, 0.0))

from types import SimpleNamespace
import torch
from manipulation.tasks.kestrel.core.mdp.reset import RESET_STATE_SCHEMA
from tests.kestrel.fakes import FakeEnv, _reset_tracker, wrap_reset_env_cfg

def _tracker(num_envs, env=None):
    return _reset_tracker(FakeEnv(num_envs) if env is None else env)

def test_the_configuration_selects_only_the_requested_target_ids() -> None:
    for name, selected in (("dex_cube", (2, 3)), ("h22_s011_contact", (111, 113))):
        cfg = wrap_reset_env_cfg(name, targets=selected, target_artifacts={})
        params = cfg.events.reset_scene.params
        assert params['selected_target_ids'] == selected
        assert params['target_set_path'] == str(resolve(name))
        assert len(cfg.actions.task_state.grasp_targets) == 2

def test_the_configuration_rejects_an_unknown_target_id() -> None:
    with pytest.raises(ValueError, match="Unknown target labels"):
        wrap_reset_env_cfg("dex_cube", targets=(5,))

def test_reset_state_round_trips_the_target_sampler() -> None:
    from tests.kestrel.core.test_target_sampling import _make_term

    _, term, _ = _make_term(1)
    term._target_sampler.update(torch.tensor([0, 0, 1]), torch.tensor([True, False, True]))
    payload = term.state_dict()
    assert payload['schema'] == RESET_STATE_SCHEMA
    assert payload['target_ids'] == [401, 402, 403, 404]
    _, restored, _ = _make_term(1)
    restored.load_state_dict(payload)
    torch.testing.assert_close(restored._target_sampler.success_ema, term._target_sampler.success_ema)
    with pytest.raises(ValueError, match='target IDs'):
        restored.load_state_dict({**payload, 'target_ids': [401, 402]})


def test_a_case_labelled_set_decodes_every_label_even_without_its_case_record():
    """Codex r11 (P2): grasp_ids read the provenance's scene cases; one removed entry left the digest unchanged and
    turned case 2743457 into its own grasp (85733 before). A set declaring case labels (filters.case_id) decodes every
    label by the recorded stride; a case record must agree; a plain grasp set keeps its own ids."""
    import copy
    from types import SimpleNamespace

    from manipulation.tasks.kestrel.core.targets.target_set import load as load_set

    target_set = load_set("newton_pilot100x10_restmodes")
    mapping = target_set.grasp_ids()
    assert mapping[2743457] == 85733 and len(set(mapping.values())) == 1000
    builds = [event for event in target_set.header.provenance if event.get("producer") == "target_set build"]
    assert any(case["target_id"] == 2743457 for event in builds for case in event["inputs"].get("scene_cases", ()))
    stripped = copy.copy(target_set)
    provenance = copy.deepcopy(list(target_set.header.provenance))
    for event in provenance:
        cases = event.get("inputs", {}).get("scene_cases")
        if cases is not None:
            event["inputs"]["scene_cases"] = [case for case in cases if case["target_id"] != 2743457]
    object.__setattr__(stripped, "header", SimpleNamespace(provenance=provenance))  # a frozen dataclass
    assert stripped.grasp_ids() == mapping
    # A record that disagrees with its label's decoding is refused.
    for event in provenance:
        for case in event.get("inputs", {}).get("scene_cases", ()):
            if case["target_id"] == 2743458:
                case["original_target_id"] = 85734
    with pytest.raises(ValueError):
        stripped.grasp_ids()
    plain = load_set("h22_s011_contact")
    assert plain.grasp_ids() == {label: label for label in plain.target_ids}


def test_the_frozen_scene_checks_its_rows_against_the_upright_objects_rest_height_sign_invariantly():
    """Codex r11 (P2): the frozen single-object scene accepted a 150 mm DexCube row (spawned at 31 mm) and refused the
    upright quaternion (0, 0, 0, -1). Rows must rest upright, either sign, at the hull's rest height."""
    import numpy as np

    from manipulation.tasks.kestrel.core.env_cfg import require_frozen_rest
    from manipulation.tasks.kestrel.core.targets.target_set import load as load_set

    cube = load_set("dex_cube")
    with np.load(cube.resolve_asset(0, "geometry"), allow_pickle=False) as data:
        hull = np.asarray(data["hull_points_m"])
    rows = list(range(len(cube.target_ids)))
    rest, heights = cube.arrays["rest_quaternion_xyzw"][rows], cube.arrays["rest_height_m"][rows]
    require_frozen_rest(rest, heights, hull)
    flipped = np.array(rest, dtype=np.float64)
    flipped[0] = (0.0, 0.0, 0.0, -1.0)
    require_frozen_rest(flipped, heights, hull)
    tall = np.array(heights, dtype=np.float64)
    tall[1] = 0.15
    with pytest.raises(ValueError, match="rest height"):
        require_frozen_rest(rest, tall, hull)
    tilted = np.array(rest, dtype=np.float64)
    tilted[2] = (0.0, np.sin(0.2), 0.0, np.cos(0.2))
    with pytest.raises(ValueError, match="upright"):
        require_frozen_rest(tilted, heights, hull)


def test_the_frozen_scene_checks_the_spawned_dex_cube_not_the_declared_geometry():
    """Codex r13 (P2): the frozen scene validated its rows against the hull the set declares, then spawned the
    repository DexCube - a set declaring a mug's USD and hull passed at the mug's 71.812 mm rest height and spawned the
    cube at 31 mm, and a DexCube set without its optional geometry field failed. require_frozen_scene checks the
    declared object and scale against the spawned DexCube and the rows against its hull."""
    import copy
    from types import SimpleNamespace

    import numpy as np

    from manipulation.tasks.kestrel.core.env_cfg import require_frozen_scene
    from manipulation.tasks.kestrel.core.targets.target_set import load as load_set

    cube = load_set("dex_cube")
    selection = cube.select(cube.target_ids)
    require_frozen_scene(cube, selection)
    # Without the optional geometry field.
    objects = copy.deepcopy(cube.metadata["objects"])
    del objects[0]["geometry"]
    require_frozen_scene(SimpleNamespace(metadata={"objects": objects}, arrays=cube.arrays), selection)
    # Another object (a mug's key, USD and hull) whose rows rest at its own hull's height.
    mug = copy.deepcopy(cube.metadata["objects"])
    mug[0].update(object_key="mug", usd={"root": "historical", "path": "assets/objects/mug.usd", "sha256": "0" * 64})
    arrays = {**cube.arrays, "rest_height_m": np.full_like(cube.arrays["rest_height_m"], 0.071812)}
    with pytest.raises(ValueError, match="spawns 'dex_cube'"):
        require_frozen_scene(SimpleNamespace(metadata={"objects": mug}, arrays=arrays), selection)
    # The DexCube at another scale, or its rows at the mug's height.
    scaled = copy.deepcopy(cube.metadata["objects"])
    scaled[0]["scale"] = 2.0
    with pytest.raises(ValueError, match="at scale"):
        require_frozen_scene(SimpleNamespace(metadata={"objects": scaled}, arrays=cube.arrays), selection)
    with pytest.raises(ValueError, match="rest height"):
        require_frozen_scene(SimpleNamespace(metadata={"objects": cube.metadata["objects"]}, arrays=arrays), selection)

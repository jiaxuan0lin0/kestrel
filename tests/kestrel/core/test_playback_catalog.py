"""The playback's object-catalog check (core/checkpoint/shared_contract.playback_catalog_diff, PlaybackRunner.load): a
playback of any subset of the training objects in any order passes, whatever the token table's digests over the selected
rows; a played object whose identity or table row differs from its training entry, an object the training catalog lacks,
or a different table file fails."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from manipulation.tasks.kestrel.core.checkpoint.schema import IncompatibleCheckpoint
from manipulation.tasks.kestrel.core.checkpoint.shared_contract import playback_catalog_diff
from manipulation.tasks.kestrel.core.scene.object_catalog import object_catalog_contract

KEYS = ("core_bottle_a_s0.08", "core_mug_b_s0.11", "ddg_banana_c_s0.14")


def _spec(key, index):
    return SimpleNamespace(object_key=key, usd_sha256=f"usd{index}", scale=0.08 + 0.03 * index,
                           spawn_clearance_m=0.002, geometry_sha256=f"geometry{index}", volume_m3=1e-4 * (index + 1),
                           mass_kg=0.1 * (index + 1), center_of_mass_m=[0.0, 0.0, 0.01 * index],
                           inertia_kg_m2=[1e-4, 1e-4, 1e-4, 0.0, 0.0, 0.0])


def _shared(keys):
    """A shared contract's catalog entries for the objects ``keys`` in that order (the builders' list layout)."""
    specs = [_spec(key, KEYS.index(key)) for key in keys]
    return {"objects": {"kind": "dataset_objects", "objects": object_catalog_contract(specs),
                        "target_position_input_scale_m": 0.1},
            "object_shape": {"group": "object_shape", "table_sha256": "shape-table", "width": 260,
                             "objects": [f"shape_{key}" for key in keys]},
            # The point / normal digests are over the selected rows in their order (PointTokenTable).
            "hand_object_geometry": {"group": "hand_object_geometry", "table_sha256": "token-table", "width": 64,
                                     "points_sha256": "points:" + ",".join(keys),
                                     "normals_sha256": "normals:" + ",".join(keys),
                                     "objects": [f"tokens_{key}" for key in keys]}}


TRAINED = _shared(KEYS)


@pytest.mark.parametrize("played", [KEYS[1:2], (KEYS[2], KEYS[0]), KEYS])
def test_a_subset_of_the_training_objects_in_any_order_passes(played):
    assert playback_catalog_diff(TRAINED, _shared(played)) == ([], [])


def test_a_played_object_whose_shape_row_or_geometry_digest_differs_fails():
    live = _shared(KEYS[1:2])
    live["object_shape"]["objects"][0] = "shape_other"
    tables, objects = playback_catalog_diff(TRAINED, live)
    assert objects == [] and len(tables) == 1 and f"object_shape[{KEYS[1]}]" in tables[0]
    live = _shared(KEYS[1:2])
    live["objects"]["objects"][0]["geometry_sha256"] = "geometry-edited"
    tables, objects = playback_catalog_diff(TRAINED, live)
    assert tables == [] and len(objects) == 1 and f"objects[{KEYS[1]}]" in objects[0]


def test_an_unknown_object_a_different_table_file_or_a_misaligned_list_fails():
    live = _shared(KEYS[:1])
    live["objects"]["objects"][0]["object_key"] = "core_cup_new_s0.08"
    assert any("absent from the training catalog" in line for line in playback_catalog_diff(TRAINED, live)[0])
    live = _shared(KEYS[:1])
    live["hand_object_geometry"]["table_sha256"] = "another-token-table"
    assert playback_catalog_diff(TRAINED, live)[0] == [
        "contract.hand_object_geometry.table_sha256: saved 'token-table', live 'another-token-table'"]
    live = _shared(KEYS[:2])
    live["object_shape"]["objects"].pop()
    with pytest.raises(IncompatibleCheckpoint, match="object_shape lists 1 objects, its catalog 2"):
        playback_catalog_diff(TRAINED, live)


def test_the_playback_load_refuses_a_differing_object_and_plays_a_reordered_subset(monkeypatch):
    """PlaybackRunner.load on the shared contracts alone (the stage contract, state and weights stubbed)."""
    from manipulation.tasks.kestrel.core.rl import playback as playback_module

    def built(shared):
        return SimpleNamespace(value=shared, sources={})

    rest = {"hand_actuation": {}, "base_actuation": {}, "sensor_model": {"object_frame": {"random": True}}}
    trained = {**copy.deepcopy(TRAINED), "targets": {"ids": [0, 1, 2]}, **rest}
    header = SimpleNamespace(contract={"shared": trained, "stage": {}}, state={})
    monkeypatch.setattr(playback_module.store, "read", lambda path, map_location=None: ({"infos": "ok"}, header))
    monkeypatch.setattr(playback_module.store, "require_stage", lambda header, stage: None)
    monkeypatch.setattr(playback_module, "prepare_model_load", lambda loaded, alg, contract: loaded)
    stage = SimpleNamespace(STAGE_ID="stub", build_stage_contract=lambda runner: built({}),
                            prepare_playback_state=lambda *args: None, apply_playback_state=lambda *args: None)
    runner = object.__new__(playback_module.PlaybackRunner)
    runner._stage_runner, runner._actuation_probe, runner.device = stage, False, "cpu"
    runner.alg = SimpleNamespace(load=lambda *args: None)
    live = {**_shared((KEYS[2], KEYS[0])), "targets": {"ids": [2, 0]}, **rest}
    monkeypatch.setattr(playback_module, "shared_contract", lambda runner: built(live))
    assert runner.load("checkpoint.pt") == "ok" and runner.actuation_probe is None
    live["objects"]["objects"][1]["mass_kg"] = 9.0
    with pytest.raises(IncompatibleCheckpoint, match=rf"objects\[{KEYS[0]}\]"):
        runner.load("checkpoint.pt")

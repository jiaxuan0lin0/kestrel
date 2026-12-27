from __future__ import annotations

import hashlib
import json

import pytest

from manipulation.tasks.kestrel.core.scene.assets import ASSET_DIRECTORY

_MANIFEST = json.loads((ASSET_DIRECTORY / 'scenes/sources.json').read_text())

@pytest.mark.parametrize('record', _MANIFEST['files'], ids=lambda row: row['path'])
def test_vendored_asset_matches_original_download(record):
    data = (ASSET_DIRECTORY / record['path']).read_bytes()
    assert len(data) == record['bytes']
    assert hashlib.sha256(data).hexdigest() == record['sha256']

def test_default_scene_uses_local_object_floor_and_table_material(monkeypatch, tmp_path):
    from manipulation.tasks.kestrel.core.scene.assets import DEX_CUBE_USD, GROUND_PLANE_USD, OAK_MATERIAL_MDL
    from manipulation.tasks.kestrel.core.env_cfg import TabletopHandEnvCfg
    monkeypatch.chdir(tmp_path)
    scene = TabletopHandEnvCfg().scene
    assert scene.object.spawn.usd_path == str(DEX_CUBE_USD)
    assert scene.ground.spawn.usd_path == str(GROUND_PLANE_USD)
    assert scene.table.spawn.visual_material.mdl_path == str(OAK_MATERIAL_MDL)
    assert all(path.is_absolute() and path.is_file() for path in (DEX_CUBE_USD, GROUND_PLANE_USD, OAK_MATERIAL_MDL))

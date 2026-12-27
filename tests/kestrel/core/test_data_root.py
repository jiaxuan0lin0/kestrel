"""The data directory (core/data_root.py) and how target sets find their files in it."""
import json
import os
import shutil
import subprocess
import sys

import pytest

from manipulation.tasks.kestrel.core import data_root
from manipulation.tasks.kestrel.core.targets import target_set as ts
from manipulation.tasks.kestrel.core.targets.defaults import BASIC_TARGET_SET


def test_a_location_in_the_data_directory_is_stored_relative_to_it(tmp_path):
    inside = data_root.DATA_ROOT / "objects"
    assert data_root.stored(inside) == "$KESTREL_DATA/objects"
    assert data_root.located("$KESTREL_DATA/objects", tmp_path) == str(inside)
    assert data_root.stored(tmp_path / "a") == str(tmp_path / "a") == data_root.located("a", tmp_path)


def test_the_environment_variable_names_the_data_directory(tmp_path):
    code = "from manipulation.tasks.kestrel.core.data_root import DATA_ROOT; print(DATA_ROOT)"
    run = lambda **extra: subprocess.run(  # noqa: E731
        [sys.executable, "-c", code], cwd=data_root.REPOSITORY, text=True, capture_output=True, check=True,
        env={key: value for key, value in os.environ.items() if key != data_root.ENVIRONMENT} | extra).stdout.strip()
    assert run() == str(data_root.REPOSITORY / "data")
    assert run(KESTREL_DATA=str(tmp_path)) == str(tmp_path)


def test_a_set_reads_its_own_tables_or_the_data_directorys(tmp_path, monkeypatch):
    monkeypatch.setattr(data_root, "DATA_ROOT", tmp_path / "data")
    source = ts.resolve(BASIC_TARGET_SET, search_roots=(ts.TARGET_SET_ROOT,))
    path = tmp_path / source.name
    path.mkdir()
    for name in ("target_set.json", "targets.npz", "asset_locations.json"):
        shutil.copyfile(source / name, path / name)
    target_set = ts.load(path)
    assert target_set.derived_directory == tmp_path / "data" / "tables" / target_set.digest[:12]
    with pytest.raises(FileNotFoundError, match="train/fetch_data.py"):
        target_set.derived_path("derived_input/settled_pose_bank")
    with pytest.raises(FileNotFoundError, match="train/fetch_data.py"):
        target_set.resolve_asset(0, "usd")
    (path / "derived").mkdir()
    assert target_set.derived_directory == path / "derived"
    # Written again, the locations stay relative to the data directory.
    copy = target_set.subset(target_set.target_ids[:1]).write(tmp_path / "copy")
    assert json.loads((copy.path / "asset_locations.json").read_text()) == json.loads(
        (source / "asset_locations.json").read_text())


def test_the_repositorys_set_comes_before_the_data_directorys(tmp_path, monkeypatch):
    for root in ("first", "second"):
        (tmp_path / root / "name-0123").mkdir(parents=True)
        (tmp_path / root / "name-0123" / "target_set.json").write_text("{}")
    roots = (tmp_path / "first", tmp_path / "second")
    assert ts.resolve("name", search_roots=roots) == tmp_path / "first" / "name-0123"
    (tmp_path / "first" / "name-4567").mkdir()
    (tmp_path / "first" / "name-4567" / "target_set.json").write_text("{}")
    with pytest.raises(ValueError, match="one exact directory"):
        ts.resolve("name", search_roots=roots)
    with pytest.raises(FileNotFoundError, match="no target set named 'other'"):
        ts.resolve("other", search_roots=roots)

"""train/fetch_data.py with a local stand-in for the download."""
import hashlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location("fetch_data", Path(__file__).resolve().parents[2] / "train/fetch_data.py")
fetch_data = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fetch_data)

CONTENT = {"objects/a.usd": b"one", "tables/0123/b.npz": b"three"}
FILES = [fetch_data.File(hashlib.sha256(data).hexdigest(), len(data), name) for name, data in CONTENT.items()]


@pytest.fixture
def hub(monkeypatch):
    calls = []

    def snapshot_download(*, local_dir, allow_patterns, **options):
        calls.append((options, list(allow_patterns)))
        for name in allow_patterns:
            (local_dir / name).parent.mkdir(parents=True, exist_ok=True)
            (local_dir / name).write_bytes(CONTENT[name])

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot_download))
    return calls


def test_only_the_missing_files_are_downloaded(tmp_path, hub):
    (tmp_path / "objects").mkdir()
    (tmp_path / "objects/a.usd").write_bytes(b"one")
    fetch_data.fetch(FILES, tmp_path, "owner/name", "main")
    assert hub == [({"repo_id": "owner/name", "repo_type": "dataset", "revision": "main"}, ["tables/0123/b.npz"])]
    fetch_data.fetch(FILES, tmp_path, "owner/name", "main")
    assert len(hub) == 1


def test_missing_and_changed_files_are_reported_and_never_overwritten(tmp_path, hub):
    with pytest.raises(SystemExit, match="2 files are missing"):
        fetch_data.fetch(FILES, tmp_path, None, "main")
    fetch_data.fetch(FILES, tmp_path, "owner/name", "main")
    path = tmp_path / "objects/a.usd"
    path.write_bytes(b"two")
    with pytest.raises(SystemExit, match="1 files differ from the manifest"):
        fetch_data.fetch(FILES, tmp_path, "owner/name", "main")
    path.write_bytes(b"other size")
    with pytest.raises(SystemExit, match="another size"):
        fetch_data.fetch(FILES, tmp_path, "owner/name", "main")
    assert path.read_bytes() == b"other size" and len(hub) == 1


def test_the_manifest_names_exactly_the_files_of_the_default_target_set():
    files = fetch_data.read_manifest(fetch_data.MANIFEST)
    assert [file.path for file in files] == fetch_data.training_files()


def test_the_example_manifest_names_exactly_the_files_of_the_example_set():
    files = fetch_data.read_manifest(fetch_data.EXAMPLE_MANIFEST)
    present = fetch_data.example_files()
    if not present:
        pytest.skip("The example set is not on this machine (train/fetch_data.py --example)")
    assert [file.path for file in files] == present
    assert fetch_data.compare(files, fetch_data.DATA_ROOT, content=True) == ([], [])


def test_the_prepared_data_contain_the_sources():
    sources, prepared = (set(fetch_data.read_manifest(manifest)) for manifest in (
        fetch_data.SOURCE_MANIFEST, fetch_data.PREPARED_MANIFEST))
    assert sources < prepared
    folders = {file.path.split("/")[0] for file in prepared - sources}
    assert folders == {"objects", "object_geometry", "prepare", "shape", "tables", "target_sets"}


def test_the_source_manifest_holds_every_source_and_nothing_else():
    names = [file.path for file in fetch_data.read_manifest(fetch_data.SOURCE_MANIFEST)]
    prefixes = [pattern.removesuffix("**/*") for pattern in fetch_data.SOURCES]
    assert all(any(name.startswith(prefix) for name in names) for prefix in prefixes)
    assert all(name.startswith(tuple(prefixes)) for name in names)
    assert "shape/frozen_shape_encoder_v3.pt" in names  # step 3 of train/prepare.sh makes the shape codes with it

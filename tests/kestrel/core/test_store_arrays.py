"""The compressed file of arrays (core/checkpoint/store.write_arrays, native/src/arrays.rs)."""
import pytest
import torch

from manipulation.tasks.kestrel.core.checkpoint import store


def test_arrays_come_back_bit_for_bit(tmp_path):
    generator = torch.Generator().manual_seed(0)
    window = torch.randn(3000, 31, 40, generator=generator)
    window[::3] = 0.0
    payload = {"window": window, "uid": torch.arange(7), "milestone": torch.tensor([True, False]),
               "empty": torch.zeros(0, 5), "scalar": torch.tensor(2.5), "columns": torch.randn(9, 4).T,
               "version": 4, "fields": ("a", "b"), "ladder": {"rows": ["A0", "A1"], "support": True}}
    path = tmp_path / "rows.bin"
    store.write_arrays(payload, path)
    assert [entry.name for entry in tmp_path.iterdir()] == ["rows.bin"]
    assert path.stat().st_size < window.nbytes
    read = store.read_arrays(path)
    assert set(read) == set(payload)
    for key, value in payload.items():
        if isinstance(value, torch.Tensor):
            assert read[key].dtype == value.dtype and torch.equal(read[key], value), key
        else:
            assert read[key] == value, key


def test_a_failed_write_leaves_the_previous_file(tmp_path):
    path = tmp_path / "rows.bin"
    store.write_arrays({"uid": torch.arange(3)}, path)
    with pytest.raises(OSError):
        store.write_arrays({"uid": torch.arange(4)}, tmp_path / "missing/rows.bin")
    assert len(store.read_arrays(path)["uid"]) == 3

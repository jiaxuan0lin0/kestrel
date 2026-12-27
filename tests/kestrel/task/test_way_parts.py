"""The way table's per-object files and the claims that share the work between processes."""
import numpy as np

from scripts.kestrel import claims
from scripts.kestrel.task.way import way_tables


def _records(grasps, seed):
    generator = np.random.default_rng(seed)
    records = []
    for grasp in grasps:
        for slot in range(5):
            shape = generator.integers(2, 6, 3).astype(np.int32)
            records.append({"grasp": grasp, "slot": slot, "origin": generator.random(3, np.float32), "shape": shape,
                            "data": generator.integers(0, 60000, int(shape.prod()), np.uint16),
                            "centre": generator.random(3, np.float32), "stats": generator.random(3).tolist()})
    return records


def test_an_objects_file_holds_its_fields_exactly(tmp_path):
    records = _records((7, 9), 0)
    way_tables.write_part(records, tmp_path / "7.npz")
    read = way_tables.read_part(tmp_path / "7.npz")
    assert [path.name for path in tmp_path.iterdir()] == ["7.npz"]
    for mine, theirs in zip(read, records, strict=True):
        for key, value in theirs.items():
            assert np.array_equal(mine[key], value) and np.asarray(mine[key]).dtype == np.asarray(value).dtype, key


def test_only_missing_objects_are_built_and_a_claimed_one_is_left_to_its_process(tmp_path, monkeypatch):
    jobs = [("geometry", 1.0, [(grasp, None, None, None)]) for grasp in (1, 2, 3)]
    built = []
    monkeypatch.setattr(way_tables, "build_object", lambda job: built.append(job[2][0][0]) or _records([job[2][0][0]], 1))
    monkeypatch.setattr(claims, "START", "first")
    way_tables.write_part(_records([1], 1), tmp_path / "1.npz")
    assert claims.claim(tmp_path, "2.npz") and not claims.claim(tmp_path, "2.npz")
    way_tables.run(jobs, tmp_path)
    assert built == [3]
    # The next start takes what the first one claimed and did not finish.
    monkeypatch.setattr(claims, "START", "second")
    way_tables.run(jobs, tmp_path)
    assert built == [3, 2] and sorted(path.name for path in tmp_path.glob("*.npz")) == ["1.npz", "2.npz", "3.npz"]

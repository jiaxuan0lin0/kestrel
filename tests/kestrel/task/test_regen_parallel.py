"""The parallel start-table regeneration (scripts/kestrel/task/regen) keeps the single-process
outputs: the generation, the assembly and the grasp heights do what their single-process mains do, the posture and
Rev-D lists folded in one call equal the two folds, and the threaded npz reader returns np.load's arrays."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts/kestrel/task"
for _path in (SCRIPTS / "regen", SCRIPTS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def _module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _in_process_pool(workers, initializer=None, initargs=(), gpu=False):
    """parallel.process_pool's interface in this process (the stubs below reach the work)."""
    import contextlib

    @contextlib.contextmanager
    def pool():
        if initializer is not None:
            initializer(*initargs)
        yield type("Pool", (), {"map": staticmethod(lambda f, *items: list(map(f, *items)))})()

    return pool()


def test_gen_runs_the_batches_as_derive_arm_starts_does(tmp_path, monkeypatch):
    """gen.py (plan, then one work process claiming every batch) calls derive_arm_starts' functions with the same
    arguments in the same order as derive_arm_starts.py --shards 1 --targets-per-batch 12 (its own main, the evaluation
    stubbed): the objects built, the orientation cache, every batch's items, the candidate files and the cache entries.
    A change to main's loop that gen.py does not follow fails here."""
    import argparse

    import derive_arm_starts as derive
    import gen

    from manipulation.tasks.kestrel.core.targets import derived_inputs
    from manipulation.tasks.kestrel.core.targets.target_set import load

    name = "newton_pilot100x10_restmodes"
    target_set = load(name)
    slots = list(range(0, len(target_set.target_ids), 61))[:41]
    targets = ",".join(str(int(target_set.target_ids[s])) for s in slots)
    calls = []

    class Cache:
        def __init__(self, root):
            calls.append(("cache", Path(root).name))

        def put(self, kind, inputs, parameters, data, suffix, provenance):
            calls.append(("put", kind, inputs["target"]["target_id"], derive.content_digest(inputs), data, suffix,
                          derive.content_digest(parameters), provenance))

    def orientations(target_set, slot, bank, wrap, **kwargs):
        content = target_set.target_content(slot)
        calls.append(("orientations", slot, sorted(kwargs.items()), len(wrap)))
        return {"target_id": int(content["target_id"]), "content": content, "slot": slot}

    def composite(item, bank_poses, beyond):
        calls.append(("composite", item["slot"], np.asarray(bank_poses).tobytes(), beyond))
        return {"of": item["slot"]}

    def evaluate(items, hand, tool, kin, arm, grid, device, beyond):
        calls.append(("evaluate", [(item["slot"], item["orientations"]["of"], derive.content_digest(item["inputs"]))
                                   for item in items], hand, tool, kin, arm, grid, str(device), beyond))
        return ({item["target_id"]: {"entry": item["target_id"]} for item in items}, {},
                np.zeros(len(derive.BELOW_REPORT), np.int64), {})

    def candidates(path, items, results, arrays, groups):
        calls.append(("candidates", Path(path).name, [item["slot"] for item in items]))

    monkeypatch.setattr(derive, "DerivedCache", Cache)
    monkeypatch.setattr(derived_inputs, "DerivedCache", Cache)
    monkeypatch.setattr(derive, "target_orientations", orientations)
    monkeypatch.setattr(derive, "composite_orientations", composite)
    monkeypatch.setattr(derive, "evaluate_batch", evaluate)
    monkeypatch.setattr(derive, "write_candidates", candidates)
    monkeypatch.setattr(derive, "ArmGeometry", lambda device: calls.append(("arm", str(device))) or "arm")
    monkeypatch.setattr(derive, "tool_pieces_palm", lambda: calls.append(("tool",)) or "tool")
    monkeypatch.setattr(derive.starts, "cell_kinematics", lambda device: calls.append(("kin", str(device))) or "kin")
    monkeypatch.setattr(derive.starts, "HandKinematics", lambda *args: calls.append(("hand", args)) or "hand")
    monkeypatch.setattr(derive.starts, "entry_bytes", lambda entry: str(entry).encode())
    monkeypatch.setattr(gen, "process_pool", _in_process_pool)
    monkeypatch.setattr(sys, "argv", ["derive_arm_starts.py", "--target-set", name, "--device", "cpu", "--shards", "1",
                                      "--generate-only", "--targets-per-batch", "12", "--cache-root",
                                      str(tmp_path / "cache"), "--candidates", str(tmp_path / "cand"),
                                      "--targets", targets])
    assert derive.main() == 0
    reference = list(calls)
    calls.clear()
    common = dict(target_set=name, cache_root=tmp_path / "cache", queue=tmp_path / "queue",
                  candidates=tmp_path / "cand", targets=targets, device="cpu", batch=12, workers=1)
    assert gen.plan(argparse.Namespace(mode="plan", **common)) == 0
    assert gen.work(argparse.Namespace(mode="work", **common)) == 0
    assert calls == reference
    assert sum(call[0] == "evaluate" for call in reference) == 4


def test_assemble_writes_what_derive_arm_starts_writes(tmp_path, monkeypatch):
    """assemble.py writes the table, header and report derive_arm_starts.py's assembly writes (its own main, every
    entry cached; the entries stubbed): the same tables, metadata, provenance and per-target counts."""
    import json

    import assemble
    import derive_arm_starts as derive
    import gen

    from manipulation.tasks.kestrel.core.mdp import arm_starts as starts
    from manipulation.tasks.kestrel.core.targets import derived_inputs
    from manipulation.tasks.kestrel.core.targets.target_set import load

    name = "newton_pilot100x10_restmodes"
    target_set = load(name)
    slots = list(range(3, len(target_set.target_ids), 97))[:23]
    targets = ",".join(str(int(target_set.target_ids[s])) for s in slots)
    monkeypatch.setattr(gen, "process_pool", _in_process_pool)
    monkeypatch.setattr(assemble, "process_pool", _in_process_pool)
    for _, _, key in gen.target_keys(name, slots, 1):
        (tmp_path / "cache" / "arm_start_table" / key).mkdir(parents=True)
    written = []

    class Cache:
        def __init__(self, root):
            pass

        def get(self, kind, key):
            return type("Entry", (), {"data": key.encode()})()

    def entry(data: bytes) -> dict:
        rng = np.random.default_rng(int(data[:12], 16))
        return {**{name: rng.standard_normal(3) for name in starts.GENERATED_ARRAYS},
                "counts": rng.integers(0, 1000, len(derive.COUNTS_COLUMNS))}

    def table(path, tables, metadata):
        Path(path).write_bytes(b"table")
        written.append(("table", sorted((t, {k: v.tolist() for k, v in e.items()}) for t, e in tables.items()),
                        json.dumps(metadata, sort_keys=True)))

    def header(path, kind, **kwargs):
        written.append(("header", Path(path).name, kind, json.dumps(kwargs, sort_keys=True)))

    monkeypatch.setattr(derive, "DerivedCache", Cache)
    monkeypatch.setattr(derived_inputs, "DerivedCache", Cache)
    monkeypatch.setattr(starts, "read_entry", entry)
    monkeypatch.setattr(starts, "write_arm_start_table", table)
    monkeypatch.setattr(starts, "feedforward_directions", lambda target_set, dataset=None: {
        int(t): np.full(22, 0.01 * k, np.float32) for k, t in enumerate(target_set.target_ids)})
    monkeypatch.setattr(derive, "write_assembled_header", header)
    monkeypatch.setattr(derived_inputs, "write_assembled_header", header)
    reports = []
    for argv in (["derive_arm_starts.py", "--device", "cpu"], ["assemble.py", "--workers", "1"]):
        written.clear()
        report = tmp_path / f"{argv[0]}.json"
        monkeypatch.setattr(sys, "argv", argv + ["--target-set", name, "--cache-root", str(tmp_path / "cache"),
                                                 "--targets", targets, "--output", str(tmp_path / "table.npz"),
                                                 "--report", str(report)])
        assert (derive.main if argv[0] == "derive_arm_starts.py" else assemble.main)() == 0
        document = json.loads(report.read_text())
        document["summary"].pop("total_s")
        reports.append((list(written), document))
    # derive_arm_starts.py keeps its bytes (they key the generation cache) and with them its standalone assembly's
    # header kind; assemble.py writes the column table's kind.
    assert [record[2] for record in reports[1][0] if record[0] == "header"] == [starts.ARM_START_COLUMNS_KIND]
    unkind = lambda records: [r[:2] + r[3:] if r[0] == "header" else r for r in records]  # noqa: E731
    assert unkind(reports[0][0]) == unkind(reports[1][0]) and reports[0][1] == reports[1][1]
    assert len(reports[0][0][0][1]) == len(slots)


def test_heights_writes_what_derive_arm_grasp_heights_writes(tmp_path, monkeypatch):
    """heights.py (two worker processes) and derive_arm_grasp_heights.py (its own main) on a few targets of the
    committed arm start table, on the CPU: the same arrays and header."""
    import json

    import derive_arm_grasp_heights
    import heights

    from manipulation.tasks.kestrel.core.targets.target_set import load

    name = "h22_basic_restmodes"
    target_set = load(name)
    table = target_set.derived_path("derived_input/arm_start_columns")
    targets = ",".join(str(int(t)) for t in target_set.target_ids[7::1201])
    outputs = []
    for module, extra in ((derive_arm_grasp_heights, []), (heights, ["--workers", "2"])):
        output = tmp_path / f"{module.__name__}.npz"
        monkeypatch.setattr(sys, "argv", [module.__name__, "--target-set", name, "--arm-start-table", str(table),
                                          "--targets", targets, "--output", str(output)] + extra)
        assert module.main() == 0
        with np.load(output, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        outputs.append((arrays, json.loads(Path(f"{output}.header.json").read_text())))
    (a, header_a), (b, header_b) = outputs
    assert a.keys() == b.keys() and len(a) > 1
    assert all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and a[k].tobytes() == b[k].tobytes() for k in a)
    assert header_a == header_b


def test_one_fold_of_posture_and_revd_equals_two():
    """fold_arm_start_rejects: the posture list and the Rev-D list (cells the posture fold keeps) in one call give the
    near cells and per-list entries of the two calls the 12-01 pipeline made."""
    fold = _module(SCRIPTS / "fold_arm_start_rejects.py", "fold_arm_start_rejects")
    rng = np.random.default_rng(0)
    cells = 40
    near = rng.random((9, 4, cells)) < 0.4
    posture = near & (rng.random(near.shape) < 0.3)
    posture[6:] = False  # a target without a rejected cell
    revd = near & ~posture & (rng.random(near.shape) < 0.3)
    columns = {"target_ids": np.array([5, 9, 11]), "orientation_first": np.array([0, 3, 6, 9]),
               "near_mask": np.packbits(near, axis=-1)}
    lists = [("posture", "p", np.packbits(posture, axis=-1)), ("posture_revd", "r", np.packbits(revd, axis=-1))]
    first, entries_1, _ = fold.fold_near(columns, cells, lists[:1])
    second, entries_2, _ = fold.fold_near({**columns, "near_mask": first}, cells, lists[1:])
    one, entries, _ = fold.fold_near(columns, cells, lists)
    assert np.array_equal(one, second) and np.array_equal(one, np.packbits(near & ~posture & ~revd, axis=-1))
    assert entries == {**entries_1, **entries_2} and entries["posture"]["targets"] == 2
    assert entries["posture"]["newly_cleared_cells"] == posture.sum()


def test_threaded_npz_reader(tmp_path):
    from parallel import read_npz

    rng = np.random.default_rng(1)
    arrays = {f"a{k}": rng.standard_normal((k + 1, 5)).astype(np.float32 if k % 2 else np.float64) for k in range(9)}
    arrays["b"] = rng.integers(0, 7, (3, 4), dtype=np.int8)
    np.savez_compressed(tmp_path / "x.npz", **arrays)
    out = read_npz(tmp_path / "x.npz", threads=4)
    assert out.keys() == arrays.keys()
    assert all(out[k].dtype == v.dtype and np.array_equal(out[k], v) for k, v in arrays.items())
    assert read_npz(tmp_path / "x.npz", keys={"a3", "b"}, threads=2).keys() == {"a3", "b"}

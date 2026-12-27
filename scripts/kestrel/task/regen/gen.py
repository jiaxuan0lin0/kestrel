"""The arm start generation (derive_arm_starts.py --generate-only) as a fixed batch plan on a shared queue.

    python scripts/kestrel/task/regen/gen.py plan --target-set <set> --cache-root <dir> \\
        --queue <dir> [--targets <ids>] [--batch 12]
    python scripts/kestrel/task/regen/gen.py work --target-set <set> --cache-root <dir> \\
        --queue <dir> --candidates <dir> [--device cuda:0]

``plan`` cuts the selected targets (slot order) into consecutive batches of BATCH, once (a resumed run keeps its
plan); a batch with a target whose cache entry is missing goes on the queue, whole. ``work`` claims batches (atomic
rename todo -> running -> done) until none is left and runs each with derive_arm_starts' own code: main's objects,
built once per process, and main's batch body (on an empty cache derive_arm_starts.py --shards 1 --targets-per-batch
BATCH evaluates the same batches), any number of workers on any GPUs of one model. With TorchScript off (parallel.py) a
batch's candidates do not depend on the process, the GPU or what ran before it (12-16, RTX 5090: 3 workers and 1 worker
bitwise equal). The batch itself does enter them: evaluate_batch solves a batch's cells in chunks whose row counts
follow its targets, and cuBLAS picks its batched-GEMM kernel by the row count (the posture labels' r8 @ mount_r; 12-16:
batches of 8 instead of 12 moved labels of 2 of 202 targets, cache entries equal), so BATCH and the selected targets
are the plan, and a subset run's candidates are not the full run's. A batch a crashed worker left is run again whole;
a target whose entry already exists must come out with equal arrays (the payload bytes carry zip timestamps).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parallel import cpu_workers, process_pool, selected_slots, split  # noqa: E402

import numpy as np  # noqa: E402

_STATE = {}


def _load_bank(target_set) -> dict:
    with np.load(target_set.verified_derived_path("derived_input/settled_pose_bank"), allow_pickle=False) as data:
        return {name.removesuffix("_quaternion_xyzw"): np.array(data[name]) for name in data.files
                if name.endswith("_quaternion_xyzw")}


def _inputs(target_set, bank, slot: int) -> dict:
    """derive_arm_starts.main's cache inputs of a target slot."""
    content = target_set.target_content(slot)
    return {"target": content,
            "dependencies": {"settled_poses": {"quaternion_xyzw": np.asarray(bank[content["object"]["object_key"]])
                                               .tolist()}}}


def _key_init(name: str) -> None:
    from derive_arm_starts import controls
    from manipulation.tasks.kestrel.core.targets.target_set import load as load_target_set

    _STATE["target_set"] = target_set = load_target_set(name)
    _STATE["bank"] = _load_bank(target_set)
    _STATE["parameters"] = controls(False)


def _keys(slots: list[int]) -> list[tuple[int, int, str]]:
    from manipulation.tasks.kestrel.core.mdp import arm_starts as starts
    from manipulation.tasks.kestrel.core.targets.derived_inputs import input_digest

    out = []
    for slot in slots:
        inputs = _inputs(_STATE["target_set"], _STATE["bank"], slot)
        out.append((slot, int(inputs["target"]["target_id"]),
                    input_digest(starts.ARM_START_TABLE_KIND, inputs, _STATE["parameters"])))
    return out


def target_keys(name: str, slots: list[int], workers: int) -> list[tuple[int, int, str]]:
    """(slot, target id, cache key) per slot, in slot order (a CPU pool)."""
    with process_pool(workers, _key_init, (name,)) as pool:
        return [row for part in pool.map(_keys, split(slots, 4 * workers)) for row in part]


def plan_batches(selected: list[int], batch: int) -> list[dict]:
    """The selected slots (sorted) in consecutive batches of ``batch``: derive_arm_starts.py --shards 1
    --targets-per-batch batch over them."""
    return [{"id": number, "slots": selected[first:first + batch]}
            for number, first in enumerate(range(0, len(selected), batch))]


def token(entry: dict) -> str:
    return f"b{entry['id']:05d}.txt"


def plan(args) -> int:
    from derive_arm_starts import controls
    from manipulation.tasks.kestrel.core.artifacts import content_digest
    from manipulation.tasks.kestrel.core.targets.target_set import load as load_target_set

    queue = args.queue
    for name in ("todo", "running", "done"):
        (queue / name).mkdir(parents=True, exist_ok=True)
    path = queue / "plan.json"
    if path.exists():  # resume: the same batches; a crashed run's claimed batches back to todo
        document = json.loads(path.read_text())
        if document["controls_digest"] != content_digest(controls(False)):
            raise SystemExit(f"{path}: planned under other generator controls; use a new queue")
        for running in (queue / "running").glob("b*.txt"):
            os.rename(running, queue / "todo" / running.name)
        print(f"[GEN PLAN] resumed: {len(document['batches'])} batches, "
              f"{len(list((queue / 'done').glob('b*.txt')))} done", flush=True)
        return 0
    started = time.time()
    target_set = load_target_set(args.target_set)
    selected = selected_slots(target_set, args.targets)
    keys = target_keys(args.target_set, selected, cpu_workers(args.workers))
    missing = {slot for slot, _, key in keys if not (args.cache_root / "arm_start_table" / key).exists()}
    batches = plan_batches(selected, args.batch)
    pending = [entry for entry in batches if missing.intersection(entry["slots"])]
    document = {"target_set": args.target_set, "batch": args.batch,
                "controls_digest": content_digest(controls(False)), "targets": args.targets,
                "keys": {str(target): key for _, target, key in keys}, "missing": len(missing), "batches": batches}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document))
    for entry in pending:
        (queue / "todo" / token(entry)).touch()
    temporary.replace(path)
    print(f"[GEN PLAN] {len(selected)} targets, {len(missing)} missing: {len(pending)} of {len(batches)} batches of "
          f"up to {args.batch} ({time.time() - started:.1f} s)", flush=True)
    return 0


def claim(queue: Path) -> Path | None:
    for path in sorted((queue / "todo").glob("b*.txt")):
        target = queue / "running" / path.name
        try:
            os.rename(path, target)
            return target
        except OSError:
            continue
    return None


def _same_entry(existing: dict, entry: dict) -> bool:
    from manipulation.tasks.kestrel.core.mdp import arm_starts as starts

    fresh = starts.read_entry(starts.entry_bytes(entry))
    return existing.keys() == fresh.keys() and all(
        existing[name].dtype == fresh[name].dtype and existing[name].shape == fresh[name].shape
        and existing[name].tobytes() == fresh[name].tobytes() for name in fresh)


def work(args) -> int:
    import torch

    from derive_arm_starts import (COLLISION_HULLS_PATH, H22_JOINT_NAMES, ArmGeometry, composite_orientations,
                                   controls, evaluate_batch, target_orientations, tool_pieces_palm, write_candidates)
    from manipulation.tasks.kestrel.core.mdp import arm_starts as starts
    from manipulation.tasks.kestrel.core.targets.derived_inputs import DerivedCache
    from manipulation.tasks.kestrel.core.targets.target_set import load as load_target_set

    document = json.loads((args.queue / "plan.json").read_text())
    if document["target_set"] != args.target_set:
        raise SystemExit("The plan is of another target set")
    started = time.time()
    device = torch.device(args.device)
    target_set = load_target_set(args.target_set)
    bank = _load_bank(target_set)
    parameters = controls(False)
    grid = {name: parameters[name] for name in ("region_m", "cell_m", "yaw_bins")}
    cache = DerivedCache(args.cache_root)
    batches = {token(entry): entry for entry in document["batches"]}
    # derive_arm_starts.main's objects in its order, then its batch body (beyond_cap False), unchanged.
    kin = starts.cell_kinematics(device)
    arm = ArmGeometry(device)
    hand = starts.HandKinematics(COLLISION_HULLS_PATH, H22_JOINT_NAMES)
    tool = tool_pieces_palm()
    orientation_cache = {}
    done = targets = 0
    generation_s = 0.0
    print(f"[GEN WORK] {args.target_set} on {device}: ready in {time.time() - started:.1f} s", flush=True)
    while (unit := claim(args.queue)) is not None:
        batch = [(slot, _inputs(target_set, bank, slot)) for slot in batches[unit.name]["slots"]]
        t0 = time.time()
        items = []
        for slot, inputs in batch:
            item = target_orientations(target_set, slot, bank, {}, every_settled_pose=True, in_mode=True)
            item["inputs"] = inputs
            content = item["content"]
            key = (content["object"]["object_key"], tuple(content["rest_quaternion_xyzw"]),
                   float(content["rest_height_m"]))
            if key not in orientation_cache:
                orientation_cache[key] = composite_orientations(item, bank[content["object"]["object_key"]], False)
            item["orientations"] = orientation_cache[key]
            items.append(item)
        results, arrays, below, groups = evaluate_batch(items, hand, tool, kin, arm, grid, device, False)
        write_candidates(args.candidates / f"{target_set.path.name}_{min(item['target_id'] for item in items)}_"
                         f"{len(items)}.npz", items, results, arrays, groups)
        for item in items:
            entry = results[item["target_id"]]["entry"]
            key = document["keys"][str(item["target_id"])]
            if (args.cache_root / "arm_start_table" / key).exists():
                # A target cached before (a rerun batch, or a batch with a missing target): the same entry.
                existing = starts.read_entry(cache.get(starts.ARM_START_TABLE_KIND, key).data)
                if not _same_entry(existing, entry):
                    raise RuntimeError(f"target {item['target_id']}: the batch produced another cache entry")
                continue
            cache.put(starts.ARM_START_TABLE_KIND, inputs=item["inputs"], parameters=parameters,
                      data=starts.entry_bytes(entry), suffix=".npz",
                      provenance=[{"producer": "derive_arm_starts", "parameters": {"device": str(device)}}])
        torch.cuda.synchronize(device) if device.type == "cuda" else None
        generation_s += time.time() - t0
        os.rename(unit, args.queue / "done" / unit.name)
        done += 1
        targets += len(items)
        print(f"[GEN WORK] batch {unit.stem} ({len(items)} targets) in {time.time() - t0:.1f} s; {done} batches, "
              f"{targets} targets, {generation_s:.1f} s; links below {below.tolist()}", flush=True)
    print(f"[GEN WORK] queue empty: {done} batches, {targets} targets, {generation_s:.1f} s generating, "
          f"{time.time() - started:.1f} s total", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("mode", choices=("plan", "work"))
    parser.add_argument("--target-set", required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, default=None)
    parser.add_argument("--targets", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    if args.mode == "plan":
        return plan(args)
    if args.candidates is None:
        parser.error("work: --candidates")
    return work(args)


if __name__ == "__main__":
    raise SystemExit(main())

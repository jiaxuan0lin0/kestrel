"""A target set's reference-contact inputs on this tree's hand annotation (regen.sh's first stage).

    python scripts/kestrel/task/regen/refs.py --target-set <set> [--workers N] [--report <json>]

The env refuses a set whose derived/reference_contacts.json or derived/reference_contact_patches.npz records another
palmar annotation (assets/robots/h22_wave/contact_surfaces/palmar_contact_surfaces.json) than the tree's (reference_contact.py), and the
physics stage (near_hold_check.py) builds the env, so both are brought to the annotation before the start tables:

1. reference_contacts.json (core/targets/reference_contacts.py): the contacts are the v3 grasp labels' object-frame
   points and normals; the annotation enters only through each contact's ``finger`` (the annotation's body -> finger
   binding) and ``geometry_sha256``. The table is rebound: every contact's finger is derived again from the annotation
   and must equal the stored one, and geometry_sha256 is the annotation's digest - what build_reference_table writes for
   the same labels and bindings.
2. reference_contact_patches.npz (core/mdp/reference_patches.py): the hand-side patches at the reference grasp are
   built on the annotation's accepted triangles. reference_patches.build is per target (one target's rows, regions and
   patch depend on that target alone, its targets come out in target-id order), so consecutive chunks of the table's
   targets run in a process pool and are concatenated: the arrays ``reference_patches.py --target-set`` writes.

A file already equal to its rebuild is left as it is; otherwise the file and its header are replaced (removed, then
written by the modules' own writers). Both files are per target set: a regen.sh run on a TARGETS subset writes them
for the whole set (the env reads the set's own files for any target).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parallel import cpu_workers, process_pool, split  # noqa: E402

_STATE = {}


def rebound_reference_table(payload: dict, annotation_bytes: bytes) -> dict:
    """``payload`` (a reference table) bound to the annotation ``annotation_bytes``: every contact's finger checked
    against the annotation's body -> finger binding, geometry_sha256 set."""
    finger_of = {body["body_name"]: int(body["finger_index"]) for body in json.loads(annotation_bytes)["bodies"]}
    for entry in payload["targets"]:
        for contact in entry["contacts"]:
            if finger_of.get(contact["link"], -1) != int(contact["finger"]):
                raise ValueError(f"Target {entry['target_id']}: link {contact['link']} is finger {contact['finger']} in "
                                 f"the table but {finger_of.get(contact['link'], -1)} in the annotation; rebuild the "
                                 "table from its labels (reference_contacts.build_reference_table).")
    return {**payload, "geometry_sha256": hashlib.sha256(annotation_bytes).hexdigest()}


def patch_inputs(target_set, table_payload: dict) -> dict:
    """reference_patches.build_for's grasps: target id -> (palm position, palm quaternion xyzw, {joint: rad})."""
    names = list(target_set.metadata["joint_names"])
    slots = {int(t): i for i, t in enumerate(target_set.arrays["target_id"].tolist())}
    grasps = {}
    for entry in table_payload["targets"]:
        slot = slots[int(entry["target_id"])]
        grasps[int(entry["target_id"])] = (target_set.arrays["palm_position_object_m"][slot],
                                           target_set.arrays["palm_quaternion_object_xyzw"][slot],
                                           dict(zip(names, target_set.arrays["hand_q_rad"][slot].tolist())))
    return grasps


def _init(state: dict) -> None:
    from manipulation.tasks.kestrel.core.mdp import reference_patches

    _STATE.update(state, geometry=reference_patches.accepted_geometry())


def _patch_chunk(entries: list[dict]) -> list[dict]:
    from manipulation.tasks.kestrel.core.mdp import reference_patches

    return reference_patches.build({"targets": entries}, _STATE["geometry"], _STATE["grasps"], _STATE["urdf"],
                                   _STATE["root"], table_digest=_STATE["table_digest"],
                                   provenance=_STATE["provenance"])["targets"]


def build_patches(target_set_name: str, workers: int, pool_factory=process_pool) -> dict:
    """reference_patches.build_for(target_set_name), its targets built in ``workers`` processes."""
    from manipulation.robots.h22_kinematics import H22_ROOT_LINK_NAME, H22_URDF_PATH
    from manipulation.tasks.kestrel.core.mdp import reference_patches
    from manipulation.tasks.kestrel.core.targets.reference_contacts import read_reference_table
    from manipulation.tasks.kestrel.core.targets.target_set import load as load_target_set

    target_set = load_target_set(target_set_name)
    table_payload, table_digest = read_reference_table(target_set.path)
    provenance = reference_patches.patch_provenance(target_set)
    state = {"grasps": patch_inputs(target_set, table_payload), "urdf": H22_URDF_PATH, "root": H22_ROOT_LINK_NAME,
             "table_digest": table_digest, "provenance": provenance}
    entries = sorted(table_payload["targets"], key=lambda row: int(row["target_id"]))
    chunks = split(entries, workers * 4)
    with pool_factory(min(workers, len(chunks)), initializer=_init, initargs=(state,)) as pool:
        targets = [target for part in pool.map(_patch_chunk, chunks) for target in part]
    _init(state)
    payload = reference_patches.build({"targets": []}, _STATE["geometry"], state["grasps"], H22_URDF_PATH,
                                      H22_ROOT_LINK_NAME, table_digest=table_digest, provenance=provenance)
    payload["targets"] = targets
    return payload


def _replace(path: Path) -> None:
    for stale in (path, Path(str(path) + ".header.json")):
        stale.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target-set", required=True)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    from manipulation.tasks.kestrel.core.mdp import reference_patches
    from manipulation.tasks.kestrel.core.sensing.palmar_contacts import ANNOTATION_PATH
    from manipulation.tasks.kestrel.core.targets import reference_contacts
    from manipulation.tasks.kestrel.core.targets.derived_inputs import read_assembled
    from manipulation.tasks.kestrel.core.targets.stored_arrays import stored_arrays_equal
    from manipulation.tasks.kestrel.core.targets.target_set import load as load_target_set

    started = time.time()
    target_set = load_target_set(args.target_set)
    annotation = Path(ANNOTATION_PATH).read_bytes()
    report = {"target_set": target_set.digest, "annotation_sha256": hashlib.sha256(annotation).hexdigest()}

    table_path = target_set.derived_path(reference_contacts.KIND)
    header, old_bytes = read_assembled(table_path, reference_contacts.KIND, target_set=target_set.digest)
    old = json.loads(old_bytes)
    payload = rebound_reference_table(old, annotation)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    report["reference_table"] = {"targets": len(payload["targets"]), "geometry_sha256_was": old["geometry_sha256"],
                                 "rewritten": text.encode() != old_bytes}
    if report["reference_table"]["rewritten"]:
        _replace(table_path)
        reference_contacts.write_reference_table(target_set, payload, provenance=[*header.provenance, {
            "producer": "regen/refs.py", "inputs": {"annotation_sha256": report["annotation_sha256"]},
            "parameters": {"rule": "contacts kept; each contact's finger checked against the annotation's body "
                                   "binding; geometry_sha256 rebound", "geometry_sha256_was": old["geometry_sha256"]}}])
    report["reference_table_s"] = round(time.time() - started, 1)
    workers = cpu_workers(args.workers)
    t0 = time.time()
    patches = build_patches(args.target_set, workers)
    arrays = reference_patches.patch_arrays(patches)
    patch_path = reference_patches.patch_table_path(args.target_set)
    rewrite = not patch_path.exists() or not stored_arrays_equal(patch_path, arrays)
    if rewrite:
        _replace(patch_path)
        reference_patches.write_patch_table(args.target_set, arrays)
    report["patch_table"] = {"targets": len(patches["targets"]), "rewritten": rewrite, "workers": workers,
                             "seconds": round(time.time() - t0, 1)}
    # What the env checks at load (reference_contact.py): both headers bound to the set, the patches to the table's
    # header digest, both to the annotation.
    from manipulation.tasks.kestrel.core.mdp.reference_contact import read_reference_patches

    table, table_digest = reference_contacts.read_reference_table(target_set.path)
    stored, _, _ = read_reference_patches(target_set.path)
    if (stored["reference_table_digest"] != table_digest or stored["geometry_sha256"] != report["annotation_sha256"]
            or table["geometry_sha256"] != report["annotation_sha256"]):
        raise RuntimeError("The written reference files do not bind to each other and the annotation.")
        raise RuntimeError("The written reference files do not bind to each other and the annotation.")
    report["total_s"] = round(time.time() - started, 1)
    print("[REFS] " + json.dumps(report), flush=True)
    if args.report is not None:
        args.report.write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

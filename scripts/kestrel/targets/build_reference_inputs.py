"""Write the reference contacts and hand patches of a grasp set and of its rest-mode set.

    python scripts/kestrel/targets/build_reference_inputs.py --dataset DATASET --labels LABELS \
        --grasp-set GRASP_SET --rest-set REST_SET

DATASET holds the grasps with their measured contacts, LABELS their labels (newton_producers/build_grasp_labels.py). A
scene of the rest-mode set has the contacts of its grasp: they are given in the object frame. The tables go to the
sets' folders of derived inputs, reference_contacts.json and reference_contact_patches.npz.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from build_rest_mode_targets import write_reference_inputs  # noqa: E402

from manipulation.tasks.kestrel.core.mdp.reference_patches import ANNOTATION_PATH  # noqa: E402
from manipulation.tasks.kestrel.core.targets.reference_contacts import (  # noqa: E402
    build_reference_table,
    write_reference_table,
)
from manipulation.tasks.kestrel.core.targets.target_set import load  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--grasp-set", required=True)
    parser.add_argument("--rest-set", required=True)
    args = parser.parse_args()
    grasps, scenes = load(args.grasp_set), load(args.rest_set)
    if scenes.metadata["parent_digest"] != grasps.digest:
        raise ValueError(f"{args.rest_set} was not built from {args.grasp_set}.")
    table = build_reference_table(grasps, args.labels, args.dataset, annotation_path=ANNOTATION_PATH)
    print(write_reference_table(grasps, table, provenance=[{
        "producer": "build_reference_inputs", "inputs": {"dataset": args.dataset.name},
        "parameters": {"contacts": "measured at the grasp"}}]))
    print(*write_reference_inputs(scenes, grasps), sep="\n")


if __name__ == "__main__":
    main()

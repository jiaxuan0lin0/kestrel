"""Build the objects' signed-distance file of the finger chains' bead depth charge (task/guidance/object_sdf.py):
the learned-potential pack's 1.5 mm grids of the D1 tables' signed distance (wayfield2.mesh_sdf), each cropped to the
cells below the clearance grown by one cell, the values unchanged.

    python scripts/kestrel/task/build_object_sdf.py \
        --source <pack>/out/sdf \
        --output data/datasets/h22_rope_value/object_sdf_1p5mm_v1.npz --clearance 0.008

Runs on a compute node (CPU only).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    from manipulation.tasks.kestrel.task.guidance.hand_nodes import load_hand_nodes
    from manipulation.tasks.kestrel.task.guidance.object_sdf import build_object_sdf

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", required=True, help="the pack's out/sdf directory (obj<o>_15.npz)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--clearance", type=float, default=0.008, help="crop clearance [m], at least every node radius")
    args = parser.parse_args()
    radius = float(load_hand_nodes().radii_m.max())
    if args.clearance < radius:
        raise SystemExit(f"The clearance {args.clearance} is below the largest node radius {radius}.")
    temporary = args.output + ".tmp.npz"
    summary = build_object_sdf(args.source, temporary, args.clearance)
    os.replace(temporary, args.output)
    digest = hashlib.sha256(Path(args.output).read_bytes()).hexdigest()
    print(f"{args.output}: {summary['objects']} objects, {summary['cells'] / 1e6:.1f} M cells "
          f"({summary['cells'] * 4 / 2 ** 20:.0f} MiB; the full grids {summary['full_cells'] * 4 / 2 ** 20:.0f} MiB), "
          f"clearance {args.clearance} m (largest node radius {radius:.5f} m), sha256 {digest}")


if __name__ == "__main__":
    main()

"""Generate all H22 trajectories listed in the planning worklist."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from motion_planning.plan.workflow import (
    DEFAULT_PLANNING_WORKLIST,
    plan_trajectories_from_worklist,
)


parser = argparse.ArgumentParser(
    description="Plan every numeric target-pose ID in the planning worklist."
)
parser.add_argument(
    "--worklist",
    type=Path,
    default=DEFAULT_PLANNING_WORKLIST,
    help=(
        "Planning worklist JSON "
        "(default: motion_planning/worklists/trajectory_planning.json)."
    ),
)


def main() -> None:
    args = parser.parse_args()
    results = plan_trajectories_from_worklist(args.worklist)

    print("[H22 TRAJECTORY PLANNING WORKLIST]")
    print(f"  worklist           : {args.worklist.expanduser().resolve()}")
    print(f"  planned            : {len(results)}")
    for result in results:
        print(
            f"  [{result.target_pose_id}] {result.trajectory_path} "
            f"({result.frame_count} frames, {result.duration_s:.6f} s, "
            f"dt={result.dt_s:.9f} s)"
        )


if __name__ == "__main__":
    main()

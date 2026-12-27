"""Extract exact frames from all trajectories listed in the sampling worklist."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from motion_planning.sample.workflow import (
    DEFAULT_SAMPLING_WORKLIST,
    sample_frames_from_worklist,
)


parser = argparse.ArgumentParser(
    description="Extract exact source frames for every ID in the sampling worklist."
)
parser.add_argument(
    "--worklist",
    type=Path,
    default=DEFAULT_SAMPLING_WORKLIST,
    help=(
        "Sampling worklist JSON "
        "(default: motion_planning/worklists/trajectory_sampling.json)."
    ),
)


def main() -> None:
    args = parser.parse_args()
    results = sample_frames_from_worklist(args.worklist)

    print("[H22 TRAJECTORY FRAME-SAMPLING WORKLIST]")
    print(f"  worklist           : {args.worklist.expanduser().resolve()}")
    print(f"  sampled            : {len(results)}")
    for result in results:
        indices = ",".join(str(index) for index in result.source_indices)
        print(
            f"  [{result.trajectory_id}] {result.sampled_frame_path} "
            f"({len(result.source_indices)} frames; source indices: {indices})"
        )


if __name__ == "__main__":
    main()

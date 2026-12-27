"""Freeze a pretrained shape encoder for the policy (whitening of its codes, statistics of the size) into one file. The summary
gives the held-out reconstruction error by the number of code columns."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train.shape_encoder.export import export_frozen_encoder  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="last.pt (or best.pt) of a pretraining run.")
    parser.add_argument("--dataset", type=Path, required=True, help="The shape dataset of that run.")
    parser.add_argument("--output", type=Path, required=True, help="New .pt file (a .json summary is written too).")
    parser.add_argument("--min-snr", type=float, default=10.0,
                        help="Keep latent directions whose between/within-resample variance ratio reaches this.")
    parser.add_argument("--columns", type=int, help="Keep this number of leading latent directions instead.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fps-backend", default="auto", choices=("auto", "cuda", "torch"),
                        help="Furthest-point sampling: pointnet2_ops (cuda) or the pure-PyTorch port (torch).")
    args = parser.parse_args()
    summary = export_frozen_encoder(args.checkpoint, args.dataset, args.output, min_snr=args.min_snr, columns=args.columns,
                                    device=args.device, fps_backend=args.fps_backend)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

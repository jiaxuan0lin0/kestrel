"""Pretrain the shape encoder on signed distances (writes last.pt / best.pt / metrics.jsonl / COMPLETE).

An existing --output holding an unfinished run with the same settings is resumed from its last.pt.
On several GPUs: ``python -m torch.distributed.run --standalone --nproc-per-node N pretrain.py ...`` trains
data-parallel on the same batches as one GPU (see training.py).
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train.shape_encoder.training import PretrainCfg, pretrain  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = PretrainCfg(dataset="", output="")
    for field in dataclasses.fields(PretrainCfg):
        flag = "--" + field.name.replace("_", "-")
        if field.name in ("dataset", "output"):
            parser.add_argument(flag, required=True)
        elif isinstance(getattr(defaults, field.name), bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=getattr(defaults, field.name))
        else:
            parser.add_argument(flag, type=type(getattr(defaults, field.name)), default=getattr(defaults, field.name))
    args = parser.parse_args()
    pretrain(PretrainCfg(**{f.name: getattr(args, f.name) for f in dataclasses.fields(PretrainCfg)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

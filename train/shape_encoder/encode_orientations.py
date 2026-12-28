"""Encode a set of objects in many frames: the policy's shape table (manipulation/tasks/kestrel/shape/policy_table.py).

    python train/shape_encoder/encode_orientations.py --frozen frozen_shape_encoder_v3.pt \
        --clouds surface_clouds.npz --output shape_orientations.pt --orientations 1024

``--clouds`` holds ``object_name`` (N,) and ``points`` (N, 2048, 3) at scale 1. The origin of every frame is the centroid of the
object's cloud; frame k describes a point p of the recorded frame as ``rotations[k] @ (p - centroid)``, and frame 0 has the
recorded axes. A policy that reads frame k must turn its other object-frame inputs alike
(manipulation/tasks/kestrel/core/sensing/object_frame.py).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from manipulation.tasks.kestrel.shape.policy_table import SHAPE_ORIENTATIONS_SCHEMA  # noqa: E402
from train.shape_encoder.corruption import to_centroid  # noqa: E402
from train.shape_encoder.dataset import file_sha256  # noqa: E402
from train.shape_encoder.export import FROZEN_ENCODER_SCHEMA, encode_turned  # noqa: E402
from train.shape_encoder.model import ShapeEncoder  # noqa: E402
from train.shape_encoder.training import random_rotations  # noqa: E402


def encode_orientations(frozen_path: Path, names: list[str], clouds: np.ndarray, *, orientations: int, seed: int,
                        device: str, fps_backend: str) -> dict:
    """The file's content: codes (N, K, columns), the K rotations, centroids (N, 3) and radii (N,) at scale 1."""
    frozen = torch.load(frozen_path, map_location="cpu", weights_only=False)
    if str(frozen.get("schema")).split(".")[-1] != FROZEN_ENCODER_SCHEMA:
        raise ValueError(f"{frozen_path} is not a {FROZEN_ENCODER_SCHEMA} file (got {frozen.get('schema')!r}).")
    model, whitening = frozen["model"], frozen["whitening"]
    encoder = ShapeEncoder(latent_dim=model["latent_dim"], ball_radii=tuple(model["ball_radii"]),
                           fps_backend=fps_backend).to(device)
    encoder.load_state_dict(frozen["encoder"])
    rotations = torch.cat((torch.eye(3)[None],
                           random_rotations(orientations - 1, torch.Generator().manual_seed(seed))))
    unit, shift, radius = to_centroid(torch.as_tensor(clouds, dtype=torch.float64))
    feature = encode_turned(encoder, whitening["mean"].numpy(), whitening["projection"].numpy(), unit, rotations,
                            torch.device(device))
    return {"schema": SHAPE_ORIENTATIONS_SCHEMA, "names": names, "rotations": rotations, "origin": frozen["origin"],
            "feature": torch.as_tensor(feature).float(), "centroid_unit": -shift, "radius_unit": radius,
            "size_mean": frozen["size"]["mean"], "size_std": frozen["size"]["std"],
            "provenance": {"frozen_sha256": file_sha256(frozen_path), "seed": seed}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frozen", type=Path, required=True, help="The frozen encoder file (export_encoder.py).")
    parser.add_argument("--clouds", type=Path, required=True, help="Surface clouds of the objects at scale 1 (.npz).")
    parser.add_argument("--output", type=Path, required=True, help="New .pt file.")
    parser.add_argument("--orientations", type=int, default=1024, help="Frames per object, the recorded axes included.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fps-backend", default="auto", choices=("auto", "cuda", "torch"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with np.load(args.clouds, allow_pickle=False) as data:
        names, clouds = [str(n) for n in data["object_name"]], data["points"].astype(np.float64)
    table = encode_orientations(args.frozen, names, clouds, orientations=args.orientations, seed=args.seed,
                                device=args.device, fps_backend=args.fps_backend)
    partial = args.output.with_suffix(".partial")
    torch.save(table, partial)
    partial.replace(args.output)
    print(f"{len(names)} objects in {args.orientations} frames, {table['feature'].shape[-1]} code columns: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

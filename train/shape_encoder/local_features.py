"""The frozen encoder's local features: what it says about the 128 patches of an object's surface, before it pools them into the one
code of the shape table (encode_orientations.py).

The policy's surface tokens (manipulation/tasks/kestrel/core/rl/model/surface_tokens.py) read them. They are encoded at the start
of a run for the run's objects, from the clouds, in the frames and with the sampling of the shape table: the code that comes out on
the way is the table's. One object in 1,024 frames takes about 1.7 s on an RTX 5090 and 64 MiB as half floats.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from .corruption import to_centroid
from .export import FROZEN_ENCODER_SCHEMA
from .model import ShapeEncoder

PATCHES = 128
"""The encoder's second-level centres. A patch is what the encoder saw within 0.54 radii of its centre."""


def load_frozen_encoder(path: str | Path, device: str | torch.device) -> ShapeEncoder:
    """The encoder of a frozen encoder file (export_encoder.py), for inference. The furthest-point sampling is the PyTorch one, as
    in the published shape table."""
    frozen = torch.load(path, map_location="cpu", weights_only=False)
    if str(frozen.get("schema")).split(".")[-1] != FROZEN_ENCODER_SCHEMA:
        raise ValueError(f"{path} is not a {FROZEN_ENCODER_SCHEMA} file (got {frozen.get('schema')!r}).")
    encoder = ShapeEncoder(latent_dim=frozen["model"]["latent_dim"], ball_radii=tuple(frozen["model"]["ball_radii"]),
                           fps_backend="torch")
    encoder.load_state_dict(frozen["encoder"])
    return encoder.to(device).eval().requires_grad_(False)


def unit_clouds(points: Tensor, device: str | torch.device) -> Tensor:
    """The clouds (N, 2048, 3) about their centroids at unit radius, as the shape table's were encoded."""
    return to_centroid(points.double())[0].to(device, torch.float32)


@torch.no_grad()
def encode_frames(encoder: ShapeEncoder, clouds: Tensor, rotations: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """The clouds (B, 2048, 3) of ``unit_clouds``, each in the frame ``rotations`` (B, 3, 3): the encoder's latents (B, D), the
    patches' features (B, PATCHES, 256) and the points of the cloud at their centres (B, PATCHES).

    The centres are the first points of a cloud in furthest-point order, except where the sampling passes over points near the
    centroid (pointnet2_torch.py)."""
    turned = clouds @ rotations.mT
    latent, centres, features = encoder.encode(turned)
    return latent, features, torch.cdist(centres, turned, compute_mode="donot_use_mm_for_euclid_dist").argmin(-1)


@torch.no_grad()
def encode_local_features(encoder: ShapeEncoder, clouds: Tensor, rotations: Tensor, chunk: int = 64) -> tuple[Tensor, Tensor]:
    """The patches of clouds (N, 2048, 3) of ``unit_clouds`` in every frame of ``rotations`` (K, 3, 3): their features
    (N, K, PATCHES, 256) as half floats and their centres' points (N, K, PATCHES), int16."""
    count, frames = len(clouds), len(rotations)
    features, centres = None, torch.empty(count, frames, PATCHES, dtype=torch.int16, device=clouds.device)
    for row, cloud in enumerate(clouds):
        for start in range(0, frames, chunk):
            turns = rotations[start:start + chunk]
            _, part, points = encode_frames(encoder, cloud.expand(len(turns), -1, -1), turns)
            if features is None:
                features = torch.empty(count, frames, *part.shape[1:], dtype=torch.half, device=clouds.device)
            features[row, start:start + chunk] = part
            centres[row, start:start + chunk] = points
    return features, centres


@torch.no_grad()
def feature_statistics(encoder: ShapeEncoder, clouds: Tensor, rotations: Tensor, draws: int = 8, chunk: int = 64
                       ) -> tuple[Tensor, Tensor]:
    """The mean and the standard deviation (256,) of the features over the patches of ``clouds``, each in ``draws`` frames: over
    the 196 objects of the published library either half of eight draws gives the same deviations to 1 %."""
    objects = torch.arange(draws * len(clouds), device=clouds.device)
    features = torch.cat([encode_frames(encoder, clouds[part % len(clouds)], rotations[part % len(rotations)])[1]
                          for part in objects.split(chunk)]).flatten(0, 1)
    return features.mean(0), features.std(0)


__all__ = ["PATCHES", "encode_frames", "encode_local_features", "feature_statistics", "load_frozen_encoder", "unit_clouds"]

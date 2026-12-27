"""Freeze a pretrained shape encoder for the policy: the encoder, the whitening of its codes and the statistics of the size.

Every cloud is encoded about its own centroid at unit radius (``corruption.to_centroid``), the frame the encoder is trained in.

* code = ``(z - mean) @ projection``: a PCA of the training objects' latents, each kept direction scaled to unit variance. An
  encoder trained on turned clouds is measured on them too: every object in ``turns_per_object`` random frames. Kept are the
  leading ``columns`` directions, or without that number the directions whose variance between objects is at least ``min_snr``
  times their variance over the resampled clouds of one object;
* size = ``(radius - mean) / std`` with the radius about the centroid in metres; the statistics run over every training object,
  eligible scale and enlargement the policy uses.

All statistics come from training objects only and are fixed afterwards. The summary also gives the held-out reconstruction error of
the codes cut to several widths, to choose ``columns`` by.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .corruption import to_centroid
from .dataset import load_shape_dataset
from .model import LocalField, SdfDecoder, ShapeEncoder
from .training import SHAPE_CHECKPOINT_SCHEMA, _Data, _SdfModel, evaluate, random_rotations, turn_points

FROZEN_ENCODER_SCHEMA = "kestrel.frozen_shape_encoder/v3"
ORIGIN_RULE = "surface_centroid_mean_of_the_2048_furthest_point_samples"
"""The origin of every encoded frame, stated in the encoder file and in the tables made with it."""


@torch.no_grad()
def encode_all(encoder: ShapeEncoder, canonical: np.ndarray, resampled: np.ndarray, device: torch.device,
               chunk: int = 128, rotation: torch.Tensor | None = None) -> np.ndarray:
    """Latents of every object's recorded cloud and resamples, shape (objects, 1 + K, D), encoder in eval mode; each cloud about
    its centroid at unit radius, turned by its object's row of ``rotation`` (objects, 3, 3) if given."""
    encoder.eval()
    out = []
    for start in range(0, len(canonical), chunk):
        clouds = [torch.as_tensor(canonical[start:start + chunk], device=device)]
        clouds += [torch.as_tensor(resampled[start:start + chunk, k], dtype=torch.float32, device=device)
                   for k in range(resampled.shape[1])]
        turn = None if rotation is None else rotation[start:start + chunk].to(device)
        out.append(torch.stack([encoder(turn_points(to_centroid(c)[0], turn)) for c in clouds], dim=1).double().cpu())
    return torch.cat(out).numpy()


def fit_whitening(latents: np.ndarray, train: np.ndarray, *, min_snr: float,
                  columns: int | None = None) -> dict[str, np.ndarray]:
    """PCA whitening of the recorded-cloud latents of the training objects.

    Args:
        latents: (objects, versions, D); version 0 is the recorded cloud.
        train: Boolean mask of training objects.
        min_snr: Minimum between-object / within-object variance ratio of a kept direction, without ``columns``.
        columns: Keep this number of leading directions.
    """
    z = latents[train, 0]
    mean = z.mean(axis=0)
    eigenvalues, vectors = np.linalg.eigh(np.cov(z - mean, rowvar=False, bias=True))
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, vectors = np.clip(eigenvalues[order], 0.0, None), vectors[:, order]
    projected = (latents[train] - mean) @ vectors                      # (train, versions, D)
    within = projected.var(axis=1).mean(axis=0)
    snr = eigenvalues / np.maximum(within, 1e-30)
    # Numerically null directions (rank-deficient covariance) are never whitened.
    valid = eigenvalues > 1e-9 * eigenvalues.max()
    if columns is None:
        keep = valid & (snr >= min_snr)
        if not keep.any():
            raise ValueError(f"No latent direction reaches the between/within variance ratio {min_snr}.")
    else:
        keep = np.arange(len(eigenvalues)) < columns
        if not 0 < columns <= valid.sum():
            raise ValueError(f"The latents have {int(valid.sum())} directions; {columns} columns were asked for.")
    projection = vectors[:, keep] / np.sqrt(eigenvalues[keep])
    return {"mean": mean, "projection": projection, "eigenvalues": eigenvalues, "vectors": vectors, "within_variance": within,
            "snr": snr, "kept": keep}


def size_statistics(radius_unit: np.ndarray, scales: np.ndarray, train: np.ndarray, factors: np.ndarray) -> tuple[float, float]:
    """Mean and standard deviation of the radius (metres) over the training objects and their eligible scales times
    ``factors``."""
    objects, column = np.nonzero(np.isfinite(scales) & train[:, None])
    rows = np.asarray(factors)[:, None] * scales[objects, column] * radius_unit[objects]
    return float(rows.mean()), float(rows.std())


@torch.no_grad()
def encode_turned(encoder: ShapeEncoder, mean: np.ndarray, projection: np.ndarray, clouds: torch.Tensor,
                  rotations: torch.Tensor, device: torch.device, chunk: int = 64) -> np.ndarray:
    """Codes (objects, frames, columns) of centred unit-radius clouds (objects, points, 3), each in every frame of ``rotations``
    (frames, 3, 3)."""
    encoder.eval()
    turns = rotations.to(device, torch.float32)
    codes = []
    for cloud in clouds.to(device, torch.float32):
        latent = torch.cat([encoder(turn_points(cloud.expand(len(part), -1, -1), part)) for part in turns.split(chunk)])
        codes.append((latent.double().cpu().numpy() - mean) @ projection)
    return np.stack(codes)


class _CutEncoder(nn.Module):
    """The encoder with its latent cut to the leading directions of a PCA: what a code of that width still says."""

    def __init__(self, encoder: ShapeEncoder, mean: np.ndarray, vectors: np.ndarray):
        super().__init__()
        self.encoder, self.latent_dim = encoder, encoder.latent_dim
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("kept", torch.as_tensor(vectors @ vectors.T, dtype=torch.float32))

    def encode(self, points):
        latent, centres, tokens = self.encoder.encode(points)
        return self.mean + (latent - self.mean) @ self.kept, centres, tokens

    def forward(self, points):
        return self.encode(points)[0]


def reconstruction_by_width(modules: _SdfModel, dataset: Path, whitening: dict[str, np.ndarray], widths: list[int],
                            truncation: float, device: torch.device, rotate: bool) -> dict[int, dict[str, float]]:
    """Held-out errors of the global decoder, which reads nothing but the latent, with the latent cut to its leading ``widths``
    directions. Every validation object in the same random frame."""
    data = _Data(str(dataset), device)
    turns = random_rotations(len(data.val), torch.Generator().manual_seed(2000)).to(device) if rotate else None
    errors = {}
    for width in widths:
        encoder = _CutEncoder(modules.encoder, whitening["mean"], whitening["vectors"][:, :width]).to(device)
        cut = _SdfModel(encoder, modules.field, modules.decoder, modules.global_decoder)
        errors[width] = evaluate(cut, data, data.val, truncation, rotation=turns)["global"]
    return errors


def export_frozen_encoder(checkpoint: Path, dataset: Path, output: Path, *, min_snr: float = 10.0, columns: int | None = None,
                          device: str = "cuda:0", fps_backend: str = "auto", turns_per_object: int = 4,
                          scale_factors: int = 5, widths: tuple[int, ...] = (16, 26, 32, 48, 64, 96, 128)) -> dict:
    """Write the frozen encoder file and return its summary.

    Args:
        columns: Width of the code; without it ``min_snr`` decides.
        turns_per_object: Random frames per object behind the statistics of an encoder trained on turned clouds.
        scale_factors: Evenly spaced enlargements from 1 to the run's ``scale_factor_max`` in the size statistics.
        widths: Code widths whose held-out reconstruction error the summary gives.
    """
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state.get("schema") != SHAPE_CHECKPOINT_SCHEMA:
        raise ValueError(f"{checkpoint} is not a {SHAPE_CHECKPOINT_SCHEMA} checkpoint (got {state.get('schema')!r}).")
    arrays, manifest = load_shape_dataset(Path(dataset))
    torch_device = torch.device(device)
    shapes = state["model"]
    encoder = ShapeEncoder(latent_dim=shapes["latent_dim"], ball_radii=tuple(shapes["ball_radii"]),
                           fps_backend=fps_backend)
    field = LocalField(local_dim=shapes["local_dim"], neighbours=shapes["local_neighbours"], hidden=shapes["local_hidden"])
    decoder = SdfDecoder(latent_dim=shapes["latent_dim"] + shapes["local_dim"])
    global_decoder = SdfDecoder(latent_dim=shapes["latent_dim"])
    modules = _SdfModel(encoder, field, decoder, global_decoder)
    for name in ("encoder", "field", "decoder", "global_decoder"):
        getattr(modules, name).load_state_dict(state[name])
    modules.to(torch_device)
    canonical, config = arrays["canonical"], state["config"]
    count = len(canonical)
    turns = ([random_rotations(count, torch.Generator().manual_seed(1000 + k)) for k in range(turns_per_object)]
             if config["rotate"] else [None])
    latents = np.concatenate([encode_all(encoder, canonical, arrays["resampled"], torch_device, rotation=t) for t in turns])
    split = arrays["split"]
    train = split == 0
    whitening = fit_whitening(latents, np.tile(train, len(turns)), min_snr=min_snr, columns=columns)
    # The recorded clouds are in units of their radius about the recorded origin.
    _, shift, radius = to_centroid(torch.as_tensor(canonical, dtype=torch.float64))
    recorded_radius = torch.as_tensor(arrays["radius_unit"])
    centroid, radius = -shift * recorded_radius[:, None], radius * recorded_radius
    factors = np.linspace(1.0, config["scale_factor_max"], scale_factors)
    size_mean, size_std = size_statistics(radius.numpy(), arrays["scales"], train, factors)
    features = (latents - whitening["mean"]) @ whitening["projection"]           # (frames x objects, versions, columns)

    def snr_of(mask):
        if mask.sum() < 2:
            return None
        f = features[mask]
        return float(f[:, 0].var(axis=0).sum() / max(f.var(axis=1).mean(axis=0).sum(), 1e-30))

    widths = sorted({w for w in widths if w <= latents.shape[-1]} | {int(whitening["kept"].sum())})
    summary = {
        "columns": int(whitening["kept"].sum()),
        "columns_by": f"snr >= {min_snr}" if columns is None else "the number asked for",
        "latent_dim": int(latents.shape[-1]),
        "kept_variance_share": float(whitening["eigenvalues"][whitening["kept"]].sum() / whitening["eigenvalues"].sum()),
        "held_out_error_by_columns": {str(w): e for w, e in reconstruction_by_width(
            modules, Path(dataset), whitening, widths, config["truncation"], torch_device, config["rotate"]).items()},
        "variance_share_by_columns": {str(w): float(whitening["eigenvalues"][:w].sum() / whitening["eigenvalues"].sum())
                                      for w in widths},
        "snr_at_column": {str(w): float(whitening["snr"][w - 1]) for w in widths},
        "feature_snr": {name: snr_of(np.tile(split == i, len(turns))) for i, name in enumerate(("train", "val", "test"))},
        "statistics": {"turned_frames_per_object": len(turns) if config["rotate"] else 0,
                       "scale_factors": factors.tolist()},
        "origin": ORIGIN_RULE,
        "size_mean_m": size_mean,
        "size_std_m": size_std,
        "checkpoint_step": int(state["step"]),
        "checkpoint_metrics": state["metrics"],
        "fps_backend": {"pretraining": shapes["fps_backend"], "export": encoder.fps_backend},
    }
    torch.save({
        "schema": FROZEN_ENCODER_SCHEMA,
        "origin": ORIGIN_RULE,
        "encoder": state["encoder"],
        "model": {"latent_dim": shapes["latent_dim"], "ball_radii": shapes["ball_radii"],
                  "fps_backend": shapes["fps_backend"], "export_fps_backend": encoder.fps_backend},
        "whitening": {k: torch.as_tensor(v.copy()) for k, v in whitening.items()},
        "size": {"mean": size_mean, "std": size_std, "descriptor": "radius about the centroid in metres"},
        "objects": {"names": [str(n) for n in arrays["object_name"]], "split": torch.as_tensor(split),
                    "radius_unit": radius, "centroid_unit": centroid},
        "dataset": {"canonical_sha256": manifest["canonical_sha256"], "shapes_npz_sha256": manifest["shapes_npz_sha256"],
                    "config": manifest["config"]},
        # the folders by name only: the file is published
        "pretrain_config": config | {k: Path(config[k]).name for k in ("dataset", "output")},
        "summary": summary,
    }, output)
    (output.with_suffix(".json")).write_text(json.dumps(summary, indent=2) + "\n")
    return summary


__all__ = ["FROZEN_ENCODER_SCHEMA", "ORIGIN_RULE", "encode_all", "encode_turned", "export_frozen_encoder", "fit_whitening",
           "reconstruction_by_width", "size_statistics"]

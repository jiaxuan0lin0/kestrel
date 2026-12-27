"""Signed-distance pretraining of the shape encoder with a local shape field (only the encoder and the field are kept).

The encoder gives a global latent z and 128 local tokens; the local field turns the tokens near a query point into a
local feature l(x). Two decoders are trained together: the joint decoder reads [z, l(x)] and is the reconstruction
the local features are learned for; the global decoder reads z alone (the auxiliary head), so that z stays a full
shape code by itself instead of leaving the detail to l(x). The loss is the joint decoder's truncated L1 plus
``global_weight`` times the global decoder's.

A run directory holds ``config.json``, ``metrics.jsonl``, ``best.pt`` (lowest validation L1 of the joint decoder),
``last.pt`` (with the optimizer and sampling state, written at every evaluation) and, once all steps are done,
``COMPLETE``. Starting a run in a directory that holds an unfinished run with the same settings resumes it from
``last.pt``.

Every cloud is moved to its surface centroid and scaled to unit radius (``corruption.to_centroid``), its queries with it.
Every drawn cloud is then turned by a random rotation about that origin: the axes of a mesh
are the choice of whoever made it, so the code must describe a shape in any frame. Evaluation turns every held-out object
by a fixed random rotation and also reports the recorded frame.

With ``surface_errors`` most clouds also get the small errors of a reconstructed surface (see ``corruption.py``),
while the distances stay those of the true shape. Evaluation then also reports the held-out objects with errors.

One process trains on one GPU. Launched by torchrun with one process per GPU, the run is data-parallel and trains on
the same batches with the same objective: every process draws the whole batch from the same seeded generator and
trains on a contiguous share of its objects, batch-norm statistics are synchronized over the whole batch, and the
loss shares are scaled so that the averaged gradient is the batch-mean gradient. Evaluation is split over the
processes by object. Only rank 0 writes files; a resumed run restores the same ``last.pt`` in every process.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel

from .corruption import CorruptionCfg, corrupt, draw_offset, draw_severity, to_centroid
from .dataset import load_shape_dataset
from .model import (
    SHAPE_BALL_RADII,
    SHAPE_LATENT_DIM,
    SHAPE_LOCAL_DIM,
    SHAPE_LOCAL_HIDDEN,
    SHAPE_LOCAL_NEIGHBOURS,
    LocalField,
    SdfDecoder,
    ShapeEncoder,
    joint_latent,
)

# The stored files carry this name: a file-format identifier.
SHAPE_CHECKPOINT_SCHEMA = "tabletop_task.shape_encoder/v2-local"
COMPLETE_MARKER = "COMPLETE"
_RESUME_IGNORED = ("output", "device")
"""Settings that may differ when a run is resumed; every other setting must match the run's config.json."""


@dataclass
class PretrainCfg:
    """Pretraining settings; distances are in unit-radius space unless the name says metres."""

    dataset: str
    output: str
    steps: int = 40000
    batch_objects: int = 64
    """Objects per step over all processes."""
    queries_per_object: int = 4096
    lr: float = 1e-3
    min_lr: float = 1e-5
    warmup_steps: int = 500
    truncation: float = 0.1
    """Signed distances are compared after clamping to [-truncation, truncation]."""
    jitter_m: float = 0.001
    """Gaussian surface noise added to the input cloud, metres at a random scale of the object (see scale_factor_max)."""
    rotate: bool = True
    """Turn every training cloud and its queries by one uniform random rotation about the object-frame origin."""
    surface_errors: bool = True
    """Give the training clouds the errors of a reconstructed surface (``corruption.CorruptionCfg``). They include the
    noise per point, so ``jitter_m`` is then not used."""
    scale_factor_max: float = 1.3
    """The policy uses an object at 1 to this multiple of its eligible scales. The cloud is normalized, so the scale only
    sets the relative size of the metric noise here, and the size statistics in the export."""
    eval_interval: int = 1000
    """Steps between evaluations; ``best.pt`` and ``last.pt`` are written at each."""
    log_interval: int = 100
    seed: int = 42
    device: str = "cuda:0"
    """Device of a single-process run; a torchrun process uses cuda:LOCAL_RANK."""
    latent_dim: int = SHAPE_LATENT_DIM
    local_dim: int = SHAPE_LOCAL_DIM
    """Width of the local feature l(x)."""
    local_neighbours: int = SHAPE_LOCAL_NEIGHBOURS
    """Second-level centres a query point attends to."""
    global_weight: float = 1.0
    """Weight of the global decoder's loss (the auxiliary head that keeps z a full shape code)."""
    fps_backend: str = "auto"
    """Furthest-point sampling: auto (pointnet2_ops if installed, else the pure-PyTorch port), cuda or torch."""


class _Data:
    """Dataset arrays on the training device."""

    def __init__(self, path: str, device: torch.device):
        arrays, self.manifest = load_shape_dataset(Path(path))
        self.names = [str(n) for n in arrays["object_name"]]
        self.canonical = torch.as_tensor(arrays["canonical"], device=device)
        self.resampled = torch.as_tensor(arrays["resampled"], device=device)
        self.query = torch.as_tensor(arrays["query"], device=device)
        self.sdf = torch.as_tensor(arrays["sdf"], device=device)
        self.radius = torch.as_tensor(arrays["radius_unit"], dtype=torch.float32, device=device)
        scales = np.asarray(arrays["scales"], dtype=np.float64)
        self.scale_count = torch.as_tensor(np.isfinite(scales).sum(1), device=device)
        self.scales = torch.as_tensor(np.nan_to_num(scales, nan=1.0), dtype=torch.float32, device=device)
        self.median_scale = torch.as_tensor(np.nanmedian(scales, axis=1), dtype=torch.float32, device=device)
        self.near_queries = int(arrays["near_queries"])
        split = torch.as_tensor(arrays["split"], device=device)
        self.train = torch.nonzero(split == 0).flatten()
        self.val = torch.nonzero(split == 1).flatten()
        self.versions = 1 + self.resampled.shape[1]

    def cloud(self, objects: Tensor, version: Tensor) -> Tensor:
        """Version 0 is the recorded cloud, 1..K the resamples."""
        clouds = self.canonical[objects].clone()
        pick = version > 0
        if pick.any():
            clouds[pick] = self.resampled[objects[pick], version[pick] - 1].float()
        return clouds


def random_rotations(count: int, generator: torch.Generator | None = None, device: torch.device | str = "cpu") -> Tensor:
    """Uniform random rotation matrices, shape (count, 3, 3), from normalized Gaussian quaternions."""
    w, x, y, z = nn.functional.normalize(torch.randn(count, 4, device=device, generator=generator), dim=-1).unbind(-1)
    return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), dim=-1).unflatten(-1, (3, 3))


def turn_points(points: Tensor, rotation: Tensor | None) -> Tensor:
    """Points (B, N, 3) turned by the rotation (B, 3, 3) of their row; unchanged without one."""
    return points if rotation is None else points @ rotation.mT


def _lr(cfg: PretrainCfg, step: int) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _share(count: int, rank: int, world: int) -> slice:
    """Contiguous share of ``count`` rows for process ``rank`` of ``world`` (shares differ by at most one row)."""
    return slice(count * rank // world, count * (rank + 1) // world)


def _gather_rows(local: Tensor, counts: list[int]) -> Tensor:
    """Every process's rows concatenated in rank order; ``counts`` holds each process's row count."""
    padded = local.new_zeros((max(counts), *local.shape[1:]))
    padded[: len(local)] = local
    parts = [torch.empty_like(padded) for _ in counts]
    dist.all_gather(parts, padded)
    return torch.cat([part[:count] for part, count in zip(parts, counts)])


class _SdfModel(nn.Module):
    """Encoder, local field, joint decoder ([z, l(x)] -> distance) and global decoder (z -> distance) as one module,
    so that data parallelism averages all their gradients together."""

    def __init__(self, encoder: ShapeEncoder, field: LocalField, decoder: SdfDecoder, global_decoder: SdfDecoder):
        super().__init__()
        self.encoder = encoder
        self.field = field
        self.decoder = decoder
        self.global_decoder = global_decoder

    def forward(self, clouds: Tensor, query: Tensor) -> tuple[Tensor, Tensor]:
        """Joint and global signed distances (B, Q) of queries (B, Q, 3) for clouds (B, N, 3)."""
        latent, centres, tokens = self.encoder.encode(clouds)
        local = self.field(centres, self.field.project(tokens), query)
        return self.decoder(joint_latent(latent, local), query), self.global_decoder(latent, query)


def _metrics_of(pred: Tensor, gt: Tensor, obj: Tensor, data: _Data, truncation: float) -> dict[str, Tensor]:
    """Per-object truncated L1 (unit radius and mm at the median scale), near-surface sign agreement, uniform IoU."""
    near = data.near_queries
    err = (pred.clamp(-truncation, truncation) - gt.clamp(-truncation, truncation)).abs()
    band = gt[:, :near].abs() > 0.005
    agree = (torch.sign(pred[:, :near]) == torch.sign(gt[:, :near])) & band
    inside_pred, inside_gt = pred[:, near:] < 0, gt[:, near:] < 0
    return {"l1": err.mean(1), "l1_mm": err.mean(1) * data.radius[obj] * data.median_scale[obj] * 1000.0,
            "sign": agree.sum(1) / band.sum(1).clamp_min(1),
            "iou": (inside_pred & inside_gt).sum(1) / (inside_pred | inside_gt).sum(1).clamp_min(1)}


@torch.no_grad()
def _evaluate_objects(model: _SdfModel, data: _Data, objects: Tensor, truncation: float, chunk_objects: int,
                      chunk_queries: int, rotation: Tensor | None,
                      surface: Tensor | None = None) -> dict[str, Tensor]:
    """Per-object metrics of both decoders and the latents of ``objects``, every module in eval mode; each object in the
    frame turned by its row of ``rotation`` and seen as its row of ``surface``. Errors are in units of the recorded radius."""
    model.eval()
    out: dict[str, list[Tensor]] = {}
    for start in range(0, len(objects), chunk_objects):
        obj = objects[start:start + chunk_objects]
        turn = None if rotation is None else rotation[start:start + chunk_objects]
        clouds, shift, radius = to_centroid(data.cloud(obj, torch.zeros_like(obj)) if surface is None
                                            else surface[start:start + chunk_objects])
        latent, centres, tokens = model.encoder.encode(turn_points(clouds, turn))
        others = [model.encoder(turn_points(to_centroid(data.cloud(obj, torch.full_like(obj, v)))[0], turn))
                  for v in range(1, data.versions)]
        projected = model.field.project(tokens)
        joint, globl = [], []
        for q in range(0, data.query.shape[1], chunk_queries):
            query = turn_points((data.query[obj, q:q + chunk_queries].float() + shift[:, None]) / radius[:, None, None], turn)
            joint.append(model.decoder(joint_latent(latent, model.field(centres, projected, query)), query))
            globl.append(model.global_decoder(latent, query))
        gt = data.sdf[obj]
        joint, globl = torch.cat(joint, 1) * radius[:, None], torch.cat(globl, 1) * radius[:, None]
        rows = {**_metrics_of(joint, gt, obj, data, truncation),
                **{f"global_{k}": v for k, v in _metrics_of(globl, gt, obj, data, truncation).items()},
                "latent": torch.stack([latent, *others], dim=1)}
        for key, value in rows.items():
            out.setdefault(key, []).append(value)
    model.train()
    if not out:  # an empty share of a distributed evaluation
        empty = torch.empty(0, device=data.sdf.device)
        keys = ("l1", "l1_mm", "sign", "iou")
        return {**{k: empty for k in keys}, **{f"global_{k}": empty for k in keys},
                "latent": torch.empty((0, data.versions, model.encoder.latent_dim), device=data.sdf.device)}
    return {key: torch.cat(value) for key, value in out.items()}


@torch.no_grad()
def evaluate(model: _SdfModel, data: _Data, objects: Tensor, truncation: float, chunk_objects: int = 64,
             chunk_queries: int = 2048, rotation: Tensor | None = None,
             surface: Tensor | None = None) -> dict:
    """Held-out reconstruction of both decoders and latent consistency on the recorded clouds (no jitter), every object
    turned by its row of ``rotation`` (objects, 3, 3) if given. ``surface`` (objects, N, 3) replaces the recorded clouds, for
    example by clouds with surface errors: the distances stay those of the true shape, and the latent consistency then
    compares the code of that cloud with the codes of the clean ones.

    The top-level metrics are the joint decoder's; ``global`` holds the global decoder's. Under torch.distributed
    every process evaluates a contiguous share of ``objects``, and every process returns the metrics over all of them.
    """
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        rank, world = dist.get_rank(), dist.get_world_size()
        shares = [_share(len(objects), r, world) for r in range(world)]
        local = _evaluate_objects(model, data, objects[shares[rank]], truncation, chunk_objects, chunk_queries,
                                  None if rotation is None else rotation[shares[rank]],
                                  None if surface is None else surface[shares[rank]])
        per_object = {key: _gather_rows(value, [s.stop - s.start for s in shares]) for key, value in local.items()}
    else:
        per_object = _evaluate_objects(model, data, objects, truncation, chunk_objects, chunk_queries, rotation, surface)
    z = per_object["latent"]                                 # (objects, versions, D)
    within = z.var(dim=1, unbiased=False).sum(-1).mean()
    between = z.mean(dim=1).var(dim=0, unbiased=False).sum()

    def summary(prefix: str) -> dict[str, float]:
        return {"l1": float(per_object[f"{prefix}l1"].mean()),
                "l1_mm_at_median_scale": float(per_object[f"{prefix}l1_mm"].mean()),
                "near_sign_accuracy": float(per_object[f"{prefix}sign"].mean()),
                "uniform_iou": float(per_object[f"{prefix}iou"].mean())}

    return {**summary(""), "latent_between_over_within": float(between / within.clamp_min(1e-12)),
            "global": summary("global_")}


def _loss_share(model: nn.Module, clouds: Tensor, query: Tensor, target: Tensor, share: slice, world: int,
                truncation: float, global_weight: float) -> tuple[Tensor, Tensor, Tensor]:
    """Total loss of this process's ``share`` of the batch and its joint / global parts.

    One process: batch means. Several: this share's parts of the batch means (the parts add up to them), whose
    gradient times ``world``, averaged over the processes, is the gradient of the batch means. ``target`` holds the
    whole batch, already truncated."""
    joint, globl = model(clouds[share], query[share])
    goal = target[share]
    joint_error = (joint.clamp(-truncation, truncation) - goal).abs()
    global_error = (globl.clamp(-truncation, truncation) - goal).abs()
    if world == 1:
        joint_part, global_part = joint_error.mean(), global_error.mean()
    else:
        count = joint_error.new_tensor(target.numel())
        joint_part, global_part = joint_error.sum() / count, global_error.sum() / count
    return joint_part + global_weight * global_part, joint_part, global_part


def _init_processes() -> tuple[int, int, torch.device | None]:
    """(rank, world size, device) of a torchrun process; (0, 1, None) for a plain single-process run."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world == 1:
        return 0, 1, None
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    return dist.get_rank(), world, device


def _settings(config: dict) -> dict:
    return {key: value for key, value in config.items() if key not in _RESUME_IGNORED}


def _open_run(cfg: PretrainCfg, output: Path) -> dict | None:
    """Create the run directory, or return the ``last.pt`` state of an unfinished run with the same settings.

    An unfinished run that never reached its first evaluation (no ``last.pt``) starts over from step 0.
    """
    if not output.exists():
        output.mkdir(parents=True)
        (output / "config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n")
        return None
    if (output / COMPLETE_MARKER).exists():
        raise FileExistsError(f"{output} holds a finished pretraining run.")
    saved = output / "config.json"
    if not saved.exists() or _settings(json.loads(saved.read_text())) != _settings(asdict(cfg)):
        raise ValueError(f"{output} exists with other settings (or is not a run directory); use a new --output.")
    if not (output / "last.pt").exists():
        (output / "metrics.jsonl").unlink(missing_ok=True)
        return None
    state = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
    if state.get("schema") != SHAPE_CHECKPOINT_SCHEMA or "optimizer" not in state:
        raise ValueError(f"{output / 'last.pt'} is not a resumable {SHAPE_CHECKPOINT_SCHEMA} checkpoint.")
    return state


def _open_run_distributed(cfg: PretrainCfg, output: Path, main: bool) -> dict | None:
    """:func:`_open_run` in rank 0, the only process that writes; every process returns its outcome (the other
    processes read the same ``last.pt`` when the run resumes) or raises its error."""
    state, outcome = None, None
    if main:
        try:
            state = _open_run(cfg, output)
            outcome = "new" if state is None else "resume"
        except (FileExistsError, ValueError) as error:
            outcome = error
    box = [outcome]
    dist.broadcast_object_list(box, src=0)
    if isinstance(box[0], Exception):
        raise box[0]
    if box[0] == "new" or main:
        return state
    return torch.load(output / "last.pt", map_location="cpu", weights_only=False)


def _keep_metrics_until(path: Path, step: int) -> None:
    """Drop the records logged after ``step`` (they are logged again when the resumed run passes them)."""
    if not path.exists():
        return
    lines = [line for line in path.read_text().splitlines() if line and json.loads(line)["step"] <= step]
    path.write_text("".join(line + "\n" for line in lines))


def build_modules(cfg: PretrainCfg) -> tuple[ShapeEncoder, LocalField, SdfDecoder, SdfDecoder]:
    """The encoder, local field, joint decoder and global decoder of a run with these settings."""
    encoder = ShapeEncoder(latent_dim=cfg.latent_dim, fps_backend=cfg.fps_backend)
    field = LocalField(local_dim=cfg.local_dim, neighbours=cfg.local_neighbours)
    return encoder, field, SdfDecoder(latent_dim=cfg.latent_dim + cfg.local_dim), SdfDecoder(latent_dim=cfg.latent_dim)


def pretrain(cfg: PretrainCfg) -> Path:
    """Train the modules; write ``last.pt``, ``best.pt``, ``metrics.jsonl`` and finally ``COMPLETE``."""
    rank, world, process_device = _init_processes()
    main = rank == 0
    output = Path(cfg.output)
    resume = _open_run(cfg, output) if world == 1 else _open_run_distributed(cfg, output, main)
    device = torch.device(cfg.device) if process_device is None else process_device
    torch.manual_seed(cfg.seed)
    generator = torch.Generator(device=device).manual_seed(cfg.seed)
    data = _Data(cfg.dataset, device)
    if not len(data.train) or not len(data.val):
        raise ValueError("The dataset needs training and validation objects.")
    if cfg.batch_objects < world:
        raise ValueError(f"{world} processes need at least {world} batch objects.")
    encoder, field, decoder, global_decoder = (m.to(device) for m in build_modules(cfg))
    if world > 1:
        encoder = nn.SyncBatchNorm.convert_sync_batchnorm(encoder)
    modules = _SdfModel(encoder, field, decoder, global_decoder)
    optimizer = torch.optim.AdamW(modules.parameters(), lr=cfg.lr, weight_decay=0.0)
    best, first, elapsed_before = math.inf, 0, 0.0
    if resume is not None:
        for name in ("encoder", "field", "decoder", "global_decoder"):
            getattr(modules, name).load_state_dict(resume[name])
        optimizer.load_state_dict(resume["optimizer"])
        generator.set_state(resume["generator"])
        best, first, elapsed_before = float(resume["best_val_l1"]), int(resume["step"]), float(resume["elapsed_s"])
        if main:
            _keep_metrics_until(output / "metrics.jsonl", first)
    model = (DistributedDataParallel(modules, device_ids=[device.index], broadcast_buffers=False) if world > 1
             else modules)
    if main:
        print(f"[SHAPE] {len(data.train)} train / {len(data.val)} val objects; furthest-point sampling "
              f"{encoder.fps_backend}; local field {cfg.local_dim}-d over {cfg.local_neighbours} centres, global head "
              f"weight {cfg.global_weight}; " + (f"resuming at step {first}" if first else "new run"), flush=True)
        if world > 1:
            print(f"[SHAPE] data-parallel over {world} GPUs: {cfg.batch_objects} objects per step in shares of "
                  f"{cfg.batch_objects // world} to {-(-cfg.batch_objects // world)}, synchronized batch norm",
                  flush=True)
    log = open(output / "metrics.jsonl", "a") if main else None
    points = data.canonical.shape[1]
    # The same turned frames at every evaluation, so that the numbers compare over the run.
    held_out_turns = (random_rotations(len(data.val), torch.Generator(device=device).manual_seed(cfg.seed + 1), device)
                      if cfg.rotate else None)
    errors = CorruptionCfg()
    held_out_surface = None
    if cfg.surface_errors:  # full severity, the same clouds at every evaluation
        held_out_surface = corrupt(data.cloud(data.val, torch.zeros_like(data.val)),
                                   data.radius[data.val] * data.median_scale[data.val],
                                   torch.ones(len(data.val), device=device), errors,
                                   torch.Generator(device=device).manual_seed(cfg.seed + 2))
    share = _share(cfg.batch_objects, rank, world)
    started = time.time()
    running = []

    def elapsed() -> float:
        return round(elapsed_before + time.time() - started, 1)

    def save(name: str, step: int, metrics: dict, *, resumable: bool) -> None:
        state = {
            "schema": SHAPE_CHECKPOINT_SCHEMA,
            "encoder": encoder.state_dict(),
            "field": field.state_dict(),
            "decoder": decoder.state_dict(),
            "global_decoder": global_decoder.state_dict(),
            "model": {"latent_dim": cfg.latent_dim, "ball_radii": list(SHAPE_BALL_RADII),
                      "fps_backend": encoder.fps_backend, "local_dim": cfg.local_dim,
                      "local_neighbours": cfg.local_neighbours, "local_hidden": SHAPE_LOCAL_HIDDEN},
            "config": asdict(cfg),
            "dataset_manifest": data.manifest,
            "step": step,
            "metrics": metrics,
            "processes": world,
        }
        if resumable:
            state.update(optimizer=optimizer.state_dict(), generator=generator.get_state(), best_val_l1=best,
                         elapsed_s=elapsed())
        partial = output / f"{name}.partial"
        torch.save(state, partial)
        os.replace(partial, output / name)

    for step in range(first, cfg.steps):
        for group in optimizer.param_groups:
            group["lr"] = _lr(cfg, step)
        b = cfg.batch_objects
        obj = data.train[torch.randint(len(data.train), (b,), device=device, generator=generator)]
        version = torch.randint(data.versions, (b,), device=device, generator=generator)
        clouds = data.cloud(obj, version)
        pick = (torch.rand(b, device=device, generator=generator) * data.scale_count[obj]).long()
        scale = data.scales[obj, pick] * (
            1.0 + (cfg.scale_factor_max - 1.0) * torch.rand(b, device=device, generator=generator))
        metres_per_unit = scale * data.radius[obj]
        offset = None
        if cfg.surface_errors:
            offset = draw_offset(b, errors, generator, device)
            clouds = corrupt(clouds, metres_per_unit, draw_severity(b, errors, generator, device), errors, generator)
        else:
            sigma = cfg.jitter_m / metres_per_unit
            clouds = clouds + torch.randn(clouds.shape, device=device, generator=generator) * sigma[:, None, None]
        clouds, shift, radius = to_centroid(clouds, offset)
        # A random order only moves the furthest-point sampling start: the grouping has no cap.
        order = torch.argsort(torch.rand(b, points, device=device, generator=generator), dim=1)
        clouds = torch.gather(clouds, 1, order[..., None].expand(-1, -1, 3))
        q = torch.randint(data.query.shape[1], (b, cfg.queries_per_object), device=device, generator=generator)
        # The true shape, in the frame and unit of the drawn cloud.
        query = (data.query[obj[:, None], q].float() + shift[:, None]) / radius[:, None, None]
        target = (data.sdf[obj[:, None], q] / radius[:, None]).clamp(-cfg.truncation, cfg.truncation)
        if cfg.rotate:  # a turned shape keeps its distances: cloud and queries turn together, the target stays
            turn = random_rotations(b, generator, device)
            clouds, query = turn_points(clouds, turn), turn_points(query, turn)
        # Every process drew the whole batch above; it trains on its share of the objects.
        loss, joint_part, global_part = _loss_share(model, clouds, query, target, share, world, cfg.truncation,
                                                    cfg.global_weight)
        optimizer.zero_grad(set_to_none=True)
        (loss if world == 1 else loss * world).backward()
        optimizer.step()
        running.append(torch.stack((loss, joint_part, global_part)).detach())
        if (step + 1) % cfg.log_interval == 0:
            means = torch.stack(running).mean(0)
            if world > 1:
                dist.all_reduce(means)
            record = {"step": step + 1, "loss": float(means[0]), "loss_joint": float(means[1]),
                      "loss_global": float(means[2]), "lr": _lr(cfg, step), "elapsed_s": elapsed()}
            running.clear()
            if main:
                print(json.dumps(record), flush=True)
                log.write(json.dumps(record) + "\n")
                log.flush()
        if (step + 1) % cfg.eval_interval == 0 or step + 1 == cfg.steps:
            train_probe = data.train[torch.randperm(len(data.train), device=device, generator=generator)[:len(data.val)]]
            probe_turns = random_rotations(len(train_probe), generator, device) if cfg.rotate else None
            metrics = {"step": step + 1, "val": evaluate(modules, data, data.val, cfg.truncation, rotation=held_out_turns),
                       "train": evaluate(modules, data, train_probe, cfg.truncation, rotation=probe_turns)}
            if cfg.rotate:
                metrics["val_recorded_frame"] = evaluate(modules, data, data.val, cfg.truncation)
            if cfg.surface_errors:
                metrics["val_surface_errors"] = evaluate(modules, data, data.val, cfg.truncation, rotation=held_out_turns,
                                                         surface=held_out_surface)
            metrics["elapsed_s"] = elapsed()
            if main:
                print(json.dumps(metrics), flush=True)
                log.write(json.dumps(metrics) + "\n")
                log.flush()
            # best.pt first: a crash between the two writes resumes from the previous last.pt and redoes the check.
            if metrics["val"]["l1"] < best:
                best = metrics["val"]["l1"]
                if main:
                    save("best.pt", step + 1, metrics, resumable=False)
            if main:
                save("last.pt", step + 1, metrics, resumable=True)
            if world > 1:
                dist.barrier()
    if main:
        log.close()
        (output / COMPLETE_MARKER).write_text(json.dumps({"steps": cfg.steps, "best_val_l1": best}) + "\n")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return output


__all__ = ["COMPLETE_MARKER", "SHAPE_CHECKPOINT_SCHEMA", "PretrainCfg", "build_modules", "evaluate", "pretrain",
           "random_rotations", "turn_points"]

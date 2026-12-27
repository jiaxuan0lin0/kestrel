"""Offline shape-pretraining dataset: unit-radius clouds, mesh resamples and signed-distance labels per object.

Two files flow through this module:

* a **source pack** (``.npz``): per object shape at scale 1, the 2048-point surface cloud, the closed visual mesh, the
  eligible scales and optionally the split. The pack of the policy's objects is exported once from the local dataset
  (:func:`collect_sources` + :func:`write_source_pack`); several packs are read as one;
* the **shape dataset** (``shapes.npz`` + ``manifest.json``): the recorded cloud and K farthest-point resamples of the
  same mesh, all scaled to unit radius about the object-frame origin, and query points with signed distances to the
  normalized mesh. It is built from the pack (:func:`build_shape_arrays`), optionally in shards that
  :func:`assemble_shape_arrays` joins; every object is processed independently and deterministically from its name,
  so sharding does not change the result.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .geometry import (
    SHAPE_CLOUD_POINTS,
    assign_splits,
    axis_extents,
    farthest_point_sample,
    normalize_shape,
    sample_surface,
    unit_radius,
)

# The stored files carry this name: a file-format identifier.
SHAPE_SOURCES_SCHEMA = "tabletop_task.shape_sources/v1"
SHAPE_PART_SCHEMA = "tabletop_task.shape_dataset_part/v1"
SHAPE_DATASET_SCHEMA = "tabletop_task.shape_dataset/v1"
DEX_CUBE_NAME = "dex_cube"
DEX_CUBE_EDGE_M = 0.06
SPLITS = ("train", "val", "test", "extra_val", "extra_test")
"""Split names; ``shapes.npz`` stores the index. Training uses ``train``, validation ``val``."""
_PER_OBJECT = ("radius_unit", "extents_unit", "scales", "canonical", "resampled", "query", "sdf")


@dataclass(frozen=True)
class ShapeSource:
    """One object shape at scale 1 (its metric geometry is ``scale`` times this)."""

    name: str
    cloud: np.ndarray
    """Recorded surface cloud, shape (2048, 3)."""
    vertices: np.ndarray
    """Closed visual mesh vertices, shape (V, 3), same frame and unit as ``cloud``."""
    faces: np.ndarray
    """Triangle indices, shape (F, 3)."""
    scales: tuple[float, ...]
    """Scales at which the object is used."""
    split: str | None = None
    """One of :data:`SPLITS`; None: drawn from a hash of the name."""


@dataclass(frozen=True)
class ShapeDatasetCfg:
    """Sampling parameters of the shape dataset (all lengths in unit-radius space)."""

    resamples: int = 8
    """Farthest-point resamples of the mesh surface per object, besides the recorded cloud."""
    resample_pool: int = 32768
    """Area-uniform surface samples from which each resample takes its farthest points."""
    near_queries: int = 16384
    """Surface samples displaced by Gaussian noise of one of ``near_sigmas``."""
    near_sigmas: tuple[float, ...] = (0.005, 0.02, 0.05)
    uniform_queries: int = 8192
    """Uniform queries in the cube [-uniform_bound, uniform_bound]^3."""
    uniform_bound: float = 1.1
    split_fractions: tuple[float, float, float] = (0.8, 0.1, 0.1)
    seed: int = 42
    batch_objects: int = 64
    """Objects per batched farthest-point-sampling call."""
    force_train: tuple[str, ...] = field(default_factory=tuple)
    """Objects always placed in the training split (the policy's current objects)."""


# --------------------------------------------------------------------------------------------- source pack


def collect_sources(dataset_dir: Path, v2_dir: Path, dex_cube_path: Path, *, limit: int | None = None
                    ) -> tuple[list[ShapeSource], dict]:
    """Recorded clouds from the merged dataset shards, closed visual meshes and eligible scales from v2, plus DexCube.

    Returns:
        The sources (v2 order, DexCube last) and a provenance record.
    """
    dataset_dir, v2_dir, dex_cube_path = Path(dataset_dir), Path(v2_dir), Path(dex_cube_path)
    with np.load(v2_dir / "objects.npz", allow_pickle=False) as objects:
        names = [str(n) for n in objects["object_name"]]
        eligible = objects["in_dataset"] & objects["train_scale"]
        scale_values = np.asarray(objects["scales"], dtype=np.float64)
    keep = [i for i in range(len(names)) if eligible[i].any()]
    if limit is not None:
        keep = keep[:limit]
    wanted = {names[i] for i in keep}
    clouds: dict[str, np.ndarray] = {}
    shards = sorted(dataset_dir.glob("shard_*.npz"))
    for shard in shards:
        with np.load(shard, allow_pickle=False) as data:
            shard_names = [str(n) for n in data["object_name"]]
            if not wanted.intersection(shard_names):
                continue
            points = data["points"]
            for j, name in enumerate(shard_names):
                if name not in wanted:
                    continue
                if name in clouds and not np.array_equal(clouds[name], points[j]):
                    raise ValueError(f"{name}: recorded clouds differ between shards.")
                clouds[name] = np.array(points[j], dtype=np.float32)
    missing = wanted.difference(clouds)
    if missing:
        raise ValueError(f"{len(missing)} objects have no recorded cloud, e.g. {sorted(missing)[:3]}.")
    sources = []
    for i in keep:
        with np.load(v2_dir / "geometry" / f"{names[i]}.npz", allow_pickle=False) as geometry:
            vertices = np.asarray(geometry["visual_points"], dtype=np.float64)
            faces = np.asarray(geometry["visual_faces"], dtype=np.int32)
        sources.append(ShapeSource(names[i], clouds[names[i]], vertices, faces,
                                   tuple(float(s) for s in scale_values[eligible[i]])))
    with np.load(dex_cube_path, allow_pickle=False) as cube:
        cube_cloud = np.asarray(cube["surface_points_m"], dtype=np.float32)
    half = DEX_CUBE_EDGE_M / 2.0
    corners = np.array([[x, y, z] for x in (-half, half) for y in (-half, half) for z in (-half, half)])
    if not np.allclose(np.abs(cube_cloud).max(axis=1), half, atol=1e-6):
        raise ValueError("The DexCube cloud must lie on the 6 cm cube surface.")
    # Outward-wound cube triangles over the corner order above (x major, then y, then z).
    cube_faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                           [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], dtype=np.int32)
    sources.append(ShapeSource(DEX_CUBE_NAME, cube_cloud, corners, cube_faces, (1.0,)))
    provenance = {
        "dataset_dir": str(dataset_dir),
        "shards": [{"name": s.name, "bytes": s.stat().st_size} for s in shards],
        "v2_objects_sha256": _sha256(v2_dir / "objects.npz"),
        "v2_geometry_dir": str(v2_dir / "geometry"),
        "dex_cube": {"path": str(dex_cube_path), "sha256": _sha256(dex_cube_path), "scale": 1.0,
                     "note": "6 cm cube in metres at scale 1 (the repository asset)"},
        "scale_eligibility": "v2 in_dataset & train_scale",
        "code_revision": _git_revision(),
    }
    return sources, provenance


def write_source_pack(path: Path, sources: Sequence[ShapeSource], provenance: dict) -> None:
    """One compressed ``.npz`` with every source; meshes are concatenated with per-object offsets."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    count = len(sources)
    max_scales = max(len(s.scales) for s in sources)
    scales = np.full((count, max_scales), np.nan)
    for i, s in enumerate(sources):
        scales[i, : len(s.scales)] = s.scales
    vertex_offset = np.concatenate(([0], np.cumsum([len(s.vertices) for s in sources]))).astype(np.int64)
    face_offset = np.concatenate(([0], np.cumsum([len(s.faces) for s in sources]))).astype(np.int64)
    given = [s.split for s in sources]
    if any(given) and not all(given):
        raise ValueError("Either every source of a pack names its split or none does.")
    np.savez_compressed(
        path,
        **({"split": np.asarray(given)} if all(given) else {}),
        schema=np.asarray(SHAPE_SOURCES_SCHEMA),
        object_name=np.asarray([s.name for s in sources]),
        scales=scales,
        cloud=np.stack([np.asarray(s.cloud, dtype=np.float32) for s in sources]),
        vertices=np.concatenate([np.asarray(s.vertices, dtype=np.float64) for s in sources]),
        vertex_offset=vertex_offset,
        faces=np.concatenate([np.asarray(s.faces, dtype=np.int32) for s in sources]),
        face_offset=face_offset,
        provenance=np.asarray(json.dumps(provenance)),
    )


def read_source_packs(paths: Sequence[Path]) -> tuple[list[ShapeSource], dict]:
    """Sources of several packs, one pack after the other, and their provenance records by file name."""
    packs = [read_source_pack(path) for path in paths]
    return [source for sources, _ in packs for source in sources], {
        Path(path).name: provenance for path, (_, provenance) in zip(paths, packs)}


def read_source_pack(path: Path) -> tuple[list[ShapeSource], dict]:
    """Sources and provenance of a pack written by :func:`write_source_pack`."""
    with np.load(Path(path), allow_pickle=False) as pack:
        if str(pack["schema"]) != SHAPE_SOURCES_SCHEMA:
            raise ValueError(f"{path} is not a {SHAPE_SOURCES_SCHEMA} pack.")
        names = [str(n) for n in pack["object_name"]]
        scales, clouds = pack["scales"], pack["cloud"]
        vertices, vo = pack["vertices"], pack["vertex_offset"]
        faces, fo = pack["faces"], pack["face_offset"]
        splits = [str(s) for s in pack["split"]] if "split" in pack.files else [None] * len(names)
        provenance = json.loads(str(pack["provenance"]))
    if unknown := set(splits) - {None, *SPLITS}:
        raise ValueError(f"{path} has unknown splits {sorted(unknown)}.")
    sources = [ShapeSource(name, clouds[i], vertices[vo[i]:vo[i + 1]], faces[fo[i]:fo[i + 1]],
                           tuple(float(s) for s in scales[i] if np.isfinite(s)), splits[i])
               for i, name in enumerate(names)]
    return sources, provenance


# --------------------------------------------------------------------------------------------- dataset build


def _object_rng(seed: int, name: str) -> np.random.Generator:
    return np.random.default_rng([seed, int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big")])


def shard_range(count: int, shards: int, index: int) -> range:
    """Contiguous object range of shard ``index`` out of ``shards``."""
    if shards < 1 or not 0 <= index < shards:
        raise ValueError("Need 0 <= index < shards.")
    return range(count * index // shards, count * (index + 1) // shards)


def build_shape_arrays(sources: Sequence[ShapeSource], cfg: ShapeDatasetCfg, *, device: str) -> dict[str, np.ndarray]:
    """Normalize, resample and label each source independently (deterministic in ``cfg.seed`` and the name)."""
    from .sdf import signed_distance

    if not sources:
        raise ValueError("No shape sources.")
    count = len(sources)
    max_scales = max(len(s.scales) for s in sources)
    radius = np.empty(count, dtype=np.float64)
    extents = np.empty((count, 3), dtype=np.float64)
    scales = np.full((count, max_scales), np.nan, dtype=np.float64)
    canonical = np.empty((count, SHAPE_CLOUD_POINTS, 3), dtype=np.float32)
    resampled = np.empty((count, cfg.resamples, SHAPE_CLOUD_POINTS, 3), dtype=np.float16)
    query_count = cfg.near_queries + cfg.uniform_queries
    query = np.empty((count, query_count, 3), dtype=np.float16)
    sdf = np.empty((count, query_count), dtype=np.float32)
    torch_device = torch.device(device)

    for start in range(0, count, cfg.batch_objects):
        batch = list(range(start, min(start + cfg.batch_objects, count)))
        pools, starts, meshes = [], [], []
        for i in batch:
            source = sources[i]
            if source.cloud.shape != (SHAPE_CLOUD_POINTS, 3) or not source.scales:
                raise ValueError(f"{source.name}: needs a ({SHAPE_CLOUD_POINTS}, 3) cloud and at least one scale.")
            rng = _object_rng(cfg.seed, source.name)
            radius[i] = unit_radius(source.cloud)
            extents[i] = axis_extents(source.cloud)
            scales[i, : len(source.scales)] = sorted(source.scales)
            canonical[i] = normalize_shape(source.cloud, radius[i]).astype(np.float32)
            vertices = normalize_shape(source.vertices, radius[i])
            meshes.append((vertices, np.asarray(source.faces)))
            for _ in range(cfg.resamples):
                pools.append(sample_surface(vertices, source.faces, cfg.resample_pool, rng))
                starts.append(int(rng.integers(cfg.resample_pool)))
            near = sample_surface(vertices, source.faces, cfg.near_queries, rng)
            sigma = rng.choice(np.asarray(cfg.near_sigmas, dtype=np.float64), size=(cfg.near_queries, 1))
            near = near + rng.standard_normal(near.shape) * sigma
            uniform = rng.uniform(-cfg.uniform_bound, cfg.uniform_bound, size=(cfg.uniform_queries, 3))
            # Labels are computed at the stored (float16-rounded) positions, so stored pairs are exact.
            query[i] = np.concatenate((near, uniform)).astype(np.float16)
        pool = torch.as_tensor(np.stack(pools), dtype=torch.float32, device=torch_device)
        index = farthest_point_sample(pool, SHAPE_CLOUD_POINTS, torch.as_tensor(starts, device=torch_device))
        picked = torch.gather(pool, 1, index[..., None].expand(-1, -1, 3)).cpu().numpy()
        resampled[batch] = picked.reshape(len(batch), cfg.resamples, SHAPE_CLOUD_POINTS, 3).astype(np.float16)
        for k, i in enumerate(batch):
            vertices, faces = meshes[k]
            sdf[i] = signed_distance(vertices, faces, query[i].astype(np.float32), device=device)
    return {"object_name": np.asarray([s.name for s in sources]), "radius_unit": radius, "extents_unit": extents,
            "scales": scales, "canonical": canonical, "resampled": resampled, "query": query, "sdf": sdf,
            "given_split": np.asarray([-1 if s.split is None else SPLITS.index(s.split) for s in sources], dtype=np.int8)}


def assemble_shape_arrays(parts: Sequence[dict[str, np.ndarray]], cfg: ShapeDatasetCfg) -> dict[str, np.ndarray]:
    """Join per-shard arrays in order and add the per-object splits: the pack's where it names them, else by name hash."""
    names = np.concatenate([p["object_name"] for p in parts])
    if len(set(names.tolist())) != len(names):
        raise ValueError("Shape object names must be unique.")
    width = max(p["scales"].shape[1] for p in parts)
    arrays = {"object_name": names}
    for key in _PER_OBJECT:
        values = [p[key] for p in parts]
        if key == "scales":
            values = [np.pad(v, ((0, 0), (0, width - v.shape[1])), constant_values=np.nan) for v in values]
        arrays[key] = np.concatenate(values)
    given = np.concatenate([p["given_split"] for p in parts])
    arrays["split"] = np.where(given >= 0, given, assign_splits(names.tolist(), seed=cfg.seed,
                                                                fractions=cfg.split_fractions, force_train=cfg.force_train))
    arrays["near_queries"] = np.asarray(cfg.near_queries, dtype=np.int64)
    return arrays


def write_shape_part(path: Path, arrays: dict[str, np.ndarray], cfg: ShapeDatasetCfg, *, shards: int, index: int,
                     sources_sha256: str) -> None:
    """One shard's arrays plus the settings that must agree across shards."""
    meta = {"schema": SHAPE_PART_SCHEMA, "config": asdict(cfg), "shards": shards, "index": index,
            "sources_sha256": sources_sha256}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, meta=np.asarray(json.dumps(meta)), **arrays)


def read_shape_parts(directory: Path, shards: int) -> tuple[list[dict[str, np.ndarray]], dict]:
    """Every shard of a sharded build, in shard order; the shared settings must match."""
    parts, meta = [], None
    for index in range(shards):
        path = Path(directory) / f"part_{index:03d}_of_{shards:03d}.npz"
        with np.load(path, allow_pickle=False) as data:
            part_meta = json.loads(str(data["meta"]))
            arrays = {key: data[key] for key in data.files if key != "meta"}
        if part_meta["schema"] != SHAPE_PART_SCHEMA or part_meta["index"] != index or part_meta["shards"] != shards:
            raise ValueError(f"{path} is not shard {index} of {shards}.")
        common = {k: part_meta[k] for k in ("config", "sources_sha256")}
        if meta is not None and common != meta:
            raise ValueError(f"{path} was built with different settings or sources.")
        meta = common
        parts.append(arrays)
    return parts, meta


def write_shape_dataset(output: Path, arrays: dict[str, np.ndarray], cfg: ShapeDatasetCfg, provenance: dict) -> dict:
    """Write ``shapes.npz`` and ``manifest.json`` into ``output`` (which must not hold a dataset yet)."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "shapes.npz").exists() or (output / "manifest.json").exists():
        raise FileExistsError(f"{output} already holds a shape dataset.")
    np.savez(output / "shapes.npz", **arrays)
    names = arrays["object_name"]
    splits = arrays["split"]
    sources = {}
    for name in names:
        prefix = "dex_cube" if name == DEX_CUBE_NAME else str(name).split("_")[0]
        sources[prefix] = sources.get(prefix, 0) + 1
    manifest = {
        "schema": SHAPE_DATASET_SCHEMA,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "code_revision": _git_revision(),
        "config": asdict(cfg),
        "objects": int(len(names)),
        "objects_per_source": sources,
        "split_counts": {k: int((splits == i).sum()) for i, k in enumerate(SPLITS)},
        "normalization": "recorded cloud / its largest distance from the object-frame origin; no shift or rotation",
        "sdf": "signed distance to the normalized closed visual mesh (Warp winding number), negative inside",
        "canonical_sha256": hashlib.sha256(np.ascontiguousarray(arrays["canonical"]).tobytes()).hexdigest(),
        "shapes_npz_sha256": _sha256(output / "shapes.npz"),
        "provenance": provenance,
    }
    text = json.dumps(manifest, indent=2) + "\n"
    (output / "manifest.json").write_text(text)
    return json.loads(text)


def load_shape_dataset(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    """Arrays and manifest of a dataset directory written by :func:`write_shape_dataset`."""
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("schema") != SHAPE_DATASET_SCHEMA:
        raise ValueError(f"{path} is not a {SHAPE_DATASET_SCHEMA} dataset.")
    with np.load(path / "shapes.npz", allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    return arrays, manifest


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    return _sha256(Path(path))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_revision() -> str:
    """The checkout's commit, or the CODE_REVISION file of an exported code bundle."""
    root = Path(__file__).resolve().parents[2]
    bundled = root / "CODE_REVISION"
    if bundled.is_file():
        return bundled.read_text().strip()
    try:
        result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


__all__ = [
    "DEX_CUBE_NAME",
    "SHAPE_DATASET_SCHEMA",
    "SHAPE_PART_SCHEMA",
    "SHAPE_SOURCES_SCHEMA",
    "ShapeDatasetCfg",
    "ShapeSource",
    "assemble_shape_arrays",
    "build_shape_arrays",
    "collect_sources",
    "file_sha256",
    "load_shape_dataset",
    "read_shape_parts",
    "read_source_pack",
    "read_source_packs",
    "shard_range",
    "write_shape_dataset",
    "write_shape_part",
    "write_source_pack",
]

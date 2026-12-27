"""Synthetic rope fields (task/guidance/hand_rope.py: a directory of field.ts, lookup.pt and checks.json) for the
node-term tests: a TorchScript field e_j = scale_g |x_j - ref_g,j| (1 + w tanh(eps_j)) + bias_g,j of each node j of
grasp row g - non-negative, zero at the reference without a bias, depending on the nodes, the row and the noise -, the
agreed chain points (the node file's nodes, hand_rope's roots and fingertips), and the float64 references of the field,
the chain value and the composition (D_f and Xc)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from manipulation.tasks.kestrel.task.guidance import hand_nodes as hn
from manipulation.tasks.kestrel.task.guidance import hand_rope as hr

# The synthetic fields' digests (the run's target set and its parent grasp set).
SCENE_DIGEST, GRASP_DIGEST = "5" * 64, "9" * 64
NOISE_WEIGHT = 0.5


class SyntheticField(torch.nn.Module):
    """e (B, 24) = scale[rows] |nodes - reference[rows]| (1 + w tanh(eps)) + bias[rows]."""

    def __init__(self, reference: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor, weight: float):
        super().__init__()
        self.register_buffer("reference", reference)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)
        self.weight = weight

    def forward(self, nodes: torch.Tensor, rows: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        distance = torch.linalg.vector_norm(nodes - self.reference.index_select(0, rows), dim=2)
        return (self.scale.index_select(0, rows) * distance * (1.0 + self.weight * torch.tanh(eps))
                + self.bias.index_select(0, rows))


def chain_points():
    """The agreed chain points (hand_rope.CHAIN_SEGMENTS) of the node file: (links (5, 5) str, offsets (5, 5, 3),
    radii (5, 5), valid (5, 5)) - the roots and fingertips hand_rope.chain_extra_points', the nodes the node file's; the
    thumb's padded point empty."""
    nodes = hn.load_hand_nodes()
    links = np.full((5, 5), "", dtype=object)
    offsets, radii = np.zeros((5, 5, 3)), np.zeros((5, 5))
    for c, p, link, offset, radius in hr.chain_extra_points():
        links[c, p], offsets[c, p], radii[c, p] = link, offset, radius
    for k, (c, p) in enumerate(zip(*hr.chain_layout(nodes))):
        links[c, p], offsets[c, p], radii[c, p] = nodes.links[k], nodes.offsets_m[k], nodes.radii_m[k]
    return links.astype(str), offsets, radii, hr.CHAIN_VALID.copy()


def to_nodes(chains) -> np.ndarray:
    """(..., 24, 3) the field's nodes of padded chains (..., 5, 5, 3)."""
    return np.asarray(chains)[..., hr.CHAIN_VALID, :]


def write_field(directory, grasps: dict, rng, *, objects=2, reference=None, bias=0.0, scale=None, ob=None,
                scene_digest=SCENE_DIGEST, grasp_digest=GRASP_DIGEST, checks=None):
    """A rope field directory of the targets ``grasps`` (target id -> grasp id): the grasp rows in increasing grasp
    id, ``reference`` (G, 5, 5, 3) their reference chains (random within 10 cm of the origin by default; the thumb's
    padded point ignored), per node a scale in [0.2, 0.6] (``scale`` overrides) and the constant ``bias`` [m], per grasp
    an object row (random among ``objects``, ``ob`` overrides; the pack ids 0 .. objects - 1, the synthetic SDF files'),
    and checks.json with the digests (``checks`` overrides entries)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    grasp_ids = np.asarray(sorted(set(int(g) for g in grasps.values())), np.int64)
    scene_ids = np.asarray(sorted(int(t) for t in grasps), np.int64)
    base = np.searchsorted(grasp_ids, [int(grasps[int(t)]) for t in scene_ids])
    count = len(grasp_ids)
    if reference is None:
        reference = rng.uniform(-0.1, 0.1, (count, 5, 5, 3))
    ref = torch.as_tensor(to_nodes(reference), dtype=torch.float32)
    scale = torch.as_tensor(rng.uniform(0.2, 0.6, (count, hr.FIELD_NODES)) if scale is None else scale,
                            dtype=torch.float32)
    module = SyntheticField(ref, scale, torch.full((count, hr.FIELD_NODES), float(bias)), NOISE_WEIGHT)
    torch.jit.script(module).save(str(directory / "field.ts"))
    ob = rng.integers(0, objects, count) if ob is None else np.asarray(ob)
    torch.save({"target_ids": torch.as_tensor(grasp_ids), "scene_ids": torch.as_tensor(scene_ids),
                "base_indices": torch.as_tensor(base, dtype=torch.int64), "ref": ref,
                "objects": torch.arange(objects, dtype=torch.int64), "ob": torch.as_tensor(ob, dtype=torch.int64)},
               directory / "lookup.pt")
    (directory / "checks.json").write_text(json.dumps({
        "name": "synthetic", "steps": 1, "uses_noise": True, "grasp": count, "scene": len(scene_ids),
        "grasp_digest": grasp_digest, "scene_digest": scene_digest, **(checks or {})}))
    return directory


def field_reference(directory, nodes, rows, eps) -> np.ndarray:
    """The synthetic field in float64 on the CPU: e (n, 24) of ``nodes`` (n, 24, 3), grasp ``rows`` (n,), ``eps``
    (n, 24)."""
    module = torch.jit.load(str(Path(directory) / "field.ts"), map_location="cpu")
    reference, scale, bias = (getattr(module, name).double().numpy() for name in ("reference", "scale", "bias"))
    rows = np.asarray(rows, np.int64)
    distance = np.linalg.norm(np.asarray(nodes, np.float64) - reference[rows], axis=-1)
    return scale[rows] * distance * (1.0 + NOISE_WEIGHT * np.tanh(np.asarray(eps, np.float64))) + bias[rows]


def aggregate(values, valid, normalisation: str = hr.NORMALISATION):
    """The aggregate over each chain's valid points of ``values`` (..., 5, 5) (``valid`` (5, 5)): mean, sum or max."""
    if normalisation == "max":
        return np.where(valid, values, -np.inf).max(-1)
    total = np.where(valid, values, 0.0).sum(-1)
    return total / valid.sum(-1) if normalisation == "mean" else total


def reference_values(directory, rows, eps, points, reference, ok, charged, detour_weight=hr.DETOUR_WEIGHT,
                     normalisation=hr.NORMALISATION):
    """The chain values of rows of chains, float64 on the CPU, by the field ``directory``: ``rows`` (n,) the grasp rows,
    ``eps`` (n, 24) the noise, ``points`` / ``reference`` (n, 5, 5, 3), ``ok`` (n, 5) bool, ``charged`` (n, 5, 5) the
    points' s_k + depth_k -> (e (n, 24), D (n, 5) NaN where not ok, the same aggregate of s_k (n, 5))."""
    excess = field_reference(directory, to_nodes(points), rows, eps)
    per_point = np.zeros(np.shape(charged))
    per_point[:, hr.CHAIN_VALID] = excess
    valid = hr.CHAIN_VALID
    distance = np.sqrt(((np.asarray(points, np.float64) - np.asarray(reference, np.float64)) ** 2).sum(-1))
    v = np.asarray(charged, np.float64) + detour_weight * per_point
    value = np.where(ok, aggregate(v, valid, normalisation), np.nan)
    return excess, value, aggregate(distance, valid, normalisation)


def compose(value, straight, ok):
    """(D (5,), Xc) of one environment's chains, float64 (hand_rope.rope_hand_terms): the chain values D_f, NaN where a
    chain is not ok, and Xc = max over the valid chains of D_f - the aggregate of s_k (``straight``; 0 without any)."""
    good = np.asarray(ok, bool)
    xc = max(float(np.max(np.where(good, value - straight, 0.0))), 0.0) if good.any() else 0.0
    return np.where(good, value, np.nan), xc

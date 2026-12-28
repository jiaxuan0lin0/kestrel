"""What the policy's surface tokens (core/rl/model/surface_tokens.py) read of the frozen shape encoder: the features of the 128
patches of every scene object's surface, in every frame of the shape table (policy_table.py).

The shape table holds one code per object and frame, pooled over the patches; a token at a fingertip needs the patches near it. A
patch's features belong to the frame they were encoded in, like the code: an environment reads those of its episode's frame
(core/sensing/object_frame.py) with the rotation from that frame to the palm. The features are encoded here, at the start of a run,
by train/shape_encoder/local_features.py: 64 MiB per object, about 1.7 s; the sizes of an object share them. When every rank holds
every object, each encodes a part and all get the whole; with the objects divided over the ranks, a rank encodes its own.
"""
from __future__ import annotations

import importlib
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
import torch.distributed as dist

from ..core.data_root import FROZEN_ENCODER_FILE, REPOSITORY
from .policy_table import PolicyShapeTable


FEATURES = 256
"""of one patch"""


def _encoder_module() -> ModuleType:
    """train/shape_encoder/local_features.py, by the folder of its package: in ``python train/train.py`` the name ``train`` is that
    file."""
    if "shape_encoder" not in sys.modules:
        package = ModuleType("shape_encoder")
        package.__path__ = [str(REPOSITORY / "train" / "shape_encoder")]
        sys.modules["shape_encoder"] = package
    return importlib.import_module("shape_encoder.local_features")


def _encode_over_the_ranks(encoder, clouds: torch.Tensor, rotations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """encode_local_features of the same ``clouds`` on every rank: rank r encodes every world-th object from r on and sends it to the
    others."""
    code, rank, world = _encoder_module(), dist.get_rank(), dist.get_world_size()
    whole = tuple(torch.empty(len(clouds), len(rotations), *shape, dtype=dtype, device=clouds.device)
                  for shape, dtype in (((code.PATCHES, FEATURES), torch.half), ((code.PATCHES,), torch.int16)))
    if rank < len(clouds):
        for table, part in zip(whole, code.encode_local_features(encoder, clouds[rank::world], rotations)):
            table[rank::world] = part
    for row in range(len(clouds)):
        for table in whole:
            dist.broadcast(table[row].view(torch.uint8), src=row % world)      # NCCL has no 16-bit integers
    return whole


class LocalFeatureTable:
    """The patches of the scene objects ``slots`` of ``shape`` (rows: their distinct objects; ``object_row`` gives a scene object's,
    -1 for one that is not in ``slots``), from the unit clouds of a point-token table (point_tokens.py; the clouds the shape table
    was encoded from).

    ``mean`` and ``std`` standardize a feature. They are taken over every object of the point-token table, not the scene's: a
    channel that hardly varies over a few objects would blow up on the next one."""

    def __init__(self, shape: PolicyShapeTable, clouds_path: str | Path, device: str | torch.device,
                 slots: Sequence[int], shared: bool = False) -> None:
        """``shared``: every rank of the process group builds the table of the same ``slots``."""
        code = _encoder_module()
        with np.load(clouds_path, allow_pickle=False) as table:
            row_of = {str(name): row for row, name in enumerate(table["names"])}
            clouds = code.unit_clouds(torch.from_numpy(table["points"]), device)
        encoder = code.load_frozen_encoder(Path(shape.path).with_name(FROZEN_ENCODER_FILE), device)
        used = list(dict.fromkeys(shape.names[slot] for slot in slots))
        encode = _encode_over_the_ranks if shared else code.encode_local_features
        self.features, self.centres = encode(encoder, clouds[[row_of[name] for name in used]], shape.rotations)
        """(used objects, frames, patches, 256) half floats; (used objects, frames, patches) the clouds' points at the centres"""
        self.mean, self.std = code.feature_statistics(encoder, clouds, shape.rotations)
        held, row = set(slots), {name: k for k, name in enumerate(used)}
        self.object_row = torch.tensor([row[name] if slot in held else -1 for slot, name in enumerate(shape.names)],
                                       dtype=torch.int32, device=device)
        self.rotations = shape.rotations
        self.size = (shape.radius_m - shape.size_mean) / shape.size_std
        """(scene objects,) the standardized radius, without an episode's size error"""


__all__ = ["FROZEN_ENCODER_FILE", "LocalFeatureTable"]

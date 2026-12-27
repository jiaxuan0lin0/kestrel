"""The frozen object-shape input ``object_shape``: the actor's and the critic's view of the object's geometry (in place of the
trainable PointNet++, removed 2026-11-18).

Per environment, constant over the episode: the frozen encoder's whitened code of the environment's object in the frame of its
episode, then its standardized radius with the episode's size error (core/sensing/object_frame.py). The codes come from the
precomputed table (shape/policy_table.py), whose width sets the input's width.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.utils.configclass import configclass

from manipulation.tasks.kestrel.core.scene.object_catalog import object_catalog
from manipulation.tasks.kestrel.core.sensing.sensor_model import get_sensor_model
from manipulation.tasks.kestrel.shape.policy_table import (
    SHAPE_ORIENTATIONS_SCHEMA,
    SIZE_COLUMNS,
    PolicyShapeTable,
    file_sha256,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

OBJECT_SHAPE_KEY = "object_shape"
OBJECT_SHAPE_NORMALIZATION = "fixed_frozen_whitened_feature_and_standardized_radius"
SHAPE_TABLE_ATTRIBUTE = "_policy_shape_table"
# Scene USD stems whose shape-table name differs: the repository's 6 cm DexCube is the table's dex_cube.
SHAPE_NAME_ALIASES = {"dex_cube_6cm": "dex_cube"}
# The origin and the radius of a scene object's own surface points against the table's, in radii: a name, a scale or a mesh
# revision that does not fit differs by more.
SURFACE_AGREEMENT = 0.05


def shape_object_name(usd_path: str) -> str:
    stem = Path(usd_path).stem
    return SHAPE_NAME_ALIASES.get(stem, stem)


def policy_shape_table(env: ManagerBasedEnv) -> PolicyShapeTable:
    """The scene objects' shape table (every configured catalog object, in configured order - a rank-local catalog's
    configured_specs: the same table on every rank; rows read by the configured slot), built once per environment."""
    table = getattr(env, SHAPE_TABLE_ATTRIBUTE, None)
    if table is not None:
        return table
    catalog = object_catalog(env)
    if catalog is None:
        raise ValueError("The frozen object shape needs a dataset-object scene (a TargetSet object catalog).")
    specs = catalog.configured_specs
    names = [shape_object_name(spec.usd_path) for spec in specs]
    path = env.cfg.shape_table_path
    table = PolicyShapeTable(path, names, [spec.scale for spec in specs], device=env.device)
    # The catalog's objects against their configured rows.
    rows = list(catalog.global_slots)
    points = catalog.surface_points_m.to(table.radius_m)
    centroid, radius = table.centroid_m[rows], table.radius_m[rows]
    origin_error = torch.linalg.vector_norm(points.mean(1) - centroid, dim=-1) / radius
    radius_error = torch.linalg.vector_norm(points - centroid[:, None], dim=-1).amax(-1) / radius - 1
    error = torch.maximum(origin_error, radius_error.abs())
    if not bool((error <= SURFACE_AGREEMENT).all()):
        raise ValueError(f"The shape table's origin or radius differs from the scene objects' surfaces (relative error): "
                         f"{dict(zip((names[k] for k in rows), error.tolist()))}.")
    table.sha256 = file_sha256(path)
    setattr(env, SHAPE_TABLE_ATTRIBUTE, table)
    return table


class ObjectShapeObservation(ManagerTermBase):
    """The frozen code and the standardized radius of every environment's current object (the catalog's live index: a reset's
    object swap changes it) in the frame of its episode."""

    NORMALIZATION = OBJECT_SHAPE_NORMALIZATION

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._frames = get_sensor_model(env).object_frames
        self.COLUMNS = self._frames.table.columns

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        return self._frames.shape_input()


@configclass
class ObjectShapeObservationCfg(ObsGroup):
    shape = ObsTerm(func=ObjectShapeObservation)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


def object_shape_contract(env: ManagerBasedEnv) -> dict | None:
    """Checkpoint record of the frozen object-shape input (None when the environment has no such group): the table file
    and the frozen encoder file it was built from, by digest, and the input layout. A resume or playback must read the
    same values."""
    if getattr(getattr(env.cfg, "observations", None), OBJECT_SHAPE_KEY, None) is None:
        return None
    table = policy_shape_table(env)
    return {"group": OBJECT_SHAPE_KEY, "table_schema": SHAPE_ORIENTATIONS_SCHEMA, "table_sha256": table.sha256,
            "frozen_encoder_sha256": table.frozen_sha256, "origin": table.origin, "frames": table.frames,
            "feature_width": table.feature_width, "width": len(table.columns), "size_columns": list(SIZE_COLUMNS),
            "objects": list(table.names), "source": "precomputed_table_lookup_missing_object_is_an_error",
            "normalization": OBJECT_SHAPE_NORMALIZATION, "roles": ["actor", "critic"]}


__all__ = [
    "OBJECT_SHAPE_KEY",
    "OBJECT_SHAPE_NORMALIZATION",
    "ObjectShapeObservation",
    "ObjectShapeObservationCfg",
    "object_shape_contract",
    "policy_shape_table",
    "shape_object_name",
]

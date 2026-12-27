from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch


def test_object_variants_come_from_the_recorded_clone_layout() -> None:
    """The catalog reads the clone strategy's layout the environment recorded (Newton selects the variants only in
    init_solver, after the terms that build the catalog); construction fails when Newton's selection differs."""
    from manipulation.tasks.kestrel.core.env import KestrelEnv
    from manipulation.tasks.kestrel.core.scene.object_catalog import (
        env_object_indices_from_clone_plan,
    )

    layout = np.array([0, 2, 1, 0], dtype=np.int64)

    def env_with(selected) -> SimpleNamespace:
        obj = SimpleNamespace(mesh_variant_ids=SimpleNamespace(torch=torch.tensor(selected, dtype=torch.int32)))
        return SimpleNamespace(object_variant_layout=layout, device=torch.device("cpu"), scene={"object": obj})

    assert env_object_indices_from_clone_plan(env_with([0, 0, 0, 0])).tolist() == [0, 2, 1, 0]
    KestrelEnv._check_object_variants(env_with([0, 2, 1, 0]))
    with pytest.raises(RuntimeError, match="differ from the clone strategy"):
        KestrelEnv._check_object_variants(env_with([0, 0, 0, 0]))

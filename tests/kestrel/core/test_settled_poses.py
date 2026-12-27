from __future__ import annotations
import json
import numpy as np
import pytest
import torch
from manipulation.tasks.kestrel.core.targets.derived_inputs import write_assembled_header
DIGEST = "ab" * 32
from manipulation.tasks.kestrel.core.mdp.settled_poses import (
    SETTLED_POSE_BANK_SCHEMA,
)
from manipulation.tasks.kestrel.core.mdp.settled_poses import (
    SettledPoseBank,
)
from manipulation.tasks.kestrel.core.mdp.settled_poses import (
    settled_pose_bank_sha256,
)


def _random_quaternions(count, seed):
    generator = torch.Generator().manual_seed(seed)
    q = torch.randn(count, 4, dtype=torch.float64, generator=generator)
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)


def _write_bank(path, poses, schema=SETTLED_POSE_BANK_SCHEMA):
    np.savez(
        path,
        metadata=np.array(json.dumps({"schema": schema})),
        **{f"{key}_quaternion_xyzw": value for key, value in poses.items()},
    )
    write_assembled_header(path, "derived_input/settled_pose_bank", target_set=DIGEST)
    return path


def test_the_settled_pose_bank_draws_each_object_from_its_own_poses(tmp_path):
    poses = {
        "mug": _random_quaternions(64, 1).numpy(),
        "cube": _random_quaternions(80, 2).numpy(),
    }
    bank = SettledPoseBank(
        _write_bank(tmp_path / "bank.npz", poses), ("mug", "cube"), "cpu", torch.float64
    , target_set=DIGEST)
    assert bank.count.tolist() == [64, 80] and bank.start.tolist() == [0, 64]
    assert bank.sha256 == settled_pose_bank_sha256(tmp_path / "bank.npz")
    torch.manual_seed(0)
    objects = torch.tensor([0, 1] * 20000)
    drawn = bank.sample(objects)
    for index, key in enumerate(("mug", "cube")):
        rows = drawn[objects == index]
        own = torch.tensor(poses[key])
        match = (rows[:, None, :] - own[None]).abs().amax(-1) < 1e-12
        assert match.any(-1).all() and match.any(0).all()


def test_a_broken_settled_pose_bank_is_rejected(tmp_path):
    good = _random_quaternions(64, 3).numpy()
    with pytest.raises(ValueError, match="needs settled_pose_bank_path"):
        SettledPoseBank(None, ("mug",), "cpu", target_set=DIGEST)
    with pytest.raises(ValueError, match="is not a settled-pose bank"):
        SettledPoseBank(
            _write_bank(tmp_path / "schema.npz", {"mug": good}, schema="other"),
            ("mug",),
            "cpu",
         target_set=DIGEST)
    for name, poses in (
        ("missing", {"cube": good}),
        ("few", {"mug": good[:63]}),
        ("scaled", {"mug": 2.0 * good}),
        ("nan", {"mug": np.where(np.arange(4) == 0, np.nan, good)}),
        ("shape", {"mug": good[:, :3]}),
    ):
        with pytest.raises(
            ValueError, match="finite unit quaternions for object 'mug'"
        ):
            SettledPoseBank(
                _write_bank(tmp_path / f"{name}.npz", poses), ("mug",), "cpu"
            , target_set=DIGEST)

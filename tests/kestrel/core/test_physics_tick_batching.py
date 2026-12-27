from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import warp as wp

from manipulation.tasks.kestrel.core.control.joint_index import (
    select_joints,
    setter_joint_ids,
)
from manipulation.tasks.kestrel.core.sensing.object_clearance import (
    box_table_clearance,
)


def test_select_joints_matches_list_indexing_and_follows_list_changes():
    owner = SimpleNamespace(_joint_ids=[4, 1, 2])
    values = torch.arange(30.0).view(5, 6)
    torch.testing.assert_close(select_joints(values, owner, '_joint_ids'), values[:, [4, 1, 2]], rtol=0, atol=0)
    limits = torch.arange(60.0).view(5, 6, 2)
    torch.testing.assert_close(select_joints(limits, owner, '_joint_ids'), limits[:, [4, 1, 2]], rtol=0, atol=0)
    cached = owner._fixed_joint_ids_index[1]
    select_joints(values, owner, '_joint_ids')
    assert owner._fixed_joint_ids_index[1] is cached
    owner._joint_ids = [0, 5]
    torch.testing.assert_close(select_joints(values, owner, '_joint_ids'), values[:, [0, 5]], rtol=0, atol=0)
    owner._joint_ids = slice(1, 3)
    torch.testing.assert_close(select_joints(values, owner, '_joint_ids'), values[:, 1:3], rtol=0, atol=0)

def test_cached_clearance_extents_keep_values_and_validation():
    pose = torch.tensor([[0.0, 0.0, 0.1, 0.2, 0.1, 0.3, 0.9]])
    pose[:, 3:] /= pose[:, 3:].norm(dim=-1, keepdim=True)
    table = torch.zeros(1)
    first = box_table_clearance(pose, table, (0.03, 0.02, 0.01))
    second = box_table_clearance(pose, table, [0.03, 0.02, 0.01])
    assert torch.equal(first, second)
    with pytest.raises(ValueError, match='three positive'):
        box_table_clearance(pose, table, (0.03, 0.0, 0.01))

def test_setter_joint_ids_build_one_int32_array_per_list_and_device():
    owner = SimpleNamespace(_joint_ids=[3, 0, 5])
    ids = setter_joint_ids(owner, '_joint_ids', torch.device('cpu'))
    assert ids.dtype == wp.int32 and ids.numpy().tolist() == [3, 0, 5]
    assert setter_joint_ids(owner, '_joint_ids', torch.device('cpu')) is ids
    owner._joint_ids = [1]
    assert setter_joint_ids(owner, '_joint_ids', torch.device('cpu')).numpy().tolist() == [1]
    owner._joint_ids = slice(None)
    assert setter_joint_ids(owner, '_joint_ids', torch.device('cpu')) == slice(None)

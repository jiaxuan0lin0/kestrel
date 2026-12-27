"""B3's recall rows of Kestrel's best-so-far recall (the user 11-27; task/guidance/reference_guidance.py,
ReferenceRecall's launch core/mdp/reference_contact_warp.recall_row_distances): the plain and the point-normal distance
of every row against B3's own kernels (contact_distances, contact_point_normal_distances on the gathered body poses) bit
for bit and B3's torch path (ReferenceDistance on the CPU) within its tolerance; the device mask (the evaluated rows, the
coverage, an unknown target, the install's include) leaves the other environments untouched. On the rest-mode set's
reference table and the palmar geometry; CPU and CUDA."""
from __future__ import annotations

import functools

import pytest
import torch
import warp as wp

from manipulation.tasks.kestrel.core.mdp import reference_contact as rc
from manipulation.tasks.kestrel.core.mdp.reference_contact_warp import (contact_distances,
                                                                         contact_point_normal_distances,
                                                                         recall_row_distances)
from manipulation.tasks.kestrel.core.sensing.palmar_contacts import ANNOTATION_PATH
from manipulation.tasks.kestrel.core.targets.reference_contacts import read_reference_table
from manipulation.tasks.kestrel.task.guidance.reference_guidance import (RECALL_LENGTH_M,
                                                                          KernelLaunch,
                                                                          recall_rows_reference)

SET = "newton_pilot100x10_restmodes"
LENGTH = float(torch.tensor(RECALL_LENGTH_M, dtype=torch.float32))
SENTINEL = -7.0


def _devices():
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


@functools.lru_cache(maxsize=None)
def _payload():
    return read_reference_table(SET)[0]


def _case(device, n=96, seed=5):
    """A table of 40 targets (one made uncovered), random object and link poses near the reference points (the
    articulation's links a permutation of the geometry bodies plus 3 others), random rows and evaluated-row flags."""
    names = rc.geometry_arrays(ANNOTATION_PATH)[0]
    ids = sorted(int(row["target_id"]) for row in _payload()["targets"])[::120][:40]
    table = rc.ReferenceTable(_payload(), names, device, target_ids=ids)
    table.covered[3] = False
    model = rc.ReferenceDistance(ANNOTATION_PATH, "cpu")
    g = torch.Generator().manual_seed(seed)
    links = len(names) + 3
    body_links = torch.randperm(links, generator=g)[:len(names)].to(torch.int32)
    goals = table.target_ids.cpu()[torch.randint(0, len(ids), (n,), generator=g)]
    goals[:2] = 13                                                              # unknown targets
    obj = torch.zeros(n, 7)
    obj[:, :3] = 0.05 * torch.randn(n, 3, generator=g)
    q = torch.randn(n, 4, generator=g)
    obj[:, 3:] = q / q.norm(dim=-1, keepdim=True)
    poses = torch.zeros(n, links, 7)
    poses[..., :3] = obj[:, None, :3] + 0.04 * torch.randn(n, links, 3, generator=g)
    quat = torch.randn(n, links, 4, generator=g)
    poses[..., 3:] = quat / quat.norm(dim=-1, keepdim=True)
    obj[2, 3] = float("nan")                                                    # a non-finite object pose
    rows = 18
    level = torch.randint(1, rows + 1, (n,), generator=g)
    evaluated = torch.rand(rows, generator=g) < 0.7
    evaluated[0] = True
    to = functools.partial(torch.Tensor.to, device=device)
    return dict(table=table, model=model, goals=to(goals), obj=to(obj), poses=to(poses), body_links=to(body_links),
                level=to(level), evaluated=to(evaluated), names=names)


def _launch(c, include, install, device):
    table = c["table"]
    n, width = len(c["goals"]), table.points.shape[1]
    distance = torch.full((n, width), SENTINEL, device=device)
    normal = torch.full((n, width), SENTINEL, device=device)
    active = torch.full((n,), -1, dtype=torch.int32, device=device)
    model = c["model"]
    args = (c["goals"], table.target_ids.contiguous(), table.covered.contiguous(), c["level"], c["evaluated"], include,
            install, table.points.float().contiguous(), table.normals.float().contiguous(),
            table.bodies.to(torch.int32).contiguous(), table.valid.contiguous(), c["body_links"], c["poses"],
            c["obj"], model.triangles.to(device).contiguous(), model.triangle_normals.to(device).contiguous(),
            model.ranges.to(device).contiguous(), LENGTH, distance, normal, active)
    KernelLaunch(recall_row_distances, device)(tuple(distance.shape), args)
    return distance, normal, active


def _b3_kernels(c, slots, rows, device):
    """B3's two kernels over the environments ``rows`` with the body poses gathered into the geometry order."""
    table, model = c["table"], c["model"]
    poses = c["poses"][rows].index_select(1, c["body_links"].long()).contiguous()
    obj = c["obj"][rows].contiguous()
    out = []
    for kernel in (contact_distances, contact_point_normal_distances):
        values = torch.empty((len(rows), table.points.shape[1]), device=device)
        common = [wp.from_torch(table.bodies.to(torch.int32).contiguous(), dtype=wp.int32),
                  wp.from_torch(table.valid.to(torch.int32).contiguous(), dtype=wp.int32),
                  wp.from_torch(poses, dtype=wp.float32), wp.from_torch(obj, dtype=wp.float32),
                  wp.from_torch(model.triangles.to(device).contiguous(), dtype=wp.vec3)]
        head = [wp.from_torch(slots.to(torch.int32).contiguous(), dtype=wp.int32),
                wp.from_torch(table.points.contiguous(), dtype=wp.vec3)]
        ranges = wp.from_torch(model.ranges.to(device).contiguous(), dtype=wp.int32)
        if kernel is contact_distances:
            inputs = [*head, *common, ranges, wp.from_torch(values, dtype=wp.float32)]
        else:
            lengths = torch.full((len(rows),), LENGTH, device=device)
            inputs = [*head, wp.from_torch(table.normals.contiguous(), dtype=wp.vec3), *common,
                      wp.from_torch(model.triangle_normals.to(device).contiguous(), dtype=wp.vec3), ranges,
                      wp.from_torch(lengths, dtype=wp.float32), wp.from_torch(values, dtype=wp.float32)]
        wp.launch(kernel, dim=values.shape, inputs=inputs, device=str(device))
        out.append(values)
    return out


@pytest.mark.parametrize("device", _devices())
def test_the_rows_are_b3s_distances_bit_for_bit_and_its_torch_path_within_tolerance(device):
    c = _case(device)
    table = c["table"]
    n = len(c["goals"])
    include = torch.zeros(n, dtype=torch.bool, device=device)
    distance, normal, active = _launch(c, include, 0, device)
    slots, covered = table.slots(c["goals"])
    expected = covered & c["evaluated"][c["level"] - 1]
    assert torch.equal(active.bool(), expected) and 20 < int(expected.sum()) < n
    # Inactive environments: untouched.
    assert (distance[~expected] == SENTINEL).all() and (normal[~expected] == SENTINEL).all()
    rows = torch.nonzero(expected).flatten()
    plain, point_normal = _b3_kernels(c, slots[rows], rows, device)
    finite = torch.isfinite(c["obj"][rows]).all(-1)
    for got, b3 in ((distance[rows], plain), (normal[rows], point_normal)):
        assert torch.equal(got[finite], b3[finite])
        assert torch.isnan(got[~finite][table.valid[slots[rows][~finite]]]).all()
    valid = table.valid[slots[rows]]
    assert torch.isinf(distance[rows][~valid]).all() and (distance[rows][valid & finite[:, None]] < 0.5).all()
    both = torch.isfinite(normal[rows]) & torch.isfinite(distance[rows])
    assert (normal[rows][both] >= distance[rows][both]).all()                 # D >= d (the normal term >= 0)
    # B3's torch path (CPU, float32 point-triangle rule) within its kernel test's tolerance.
    cpu = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in c.items()}
    cpu["table"] = rc.ReferenceTable(_payload(), c["names"], "cpu", target_ids=table.target_ids.tolist())
    cpu["table"].covered[3] = False
    ref_d = torch.full((n, table.points.shape[1]), SENTINEL)
    ref_n, ref_active = ref_d.clone(), torch.zeros(n, dtype=torch.int32)
    recall_rows_reference(cpu["goals"], cpu["table"].target_ids, cpu["table"].covered, cpu["level"], cpu["evaluated"],
                          include.cpu(), 0, cpu["table"], cpu["model"], cpu["body_links"], cpu["poses"], cpu["obj"],
                          LENGTH, ref_d, ref_n, ref_active)
    assert torch.equal(ref_active, active.cpu())
    keep = expected.cpu() & torch.isfinite(cpu["obj"]).all(-1)
    for got, ref in ((distance.cpu(), ref_d), (normal.cpu(), ref_n)):
        ok = torch.isfinite(ref[keep])
        assert torch.equal(ok, torch.isfinite(got[keep])) and ok.any()
        torch.testing.assert_close(got[keep][ok], ref[keep][ok], atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("device", _devices())
def test_an_install_traverses_only_its_included_environments(device):
    c = _case(device, seed=9)
    n = len(c["goals"])
    include = torch.zeros(n, dtype=torch.bool, device=device)
    include[::3] = True
    distance, _, active = _launch(c, include, 1, device)
    every, _, every_active = _launch(c, include, 0, device)
    # Excluded environments: inactive (as K's traversal), their rows not written.
    assert (active[~include] == 0).all() and (distance[~include] == SENTINEL).all()
    assert torch.equal(active[include], every_active[include])
    on = include & (every_active == 1)
    assert torch.equal(distance[on].nan_to_num(-1.0), every[on].nan_to_num(-1.0)) and on.any()

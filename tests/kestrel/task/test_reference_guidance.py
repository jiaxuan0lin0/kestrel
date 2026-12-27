"""B3's K score of the kept rows (task/guidance/reference_guidance.py; PLAN_C_v2 5.4, appendix R2): the fused
Warp kernels against their torch references bit for bit, the score against B3's functions and the device mask by row
before any per-row work. CPU only (the Warp kernels run on Warp's CPU device); the run's TargetSet
newton_pilot100x10_v3mass (its reference and patch tables). The best-so-far ledger that pays it:
test_best_progress.py."""

import math

import pytest
import torch

from manipulation.tasks.kestrel.core.kernels.warp_math import reciprocal_f32
from manipulation.tasks.kestrel.core.mdp import reference_contact as rc
from manipulation.tasks.kestrel.core.mdp.reference_contact_warp import kept_patch_distance_angles
from manipulation.tasks.kestrel.core.sensing.palmar_contacts import ANNOTATION_PATH
from manipulation.tasks.kestrel.core.targets.reference_contacts import read_reference_table
from manipulation.tasks.kestrel.core.targets.target_set import resolve
from manipulation.tasks.kestrel.task.guidance import reference_guidance as rg
from manipulation.tasks.kestrel.task.course.ladder import KEPT_LENGTH_M

TARGET_SET = resolve("newton_pilot100x10_v3mass")
TABLE_PAYLOAD, TABLE_DIGEST = read_reference_table(TARGET_SET)
DISTANCE = rc.ReferenceDistance(ANNOTATION_PATH)
TABLE = rc.ReferenceTable(TABLE_PAYLOAD, DISTANCE.body_names)
PATCHES = rc.load_reference_patches(TABLE, DISTANCE, TABLE_DIGEST, TARGET_SET)
TARGET_IDS = TABLE.target_ids.tolist()
# An articulation whose link list holds the geometry bodies in another order between other links.
LINKS = ["fr3_link0", *reversed(DISTANCE.body_names), "fr3_link8"]
BODY_IDS = torch.tensor([LINKS.index(name) for name in DISTANCE.body_names])
WIDTH = TABLE.points.shape[1]
L_KEPT = KEPT_LENGTH_M         # 2 cm (the user 11-25; B3 ran 1 cm)
DT = 1.0 / 60.0
INV_DT = reciprocal_f32(DT)
INV_PI = reciprocal_f32(math.pi)
SENTINEL = -7.0


def _quaternions(n, rng):
    q = torch.randn(n, 4, generator=rng)
    return q / q.norm(dim=-1, keepdim=True)


def _poses(n, rng, spread=0.04):
    """Random link poses (n, links, 7) and object poses (n, 7), xyzw."""
    links = torch.zeros(n, len(LINKS), 7)
    links[..., :3] = spread * torch.randn(n, len(LINKS), 3, generator=rng)
    links[..., 3:] = _quaternions(n * len(LINKS), rng).reshape(n, len(LINKS), 4)
    obj = torch.zeros(n, 7)
    obj[:, :3] = spread * torch.randn(n, 3, generator=rng)
    obj[:, 3:] = _quaternions(n, rng)
    return links, obj


def _targets(n, rng):
    return torch.tensor(TARGET_IDS)[torch.randint(0, len(TARGET_IDS), (n,), generator=rng)]


def _bits(shape, rng, p=0.5):
    return torch.rand(shape, generator=rng) < p


def _run_both(kernel, reference, args, outputs):
    """Run ``kernel`` (Warp CPU) and ``reference`` (torch) on separate copies of the in-place buffers at ``outputs``
    (argument positions) and return both copies."""
    copies = []
    for run in (lambda a: rg.KernelLaunch(kernel, "cpu")(a[0].shape[0], a), lambda a: reference(*a)):
        a = [x.clone() if i in outputs else x for i, x in enumerate(args)]
        run(a)
        copies.append([a[i] for i in outputs])
    return copies


# -- the K traversal --------------------------------------------------------------------------------------------------
def _row_args(n, rng, install=0):
    """kept_patch_distance_angles' arguments on the real table: kept / include bits, one goal outside the table,
    sentinel row buffers."""
    goals = _targets(n, rng)
    goals[0] = max(TARGET_IDS) + 1
    links, obj = _poses(n, rng)
    kept, include = _bits(n, rng, 0.7), _bits(n, rng, 0.5)
    rows = [torch.full((n, WIDTH), SENTINEL) for _ in range(3)]
    return [goals, TABLE.target_ids, TABLE.covered, kept, include, install, TABLE.points, TABLE.normals,
            PATCHES.body.to(torch.int32), PATCHES.facing, PATCHES.spans, PATCHES.indices, BODY_IDS.to(torch.int32),
            links, obj, DISTANCE.triangles, *rows, torch.full((n,), 5, dtype=torch.int32),
            torch.full((n,), 5, dtype=torch.int32)]


@pytest.mark.parametrize("install", [0, 1])
def test_the_k_traversal_masks_before_any_row_and_equals_the_subset_kernel(install):
    rng = torch.Generator().manual_seed(4 + install)
    n = 64
    args = _row_args(n, rng, install)
    goals, kept, include, links, obj = args[0], args[3], args[4], args[13], args[14]
    rg.KernelLaunch(kept_patch_distance_angles, "cpu")((n, WIDTH), args)
    distance, angle, sigma, active, slots = args[16:21]
    raw = torch.searchsorted(TABLE.target_ids, goals)
    known = (raw < len(TARGET_IDS)) & (TABLE.target_ids[raw.clamp(max=len(TARGET_IDS) - 1)] == goals)
    ok = kept & known & (include if install else True)
    assert torch.equal(active.bool(), ok) and torch.equal(slots.long(), torch.where(ok, raw, -1))
    assert not ok[0] and ok.sum() > 8
    # Inactive environments: no row written (no traversal, no row score).
    for buffer in (distance, angle, sigma):
        assert (buffer[~ok] == SENTINEL).all()
    # Active ones: the subset kernel's values bit for bit (the same patch_row).
    selected = torch.nonzero(ok).flatten()
    subset = rc.patch_distance_angles_warp(TABLE, PATCHES, DISTANCE.triangles, raw[selected],
                                           links[selected].index_select(1, BODY_IDS), obj[selected], signed=True)
    for full, part in zip((distance, angle, sigma), subset, strict=True):
        assert torch.equal(full[selected], part)
    # The torch reference: the same mask and rows, the values within the kernel / torch patch tolerance.
    again = _row_args(n, torch.Generator().manual_seed(4 + install), install)
    ref = [x.clone() if isinstance(x, torch.Tensor) else x for x in again]
    rg.kept_rows_reference(ref[0], ref[1], ref[2], ref[3], ref[4], install, TABLE, PATCHES, DISTANCE.triangles,
                           BODY_IDS, ref[13], ref[14], *ref[16:21])
    assert torch.equal(ref[19], active) and torch.equal(ref[20], slots)
    used = PATCHES.used[raw.clamp(max=len(TARGET_IDS) - 1)] & ok[:, None]
    assert torch.equal(torch.isinf(ref[16]) & ok[:, None], torch.isinf(distance) & ok[:, None])
    torch.testing.assert_close(ref[16][used], distance[used], atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(ref[17][used], angle[used], atol=2e-5, rtol=0)
    torch.testing.assert_close(ref[18][used], sigma[used], atol=2e-6, rtol=1e-5)
    assert (ref[16][~ok] == SENTINEL).all()


# -- the K score kernel -----------------------------------------------------------------------------------------------
SCORE_OUTPUTS = (12,)    # value


def _score_args(n, rng, install=0):
    """_kept_score_kernel's arguments on the real table's rows: random row values (NaN / inf / behind the face /
    negative distances), active and include bits, a sentinel value buffer."""
    slots = torch.randint(0, len(TARGET_IDS), (n,), generator=rng).to(torch.int32)
    distance = 0.03 * torch.rand(n, WIDTH, generator=rng)
    angle = math.pi * torch.rand(n, WIDTH, generator=rng)
    sigma = 0.01 * torch.randn(n, WIDTH, generator=rng)
    for buffer in (distance, angle, sigma):
        buffer[_bits(buffer.shape, rng, 0.03)] = float("nan")
    distance[_bits(distance.shape, rng, 0.03)] = float("inf")
    distance[_bits(distance.shape, rng, 0.02)] = -0.001
    sigma[_bits(sigma.shape, rng, 0.02)] = 0.0
    sigma[_bits(sigma.shape, rng, 0.02)] = -float("inf")
    active = _bits(n, rng, 0.6)
    return [active.to(torch.int32), slots, TABLE.fingers.to(torch.int32), PATCHES.used, distance, angle, sigma,
            torch.where(_bits(n, rng, 0.7), L_KEPT, 0.05), _bits(n, rng, 0.5), install, INV_PI, rc.SIDE_WEIGHT,
            torch.full((n,), SENTINEL)]


@pytest.mark.parametrize("install", [0, 1])
def test_the_k_score_kernel_equals_its_torch_reference_bit_for_bit(install):
    rng = torch.Generator().manual_seed(6 + install)
    n = 512
    args = _score_args(n, rng, install)
    fused, reference = _run_both(rg._kept_score_kernel, rg.kept_score_reference, args, SCORE_OUTPUTS)
    torch.testing.assert_close(fused[0], reference[0], atol=0, rtol=0, equal_nan=True)
    value, active, include = fused[0], args[0].bool(), args[8]
    rows = include if install else torch.ones_like(include)
    assert torch.isnan(value[rows & ~active]).all() and (value[rows & active] > 0).any()
    assert (value[~rows] == SENTINEL).all()


def test_the_k_score_is_b3s_side_aware_n():
    rng = torch.Generator().manual_seed(8)
    n = 512
    args = _score_args(n, rng)
    rg.kept_score_reference(*args)
    active, slots, value = args[0].bool(), args[1].long(), args[12]
    h, *_ = rc.patch_quality(rc.side_aware_distance(args[4], args[6]), args[5], TABLE.fingers[slots],
                             PATCHES.used[slots], args[7])
    # B3's patch_quality divides theta by pi (on the CPU; its CUDA run multiplied by the float32 reciprocal, as here).
    torch.testing.assert_close(value[active], h[active], atol=1e-6, rtol=1e-6)
    assert (value[active] > 0).sum() > 100 and torch.isnan(value[~active]).all()

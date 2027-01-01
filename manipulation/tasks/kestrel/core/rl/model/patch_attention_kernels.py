"""The kernels of the surface tokens' pretrained branch (surface_tokens.py): the first linear map of the patches' features (Triton),
which patches are near a point and how they lie to it (Warp), and the attention over them, forward and backward (Triton).

A point of the hand reads its 8 nearest patches. For patch t of a point p

    h_t = f_t + W_g g_t + b          f_t the mapped features of the patch, g_t the 14 geometry numbers
    x_t = LayerNorm(W_2 SiLU(h_t) + b_2)
    s_th = x_t . F_ph                F_ph the point's query of head h folded with the keys: W_k^T q / sqrt(32)
    y_h = W_v,h sum_t softmax_t(s_th) x_t

Written as torch operations this moves 8 x 36 x 128 numbers per row in and out of the memory at every step of the chain. Here a
program holds the patches of a few rows at one point in registers from the first line to the last, and the backward pass computes
the chain again instead of keeping it: nothing per patch is stored but its index and its geometry. The matrix products run in bf16
on the tensor cores and add up in fp32, everything else is fp32. The patches of a program's block of rows and its read-outs, one
per row and head, are the rows and columns of its matrices; a patch of another row than the read-out's has the weight 0.

A row's output depends on no other row and not on their number.
"""
from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
import warp as wp

from ...kernels.launch import KernelLaunch

wp.init()
wp.set_module_options({"fuse_fp": True, "enable_backward": False, "fast_math": False})

KEYPOINTS = 18
POINTS = 2 * KEYPOINTS                  # the hand now, the hand in the target grasp
PATCHES = 128                           # the encoder's (shape/local_features.py)
NEAREST = 8
WIDTH, HEADS, HEAD_DIM = 128, 4, 32
GEOMETRY = 14
RECORD = GEOMETRY + 2                   # and a one for the bias, and a zero
OFFSET_GAIN = wp.constant(20.0)         # 1 / 0.05 m, as in the hand-object attention's tokens
PLACE_GAIN = wp.constant(10.0)          # 1 / 0.1 m
# A program walks through its rows a block at a time: rows of a block, its threads' warps, the stages of its loop (the fastest
# of 2 to 16 rows, 4 to 16 warps, 1 and 2 stages on an RTX 5090).
FORWARD, BACKWARD = {"ROWS": 16, "num_warps": 4, "num_stages": 1}, {"ROWS": 4, "num_warps": 8, "num_stages": 2}
FORWARD_ROWS = 64                       # the rows of a program
MAP = {"BLOCK": 32, "num_warps": 4, "num_stages": 1}      # the fastest of 16 to 128 patches, 2 to 8 warps on an RTX 5090
BACKWARD_PARTS = 32                     # the programs of a point: each adds up weight gradients of its own

_vec8i = wp.types.vector(length=8, dtype=wp.int32)
_vec8f = wp.types.vector(length=8, dtype=wp.float32)


@wp.kernel
def _patch_records(snapshot: wp.array2d(dtype=float), snapshot_int: wp.array2d(dtype=wp.int32), target: wp.array2d(dtype=float),
                   target_int: wp.array2d(dtype=wp.int32), group: wp.array(dtype=wp.int32), anchor: int, anchor_palm: wp.vec3,
                   points: wp.array2d(dtype=wp.vec3), normals: wp.array2d(dtype=wp.vec3), scale: wp.array(dtype=float),
                   centres: wp.array3d(dtype=wp.int16), object_row: wp.array(dtype=wp.int32), size: wp.array(dtype=float),
                   rotations: wp.array(dtype=wp.mat33), patch: wp.array3d(dtype=wp.int32), record: wp.array4d(dtype=wp.bfloat16),
                   position: wp.array3d(dtype=float)):
    """Point p of row m, in the object frame: its nearest patches, as rows of the groups' stacked patches, their geometry numbers in
    the palm frame, and the point's own place there. The palm keypoint ``anchor``, ``anchor_palm`` in the palm frame, gives the
    palm's place."""
    p, m = wp.tid()
    g = group[m]
    slot = snapshot_int[m, 274] & 0x7FFFFF
    frame = target_int[g, 271] & 0x7FFFFF
    turn = wp.quat(snapshot[m, 270], snapshot[m, 271], snapshot[m, 272], snapshot[m, 273])
    if p < 18:
        x = wp.vec3(snapshot[m, 216 + 3 * p], snapshot[m, 217 + 3 * p], snapshot[m, 218 + 3 * p])
    else:
        k = p - 18
        x = wp.vec3(target[g, 216 + 3 * k], target[g, 217 + 3 * k], target[g, 218 + 3 * k])
    s = scale[slot]
    row = object_row[slot]
    distance = _vec8f(1.0e30)
    near = _vec8i(0)
    for c in range(128):
        r = points[slot, int(centres[row, frame, c])] * s - x
        d = wp.dot(r, r)
        if d < distance[7]:
            i = int(7)
            while i > 0 and d < distance[i - 1]:
                distance[i] = distance[i - 1]
                near[i] = near[i - 1]
                i = i - 1
            distance[i] = d
            near[i] = c
    axes = rotations[frame]
    first = wp.quat_rotate(turn, axes[0])
    second = wp.quat_rotate(turn, axes[1])
    for t in range(8):
        i = int(centres[row, frame, near[t]])
        r = wp.quat_rotate(turn, points[slot, i] * s - x) * OFFSET_GAIN
        n = wp.quat_rotate(turn, normals[slot, i])
        patch[p, m, t] = 128 * g + near[t]
        for j in range(3):
            record[p, m, t, j] = wp.bfloat16(r[j])
            record[p, m, t, 4 + j] = wp.bfloat16(n[j])
            record[p, m, t, 8 + j] = wp.bfloat16(first[j])
            record[p, m, t, 11 + j] = wp.bfloat16(second[j])
        record[p, m, t, 3] = wp.bfloat16(wp.length(r))
        record[p, m, t, 7] = wp.bfloat16(size[slot])
        record[p, m, t, 14] = wp.bfloat16(1.0)
        record[p, m, t, 15] = wp.bfloat16(0.0)
    anchor_object = wp.vec3(snapshot[m, 216 + 3 * anchor], snapshot[m, 217 + 3 * anchor], snapshot[m, 218 + 3 * anchor])
    place = wp.quat_rotate(turn, x - anchor_object) + anchor_palm
    for j in range(3):
        position[m, p, j] = place[j] * PLACE_GAIN


# -- the features' linear map ------------------------------------------------------------------------------------------------------
@triton.jit
def _map_kernel(features, table, mean_ptr, std_ptr, weight_ptr, out, FEATURES: tl.constexpr, WIDTH: tl.constexpr,
                PATCHES: tl.constexpr, BLOCK: tl.constexpr):
    """BLOCK patches of one target: the stored features, standardized, times the weight."""
    first = tl.program_id(1) * BLOCK
    patch, feature, column = tl.arange(0, BLOCK), tl.arange(0, FEATURES), tl.arange(0, WIDTH)
    source = features + (tl.load(table + tl.program_id(0)).to(tl.int64) * PATCHES + first) * FEATURES
    x = tl.load(source + patch[:, None] * FEATURES + feature[None, :]).to(tl.float32)
    x = ((x - tl.load(mean_ptr + feature)[None, :]) / tl.load(std_ptr + feature)[None, :]).to(tl.bfloat16)
    weight = tl.load(weight_ptr + column[:, None] * FEATURES + feature[None, :])
    y = tl.dot(x, tl.trans(weight)).to(tl.bfloat16)
    out += (tl.program_id(0).to(tl.int64) * PATCHES + first) * WIDTH
    tl.store(out + patch[:, None] * WIDTH + column[None, :], y)


class PatchMap(torch.autograd.Function):
    """(T, PATCHES, WIDTH) bf16: ``weight`` (WIDTH, inputs) on the standardized features of every patch of the tables ``table``
    (T,) of ``features`` (tables, PATCHES, inputs) fp16; a gradient for the weight only."""

    @staticmethod
    def forward(ctx, weight, features, table, mean, std):
        out = torch.empty(len(table), PATCHES, WIDTH, dtype=torch.bfloat16, device=features.device)
        ctx.save_for_backward(features, table, mean, std)
        if len(table):
            _map_kernel[(len(table), PATCHES // MAP["BLOCK"])](
                features, table, mean, std, weight.to(torch.bfloat16).contiguous(), out, FEATURES=features.shape[-1], WIDTH=WIDTH,
                PATCHES=PATCHES, **MAP)
        return out

    @staticmethod
    def backward(ctx, gradient):
        features, table, mean, std = ctx.saved_tensors
        x = features[table].float().sub_(mean).div_(std).to(torch.bfloat16)
        return (gradient.flatten(0, 1).t() @ x.flatten(0, 1)).float(), None, None, None, None


# -- the attention ---------------------------------------------------------------------------------------------------------------
# One read-out of a block: row j // HEADS of its rows, head j % HEADS. ``queries`` holds a point's four folded queries ROWS times,
# so the matrices of the read-outs have ROWS x HEADS columns.
@triton.jit
def _embed(patches, patch, record, w_geometry, w_hidden, b_hidden, gamma, beta, eps, first, live, columns, WIDTH: tl.constexpr,
           NEAREST: tl.constexpr, RECORD: tl.constexpr, BLOCK: tl.constexpr):
    """The patches first .. first + BLOCK - 1 of the (point, row, near) order: their geometry, the hidden activation and its slope,
    the normalized embedding before (xhat) and after (x) the gain and the bias, and the normalization's factor."""
    token = first + tl.arange(0, BLOCK)
    index = tl.load(patch + token, mask=live, other=0)
    mapped = tl.load(patches + index[:, None] * WIDTH + columns[None, :], mask=live[:, None], other=0.0).to(tl.float32)
    geometry = tl.load(record + token[:, None] * RECORD + tl.arange(0, RECORD)[None, :], mask=live[:, None], other=0.0)
    h = mapped + tl.dot(geometry, w_geometry)
    gate = 1.0 / (1.0 + tl.exp(-h))
    hidden = (h * gate).to(tl.bfloat16)
    slope = gate * (1.0 + h * (1.0 - gate))
    raw = tl.dot(hidden, tl.trans(w_hidden)) + b_hidden[None, :]
    centred = raw - (tl.sum(raw, axis=1) / WIDTH)[:, None]
    factor = 1.0 / tl.sqrt(tl.sum(centred * centred, axis=1) / WIDTH + eps)
    xhat = centred * factor[:, None]
    return index, geometry, hidden, slope, xhat, xhat * gamma[None, :] + beta[None, :], factor


@triton.jit
def _weights(x, queries, own):
    """(BLOCK, ROWS x HEADS) the softmax over the patches of every read-out's own row."""
    score = tl.where(own, tl.dot(x.to(tl.bfloat16), queries), -1.0e30)
    score = tl.where(own, tl.exp(score - tl.max(score, axis=0)[None, :]), 0.0)
    return score / tl.sum(score, axis=0)[None, :]


@triton.jit
def _forward_kernel(patches, patch, record, w_geometry_ptr, w_hidden_ptr, b_hidden_ptr, gamma_ptr, beta_ptr, queries_ptr,
                    w_value_ptr, out, rows, segment, eps, WIDTH: tl.constexpr, HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
                    NEAREST: tl.constexpr, RECORD: tl.constexpr, POINTS: tl.constexpr, ROWS: tl.constexpr):
    point = tl.program_id(0) % POINTS
    start = tl.program_id(0) // POINTS * segment
    columns, readout, near = tl.arange(0, WIDTH), tl.arange(0, ROWS * HEADS), tl.arange(0, ROWS * NEAREST)
    b_hidden, gamma, beta = tl.load(b_hidden_ptr + columns), tl.load(gamma_ptr + columns), tl.load(beta_ptr + columns)
    own = (near // NEAREST)[:, None] == (readout // HEADS)[None, :]
    mine = (columns // HEAD_DIM)[None, :] == (readout % HEADS)[:, None]
    for row in range(start, min(start + segment, rows), ROWS):
        w_geometry = tl.load(w_geometry_ptr + tl.arange(0, RECORD)[:, None] * WIDTH + columns[None, :])
        w_hidden = tl.load(w_hidden_ptr + columns[:, None] * WIDTH + columns[None, :])
        queries = tl.load(queries_ptr + point * WIDTH * HEADS + columns[:, None] * HEADS + (readout % HEADS)[None, :])
        live = row + near // NEAREST < rows
        _, _, _, _, _, x, _ = _embed(patches, patch, record, w_geometry, w_hidden, b_hidden, gamma, beta, eps,
                                     (point * rows + row) * NEAREST, live, columns, WIDTH, NEAREST, RECORD, ROWS * NEAREST)
        pooled = tl.dot(tl.trans(_weights(x, queries, own).to(tl.bfloat16)), x.to(tl.bfloat16))
        w_value = tl.load(w_value_ptr + columns[:, None] * WIDTH + columns[None, :])
        value = tl.dot(pooled.to(tl.bfloat16), tl.trans(w_value))
        at = row + readout // HEADS
        tl.store(out + (at[:, None] * POINTS + point) * WIDTH + columns[None, :], value.to(tl.bfloat16),
                 mask=mine & (at < rows)[:, None])


@triton.jit
def _backward_kernel(patches, patch, record, w_geometry_ptr, w_hidden_ptr, b_hidden_ptr, gamma_ptr, beta_ptr, queries_ptr,
                     w_value_ptr, gradient, d_patches, sums, rows, segment, eps, WIDTH: tl.constexpr, HEADS: tl.constexpr,
                     HEAD_DIM: tl.constexpr, NEAREST: tl.constexpr, RECORD: tl.constexpr, POINTS: tl.constexpr,
                     ROWS: tl.constexpr, SUMS: tl.constexpr):
    """The gradients of a program's rows: of the mapped patches added to ``d_patches``, those of the weights to the program's row of
    ``sums``: W_2 and W_v (WIDTH, WIDTH) each, W_g with b (RECORD, WIDTH), the queries (WIDTH, ROWS x HEADS), b_2, the gain
    and the bias."""
    point = tl.program_id(0) % POINTS
    start = tl.program_id(0) // POINTS * segment
    columns, readout, near = tl.arange(0, WIDTH), tl.arange(0, ROWS * HEADS), tl.arange(0, ROWS * NEAREST)
    b_hidden, gamma, beta = tl.load(b_hidden_ptr + columns), tl.load(gamma_ptr + columns), tl.load(beta_ptr + columns)
    own = (near // NEAREST)[:, None] == (readout // HEADS)[None, :]
    mine = (columns // HEAD_DIM)[None, :] == (readout % HEADS)[:, None]
    d_hidden, d_value = tl.zeros([WIDTH, WIDTH], dtype=tl.float32), tl.zeros([WIDTH, WIDTH], dtype=tl.float32)
    d_geometry = tl.zeros([RECORD, WIDTH], dtype=tl.float32)
    d_queries = tl.zeros([WIDTH, ROWS * HEADS], dtype=tl.float32)
    d_bias, d_gamma = tl.zeros([WIDTH], dtype=tl.float32), tl.zeros([WIDTH], dtype=tl.float32)
    d_beta = tl.zeros([WIDTH], dtype=tl.float32)
    for row in range(start, min(start + segment, rows), ROWS):
        w_geometry = tl.load(w_geometry_ptr + tl.arange(0, RECORD)[:, None] * WIDTH + columns[None, :])
        w_hidden = tl.load(w_hidden_ptr + columns[:, None] * WIDTH + columns[None, :])
        queries = tl.load(queries_ptr + point * WIDTH * HEADS + columns[:, None] * HEADS + (readout % HEADS)[None, :])
        live = row + near // NEAREST < rows
        index, geometry, hidden, slope, xhat, x, factor = _embed(
            patches, patch, record, w_geometry, w_hidden, b_hidden, gamma, beta, eps, (point * rows + row) * NEAREST, live,
            columns, WIDTH, NEAREST, RECORD, ROWS * NEAREST)
        weights = _weights(x, queries, own)
        half = x.to(tl.bfloat16)
        pooled = tl.dot(tl.trans(weights.to(tl.bfloat16)), half)
        at = row + readout // HEADS
        g_value = tl.load(gradient + (at[:, None] * POINTS + point) * WIDTH + columns[None, :],
                          mask=mine & (at < rows)[:, None], other=0.0)
        w_value = tl.load(w_value_ptr + columns[:, None] * WIDTH + columns[None, :])
        d_value += tl.dot(tl.trans(g_value), pooled.to(tl.bfloat16))
        g_pooled = tl.dot(g_value, w_value).to(tl.bfloat16)
        # through the softmax, then from both of its sides to x
        along = tl.dot(half, tl.trans(g_pooled))
        g_score = (weights * (along - tl.sum(weights * along, axis=0)[None, :])).to(tl.bfloat16)
        d_queries += tl.dot(tl.trans(half), g_score)
        g_x = tl.dot(weights.to(tl.bfloat16), g_pooled) + tl.dot(g_score, tl.trans(queries))
        d_gamma += tl.sum(g_x * xhat, axis=0)
        d_beta += tl.sum(g_x, axis=0)
        # through the normalization
        g_x = g_x * gamma[None, :]
        mean, share = tl.sum(g_x, axis=1) / WIDTH, tl.sum(g_x * xhat, axis=1) / WIDTH
        g_raw = (g_x - mean[:, None] - xhat * share[:, None]) * factor[:, None]
        g_raw = tl.where(live[:, None], g_raw, 0.0)
        d_bias += tl.sum(g_raw, axis=0)
        g_raw_half = g_raw.to(tl.bfloat16)
        d_hidden += tl.dot(tl.trans(g_raw_half), hidden)
        g_h = tl.dot(g_raw_half, w_hidden) * slope
        d_geometry += tl.dot(tl.trans(geometry), g_h.to(tl.bfloat16))
        tl.atomic_add(d_patches + index[:, None] * WIDTH + columns[None, :], g_h, mask=live[:, None], sem="relaxed")
    sums += tl.program_id(0) * SUMS
    square = columns[:, None] * WIDTH + columns[None, :]
    tl.store(sums + square, d_hidden)
    tl.store(sums + WIDTH * WIDTH + square, d_value)
    sums += 2 * WIDTH * WIDTH
    tl.store(sums + tl.arange(0, RECORD)[:, None] * WIDTH + columns[None, :], d_geometry)
    sums += RECORD * WIDTH
    tl.store(sums + columns[:, None] * ROWS * HEADS + readout[None, :], d_queries)
    sums += WIDTH * ROWS * HEADS
    tl.store(sums + columns, d_bias)
    tl.store(sums + WIDTH + columns, d_gamma)
    tl.store(sums + 2 * WIDTH + columns, d_beta)


_SHAPE = {"WIDTH": WIDTH, "HEADS": HEADS, "HEAD_DIM": HEAD_DIM, "NEAREST": NEAREST, "RECORD": RECORD, "POINTS": POINTS}
_SUMS = (WIDTH * WIDTH, WIDTH * WIDTH, RECORD * WIDTH, WIDTH * BACKWARD["ROWS"] * HEADS, WIDTH, WIDTH, WIDTH)


class PatchAttention(torch.autograd.Function):
    """The module docstring's y, without the value map's bias: (rows, POINTS, WIDTH) bf16.

    ``patches`` (groups, PATCHES, WIDTH) bf16; ``patch`` and ``record`` of patch_records; ``w_geometry`` (RECORD, WIDTH): W_g^T, b
    and a row nothing reads; ``w_hidden``, ``b_hidden``: W_2, b_2; ``gamma``, ``beta``, ``eps`` of the normalization; ``queries``
    (POINTS, WIDTH, HEADS): F; ``w_value`` (WIDTH, WIDTH): the heads' W_v, one below the other."""

    @staticmethod
    def forward(ctx, patches, patch, record, w_geometry, w_hidden, b_hidden, gamma, beta, eps, queries, w_value):
        rows = patch.shape[1]
        out = torch.empty(rows, POINTS, WIDTH, dtype=torch.bfloat16, device=patches.device)
        half = [weight.to(torch.bfloat16).contiguous() for weight in (w_geometry, w_hidden, queries, w_value)]
        ctx.eps = eps
        ctx.save_for_backward(patches, patch, record, half[0], half[1], b_hidden, gamma, beta, half[2], half[3])
        if rows:
            _forward_kernel[(POINTS * -(-rows // FORWARD_ROWS),)](
                patches, patch, record, half[0], half[1], b_hidden, gamma, beta, half[2], half[3], out, rows, FORWARD_ROWS, eps,
                **_SHAPE, **FORWARD)
        return out

    @staticmethod
    def backward(ctx, gradient):
        patches, patch, record, w_geometry, w_hidden, b_hidden, gamma, beta, queries, w_value = ctx.saved_tensors
        rows, block = patch.shape[1], BACKWARD["ROWS"]
        segment = max(1, -(-rows // (BACKWARD_PARTS * block))) * block
        programs = POINTS * -(-rows // segment)
        d_patches = torch.zeros(patches.shape, device=patches.device)
        sums = torch.empty(programs, sum(_SUMS), device=patches.device)
        if rows:
            _backward_kernel[(programs,)](
                patches, patch, record, w_geometry, w_hidden, b_hidden, gamma, beta, queries, w_value, gradient.contiguous(),
                d_patches, sums, rows, segment, ctx.eps, **_SHAPE, SUMS=sum(_SUMS), **BACKWARD)
        d_hidden, d_value, d_geometry, _, d_bias, d_gamma, d_beta = sums.sum(0).split(_SUMS)
        d_queries = sums.split(_SUMS, dim=1)[3].reshape(-1, POINTS, WIDTH, block, HEADS).sum((0, 3))
        return (d_patches.to(patches), None, None, d_geometry.view(RECORD, WIDTH), d_hidden.view(WIDTH, WIDTH), d_bias, d_gamma,
                d_beta, None, d_queries, d_value.view(WIDTH, WIDTH))


@functools.cache
def _records_launch(device: torch.device) -> KernelLaunch:
    return KernelLaunch(_patch_records, device)


def patch_records(snapshot: torch.Tensor, target: torch.Tensor, group: torch.Tensor, anchor: int, anchor_palm, points: torch.Tensor,
                  normals: torch.Tensor, scales: torch.Tensor, centres: torch.Tensor, object_row: torch.Tensor,
                  size: torch.Tensor, rotations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One launch over (point, row) (_patch_records): the nearest patches (POINTS, rows, NEAREST) int32, their geometry
    (POINTS, rows, NEAREST, RECORD) bf16 - the way to the patch's centre and its length [0.05 m], the normal there, the standardized
    size of the object, the first two columns of palm <- the encoder's axes, 1, 0 - and the points' places (rows, POINTS, 3)
    [0.1 m]; no gradient. ``group`` (rows,) int32: the row of ``target`` of every row of ``snapshot``."""
    rows, device = len(snapshot), snapshot.device
    patch = torch.empty(POINTS, rows, NEAREST, dtype=torch.int32, device=device)
    record = torch.empty(POINTS, rows, NEAREST, RECORD, dtype=torch.bfloat16, device=device)
    position = torch.empty(rows, POINTS, 3, device=device)
    _records_launch(device)((POINTS, rows), (
        snapshot, snapshot.view(torch.int32), target, target.view(torch.int32), group, anchor, wp.vec3(*anchor_palm), points,
        normals, scales, centres, object_row, size, rotations, patch, record, position))
    return patch, record, position


__all__ = ["GEOMETRY", "HEADS", "HEAD_DIM", "KEYPOINTS", "NEAREST", "PATCHES", "POINTS", "PatchAttention", "PatchMap", "RECORD",
           "WIDTH", "patch_records"]

"""The attention of a hand's keypoints over their 24 nearest points of the object's cloud, forward and backward, for the surface
tokens (surface_tokens.py): the function of hand_object_attention_kernels.FusedTokenAttention with the parameters of a
HandObjectAttention, computed by Triton programs.

A neighbour t of a keypoint has 8 numbers x_t in the palm frame and a level l (point_tokens.py):

    a_t = ELU(W_1 x_t + c_l)
    e_t = LayerNorm(W_2 a_t + b_2)
    s_th = e_t . F_h                 F_h the keypoint's query of head h folded with the keys: W_k^T q / sqrt(16)
    y_h = W_v,h sum_t softmax_t(s_th) e_t

A program holds the neighbours of a few rows at one keypoint in registers, a level at a time, from their numbers to the read-outs;
the backward pass computes them again and adds up the weights' gradients in registers. Nothing per neighbour is written to the
memory, and from it a program reads only the row's snapshot and the resident cloud. W_1 is applied in fp32; the other matrix
products run in bf16 on the tensor cores and add up in fp32, everything else is fp32.

The table with the keypoints and the ids of their points has a row per snapshot, or per trajectory with ``index`` naming each
snapshot's: the target hand's is constant over an episode, and only the palm <- object rotation is the snapshot's own.

A row's output depends on no other row and not on their number.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from ....shape.distance_code import DISTANCE_CAP_M, DISTANCE_KNEE_M
from ....shape.point_tokens import CLOUD_POINTS, LEVELS, RELATIVE_GAIN, SNAPSHOT_WIDTH

KEYPOINTS, NEAREST = 18, 8
FEATURES, INPUTS = 8, 16                # the numbers of a neighbour, and with zeros the least that a Triton product takes
HIDDEN, WIDTH, HEADS, HEAD_DIM = 32, 64, 4, 16
# Rows of a program's block, its threads' warps, the stages of its loop (among the fastest of 2 to 16 rows, 2 to 16 warps, 1 and 2
# stages on an RTX 5090).
FORWARD, BACKWARD = {"ROWS": 8, "num_warps": 4, "num_stages": 1}, {"ROWS": 4, "num_warps": 4, "num_stages": 1}
FORWARD_ROWS = 64                       # the rows of a program
BACKWARD_PARTS = 16                     # the programs of a keypoint: each adds up weight gradients of its own


@triton.jit
def _rotate(qx, qy, qz, qw, x, y, z):
    along = 2.0 * (qx * x + qy * y + qz * z)
    own, turn = 2.0 * qw * qw - 1.0, 2.0 * qw
    return (x * own + (qy * z - qz * y) * turn + qx * along, y * own + (qz * x - qx * z) * turn + qy * along,
            z * own + (qx * y - qy * x) * turn + qz * along)


@triton.jit
def _numbers(snapshot, snapshot_int, table, table_int, stride, index, points, normals, scales, keypoint, level, row, near, live,
             gain, cap, knee, SNAPSHOT: tl.constexpr, CLOUD: tl.constexpr, NEAREST: tl.constexpr, INPUTS: tl.constexpr):
    """(BLOCK, INPUTS) the numbers of the neighbours ``near`` of ``level`` in the rows ``row`` (point_tokens.token_geometry), then
    zeros."""
    own = tl.load(index + row, mask=live, other=0) * stride
    slot = tl.load(snapshot_int + row * SNAPSHOT + 274, mask=live, other=0) & 0x7FFFFF
    packed = tl.load(table_int + own + (keypoint * 24 + level * NEAREST + near) // 2, mask=live, other=0)
    point = (slot * CLOUD + ((packed >> (11 * (near % 2))) & 0x7FF)) * 3
    scale = tl.load(scales + slot)
    dx = tl.load(points + point) * scale - tl.load(table + own + 216 + 3 * keypoint, mask=live, other=0.0)
    dy = tl.load(points + point + 1) * scale - tl.load(table + own + 217 + 3 * keypoint, mask=live, other=0.0)
    dz = tl.load(points + point + 2) * scale - tl.load(table + own + 218 + 3 * keypoint, mask=live, other=0.0)
    turn = snapshot + row * SNAPSHOT + 270
    qx, qy = tl.load(turn, mask=live, other=0.0), tl.load(turn + 1, mask=live, other=0.0)
    qz, qw = tl.load(turn + 2, mask=live, other=0.0), tl.load(turn + 3, mask=live, other=0.0)
    rx, ry, rz = _rotate(qx, qy, qz, qw, dx, dy, dz)
    nx, ny, nz = _rotate(qx, qy, qz, qw, tl.load(normals + point), tl.load(normals + point + 1), tl.load(normals + point + 2))
    plane = -(rx * nx + ry * ny + rz * nz)
    capped = tl.minimum(tl.abs(plane), cap)
    code = (1.0 + knee / cap) * capped / (capped + knee)
    code = tl.where(plane < 0.0, -code, code)
    column = tl.arange(0, INPUTS)[None, :]
    numbers = tl.where(column == 0, (rx * gain)[:, None], (ry * gain)[:, None])
    numbers = tl.where(column == 2, (rz * gain)[:, None], numbers)
    numbers = tl.where(column == 3, nx[:, None], numbers)
    numbers = tl.where(column == 4, ny[:, None], numbers)
    numbers = tl.where(column == 5, nz[:, None], numbers)
    numbers = tl.where(column == 6, (tl.sqrt(dx * dx + dy * dy + dz * dz) * gain)[:, None], numbers)
    numbers = tl.where(column == 7, code[:, None], numbers)
    return tl.where(column > 7, 0.0, numbers)


@triton.jit
def _embed(numbers, w_first, bias, w_hidden, b_hidden, eps, WIDTH: tl.constexpr):
    """A level's hidden activations, their normalized embeddings before the gain and the bias, and the normalization's factors."""
    h = tl.dot(numbers, w_first) + bias[None, :]
    a = tl.where(h > 0.0, h, tl.exp(h) - 1.0)
    raw = tl.dot(a.to(tl.bfloat16), tl.trans(w_hidden)) + b_hidden[None, :]
    raw = raw - (tl.sum(raw, axis=1) / WIDTH)[:, None]
    factor = 1.0 / tl.sqrt(tl.sum(raw * raw, axis=1) / WIDTH + eps)
    return a, raw * factor[:, None], factor


@triton.jit
def _softmax(s0, s1, s2, own):
    """Every read-out's weights over the 24 neighbours of its own row, by level."""
    top = tl.maximum(tl.maximum(tl.max(tl.where(own, s0, -1.0e30), axis=0), tl.max(tl.where(own, s1, -1.0e30), axis=0)),
                     tl.max(tl.where(own, s2, -1.0e30), axis=0))[None, :]
    w0, w1 = tl.where(own, tl.exp(s0 - top), 0.0), tl.where(own, tl.exp(s1 - top), 0.0)
    w2 = tl.where(own, tl.exp(s2 - top), 0.0)
    part = 1.0 / (tl.sum(w0, axis=0) + tl.sum(w1, axis=0) + tl.sum(w2, axis=0))[None, :]
    return w0 * part, w1 * part, w2 * part


@triton.jit
def _forward_kernel(snapshot, snapshot_int, table, table_int, stride, index, points, normals, scales, w_first_ptr, w_hidden_ptr,
                    b_hidden_ptr, gamma_ptr, beta_ptr, queries_ptr, w_value_ptr, out, rows, segment, eps, gain, cap, knee,
                    SNAPSHOT: tl.constexpr, CLOUD: tl.constexpr, KEYPOINTS: tl.constexpr, NEAREST: tl.constexpr,
                    FEATURES: tl.constexpr, INPUTS: tl.constexpr, HIDDEN: tl.constexpr, WIDTH: tl.constexpr, HEADS: tl.constexpr,
                    HEAD_DIM: tl.constexpr, ROWS: tl.constexpr):
    keypoint = tl.program_id(0) % KEYPOINTS
    start = tl.program_id(0) // KEYPOINTS * segment
    columns, hidden, readout = tl.arange(0, WIDTH), tl.arange(0, HIDDEN), tl.arange(0, ROWS * HEADS)
    token, inputs = tl.arange(0, ROWS * NEAREST), tl.arange(0, INPUTS)
    b_hidden, gamma, beta = tl.load(b_hidden_ptr + columns), tl.load(gamma_ptr + columns), tl.load(beta_ptr + columns)
    own = (token // NEAREST)[:, None] == (readout // HEADS)[None, :]
    mine = (columns // HEAD_DIM)[None, :] == (readout % HEADS)[:, None]
    for first in range(start, min(start + segment, rows), ROWS):
        w_first = tl.load(w_first_ptr + inputs[:, None] * HIDDEN + hidden[None, :], mask=inputs[:, None] < FEATURES, other=0.0)
        w_hidden = tl.load(w_hidden_ptr + columns[:, None] * HIDDEN + hidden[None, :])
        queries = tl.load(queries_ptr + (keypoint * WIDTH + columns[:, None]) * HEADS + (readout % HEADS)[None, :])
        row, near = first + token // NEAREST, token % NEAREST
        live = row < rows
        n0 = _numbers(snapshot, snapshot_int, table, table_int, stride, index, points, normals, scales, keypoint, 0, row, near,
                      live, gain, cap, knee, SNAPSHOT, CLOUD, NEAREST, INPUTS)
        _, x0, _ = _embed(n0, w_first, tl.load(w_first_ptr + 8 * HIDDEN + hidden), w_hidden, b_hidden, eps, WIDTH)
        n1 = _numbers(snapshot, snapshot_int, table, table_int, stride, index, points, normals, scales, keypoint, 1, row, near,
                      live, gain, cap, knee, SNAPSHOT, CLOUD, NEAREST, INPUTS)
        _, x1, _ = _embed(n1, w_first, tl.load(w_first_ptr + 9 * HIDDEN + hidden), w_hidden, b_hidden, eps, WIDTH)
        n2 = _numbers(snapshot, snapshot_int, table, table_int, stride, index, points, normals, scales, keypoint, 2, row, near,
                      live, gain, cap, knee, SNAPSHOT, CLOUD, NEAREST, INPUTS)
        _, x2, _ = _embed(n2, w_first, tl.load(w_first_ptr + 10 * HIDDEN + hidden), w_hidden, b_hidden, eps, WIDTH)
        e0 = (x0 * gamma[None, :] + beta[None, :]).to(tl.bfloat16)
        e1 = (x1 * gamma[None, :] + beta[None, :]).to(tl.bfloat16)
        e2 = (x2 * gamma[None, :] + beta[None, :]).to(tl.bfloat16)
        w0, w1, w2 = _softmax(tl.dot(e0, queries), tl.dot(e1, queries), tl.dot(e2, queries), own)
        pooled = tl.dot(tl.trans(w0.to(tl.bfloat16)), e0)
        pooled += tl.dot(tl.trans(w1.to(tl.bfloat16)), e1)
        pooled += tl.dot(tl.trans(w2.to(tl.bfloat16)), e2)
        w_value = tl.load(w_value_ptr + columns[:, None] * WIDTH + columns[None, :])
        value = tl.dot(pooled.to(tl.bfloat16), tl.trans(w_value))
        at = first + readout // HEADS
        tl.store(out + (at[:, None] * KEYPOINTS + keypoint) * WIDTH + columns[None, :], value.to(tl.bfloat16),
                 mask=mine & (at < rows)[:, None])


@triton.jit
def _level_backward(numbers, a, x, factor, weights, score, g_pooled, queries, w_hidden, gamma, beta, live, WIDTH: tl.constexpr):
    """From a read-out's gradients to a level's: of the queries, the gain and the bias, b_2, W_2, W_1 and the level's c, the last
    two through the ELU."""
    e = (x * gamma[None, :] + beta[None, :]).to(tl.bfloat16)
    half = score.to(tl.bfloat16)
    d_queries = tl.dot(tl.trans(e), half)
    g = tl.dot(weights.to(tl.bfloat16), g_pooled) + tl.dot(half, tl.trans(queries))
    d_gamma, d_beta = tl.sum(g * x, axis=0), tl.sum(g, axis=0)
    g = g * gamma[None, :]
    mean, share = tl.sum(g, axis=1) / WIDTH, tl.sum(g * x, axis=1) / WIDTH
    g = tl.where(live[:, None], (g - mean[:, None] - x * share[:, None]) * factor[:, None], 0.0)
    d_bias = tl.sum(g, axis=0)
    half = g.to(tl.bfloat16)
    d_hidden = tl.dot(tl.trans(half), a.to(tl.bfloat16))
    g_h = tl.dot(half, w_hidden) * tl.where(a > 0.0, 1.0, a + 1.0)
    return d_queries, d_gamma, d_beta, d_bias, d_hidden, tl.dot(tl.trans(numbers), g_h), tl.sum(g_h, axis=0)


@triton.jit
def _backward_kernel(snapshot, snapshot_int, table, table_int, stride, index, points, normals, scales, w_first_ptr, w_hidden_ptr,
                     b_hidden_ptr, gamma_ptr, beta_ptr, queries_ptr, w_value_ptr, gradient, sums, rows, segment, eps, gain, cap,
                     knee, SNAPSHOT: tl.constexpr, CLOUD: tl.constexpr, KEYPOINTS: tl.constexpr, NEAREST: tl.constexpr,
                     FEATURES: tl.constexpr, INPUTS: tl.constexpr, HIDDEN: tl.constexpr, WIDTH: tl.constexpr, HEADS: tl.constexpr,
                     HEAD_DIM: tl.constexpr, ROWS: tl.constexpr, SUMS: tl.constexpr):
    """The weights' gradients over a program's rows, to its row of ``sums``: W_v (WIDTH, WIDTH), W_2 (WIDTH, HIDDEN), the queries
    (WIDTH, ROWS x HEADS), W_1^T (FEATURES, HIDDEN), the levels' c (3, HIDDEN), b_2, the gain and the bias."""
    keypoint = tl.program_id(0) % KEYPOINTS
    start = tl.program_id(0) // KEYPOINTS * segment
    columns, hidden, readout = tl.arange(0, WIDTH), tl.arange(0, HIDDEN), tl.arange(0, ROWS * HEADS)
    token, inputs = tl.arange(0, ROWS * NEAREST), tl.arange(0, INPUTS)
    b_hidden, gamma, beta = tl.load(b_hidden_ptr + columns), tl.load(gamma_ptr + columns), tl.load(beta_ptr + columns)
    own = (token // NEAREST)[:, None] == (readout // HEADS)[None, :]
    mine = (columns // HEAD_DIM)[None, :] == (readout % HEADS)[:, None]
    d_value, d_hidden = tl.zeros([WIDTH, WIDTH], dtype=tl.float32), tl.zeros([WIDTH, HIDDEN], dtype=tl.float32)
    d_queries = tl.zeros([WIDTH, ROWS * HEADS], dtype=tl.float32)
    d_first = tl.zeros([INPUTS, HIDDEN], dtype=tl.float32)
    d_c0, d_c1 = tl.zeros([HIDDEN], dtype=tl.float32), tl.zeros([HIDDEN], dtype=tl.float32)
    d_c2 = tl.zeros([HIDDEN], dtype=tl.float32)
    d_bias, d_gamma = tl.zeros([WIDTH], dtype=tl.float32), tl.zeros([WIDTH], dtype=tl.float32)
    d_beta = tl.zeros([WIDTH], dtype=tl.float32)
    for first in range(start, min(start + segment, rows), ROWS):
        w_first = tl.load(w_first_ptr + inputs[:, None] * HIDDEN + hidden[None, :], mask=inputs[:, None] < FEATURES, other=0.0)
        w_hidden = tl.load(w_hidden_ptr + columns[:, None] * HIDDEN + hidden[None, :])
        queries = tl.load(queries_ptr + (keypoint * WIDTH + columns[:, None]) * HEADS + (readout % HEADS)[None, :])
        row, near = first + token // NEAREST, token % NEAREST
        live = row < rows
        n0 = _numbers(snapshot, snapshot_int, table, table_int, stride, index, points, normals, scales, keypoint, 0, row, near,
                      live, gain, cap, knee, SNAPSHOT, CLOUD, NEAREST, INPUTS)
        a0, x0, f0 = _embed(n0, w_first, tl.load(w_first_ptr + 8 * HIDDEN + hidden), w_hidden, b_hidden, eps, WIDTH)
        n1 = _numbers(snapshot, snapshot_int, table, table_int, stride, index, points, normals, scales, keypoint, 1, row, near,
                      live, gain, cap, knee, SNAPSHOT, CLOUD, NEAREST, INPUTS)
        a1, x1, f1 = _embed(n1, w_first, tl.load(w_first_ptr + 9 * HIDDEN + hidden), w_hidden, b_hidden, eps, WIDTH)
        n2 = _numbers(snapshot, snapshot_int, table, table_int, stride, index, points, normals, scales, keypoint, 2, row, near,
                      live, gain, cap, knee, SNAPSHOT, CLOUD, NEAREST, INPUTS)
        a2, x2, f2 = _embed(n2, w_first, tl.load(w_first_ptr + 10 * HIDDEN + hidden), w_hidden, b_hidden, eps, WIDTH)
        e0 = (x0 * gamma[None, :] + beta[None, :]).to(tl.bfloat16)
        e1 = (x1 * gamma[None, :] + beta[None, :]).to(tl.bfloat16)
        e2 = (x2 * gamma[None, :] + beta[None, :]).to(tl.bfloat16)
        w0, w1, w2 = _softmax(tl.dot(e0, queries), tl.dot(e1, queries), tl.dot(e2, queries), own)
        pooled = tl.dot(tl.trans(w0.to(tl.bfloat16)), e0)
        pooled += tl.dot(tl.trans(w1.to(tl.bfloat16)), e1)
        pooled += tl.dot(tl.trans(w2.to(tl.bfloat16)), e2)
        at = first + readout // HEADS
        g_value = tl.load(gradient + (at[:, None] * KEYPOINTS + keypoint) * WIDTH + columns[None, :],
                          mask=mine & (at < rows)[:, None], other=0.0)
        w_value = tl.load(w_value_ptr + columns[:, None] * WIDTH + columns[None, :])
        d_value += tl.dot(tl.trans(g_value), pooled.to(tl.bfloat16))
        g_pooled = tl.dot(g_value, w_value).to(tl.bfloat16)
        # through the softmax over the three levels
        s0, s1 = w0 * tl.dot(e0, tl.trans(g_pooled)), w1 * tl.dot(e1, tl.trans(g_pooled))
        s2 = w2 * tl.dot(e2, tl.trans(g_pooled))
        along = (tl.sum(s0, axis=0) + tl.sum(s1, axis=0) + tl.sum(s2, axis=0))[None, :]
        q, g, b, h, w, f, c = _level_backward(n0, a0, x0, f0, w0, s0 - w0 * along, g_pooled, queries, w_hidden, gamma,
                                              beta, live, WIDTH)
        d_queries += q
        d_gamma += g
        d_beta += b
        d_bias += h
        d_hidden += w
        d_first += f
        d_c0 += c
        q, g, b, h, w, f, c = _level_backward(n1, a1, x1, f1, w1, s1 - w1 * along, g_pooled, queries, w_hidden, gamma,
                                              beta, live, WIDTH)
        d_queries += q
        d_gamma += g
        d_beta += b
        d_bias += h
        d_hidden += w
        d_first += f
        d_c1 += c
        q, g, b, h, w, f, c = _level_backward(n2, a2, x2, f2, w2, s2 - w2 * along, g_pooled, queries, w_hidden, gamma,
                                              beta, live, WIDTH)
        d_queries += q
        d_gamma += g
        d_beta += b
        d_bias += h
        d_hidden += w
        d_first += f
        d_c2 += c
    sums += tl.program_id(0) * SUMS
    tl.store(sums + columns[:, None] * WIDTH + columns[None, :], d_value)
    sums += WIDTH * WIDTH
    tl.store(sums + columns[:, None] * HIDDEN + hidden[None, :], d_hidden)
    sums += WIDTH * HIDDEN
    tl.store(sums + columns[:, None] * ROWS * HEADS + readout[None, :], d_queries)
    sums += WIDTH * ROWS * HEADS
    tl.store(sums + inputs[:, None] * HIDDEN + hidden[None, :], d_first, mask=inputs[:, None] < FEATURES)
    sums += FEATURES * HIDDEN
    tl.store(sums + hidden, d_c0)
    tl.store(sums + HIDDEN + hidden, d_c1)
    tl.store(sums + 2 * HIDDEN + hidden, d_c2)
    sums += 3 * HIDDEN
    tl.store(sums + columns, d_bias)
    tl.store(sums + WIDTH + columns, d_gamma)
    tl.store(sums + 2 * WIDTH + columns, d_beta)


_SHAPE = {"SNAPSHOT": SNAPSHOT_WIDTH, "CLOUD": CLOUD_POINTS, "KEYPOINTS": KEYPOINTS, "NEAREST": NEAREST, "FEATURES": FEATURES,
          "INPUTS": INPUTS, "HIDDEN": HIDDEN, "WIDTH": WIDTH, "HEADS": HEADS, "HEAD_DIM": HEAD_DIM}


class PointAttention(torch.autograd.Function):
    """The module docstring's y, without the value map's bias: (rows, KEYPOINTS, WIDTH) bf16.

    ``snapshot`` (rows, 275): each row's object and palm <- object rotation; ``table`` (groups, .): the ids and the keypoints, in the
    snapshot's first 270 columns; ``index`` (rows,) int32: each row's group; the cloud's ``points``, ``normals`` and ``scales``;
    ``w_first`` (FEATURES + 3, HIDDEN): W_1^T and the levels' c; ``w_hidden``, ``b_hidden``: W_2, b_2; ``gamma``, ``beta``, ``eps`` of
    the normalization; ``queries`` (KEYPOINTS, WIDTH, HEADS): F; ``offset`` (KEYPOINTS, HEADS): the queries on the keys' bias, which
    cancels in the softmax: its gradient is zero; ``w_value`` (WIDTH, WIDTH): the heads' W_v, one below the other."""

    @staticmethod
    def forward(ctx, snapshot, table, index, points, normals, scales, w_first, w_hidden, b_hidden, gamma, beta, eps, queries,
                offset, w_value):
        rows = len(snapshot)
        out = torch.empty(rows, KEYPOINTS, WIDTH, dtype=torch.bfloat16, device=snapshot.device)
        half = [weight.to(torch.bfloat16).contiguous() for weight in (w_hidden, queries, w_value)]
        ctx.eps = eps
        ctx.save_for_backward(snapshot, table, index, points, normals, scales, w_first, half[0], b_hidden, gamma, beta, *half[1:])
        if rows:
            _forward_kernel[(KEYPOINTS * -(-rows // FORWARD_ROWS),)](
                snapshot, snapshot.view(torch.int32), table, table.view(torch.int32), table.shape[1], index, points, normals, scales,
                w_first, half[0], b_hidden, gamma, beta, *half[1:], out, rows, FORWARD_ROWS, eps, RELATIVE_GAIN, DISTANCE_CAP_M,
                DISTANCE_KNEE_M, **_SHAPE, **FORWARD)
        return out

    @staticmethod
    def backward(ctx, gradient):
        snapshot, table, index, points, normals, scales, *weights = ctx.saved_tensors
        rows, block = len(snapshot), BACKWARD["ROWS"]
        segment = max(1, -(-rows // (BACKWARD_PARTS * block))) * block
        programs = KEYPOINTS * -(-rows // segment)
        parts = (WIDTH * WIDTH, WIDTH * HIDDEN, WIDTH * block * HEADS, (FEATURES + LEVELS) * HIDDEN, WIDTH, WIDTH, WIDTH)
        sums = torch.empty(programs, sum(parts), device=snapshot.device)
        if rows:
            _backward_kernel[(programs,)](
                snapshot, snapshot.view(torch.int32), table, table.view(torch.int32), table.shape[1], index, points, normals, scales,
                *weights, gradient.contiguous(), sums, rows, segment, ctx.eps, RELATIVE_GAIN, DISTANCE_CAP_M, DISTANCE_KNEE_M,
                **_SHAPE, SUMS=sum(parts), **BACKWARD)
        d_value, d_hidden, _, d_first, d_bias, d_gamma, d_beta = sums.sum(0).split(parts)
        d_queries = sums.split(parts, dim=1)[2].reshape(-1, KEYPOINTS, WIDTH, block, HEADS).sum((0, 3))
        return (None,) * 6 + (d_first.view(FEATURES + LEVELS, HIDDEN), d_hidden.view(WIDTH, HIDDEN), d_bias, d_gamma, d_beta, None,
                              d_queries, d_queries.new_zeros(KEYPOINTS, HEADS), d_value.view(WIDTH, WIDTH))


__all__ = ["PointAttention"]

"""The last steps of the surface tokens (surface_tokens.py) for one hand's points, forward and backward, in Triton: from the read-outs
of the two attentions to the token.

    r = LayerNorm(P_r v_r + b_r)     v_r the read-out of the raw points (64), v_d of the encoder's patches (128)
    d = LayerNorm(P_d v_d + b_d)
    token = LayerNorm(W_r r + W_d d + W_q q + c_p)       q the point's place (3), c_p the bias and the point's embedding

As torch operations these are some thirty passes over the memory; here a program reads the read-outs of a block of rows at one point
and writes their tokens. The backward pass computes the block again. The gradients of the small weights are added up in registers;
those of W_r and W_d, too large for them, are one product of the inputs and the gradients that the program leaves behind. Matrix
products run in bf16 and add up in fp32, everything else is fp32. A row's token depends on no other row and not on their number.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

KEYPOINTS, RAW, READ, WIDTH = 18, 64, 128, 256
BLOCK = 32                              # the rows of one pass of a program; it and the warps the fastest of 16 to 64 and 4 to 16
FORWARD, BACKWARD = {"num_warps": 8, "num_stages": 1}, {"num_warps": 8, "num_stages": 1}
FORWARD_ROWS = 128                      # the rows of a program
BACKWARD_PARTS = 8                      # the programs of a point: each adds up weight gradients of its own


@triton.jit
def _normalized(value, eps, SIZE: tl.constexpr):
    value = value - (tl.sum(value, axis=1) / SIZE)[:, None]
    factor = 1.0 / tl.sqrt(tl.sum(value * value, axis=1) / SIZE + eps)
    return value * factor[:, None], factor


@triton.jit
def _normalized_backward(g, x, factor, gamma, SIZE: tl.constexpr):
    """From the gradient behind the gain and the bias: those of both, and the one before the normalization."""
    d_gamma, d_beta = tl.sum(g * x, axis=0), tl.sum(g, axis=0)
    g = g * gamma[None, :]
    mean, share = tl.sum(g, axis=1) / SIZE, tl.sum(g * x, axis=1) / SIZE
    return d_gamma, d_beta, (g - mean[:, None] - x * share[:, None]) * factor[:, None]


@triton.jit
def _matrix(pointer, rows, columns, stride):
    return tl.load(pointer + rows[:, None] * stride + columns[None, :])


@triton.jit
def _before_weight(g, weight, columns, SIZE: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    """g (BLOCK, WIDTH) times ``weight`` (WIDTH, SIZE). At width 512 in two halves: the weight of the 128 read-outs alone takes
    128 KB, more than the shared memory a program can have."""
    if WIDTH == 512:
        first, second = tl.split(tl.permute(tl.reshape(g, (BLOCK, 2, 256)), (0, 2, 1)))
        half = tl.arange(0, 256)
        product = tl.dot(first, _matrix(weight, half, columns, SIZE)) + tl.dot(second, _matrix(weight, half + 256, columns, SIZE))
    else:
        product = tl.dot(g, _matrix(weight, tl.arange(0, WIDTH), columns, SIZE))
    return product


@triton.jit
def _forward_kernel(raw, read, place, p_raw, b_raw, n_raw, p_read, b_read, n_read, w_raw, w_read, w_place, shift, n_token, out,
                    offset, rows, segment, eps, KEYPOINTS: tl.constexpr, RAW: tl.constexpr, READ: tl.constexpr, WIDTH: tl.constexpr,
                    BLOCK: tl.constexpr):
    point = tl.program_id(0) % KEYPOINTS
    start = tl.program_id(0) // KEYPOINTS * segment
    c_raw, c_read, columns = tl.arange(0, RAW), tl.arange(0, READ), tl.arange(0, WIDTH)
    b1, g1, s1 = tl.load(b_raw + c_raw), tl.load(n_raw + c_raw), tl.load(n_raw + RAW + c_raw)
    b2, g2, s2 = tl.load(b_read + c_read), tl.load(n_read + c_read), tl.load(n_read + READ + c_read)
    q0, q1, q2 = tl.load(w_place + columns), tl.load(w_place + WIDTH + columns), tl.load(w_place + 2 * WIDTH + columns)
    c, g3, s3 = tl.load(shift + point * WIDTH + columns), tl.load(n_token + columns), tl.load(n_token + WIDTH + columns)
    for first in range(start, min(start + segment, rows), BLOCK):
        row = first + tl.arange(0, BLOCK)
        live = row < rows
        at = row * 2 * KEYPOINTS + offset + point
        v = tl.load(raw + (row * KEYPOINTS + point)[:, None] * RAW + c_raw[None, :], mask=live[:, None], other=0.0)
        r, _ = _normalized(tl.dot(v, tl.trans(_matrix(p_raw, c_raw, c_raw, RAW))) + b1[None, :], eps, RAW)
        v = tl.load(read + at[:, None] * READ + c_read[None, :], mask=live[:, None], other=0.0)
        d, _ = _normalized(tl.dot(v, tl.trans(_matrix(p_read, c_read, c_read, READ))) + b2[None, :], eps, READ)
        r, d = (r * g1[None, :] + s1[None, :]).to(tl.bfloat16), (d * g2[None, :] + s2[None, :]).to(tl.bfloat16)
        token = tl.dot(r, tl.trans(_matrix(w_raw, columns, c_raw, RAW)))
        token += tl.dot(d, tl.trans(_matrix(w_read, columns, c_read, READ)))
        x, y = tl.load(place + at * 3, mask=live, other=0.0), tl.load(place + at * 3 + 1, mask=live, other=0.0)
        z = tl.load(place + at * 3 + 2, mask=live, other=0.0)
        token = token + x[:, None] * q0[None, :] + y[:, None] * q1[None, :] + z[:, None] * q2[None, :] + c[None, :]
        token, _ = _normalized(token, eps, WIDTH)
        tl.store(out + at[:, None] * WIDTH + columns[None, :], token * g3[None, :] + s3[None, :], mask=live[:, None])


@triton.jit
def _backward_kernel(raw, read, place, p_raw, b_raw, n_raw, p_read, b_read, n_read, w_raw, w_read, w_place, shift, n_token,
                     gradient, inputs, before, g_raw, g_read, sums, offset, rows, segment, eps, KEYPOINTS: tl.constexpr,
                     RAW: tl.constexpr, READ: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr, SUMS: tl.constexpr):
    """The gradients of the read-outs to ``g_raw`` and ``g_read``; W_r's and W_d's inputs [r, d] and the gradients at their output to
    ``inputs`` and ``before``; to the program's row of ``sums`` those of P_d, P_r, W_q^T, c_p, the token's gain and bias, and for d
    and r each b, gain and bias."""
    point = tl.program_id(0) % KEYPOINTS
    start = tl.program_id(0) // KEYPOINTS * segment
    c_raw, c_read, columns = tl.arange(0, RAW), tl.arange(0, READ), tl.arange(0, WIDTH)
    b1, g1, s1 = tl.load(b_raw + c_raw), tl.load(n_raw + c_raw), tl.load(n_raw + RAW + c_raw)
    b2, g2, s2 = tl.load(b_read + c_read), tl.load(n_read + c_read), tl.load(n_read + READ + c_read)
    q0, q1, q2 = tl.load(w_place + columns), tl.load(w_place + WIDTH + columns), tl.load(w_place + 2 * WIDTH + columns)
    c, g3 = tl.load(shift + point * WIDTH + columns), tl.load(n_token + columns)
    d_read, d_raw = tl.zeros([READ, READ], dtype=tl.float32), tl.zeros([RAW, RAW], dtype=tl.float32)
    d_q0, d_q1 = tl.zeros([WIDTH], dtype=tl.float32), tl.zeros([WIDTH], dtype=tl.float32)
    d_q2, d_c = tl.zeros([WIDTH], dtype=tl.float32), tl.zeros([WIDTH], dtype=tl.float32)
    d_g3, d_s3 = tl.zeros([WIDTH], dtype=tl.float32), tl.zeros([WIDTH], dtype=tl.float32)
    d_b2, d_g2 = tl.zeros([READ], dtype=tl.float32), tl.zeros([READ], dtype=tl.float32)
    d_s2, d_b1 = tl.zeros([READ], dtype=tl.float32), tl.zeros([RAW], dtype=tl.float32)
    d_g1, d_s1 = tl.zeros([RAW], dtype=tl.float32), tl.zeros([RAW], dtype=tl.float32)
    for first in range(start, min(start + segment, rows), BLOCK):
        row = first + tl.arange(0, BLOCK)
        live = row < rows
        at = row * 2 * KEYPOINTS + offset + point
        own = row * KEYPOINTS + point
        v1 = tl.load(raw + own[:, None] * RAW + c_raw[None, :], mask=live[:, None], other=0.0)
        r, f1 = _normalized(tl.dot(v1, tl.trans(_matrix(p_raw, c_raw, c_raw, RAW))) + b1[None, :], eps, RAW)
        v2 = tl.load(read + at[:, None] * READ + c_read[None, :], mask=live[:, None], other=0.0)
        d, f2 = _normalized(tl.dot(v2, tl.trans(_matrix(p_read, c_read, c_read, READ))) + b2[None, :], eps, READ)
        r_half, d_half = (r * g1[None, :] + s1[None, :]).to(tl.bfloat16), (d * g2[None, :] + s2[None, :]).to(tl.bfloat16)
        tl.store(inputs + own[:, None] * (RAW + READ) + c_raw[None, :], r_half, mask=live[:, None])
        tl.store(inputs + own[:, None] * (RAW + READ) + RAW + c_read[None, :], d_half, mask=live[:, None])
        token = tl.dot(r_half, tl.trans(_matrix(w_raw, columns, c_raw, RAW)))
        token += tl.dot(d_half, tl.trans(_matrix(w_read, columns, c_read, READ)))
        x, y = tl.load(place + at * 3, mask=live, other=0.0), tl.load(place + at * 3 + 1, mask=live, other=0.0)
        z = tl.load(place + at * 3 + 2, mask=live, other=0.0)
        token = token + x[:, None] * q0[None, :] + y[:, None] * q1[None, :] + z[:, None] * q2[None, :] + c[None, :]
        token, f3 = _normalized(token, eps, WIDTH)
        g = tl.load(gradient + at[:, None] * WIDTH + columns[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        d_gamma, d_beta, g = _normalized_backward(g, token, f3, g3, WIDTH)
        d_g3 += d_gamma
        d_s3 += d_beta
        d_c += tl.sum(g, axis=0)
        d_q0 += tl.sum(g * x[:, None], axis=0)
        d_q1 += tl.sum(g * y[:, None], axis=0)
        d_q2 += tl.sum(g * z[:, None], axis=0)
        half = g.to(tl.bfloat16)
        tl.store(before + own[:, None] * WIDTH + columns[None, :], half, mask=live[:, None])
        d_gamma, d_beta, g = _normalized_backward(_before_weight(half, w_raw, c_raw, RAW, WIDTH, BLOCK), r, f1, g1, RAW)
        d_g1 += d_gamma
        d_s1 += d_beta
        d_b1 += tl.sum(g, axis=0)
        g_half = g.to(tl.bfloat16)
        d_raw += tl.dot(tl.trans(g_half), v1)
        tl.store(g_raw + own[:, None] * RAW + c_raw[None, :], tl.dot(g_half, _matrix(p_raw, c_raw, c_raw, RAW)).to(tl.bfloat16),
                 mask=live[:, None])
        d_gamma, d_beta, g = _normalized_backward(_before_weight(half, w_read, c_read, READ, WIDTH, BLOCK), d, f2, g2, READ)
        d_g2 += d_gamma
        d_s2 += d_beta
        d_b2 += tl.sum(g, axis=0)
        g_half = g.to(tl.bfloat16)
        d_read += tl.dot(tl.trans(g_half), v2)
        tl.store(g_read + at[:, None] * READ + c_read[None, :],
                 tl.dot(g_half, _matrix(p_read, c_read, c_read, READ)).to(tl.bfloat16), mask=live[:, None])
    sums += tl.program_id(0) * SUMS
    tl.store(sums + c_read[:, None] * READ + c_read[None, :], d_read)
    sums += READ * READ
    tl.store(sums + c_raw[:, None] * RAW + c_raw[None, :], d_raw)
    sums += RAW * RAW
    tl.store(sums + columns, d_q0)
    tl.store(sums + WIDTH + columns, d_q1)
    tl.store(sums + 2 * WIDTH + columns, d_q2)
    tl.store(sums + 3 * WIDTH + columns, d_c)
    tl.store(sums + 4 * WIDTH + columns, d_g3)
    tl.store(sums + 5 * WIDTH + columns, d_s3)
    sums += 6 * WIDTH
    tl.store(sums + c_read, d_b2)
    tl.store(sums + READ + c_read, d_g2)
    tl.store(sums + 2 * READ + c_read, d_s2)
    sums += 3 * READ
    tl.store(sums + c_raw, d_b1)
    tl.store(sums + RAW + c_raw, d_g1)
    tl.store(sums + 2 * RAW + c_raw, d_s1)


_SHAPE = {"KEYPOINTS": KEYPOINTS, "RAW": RAW, "READ": READ, "BLOCK": BLOCK}


class JoinTokens(torch.autograd.Function):
    """The module docstring's tokens of both hands' points, (rows, 2 KEYPOINTS, width).

    ``now``, ``target``: v_r (rows, KEYPOINTS, 64) and ``read`` (rows, 2 KEYPOINTS, 128): v_d, in bf16; ``place``
    (rows, 2 KEYPOINTS, 3): q. ``weights``: for each hand its P_r, b_r and [gain, bias] (2, 64); then P_d, b_d, [gain, bias]
    (2, 128), W = [W_r, W_d, W_q], c (2 KEYPOINTS, width) and the token's [gain, bias] (2, width)."""

    @staticmethod
    def forward(ctx, now, target, read, place, eps, *weights):
        width, rows, bf16 = weights[9].shape[0], len(read), torch.bfloat16
        out = torch.empty(rows, 2 * KEYPOINTS, width, device=read.device)
        p_now, b_now, n_now, p_target, b_target, n_target, p_read, b_read, n_read, joined, shift, n_token = weights
        shared = (p_read.to(bf16).contiguous(), b_read, n_read, joined[:, :RAW].to(bf16).contiguous(),
                  joined[:, RAW:-3].to(bf16).contiguous(), joined[:, -3:].t().contiguous())
        own = (p_now.to(bf16).contiguous(), b_now, n_now, p_target.to(bf16).contiguous(), b_target, n_target)
        ctx.eps = eps
        ctx.save_for_backward(now, target, read, place, *own, *shared, shift, n_token)
        for hand, raw in enumerate((now, target)):
            if rows:
                _forward_kernel[(KEYPOINTS * -(-rows // FORWARD_ROWS),)](
                    raw, read, place, *own[3 * hand:3 * hand + 3], *shared, shift[hand * KEYPOINTS:], n_token, out, hand * KEYPOINTS,
                    rows, FORWARD_ROWS, eps, **_SHAPE, WIDTH=width, **FORWARD)
        return out

    @staticmethod
    def backward(ctx, gradient):
        now, target, read, place, *saved = ctx.saved_tensors
        own, shared, shift, n_token = saved[:6], saved[6:12], saved[12], saved[13]
        rows, width, device = len(read), gradient.shape[2], read.device
        segment = max(1, -(-rows // (BACKWARD_PARTS * BLOCK))) * BLOCK
        programs = KEYPOINTS * -(-rows // segment)
        parts = (READ * READ, RAW * RAW, 3 * width, width, 2 * width, READ, 2 * READ, RAW, 2 * RAW)
        gradient, g_read = gradient.contiguous(), torch.empty_like(read)
        inputs = torch.empty(rows * KEYPOINTS, RAW + READ, dtype=torch.bfloat16, device=device)
        before = torch.empty(rows * KEYPOINTS, width, dtype=torch.bfloat16, device=device)
        sums = torch.empty(programs, sum(parts), device=device)
        hands = []
        for hand, raw in enumerate((now, target)):
            g_raw = torch.empty_like(raw)
            if rows:
                _backward_kernel[(programs,)](
                    raw, read, place, *own[3 * hand:3 * hand + 3], *shared, shift[hand * KEYPOINTS:], n_token, gradient, inputs, before,
                    g_raw, g_read, sums, hand * KEYPOINTS, rows, segment, ctx.eps, **_SHAPE, WIDTH=width, SUMS=sum(parts), **BACKWARD)
            d_shift = sums.split(parts, dim=1)[3].reshape(-1, KEYPOINTS, width).sum(0)
            hands.append((g_raw, d_shift, torch.mm(before.t(), inputs).float(), *sums.sum(0).split(parts)))
        (g_now, c_now, w_now, *a), (g_target, c_target, w_target, *b) = hands
        p_read, _, q, _, n_token, b_read, n_read, _, _ = (x + y for x, y in zip(a, b))
        d_own = [value for part in (a, b) for value in (part[1].view(RAW, RAW), part[7], part[8].view(2, RAW))]
        return (g_now, g_target, g_read, None, None, *d_own, p_read.view(READ, READ), b_read, n_read.view(2, READ),
                torch.cat((w_now + w_target, q.view(3, width).t()), dim=1), torch.cat((c_now, c_target)), n_token.view(2, width))


__all__ = ["JoinTokens"]

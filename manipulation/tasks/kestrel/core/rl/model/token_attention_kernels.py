"""The attention of an entity layer (entity_tokens.EntityLayer) in one Triton program, forward and backward.

Per row and head, with Q, K, V of every token from one product and K, V of every surface token from another, both in bf16,

    q_t = g_q LN(Q_t),  k_s = g_k LN(K_s)              LN over the head's numbers, without gain or bias
    y_t = sum_s softmax_s(q_t . k_s / sqrt(D)) V_s      s over the tokens, then over the surface tokens

As torch operations every step of this chain, and of its backward pass, writes its tensor to the memory and the next one reads it
again. Here a program loads a head's Q, K and V, keeps everything else in registers and writes y; the backward pass computes the
weights again and writes the gradients of Q, K, V and of the two gains. The matrix products run in bf16 on the tensor cores and add
up in fp32, everything else is fp32.

A row's output depends on no other row and not on their number.
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

# A program's rows and heads, one after the other; its threads' warps; the stages of its loop (among the fastest of 4 to 32 pairs and
# 2 to 8 warps on an RTX 5090).
FORWARD = {"num_warps": 2, "num_stages": 1}
BACKWARD = {"num_warps": 2, "num_stages": 1}
PAIRS = 4


@triton.jit
def _normalized(raw, EPS: tl.constexpr, WIDTH: tl.constexpr):
    raw = raw.to(tl.float32)
    centred = raw - (tl.sum(raw, axis=1) / WIDTH)[:, None]
    factor = 1.0 / tl.sqrt(tl.sum(centred * centred, axis=1) / WIDTH + EPS)
    return centred * factor[:, None], factor


@triton.jit
def _load(own, surface, pair, EPS: tl.constexpr, TOKENS: tl.constexpr, SURFACE: tl.constexpr, HEADS: tl.constexpr,
          WIDTH: tl.constexpr, QUERIES: tl.constexpr, KEYS: tl.constexpr):
    """A head's normalized queries and keys with their factors, its values, of the row and head ``pair`` = row x HEADS + head."""
    row, head = pair // HEADS, pair % HEADS
    column = (head * WIDTH + tl.arange(0, WIDTH))[None, :]
    token, key = tl.arange(0, QUERIES), tl.arange(0, KEYS)
    mine = (key < TOKENS)[:, None]
    at_token = own + ((row * TOKENS + token) * 3 * HEADS * WIDTH)[:, None] + column
    at_key = own + ((row * TOKENS + key) * 3 * HEADS * WIDTH)[:, None] + column
    q = tl.load(at_token, mask=(token < TOKENS)[:, None], other=0.0)
    k = tl.load(at_key + HEADS * WIDTH, mask=mine, other=0.0)
    v = tl.load(at_key + 2 * HEADS * WIDTH, mask=mine, other=0.0)
    if SURFACE > 0:
        at_surface = surface + ((row * SURFACE + key - TOKENS) * 2 * HEADS * WIDTH)[:, None] + column
        there = ((key >= TOKENS) & (key < TOKENS + SURFACE))[:, None]
        k = tl.where(mine, k, tl.load(at_surface, mask=there, other=0.0))
        v = tl.where(mine, v, tl.load(at_surface + HEADS * WIDTH, mask=there, other=0.0))
    q, q_factor = _normalized(q, EPS, WIDTH)
    k, k_factor = _normalized(k, EPS, WIDTH)
    return q, q_factor, k, k_factor, v


@triton.jit
def _softmax(q, k, SCALE: tl.constexpr, COUNT: tl.constexpr, KEYS: tl.constexpr):
    score = tl.dot(q, tl.trans(k)) * SCALE
    score = tl.where((tl.arange(0, KEYS) < COUNT)[None, :], score, -1.0e30)
    weight = tl.exp(score - tl.max(score, axis=1)[:, None])
    return weight / tl.sum(weight, axis=1)[:, None]


@triton.jit
def _attention_forward(own, surface, query_gain, key_gain, out, pairs, EPS: tl.constexpr, SCALE: tl.constexpr, TOKENS: tl.constexpr,
                    SURFACE: tl.constexpr, HEADS: tl.constexpr, WIDTH: tl.constexpr, QUERIES: tl.constexpr, KEYS: tl.constexpr,
                    PAIRS: tl.constexpr):
    start = tl.program_id(0) * PAIRS
    column = tl.arange(0, WIDTH)
    g_q, g_k = tl.load(query_gain + column)[None, :], tl.load(key_gain + column)[None, :]
    for pair in range(start, min(start + PAIRS, pairs)):
        q, _, k, _, v = _load(own, surface, pair, EPS, TOKENS, SURFACE, HEADS, WIDTH, QUERIES, KEYS)
        weight = _softmax((q * g_q).to(tl.bfloat16), (k * g_k).to(tl.bfloat16), SCALE, TOKENS + SURFACE, KEYS)
        y = tl.dot(weight.to(tl.bfloat16), v)
        token = tl.arange(0, QUERIES)
        at = ((pair // HEADS * TOKENS + token) * HEADS * WIDTH)[:, None] + (pair % HEADS * WIDTH + column)[None, :]
        tl.store(out + at, y.to(tl.bfloat16), mask=(token < TOKENS)[:, None])


@triton.jit
def _through_norm(g, x, factor, gain, WIDTH: tl.constexpr):
    """From the gradient of gain x LN(raw) to that of raw, x = LN(raw)."""
    g = g * gain
    mean, share = tl.sum(g, axis=1) / WIDTH, tl.sum(g * x, axis=1) / WIDTH
    return (g - mean[:, None] - x * share[:, None]) * factor[:, None]


@triton.jit
def _attention_backward(own, surface, query_gain, key_gain, gradient, d_own, d_surface, d_gains, pairs, EPS: tl.constexpr,
                     SCALE: tl.constexpr, TOKENS: tl.constexpr, SURFACE: tl.constexpr, HEADS: tl.constexpr, WIDTH: tl.constexpr,
                     QUERIES: tl.constexpr, KEYS: tl.constexpr, PAIRS: tl.constexpr):
    """The gradients of Q, K and V, and to the program's row of ``d_gains`` its pairs' part of those of the two gains."""
    start = tl.program_id(0) * PAIRS
    column = tl.arange(0, WIDTH)
    g_q, g_k = tl.load(query_gain + column)[None, :], tl.load(key_gain + column)[None, :]
    d_query_gain, d_key_gain = tl.zeros([WIDTH], dtype=tl.float32), tl.zeros([WIDTH], dtype=tl.float32)
    for pair in range(start, min(start + PAIRS, pairs)):
        q, q_factor, k, k_factor, v = _load(own, surface, pair, EPS, TOKENS, SURFACE, HEADS, WIDTH, QUERIES, KEYS)
        q_half, k_half = (q * g_q).to(tl.bfloat16), (k * g_k).to(tl.bfloat16)
        weight = _softmax(q_half, k_half, SCALE, TOKENS + SURFACE, KEYS)
        row, head = pair // HEADS, pair % HEADS
        token, key = tl.arange(0, QUERIES), tl.arange(0, KEYS)
        place = (head * WIDTH + column)[None, :]
        g_y = tl.load(gradient + ((row * TOKENS + token) * HEADS * WIDTH)[:, None] + place, mask=(token < TOKENS)[:, None],
                      other=0.0)
        g_v = tl.dot(tl.trans(weight.to(tl.bfloat16)), g_y)
        along = tl.dot(g_y, tl.trans(v))
        g_score = (weight * (along - tl.sum(weight * along, axis=1)[:, None]) * SCALE).to(tl.bfloat16)
        d_q, d_k = tl.dot(g_score, k_half), tl.dot(tl.trans(g_score), q_half)
        d_query_gain += tl.sum(d_q * q, axis=0)
        d_key_gain += tl.sum(d_k * k, axis=0)
        d_q, d_k = _through_norm(d_q, q, q_factor, g_q, WIDTH), _through_norm(d_k, k, k_factor, g_k, WIDTH)
        mine = (key < TOKENS)[:, None]
        at_key = d_own + ((row * TOKENS + key) * 3 * HEADS * WIDTH)[:, None] + place
        tl.store(d_own + ((row * TOKENS + token) * 3 * HEADS * WIDTH)[:, None] + place, d_q.to(tl.bfloat16),
                 mask=(token < TOKENS)[:, None])
        tl.store(at_key + HEADS * WIDTH, d_k.to(tl.bfloat16), mask=mine)
        tl.store(at_key + 2 * HEADS * WIDTH, g_v.to(tl.bfloat16), mask=mine)
        if SURFACE > 0:
            at_surface = d_surface + ((row * SURFACE + key - TOKENS) * 2 * HEADS * WIDTH)[:, None] + place
            there = ((key >= TOKENS) & (key < TOKENS + SURFACE))[:, None]
            tl.store(at_surface, d_k.to(tl.bfloat16), mask=there)
            tl.store(at_surface + HEADS * WIDTH, g_v.to(tl.bfloat16), mask=there)
    d_gains += tl.program_id(0) * 2 * WIDTH
    tl.store(d_gains + column, d_query_gain)
    tl.store(d_gains + WIDTH + column, d_key_gain)


def _block(count: int) -> int:
    """The least power of two from 16, a Triton block's size, that holds ``count``."""
    return max(16, 1 << (count - 1).bit_length())


class TokenAttention(torch.autograd.Function):
    """y (rows, tokens, heads x width) in bf16 from ``own`` (rows, tokens, 3 x heads x width), every token's Q, K and V, and
    ``surface`` (rows, surface tokens, 2 x heads x width), theirs' K and V, or None; both bf16. ``query_gain``, ``key_gain`` (width,)
    and ``eps`` are the normalizations'."""

    @staticmethod
    def forward(ctx, own, surface, query_gain, key_gain, eps):
        ctx.eps, ctx.reads_surface = eps, surface is not None
        ctx.save_for_backward(own, query_gain, key_gain, *(() if surface is None else (surface,)))
        out = own.new_empty(*own.shape[:2], own.shape[2] // 3)
        settings, pairs = _settings(own, surface, query_gain, eps)
        _attention_forward[(-(-pairs // PAIRS),)](own, own if surface is None else surface, query_gain, key_gain, out, pairs,
                                                  **settings, **FORWARD)
        return out

    @staticmethod
    def backward(ctx, gradient):
        own, query_gain, key_gain, *rest = ctx.saved_tensors
        surface = rest[0] if ctx.reads_surface else None
        d_own = torch.empty_like(own)
        d_surface = None if surface is None else torch.empty_like(surface)
        settings, pairs = _settings(own, surface, query_gain, ctx.eps)
        programs = -(-pairs // PAIRS)
        d_gains = query_gain.new_empty(programs, 2, len(query_gain))
        _attention_backward[(programs,)](
            own, own if surface is None else surface, query_gain, key_gain, gradient, d_own,
            d_own if surface is None else d_surface, d_gains, pairs, **settings, **BACKWARD)
        d_query_gain, d_key_gain = d_gains.sum(0).unbind(0)
        return d_own, d_surface, d_query_gain, d_key_gain, None


def _settings(own, surface, gain, eps: float) -> tuple[dict, int]:
    rows, tokens, columns = own.shape
    width, others = len(gain), 0 if surface is None else surface.shape[1]
    heads = columns // (3 * width)
    return {"EPS": eps, "SCALE": 1.0 / math.sqrt(width), "TOKENS": tokens, "SURFACE": others, "HEADS": heads, "WIDTH": width,
            "QUERIES": _block(tokens), "KEYS": _block(tokens + others), "PAIRS": PAIRS}, rows * heads


__all__ = ["TokenAttention"]

"""The LSTMs of the entity tokens (recurrent.py, a memory "each"), all tokens' in one computation, forward and backward.

With r_t = [x_t, h_{t-1}] and one stacked weight W = [W_ih, W_hh], b = b_ih + b_hh, a step of every token and lane is nn.LSTM's

    z_t = r_t W^T + b,    i, f, o = sigmoid(z^i, z^f, z^o),    g = tanh(z^g),    c_t = f c_{t-1} + i g,    h_t = o tanh(c_t)

: one matrix product batched over the tokens and one elementwise program (_cell). The backward pass walks back through the steps with
one elementwise program (_adjoint: G_t = dL/dz_t from dL/dh_t and dL/dc_t) and one product, G_t W = [dL/dx_t, dL/dh_{t-1}], each; the
weights' gradient is one product over all steps, sum_t G_t^T r_t. The products run in TF32 on CUDA, as cuDNN's do, everything else in
fp32. (FP16 products take half the time, but the small gradients of units behind a shut gate reach the end of FP16's range:
several percent off, measured 12-27.)

The closed-gate loss (recurrent.py) is a gradient P_t at z_t that goes to the weights and biases alone, not to the inputs or earlier
steps: they get sum_t (G_t + P_t)^T r_t, and G_t travels on.

A lane's steps follow each other without padding, whatever trajectories they belong to: ``start`` (steps, lanes) int32 names the
starting memory a step reads instead of the one the step before left behind (CONTINUE), or says that the lane has no step any more
and keeps its memory (HOLD). No gradient passes a trajectory's start."""
from __future__ import annotations

import contextlib
import functools

import torch
import warp as wp

from ...kernels.launch import KernelLaunch

wp.init()
wp.set_module_options({"enable_backward": False})

CONTINUE, HOLD = -1, -2
STEP = 2                                # the place of ``step`` among the arguments of _cell and _adjoint


@wp.func
def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + wp.exp(-z))


@wp.kernel
def _place_inputs(steps: int, x: wp.array3d(dtype=float), read: wp.array4d(dtype=float)):
    """The rows ``x``, lane by lane, to their steps' r."""
    token, step, lane, unit = wp.tid()
    read[token, step, lane, unit] = x[lane * steps + step, token, unit]


@wp.kernel
def _collect_inputs(steps: int, at_read: wp.array4d(dtype=float), at_x: wp.array3d(dtype=float)):
    token, step, lane, unit = wp.tid()
    at_x[lane * steps + step, token, unit] = at_read[token, step, lane, unit]


@wp.kernel
def _cell(units: int, steps: int, step: int, start: wp.array2d(dtype=wp.int32), h0: wp.array3d(dtype=float),
          c0: wp.array3d(dtype=float), bias: wp.array2d(dtype=float), z: wp.array4d(dtype=float), read: wp.array4d(dtype=float),
          c: wp.array4d(dtype=float), out: wp.array3d(dtype=float)):
    """h_t to ``out`` and the memory the next step reads to ``read`` and ``c``, from z_t - b and the memory before the step.
    nn.LSTM's columns of z: input gate, forget gate, candidate, output gate. Without a backward pass z holds one step."""
    token, lane, unit = wp.tid()
    z_step = wp.min(step, z.shape[1] - 1)
    i = _sigmoid(z[token, z_step, lane, unit] + bias[token, unit])
    f = _sigmoid(z[token, z_step, lane, units + unit] + bias[token, units + unit])
    g = wp.tanh(z[token, z_step, lane, 2 * units + unit] + bias[token, 2 * units + unit])
    o = _sigmoid(z[token, z_step, lane, 3 * units + unit] + bias[token, 3 * units + unit])
    cell = f * c[token, step, lane, unit] + i * g
    h = o * wp.tanh(cell)
    out[lane * steps + step, token, unit] = h
    if start[step, lane] == HOLD:
        cell = c[token, step, lane, unit]
        h = read[token, step, lane, units + unit]
    if step + 1 < steps:
        first = start[step + 1, lane]
        if first >= 0:
            cell = c0[token, first, unit]
            h = h0[token, first, unit]
    c[token, step + 1, lane, unit] = cell
    read[token, step + 1, lane, units + unit] = h


@wp.kernel
def _adjoint(units: int, steps: int, step: int, bound: float, scale: float, start: wp.array2d(dtype=wp.int32),
             bias: wp.array2d(dtype=float), c: wp.array4d(dtype=float), at_out: wp.array3d(dtype=float),
             at_read: wp.array4d(dtype=float), at_c: wp.array3d(dtype=float), z: wp.array4d(dtype=float),
             at_z: wp.array3d(dtype=float)):
    """G_t to ``at_z``, G_t + P_t in the place of z_t, dL/dc_{t-1} in the place of dL/dc_t."""
    token, lane, unit = wp.tid()
    before = c[token, step, lane, unit]
    zi = z[token, step, lane, unit] + bias[token, unit]
    zf = z[token, step, lane, units + unit] + bias[token, units + unit]
    zo = z[token, step, lane, 3 * units + unit] + bias[token, 3 * units + unit]
    i, f, o = _sigmoid(zi), _sigmoid(zf), _sigmoid(zo)
    g = wp.tanh(z[token, step, lane, 2 * units + unit] + bias[token, 2 * units + unit])
    squashed = wp.tanh(f * before + i * g)
    at_h = at_out[lane * steps + step, token, unit]
    at_cell = 0.0
    if step + 1 < steps:
        if start[step + 1, lane] < 0:
            at_h += at_read[token, step + 1, lane, units + unit]
            at_cell = at_c[token, lane, unit]
    at_cell += at_h * o * (1.0 - squashed * squashed)
    at_c[token, lane, unit] = at_cell * f
    at_i = at_cell * g * i * (1.0 - i)
    at_f = at_cell * before * f * (1.0 - f)
    at_g = at_cell * i * (1.0 - g * g)
    at_o = at_h * squashed * o * (1.0 - o)
    at_z[token, lane, unit] = at_i
    at_z[token, lane, units + unit] = at_f
    at_z[token, lane, 2 * units + unit] = at_g
    at_z[token, lane, 3 * units + unit] = at_o
    z[token, step, lane, unit] = at_i + scale * wp.max(bound - zi, 0.0)
    z[token, step, lane, units + unit] = at_f + scale * wp.max(bound - zf, 0.0)
    z[token, step, lane, 2 * units + unit] = at_g
    z[token, step, lane, 3 * units + unit] = at_o + scale * wp.max(bound - zo, 0.0)


@functools.cache
def _launch(kernel, device: torch.device) -> KernelLaunch:
    return KernelLaunch(kernel, device)


@contextlib.contextmanager
def _tf32():
    """The matrix products in TF32 on CUDA; the CPU has fp32 alone."""
    before = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = before


class TokenMemory(torch.autograd.Function):
    """``apply(x, weight, b_ih, b_hh, h0, c0, start, bound, coef)``: every step's h_t in the rows of ``x``, and the lanes' memory h and c
    (tokens, lanes, units) behind the last step, without a gradient.

    ``x`` (lanes x steps, tokens, units): the inputs lane by lane; ``weight`` (tokens, 4 units, 2 units): W; ``b_ih``, ``b_hh``
    (tokens, 4 units); ``h0``, ``c0`` (tokens, trajectories, units): the starting memories, without a gradient; ``start``: the module
    docstring's, a starting memory for every lane's first step. The closed-gate loss: coef * relu(bound - z)^2 per input, forget and
    output gate, averaged over the rows; a sequence that trains has no HOLD. The backward pass works in the place of what the
    forward pass kept, so it runs once."""

    @staticmethod
    def forward(ctx, x, weight, b_ih, b_hh, h0, c0, start, bound, coef):
        (steps, lanes), (tokens, units) = start.shape, x.shape[1:]
        trains, bias = any(ctx.needs_input_grad), b_ih + b_hh
        read, c = x.new_empty(tokens, steps + 1, lanes, 2 * units), x.new_empty(tokens, steps + 1, lanes, units)
        z, out = x.new_empty(tokens, steps if trains else 1, lanes, 4 * units), torch.empty_like(x)
        _launch(_place_inputs, x.device)((tokens, steps, lanes, units), (steps, x, read))
        read[:, 0, :, units:], c[:, 0] = h0.index_select(1, start[0]), c0.index_select(1, start[0])
        cell, to_z = _launch(_cell, x.device), weight.mT
        with _tf32():
            for step, (own, at) in enumerate(zip(read.unbind(1), z.expand(-1, steps, -1, -1).unbind(1))):
                torch.bmm(own, to_z, out=at)
                if step == 0:
                    cell((tokens, lanes, units), (units, steps, step, start, h0, c0, bias, z, read, c, out))
                else:
                    cell.repeat(STEP, step)
        after = read[:, steps, :, units:].contiguous(), c[:, steps].contiguous()
        if trains:
            ctx.bound, ctx.scale = bound, -2.0 * coef / len(x)
            ctx.save_for_backward(weight, bias, start, read, c, z)
        ctx.mark_non_differentiable(*after)
        return out, *after

    @staticmethod
    def backward(ctx, at_out, *_):
        weight, bias, start, read, c, z = ctx.saved_tensors
        torch.autograd.graph.increment_version(z)                           # written below: a second pass raises an error
        (steps, lanes), (_, tokens, units) = start.shape, at_out.shape
        at_out, at_x = at_out.contiguous(), torch.empty(at_out.shape, device=z.device)
        at_read, at_z = z.new_empty(tokens, steps, lanes, 2 * units), z.new_empty(tokens, lanes, 4 * units)
        at_c, adjoint = z.new_empty(tokens, lanes, units), _launch(_adjoint, z.device)
        with _tf32():
            adjoint((tokens, lanes, units), (units, steps, steps - 1, ctx.bound, ctx.scale, start, bias, c, at_out, at_read, at_c, z,
                                             at_z))
            products = at_read.unbind(1)
            torch.bmm(at_z, weight, out=products[-1])
            for step in range(steps - 2, -1, -1):
                adjoint.repeat(STEP, step)
                torch.bmm(at_z, weight, out=products[step])
            at_weight = torch.bmm(z.flatten(1, 2).mT, read[:, :steps].reshape(tokens, steps * lanes, 2 * units))
        _launch(_collect_inputs, z.device)((tokens, steps, lanes, units), (steps, at_read, at_x))
        at_bias = z.sum((1, 2))
        # The parameters' .grad become views of what is returned here: a tensor of its own for each bias.
        return at_x, at_weight, at_bias, at_bias.clone(), None, None, None, None, None


__all__ = ["CONTINUE", "HOLD", "TokenMemory"]

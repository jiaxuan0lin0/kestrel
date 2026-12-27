"""The route planner's CUDA kernels (kernels.cu), compiled for the GPU in use at the first call.

They replace the three expensive PyTorch graphs of the path relaxation: the hand's forward kinematics, the lookup in the
object's distance grid and the repulsion from the object. On the CPU the planner runs the PyTorch expressions.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from cuda.bindings import driver, nvrtc

THREADS = 128


def _result(value):
    if int(value[0]) != 0:
        raise RuntimeError(f"CUDA error {value[0]!r}")
    return value[1] if len(value) > 1 else None


@lru_cache(maxsize=1)
def _module():
    program = _result(nvrtc.nvrtcCreateProgram(Path(__file__).with_name("kernels.cu").read_bytes(), b"kernels.cu",
                                               0, [], []))
    major, minor = torch.cuda.get_device_capability()
    options = [b"--std=c++17", f"--gpu-architecture=sm_{major}{minor}".encode(), b"--fmad=false"]
    status = nvrtc.nvrtcCompileProgram(program, len(options), options)
    if int(status[0]):
        log = b" " * _result(nvrtc.nvrtcGetProgramLogSize(program))
        _result(nvrtc.nvrtcGetProgramLog(program, log))
        raise RuntimeError(log.decode())
    code = b" " * _result(nvrtc.nvrtcGetCUBINSize(program))
    _result(nvrtc.nvrtcGetCUBIN(program, code))
    _result(nvrtc.nvrtcDestroyProgram(program))
    return _result(driver.cuModuleLoadData(np.frombuffer(code, dtype=np.uint8)))


@lru_cache(maxsize=None)
def _function(name: bytes):
    return _result(driver.cuModuleGetFunction(_module(), name))


def _launch(name: bytes, threads: int, *args) -> None:
    """Run a kernel over ``threads`` threads on PyTorch's current stream. Tensors must be contiguous."""
    values = tuple(a.data_ptr() if isinstance(a, torch.Tensor) else a for a in args)
    types = tuple(ctypes.c_void_p if isinstance(a, torch.Tensor) else ctypes.c_int for a in args)
    _result(driver.cuLaunchKernel(_function(name), (threads + THREADS - 1) // THREADS, 1, 1, THREADS, 1, 1, 0,
                                  torch.cuda.current_stream().cuda_stream, (values, types), 0))


class HandPoints:
    """Points on the hand's links in the palm frame, (B, K, 28) hands -> (B, K, points, 3), with their gradient."""

    def __init__(self, tree, links: torch.Tensor, offsets: torch.Tensor):
        """``tree`` is a ``world.HandTree``; ``links`` and ``offsets`` place the points."""
        parents = np.array([0] + [step[0] for step in tree.kin.steps])
        column = np.array([-1 if step[5] is None else 6 + step[5] for step in tree.kin.steps])
        rounds = np.stack([p[1:].cpu().numpy() - 1 for p in tree.parent_rounds])
        link = links.cpu().numpy()
        if len(column) != 32 or len(rounds) != 3 or not np.array_equal(np.sort(column[column >= 0]), np.arange(6, 28)):
            raise ValueError("kernels.cu is written for a hand of 32 links, at most 8 deep, with 22 joints")
        if link.min() < 1 or parents.max() > 32:
            raise ValueError("the points must lie on the fingers, not on the palm")
        axes = tree.axes.cpu().numpy()[1:]
        if not np.array_equal(axes, np.array([0, 0, 1])[None] * (column >= 0)[:, None]):
            raise ValueError("kernels.cu is written for joints that turn about their z axis")
        child = np.full_like(rounds, -1)
        for k, row in enumerate(rounds):
            has = np.flatnonzero(row >= 0)
            child[k, row[has]] = has
            # A parent of several links would lose gradients: only the palm branches.
            if not np.array_equal(child[k, row[has]], has):
                raise ValueError("a link other than the palm carries two links")
        put = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=links.device, dtype=torch.int32)  # noqa: E731
        self.fixed, self.offsets = tree.fixed_rotation.contiguous(), tree.fixed_offset.contiguous()
        self.info, self.child = put(np.concatenate([column[None], rounds])), put(child)
        self.link, self.local = put(link), offsets.contiguous()
        self.first = put(np.r_[0, np.bincount(link - 1, minlength=32).cumsum()])
        self.order = put(np.argsort(link - 1, kind="stable"))

    def __call__(self, q: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() and q.requires_grad:
            return _HandPoints.apply(q, self)
        return self.forward(q)

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        batch, poses, _ = q.shape
        out = q.new_empty((batch, poses, len(self.link), 3))
        _launch(b"forward", batch * poses * 32, q.contiguous(), self.fixed, self.offsets, self.info, self.link,
                self.local, out, batch * poses, len(self.link))
        return out


class _HandPoints(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, points):
        ctx.points = points
        ctx.save_for_backward(q.contiguous())
        return points.forward(q)

    @staticmethod
    def backward(ctx, grad):
        q, = ctx.saved_tensors
        p = ctx.points
        batch, poses, count, _ = grad.shape
        out = grad.new_empty((batch, poses, 28))
        _launch(b"backward", batch * poses * 32, q, p.fixed, p.offsets, p.info, p.child, p.local, p.first, p.order,
                grad.contiguous(), out, batch * poses, count)
        return out, None


class _ToGrid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p, lower, upper):
        p = p.contiguous()
        count = p.numel() // 3
        grid, outside = p.new_empty((1, count, 1, 1, 3)), p.new_empty(p.shape[:-1])
        _launch(b"to_grid", count, p, lower, upper, grid, outside, count)
        ctx.save_for_backward(p, lower, upper, outside)
        return grid, outside

    @staticmethod
    def backward(ctx, grad_grid, grad_outside):
        p, lower, upper, outside = ctx.saved_tensors
        out = torch.empty_like(p)
        _launch(b"to_grid_backward", outside.numel(), p, lower, upper, grad_grid.contiguous(),
                grad_outside.contiguous(), outside, out, outside.numel())
        return out, None, None


def sdf(field, p: torch.Tensor) -> torch.Tensor:
    """``hand_model.ObjectSdf`` at the points ``p``."""
    grid, outside = _ToGrid.apply(p, field.lower, field.upper)
    value = torch.nn.functional.grid_sample(field.grid, grid, mode="bilinear", padding_mode="border",
                                            align_corners=True)
    return value.reshape_as(outside) + outside


def repulsion(distance, near, allowance, radius, margin):
    """``paths._repulsion`` on the GPU."""
    distance, near = distance.contiguous(), near.contiguous()
    grad_distance, grad_near, push = (torch.empty_like(distance) for _ in range(3))
    _launch(b"repulsion", distance.numel(), distance, near, allowance.contiguous(), radius.contiguous(),
            margin.contiguous(), grad_distance, grad_near, push, distance.numel(), distance.shape[1],
            distance.shape[2])
    return grad_distance, grad_near, push

"""The fused tick kernels' math against PyTorch's CUDA kernels on EVERY float32 input (2^32 bit patterns): the CUDA
math library's logf and IEEE sqrtf / reciprocal (Warp compiled without contraction or fast math, as the fused modules
are) return the same bits as torch.log / torch.sqrt / torch.reciprocal; the float32 reciprocals of Python numbers are
the factors torch multiplies by; the elementwise helpers follow torch's NaN and signed-zero rules."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import warp as wp

from manipulation.tasks.kestrel.core.kernels.warp_math import (
    reciprocal_f32,
    torch_clamp_max_t,
    torch_clamp_min_t,
    torch_clamp_t,
    torch_maximum_t,
    torch_minimum_t,
)

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="The fused kernels run on CUDA.")


@wp.kernel
def _unary(x: wp.array(dtype=float), log_out: wp.array(dtype=float), sqrt_out: wp.array(dtype=float),
           reciprocal_out: wp.array(dtype=float)):
    i = wp.tid()
    value = x[i]
    log_out[i] = wp.log(value)
    sqrt_out[i] = wp.sqrt(value)
    reciprocal_out[i] = 1.0 / value


@wp.kernel
def _binary(a: wp.array(dtype=float), b: wp.array(dtype=float), low: float, high: float,
            maximum: wp.array(dtype=float), minimum: wp.array(dtype=float), clamp: wp.array(dtype=float),
            clamp_min: wp.array(dtype=float), clamp_max: wp.array(dtype=float)):
    i = wp.tid()
    maximum[i] = torch_maximum_t(a[i], b[i])
    minimum[i] = torch_minimum_t(a[i], b[i])
    clamp[i] = torch_clamp_t(a[i], low, high)
    clamp_min[i] = torch_clamp_min_t(a[i], low)
    clamp_max[i] = torch_clamp_max_t(a[i], high)


def _bits(tensor):
    return tensor.view(torch.int32)


@cuda
def test_log_sqrt_and_reciprocal_equal_torch_on_every_float32():
    chunk = 1 << 26
    stream = wp.stream_from_torch(torch.cuda.current_stream())
    for start in range(0, 1 << 32, chunk):
        x = torch.arange(start, start + chunk, dtype=torch.int64, device="cuda").to(torch.int32).view(torch.float32)
        outputs = [torch.empty_like(x) for _ in range(3)]
        wp.launch(_unary, dim=chunk, inputs=[wp.from_torch(x), *map(wp.from_torch, outputs)], stream=stream)
        for name, expected, actual in zip(("log", "sqrt", "reciprocal"),
                                          (torch.log(x), torch.sqrt(x), torch.reciprocal(x)), outputs):
            assert torch.equal(_bits(actual), _bits(expected)), (name, hex(start))


@cuda
def test_python_number_reciprocals_are_the_factors_torch_divides_with():
    values = [48, 12, 0.15, 0.01, 0.1, 1e-6, math.log(0.8 / 0.01), math.log(math.pi / math.radians(5.0)),
              math.log(1.0 / 0.1), math.log(2.0 / math.radians(10.0)), math.radians(5.0), math.radians(10.0)]
    generator = torch.Generator().manual_seed(0)
    values += (torch.rand(200, generator=generator, dtype=torch.float64) * 20.0 + 1e-3).tolist()
    x = (torch.randn(1 << 20, generator=generator) * 10.0).to("cuda")
    report = []
    for value in values:
        true = _bits(x / value)
        candidates = {"double_reciprocal": x * float(np.float32(1.0 / value)),
                      "float_reciprocal": x * float(np.float32(1.0) / np.float32(value)),
                      "division": x / torch.tensor(float(np.float32(value)), device="cuda")}
        matches = [name for name, result in candidates.items() if torch.equal(true, _bits(result))]
        report.append((value, matches))
    assert all("double_reciprocal" in matches for _, matches in report), [r for r in report if "double_reciprocal" not in r[1]][:10]
    for value in values:
        assert reciprocal_f32(value) == float(np.float32(1.0 / value))


@cuda
def test_signed_zero_and_nan_pairs_one_by_one():
    """Every pair of the special values through torch and the helpers, reported one by one."""
    specials = [math.nan, -math.nan, math.inf, -math.inf, 0.0, -0.0, 1.0, -1.0]
    a = torch.tensor([x for x in specials for _ in specials], device="cuda")
    b = torch.tensor([y for _ in specials for y in specials], device="cuda")
    outputs = [torch.empty_like(a) for _ in range(5)]
    wp.launch(_binary, dim=a.numel(), inputs=[wp.from_torch(a), wp.from_torch(b), 0.0, 1.0, *map(wp.from_torch, outputs)],
              stream=wp.stream_from_torch(torch.cuda.current_stream()))
    problems = []
    for name, actual, expected in (("maximum", outputs[0], torch.maximum(a, b)),
                                   ("minimum", outputs[1], torch.minimum(a, b))):
        for i in range(a.numel()):
            if _bits(actual[i:i + 1]).item() != _bits(expected[i:i + 1]).item():
                problems.append((name, a[i].item(), b[i].item(), hex(_bits(actual[i:i + 1]).item() & 0xFFFFFFFF),
                                 hex(_bits(expected[i:i + 1]).item() & 0xFFFFFFFF)))
    assert not problems, problems


@cuda
def test_elementwise_helpers_follow_torch_nan_and_signed_zero_rules():
    generator = torch.Generator(device="cuda").manual_seed(1)
    n = 1 << 20
    specials = torch.tensor([math.nan, math.inf, -math.inf, 0.0, -0.0, 1.0, -1.0, 1e-6], device="cuda")
    a = torch.randn(n, generator=generator, device="cuda")
    b = torch.randn(n, generator=generator, device="cuda")
    a[: 64] = specials.repeat_interleave(8)
    b[: 64] = specials.repeat(8)
    a[64:128], b[64:128] = 0.0, -0.0
    a[128:192], b[128:192] = -0.0, 0.0
    for low, high in ((0.0, 1.0), (-0.0, 0.0), (1e-6, 1e6), (-1.0, -0.0)):
        outputs = [torch.empty_like(a) for _ in range(5)]
        wp.launch(_binary, dim=n, inputs=[wp.from_torch(a), wp.from_torch(b), low, high, *map(wp.from_torch, outputs)],
                  stream=wp.stream_from_torch(torch.cuda.current_stream()))
        expected = (torch.maximum(a, b), torch.minimum(a, b), torch.clamp(a, low, high), torch.clamp_min(a, low),
                    torch.clamp_max(a, high))
        for name, actual, value in zip(("maximum", "minimum", "clamp", "clamp_min", "clamp_max"), outputs, expected):
            assert torch.equal(_bits(actual), _bits(value)), (name, low, high)

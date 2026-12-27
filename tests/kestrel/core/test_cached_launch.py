"""CachedLaunch replays a recorded Warp launch: the same results as wp.launch while tensors keep their storage, and a
re-packed argument whenever a tensor's storage, shape or strides or a scalar change."""
from __future__ import annotations

import pytest
import torch
import warp as wp

from manipulation.tasks.kestrel.core.kernels.launch import CachedLaunch

wp.init()
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CachedLaunch replays CUDA launches.")


@wp.kernel
def _axpy(x: wp.array2d(dtype=float), column: int, scale: float, flags: wp.array(dtype=wp.bool),
          out: wp.array(dtype=float)):
    i = wp.tid()
    value = x[i, column] * scale
    if flags[i]:
        value = -value
    out[i] = out[i] + value


def _reference(x, column, scale, flags, out):
    value = x[:, column] * scale
    return out + torch.where(flags, -value, value)


@cuda
def test_replays_and_repacks_changed_arguments():
    launch = CachedLaunch(_axpy, "cuda")
    generator = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(64, 3, generator=generator, device="cuda")
    flags = torch.rand(64, generator=generator, device="cuda") < 0.5
    out = torch.zeros(64, device="cuda")
    expected = out.clone()
    for step in range(12):
        column, scale = step % 3, 0.5 + step
        if step % 4 == 1:
            x = torch.randn(64, 3, generator=generator, device="cuda")  # new storage
        if step % 4 == 2:
            x = torch.randn(3, 64, generator=generator, device="cuda").t()  # same shape, other strides
        if step % 5 == 3:
            flags = torch.rand(64, generator=generator, device="cuda") < 0.5
        expected = _reference(x, column, torch.tensor(scale, dtype=torch.float32).item(), flags, expected)
        launch(64, (x, column, scale, flags, out))
        assert torch.equal(out, expected), step
    # A different size re-sizes the launch.
    small = out[:16]
    launch(16, (x[:16], 0, 1.0, flags[:16], small))
    assert torch.equal(small, _reference(x[:16], 0, 1.0, flags[:16], expected[:16]))
    assert torch.equal(out[16:], expected[16:])


@cuda
def test_a_same_address_view_of_another_dtype_is_repacked(monkeypatch):
    """Storage, shape and strides unchanged, the dtype changed (uint8 storage for the bool array, int32 for the float
    one): the argument is re-packed, and wp.from_torch refuses the mismatched dtype loudly - it is never replayed with
    the old descriptor. The launch keeps working with the original tensors afterwards."""
    launch = CachedLaunch(_axpy, "cuda")
    x = torch.ones(64, 1, device="cuda")
    flags = torch.zeros(64, dtype=torch.bool, device="cuda")
    out = torch.zeros(64, device="cuda")
    packed = []
    original = CachedLaunch._pack
    monkeypatch.setattr(CachedLaunch, "_pack",
                        lambda self, index, value: packed.append(index) or original(self, index, value))
    launch(64, (x, 0, 2.0, flags, out))
    assert sorted(packed) == [0, 1, 2, 3, 4]
    packed.clear()
    launch(64, (x, 0, 2.0, flags, out))
    assert packed == []
    for index, view in ((3, flags.view(torch.uint8)), (4, out.view(torch.int32))):
        base = (flags, out)[index - 3]
        assert (view.data_ptr(), view.shape, view.stride()) == (base.data_ptr(), base.shape, base.stride())
        args = [x, 0, 2.0, flags, out]
        args[index] = view
        packed.clear()
        with pytest.raises(RuntimeError, match="Cannot convert"):
            launch(64, tuple(args))
        assert packed == [index]
    launch(64, (x, 0, 2.0, flags, out))
    assert torch.equal(out, torch.full((64,), 6.0, device="cuda"))


@cuda
def test_a_launch_keeps_no_tensor_allocated():
    launch = CachedLaunch(_axpy, "cuda")
    start = torch.cuda.memory_allocated()
    for rows in (64, 4096):                                                # the recorded launch, then a re-packed one
        x, flags = torch.ones(rows, 3, device="cuda"), torch.zeros(rows, dtype=torch.bool, device="cuda")
        out = torch.zeros(rows, device="cuda")
        launch(rows, (x, 1, 2.0, flags, out))
        assert torch.equal(out, torch.full_like(out, 2.0))
        del x, flags, out
        assert torch.cuda.memory_allocated() == start


@cuda
def test_another_shape_at_a_reused_address_is_repacked():
    launch = CachedLaunch(_axpy, "cuda")
    flags, out = torch.zeros(48, dtype=torch.bool, device="cuda"), torch.zeros(48, device="cuda")
    x = torch.arange(192.0, device="cuda").reshape(64, 3)
    address = x.data_ptr()
    launch(48, (x, 2, 1.0, flags, out))
    assert torch.equal(out, x[:48, 2])
    del x
    x = -torch.arange(192.0, device="cuda").reshape(48, 4)
    if x.data_ptr() != address:
        x = x.clone()                                                      # the negation's input held the old block
    assert x.data_ptr() == address
    launch(48, (x, 2, 1.0, flags, out.zero_()))
    assert torch.equal(out, x[:, 2])


@cuda
def test_runs_on_the_current_torch_stream():
    launch = CachedLaunch(_axpy, "cuda")
    x = torch.ones(1 << 20, 1, device="cuda")
    flags = torch.zeros(1 << 20, dtype=torch.bool, device="cuda")
    out = torch.zeros(1 << 20, device="cuda")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(int(1e7))
        out.fill_(1.0)
        launch(1 << 20, (x, 0, 2.0, flags, out))
    stream.synchronize()
    assert bool((out == 3.0).all())


def test_refuses_non_cuda_devices():
    with pytest.raises(ValueError):
        CachedLaunch(_axpy, "cpu")

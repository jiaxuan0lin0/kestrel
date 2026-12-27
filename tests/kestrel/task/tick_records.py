"""Bit-level tensor equality for the fused tick kernels' equality tests: a fused kernel and its torch steps must write
the same bits (NaN payloads and signed zeros included), which ``torch.equal`` on float values does not check."""

from __future__ import annotations

import torch


def bits(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.detach().contiguous().cpu()
    if tensor.dtype == torch.bool:
        return tensor
    return tensor.view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[tensor.element_size()])


def assert_bits_equal(actual: torch.Tensor, expected: torch.Tensor, label) -> None:
    assert actual.dtype == expected.dtype and actual.shape == expected.shape, (label, actual.dtype, expected.dtype,
                                                                              actual.shape, expected.shape)
    a, b = bits(actual), bits(expected)
    if not torch.equal(a, b):
        where = (a != b).nonzero()[:5].tolist()
        values = [(index, actual.detach().cpu()[tuple(index)].item(), expected.detach().cpu()[tuple(index)].item())
                  for index in where]
        raise AssertionError(f"{label}: {int((a != b).sum())} differing elements, first {values}")


__all__ = ["assert_bits_equal", "bits"]

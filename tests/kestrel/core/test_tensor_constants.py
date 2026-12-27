"""Fixed tables built once on the device (manipulation/tensor_constants.py): the same
values as a table built at every call, without the host-to-device copy."""
import pytest
import torch

from manipulation.tensor_constants import constant, constant_like

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", (torch.int32, torch.int64, torch.float32, torch.float64))
def test_a_constant_is_the_table_built_per_call(device, dtype):
    values = (1, 2, 4, 8, 16) if not dtype.is_floating_point else (0.0, -0.0, 0.1, 1.0 / 3.0, 7.25e-8, 3.0e38)
    reference = torch.zeros(3, dtype=dtype, device=device)
    with torch.inference_mode():
        built = constant_like(reference, values)
    expected = reference.new_tensor(values)
    assert built.dtype == expected.dtype and built.device == expected.device and not built.is_inference()
    width = {4: torch.int32, 8: torch.int64}[expected.element_size()]
    assert torch.equal(built.view(width), expected.view(width))
    assert constant(values, dtype=dtype, device=device) is built is constant_like(reference, list(values))



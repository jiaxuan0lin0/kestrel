"""The entity layers' attention as one Triton program (token_attention_kernels.py) against the same in torch operations."""
import pytest
import torch

from manipulation.tasks.kestrel.core.rl.model.entity_tokens import EntityLayer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton programs run on CUDA")
HEAD = 32


def _results(layer, own, others, gradient, dtype):
    """What the tokens read, and the gradients of the queries, keys and values and of the two norms' weights."""
    own, others = (None if x is None else x.to(dtype).requires_grad_() for x in (own, others))
    out = layer._attended(own, others)
    inputs = [x for x in (own, others, layer.query_norm.weight, layer.key_norm.weight) if x is not None]
    return [out, *torch.autograd.grad(out, inputs, gradient.to(out.dtype))]


@pytest.mark.parametrize("tokens, surface, width", [(11, 36, 256), (16, 36, 256), (16, 0, 256), (3, 13, 256), (11, 36, 512), (16, 36, 512)])
def test_the_program_is_the_attention_in_torch_operations(tokens, surface, width):
    torch.manual_seed(tokens + surface)
    layer = EntityLayer(width, HEAD, 0.1, surface > 0).cuda()
    with torch.no_grad():
        layer.query_norm.weight.uniform_(0.5, 2.5), layer.key_norm.weight.uniform_(0.5, 2.5)          # off the initialization
    rows = 300
    own = (1.3 * torch.randn(rows, tokens, 3 * width, device="cuda")).bfloat16()
    others = (1.2 * torch.randn(rows, surface, 2 * width, device="cuda")).bfloat16() if surface else None
    gradient = torch.randn(rows, tokens, width, device="cuda").bfloat16()
    program = _results(layer, own, others, gradient, torch.bfloat16)
    exact = _results(layer, own, others, gradient, torch.float32)
    errors = [float((a.float() - b).norm() / b.norm()) for a, b in zip(program, exact, strict=True)]
    print(f"\n{tokens} tokens, {surface} of the surface: relative difference of the output and the gradients",
          ", ".join(f"{error:.1e}" for error in errors))
    assert program[0].dtype == torch.bfloat16 and max(errors) < 1e-2                            # bf16 rounds by up to 4e-3
    # A row does not depend on the others, nor on their number.
    fewer = _results(layer, own[:77], None if others is None else others[:77], gradient[:77], torch.bfloat16)
    assert all(torch.equal(a, b[:77]) for a, b in zip(fewer[:-2], program[:-2], strict=True))

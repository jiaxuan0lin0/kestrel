"""The closed-gate loss: the training sequence's output is the LSTM's own, and backward adds exactly the gradient of
coef * relu(logit(0.01) - z)^2 per input, forget and output gate, summed over the gates and averaged over the valid steps."""
from __future__ import annotations

import math

import pytest
import torch
from torch.nn import functional as F

from manipulation.tasks.kestrel.core.rl.model.recurrent import CLOSED_GATE_LOGIT, _ClosedGateLoss

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
STEPS, LANES, INPUTS, UNITS, COEF = 6, 5, 7, 9, 0.3


def _case(device, shut):
    torch.manual_seed(0)
    lstm = torch.nn.LSTM(INPUTS, UNITS, device=device)
    with torch.no_grad():
        lstm.bias_ih_l0[UNITS:UNITS + 4] -= shut  # four forget gates
        lstm.bias_ih_l0[3 * UNITS + 2] -= shut    # one output gate
        lstm.bias_ih_l0[2 * UNITS] -= 20.0        # a candidate: not a gate
    x, h0, c0 = torch.randn(STEPS, LANES, INPUTS), torch.rand(1, LANES, UNITS) - 0.5, torch.randn(1, LANES, UNITS)
    masks = torch.arange(STEPS)[:, None] < torch.tensor([6, 1, 3, 6, 2])
    return lstm, *(value.to(device) for value in (x, h0, c0, masks, torch.randn(STEPS, LANES, UNITS)))


def _gradients(lstm, x, h0, c0, masks, weights, coef):
    x = x.clone().requires_grad_()
    out, _ = lstm(x, (h0, c0))
    if coef:
        out = _ClosedGateLoss.apply(out, lstm.weight_ih_l0, lstm.weight_hh_l0, lstm.bias_ih_l0, lstm.bias_hh_l0, x.detach(), h0, masks, coef)
    task = (out * weights * masks[..., None]).sum()
    return out.detach(), torch.autograd.grad(task, [x, *lstm.parameters()])


def _reference(lstm, x, h0, c0, masks):
    """The loss written out in float64, with the earlier steps' outputs held fixed."""
    with torch.no_grad():
        before = torch.cat((h0, lstm(x, (h0, c0))[0][:-1])).double()
    p = [value.detach().double().requires_grad_() for value in lstm.parameters()]
    z = F.linear(x.double(), p[0], p[2]) + F.linear(before, p[1], p[3])
    gates = torch.cat((z[..., :2 * UNITS], z[..., 3 * UNITS:]), -1)
    loss = COEF * (CLOSED_GATE_LOGIT - gates).clamp_min(0).square().sum(-1)[masks].mean()
    return loss, torch.autograd.grad(loss, p)


@pytest.mark.parametrize("device", DEVICES)
def test_backward_adds_the_losss_gradient_and_nothing_else(device):
    case = _case(device, shut=8.0)
    out, plain = _gradients(*case, coef=0.0)
    with_loss, total = _gradients(*case, coef=COEF)
    loss, expected = _reference(*case[:-1])
    assert loss > 0 and torch.equal(out, with_loss) and torch.equal(plain[0], total[0])
    for own, both, extra in zip(plain[1:], total[1:], expected):
        torch.testing.assert_close((both - own).double(), extra, rtol=2e-4, atol=2e-6)
    assert not expected[2][2 * UNITS:3 * UNITS].any()  # no candidate row


@pytest.mark.parametrize("device", DEVICES)
def test_open_gates_train_exactly_like_nn_lstm(device):
    case = _case(device, shut=0.0)
    for own, both in zip(_gradients(*case, coef=0.0)[1], _gradients(*case, coef=COEF)[1]):
        assert torch.equal(own, both)


@pytest.mark.parametrize("device", DEVICES)
def test_a_gate_shut_to_two_percent_is_free(device):
    """The bound is 0.01: gates between 0.01 and 0.05 are shut, and train exactly like nn.LSTM's."""
    assert CLOSED_GATE_LOGIT == pytest.approx(math.log(0.01 / 0.99))
    lstm, x, h0, c0, masks, weights = _case(device, shut=0.0)
    with torch.no_grad():
        for value in lstm.parameters():
            value.zero_()
        lstm.bias_ih_l0.fill_(math.log(0.02 / 0.98))
    case = (lstm, x, h0, c0, masks, weights)
    for own, both in zip(_gradients(*case, coef=0.0)[1], _gradients(*case, coef=COEF)[1]):
        assert torch.equal(own, both)

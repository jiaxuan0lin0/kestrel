"""The entity tokens' LSTMs in one computation (core/rl/model/token_memory.py) against nn.LSTM, one call per token, with the
closed-gate loss of recurrent._ClosedGateLoss: outputs, memories and every gradient, with episode ends inside the sequences."""
from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from manipulation.tasks.kestrel.core.rl.model import recurrent
from manipulation.tasks.kestrel.core.rl.model.recurrent import CLOSED_GATE_LOGIT, RecurrentPointNetModel, _ClosedGateLoss

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
STEPS, LANES, COEF = 16, 24, 0.01


class _Model(nn.Module):
    """The parts of the recurrent model that its tokens' memories use."""
    memory_per_token, recurrent_closed_gate_coef, minibatch_share = True, COEF, 1.0
    _run_lstm, _token_memories = RecurrentPointNetModel._run_lstm, RecurrentPointNetModel._token_memories

    def __init__(self, tokens: int, width: int) -> None:
        super().__init__()
        self.lstm = nn.ModuleList(nn.LSTM(width, width) for _ in range(tokens))
        self.memory_norm = nn.LayerNorm(width, bias=False)
        with torch.no_grad():
            for lstm in self.lstm:                                                # a few forget and output gates are shut
                lstm.bias_ih_l0[width:width + width // 8] -= 8.0
                lstm.bias_ih_l0[3 * width:3 * width + width // 8] -= 8.0


def _sequences():
    """Lanes of STEPS steps with ends inside: the trajectories' masks (STEPS, trajectories), the table of starts and the rows'
    (trajectory, step), lane by lane."""
    ends = torch.rand(STEPS, LANES) < 0.1
    ends[-1] = True
    lane_end, step_end = ends.T.nonzero(as_tuple=True)
    place = lane_end * STEPS + step_end
    lengths = torch.diff(place, prepend=torch.tensor([-1]))
    masks = torch.arange(STEPS)[:, None] < lengths
    trajectory, step = masks.T.nonzero(as_tuple=True)
    start = torch.where(step == 0, trajectory, -1).view(LANES, STEPS).T.to(torch.int32).contiguous()
    return masks, start, trajectory, step


def _reference(model, rows, state, masks, trajectory, step):
    """The rows' outputs of nn.LSTM, token by token, with the closed-gate loss."""
    outputs = []
    for index, lstm in enumerate(model.lstm):
        padded = rows.new_zeros(*masks.shape, rows.shape[-1]).index_put((step, trajectory), rows[:, index])
        h0, c0 = (value[index:index + 1].contiguous() for value in state)
        out = _ClosedGateLoss.apply(lstm(padded, (h0, c0))[0], lstm.weight_ih_l0, lstm.weight_hh_l0, lstm.bias_ih_l0,
                                    lstm.bias_hh_l0, padded.detach(), h0, masks, COEF)
        outputs.append(out[step, trajectory])
    return torch.stack(outputs, 1)


def _error(value, reference):
    return float((value - reference).norm() / reference.norm())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tokens", [11, 16])
def test_a_training_sequence_gives_nn_lstms_outputs_and_gradients(device, tokens):
    torch.manual_seed(tokens)
    width = 256 if device == "cuda" else 32
    model = _Model(tokens, width)
    masks, start, trajectory, step = _sequences()
    assert masks.shape[1] > LANES
    x, weights = torch.randn(2, STEPS * LANES, tokens, width).unbind()
    state = torch.randn(2, tokens, masks.shape[1], width)
    # A weight per step like a minibatch mean's: neither the loss's nor the gate cost's gradient hides the other.
    weights = weights / len(weights)
    model, masks, start, trajectory, step, x, weights, state = (
        value.to(device) for value in (model, masks, start, trajectory, step, x, weights, state))
    x.requires_grad_()
    parameters = dict(model.lstm.named_parameters())

    def results(out):
        gradients = torch.autograd.grad((out * weights).sum(), [x, *parameters.values()])
        assert len({gradient.data_ptr() for gradient in gradients}) == len(gradients)       # .grad is written in place
        return [out.detach(), *gradients]

    own = results(model._token_memories(x, start, tuple(state))[0])
    expected = results(_reference(model, x, state, masks, trajectory, step))
    names = ["output", "inputs", *parameters]
    # The same in float64: what TF32 products (CUDA) and fp32 ones (CPU) leave of the exact values, here and in nn.LSTM.
    double = _Model(tokens, width).to(device).double()
    double.load_state_dict(model.state_dict())
    exact_x = x.detach().double().requires_grad_()
    out = _reference(double, exact_x, state.double(), masks, trajectory, step)
    exact = [out.detach(), *torch.autograd.grad((out * weights.double()).sum(), [exact_x, *double.lstm.parameters()])]
    errors = {title: {name: _error(a.double(), b.double()) for name, a, b in zip(names, values, reference)}
              for title, values, reference in (("against nn.LSTM", own, expected), ("against float64", own, exact),
                                               ("nn.LSTM against float64", expected, exact))}
    print()
    for title, error in errors.items():
        worst = max(error, key=error.get)
        print(f"{device}, {tokens} tokens, {title}: output {error['output']:.1e}, largest {error[worst]:.1e} ({worst})")
    bound = 5e-4 if device == "cuda" else 5e-6
    assert max(errors["against nn.LSTM"].values()) < bound and max(errors["against float64"].values()) < bound


@pytest.mark.parametrize("device", DEVICES)
def test_the_gate_cost_moves_the_parameters_alone(device):
    torch.manual_seed(1)
    model = _Model(3, 32)
    masks, start, *_ = _sequences()
    x, state = torch.randn(STEPS * LANES, 3, 32), torch.randn(2, 3, masks.shape[1], 32)
    model, start, x, state = (value.to(device) for value in (model, start, x, state))
    x.requires_grad_()
    results = {}
    for coef in (COEF, 0.0):
        model.recurrent_closed_gate_coef = coef
        out = model._token_memories(x, start, tuple(state))[0]
        results[coef] = [out.detach(), *torch.autograd.grad(out.square().mean(), [x, *model.lstm.parameters()])]
    assert all(torch.equal(a, b) for a, b in zip(results[COEF][:2], results[0.0][:2]))
    for name, a, b in zip(dict(model.lstm.named_parameters()), results[COEF][2:], results[0.0][2:]):
        moved = (a - b).view(128, -1).norm(dim=1) / b.view(128, -1).norm(dim=1)
        assert float(moved[32:36].min()) > 0.1 and float(moved[96:100].min()) > 0.1, name               # the shut gates' rows
        assert not bool(moved[64:96].any()), name                                                       # the candidates' never


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("block", [None, 30])                                       # 30: 3 of the 7 lanes at a time, in a sequence 1
def test_single_steps_a_sequence_and_a_packed_replay_give_nn_lstms_memory(device, block, monkeypatch):
    if block is not None:
        monkeypatch.setattr(recurrent, "MEMORY_BLOCK_WIDTHS", block)
    torch.manual_seed(2)
    tokens, width, lanes, steps = 11, 256 if device == "cuda" else 32, 7, 20
    model = _Model(tokens, width).to(device)
    x, state = torch.randn(steps, lanes, tokens, width, device=device), tuple(torch.randn(2, tokens, lanes, width, device=device))
    lengths = torch.tensor([20, 17, 17, 9, 4, 1, 1])
    # On CUDA the products are TF32's, whose rounding (5e-4 from fp32) depends on the kernel, another one for a single lane.
    close = dict(rtol=0, atol=1e-5 if device == "cpu" else 5e-5 if block is None else 1e-3)
    with torch.inference_mode():
        out, (h, c) = model._run_lstm(x, state)
        _, (h_packed, c_packed) = model._run_lstm(pack_padded_sequence(x, lengths), state)
        # The rollout: step by step, each lane's memory after its last step kept.
        own, last = state, [value.clone() for value in state]
        for step in range(steps):
            one, own = model._run_lstm(x[step:step + 1], own)
            torch.testing.assert_close(one[0], out[step], **close)
            for value, kept in zip(own, last):
                kept[:, lengths.to(device) == step + 1] = value[:, lengths.to(device) == step + 1]
        rows = model.memory_norm(x)
        for index, lstm in enumerate(model.lstm):
            expected, (h_n, c_n) = lstm(rows[:, :, index], tuple(value[index:index + 1].contiguous() for value in state))
            torch.testing.assert_close(out[:, :, index], expected, **close)
            torch.testing.assert_close(h[index], h_n[0], **close)
            torch.testing.assert_close(c[index], c_n[0], **close)
        torch.testing.assert_close(h_packed, last[0], **close)
        torch.testing.assert_close(c_packed, last[1], **close)

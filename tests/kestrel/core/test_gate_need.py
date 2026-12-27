"""The gate-need log (core/rl/gate_need.py): dL/dq of every gate against autograd through an LSTM written out with an offset on
each gate, an unchanged update, the files and their reader."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from manipulation.tasks.kestrel.core.rl import gate_need, gate_need_files
from manipulation.tasks.kestrel.core.rl.episode_metrics import write_gate_need
from manipulation.tasks.kestrel.core.rl.gate_need import GateNeedLog
from manipulation.tasks.kestrel.core.rl.gate_need_files import GATES, MIN_LANES, compare, directions, read_pools, scalars
from manipulation.tasks.kestrel.core.rl.sequence_storage import split_and_pad_trajectories
from tests.kestrel.core.test_sapg_block_std_vector import _alg, _train

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
STEPS, LANES, INPUTS, UNITS = 16, 12, 7, 40


class _Role(nn.Module):
    """A role's sequence forward: the LSTM, then a head that is not linear."""

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(INPUTS, UNITS)
        self.head = nn.Linear(UNITS, 3)
        with torch.no_grad():
            self.lstm.bias_ih_l0.copy_(torch.linspace(-5.0, 1.5, 4 * UNITS)[torch.randperm(4 * UNITS)])
            self.lstm.weight_hh_l0.mul_(4.0)

    def forward(self, x, masks=None, hidden_state=None):
        return torch.tanh(self.head(self.lstm(x, hidden_state)[0]))


def _case(device):
    torch.manual_seed(0)
    models = {"actor": _Role().to(device), "critic": _Role().to(device)}
    dones = torch.zeros(STEPS, LANES, 1, dtype=torch.bool)
    dones[4, 1] = dones[2, 3] = dones[6, 3] = dones[0, 5] = dones[14, 8] = True        # resets inside the window
    x, masks = split_and_pad_trajectories(torch.randn(STEPS, LANES, INPUTS), dones)
    lane = [index for index in range(LANES) for _ in range(1 + int(dones[:-1, index].sum()))]
    assert masks.shape == (STEPS, len(lane)) and not masks.all()
    x = x + 9.0 * ~masks[..., None]                                                    # nothing may read the padding
    state = tuple(scale * torch.randn(1, len(lane), UNITS) for scale in (0.5, 2.0))
    return models, x.to(device), masks.to(device), tuple(value.to(device) for value in state), torch.tensor(lane)


def _backward(models, x, masks, state):
    weights = torch.linspace(-1.0, 1.0, 3, device=x.device)
    for scale, model in zip((1.0, -2.0), models.values()):
        model.zero_grad(set_to_none=True)
        out = model(x, masks=masks, hidden_state=state)
        (scale * (out * weights).square().sum(-1)[masks]).mean().backward()
    return [parameter.grad.clone() for model in models.values() for parameter in model.parameters()]


def _reference(model, scale, x, masks, state):
    """D and q (steps, trajectories, 3, units) in float64: autograd at an offset added to each gate."""
    lstm = model.lstm
    w_ih, w_hh, b_ih, b_hh = (value.detach().double() for value in lstm.parameters())
    offsets = torch.zeros(*masks.shape, 3, UNITS, dtype=torch.float64, device=x.device, requires_grad=True)
    h, c, x = state[0][0].double(), state[1][0].double(), x.double()
    outputs, gates = [], []
    for t in range(STEPS):
        z = (x[t] @ w_ih.T + h @ w_hh.T + b_ih + b_hh).unflatten(-1, (4, UNITS))
        q = torch.sigmoid(z[:, [0, 1, 3]]) + offsets[t]
        c = q[:, 1] * c + q[:, 0] * torch.tanh(z[:, 2])
        h = q[:, 2] * torch.tanh(c)
        outputs.append(h)
        gates.append(q.detach())
    out = torch.tanh(torch.stack(outputs) @ model.head.weight.double().T + model.head.bias.double())
    weights = torch.linspace(-1.0, 1.0, 3, device=x.device, dtype=torch.float64)
    (scale * (out * weights).square().sum(-1)[masks]).mean().backward()
    return offsets.grad, torch.stack(gates)


@pytest.mark.parametrize("device", DEVICES)
def test_the_sums_are_autograds_at_the_gate_values_and_the_gradients_stay_bitwise_the_same(device, monkeypatch):
    monkeypatch.setattr(gate_need, "CHUNK", 5)                                         # a lane's trajectories in two chunks
    models, x, masks, state, lane = _case(device)
    plain = _backward(models, x, masks, state)
    log = GateNeedLog(models, 3, device)
    log.update = 6
    seed, memory = torch.random.get_rng_state(), [value.clone() for value in state]
    log.begin()
    logged = _backward(models, x, masks, state)
    _backward(models, x + 1.0, masks, state)                                           # a later minibatch does not count
    log.end()
    log.finish(distributed=False)
    assert all(torch.equal(own, other) for own, other in zip(plain, logged))
    assert torch.equal(seed, torch.random.get_rng_state()) and all(map(torch.equal, memory, state))
    arrays = log.take()
    assert log.take() is None and log.update == 7
    for (role, model), scale in zip(models.items(), (1.0, -2.0)):
        at_gate, gates = _reference(model, scale, x, masks, state)
        valid, shut = masks[..., None, None], (gates < 0.05) & masks[..., None, None]
        per_lane = torch.zeros(LANES, 3, UNITS, dtype=torch.float64).index_add_(0, lane, (at_gate * shut).sum(0).cpu())
        seen = torch.zeros(LANES, 3, UNITS).index_add_(0, lane, shut.sum(0).float().cpu()) > 0
        steps = int(masks.sum())
        assert steps == STEPS * LANES == arrays[f"{role}_valid_steps"]
        assert 0.05 < shut.sum() / steps / 3 / UNITS < 0.6 and 0 < seen.sum() < seen.numel()
        deep, opened = (gates < 0.01) & valid, (gates > 0.10) & valid
        for name, expected in (("lanes", seen.sum(0)), ("shut", shut.sum((0, 1))), ("deep", deep.sum((0, 1))),
                               ("open", opened.sum((0, 1)))):
            assert np.array_equal(arrays[f"{role}_{name}"], expected.cpu().numpy()), name
        for name, expected in (("need_sum", per_lane.sum(0)), ("need_square", per_lane.square().sum(0)),
                               ("mean", (gates * valid).sum((0, 1)).cpu() / steps)):
            error = np.abs(arrays[f"{role}_{name}"] - expected.numpy()).max() / expected.abs().max().item()
            print(f"{device} {role} {name}: largest difference {error:.1e} of the largest value")
            assert error < (2e-6 if device == "cpu" else 1e-4), name


def test_an_update_is_bitwise_the_same_with_the_log_which_reads_the_first_minibatch_of_every_interval():
    results = []
    for interval in (0, 2):
        alg, layout = _alg(epochs=2, mini_batches=2, kl_schedule="epoch_mean", learning_rate=1e-4)
        if interval:
            alg.gate_need = GateNeedLog({"actor": alg.actor, "critic": alg.critic}, interval, "cpu")
        torch.manual_seed(11)
        taken = []
        for _ in range(2):
            losses = _train(alg, layout)["losses"]
            taken.append(alg.gate_need.take() if interval else None)
        state = [value for model in (alg.actor, alg.critic) for value in model.state_dict().values()]
        state += [value for entry in alg.optimizer.state.values() for value in entry.values() if torch.is_tensor(value)]
        results.append((state, losses, torch.random.get_rng_state(), taken))
    (state, losses, seed, _), (logged_state, logged_losses, logged_seed, taken) = results
    assert all(map(torch.equal, state, logged_state)) and torch.equal(seed, logged_seed)
    same = {name for name in losses if "time" not in name}
    assert set(losses) == set(logged_losses) and all(losses[name] == logged_losses[name] for name in same)
    arrays, skipped = taken
    assert skipped is None and arrays["actor_valid_steps"] == arrays["critic_valid_steps"] == 32 * 8 // 2
    assert np.abs(arrays["actor_mean"] - 0.5).max() < 0.5 and arrays["critic_open"].sum() > 0
    with pytest.raises(ValueError, match="interval"):
        GateNeedLog({"actor": alg.actor, "critic": alg.critic}, 0, "cpu")


def _arrays(need, lanes=100, shut=40):
    """Both roles alike; per unit the mean of d in standard errors, every lane's d = mean +- 1."""
    need = np.broadcast_to(np.asarray(need, dtype=np.float64), (len(GATES), len(need)))
    lanes = np.broadcast_to(np.asarray(lanes), need.shape)
    mean = need / np.sqrt(lanes - 1.0)
    one = {"lanes": lanes, "shut": np.broadcast_to(np.asarray(shut), need.shape), "deep": lanes * 0, "open": lanes,
           "need_sum": mean * lanes, "need_square": (mean * mean + 1.0) * lanes, "mean": need * 0 + 0.3}
    return {f"{role}_{name}": value for role in ("actor", "critic") for name, value in one.items()} | {
        f"{role}_valid_steps": np.int64(1000) for role in ("actor", "critic")}


def test_units_are_up_or_down_beyond_three_standard_errors_and_enough_lanes():
    need = [-3.1, -2.9, 3.1, 2.9, -9.0, 0.0]
    lanes = [100, 100, 100, 100, MIN_LANES - 1, 100]
    arrays = _arrays(need, lanes, shut=[40, 10, 20, 10, 20, 0])
    side = directions(*(arrays[f"actor_{name}"] for name in ("lanes", "need_sum", "need_square")))
    assert side.tolist() == [[1, 0, -1, 0, 0, 0]] * 3
    values = scalars(arrays)
    assert values["GateNeed/units_up/critic_forget"] == values["GateNeed/units_down/actor_output"] == 1.0
    assert values["GateNeed/shut_share_up/actor_input"] == pytest.approx(0.4)
    assert values["GateNeed/shut_share_down/actor_input"] == pytest.approx(0.2) and len(values) == 24
    assert directions([0, 100], [0.0, 0.0], [0.0, 0.0]).tolist() == [0, 0]


def test_the_reader_pools_the_written_files_and_follows_the_units_that_were_up(tmp_path, capsys, monkeypatch):
    written = []
    logger = SimpleNamespace(log_dir=tmp_path, writer=SimpleNamespace(add_scalar=lambda *entry: written.append(entry)))
    # Each file alone shows nothing (2.5 standard errors); two together show 3.5.
    first, second = _arrays([-2.5, -2.5, -2.5, 2.5]), _arrays([-2.5, 0.0, -2.5, 2.5], shut=[20, 20, 40, 60])
    for update, arrays in ((0, first), (50, first), (100, second), (150, second), (200, second)):
        write_gate_need(logger, arrays, update)
    assert len(written) == 5 * 24 and all(value == 0.0 for tag, value, _ in written if "units" in tag)
    pools = read_pools(tmp_path, 2)
    assert [pool["updates"] for pool in pools] == [(0, 50), (100, 150)]
    assert pools[0]["actor_shut"][0].tolist() == [80.0] * 4 and pools[0]["actor_mean"][1, 0] == pytest.approx(0.3)
    line = compare(pools[1], pools[0], "critic", 1)
    assert (line["up"], line["down"], line["shut"]) == (2, 1, pytest.approx(0.035))
    assert [line[name] for name in ("fell", "still_up", "still_up_not_fallen")] == pytest.approx([2 / 3, 2 / 3, 1 / 3])
    monkeypatch.setattr("sys.argv", ["gate_need_files.py", str(tmp_path), "--pool", "2"])
    gate_need_files.main()
    assert capsys.readouterr().out.count("100-150") == 6

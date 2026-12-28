"""The gate-need log (agent.gate_need_interval; 12-25): does the training loss want a nearly shut LSTM gate open?

A gate q = sigmoid(z) near 0 hardly moves whatever the loss wants, so the gradient at z does not tell "right to be shut" from
"cannot open". The gradient at the gate's value does: D = dL/dq, with L the loss of PPO's backward pass. Every
``interval``-th update, in the first minibatch of the first epoch (in all its parts under agent.micro_batches: L is the whole
minibatch's loss there too), a hook on nn.LSTM's output takes dL/dh_t as the backward
pass hands it over and runs the cell's adjoint back through the window, hbar and cbar with the later steps' parts:

    hbar_t = dL/dh_t + W_hh^T dL/dz_{t+1},    cbar_t = f_{t+1} cbar_{t+1} + hbar_t o_t (1 - tanh(c_t)^2)
    D_input = cbar_t tanh(z_g),    D_forget = cbar_t c_{t-1},    D_output = hbar_t tanh(c_t)

A padded trajectory starts from its own saved memory and its padding has neither gradient nor count, as in the model's
sequence forward; the trajectories an episode's end splits a lane's window into are summed again per lane. The arrays kept and
their file: gate_need_files.py.

Read only: the hook returns nothing and works on its own copies, so the update's gradients, parameters and random states are
bitwise the same with and without it. The arrays stay on the device; ``finish`` sums them over the ranks in one all_reduce of
a fixed layout, and only the rank that writes copies them to the host (``take``, called by the logger's report)."""
from __future__ import annotations

import torch
import warp as wp
from torch import nn

from ..kernels.launch import KernelLaunch
from .gate_need_files import COUNTS, DEEP, GATES, OPEN, ROLES, SHUT
from .model.recurrent import memories

wp.init()
wp.set_module_options({"enable_backward": False})

CHUNK = 512             # trajectories measured at a time: the memory peak beside the backward pass's own
# The arrays per gate and unit, in the order of the reduced tensor.
FIELDS = (*COUNTS, "need_sum", "need_square", "mean")


@wp.func
def _sigmoid(z: wp.float32) -> wp.float32:
    return 1.0 / (1.0 + wp.exp(-z))


@wp.kernel
def _cells(steps: int, units: int, logits: wp.array3d(dtype=wp.float32), start: wp.array2d(dtype=wp.float32),
           cells: wp.array3d(dtype=wp.float32)):
    """The cells c_t of every trajectory, which nn.LSTM does not return."""
    lane, unit = wp.tid()
    c = start[lane, unit]
    for t in range(steps):
        c = (_sigmoid(logits[t, lane, units + unit]) * c
             + _sigmoid(logits[t, lane, unit]) * wp.tanh(logits[t, lane, 2 * units + unit]))
        cells[t, lane, unit] = c


@wp.func
def _count(q: wp.float32, d: wp.float32, lane: int, column: int, need: wp.array2d(dtype=wp.float32),
           gates: wp.array2d(dtype=wp.float32), counts: wp.array2d(dtype=wp.int32)):
    """One valid step of one gate: a lane's window has at most 16, so the three counts share an int (8 bits each)."""
    gates[lane, column] = gates[lane, column] + q
    if q < SHUT:
        need[lane, column] = need[lane, column] + d
        counts[lane, column] = counts[lane, column] + 1
        if q < DEEP:
            counts[lane, column] = counts[lane, column] + 256
    elif q > OPEN:
        counts[lane, column] = counts[lane, column] + 65536


@wp.kernel
def _adjoint(t: int, units: int, start: wp.array2d(dtype=wp.float32), cells: wp.array3d(dtype=wp.float32),
             valid: wp.array2d(dtype=wp.bool), hidden_grad: wp.array2d(dtype=wp.float32),
             carry: wp.array2d(dtype=wp.float32), logits: wp.array3d(dtype=wp.float32), need: wp.array2d(dtype=wp.float32),
             gates: wp.array2d(dtype=wp.float32), counts: wp.array2d(dtype=wp.int32)):
    """Step t from hbar_t and f_{t+1} cbar_{t+1} (``carry``): D into the sums; dL/dz_t replaces z_t in ``logits``."""
    lane, unit = wp.tid()
    i, f = _sigmoid(logits[t, lane, unit]), _sigmoid(logits[t, lane, units + unit])
    candidate, o = wp.tanh(logits[t, lane, 2 * units + unit]), _sigmoid(logits[t, lane, 3 * units + unit])
    before = start[lane, unit]
    if t > 0:
        before = cells[t - 1, lane, unit]
    squashed, at_hidden = wp.tanh(cells[t, lane, unit]), hidden_grad[lane, unit]
    at_cell = carry[lane, unit] + at_hidden * o * (1.0 - squashed * squashed)
    carry[lane, unit] = at_cell * f
    at_input, at_forget, at_output = at_cell * candidate, at_cell * before, at_hidden * squashed
    logits[t, lane, unit] = at_input * i * (1.0 - i)
    logits[t, lane, units + unit] = at_forget * f * (1.0 - f)
    logits[t, lane, 2 * units + unit] = at_cell * i * (1.0 - candidate * candidate)
    logits[t, lane, 3 * units + unit] = at_output * o * (1.0 - o)
    if valid[t, lane]:
        _count(i, at_input, lane, unit, need, gates, counts)
        _count(f, at_forget, lane, units + unit, need, gates, counts)
        _count(o, at_output, lane, 2 * units + unit, need, gates, counts)


class GateNeedLog:
    """``begin(parts)`` before an update's epochs, ``end()`` after them, ``finish(distributed)`` on every rank after ``end``,
    ``take()`` on the rank that writes. ``update`` is the number of the next update; the runner sets it when training
    starts."""

    def __init__(self, models: dict[str, nn.Module], interval: int, device) -> None:
        if type(interval) is not int or interval < 1:
            raise ValueError(f"The gate-need log's interval must be a positive integer; got {interval!r}")
        # A role's LSTMs, one or one per entity token; their units stand side by side in its arrays.
        self.models = {role: models[role] for role in ROLES if memories(models[role])}
        if not self.models:
            raise ValueError("The gate-need log needs an actor or a critic with an nn.LSTM")
        self.units = {role: sum(lstm.hidden_size for lstm in memories(model)) for role, model in self.models.items()}
        self.interval, self.device, self.update = interval, torch.device(device), 0
        self._cells, self._adjoint = KernelLaunch(_cells, self.device), KernelLaunch(_adjoint, self.device)
        self._handles, self._watching, self._masks, self._pending = [], {}, {}, {}
        self._sums: dict[str, torch.Tensor] | None = None
        self._reduced: torch.Tensor | None = None

    def begin(self, parts: int = 1) -> None:
        """``parts``: the forward passes of a minibatch."""
        self._reduced = None
        if self.update % self.interval:
            return
        # Per role its valid steps, then FIELDS x gates x units: the same layout on every rank, whatever it measures.
        self._sums = {role: torch.zeros(1 + len(FIELDS) * len(GATES) * units, dtype=torch.float64, device=self.device)
                      for role, units in self.units.items()}
        self._pending = {role: dict.fromkeys(memories(model), parts) for role, model in self.models.items()}
        for role, model in self.models.items():
            self._handles.append(model.register_forward_pre_hook(self._keep_masks(role), with_kwargs=True))
            first = 0
            for lstm in memories(model):
                self._watching[lstm] = lstm.register_forward_hook(self._watch(role, first))
                first += lstm.hidden_size

    def end(self) -> None:
        for handle in (*self._handles, *self._watching.values()):
            handle.remove()
        self._handles, self._watching, self._masks, self._pending = [], {}, {}, {}
        self.update += 1

    def finish(self, distributed: bool) -> None:
        if self._sums is None:
            return
        self._reduced, self._sums = torch.cat(list(self._sums.values())), None
        if distributed:
            torch.distributed.all_reduce(self._reduced, op=torch.distributed.ReduceOp.SUM)

    def take(self) -> dict | None:
        """The last update's arrays on the host (gate_need_files.py), or None when it was not logged; the one transfer."""
        if self._reduced is None:
            return None
        values, self._reduced = self._reduced.cpu().numpy(), None
        arrays, start = {}, 0
        for role, units in self.units.items():
            stop = start + 1 + len(FIELDS) * len(GATES) * units
            steps, table = values[start], values[start + 1:stop].reshape(len(FIELDS), len(GATES), units)
            arrays[f"{role}_valid_steps"] = steps.astype("int64")
            for name, rows in zip(FIELDS, table):
                if name == "mean":
                    rows = rows / max(steps, 1.0)
                arrays[f"{role}_{name}"] = rows.astype("int32" if name in COUNTS else "float32")
            start = stop
        return arrays

    def _keep_masks(self, role: str):
        def hook(module, args, kwargs):
            if any(self._pending[role].values()):
                self._masks[role] = kwargs.get("masks", args[1] if len(args) > 1 else None)
        return hook

    def _watch(self, role: str, first: int):
        """On an LSTM's first sequence forward that trains: the output's gradient, when the backward pass reaches it, goes to
        ``_measure``. ``first``: the LSTM's first unit in the role's arrays."""
        def hook(module, args, output):
            masks, out = self._masks.get(role), output[0]
            if (not self._pending[role][module] or masks is None or not out.requires_grad
                    or tuple(out.shape[:2]) != tuple(masks.shape)):
                return
            self._pending[role][module] -= 1
            if not self._pending[role][module]:
                self._watching.pop(module).remove()                  # the update's other sequences are not shown to it
            features, (h0, c0), hidden = args[0].detach(), (value.detach() for value in args[1]), out.detach()
            out.register_hook(lambda at_out: self._measure(role, first, module, features, h0[0], c0[0], hidden, masks, at_out))
        return hook

    @torch.no_grad()
    def _measure(self, role: str, first: int, lstm: nn.LSTM, features, h0, c0, hidden, masks, at_out) -> None:
        steps, count, units = hidden.shape
        # The trajectories come lane by lane and a lane's lengths add up to ``steps``: how many steps lie before a trajectory
        # gives its lane (there are at most as many lanes as trajectories; the rows beyond stay empty).
        lengths = masks.sum(0)
        lane = (lengths.cumsum(0) - lengths) // steps
        need = torch.zeros(count, len(GATES) * units, dtype=torch.float32, device=hidden.device)
        counts, total = torch.zeros_like(need, dtype=torch.int32), torch.zeros_like(need[0], dtype=torch.float64)
        for start in range(0, count, CHUNK):
            part = slice(start, start + CHUNK)
            sums = self._adjoint_sums(lstm, *(value[:, part].contiguous() for value in (
                features, hidden, masks.to(torch.bool), at_out)), h0[part].contiguous(), c0[part].contiguous())
            need.index_add_(0, lane[part], sums[0])
            counts.index_add_(0, lane[part], sums[1])
            total += sums[2].sum(0, dtype=torch.float64)
        shut = counts & 0xff
        table = (shut > 0, shut, (counts >> 8) & 0xff, counts >> 16, need, need.square())
        if first == 0:
            self._sums[role][0] += lengths.sum()            # the same steps for every LSTM of the role
        rows = self._sums[role][1:].view(len(FIELDS), len(GATES), self.units[role])
        rows[..., first:first + units] += torch.stack([*(value.sum(0, dtype=torch.float64) for value in table), total]).view(
            len(FIELDS), len(GATES), units)

    def _adjoint_sums(self, lstm, features, hidden, valid, at_out, h0, c0):
        """Per trajectory, gate and unit: the sum of D over the shut valid steps, the packed counts and the sum of q."""
        steps, lanes, units = hidden.shape
        w_ih, w_hh = lstm.weight_ih_l0.detach(), lstm.weight_hh_l0.detach()
        logits = torch.addmm(lstm.bias_ih_l0 + lstm.bias_hh_l0, features.view(steps * lanes, -1), w_ih.t())
        logits[:lanes].addmm_(h0, w_hh.t())
        logits[lanes:].addmm_(hidden[:-1].view(-1, units), w_hh.t())
        logits, cells = logits.view(steps, lanes, 4 * units), torch.empty_like(hidden)
        self._cells((lanes, units), [steps, units, logits, c0, cells])
        carry, need = torch.zeros_like(c0), torch.zeros(lanes, len(GATES) * units, dtype=torch.float32, device=hidden.device)
        gates, counts = torch.zeros_like(need), torch.zeros_like(need, dtype=torch.int32)
        for t in range(steps - 1, -1, -1):
            at_hidden = at_out[t] if t == steps - 1 else torch.addmm(at_out[t], logits[t + 1], w_hh)
            self._adjoint((lanes, units), [t, units, c0, cells, valid, at_hidden, carry, logits, need, gates, counts])
        return need, counts, gates


__all__ = ["FIELDS", "GateNeedLog"]

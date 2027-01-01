"""PPO's fused inputs -> LSTM -> mean/std or value heads (the LSTM line, exp/aot-contact81-20261031
experiments/aot_contact81_r1only_r16e2/recurrent_model.py, on the current model).

The LSTM reads the fused observation (core/rl/model/model.py: the normalized policy columns and the raw tail groups,
the frozen object shape and the actor's hand-object geometry among them). Its output h_t through a LayerNorm with an
elementwise affine (recurrent_output_layer_norm; rl_games' recurrent ``layer_norm: True``, the DeXtreme / DexPBT / SAPG
lineage; the carried memory h, c stays the LSTM's own), then - with recurrent_inputs_to_heads - this step's fused
observation itself, the bypass groups (inputs that skip the recurrence: Kestrel's critic-only contact memory) and, under
SAPG (core/rl/sapg.py), the policy block embedding form the heads' input. The actor and the critic each append their own
block table after the recurrence, so the encoder and the memory are shared by every block and depend on the observation
history only: every lane carries one memory stream, and a continuation-pool frame restored into a lane of any block
carries exactly the memory that block would have.

Without recurrent_inputs_to_heads the heads see the present only through h_t. h_t = o * tanh(f * c + i * g): units that hand on
this step's values must drop what they held, so their forget gates close, and only the others remember. With it the present
reaches the heads as it is, and the memory is free for the past (the feed-forward branch beside the LSTM of arXiv 1710.06537,
the shortcut of arXiv 2110.05038).

A memory per entity token (entity_tokens.py, memory "each"): the first half of the tokens' layers, then every token its own LSTM as
wide as the token, which reads the token through one LayerNorm shared by all, then the second half of the layers, whose output is
the heads' input in the place of h_t. The state is (tokens, lanes, width) h and c, where it is (1, lanes, hidden) with one LSTM.
With recurrent_inputs_to_heads the tokens also go around their memories, x + LSTM(norm(x)); without it the second half sees the
present only through the memories. With the tokens' ``fusion`` a gated MLP joins x and the memory's output instead, in either
case. The nn.LSTM modules hold the parameters; token_memory.py computes them all at once.

The closed-gate loss (recurrent_closed_gate_coef; 12-25) keeps a shut gate able to open again. A gate sigmoid(z) far below 0
passes no gradient, so one that noise has shut stays shut. The bound leaves a gate free to shut: with 0.05 the pull, on weights
and biases that all of a unit's steps share, let no unit stay shut (measured 12-25), and without the loss it is the gates
below 0.01 that hardly reopen. In training sequences every input, forget and output gate
with sigmoid(z) < CLOSED_GATE costs coef * relu(CLOSED_GATE_LOGIT - z)^2 (summed over the gates, averaged over the valid
steps): its gradient at z is the task's plus a pull proportional to how far z lies below the bound, whatever the other gates
do, and none above it. With a memory per token it is the sum over the tokens' LSTMs. The cell stays nn.LSTM's. (Precedents: the
saturation cost on the gates of arXiv 1702.08727; the loss on an actor's pre-tanh outputs of arXiv 1707.01495, appendix A; our
bounds loss on the policy mean.)
"""
from __future__ import annotations

import math

import torch
from tensordict import TensorDict
from torch import Tensor, nn
from torch.nn.utils.rnn import PackedSequence, pad_packed_sequence

from ..sequence_storage import SEQUENCE_LENGTH, unpad, valid_rows
from .model import GoalConditionedPointNetModel
from .token_memory import CONTINUE, HOLD, TokenMemory

RECURRENT_KIND = "fused_inputs_lstm_before_heads"
TOKEN_RECURRENT_KIND = "entity_tokens_one_lstm_each_between_two_halves_of_the_layers_before_heads"
CLOSED_GATE = 0.01
CLOSED_GATE_LOGIT = math.log(CLOSED_GATE / (1.0 - CLOSED_GATE))
# The tokens' memories without a gradient run in blocks of lanes that take this many times the width per token: 2,048 lanes of one step.
MEMORY_BLOCK_WIDTHS = 20480


def memories(model) -> list[nn.LSTM]:
    """The LSTMs of a model: its one, one per entity token, or none."""
    lstm = getattr(model, "lstm", None)
    return [lstm] if isinstance(lstm, nn.LSTM) else list(lstm) if isinstance(lstm, nn.ModuleList) else []


class _ClosedGateLoss(torch.autograd.Function):
    """The LSTM's output unchanged; backward adds the closed-gate loss's gradient to the LSTM's own weights and biases (not
    to its inputs or earlier steps)."""

    @staticmethod
    def forward(ctx, out, w_ih, w_hh, b_ih, b_hh, inputs, h0, masks, coef):
        ctx.save_for_backward(out, w_ih, w_hh, b_ih, b_hh, inputs, h0, masks)
        ctx.coef = coef
        return out.view_as(out)

    @staticmethod
    def backward(ctx, at_out):
        out, w_ih, w_hh, b_ih, b_hh, inputs, h0, masks = ctx.saved_tensors
        units = out.shape[-1]
        before = torch.cat((h0, out[:-1])).flatten(0, 1)
        inputs, valid = inputs.flatten(0, 1), masks.reshape(-1, 1)
        scale = -2.0 * ctx.coef / valid.sum()
        grads = [torch.zeros_like(value) for value in (w_ih, w_hh, b_ih, b_hh)]
        # nn.LSTM's rows: input gate, forget gate, candidate, output gate.
        for rows in (slice(0, 2 * units), slice(3 * units, 4 * units)):
            z = torch.addmm(b_ih[rows] + b_hh[rows], inputs, w_ih[rows].t())
            z.addmm_(before, w_hh[rows].t())
            at_z = (CLOSED_GATE_LOGIT - z).clamp_min_(0.0).mul_(valid).mul_(scale).t()
            torch.mm(at_z, inputs, out=grads[0][rows])
            torch.mm(at_z, before, out=grads[1][rows])
            grads[2][rows] = at_z.sum(1)
        grads[3].copy_(grads[2])
        return (at_out, *grads, None, None, None, None)


class RecurrentPointNetModel(GoalConditionedPointNetModel):
    is_recurrent = True

    def __init__(self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str, output_dim: int, *,
                 recurrent_hidden_size: int = 1024, recurrent_num_layers: int = 1,
                 recurrent_sequence_length: int = SEQUENCE_LENGTH, recurrent_bypass_groups=(),
                 recurrent_output_layer_norm: bool = True, recurrent_inputs_to_heads: bool = False,
                 recurrent_closed_gate_coef: float = 0.0, **kwargs) -> None:
        if type(recurrent_hidden_size) is not int or recurrent_hidden_size < 1:
            raise ValueError("recurrent_hidden_size must be a positive integer")
        if recurrent_num_layers != 1 or recurrent_sequence_length != SEQUENCE_LENGTH:
            raise ValueError(f"The recurrent model uses one LSTM layer and {SEQUENCE_LENGTH}-step TBPTT")
        if kwargs.get("exploration_scale_group") is not None:
            raise ValueError("The recurrent model does not implement episode exploration scaling")
        groups = list(obs_groups[obs_set])
        bypass = tuple(recurrent_bypass_groups)
        if len(set(bypass)) != len(bypass) or any(
                group not in groups or group in (kwargs.get("policy_group", "policy"), "feedforward_command",
                                                 kwargs.get("policy_block_group"))
                for group in bypass):
            raise ValueError(f"Recurrent bypass groups {bypass} must be distinct non-policy groups of {groups}")
        if any(obs[group].ndim != 2 for group in bypass):
            raise ValueError("Recurrent bypass groups must be two-dimensional")
        self.recurrent_hidden_size = recurrent_hidden_size
        self.recurrent_num_layers = recurrent_num_layers
        self.recurrent_sequence_length = recurrent_sequence_length
        self.recurrent_bypass_groups = bypass
        self.recurrent_bypass_dim = sum(int(obs[group].shape[-1]) for group in bypass)
        self.recurrent_output_layer_norm = recurrent_output_layer_norm
        self.recurrent_inputs_to_heads = recurrent_inputs_to_heads
        if not 0.0 <= recurrent_closed_gate_coef < math.inf:
            raise ValueError("recurrent_closed_gate_coef must be finite and non-negative")
        self.recurrent_closed_gate_coef = float(recurrent_closed_gate_coef)
        # The base sees only the recurrence's inputs (and strips the block group itself).
        super().__init__(obs, {**obs_groups, obs_set: [group for group in groups if group not in bypass]}, obs_set,
                         output_dim, **kwargs)
        # Every group this model reads, including the bypass groups (the actor's input allowlist).
        self.obs_groups = groups
        # The present sequence forward's share of its minibatch's rows (KestrelPPO._accumulated_update): the closed-gate loss is
        # a mean over the minibatch.
        self.minibatch_share = 1.0
        # Live episode memory of the training lanes: never a parameter or a checkpoint buffer.
        self._memory: tuple[Tensor, Tensor] | None = None

    # -- construction ------------------------------------------------------------------------------------------------
    @property
    def memory_per_token(self) -> bool:
        return self.entity_tokens_config is not None and self.entity_tokens_config["memory"] == "each"

    @property
    def recurrent_output_dim(self) -> int:
        """The width of the heads' leading input: h_t, or the entity tokens' output behind their memories."""
        return self.entity_tokens_config["output"] if self.memory_per_token else self.recurrent_hidden_size

    @property
    def memory_shape(self) -> tuple[int, int]:
        """(memories, hidden) of a lane's h and of its c."""
        return (len(self.lstm) if self.memory_per_token else self.recurrent_num_layers), self.recurrent_hidden_size

    def _build_trunk(self) -> None:
        width = self.recurrent_hidden_size
        if self.memory_per_token:
            from .entity_tokens import token_columns

            self.lstm = nn.ModuleList(nn.LSTM(width, width) for _ in token_columns(self))
            self.memory_norm = nn.LayerNorm(width, bias=False)
        else:
            self.lstm = nn.LSTM(self._fused_dim(), width, self.recurrent_num_layers)
        # The heads read LayerNorm(h_t) (12-09). Its construction draws no random numbers (weight 1, bias 0), so every
        # other parameter's draw is the same with and without it.
        self.recurrent_output_norm = nn.LayerNorm(self.recurrent_output_dim) if self.recurrent_output_layer_norm else None

    def _fused_input_weight(self) -> Tensor | None:
        # Contact starts the inactive context columns neutral; with recurrence they belong to the LSTM input. None with a memory
        # per token: the tokens' maps hold the columns token by token.
        return None if self.memory_per_token else self.lstm.weight_ih_l0

    def _get_latent_dim(self) -> int:
        inputs = self._fused_dim() if self.recurrent_inputs_to_heads and not self.memory_per_token else 0
        return self.recurrent_output_dim + inputs + self.recurrent_bypass_dim + self.policy_block_embedding_dim

    def _fused_groups(self) -> list[str]:
        return [group for group in super()._fused_groups() if group not in self.recurrent_bypass_groups]

    def recurrent_contract(self) -> dict:
        # The actor's std vectors read no input; the critic has no std.
        contract = {"kind": TOKEN_RECURRENT_KIND if self.memory_per_token else RECURRENT_KIND,
                    "hidden_size": self.recurrent_hidden_size,
                    "layers": self.recurrent_num_layers, "tbptt_steps": self.recurrent_sequence_length,
                    "bypass_groups": list(self.recurrent_bypass_groups),
                    "inputs_to_heads": self.recurrent_inputs_to_heads,
                    "std": "none_state_independent_block_vector" if self.conditional_std_enabled else None,
                    "output_norm": None if self.recurrent_output_norm is None else "layer_norm_affine",
                    "closed_gate_loss": {"coef": self.recurrent_closed_gate_coef, "gate": CLOSED_GATE},
                    "mlp_head": self.head_contract()}
        if self.memory_per_token:
            from .entity_tokens import token_columns

            contract["memories"] = list(token_columns(self))
        if self.policy_block_group is not None:
            contract["policy_block_embedding"] = "after_recurrence"
        return contract

    # -- memory --------------------------------------------------------------------------------------------------------
    def initial_state(self, count: int) -> tuple[Tensor, Tensor]:
        """Zero memory, (memories, count, hidden) h and c."""
        like = next(self.lstm.parameters())
        layers, hidden = self.memory_shape
        return tuple(torch.zeros(layers, count, hidden, dtype=like.dtype, device=like.device) for _ in range(2))

    def ensure_memory(self, count: int) -> None:
        if self._memory is None:
            self._memory = self.initial_state(count)
        elif self._memory[0].shape[1] != count:
            raise ValueError("Recurrent lane count changed without an explicit memory reset")

    def get_hidden_state(self) -> tuple[Tensor, Tensor] | None:
        return self._memory

    def set_hidden_state(self, state) -> None:
        layers, hidden = self.memory_shape
        if (len(state) != 2 or state[0].shape != state[1].shape or state[0].ndim != 3
                or state[0].shape[0] != layers or state[0].shape[2] != hidden):
            raise ValueError(f"Invalid LSTM hidden/cell state shape: expected ({layers}, lanes, {hidden})")
        self._memory = tuple(state)

    def reset(self, dones: Tensor | None = None, hidden_state=None) -> None:
        if hidden_state is not None:
            if dones is not None:
                raise ValueError("Use restore_memory for selected lanes")
            self.set_hidden_state(hidden_state)
        elif self._memory is None:
            return
        elif dones is None:
            self._memory = self.initial_state(self._memory[0].shape[1])
        else:
            keep = ~dones.reshape(1, -1, 1).bool()
            self._memory = tuple(torch.where(keep, value, 0.0) for value in self._memory)

    def detach_hidden_state(self, dones: Tensor | None = None) -> None:
        if self._memory is not None:
            self._memory = tuple(value.detach() for value in self._memory)

    @torch.no_grad()
    def restore_memory(self, ids: Tensor, state) -> None:
        """Install (memories, len(ids), hidden) h and c into the lanes ``ids``."""
        layers, hidden = self.memory_shape
        if len(state) != 2 or any(value.shape != (layers, len(ids), hidden) for value in state):
            raise ValueError("Restored memory must hold the h and c of the selected lanes")
        # Copy-on-write: stored rollout starting states must not alias a later reset or restore.
        current = tuple(value.clone() for value in self._memory)
        for destination, source in zip(current, state):
            destination[:, ids] = source.detach().to(destination)
        self._memory = current

    # -- forward -------------------------------------------------------------------------------------------------------
    def _features(self, obs: TensorDict) -> Tensor:
        shape = tuple(obs.batch_size)
        rows = obs.reshape(-1)
        fused = self._fused_features(rows, self._target_geometry(rows))
        return fused.reshape(*shape, fused.shape[-1])

    @staticmethod
    def _run(lstm: nn.LSTM, features, state):
        # An actor run in eval() with gradients enabled still needs cuDNN's backward workspace. A single LSTM layer
        # without dropout has identical train/eval equations.
        training = lstm.training
        lstm.training = training or torch.is_grad_enabled()
        try:
            return lstm(features, state)
        finally:
            lstm.training = training

    def _run_lstm(self, features, state):
        """The memories over sequences of memory_inputs' rows (steps, lanes, ...), or of packed ones, from ``state``: the output
        (None of packed tokens) and the state after it."""
        if not self.memory_per_token:
            return self._run(self.lstm, features, state)
        packed = isinstance(features, PackedSequence)
        rows, lengths = pad_packed_sequence(features) if packed else (features, None)
        steps, lanes = rows.shape[:2]
        start = torch.full((steps, lanes), CONTINUE, dtype=torch.int32, device=rows.device)
        start[0] = torch.arange(lanes, device=rows.device)
        if packed:
            start.masked_fill_(torch.arange(steps, device=rows.device)[:, None] >= lengths.to(rows.device), HOLD)
        out, *after = self._token_memories(self.memory_norm(rows.transpose(0, 1).flatten(0, 1)), start, state)
        return None if packed else out.view(lanes, steps, *out.shape[1:]).transpose(0, 1), tuple(after)

    def _token_memories(self, rows: Tensor, start: Tensor, state) -> tuple[Tensor, Tensor, Tensor]:
        """token_memory.TokenMemory of the normalized tokens ``rows`` (lanes x steps, tokens, width). Without a gradient (acting,
        a restore's replay) in blocks of lanes, of which TokenMemory holds (3 steps + 7) x width floats per token: at width 512
        with 16 tokens 2.5 GB for 8,192 acting lanes at once."""
        w_ih, w_hh, b_ih, b_hh = (torch.stack([getattr(lstm, name) for lstm in self.lstm])
                                  for name in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"))
        weight, (steps, lanes) = torch.cat((w_ih, w_hh), -1), start.shape
        block = lanes if torch.is_grad_enabled() else max(MEMORY_BLOCK_WIDTHS // (3 * steps + 7), 1)

        def run(rows, start):
            return TokenMemory.apply(rows, weight, b_ih, b_hh, *state, start, CLOSED_GATE_LOGIT,
                                     self.recurrent_closed_gate_coef * self.minibatch_share)

        if lanes <= block:
            return run(rows, start)
        out = torch.empty_like(rows)
        h, c = (rows.new_empty(rows.shape[1], lanes, rows.shape[2]) for _ in range(2))
        for first in range(0, lanes, block):
            lane = slice(first, first + block)
            out[first * steps:(first + block) * steps], h[:, lane], c[:, lane] = run(
                rows[first * steps:(first + block) * steps], start[:, lane].contiguous())
        return out, h, c

    def _closed_gate_loss(self, lstm: nn.LSTM, out: Tensor, inputs: Tensor, h0: Tensor, masks: Tensor) -> Tensor:
        if not self.recurrent_closed_gate_coef or not out.requires_grad:
            return out
        return _ClosedGateLoss.apply(out, lstm.weight_ih_l0, lstm.weight_hh_l0, lstm.bias_ih_l0, lstm.bias_hh_l0,
                                     inputs.detach(), h0, masks, self.recurrent_closed_gate_coef * self.minibatch_share)

    def _recurrent_output(self, out: Tensor) -> Tensor:
        """The heads' view of the LSTM output h_t: LayerNorm(h_t), or h_t itself without the norm. The memory carried to
        the next step (h, c) is never normalized."""
        return out if self.recurrent_output_norm is None else self.recurrent_output_norm(out)

    def _head_latent(self, hidden: Tensor, inputs: Tensor, obs: TensorDict) -> Tensor:
        """The heads' input: h_t (``hidden``) or the entity tokens' output behind their memories, with recurrent_inputs_to_heads
        the one LSTM's own input x_t (``inputs``, with its gradient), the bypass groups and the block embedding."""
        parts = [hidden]
        if inputs is not None:
            parts.append(inputs.to(hidden))
        parts += [obs[group].detach().to(hidden) for group in self.recurrent_bypass_groups]
        if self.block_embedding is not None:
            parts.append(self.block_embedding[self._policy_block_ids(obs)].to(hidden))
        return torch.cat(parts, -1) if len(parts) > 1 else hidden

    def _head_observations(self, obs: TensorDict, masks: Tensor) -> TensorDict:
        """The groups the heads read, unpadded to (steps, lanes) like the recurrent output."""
        keys = list(self.recurrent_bypass_groups)
        if self.policy_block_group is not None:
            keys.append(self.policy_block_group)
        steps = valid_rows(masks)
        values = {key: unpad(obs[key], steps, len(masks)) for key in keys}
        lanes = steps[0].numel() // len(masks)
        return TensorDict(values, batch_size=[len(masks), lanes], device=masks.device)

    def _target_geometry(self, obs: TensorDict) -> Tensor | None:
        """The target hand's geometry that the surface tokens read, (..., 272); None without them."""
        return None if self.target_geometry_group is None else obs[self.target_geometry_group]

    def memory_inputs(self, rows: TensorDict, target: Tensor | None = None, group: Tensor | None = None) -> Tensor:
        """What the memories read of independent rows, _run_lstm's features: the fused inputs, or every token behind the first half
        of the layers (M, tokens, width). ``target``, ``group``: the target hand's geometry of the rows' episodes and each row's
        (surface_tokens.py)."""
        if self.memory_per_token:
            return self._tokens_before(rows, target, group)[0]
        return self._fused_features(rows, target, group)

    def _tokens_before(self, rows: TensorDict, target, group):
        """The tokens before their memories and the surface tokens, which the second half of the layers reads too."""
        keypoints, surface = self._token_geometry(rows, target, group)
        return self.entity_tokens.before(self._fused_features(rows), keypoints, surface), surface

    def _tokens_after(self, x: Tensor, out: Tensor, surface) -> Tensor:
        """The heads' leading input (M, output) from the tokens ``x`` and what their memories made of them, ``out``."""
        if self.entity_tokens.fusion is not None:
            return self.entity_tokens.after(x, surface, out)
        return self.entity_tokens.after(x + out if self.recurrent_inputs_to_heads else out, surface)

    def _watched(self, rows: Tensor, out: Tensor, state, masks: Tensor, place: Tensor) -> Tensor:
        """``out``, after the forward hooks of the tokens' LSTMs (update_diagnostics.py, gate_need.py: an update's first minibatch)
        have seen their token's input and output as nn.LSTM's, padded (steps, trajectories, width). ``place``: the rows' places
        in the padded sequence."""
        def padded(rows):
            return rows.new_zeros(masks.numel(), *rows.shape[1:]).index_copy(0, place, rows).unflatten(0, masks.shape).unbind(2)

        outputs = padded(out)
        for lstm, own, output, h0, c0 in zip(self.lstm, padded(rows), outputs, *(value.split(1) for value in state)):
            for hook in tuple(lstm._forward_hooks.values()):
                hook(lstm, (own, (h0, c0)), (output, None))
        return torch.stack(outputs, 2).flatten(0, 1).index_select(0, place)

    def _token_sequence_output(self, obs: TensorDict, masks: Tensor, state) -> Tensor:
        """The entity tokens' output behind their memories, unpadded (steps, lanes, output)."""
        trajectory, step = valid_rows(masks)                                      # the valid rows, lane by lane
        target = self._target_geometry(obs)
        rows = obs.select(*self._fused_groups())[step, trajectory]
        x, surface = self._tokens_before(rows, None if target is None else target[0], trajectory)
        # A lane's trajectories fill its steps one behind the other: the rows need no padding.
        start = torch.where(step == 0, trajectory, CONTINUE).view(-1, len(masks)).T.to(torch.int32).contiguous()
        read = self.memory_norm(x)
        out = self._token_memories(read, start, state)[0]
        if any(lstm._forward_hooks for lstm in self.lstm):
            out = self._watched(read, out, state, masks, step * masks.shape[1] + trajectory)
        out = self._tokens_after(x, out, surface)
        return self._recurrent_output(out.view(-1, len(masks), out.shape[-1]).transpose(0, 1))

    def _sequence_output(self, obs: TensorDict, masks: Tensor, state) -> tuple[Tensor, Tensor]:
        """The padded LSTM output (steps, trajectories, hidden) from the trajectories' saved starting memory, and its padded
        input."""
        # Featurize the valid steps only (padding rows carry no observation), with one index per layout and only the
        # groups this model fuses: every step's stored observation, as recorded at act time.
        index = masks.nonzero(as_tuple=True)
        target = self._target_geometry(obs)
        valid = self._fused_features(obs.select(*self._fused_groups())[index], None if target is None else target[0], index[1])
        fused = valid.new_zeros(*masks.shape, valid.shape[-1])
        fused[index] = valid
        out = self._closed_gate_loss(self.lstm, self._run_lstm(fused, state)[0], fused, state[0], masks)
        return self._recurrent_output(out), fused

    def get_latent(self, obs: TensorDict, masks: Tensor | None = None, hidden_state=None) -> Tensor:
        if masks is not None:
            if hidden_state is None:
                raise ValueError("Sequence updates require saved LSTM memory")
            if len(obs.batch_size) != 2 or obs.batch_size[0] > self.recurrent_sequence_length:
                raise ValueError(f"PPO LSTM sequences must have at most {self.recurrent_sequence_length} steps")
            state, head_obs = tuple(value.detach() for value in hidden_state), self._head_observations(obs, masks)
            if self.memory_per_token:
                return self._head_latent(self._token_sequence_output(obs, masks, state), None, head_obs)
            out, fused = self._sequence_output(obs, masks, state)
            steps = valid_rows(masks)
            inputs = unpad(fused, steps, len(masks)) if self.recurrent_inputs_to_heads else None
            return self._head_latent(unpad(out, steps, len(masks)), inputs, head_obs)
        if len(obs.batch_size) != 1:
            raise ValueError("Rollout inference expects one observation per lane")
        if hidden_state is None:
            self.ensure_memory(obs.batch_size[0])
            state = self._memory
        else:
            state = hidden_state
        if self.memory_per_token:
            x, surface = self._tokens_before(obs, self._target_geometry(obs), None)
            out, next_state = self._run_lstm(x.unsqueeze(0), state)
            out, inputs = self._tokens_after(x, out.squeeze(0), surface), None
        else:
            features = self._features(obs)
            out, next_state = self._run_lstm(features.unsqueeze(0), state)
            out, inputs = out.squeeze(0), features if self.recurrent_inputs_to_heads else None
        if hidden_state is None:
            self._memory = next_state
        return self._head_latent(self._recurrent_output(out), inputs, obs)

    def forward(self, obs: TensorDict, masks: Tensor | None = None, hidden_state=None,
                stochastic_output: bool = False) -> Tensor:
        latent = self.get_latent(obs, masks, hidden_state)
        head_obs = obs if masks is None else self._head_observations(obs, masks)
        mlp_output = self.mean_output(latent, head_obs)
        if self.distribution is None:
            return mlp_output
        if not stochastic_output:
            return self.distribution.deterministic_output(mlp_output)
        self.distribution.update(mlp_output, conditional_log_std=self._log_std(latent, head_obs))
        return self.distribution.sample()

    def policy_stats(self, obs):
        raise RuntimeError("A recurrent policy's statistics need its memory: use the sequence forward (masks and saved "
                           "memory)")

    def hidden_output(self, obs):
        raise RuntimeError("A recurrent critic's features come from its saved sequences (sequence_head)")

    def sequence_head(self, obs: TensorDict, masks: Tensor, hidden_state) -> tuple[Tensor, Tensor]:
        """A value head's final-linear input and output over padded sequences, (steps, lanes, .); no side effects."""
        latent = self.get_latent(obs, masks, hidden_state)
        layers = list(self.mlp)
        hidden = latent
        for layer in layers[:-1]:
            hidden = layer(hidden)
        return hidden, layers[-1](hidden)


__all__ = ["RECURRENT_KIND", "RecurrentPointNetModel", "TOKEN_RECURRENT_KIND", "memories"]

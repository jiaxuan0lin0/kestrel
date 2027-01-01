"""The entity tokens: a small Transformer over the fingers, the palm, the arm, the object and its goal, between the inputs and
the head (agent.entity_token_layers; 0: none).

The same numbers that would enter the LSTM as one row per control step are sorted by what they describe into tokens, and every
token can look up what it needs in the others: the arm how far each finger is from its target, a finger how far the palm is from
its own. The tokens of the robot and the task (TOKENS) and what each reads:

* thumb, index, middle, ring, pinky: the finger's own joints (position, velocity, command error, held feed-forward torque,
  error to the target grasp) and its fingertip's error to the target grasp (a model with that group: the actor);
* palm: its pose and twist, its error to the target grasp with the two magnitudes;
* arm: its joints' position, velocity, command error and executed velocity;
* object_pose: the object in the palm and in the robot's base frame (the critic's also its simulated velocity);
* object_shape: the frozen shape code and size;
* target_grasp: the target palm pose in the object frame and the target hand joints;
* object_goal: what is left to the object's goal pose, for the object and for the palm that carries it (the group GOAL_GROUP).

The columns are the fused inputs, after the running normalizer. Every token is a linear map of its columns with its own weights
and bias, wider than any token's input. The pre-norm layers (EntityLayer): all tokens attend to each other, then each passes a
gated MLP; both branches start at ``scale_init`` of their size. The normalized tokens, side by side, are projected to ``output``
columns.

``memory`` (agent.entity_token_memory):

* "one": the ``output`` columns are part of the input of the model's one LSTM, in the place of the hand-object attention's own
  readout; the other inputs still enter the LSTM directly too, and the critic's privileged inputs only there.
* "each": every token has an LSTM of its own, as wide as the token (recurrent.py), behind the first ``before_layers`` of the
  layers (agent.entity_token_layers_before; by default half of them), and the ``output`` columns go to the head. Nothing else
  reaches the memories or the head, so every input column is in exactly one token: the critic has tokens of its privileged groups
  too (PRIVILEGED_TOKENS). What the later layers read of a token x and its memory's output m: m, x + m (recurrent.py), or with
  ``fusion`` (agent.entity_memory_fusion, both networks) x and m joined by a gated MLP (MemoryFusion).

The object's surface: the fingers' and the palm's tokens read their three keypoints' outputs of the hand-object attention
(hand_object_attention.py); or, with agent.entity_surface_tokens, every layer reads the surface tokens (surface_tokens.py) as
further keys and values, and those stay as they are.

The critic has its own module with its own weights; it reads the simulated state's groups. Rows are independent: the rollout, the
PPO update and the continuation pool's replay compute the same outputs.

``dtype`` bfloat16 (user 12-27, for this module alone): the matrix products run in bf16 everywhere the module runs; the residual
stream, the normalizations, the softmax, the parameters, their gradients and the output stay fp32.

The rows run in chunks of ``chunk_rows``. ``activation_checkpoint``: an update keeps no activations, the backward pass computes
each chunk again (_Recomputed); without it (agent.micro_batches: a part of a minibatch at a time) they are kept. ``compiled``: on
CUDA the layers run as functions of torch.compile (its default mode: no CUDA graph), with memory "one" layer by layer, one function
for every layer and both networks, with "each" the layers before and those after the memories each as a whole. They are made for
two sizes, SMALL_CHUNK and ``chunk_rows``: a chunk of another size is filled up to the next one with zeros. On CUDA the attention is
one Triton program inside the compiled layers (token_attention_kernels.py); with this few tokens torch's fused attention kernels
are slower than the operations written out, and those take four times as long as the program (measured 12-27).
"""
from __future__ import annotations

import functools
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from manipulation.robots import FR3_JOINT_NAMES, H22_JOINT_NAMES, H22_PALM_BODY_NAME

from ....shape.keypoints import load_hand_keypoints
from ...mdp.observations import (
    ABSOLUTE_ERROR_MAGNITUDE_DIM,
    ARM_PROPRIOCEPTION_DIM,
    FEEDFORWARD_COMMAND_KEY,
    FINAL_GRASP_TARGET_DIM,
    FINGERTIP_ERROR_KEY,
    GOAL_ERROR_DIM,
    OBJECT_POSE_IN_BASE_DIM,
    OBJECT_POSE_IN_PALM_DIM,
)
from ...sensing.pad_points import FINGERS
from .token_attention_kernels import TokenAttention

# The observation group of the object's goal, the actor's; the critic reads its simulated copy (runner_cfg.TRUE_STATE_GROUPS).
GOAL_GROUP = "object_goal"
TOKENS = (*FINGERS, "palm", "arm", "object_pose", "object_shape", "target_grasp", "object_goal")
# The tokens of the critic's privileged groups, where every token has its own memory: what the actor reads (its measured copies),
# the errors of the sensing, the physics, the progress of the task, and how far each quantity is behind the episode's best.
PRIVILEGED_TOKENS = {
    "actor_reads": ("policy", "object_goal", "hand_joint_reading"),
    "sensing_errors": ("sensor_context",),
    "physics": ("physics_context",),
    "task_progress": ("goal_progress", "grasp_critic_context", "contact_stage_context", "ladder_context", "lift_context",
                      "final_band_pose_progress", "final_band_hand_progress"),
    "best_so_far": ("best_progress_gap",),
}
# The leading tokens, which read the hand-object attention's keypoints where there are no surface tokens.
KEYPOINT_TOKENS = (*FINGERS, "palm")
MEMORIES = ("one", "each")
# The rows of the smaller compiled chunk: the replays of the continuation pool, a few episodes' windows at a time.
SMALL_CHUNK = 1024
ENTITY_TOKENS_KIND = "entity_tokens/v1"
ENTITY_TOKENS_CONFIG = {
    "kind": ENTITY_TOKENS_KIND, "layers": 4, "width": 256, "head_dim": 32, "output": 1024, "scale_init": 0.1,
    "dtype": "bfloat16", "chunk_rows": 8192, "activation_checkpoint": True, "compiled": True, "memory": "one", "fusion": False,
}


def _inner_width(width: int) -> int:
    """Of a SwiGLU MLP on a stream of ``width``: 8/3 of it, rounded up to a multiple of 64."""
    return 64 * math.ceil(8 * width / (3 * 64))


class EntityLayer(nn.Module):
    """x + a * attention(norm(x)), then x + b * mlp(norm(x)): attention over all tokens with queries and keys normalized per
    head, a SwiGLU MLP of 8/3 the width (rounded up to a multiple of 64), no bias, a and b learned per channel. ``surface``: the
    tokens also read the object's surface tokens, whose keys and values have a map of their own; those are not updated."""

    def __init__(self, width: int, head_dim: int, scale_init: float, surface: bool = False) -> None:
        super().__init__()
        hidden = _inner_width(width)
        self.head_dim = head_dim
        self.attention_norm = nn.LayerNorm(width, bias=False)
        self.query_key_value = nn.Linear(width, 3 * width, bias=False)
        self.query_norm = nn.LayerNorm(head_dim, bias=False)
        self.key_norm = nn.LayerNorm(head_dim, bias=False)
        self.attention_out = nn.Linear(width, width, bias=False)
        self.attention_scale = nn.Parameter(torch.full((width,), scale_init))
        self.mlp_norm = nn.LayerNorm(width, bias=False)
        self.mlp_in = nn.Linear(width, 2 * hidden, bias=False)
        self.mlp_out = nn.Linear(hidden, width, bias=False)
        self.mlp_scale = nn.Parameter(torch.full((width,), scale_init))
        self.surface_key_value = nn.Linear(width, 2 * width, bias=False) if surface else None

    def forward(self, x: Tensor, surface: Tensor | None = None) -> Tensor:
        own = self.query_key_value(self.attention_norm(x))
        others = None if self.surface_key_value is None else self.surface_key_value(surface)
        x = x + self.attention_scale * self.attention_out(self._attended(own, others))
        gate, hidden = self.mlp_in(self.mlp_norm(x)).chunk(2, dim=-1)
        return x + self.mlp_scale * self.mlp_out(F.silu(gate) * hidden)

    def _attended(self, own: Tensor, others: Tensor | None) -> Tensor:
        """What every token reads (rows, tokens, width): ``own`` the tokens' queries, keys and values side by side, ``others`` the
        surface tokens' keys and values. In bf16 on CUDA one program of token_attention_kernels.py, else the same as torch
        operations."""
        if own.is_cuda and own.dtype == torch.bfloat16:
            return TokenAttention.apply(own, others, self.query_norm.weight, self.key_norm.weight, self.query_norm.eps)
        query, key, value = own.unflatten(2, (3, -1, self.head_dim)).unbind(2)                    # (M, T, H, D) each
        if others is not None:
            read = others.unflatten(2, (2, -1, self.head_dim))
            key, value = torch.cat((key, read[:, :, 0]), dim=1), torch.cat((value, read[:, :, 1]), dim=1)
        query, key = self.query_norm(query.float()).transpose(1, 2), self.key_norm(key.float()).transpose(1, 2)
        weights = torch.softmax(torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(self.head_dim), dim=-1, dtype=torch.float32)
        return torch.matmul(weights, value.transpose(1, 2)).transpose(1, 2).flatten(2)


class MemoryFusion(nn.Module):
    """x + a * W3 (SiLU(W1 z) * W2 z), z = [norm(x), m]: every token x (rows, tokens, width) with its memory's output m, so that the
    present decides what of the memory counts, and the memory what of the present. All tokens share W1, W2 and W3, of a layer's
    inner width; a is learned per channel. m lies within +-1 and is not normalized, which would hide its size."""

    def __init__(self, width: int, scale_init: float) -> None:
        super().__init__()
        hidden = _inner_width(width)
        self.token_norm = nn.LayerNorm(width, bias=False)
        self.mlp_in = nn.Linear(2 * width, 2 * hidden, bias=False)
        self.mlp_out = nn.Linear(hidden, width, bias=False)
        self.mlp_scale = nn.Parameter(torch.full((width,), scale_init))

    def forward(self, x: Tensor, memory: Tensor) -> Tensor:
        gate, hidden = self.mlp_in(torch.cat((self.token_norm(x), memory), dim=-1)).chunk(2, dim=-1)
        return x + self.mlp_scale * self.mlp_out(F.silu(gate) * hidden)


def _run_layers(x: Tensor, surface: Tensor | None, *layers: EntityLayer) -> Tensor:
    for layer in layers:
        x = layer(x, surface)
    return x


@functools.cache
def _compiled_layers():
    """``_run_layers`` compiled: one graph per number of layers, shape and gradient mode, whichever the layers are. The two roles'
    numbers of tokens, two chunk sizes and three modes (inference, no gradients, gradients) make 12, above torch's limit of 8, and
    24 with unequal numbers of layers before and after the memories."""
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 32)
    return torch.compile(_run_layers, fullgraph=True, dynamic=False)


class _Recomputed(torch.autograd.Function):
    """``rows(*inputs)`` of a module, keeping only the inputs: the backward pass computes the rows again, with gradients. The
    forward pass is the one without gradients, as in the rollout. ``tensors``: the ``count`` inputs (None: absent), then the
    parameters; one that ``rows`` does not use gets no gradient."""

    @staticmethod
    def forward(ctx, rows, count: int, *tensors: Tensor | None) -> Tensor:
        ctx.rows, ctx.count = rows, count
        ctx.save_for_backward(*tensors)
        # Detached: the compiled layers have one graph for the tensors that need a gradient and the others.
        return rows(*(None if tensor is None else tensor.detach() for tensor in tensors[:count]))

    @staticmethod
    def backward(ctx, gradient: Tensor):
        needed = ctx.needs_input_grad[2:]
        tensors = list(ctx.saved_tensors)
        for index in range(ctx.count):
            if tensors[index] is not None:
                tensors[index] = tensors[index].detach().requires_grad_(needed[index])
        with torch.enable_grad():
            output = ctx.rows(*tensors[:ctx.count])
        gradients = iter(torch.autograd.grad(output, [tensor for tensor, need in zip(tensors, needed) if need], gradient,
                                             allow_unused=True))
        return None, None, *(next(gradients) if need else None for need in needed)


class EntityTokens(nn.Module):
    """The tokens' Transformer (module docstring): ``forward`` maps the fused columns (M, ``inputs``) and what the tokens read of
    the object's surface to (M, ``output``) - ``keypoints`` (M, keypoints x ``keypoint_width``), the attention's outputs, or
    ``surface``, the surface tokens by chunk (surface_chunks). With a memory per token the memories run between its two parts:
    ``before``, (M, tokens, width), the tokens and the first ``before_layers`` layers, and ``after``, the other layers and the
    projection, with ``fusion`` behind the fusion of the tokens and their memories.

    ``columns``: the fused columns of every token; ``keypoints``: the keypoints of every leading token, equally many each (none
    with surface tokens). The tokens' linear maps are one batched product over the tokens; a token with fewer columns than the
    largest reads zeros in the rest, whose weights are zero and stay it."""

    def __init__(self, inputs: int, columns: list[list[int]], keypoints: list[list[int]], keypoint_width: int, *, kind: str,
                 layers: int, width: int, head_dim: int, output: int, scale_init: float, dtype: str, chunk_rows: int,
                 activation_checkpoint: bool, compiled: bool, memory: str = "one", surface: bool = False,
                 fusion: bool = False, before_layers: int | None = None) -> None:
        super().__init__()
        if kind != ENTITY_TOKENS_KIND:
            raise ValueError(f"Unknown entity token kind {kind!r}.")
        if width % head_dim:
            raise ValueError(f"The entity tokens' width {width} must be a multiple of the head width {head_dim}.")
        if dtype not in ("float32", "bfloat16"):
            raise ValueError(f"The entity tokens' matrix products run in float32 or bfloat16, not {dtype!r}.")
        if before_layers is None:
            if memory == "each" and layers % 2:
                raise ValueError(f"A memory per token stands between two halves of the layers; got {layers} layers.")
            before_layers = layers // 2 if memory == "each" else layers
        elif memory != "each" or not 0 < before_layers < layers:
            raise ValueError(f"agent.entity_token_layers_before places the memories of the tokens between the {layers} layers; "
                             f"got {before_layers} with memory {memory!r}.")
        if fusion and memory != "each":
            raise ValueError("The entity tokens are fused with memories of their own: agent.entity_token_memory=each.")
        self.dtype, self.width, self.output, self.keypoint_width = dtype, width, output, keypoint_width
        self.chunk_rows, self.activation_checkpoint, self.compiled = chunk_rows, activation_checkpoint, compiled
        # The layers of ``before``; with one memory behind all of them ``forward`` runs both parts as one.
        self.before_layers = before_layers
        self.whole_stages = memory == "each"
        # Column ``inputs`` is a zero behind the fused ones (_tokens).
        slots = max(len(token) for token in columns)
        self.register_buffer("columns", torch.tensor([token + [inputs] * (slots - len(token)) for token in columns]),
                             persistent=False)
        self.register_buffer("keypoints", torch.tensor(keypoints) if keypoints else None, persistent=False)
        # nn.Linear's initialization of each token's own number of inputs, U(-1, 1) / sqrt(inputs).
        read = torch.tensor([float(len(token)) for token in columns])
        if keypoints:
            read[:len(keypoints)] += self.keypoints.shape[1] * keypoint_width
        self.register_buffer("inputs_per_token", read, persistent=False)
        bound = read[:, None, None].rsqrt()
        uniform = lambda *shape: 2.0 * torch.rand(*shape) - 1.0  # noqa: E731
        self.column_weight = nn.Parameter(
            uniform(len(columns), slots, width) * bound * (self.columns < inputs)[..., None])
        self.keypoint_weight = nn.Parameter(
            uniform(len(keypoints), self.keypoints.shape[1] * keypoint_width, width) * bound[:len(keypoints)]
        ) if keypoints else None
        self.token_bias = nn.Parameter(uniform(len(columns), width) * bound[..., 0])
        self.layers = nn.ModuleList(EntityLayer(width, head_dim, scale_init, surface) for _ in range(layers))
        self.output_norm = nn.LayerNorm(width, bias=False)
        self.project = nn.Linear(len(columns) * width, output)
        self.fusion = MemoryFusion(width, scale_init) if fusion else None

    def _tokens(self, inputs: Tensor, keypoints: Tensor | None) -> Tensor:
        """(M, tokens, width) every token's linear map of its columns and keypoints."""
        rows = len(inputs)
        # index_select: its backward adds up rows, an advanced index's sorts every element on CUDA.
        read = F.pad(inputs, (0, 1)).index_select(1, self.columns.flatten()).view(rows, len(self.columns), -1)
        tokens = torch.einsum("mts,tsd->mtd", read, self.column_weight) + self.token_bias
        if keypoints is None:
            return tokens
        leading = len(self.keypoints)
        geometry = keypoints.view(rows, -1, self.keypoint_width).index_select(1, self.keypoints.flatten())
        geometry = torch.einsum("mtk,tkd->mtd", geometry.view(rows, leading, -1), self.keypoint_weight)
        return torch.cat((tokens[:, :leading] + geometry, tokens[:, leading:]), dim=1)

    # -- one chunk of rows ---------------------------------------------------------------------------------------------
    def _autocast(self, tensor: Tensor):
        return torch.autocast(tensor.device.type, dtype=torch.bfloat16, enabled=self.dtype == "bfloat16")

    def _run_layers(self, layers, x: Tensor, surface: Tensor | None) -> Tensor:
        run = _compiled_layers() if self.compiled and x.is_cuda else _run_layers
        if self.whole_stages:
            return run(x.contiguous(), surface, *layers)            # one memory layout before and after the memories: one graph
        for layer in layers:
            x = run(x, surface, layer)
        return x

    def _before_rows(self, inputs: Tensor, keypoints: Tensor | None, surface: Tensor | None) -> Tensor:
        with self._autocast(inputs):
            return self._run_layers(self.layers[:self.before_layers], self._tokens(inputs, keypoints), surface)

    def _after_rows(self, x: Tensor, memory: Tensor | None, surface: Tensor | None) -> Tensor:
        with self._autocast(x):
            if memory is not None:
                x = self.fusion(x, memory)
            x = self._run_layers(self.layers[self.before_layers:], x, surface)
            return self.project(self.output_norm(x).flatten(1)).float()

    def _rows(self, inputs: Tensor, keypoints: Tensor | None, surface: Tensor | None) -> Tensor:
        return self._after_rows(self._before_rows(inputs, keypoints, surface), None, surface)

    # -- all rows ------------------------------------------------------------------------------------------------------
    def computed(self, rows, tensors, parameters) -> Tensor:
        """``rows(*tensors)``, in an update without keeping its activations (``activation_checkpoint``)."""
        if torch.is_grad_enabled() and self.activation_checkpoint:
            return _Recomputed.apply(rows, len(tensors), *tensors, *parameters)
        return rows(*tensors)

    def _chunked(self, rows, *tensors) -> Tensor:
        """``rows`` of the tensors chunk by chunk; the last one (the surface tokens) comes in chunks already."""
        *tensors, surface = tensors
        count, outputs = len(tensors[0]), []
        for number, start in enumerate(range(0, count, self.chunk_rows)):
            chunk = [None if tensor is None else tensor[start:start + self.chunk_rows] for tensor in tensors]
            chunk.append(None if surface is None else surface[number])
            size = SMALL_CHUNK if len(chunk[0]) <= SMALL_CHUNK < self.chunk_rows else self.chunk_rows
            missing = size - len(chunk[0])
            if missing and self.compiled and chunk[0].is_cuda:
                chunk = [None if part is None else F.pad(part, (0, 0) * (part.ndim - 1) + (0, missing)) for part in chunk]
            outputs.append(self.computed(rows, chunk, self.parameters())[:count - start])
        return torch.cat(outputs) if len(outputs) > 1 else outputs[0]

    def surface_chunks(self, module, snapshot: Tensor, target: Tensor, group: Tensor | None = None) -> list[Tensor]:
        """The surface tokens (surface_tokens.SurfaceTokens) of the snapshots (M, 275), one tensor (rows, K, width) per chunk, in
        the matrix products' precision: only those of the layers read them. ``target``: a row per snapshot, or per trajectory
        with ``group`` (M,) naming each snapshot's."""
        dtype = torch.bfloat16 if self.dtype == "bfloat16" else torch.float32
        if group is None:
            shared, sliced = (), (snapshot, target)

            def rows(snapshot, target):
                return module(snapshot, target, module.patches(target), None).to(dtype)
        else:
            shared, sliced = (target, module.patches(target)), (snapshot, group)

            def rows(snapshot, group, target, patches):
                return module(snapshot, target, patches, group).to(dtype)
        return [self.computed(rows, (*(tensor[start:start + self.chunk_rows] for tensor in sliced), *shared), module.parameters())
                for start in range(0, len(snapshot), self.chunk_rows)]

    def before(self, inputs: Tensor, keypoints: Tensor | None, surface: list[Tensor] | None = None) -> Tensor:
        return self._chunked(self._before_rows, inputs, keypoints, surface)

    def after(self, x: Tensor, surface: list[Tensor] | None = None, memory: Tensor | None = None) -> Tensor:
        """``memory``: the memories' outputs that the tokens ``x`` are fused with."""
        return self._chunked(self._after_rows, x, memory, surface)

    def forward(self, inputs: Tensor, keypoints: Tensor | None, surface: list[Tensor] | None = None) -> Tensor:
        return self._chunked(self._rows, inputs, keypoints, surface)


def token_columns(model) -> dict[str, list[int]]:
    """Every token's fused columns of ``model``: the policy-role group's by its layout (the FR3-mounted hand's:
    ArmPolicyObservationCfg), the other groups' by their places in the fused inputs."""
    from ...mdp.object_shape import OBJECT_SHAPE_KEY
    from ...mdp.object_velocity import OBJECT_VELOCITY_KEY

    config = model.entity_tokens_config
    arm, hand = len(FR3_JOINT_NAMES), len(H22_JOINT_NAMES)
    finger_of_joint = [name.split("_")[1] for name in H22_JOINT_NAMES]
    fused = {}
    for block in model.fused_blocks:
        fused.setdefault(block.group, []).extend(range(block.start, block.end))
    columns = {token: [] for token in TOKENS}
    # The policy-role group without its object index, in order; None: runs of one column per hand joint, to the joints' fingers.
    layout = ((ARM_PROPRIOCEPTION_DIM - 4 * arm - 3 * hand, "palm"),                             # pose and twist
              (4 * arm, "arm"),                             # position, velocity, command error, executed velocity
              (3 * hand, None),                                                  # position, velocity, command error
              (OBJECT_POSE_IN_PALM_DIM + OBJECT_POSE_IN_BASE_DIM, "object_pose"),
              (GOAL_ERROR_DIM - hand, "palm"), (hand, None),                           # errors to the target grasp
              (FINAL_GRASP_TARGET_DIM, "target_grasp"), (ABSOLUTE_ERROR_MAGNITUDE_DIM, "palm"))
    policy = fused.pop(model.policy_group)
    if len(policy) != sum(width for width, _ in layout):
        raise ValueError(f"The entity tokens read the FR3-mounted hand's policy group; the model's has {len(policy)} columns.")
    pieces = [(policy[sum(width for width, _ in layout[:k]):][:width], token) for k, (width, token) in enumerate(layout)]
    pieces += [(fused.pop(OBJECT_SHAPE_KEY), "object_shape"), (fused.pop(config["goal_group"]), "object_goal"),
               (fused.pop(FEEDFORWARD_COMMAND_KEY, []), None)]
    # Finger by finger, thumb to pinky.
    errors = fused.pop(FINGERTIP_ERROR_KEY, [])
    width = len(errors) // len(FINGERS)
    pieces += [(errors[k * width:(k + 1) * width], finger) for k, finger in enumerate(FINGERS)]
    if config["memory"] == "each":
        pieces.append((fused.pop(OBJECT_VELOCITY_KEY, []), "object_pose"))
    for piece, token in pieces:
        for k, column in enumerate(piece):
            columns[finger_of_joint[k % hand] if token is None else token].append(column)
    if config["memory"] == "each":
        for token, groups in PRIVILEGED_TOKENS.items():
            read = [column for group in groups for column in fused.pop(group, [])]
            if read:
                columns[token] = read
        if fused:
            raise ValueError(f"No entity token reads the input groups {sorted(fused)}.")
    return columns


def token_keypoints() -> dict[str, list[int]]:
    """Every leading token's keypoints of the hand-object attention: those on its finger's links, or on the palm."""
    links = load_hand_keypoints()[1]
    part = ["palm" if link == H22_PALM_BODY_NAME else link.split("_")[1] for link in links]
    return {token: [k for k, name in enumerate(part) if name == token] for token in KEYPOINT_TOKENS}


def build_entity_tokens(model) -> EntityTokens:
    """``model``'s module from its configuration (model.entity_tokens_config) and its fused inputs."""
    config = {name: value for name, value in model.entity_tokens_config.items() if name != "goal_group"}
    columns = list(token_columns(model).values())
    # The fused columns in front of the module's own (model._fused_features).
    inputs = model._fused_dim() - model.attention_dim
    if model.surface_tokens_config is not None:
        return EntityTokens(inputs, columns, [], 0, surface=True, **config)
    return EntityTokens(inputs, columns, list(token_keypoints().values()), model.hand_object_attention.width, **config)


def apply_entity_tokens(train_cfg: dict) -> None:
    """agent.entity_token_layers / _layers_before / _width / _compile / _chunk_rows / _memory and agent.entity_memory_fusion: with layers, the
    entity tokens read both models' hand-object attention in place of its own readout (after apply_hand_object_attention, before
    the models are built). agent.micro_batches: the update has a part of a minibatch in memory at a time and keeps the tokens'
    activations."""
    from ..runner_cfg import TRUE_STATE_GROUPS

    if not train_cfg.get("entity_token_layers", 0):
        return
    width, memory = train_cfg["entity_token_width"], train_cfg["entity_token_memory"]
    if memory not in MEMORIES:
        raise ValueError(f"agent.entity_token_memory must be one of {MEMORIES}; got {memory!r}")
    for role, goal_group in (("actor", GOAL_GROUP), ("critic", TRUE_STATE_GROUPS[GOAL_GROUP])):
        train_cfg[role]["entity_tokens"] = {**ENTITY_TOKENS_CONFIG, "layers": train_cfg["entity_token_layers"],
                                            "width": width, "compiled": train_cfg["entity_token_compile"], "memory": memory,
                                            "chunk_rows": train_cfg["entity_token_chunk_rows"],
                                            "fusion": train_cfg["entity_memory_fusion"],
                                            "activation_checkpoint": train_cfg["micro_batches"] == 1, "goal_group": goal_group}
        if train_cfg["entity_token_layers_before"]:
            train_cfg[role]["entity_tokens"]["before_layers"] = train_cfg["entity_token_layers_before"]
        train_cfg[role]["hand_object_attention"]["output"] = 0
        if memory == "each":
            train_cfg[role]["recurrent_hidden_size"] = width


__all__ = ["ENTITY_TOKENS_CONFIG", "ENTITY_TOKENS_KIND", "EntityLayer", "EntityTokens", "GOAL_GROUP", "KEYPOINT_TOKENS", "MEMORIES",
           "MemoryFusion", "PRIVILEGED_TOKENS", "TOKENS", "apply_entity_tokens", "build_entity_tokens", "token_columns",
           "token_keypoints"]

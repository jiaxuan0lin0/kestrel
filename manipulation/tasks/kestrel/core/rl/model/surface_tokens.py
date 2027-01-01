"""The surface tokens: how the entity tokens' Transformer (entity_tokens.py) reads the object's surface. 36 per network, one per
point: the 18 hand keypoints now, then the same 18 of the hand in the target grasp. Every token holds, about its own point and in
the palm frame,

* the surface itself: the 24 nearest points of the object's cloud with their normals, read by a hand-object attention
  (hand_object_attention.py) of 64 outputs per keypoint, one (``now``) for the hand's points and one (``target``) for the target's;
* what a pretrained network makes of it: the 8 nearest of the frozen shape encoder's 128 patches (shape/local_features.py). A
  patch's 256 standardized features and 14 numbers of geometry - the way from the point to the patch's centre and its length
  [0.05 m], the normal there, the object's standardized radius, and the first two columns of the rotation palm <- axes of the
  encoder, in which the features were computed - pass a small MLP: Linear 128, SiLU, Linear 128, LayerNorm. An attention of
  4 heads x 32 with one learned query per point reads the eight: 128 outputs, normalized;
* the point's place in the palm frame [0.1 m].

One Linear for all points maps the 64 + 128 + 3 numbers to the token, a learned embedding of the point is added, and a LayerNorm
ends it. The scales are constants; nothing is cut off.

The hand's points and the palm <- object rotation come from the role's snapshot (hand_object_geometry.py: the actor's measured, the
critic's simulated), the target's points, the object and the frame of its features from ``target_hand_geometry``
(target_hand_geometry.py), which is constant over an episode. So is the first linear map of a patch's features: ``patches`` computes
it once per trajectory, and every row reads its trajectory's.

Precision: the matrix products run in bf16 and add up in fp32, normalizations, softmax, parameters and tokens are fp32, and so is the
first linear map of the cloud's points. On CUDA three kernels compute the tokens: point_attention_kernels.py the attentions over the
cloud's points, patch_attention_kernels.py the one over the patches, token_join_kernels.py the rest; elsewhere the torch operations
of ``_eager`` do. Rows are independent, and the kernels are the same with and without gradients: the rollout and the PPO
update compute the same tokens.
"""
from __future__ import annotations

import math

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from manipulation.robots import H22_PALM_BODY_NAME

from ....shape.keypoints import load_hand_keypoints
from ....shape.local_features import FEATURES
from ....shape.point_tokens import QUATERNION_COLUMN, TOKEN_FEATURES
from ...mdp.target_hand_geometry import TARGET_FRAME_COLUMN, TARGET_HAND_GEOMETRY_KEY, TARGET_REGISTRATION_COLUMN
from .hand_object_attention import HAND_OBJECT_ATTENTION_CONFIG, HandObjectAttention
from .patch_attention_kernels import (
    GEOMETRY,
    HEAD_DIM,
    HEADS,
    KEYPOINTS,
    PATCHES,
    POINTS,
    WIDTH,
    PatchAttention,
    PatchMap,
    patch_records,
)
from .point_attention_kernels import PointAttention
from .token_join_kernels import JoinTokens

SURFACE_TOKENS_KIND = "surface_tokens/v1"
SURFACE_TOKENS_CONFIG = {"kind": SURFACE_TOKENS_KIND, "width": 256}
# The spread of the points' embeddings, about that of the shared Linear's outputs at its initialization.
EMBEDDING_STD = 0.5
LOCAL_FEATURES_ATTRIBUTE = "_local_feature_table"


def _bits(column: Tensor) -> Tensor:
    """The integer in a column's bit pattern ``0x3F800000 | value``."""
    return column.contiguous().view(torch.int32) & 0x7FFFFF


class SurfaceTokens(nn.Module):
    """The module docstring's tokens, (M, 36, ``width``).

    ``forward(snapshot, target, patches, group)``: the role's snapshots (M, 275); ``target`` (T, 272), a row per trajectory;
    ``patches`` of the same targets; ``group`` (M,) the trajectory of every row. Without ``group`` every row has its own target."""

    def __init__(self, *, kind: str = SURFACE_TOKENS_KIND, width: int = 256) -> None:
        super().__init__()
        if kind != SURFACE_TOKENS_KIND:
            raise ValueError(f"Unknown surface token kind {kind!r}.")
        attention = {**HAND_OBJECT_ATTENTION_CONFIG, "output": 0}
        self.now, self.target = HandObjectAttention(**attention), HandObjectAttention(**attention)
        self.patch_in = nn.Linear(FEATURES + GEOMETRY, WIDTH)
        self.patch_out = nn.Linear(WIDTH, WIDTH)
        self.patch_norm = nn.LayerNorm(WIDTH)
        self.patch_query = nn.Parameter(torch.randn(POINTS, WIDTH))
        self.patch_key = nn.Linear(WIDTH, WIDTH, bias=False)
        self.patch_value = nn.Linear(WIDTH, WIDTH)
        self.patch_projection = nn.Linear(WIDTH, WIDTH)
        self.patch_output_norm = nn.LayerNorm(WIDTH)
        self.join = nn.Linear(self.now.width + WIDTH + 3, width)
        self.point_embedding = nn.Parameter(EMBEDDING_STD * torch.randn(POINTS, width))
        self.norm = nn.LayerNorm(width)
        # The palm's place, from a keypoint on it: the snapshot has the palm's rotation and the keypoints only.
        _, links, offsets = load_hand_keypoints()
        self.anchor = links.index(H22_PALM_BODY_NAME)
        self.anchor_palm = tuple(float(value) for value in offsets[self.anchor])
        # The features' scale is part of what the weights mean: in the checkpoint. The rest is environment data.
        self.register_buffer("feature_mean", torch.zeros(FEATURES))
        self.register_buffer("feature_std", torch.ones(FEATURES))
        self.register_buffer("features", torch.empty(0, 0, PATCHES, FEATURES, dtype=torch.half), persistent=False)
        self.register_buffer("centres", torch.empty(0, 0, PATCHES, dtype=torch.int16), persistent=False)
        self.register_buffer("object_row", torch.empty(0, dtype=torch.int32), persistent=False)
        self.register_buffer("size", torch.empty(0), persistent=False)
        self.register_buffer("rotations", torch.empty(0, 3, 3), persistent=False)

    @torch.no_grad()
    def set_local_features(self, table) -> None:
        """The resident patches (shape/local_features.LocalFeatureTable) of the environment's objects; both networks read the same
        tensors."""
        self.features, self.centres, self.object_row = table.features, table.centres, table.object_row
        self.size, self.rotations = table.size, table.rotations.contiguous()
        self.feature_mean.copy_(table.mean)
        self.feature_std.copy_(table.std)

    def patches(self, target: Tensor) -> Tensor:
        """(T, 128, 128) bf16: the first linear map of the standardized features of every patch, of each target's object in its
        frame."""
        row, frame = self.object_row[_bits(target[:, TARGET_REGISTRATION_COLUMN])], _bits(target[:, TARGET_FRAME_COLUMN])
        weight = self.patch_in.weight[:, :FEATURES]
        if target.is_cuda:
            features = self.features.flatten(0, 1)
            return PatchMap.apply(weight, features, (row * self.features.shape[1] + frame).int(), self.feature_mean, self.feature_std)
        features = self.features[row, frame].float().sub_(self.feature_mean).div_(self.feature_std).to(torch.bfloat16)
        return F.linear(features, weight.to(torch.bfloat16))

    def _queries(self) -> Tensor:
        """(36, 128, 4) every point's query folded with the keys' map, over the square root of the head's width."""
        return torch.einsum("phd,hdc->pch", self.patch_query.view(POINTS, HEADS, HEAD_DIM),
                            self.patch_key.weight.view(HEADS, HEAD_DIM, WIDTH)) / math.sqrt(HEAD_DIM)

    def _geometry_weight(self) -> Tensor:
        """(16, 128) the geometry's part of the first linear map, its bias, and a row for the record's empty column."""
        return torch.cat((self.patch_in.weight[:, FEATURES:].t(), self.patch_in.bias[None], self.patch_in.bias.new_zeros(1, WIDTH)))

    def _raw(self, attention: HandObjectAttention, snapshot: Tensor, table: Tensor, index: Tensor) -> Tensor:
        """(M, 18, 64) bf16: the values that ``attention`` reads for the keypoints of the rows ``index`` of ``table`` (the ids and the
        places in a snapshot's first 270 columns), with the snapshots' objects and rotations; without the values' bias."""
        weight, norm = attention.token_in.weight, attention.token_norm
        level = F.linear(attention.level_embedding, weight[:, TOKEN_FEATURES:], attention.token_in.bias)
        folded, offset = attention._queries()
        return PointAttention.apply(
            snapshot, table, index, attention.points, attention.normals, attention.scales,
            torch.cat((weight[:, :TOKEN_FEATURES].t(), level)).contiguous(), attention.token_out.weight, attention.token_out.bias,
            norm.weight, norm.bias, norm.eps, folded / math.sqrt(attention.head_dim), offset, attention.value.weight)

    def _fused(self, snapshot: Tensor, target: Tensor, patches: Tensor, group: Tensor, patch: Tensor, record: Tensor,
               place: Tensor) -> Tensor:
        """The tokens by the kernels, of the rows' nearest patches, their geometry and the points' places."""
        def ending(value: nn.Linear, projection: nn.Linear, norm: nn.LayerNorm) -> tuple[Tensor, Tensor, Tensor]:
            return projection.weight, F.linear(value.bias, projection.weight, projection.bias), torch.stack((norm.weight, norm.bias))

        now, goal, norm = self.now, self.target, self.patch_norm
        read = PatchAttention.apply(patches, patch, record, self._geometry_weight(), self.patch_out.weight, self.patch_out.bias,
                                    norm.weight, norm.bias, norm.eps, self._queries(), self.patch_value.weight)
        return JoinTokens.apply(
            self._raw(now, snapshot, snapshot, torch.arange(len(snapshot), dtype=torch.int32, device=snapshot.device)),
            self._raw(goal, snapshot, target, group), read, place, self.norm.eps,
            *ending(now.value, now.output_projection, now.output_norm), *ending(goal.value, goal.output_projection, goal.output_norm),
            *ending(self.patch_value, self.patch_projection, self.patch_output_norm),
            self.join.weight, self.join.bias + self.point_embedding, torch.stack((self.norm.weight, self.norm.bias)))

    def _eager(self, snapshot: Tensor, target: Tensor, patches: Tensor, group: Tensor, patch: Tensor, record: Tensor,
               place: Tensor) -> Tensor:
        """``_fused`` in torch operations and fp32."""
        goal = torch.cat((target[group, :QUATERNION_COLUMN], snapshot[:, QUATERNION_COLUMN:]), dim=1)
        raw = torch.cat((self.now._eager(snapshot), self.target._eager(goal)), dim=1).view(-1, POINTS, self.now.width)
        x = patches.float().flatten(0, 1)[patch.long()] + record.float() @ self._geometry_weight()                # (P, M, 8, C)
        x = self.patch_norm(self.patch_out(F.silu(x)))
        weights = torch.softmax(torch.einsum("pmtc,pch->pmth", x, self._queries()), dim=2)
        pooled = torch.einsum("pmth,pmtc->pmhc", weights, x)
        read = torch.einsum("pmhc,hdc->mphd", pooled, self.patch_value.weight.view(HEADS, HEAD_DIM, WIDTH)).flatten(2)
        read = self.patch_output_norm(self.patch_projection(read + self.patch_value.bias))
        return self.norm(self.join(torch.cat((raw, read, place), dim=-1)) + self.point_embedding)

    def forward(self, snapshot: Tensor, target: Tensor, patches: Tensor, group: Tensor | None = None) -> Tensor:
        group = torch.arange(len(snapshot), device=snapshot.device) if group is None else group
        group = group.int()
        records = patch_records(
            snapshot, target, group, self.anchor, self.anchor_palm, self.now.points, self.now.normals, self.now.scales,
            self.centres, self.object_row, self.size, self.rotations)
        return (self._fused if snapshot.is_cuda else self._eager)(snapshot, target, patches, group, *records)


def apply_surface_tokens(train_cfg: dict) -> None:
    """agent.entity_surface_tokens: both models read the target hand's geometry and get surface tokens as wide as the entity tokens
    (after apply_entity_tokens, before the models are built). The snapshot group stays the last fused one."""
    from ...mdp.hand_object_geometry import HAND_OBJECT_SNAPSHOT_GROUPS

    if not train_cfg.get("entity_surface_tokens", False):
        return
    for role, group in HAND_OBJECT_SNAPSHOT_GROUPS.items():
        groups = list(train_cfg["obs_groups"][role])
        groups.insert(groups.index(group), TARGET_HAND_GEOMETRY_KEY)
        train_cfg["obs_groups"][role] = groups
        train_cfg[role]["surface_tokens"] = {**SURFACE_TOKENS_CONFIG, "width": train_cfg["entity_token_width"]}


def local_feature_table(env):
    """The patches of every object of the environment's catalog (this rank's own when the objects are divided) in the frames of its
    shape table (shape/local_features.py), encoded once per environment."""
    from ....shape.local_features import LocalFeatureTable
    from ...mdp.hand_object_geometry import hand_object_token_table
    from ...mdp.object_shape import policy_shape_table
    from ...scene.object_catalog import object_catalog

    table = getattr(env, LOCAL_FEATURES_ATTRIBUTE, None)
    if table is None:
        table = LocalFeatureTable(policy_shape_table(env), hand_object_token_table(env).path, env.device,
                                  object_catalog(env).global_slots,
                                  shared=dist.is_initialized() and env.cfg.object_placement == "replicated")
        setattr(env, LOCAL_FEATURES_ATTRIBUTE, table)
    return table


def attach_surface_tokens(algorithm, env) -> None:
    """After the models are built: their surface tokens read the environment's resident clouds and patches."""
    from ...mdp.hand_object_geometry import hand_object_token_table

    for role in ("actor", "critic"):
        module = getattr(getattr(algorithm, role), "surface_tokens", None)
        if module is None:
            continue
        clouds, patches = hand_object_token_table(env), local_feature_table(env)
        for attention in (module.now, module.target):
            attention.set_token_table(clouds.points, clouds.normals, clouds.scales)
        module.set_local_features(patches)
        objects, frames = patches.features.shape[:2]
        print(f"[SURFACE TOKENS] {role}: {sum(p.numel() for p in module.parameters())} parameters; patches of {objects} objects in "
              f"{frames} frames attached ({patches.features.numel() * 2 / 2**30:.2f} GiB).")


__all__ = ["SURFACE_TOKENS_CONFIG", "SURFACE_TOKENS_KIND", "SurfaceTokens", "apply_surface_tokens", "attach_surface_tokens",
           "local_feature_table"]

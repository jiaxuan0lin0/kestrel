"""Leader-follower SAPG (SimToolReal's split-and-aggregate policy gradient; design agreed 2026-11-03), on-policy rows
only.

Every rank splits its PPO training lanes - every environment - into contiguous blocks that share one actor and one
critic. The last block is the leader (the smallest entropy coefficient; playback's default id). The target sampler
pools the native episodes (hover and near starts) of every block's training lanes (core/mdp/reset.py). The block id
(observation group POLICY_BLOCK_GROUP) is a constant policy selector, not a sensor.

The blocks differ through
- a learned embedding (one row per block) that the actor and the critic each append to their heads' latent after the
  recurrence (core/rl/model/recurrent.py): the encoder and the memory are shared by every block and blind to it, one
  memory stream per lane;
- one state-independent log std vector per block (core/rl/model/model.py);
- their entropy coefficients, one ladder per action channel (leader last; user 12-11, launch-overridable as
  agent.sapg.entropy_ladder_arm / entropy_ladder_hand): the arm's (the layout's base groups - the FR3 arm joints, a
  floating palm's two pose balls) and the hand's (its net drives / increments); a row's entropy bonus is
  sum_g c[block, channel(g)] H_g over its action groups g; the entropy gradient reaches each row's own std vector only.

Every block trains on its own on-policy rows, normalized as plain PPO (one mean / std over all ranks, after
Kestrel's conditional advantage scale); the followers reach the leader through the shared weights. Recurrent
minibatches are 16-step sequence windows labelled with their lanes' blocks.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import asdict, dataclass

import torch
from rsl_rl.storage import RolloutStorage
from .model.action_mapping import action_layout_of_width

POLICY_BLOCK_GROUP = "policy_block"
# The SAPG entropy ladders, one per action channel (SapgConfig fields).
ENTROPY_LADDERS = ("entropy_ladder_arm", "entropy_ladder_hand")
# Latent std groups for the per-block readouts: base commands (the floating palm pose or the FR3 arm joints), hand
# position targets, hand feed-forward.
def std_groups(width: int) -> tuple[tuple[str, slice], ...]:
    layout = action_layout_of_width(width)
    return (("pose", slice(0, layout.base_dim)), ("fingers", slice(layout.base_dim, layout.position_dim)),
            ("ff", slice(layout.position_dim, layout.action_dim)))


@dataclass(frozen=True)
class SapgConfig:
    blocks: int = 4
    embedding_dim: int = 32
    # Per-block entropy coefficients of each action channel, leader last (0 allowed); PPO's own coefficient must be 1.
    entropy_ladder_arm: tuple[float, ...] = (0.01, 0.005, 0.001, 0.0001)
    entropy_ladder_hand: tuple[float, ...] = (0.01, 0.005, 0.001, 0.0001)

    def __post_init__(self) -> None:
        if type(self.blocks) is not int or self.blocks < 2:
            raise ValueError("SAPG needs at least two blocks")
        if type(self.embedding_dim) is not int or self.embedding_dim < 1:
            raise ValueError("The SAPG block embedding needs a positive width")
        for name in ENTROPY_LADDERS:
            ladder = tuple(float(value) for value in getattr(self, name))
            if len(ladder) != self.blocks or not all(math.isfinite(value) and value >= 0.0 for value in ladder):
                raise ValueError(f"The SAPG {name} needs one finite nonnegative coefficient per block")
            object.__setattr__(self, name, ladder)

    @property
    def leader(self) -> int:
        return self.blocks - 1

    def entropy_coefficients(self, width: int) -> torch.Tensor:
        """(blocks, groups) float32 on the CPU: every block's coefficient of each action group of a ``width``-wide
        sampled latent, in the distribution's entropy_per_group order (the arm channel's base groups - seven arm joints
        or a floating palm's two 3-D balls - then the hand's one-dimensional latents)."""
        layout = action_layout_of_width(width)
        base = len(layout.base_groups)
        groups = base + width - layout.base_dim
        table = torch.empty(self.blocks, groups)
        table[:, :base] = torch.tensor(self.entropy_ladder_arm)[:, None]
        table[:, base:] = torch.tensor(self.entropy_ladder_hand)[:, None]
        return table

    def contract(self) -> dict:
        return {"kind": "simtoolreal_leader_follower_sapg", **asdict(self),
                **{name: list(getattr(self, name)) for name in ENTROPY_LADDERS},
                "leader": self.leader, "layout": "contiguous_blocks_over_every_environment",
                "embedding": "actor_and_critic_own_tables_after_recurrence_one_memory_stream_per_lane",
                "std": "one_state_independent_log_std_vector_per_block_full_table_gather_configured_init_capped_at_1",
                "entropy": "per_sample_sum_over_action_groups_of_the_blocks_channel_coefficient_times_the_group_entropy",
                "entropy_channels": {"arm": "the_layouts_base_groups_fr3_arm_joints_or_floating_palm_pose_balls",
                                     "hand": "the_hand_one_dimensional_latents"},
                "entropy_gradient": "each_row_own_block_std_vector; mean_and_encoder_detached",
                "advantage_normalization": "global_over_on_policy_rows",
                "advantage_scale": "weights_all_rows_fit_on_policy_rows"}


def sapg_config(train_cfg: dict) -> SapgConfig | None:
    """The run's SAPG configuration (train_cfg["sapg"]), None without SAPG."""
    values = train_cfg.get("sapg")
    if values is None:
        return None
    if not isinstance(values, dict):
        raise ValueError("train_cfg['sapg'] must be a mapping or None")
    return SapgConfig(**values)


# The recipe's SAPG: one entropy ladder per action channel, leader last, no zero block. A launch sets others through
# agent.sapg.entropy_ladder_arm / entropy_ladder_hand (recorded in the contract). The SapgConfig field defaults stay the
# plain configuration the unit tests build on.
RECIPE = SapgConfig(entropy_ladder_arm=(8.5e-4, 7.0e-4, 5.9e-4, 5.0e-4),
                    entropy_ladder_hand=(4.8e-4, 4.0e-4, 3.4e-4, 2.9e-4))


def configure_runner_cfg(cfg, config: SapgConfig | None = None) -> None:
    """A stage runner configuration that trains with SAPG (default: the main RECIPE): blocks, model embeddings,
    observation groups, entropy."""
    config = RECIPE if config is None else config
    cfg.sapg = {**asdict(config), **{name: list(getattr(config, name)) for name in ENTROPY_LADDERS}}
    for model in (cfg.actor, cfg.critic):
        model.policy_block_group = POLICY_BLOCK_GROUP
        model.policy_blocks = config.blocks
        model.policy_block_embedding_dim = config.embedding_dim
    cfg.obs_groups = {role: [*groups, POLICY_BLOCK_GROUP] for role, groups in cfg.obs_groups.items()}
    cfg.algorithm.entropy_coef = 1.0


def validate_train_cfg(train_cfg: dict, env, config: SapgConfig) -> None:
    algorithm = train_cfg["algorithm"]
    if algorithm.get("entropy_coef") != 1.0:
        raise ValueError("SAPG carries the entropy coefficients per block; algorithm.entropy_coef must be 1")
    for role in ("actor", "critic"):
        groups = list(train_cfg["obs_groups"][role])
        if groups.count(POLICY_BLOCK_GROUP) != 1 or groups[-1] != POLICY_BLOCK_GROUP:
            raise ValueError(f"SAPG needs {POLICY_BLOCK_GROUP!r} as the last {role} observation group")
        model = train_cfg[role]
        expected = {"policy_block_group": POLICY_BLOCK_GROUP, "policy_blocks": config.blocks,
                    "policy_block_embedding_dim": config.embedding_dim}
        if any(model.get(key) != value for key, value in expected.items()):
            raise ValueError(f"The {role} model's policy block settings differ from the SAPG configuration")
    group = getattr(env.cfg.observations, POLICY_BLOCK_GROUP, None)
    if group is None or group.block.params.get("blocks") != config.blocks:
        raise ValueError(f"SAPG needs the {POLICY_BLOCK_GROUP!r} observation group with {config.blocks} blocks")


def check_block_objects(layout: BlockLayout, env) -> None:
    """Every block must see the same objects (contiguous blocks over a contiguous object assignment would not)."""
    from ..scene.object_catalog import object_catalog

    catalog = object_catalog(env)
    if catalog is None:
        return
    objects = catalog.env_object_index
    counts = torch.stack([torch.bincount(objects[layout.train_block == block], minlength=int(objects.max()) + 1)
                          for block in range(layout.config.blocks)]).double()
    share = counts / counts.sum(1, keepdim=True)
    # Random or round-robin assignments: allow four binomial standard errors of the smallest block.
    tolerance = 4 * math.sqrt(0.25 / min(layout.sizes)) + 1 / min(layout.sizes)
    if float((share - share.mean(0)).abs().max()) > tolerance:
        raise ValueError(f"SAPG blocks have unbalanced objects: {share.tolist()}")


def block_ids(obs) -> torch.Tensor:
    ids = obs[POLICY_BLOCK_GROUP]
    if ids.shape[-1] != 1:
        raise ValueError("The policy block observation must be one column")
    return ids[..., 0].long()


class BlockLayout:
    """Contiguous blocks over one rank's environments, every one a PPO training lane (the storage lane is the environment
    index)."""

    def __init__(self, num_envs: int, config: SapgConfig, device) -> None:
        sizes = [len(chunk) for chunk in torch.tensor_split(torch.arange(num_envs), config.blocks)]
        if min(sizes) < 1:
            raise ValueError("Every SAPG block needs training lanes")
        self.config = config
        self.num_envs = num_envs
        self.sizes = sizes
        starts = [sum(sizes[:block]) for block in range(config.blocks)]
        # Index ranges of every block.
        self.slices = [slice(start, start + size) for start, size in zip(starts, sizes)]
        # Every environment's block id (the storage rows' and the POLICY_BLOCK_GROUP observation's).
        self.train_block = torch.repeat_interleave(torch.arange(config.blocks, device=device),
                                                   torch.tensor(sizes, device=device))


def bind_policy_blocks(env, ids: torch.Tensor) -> None:
    """Every environment's policy block id, read by the POLICY_BLOCK_GROUP observation."""
    ids = torch.as_tensor(ids, device=env.device, dtype=torch.long).reshape(-1)
    if ids.shape != (env.num_envs,):
        raise ValueError("One policy block id per environment")
    env.policy_block_ids = ids


@contextlib.contextmanager
def preserved_buffers(*models):
    """Extra forwards must not advance BatchNorm running statistics."""
    saved = [{name: value.clone() for name, value in model.named_buffers()} for model in models]
    try:
        yield
    finally:
        for model, buffers in zip(models, saved):
            for name, value in model.named_buffers():
                value.copy_(buffers[name])


class Metrics:
    """Device sums of one update, reduced over ranks once when reported. The names may differ between ranks: an
    outcome name exists only on a rank where such an episode ended during the update (record_outcomes), so report
    reduces the union of every rank's names."""

    def __init__(self, device) -> None:
        self.device = device
        self.values: dict[str, torch.Tensor] = {}
        # Names reported as the square root of their mean (root mean squares).
        self.roots: set[str] = set()

    def add(self, name: str, total, count) -> None:
        # A host number by a fill: a copy would wait for the card.
        pair = torch.stack([value.to(torch.float64).reshape(()) if isinstance(value, torch.Tensor) else
                            torch.full((), value, dtype=torch.float64, device=self.device) for value in (total, count)])
        current = self.values.get(name)
        self.values[name] = pair if current is None else current + pair

    def add_rms(self, name: str, square_total, count) -> None:
        """A root mean square: the squares are summed (over ranks too), the root is taken when reported. Until 11-09 the
        advantage RMS readouts reported the mean square itself (Codex review r12)."""
        self.add(name, square_total, count)
        self.roots.add(name)

    def report(self, distributed: bool) -> dict[str, float]:
        if distributed:
            # Every rank enters the same collectives with one layout, also a rank with no names of its own: the union of
            # the ranks' names (and root-mean-square names) in sorted order, zero sums for the names a rank lacks.
            local = (sorted(self.values), sorted(self.roots))
            gathered = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(gathered, local)
            names = sorted(set().union(*(rank_names for rank_names, _ in gathered)))
            self.roots = set().union(*(set(rank_roots) for _, rank_roots in gathered))
        else:
            names = sorted(self.values)
        if not names:
            return {}
        zero = torch.zeros(2, dtype=torch.float64, device=self.device)
        stacked = torch.stack([self.values.get(name, zero) for name in names])
        if distributed:
            torch.distributed.all_reduce(stacked)
        self.values = {}
        roots, self.roots = self.roots, set()
        return {name: math.sqrt(total / count) if name in roots else total / count
                for name, (total, count) in zip(names, stacked.cpu().tolist()) if count > 0}


def _selected_sum(values: torch.Tensor, selected: torch.Tensor) -> torch.Tensor:
    """``values.double()[selected].sum()``; for boolean ``values`` without the selection's host synchronization: their
    0 / 1 sum is exact in any order, so the sum over every row with the others zeroed is the same value."""
    if values.dtype == torch.bool:
        return torch.where(selected, values.double(), 0.0).sum()
    return values.double()[selected].sum()


def per_sample_kl(old, new) -> torch.Tensor:
    (old_mean, old_std), (new_mean, new_std) = old, new
    variance = new_std.square()
    return (torch.log(new_std / old_std) + (old_std.square() + (old_mean - new_mean).square()) / (2 * variance)
            - 0.5).sum(-1)


class _SapgActor:
    """The update's actor view: per-sample entropy coefficients by block label, per-block readouts."""

    def __init__(self, actor, update: LeaderFollowerUpdate) -> None:
        self._actor = actor
        self._update = update

    def __getattr__(self, name):
        return getattr(self._actor, name)

    def __call__(self, obs, *args, **kwargs):
        self._update.begin_minibatch(obs, kwargs.get("masks"))
        return self._actor(obs, *args, **kwargs)

    @property
    def output_entropy(self):
        # Per row sum_g c[block, channel(g)] H_g: each action group's entropy at its block's coefficient of its channel.
        per_group = self._actor.output_entropy_per_group
        update = self._update
        update.record_minibatch(per_group.detach().sum(-1), self._actor.distribution.std.detach())
        return (per_group * update.coefficients[update.current_blocks].to(per_group)).sum(-1)

    def get_output_log_prob(self, actions):
        log_prob = self._actor.get_output_log_prob(actions)
        # The clip fraction reads the same log-probabilities PPO's surrogate reads.
        self._update.record_ratio(log_prob.detach())
        return log_prob


def discarded_episodes(discards: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
    """(steps, envs) bool: every buffered step of an episode a discard (``discards``, (steps, envs) bool, each one an
    ending) ended in this rollout - from the episode's first step in the buffer (after the lane's previous ending, or
    step 0) through the discard. ``dones`` the storage's (steps, envs, 1) endings. The other episodes of the lane and
    every other lane keep their steps. One reverse running minimum and one gather, no host synchronization."""
    steps = discards.shape[0]
    time = torch.arange(steps, device=discards.device)[:, None].expand_as(discards)
    ends = torch.where(dones.reshape(discards.shape).to(torch.bool), time, steps)
    # The index of each step's episode ending in the buffer (steps: past the buffer's end).
    next_end = ends.flip(0).cummin(0).values.flip(0)
    return torch.cat((discards, discards.new_zeros(1, discards.shape[1]))).gather(0, next_end)


class _ValidActor:
    """The update's outermost actor view (inside any control or noise wrapper): a discarded episode's steps have zero
    entropy and bound terms (their advantages are zero: compute_advantages), so they contribute no actor loss."""

    def __init__(self, actor, update: LeaderFollowerUpdate) -> None:
        self._actor = actor
        self._update = update

    def __getattr__(self, name):
        return getattr(self._actor, name)

    def __call__(self, obs, *args, **kwargs):
        return self._actor(obs, *args, **kwargs)

    @property
    def output_entropy(self):
        entropy = self._actor.output_entropy
        return entropy * self._update.current_valid.reshape(entropy.shape).to(entropy.dtype)


class _ValidCritic:
    """The update's critic view: on a discarded episode's steps the value is the return target itself (detached), so
    their value loss and gradient are zero (PPO's unclipped value loss)."""

    def __init__(self, critic, update: LeaderFollowerUpdate) -> None:
        self._critic = critic
        self._update = update

    def __getattr__(self, name):
        return getattr(self._critic, name)

    def __call__(self, obs, *args, **kwargs):
        values = self._critic(obs, *args, **kwargs)
        update = self._update
        valid = update.current_valid.reshape(values.shape[:-1])[..., None]
        return torch.where(valid, values, update.current_returns.reshape(values.shape).to(values.dtype))


class LeaderFollowerUpdate:
    """The PPO side of SAPG for one rank, bound by the runner (KestrelPPO.sapg).

    A discarded episode (a solver fault ended it, core/newton/solver_health.py; KestrelPPO.discards; user
    12-20 "故障直接结束这个环境的都不要了啊") is out of every loss with all its steps in the rollout (discarded_episodes;
    the steps earlier rollouts trained on stay trained): their normalized advantages are 0 and they are left out of the
    normalization's moments and the advantage scale's fit (compute_advantages), their entropy and bound terms are zero
    (_ValidActor), the critic's value of them is their target (_ValidCritic), the split teacher and the value
    normalization's statistics leave them out (``current_valid``, ``valid``). The ending keeps its done, so no other
    episode's GAE reaches into them."""

    def __init__(self, alg, layout: BlockLayout, *, distributed: bool) -> None:
        if alg.entropy_coef != 1.0:
            raise ValueError("SAPG carries the entropy coefficients per block; PPO's entropy_coef must be 1")
        if alg.normalize_advantage_per_mini_batch:
            raise ValueError("SAPG normalizes the advantages over the whole rollout")
        if alg.actor_loss_mask is not None:
            raise ValueError("SAPG does not combine with the control mask")
        self.alg, self.layout, self.config = alg, layout, layout.config
        self.device = alg.device
        self.distributed = distributed
        self.updates = 0
        # (blocks, action groups): every block's entropy coefficient of each group of the actor's sampled latent.
        std_table = getattr(alg.actor, "block_log_std", None)
        if std_table is None:
            raise ValueError("SAPG needs the actor's per-block log std table")
        self.coefficients = self.config.entropy_coefficients(std_table.shape[-1]).to(self.device)
        # The std readouts' channels (finish_update): the arm's (the layout's base) and the hand's latent columns.
        base_dim = action_layout_of_width(std_table.shape[-1]).base_dim
        self._std_channels = (("arm", slice(0, base_dim)), ("hand", slice(base_dim, std_table.shape[-1])))
        self.metrics = Metrics(self.device)
        # Per block the minibatches' rows, summed entropies and std groups of this update (record_minibatch).
        self._block_sums = None
        # Every block's training-lane count on the device (record_step's counts, without a host value per step).
        self._block_counts = [torch.tensor(size, device=self.device) for size in layout.sizes]
        # Set by compute_advantages, cleared by finish_update: minibatches need this rollout's normalized advantages.
        self.advantages_ready = False
        # The current minibatch (its generator and begin_minibatch): block labels and stored log-probabilities.
        self.current_blocks: torch.Tensor | None = None
        self.current_old_log_prob: torch.Tensor | None = None
        # The rollout's (steps, envs) steps outside the discarded episodes (compute_advantages); the current minibatch's
        # and its return targets (_ValidActor, _ValidCritic, the split teacher).
        self.valid: torch.Tensor | None = None
        self.current_valid: torch.Tensor | None = None
        self.current_returns: torch.Tensor | None = None

    def contract(self) -> dict:
        return self.config.contract()

    def state_dict(self) -> dict:
        return {"contract": self.contract(), "updates": self.updates}

    def load_state_dict(self, state: dict) -> None:
        if (not isinstance(state, dict) or set(state) != {"contract", "updates"}
                or state["contract"] != self.contract()):
            raise ValueError("The checkpoint was not trained with this SAPG configuration")
        if type(state["updates"]) is not int or state["updates"] < 0:
            raise ValueError("The saved SAPG update count is invalid")
        self.updates = state["updates"]

    # -- rollout ------------------------------------------------------------------------------------------------------
    def record_step(self, rewards: torch.Tensor) -> None:
        """One step of every lane: the per-block reward readouts. A block's lanes are one contiguous range: its rows are
        copied out as they are (the values, order and fresh allocation that selecting them by their block id gave, so
        the same sum) without the selection's host synchronization."""
        reward = rewards.reshape(-1).double()
        if reward.shape[0] != self.layout.num_envs:
            raise ValueError("The SAPG reward readouts need one reward per training lane")
        for index, rows in enumerate(self.layout.slices):
            self.metrics.add(f"sapg/reward_block{index}", reward[rows].clone().sum(), self._block_counts[index])

    @torch.no_grad()
    def compute_advantages(self, weighting) -> dict | None:
        """Every block's own on-policy rows from the raw GAE in storage, weighted by ``weighting`` (Kestrel's
        conditional advantage scale, None without) and normalized as plain PPO: one mean / std over every rank's steps
        outside the discarded episodes, their advantage 0. Replaces storage.advantages with the normalized rows.
        Returns the advantage scale's statistics (None without a scale)."""
        from .distributed_normalization import normalize_valid_advantages

        alg, st = self.alg, self.alg.storage
        raw = st.advantages.reshape(-1)
        self.valid = ~discarded_episodes(alg.discards, st.dones)
        valid = self.valid.reshape(-1)
        discarded = (~valid).sum()
        # The discarded episodes' buffered steps, per rank and as a share (the faults themselves: Metrics/solver).
        self.metrics.add("solver/discarded_steps_per_rank", discarded, 1)
        self.metrics.add("solver/discarded_step_share", discarded, valid.numel())
        stats = None
        if weighting is not None:
            weighted, stats = weighting.weights(alg.scale_rows(), raw, valid)
        else:
            weighted = raw
        normalized = normalize_valid_advantages(weighted, valid, alg.is_multi_gpu)
        st.advantages = normalized.reshape(st.advantages.shape)
        self.advantages_ready = True
        self._advantage_metrics(raw, weighted, normalized)
        return stats

    def _advantage_metrics(self, raw, weighted, normalized) -> None:
        """RMS and mean of the raw (GAE), scaled and normalized on-policy advantages per block."""
        steps = self.alg.storage.num_transitions_per_env
        for index, columns in enumerate(self.layout.slices):
            for label, values in (("raw", raw), ("scaled", weighted), ("normalized", normalized)):
                part = values.reshape(steps, -1)[:, columns].double()
                if label != "normalized":
                    self.metrics.add_rms(f"sapg/advantage_{label}_rms_block{index}", part.square().sum(), part.numel())
                self.metrics.add(f"sapg/advantage_{label}_mean_block{index}", part.sum(), part.numel())

    # -- update -------------------------------------------------------------------------------------------------------
    def actor_view(self, actor) -> _SapgActor:
        return _SapgActor(actor, self)

    def valid_actor(self, actor) -> _ValidActor:
        return _ValidActor(actor, self)

    def valid_critic(self, critic) -> _ValidCritic:
        return _ValidCritic(critic, self)

    def _require_advantages(self) -> None:
        if not self.advantages_ready:
            raise RuntimeError("SAPG minibatches need this rollout's normalized advantages (compute_advantages)")

    def mini_batch_generator(self, num_mini_batches: int, num_epochs: int = 8):
        """Shuffled flat minibatches over the rollout's rows, one permutation for every epoch (rsl_rl's generator); each
        records its stored log-probabilities for the clip readout."""
        self._require_advantages()
        st = self.alg.storage
        rows = {"observations": st.observations.flatten(0, 1), "actions": st.actions.flatten(0, 1),
                "values": st.values.flatten(0, 1), "returns": st.returns.flatten(0, 1),
                "advantages": st.advantages.flatten(0, 1), "old_actions_log_prob": st.actions_log_prob.flatten(0, 1),
                "old_distribution_params": tuple(param.flatten(0, 1) for param in st.distribution_params),
                "valid": self.valid.flatten(0, 1)}
        size = rows["actions"].shape[0] // num_mini_batches
        indices = torch.randperm(num_mini_batches * size, requires_grad=False, device=self.device)
        for _ in range(num_epochs):
            for index in range(num_mini_batches):
                chosen = indices[index * size:(index + 1) * size]
                fields = {name: (tuple(part[chosen] for part in value) if isinstance(value, tuple) else value[chosen])
                          for name, value in rows.items()}
                # Read by this minibatch's actor and critic views; rsl_rl consumes one batch at a time.
                self.current_old_log_prob = fields["old_actions_log_prob"].reshape(-1)
                self.current_valid, self.current_returns = fields["valid"], fields["returns"]
                yield RolloutStorage.Batch(
                    observations=fields["observations"], actions=fields["actions"], values=fields["values"],
                    advantages=fields["advantages"], returns=fields["returns"],
                    old_actions_log_prob=fields["old_actions_log_prob"],
                    old_distribution_params=fields["old_distribution_params"])

    def recurrent_mini_batch_generator(self, num_mini_batches: int, num_epochs: int = 8):
        """Shuffled 16-step sequence minibatches over the rollout's windows (TruncatedRolloutStorage's), each labelled
        with its lanes' blocks."""
        from .sequence_storage import split_and_pad_trajectories

        self._require_advantages()
        st = self.alg.storage
        length, envs = st.sequence_length, st.num_envs
        windows = st.num_transitions_per_env // length
        st.check_sequences(num_mini_batches)
        st.prepare_memory()
        offsets = torch.arange(length, device=self.device)[:, None]
        for _ in range(num_epochs):
            order = torch.randperm(windows * envs, device=self.device)
            for chosen in torch.tensor_split(order, num_mini_batches):
                lanes = chosen % envs
                times = (chosen // envs * length)[None] + offsets
                dones = st.dones[times, lanes]
                observations, masks = split_and_pad_trajectories(st.observations[times, lanes], dones)
                hidden = st.start_states(times, lanes, dones)
                old_log_prob = st.actions_log_prob[times, lanes]
                # Read by this minibatch's actor view and KL record, in the (steps, lanes) layout of the unpadded output.
                self.current_blocks = self.layout.train_block[lanes][None].expand(length, -1).clone()
                self.current_old_log_prob = old_log_prob.reshape(-1)
                returns = st.returns[times, lanes]
                self.current_valid, self.current_returns = self.valid[times, lanes], returns
                yield RolloutStorage.Batch(
                    observations=observations, masks=masks, hidden_states=tuple(hidden),
                    actions=st.actions[times, lanes], values=st.values[times, lanes],
                    advantages=st.advantages[times, lanes], returns=returns,
                    old_actions_log_prob=old_log_prob,
                    old_distribution_params=tuple(part[times, lanes] for part in st.distribution_params))

    @contextlib.contextmanager
    def part(self, lanes: slice):
        """The current sequence minibatch's labels of its lanes ``lanes`` alone (KestrelPPO._accumulated_update)."""
        whole = self.current_blocks, self.current_old_log_prob, self.current_valid, self.current_returns
        blocks, old_log_prob, valid, returns = whole
        self.current_blocks, self.current_valid, self.current_returns = blocks[:, lanes], valid[:, lanes], returns[:, lanes]
        self.current_old_log_prob = old_log_prob.view(len(blocks), -1)[:, lanes].reshape(-1)
        try:
            yield
        finally:
            self.current_blocks, self.current_old_log_prob, self.current_valid, self.current_returns = whole

    def _groups(self):
        for index in range(self.config.blocks):
            yield f"block{index}", self.current_blocks == index

    def begin_minibatch(self, obs, masks=None) -> None:
        if masks is None:
            self.current_blocks = block_ids(obs)
        elif self.current_blocks is None or self.current_blocks.shape[0] != masks.shape[0]:
            # Sequence minibatches: the generator labelled every (step, lane) of the unpadded output.
            raise RuntimeError("The recurrent SAPG minibatch has no labels for its sequences")
        if self.current_old_log_prob is None or self.current_old_log_prob.numel() != self.current_blocks.numel():
            raise RuntimeError("The SAPG minibatch labels do not match the actor's observations")

    def record_minibatch(self, entropy: torch.Tensor, std: torch.Tensor) -> None:
        # A D2 actor samples 28 latents (palm, net drives): its groups are pose and net (the "fingers" columns).
        groups = [(group, columns) for group, columns in std_groups(std.shape[-1]) if columns.start < std.shape[-1]]
        entropy = entropy.double()
        rows = torch.stack((torch.ones_like(entropy), entropy, *(std[..., columns].double().mean(-1) for _, columns in groups)), -1)
        sums = rows.new_zeros(self.config.blocks, rows.shape[-1])
        sums.index_add_(0, self.current_blocks.reshape(-1), rows.view(-1, rows.shape[-1]))
        self._block_names = ("entropy", *(f"std_{group}" for group, _ in groups))
        self._block_sums = sums if self._block_sums is None else self._block_sums + sums

    def record_ratio(self, log_prob: torch.Tensor) -> None:
        """The clip fraction from the actor's own log-probabilities: |ratio - 1| > eps over the minibatch's rows."""
        log_ratio = log_prob.reshape(-1) - self.current_old_log_prob
        eps = self.alg.clip_param
        clipped = ((torch.exp(log_ratio) - 1).abs() > eps).double()
        self.metrics.add("sapg/clip_fraction_on_policy", clipped.sum(), clipped.numel())

    def record_kl(self, old_params, new_params) -> None:
        if not isinstance(old_params, (tuple, list)) or len(old_params) != 2 or self.current_blocks is None:
            return
        kl = per_sample_kl(old_params, new_params).double()
        valid = self.current_valid.reshape(self.current_blocks.shape)    # the schedule's rows (ppo.py record_kl)
        for name, mask in self._groups():
            rows = mask & valid
            self.metrics.add(f"sapg/kl_{name}", torch.where(rows, kl, 0.0).sum(), rows.sum())

    @torch.no_grad()
    def record_std_table(self) -> None:
        """Per block and channel the largest std over the channel's latents and the number of latents at the cap (log
        std >= LOG_STD_CAP after the projection; core/rl/ppo.py): device values in this update's metrics (one entry per
        rank, every rank's table is the same), read with the update's one transfer."""
        from .model.model import LOG_STD_CAP

        log_std = self.alg.actor.block_log_std.detach()
        one = torch.ones((), dtype=torch.float64, device=self.device)
        for channel, columns in self._std_channels:
            part = log_std[:, columns]
            largest = part.amax(dim=-1).exp().double()
            capped = (part >= LOG_STD_CAP).sum(dim=-1).double()
            for block in range(self.config.blocks):
                self.metrics.add(f"sapg/std_max_{channel}_block{block}", largest[block], one)
                self.metrics.add(f"sapg/std_at_cap_{channel}_block{block}", capped[block], one)

    def finish_update(self) -> dict[str, float]:
        self.record_std_table()
        if self._block_sums is not None:
            for index, (count, *totals) in enumerate(self._block_sums.unbind(0)):
                for name, total in zip(self._block_names, totals):
                    self.metrics.add(f"sapg/{name}_block{index}", total, count)
            self._block_sums = None
        self.advantages_ready = False
        self.current_blocks = self.current_old_log_prob = self.current_valid = self.current_returns = self.valid = None
        self.updates += 1
        return self.metrics.report(self.distributed)

    def record_outcomes(self, env_ids: torch.Tensor, success: torch.Tensor,
                        terminations: dict[str, torch.Tensor] | None = None, mask: torch.Tensor | None = None) -> None:
        """Training-lane episode outcomes per block (monitoring only): success and, given the termination manager's
        terms at the ending step, the share of episodes each term ended (sapg/termination_<term>_block<b>). The episodes
        outside ``mask`` (env_ids' shape; None: every one) count in no block, so a caller passes its ending episodes
        without selecting them on the host. Boolean outcomes are summed as 0 / 1 over every row (exact in any order: the
        sums of the selected rows); others over the selected rows."""
        blocks = self.layout.train_block[env_ids]
        if mask is not None:
            blocks = torch.where(mask, blocks, -1)
        columns = [("success", success)] + [(f"termination_{name}", flags) for name, flags in (terminations or {}).items()
                                            if name != "success"]
        for index in range(self.config.blocks):
            selected = blocks == index
            count = selected.sum()
            for name, values in columns:
                self.metrics.add(f"sapg/{name}_block{index}", _selected_sum(values, selected), count)


__all__ = [
    "ENTROPY_LADDERS",
    "POLICY_BLOCK_GROUP",
    "RECIPE",
    "BlockLayout",
    "LeaderFollowerUpdate",
    "SapgConfig",
    "bind_policy_blocks",
    "block_ids",
    "check_block_objects",
    "configure_runner_cfg",
    "per_sample_kl",
    "preserved_buffers",
    "sapg_config",
    "validate_train_cfg",
]

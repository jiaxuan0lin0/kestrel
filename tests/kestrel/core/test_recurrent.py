"""The recurrent actor and critic, their sequence storage and their SAPG, pool and high-pass paths (LSTM line port)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import split_and_pad_trajectories as upstream_split_and_pad
from tensordict import TensorDict

import manipulation.tasks.kestrel.core.rl.model.model as models
from manipulation.tasks.kestrel.core.checkpoint.shared_contract import head_layout
from manipulation.tasks.kestrel.core.mdp.observations import POLICY_OBSERVATION_DIM
from manipulation.tasks.kestrel.core.rl import sapg
from manipulation.tasks.kestrel.core.rl.init_donor import default_initialized_entries
from manipulation.tasks.kestrel.core.rl.model.model import OBJECT_INDEX_COLUMN
from manipulation.tasks.kestrel.core.rl.model.recurrent import RecurrentPointNetModel
from manipulation.tasks.kestrel.core.rl.runner_cfg import SqrtGaussianDistributionCfg
from manipulation.tasks.kestrel.core.rl.sapg import POLICY_BLOCK_GROUP as KEY
from manipulation.tasks.kestrel.core.rl.sequence_storage import (
    TruncatedRolloutStorage,
    split_and_pad_trajectories,
)

CONFIG = sapg.SapgConfig()
LEADER = CONFIG.leader
STEPS = 32
LANES = 8


def _obs(count, blocks, generator=None):
    policy = torch.randn(count, POLICY_OBSERVATION_DIM, generator=generator)
    policy[:, OBJECT_INDEX_COLUMN] = 0.0
    return TensorDict({"policy": policy, "progress": torch.randn(count, 3, generator=generator),
                       "contact_memory_context": torch.rand(count, 4, generator=generator),
                       KEY: blocks.float()[:, None].clone()}, batch_size=[count])


def _models(blocks=True, norm=True, direct=False):
    torch.manual_seed(0)
    obs = _obs(4, torch.zeros(4, dtype=torch.long))
    extra = dict(policy_block_group=KEY, policy_blocks=CONFIG.blocks,
                 policy_block_embedding_dim=CONFIG.embedding_dim) if blocks else {}
    groups = {"actor": ["policy"] + ([KEY] if blocks else []),
              "critic": ["policy", "progress", "contact_memory_context"] + ([KEY] if blocks else [])}
    actor = RecurrentPointNetModel(obs, groups, "actor", 50, hidden_dims=[32, 16], distribution_cfg=SqrtGaussianDistributionCfg().to_dict(),
                                   recurrent_hidden_size=24, recurrent_output_layer_norm=norm, **extra)
    critic = RecurrentPointNetModel(obs, groups, "critic", 1, hidden_dims=[32, 16], recurrent_hidden_size=24, recurrent_bypass_groups=("contact_memory_context",),
                                    recurrent_output_layer_norm=norm, recurrent_inputs_to_heads=direct, **extra)
    return actor, critic


def _perturb_norms(*models, seed=3):
    """Output norms away from their construction values (weight 1, bias 0), so the checks see the norm."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for model in models:
            norm = model.recurrent_output_norm
            norm.weight.copy_(1.0 + 0.5 * torch.randn(norm.weight.shape, generator=generator))
            norm.bias.copy_(0.3 * torch.randn(norm.bias.shape, generator=generator))


def test_split_and_pad_matches_upstream():
    torch.manual_seed(1)
    obs = TensorDict({"a": torch.randn(16, 6, 3), "b": torch.randn(16, 6, 1)}, batch_size=[16, 6])
    dones = (torch.rand(16, 6, 1) < 0.2).byte()
    mine, masks = split_and_pad_trajectories(obs, dones)
    theirs, their_masks = upstream_split_and_pad(obs, dones)
    assert torch.equal(masks, their_masks)
    for key in ("a", "b"):
        assert torch.equal(mine[key], theirs[key])


def test_bypass_and_block_enter_the_heads_after_the_recurrence():
    actor, critic = _models()
    assert actor.lstm.input_size == actor._fused_dim() == POLICY_OBSERVATION_DIM - 1
    assert critic.lstm.input_size == critic._fused_dim() == actor._fused_dim() + 3
    assert critic.mlp[0].in_features == 24 + 4 + CONFIG.embedding_dim
    # The actor's mean reads the recurrent output and its block embedding; its std is one vector per block.
    assert actor.mlp[0].in_features == 24 + CONFIG.embedding_dim
    assert actor.block_log_std.shape == (CONFIG.blocks, 50) and critic.block_log_std is None
    assert critic.recurrent_contract()["bypass_groups"] == ["contact_memory_context"]
    for model in (actor, critic):
        assert model.recurrent_contract()["policy_block_embedding"] == "after_recurrence"
        assert "memory" not in model.recurrent_contract()
        assert model.initial_state(LANES)[0].shape == (1, LANES, 24)
    obs = _obs(LANES, torch.zeros(LANES, dtype=torch.long))
    relabelled = obs.clone()
    relabelled[KEY] = torch.full_like(relabelled[KEY], float(LEADER))
    relabelled["contact_memory_context"] = torch.rand(LANES, 4)
    for model in (actor, critic):
        state = model.initial_state(LANES)
        first = model.get_latent(obs, hidden_state=state)
        second = model.get_latent(relabelled, hidden_state=state)
        # The memory part is identical bit for bit; the block (and the critic's bypass columns) differ.
        assert torch.equal(first[:, :24], second[:, :24])
        assert not torch.allclose(first, second)


def _rollout(actor, critic, steps=STEPS, lanes=LANES, warmup=5, seed=2):
    """Collect a rollout like PPO.act / process_env_step; returns the storage and the per-step act-time outputs."""
    generator = torch.Generator().manual_seed(seed)
    layout = sapg.BlockLayout(lanes, CONFIG, "cpu")
    blocks = layout.train_block
    for model in (actor, critic):
        model.ensure_memory(lanes)
    with torch.inference_mode():
        for _ in range(warmup):
            obs = _obs(lanes, blocks, generator)
            actor(obs, stochastic_output=True)
            critic(obs)
        dones = (torch.rand(steps, lanes, generator=generator) < 0.15)
        storage = RolloutStorage("rl", lanes, steps, _obs(lanes, blocks), [50], "cpu")
        storage.__class__ = TruncatedRolloutStorage
        start = tuple(tuple(value.clone() for value in model.get_hidden_state()) for model in (actor, critic))
        outputs = {"mean": [], "std": [], "value": []}
        observations = []
        for t in range(steps):
            obs = _obs(lanes, blocks, generator)
            observations.append(obs)
            transition = RolloutStorage.Transition()
            transition.hidden_states = (actor.get_hidden_state(), critic.get_hidden_state())
            transition.actions = actor(obs, stochastic_output=True)
            transition.values = critic(obs)
            transition.actions_log_prob = actor.get_output_log_prob(transition.actions)
            transition.distribution_params = tuple(p.clone() for p in actor.output_distribution_params)
            transition.observations = obs
            transition.rewards = torch.randn(lanes, generator=generator)
            transition.dones = dones[t].float()
            outputs["mean"].append(actor.output_mean.clone())
            outputs["std"].append(actor.output_std.clone())
            outputs["value"].append(transition.values.clone())
            storage.add_transition(transition)
            actor.reset(dones[t])
            critic.reset(dones[t])
        last = _obs(lanes, blocks, generator)
    return storage, {k: torch.stack(v) for k, v in outputs.items()}, layout, start, observations, last, dones


@pytest.mark.parametrize("direct", (False, True))
def test_sequence_replay_equals_the_rollout(direct):
    actor, critic = _models(direct=direct)
    _perturb_norms(actor, critic)
    storage, outputs, *_ = _rollout(actor, critic)
    lanes = torch.arange(LANES)
    for start in range(0, STEPS, 16):
        padded, masks, (actor_state, critic_state) = storage.window(start, lanes)
        # The PPO update's sequence forward from the window's saved memory.
        actor(padded, masks=masks, hidden_state=actor_state, stochastic_output=True)
        _, value = critic.sequence_head(padded, masks, critic_state)
        window = slice(start, start + 16)
        torch.testing.assert_close(actor.output_mean, outputs["mean"][window], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(actor.output_std, outputs["std"][window], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(value, outputs["value"][window], rtol=1e-5, atol=1e-5)


def test_recurrent_minibatches_cover_every_window_once_per_epoch():
    actor, critic = _models()
    storage, outputs, *_ = _rollout(actor, critic)
    storage.advantages = torch.randn_like(storage.values)
    seen = 0
    for batch in storage.recurrent_mini_batch_generator(3, 1):
        actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0], stochastic_output=True)
        torch.testing.assert_close(actor.output_mean, batch.old_distribution_params[0], rtol=1e-5, atol=1e-5)
        values = critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
        torch.testing.assert_close(values, batch.values, rtol=1e-5, atol=1e-5)
        seen += batch.actions.shape[1]
    assert seen == LANES * STEPS // 16


def _alg(actor, critic, storage):
    return SimpleNamespace(storage=storage, critic=critic, actor=actor, gamma=0.9, device="cpu", entropy_coef=1.0,
                           normalize_advantage_per_mini_batch=False, actor_loss_mask=None, is_multi_gpu=False,
                           clip_param=0.2, discards=torch.zeros(storage.num_transitions_per_env, storage.num_envs,
                                                                dtype=torch.bool))


def test_sapg_sequence_minibatches_are_the_rollout_windows_labelled_with_their_blocks():
    actor, critic = _models()
    storage, _, layout, *_ = _rollout(actor, critic)
    storage.advantages = torch.randn_like(storage.values)
    raw = storage.advantages.clone().reshape(-1)
    update = sapg.LeaderFollowerUpdate(_alg(actor, critic, storage), layout, distributed=False)
    update.compute_advantages(None)
    torch.testing.assert_close(storage.advantages.reshape(-1), (raw - raw.mean()) / (raw.std() + 1e-8))
    seen, blocks = 0, []
    for batch in update.recurrent_mini_batch_generator(4, 1):
        update.begin_minibatch(batch.observations, batch.masks)
        # Each (step, lane) label is the block id the heads read.
        heads = actor._head_observations(batch.observations, batch.masks)
        assert torch.equal(update.current_blocks, heads[KEY][..., 0].long())
        actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0], stochastic_output=True)
        torch.testing.assert_close(actor.output_mean, batch.old_distribution_params[0], rtol=1e-5, atol=1e-5)
        # Before any step every row's ratio is exactly 1: the stored log-probability of the actor's distribution.
        log_prob = actor.get_output_log_prob(batch.actions)
        torch.testing.assert_close(log_prob.reshape(-1), update.current_old_log_prob, rtol=1e-5, atol=1e-4)
        values = critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
        torch.testing.assert_close(values, batch.values, rtol=1e-5, atol=1e-5)
        seen += batch.actions.shape[1]
        blocks.append(update.current_blocks[0])
    assert seen == LANES * STEPS // 16
    windows = STEPS // 16
    assert torch.equal(torch.bincount(torch.cat(blocks), minlength=4),
                       torch.bincount(layout.train_block, minlength=4) * windows)


def test_restore_memory_is_copy_on_write():
    actor, _ = _models()
    actor.ensure_memory(LANES)
    with torch.inference_mode():
        actor(_obs(LANES, torch.zeros(LANES, dtype=torch.long)), stochastic_output=True)
    saved = actor.get_hidden_state()
    before = tuple(value.clone() for value in saved)
    actor.restore_memory(torch.tensor([1, 3]), tuple(torch.ones(1, 2, 24) for _ in range(2)))
    assert all(torch.equal(a, b) for a, b in zip(saved, before))
    assert bool((actor.get_hidden_state()[0][:, [1, 3]] == 1).all())
    with pytest.raises(ValueError, match="selected lanes"):  # one memory stream per lane
        actor.restore_memory(torch.tensor([1, 3]), tuple(torch.ones(CONFIG.blocks, 2, 24) for _ in range(2)))


def test_paired_codec_layout_and_capture_modes():
    """The paired frame: physics, each model's burn-in window start h/c and the window length (continuation_pool/
    burn_in.py); a pre-step frame's window ends before this act's observation, a terminal one's after it. The replay and
    the restore: tests/kestrel/task/test_pool_burn_in.py."""
    from manipulation.tasks.kestrel.task.pool.burn_in import BurnIn
    from manipulation.tasks.kestrel.task.pool.paired_memory import (
        PairedMemoryCodec,
    )
    from tests.kestrel.task.pool_fakes import paired_frames

    actor, critic = _models()

    class Physical:
        width = 3
        layout = [("x", [3], 0, 3)]
        columns = {"x": slice(0, 3)}

        def attach_memory(self, width):
            self.memory_width = width

        def capture(self, ids, memory=None, into=None):
            return paired_frames(ids.float()[:, None].expand(-1, 3).clone(), memory, self.memory_width)

        def state_dict(self):
            return {"layout": self.layout}

    alg = SimpleNamespace(actor=actor, critic=critic)
    codec = PairedMemoryCodec(Physical(), alg, LANES)
    assert codec.width == 3 + 4 * 24 + 1 and alg.paired_memory is codec
    assert [entry[1] for entry in codec.layout[1:]] == [[1, 24]] * 4 + [[]]  # one memory stream per model, the length
    obs = _obs(LANES, torch.arange(LANES) % CONFIG.blocks)
    burn = BurnIn((actor, critic), obs, torch.arange(LANES), steps=16, cadence=16, hold=2)
    codec.burn_in, codec.record_slot = burn, torch.arange(LANES)
    burn.begin_episodes(torch.arange(LANES))
    ids = torch.tensor([2, 5])
    with torch.inference_mode():
        for step in range(6):
            burn.begin_step((actor.get_hidden_state(), critic.get_hidden_state()), step % 16 == 0)
            if step == 5:
                pre = codec.capture(ids)
            burn.push(obs)
            actor(obs, stochastic_output=True)
            critic(obs)
        with codec.terminal_frames():
            live = codec.capture(ids)
    # Six steps into the episode: the windows reach its start (zero start memory), 5 and 6 observations.
    assert torch.equal(pre[:, :3], ids.float()[:, None].expand(-1, 3)) and not bool(pre[:, 3:-1].any())
    assert codec.window_length(pre).tolist() == [5, 5] and codec.window_length(live).tolist() == [6, 6]
    assert codec.capture_counts == {"pre_step": 1, "terminal": 1}


def test_learning_rate_ceiling_clamps_every_assignment():
    from manipulation.tasks.kestrel.core.rl.ppo import KestrelPPO

    alg = KestrelPPO.__new__(KestrelPPO)
    alg.learning_rate_ceiling = 1e-3
    alg.learning_rate = 1e-2
    assert alg.learning_rate == 1e-3
    alg.learning_rate = 3e-4
    assert alg.learning_rate == 3e-4
    alg.learning_rate_ceiling = None
    alg.learning_rate = 1e-2
    assert alg.learning_rate == 1e-2


def test_the_direct_path_hands_the_lstms_input_to_the_head_beside_its_output():
    """The critic's head input is [h_t, x_t, bypass, block]: h_t as without the path, x_t the LSTM's own input of the step, in
    the rollout and in a sequence, and x_t's gradient (the attention's, in the real critic) comes back through both ways."""
    actor, critic = _models(direct=True)
    plain = _models()[1]
    plain.load_state_dict({key: value if value.shape == plain.state_dict()[key].shape else plain.state_dict()[key]
                           for key, value in critic.state_dict().items()})
    width = critic._fused_dim()
    assert critic.lstm.input_size == plain.lstm.input_size == width
    assert critic.mlp[0].in_features == plain.mlp[0].in_features + width == 24 + width + 4 + CONFIG.embedding_dim
    assert critic.recurrent_contract()["inputs_to_heads"] and not actor.recurrent_contract()["inputs_to_heads"]
    layout = [(block["block"], block["width"]) for block in head_layout(critic, {"contact_memory_context": tuple("abcd")})]
    assert layout == [("recurrent_output", 24), ("recurrent_input", width), ("contact_memory_context", 4),
                      ("policy_block_embedding", CONFIG.embedding_dim)]
    storage, *_ = _rollout(actor, critic, warmup=0)
    padded, masks, (_, state) = storage.window(16, torch.arange(LANES))
    latent, without = (model.get_latent(padded, masks, state) for model in (critic, plain))
    assert torch.equal(latent[..., :24], without[..., :24]) and torch.equal(latent[..., 24 + width:], without[..., 24:])
    observations = storage.observations[16:32]
    torch.testing.assert_close(latent[..., 24:24 + width], critic._features(observations), rtol=0, atol=0)
    obs = observations[0]
    torch.testing.assert_close(critic.get_latent(obs, hidden_state=critic.initial_state(LANES))[:, 24:24 + width],
                               critic._features(obs), rtol=0, atol=0)
    fused = critic._fused_features
    seen = []
    critic._fused_features = lambda rows, *target: seen.append(fused(rows).requires_grad_()) or seen[-1]
    with torch.no_grad():
        critic.lstm.weight_ih_l0.zero_()
    critic(padded, masks=masks, hidden_state=state).sum().backward()
    # Nothing reaches the memory any more; the head's own weights bring x_t's gradient back.
    assert seen[0].grad.abs().sum() > 0 and critic.lstm.weight_ih_l0.grad.abs().sum() > 0


def test_heads_read_the_normalized_output_and_the_memory_stays_raw():
    actor, critic = _models()
    _perturb_norms(actor, critic)
    obs = _obs(LANES, torch.zeros(LANES, dtype=torch.long))
    for model in (actor, critic):
        assert model.recurrent_contract()["output_norm"] == "layer_norm_affine"
        state = model.initial_state(LANES)
        out, raw_state = model._run_lstm(model._features(obs).unsqueeze(0), state)
        norm = model.recurrent_output_norm
        expected = torch.nn.functional.layer_norm(out.squeeze(0), (24,), norm.weight, norm.bias)
        model.reset()
        model.ensure_memory(LANES)
        torch.testing.assert_close(model.get_latent(obs)[:, :24], expected)
        # The carried memory is the LSTM's own (h, c): h_t before the norm.
        for carried, raw in zip(model.get_hidden_state(), raw_state):
            torch.testing.assert_close(carried, raw)


def test_the_output_norm_draws_nothing_and_can_be_off():
    normed, plain = _models()[0], _models(norm=False)[0]
    with_norm, without = normed.state_dict(), plain.state_dict()
    assert set(with_norm) - set(without) == {"recurrent_output_norm.weight", "recurrent_output_norm.bias"}
    for key, value in without.items():
        assert torch.equal(with_norm[key], value), key
    assert torch.equal(with_norm["recurrent_output_norm.weight"], torch.ones(24))
    assert torch.equal(with_norm["recurrent_output_norm.bias"], torch.zeros(24))
    assert plain.recurrent_output_norm is None and plain.recurrent_contract()["output_norm"] is None
    obs = _obs(LANES, torch.zeros(LANES, dtype=torch.long))
    state = plain.initial_state(LANES)
    out, _ = plain._run_lstm(plain._features(obs).unsqueeze(0), state)
    torch.testing.assert_close(plain.get_latent(obs, hidden_state=state)[:, :24], out.squeeze(0))


def test_a_donor_may_lack_only_the_output_norm():
    actor, _ = _models()
    state = actor.state_dict()
    norm_keys = {"recurrent_output_norm.weight", "recurrent_output_norm.bias"}
    assert default_initialized_entries(actor, state, state) == set()
    old = {key: value for key, value in state.items() if key not in norm_keys}
    assert default_initialized_entries(actor, state, old) == norm_keys
    for broken in ({key: value for key, value in old.items() if key != "mlp.0.bias"},
                   {key: value for key, value in state.items() if key != "recurrent_output_norm.bias"},
                   {**state, "extra.weight": state["mlp.0.bias"]}):
        with pytest.raises(RuntimeError):
            default_initialized_entries(actor, state, broken)
    plain, _ = _models(norm=False)
    with pytest.raises(RuntimeError):
        default_initialized_entries(plain, plain.state_dict(), state)


def test_the_closed_gate_loss_amendment_skips_both_roles_loss_only():
    from manipulation.tasks.kestrel.core.checkpoint.shared_contract import contract_diff
    from manipulation.tasks.kestrel.task.runner import KestrelRunner

    amend = KestrelRunner.RESUME_AMENDMENTS["closed_gate_loss"]
    assert amend("changed") == "changed"
    with pytest.raises(ValueError):
        amend("0.0001")

    def contract(coef, hidden=1024, gate=0.05):
        role = {"recurrent": {"hidden_size": hidden, "closed_gate_loss": {"coef": coef, "gate": gate}}}
        return {"shared": {"model_inputs": {"actor": role, "critic": role}}}

    def differences(live, amendments):
        skip = KestrelRunner.resume_contract_skip(SimpleNamespace(_amendments=amendments))
        return contract_diff(contract(0.0), live, {}, skip=skip)

    assert len(differences(contract(1e-4), {})) == 2
    assert differences(contract(1e-4), {"closed_gate_loss": "changed"}) == []
    assert differences(contract(1e-4, gate=0.01), {})
    assert differences(contract(1e-4, gate=0.01), {"closed_gate_loss": "changed"}) == []
    assert len(differences(contract(1e-4, 512), {"closed_gate_loss": "changed"})) == 2

"""The SAPG block identity after the recurrence (core/rl/model/recurrent.py): the actor's LSTM reads the fused features
only and its heads read the block embedding after it, as the critic's do. The encoder and the memory are shared by every
block: one memory stream per lane, blind to the block (a fresh pass along the lane's history, resets and pool restores
included), a pool frame installs the same memory into a lane of any block, and the D2 split head reads the acting row's
own latent."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

import manipulation.tasks.kestrel.core.rl.model.model as models
from manipulation.tasks.kestrel.core.mdp.observations import POLICY_OBSERVATION_DIM
from manipulation.tasks.kestrel.core.rl import sapg
from manipulation.tasks.kestrel.core.rl.model.d2 import (
    D2_ACTION_DIM,
    D2_GAUSSIAN_DIM,
    SPLIT_GROUP,
    TEACHER_GROUP,
    D2RecurrentPointNetModel,
)
from manipulation.tasks.kestrel.core.rl.model.model import OBJECT_INDEX_COLUMN
from manipulation.tasks.kestrel.core.rl.model.recurrent import RecurrentPointNetModel
from manipulation.tasks.kestrel.core.rl.ppo import KestrelPPO
from manipulation.tasks.kestrel.core.rl.runner_cfg import D2NetSqrtGaussianDistributionCfg
from manipulation.tasks.kestrel.core.rl.sapg import POLICY_BLOCK_GROUP as KEY
from manipulation.tasks.kestrel.core.rl.sequence_storage import TruncatedRolloutStorage
from manipulation.tasks.kestrel.core.rl.split_teacher import SplitTeacher
from tests.kestrel.core.test_d2_actor import _split_state

HIDDEN = 24
LEADER = 3


def observations(count, blocks, generator=None):
    """Every group the SAPG D2 actor and the recurrent critic read, the split teacher's label and the block ids."""
    policy = torch.randn(count, POLICY_OBSERVATION_DIM, generator=generator)
    policy[:, OBJECT_INDEX_COLUMN] = 0.0
    load = torch.rand(count, 22, generator=generator) * (torch.rand(count, 22, generator=generator) < 0.3)
    return TensorDict({"policy": policy, SPLIT_GROUP: _split_state(count, generator), TEACHER_GROUP: load,
                       "progress": torch.randn(count, 3, generator=generator),
                       "contact_memory_context": torch.rand(count, 4, generator=generator),
                       KEY: torch.as_tensor(blocks).float()[:, None].clone()}, batch_size=[count])


def sapg_models(config: sapg.SapgConfig, seed: int = 0):
    """A SAPG D2 actor (one std vector per block, distinct stds, a split head that reads its latent) and a recurrent
    critic with a bypass group."""
    torch.manual_seed(seed)
    obs = observations(4, torch.zeros(4, dtype=torch.long))
    blocks = dict(policy_block_group=KEY, policy_blocks=config.blocks, policy_block_embedding_dim=config.embedding_dim)
    groups = {"actor": ["policy", SPLIT_GROUP, KEY], "critic": ["policy", "progress", "contact_memory_context", KEY]}
    actor = D2RecurrentPointNetModel(obs, groups, "actor", D2_ACTION_DIM, hidden_dims=[32, 16], distribution_cfg=D2NetSqrtGaussianDistributionCfg().to_dict(),
                                     recurrent_hidden_size=HIDDEN, split_head={"hidden_dims": [16]}, **blocks)
    critic = RecurrentPointNetModel(obs, groups, "critic", 1, hidden_dims=[32, 16], recurrent_hidden_size=HIDDEN, recurrent_bypass_groups=("contact_memory_context",),
                                    **blocks)
    with torch.no_grad():
        # Followers wider than the leader; a split head that depends on its latent.
        actor.block_log_std += 0.15 * (config.leader - torch.arange(config.blocks, dtype=torch.float32))[:, None]
        actor.split_head.net[-1].weight.normal_(0.0, 0.5)
    return actor, critic


def sapg_alg(config: sapg.SapgConfig, *, lanes=8, steps=32, mini_batches=2, epochs=1, seed=0, multi_gpu_cfg=None):
    """KestrelPPO with the SAPG D2 actor, its split teacher and the SAPG update over ``lanes`` training
    lanes."""
    actor, critic = sapg_models(config, seed)
    layout = sapg.BlockLayout(lanes, config, "cpu")
    storage = RolloutStorage("rl", lanes, steps, observations(lanes, layout.train_block), [D2_ACTION_DIM], "cpu")
    alg = KestrelPPO(actor, critic, storage, num_learning_epochs=epochs, num_mini_batches=mini_batches,
                      learning_rate=3e-4, desired_kl=0.02, entropy_coef=1.0, gamma=0.99, lam=0.95,
                      multi_gpu_cfg=multi_gpu_cfg)
    distributed = multi_gpu_cfg is not None
    alg.split_teacher = SplitTeacher(alg.actor, distributed=distributed,
                                     world_size=multi_gpu_cfg["world_size"] if distributed else 1)
    alg.sapg = sapg.LeaderFollowerUpdate(alg, layout, distributed=distributed)
    return alg, layout


def sapg_rollout(alg, layout, generator, done_rate=0.1, time_outs=False, returns=True):
    """One PPO rollout of synthetic observations (and PPO's compute_returns unless ``returns`` is false); returns the
    last observation."""
    lanes, steps = alg.storage.num_envs, alg.storage.num_transitions_per_env
    with torch.inference_mode():
        for _ in range(steps):
            obs = observations(lanes, layout.train_block, generator)
            actions = alg.act(obs)
            rewards = -actions[:, 6:].square().mean(-1)
            dones = torch.rand(lanes, generator=generator) < done_rate
            extras = {"time_outs": dones & (torch.rand(lanes, generator=generator) < 0.5)} if time_outs else {}
            extras["discards"] = torch.zeros(lanes, dtype=torch.bool)
            alg.process_env_step(obs, rewards, dones, extras)
        last = observations(lanes, layout.train_block, generator)
        if returns:
            alg.compute_returns(last)
    return last


# ---------------------------------------------------------------------------------------- one memory, step by step


def _rollout(actor, blocks, steps=32, seed=2, restores=((7, 0), (13, 2), (20, 5))):
    """A rollout with in-rollout resets and nonzero pool restores right after them (like the pool's apply_pending): the
    storage with its saved sequence-start memory, the observations, dones, restored memories and h after every step."""
    generator = torch.Generator().manual_seed(seed)
    lanes = len(blocks)
    dones = torch.rand(steps, lanes, generator=generator) < 0.12
    dones[-1] = False
    for step, lane in restores:
        dones[step - 1, lane] = True
    actor.reset()
    actor.ensure_memory(lanes)
    actor.reset()
    storage = RolloutStorage("rl", lanes, steps, observations(lanes, blocks), [D2_ACTION_DIM], "cpu")
    storage.__class__ = TruncatedRolloutStorage
    history, memories, restored = [], [], {}
    with torch.inference_mode():
        for step in range(steps):
            for when, lane in restores:
                if when == step:
                    state = tuple(torch.randn(1, 1, HIDDEN, generator=generator) for _ in range(2))
                    actor.restore_memory(torch.tensor([lane]), state)
                    restored[(step, lane)] = state
            obs = observations(lanes, blocks, generator)
            history.append(obs)
            transition = RolloutStorage.Transition()
            transition.hidden_states = (actor.get_hidden_state(), actor.get_hidden_state())
            transition.actions = actor(obs, stochastic_output=True)
            transition.values = torch.zeros(lanes, 1)
            transition.actions_log_prob = actor.get_output_log_prob(transition.actions)
            transition.distribution_params = tuple(p.clone() for p in actor.output_distribution_params)
            transition.observations = obs
            transition.rewards = torch.zeros(lanes)
            transition.dones = dones[step].float()
            storage.add_transition(transition)
            memories.append(torch.stack([value.clone() for value in actor.get_hidden_state()]))
            actor.reset(dones[step])
    return storage, history, dones, restored, torch.stack(memories)


def _fresh_pass(actor, history, dones, restored, lane):
    """A one-lane pass along ``lane``'s observed history: zero memory at every episode start, the restored memory where
    the pool installed one; the LSTM output of every step."""
    state = actor.initial_state(1)
    outputs = []
    with torch.no_grad():
        for step, obs in enumerate(history):
            if step and bool(dones[step - 1, lane]):
                state = actor.initial_state(1)
            if (step, lane) in restored:
                state = restored[(step, lane)]
            out, state = actor._run_lstm(actor._features(obs[lane:lane + 1]).unsqueeze(0), state)
            outputs.append(out[0, 0])
    return torch.stack(outputs)


CONFIG = sapg.SapgConfig()
BLOCKS = sapg.BlockLayout(8, CONFIG, "cpu").train_block


def test_the_actor_lstm_reads_the_fused_features_and_its_heads_the_block_embedding():
    actor, critic = sapg_models(CONFIG)
    for model in (actor, critic):
        assert model.lstm.input_size == model._fused_dim(), "no block embedding at the LSTM input"
        assert model.recurrent_contract()["policy_block_embedding"] == "after_recurrence"
        assert "memory" not in model.recurrent_contract()
    assert actor._get_latent_dim() == actor.mlp[0].in_features == HIDDEN + CONFIG.embedding_dim
    # The split head reads the same latent (embedding included) and the split state's p and f (2 x 22).
    assert actor.split_head.net[0].in_features == HIDDEN + CONFIG.embedding_dim + 2 * 22
    for name in ("identity_before_recurrence", "memory_streams", "has_memory_bank", "initial_memory", "leader_block",
                 "leader_latent", "leader_latent_of_last_forward", "leader_stats_of_last_forward",
                 "sequence_policy_stats", "release_sequence_cache"):
        assert not hasattr(actor, name), name
    actor.ensure_memory(len(BLOCKS))
    assert all(value.shape == (1, len(BLOCKS), HIDDEN) for value in actor.get_hidden_state()), "one stream per lane"
    with pytest.raises(ValueError, match="hidden/cell state shape"):
        actor.set_hidden_state(tuple(torch.zeros(CONFIG.blocks, len(BLOCKS), HIDDEN) for _ in range(2)))


def test_the_memory_is_a_fresh_pass_along_the_lane_history_and_blind_to_the_block():
    actor, _ = sapg_models(CONFIG)
    _, history, dones, restored, memories = _rollout(actor, BLOCKS)
    for lane in range(len(BLOCKS)):
        torch.testing.assert_close(memories[:, 0, 0, lane], _fresh_pass(actor, history, dones, restored, lane),
                                   rtol=1e-5, atol=1e-5)
    # The same observations with other block labels: the memory (h and c) is the same bit for bit.
    _, _, _, _, relabelled = _rollout(actor, (BLOCKS + 1) % CONFIG.blocks)
    assert torch.equal(memories, relabelled)


@pytest.mark.parametrize("terminal", [False, True])
def test_a_pool_frame_installs_the_same_memory_into_lanes_of_two_blocks(terminal):
    """A pre-step or terminal frame restored into a lane of block 0 and a lane of the leader: its burn-in window
    (pool/burn_in.py) replays to the same memory in both (the recurrence is block-independent), and with the
    same observation they keep the same memory and differ only through their block embeddings."""
    from manipulation.tasks.kestrel.task.pool.burn_in import BurnIn
    from manipulation.tasks.kestrel.task.pool.paired_memory import (
        PairedMemoryCodec,
    )
    from tests.kestrel.task.pool_fakes import paired_frames

    actor, critic = sapg_models(CONFIG)
    lanes = len(BLOCKS)

    class Physical:
        width, layout, columns = 1, [("x", [1], 0, 1)], {"x": slice(0, 1)}

        def attach_memory(self, width):
            self.memory_width = width

        def capture(self, ids, memory=None, into=None):
            return paired_frames(torch.zeros(len(ids), 1), memory, self.memory_width)

        def restore(self, ids, packed):
            pass

        def state_dict(self):
            return {}

    alg = SimpleNamespace(actor=actor, critic=critic)
    codec = PairedMemoryCodec(Physical(), alg, lanes)
    assert [entry[1] for entry in codec.layout[1:]] == [[1, HIDDEN]] * 4 + [[]]     # the window start h/c, its length
    generator = torch.Generator().manual_seed(9)
    stream = [observations(lanes, BLOCKS, generator) for _ in range(40)]
    burn = BurnIn((actor, critic), stream[0], torch.arange(lanes), steps=16, cadence=16, hold=2)
    codec.burn_in, codec.record_slot = burn, torch.arange(lanes)
    for model in (actor, critic):
        model.reset()
        model.ensure_memory(lanes)
    burn.begin_episodes(torch.arange(lanes))
    source = torch.tensor([int(torch.nonzero(BLOCKS == 1)[0])])
    with torch.inference_mode():
        for step, obs in enumerate(stream):
            burn.begin_step((actor.get_hidden_state(), critic.get_hidden_state()), step % 16 == 0)
            if step == len(stream) - 1 and not terminal:
                frame = codec.capture(source)
                burn.adopt(source, torch.tensor([True]), torch.tensor([step]), codec.window_length(frame))
            burn.push(obs)
            actor(obs, stochastic_output=True)
            critic(obs)
        if terminal:
            with codec.terminal_frames():
                frame = codec.capture(source)
        length = codec.window_length(frame)
        window = burn.windows(source, length, torch.tensor([not terminal]))
    assert int(length) == (24 if terminal else 23)               # from the boundary at 16
    targets = torch.tensor([int(torch.nonzero(BLOCKS == 0)[0]), int(torch.nonzero(BLOCKS == LEADER)[-1])])
    last = stream[-1].clone()
    last["policy"][targets[1]] = last["policy"][targets[0]]      # the restored episodes' own target condition
    codec.restore(targets, torch.cat((frame, frame)), torch.cat((window, window)), torch.cat((length, length)))
    with torch.inference_mode():
        for model in (actor, critic):
            model.reset(torch.ones(lanes))
        codec.apply_pending(last)
    for model in (actor, critic):
        for value in model.get_hidden_state():
            assert torch.equal(value[:, targets[0]], value[:, targets[1]]) and bool(value[:, targets[0]].any())
    obs = observations(len(BLOCKS), BLOCKS, torch.Generator().manual_seed(10))
    for key in obs.keys():
        if key != KEY:
            obs[key][targets[1]] = obs[key][targets[0]]
    with torch.no_grad():
        actor(obs, stochastic_output=True)
    for k in range(2):
        assert torch.equal(actor.get_hidden_state()[k][:, targets[0]], actor.get_hidden_state()[k][:, targets[1]])
    mean = actor.distribution.mean
    assert not torch.allclose(mean[targets[0]], mean[targets[1]]), "the blocks act through their embeddings"


def test_the_split_head_reads_the_acting_rows_own_latent():
    """Lanes with one observation history and different blocks: one memory, latents that differ in the embedding
    columns only, load estimates of each row's own latent (so they differ across blocks); the update forward's teacher
    latent replays the stored load estimates of every lane."""
    actor, _ = sapg_models(CONFIG)
    generator = torch.Generator().manual_seed(13)
    blocks = torch.tensor([0, 1, 2, 3])
    storage = RolloutStorage("rl", 4, 16, observations(4, blocks), [D2_ACTION_DIM], "cpu")
    storage.__class__ = TruncatedRolloutStorage
    actor.ensure_memory(4)
    with torch.inference_mode():
        for _ in range(16):
            obs = observations(1, blocks[:1], generator).expand(4).clone()
            obs[KEY] = blocks.float()[:, None]
            transition = RolloutStorage.Transition()
            transition.hidden_states = (actor.get_hidden_state(), actor.get_hidden_state())
            latent = actor.get_latent(obs, hidden_state=actor.get_hidden_state())
            action = actor(obs, stochastic_output=True)
            assert torch.equal(latent[:, :HIDDEN], latent[:1, :HIDDEN].expand(4, -1))
            assert torch.equal(action[:, D2_GAUSSIAN_DIM:], actor.load_estimate(latent, obs))
            assert not torch.allclose(action[0, D2_GAUSSIAN_DIM:], action[LEADER, D2_GAUSSIAN_DIM:])
            transition.actions, transition.values = action, torch.zeros(4, 1)
            transition.actions_log_prob = actor.get_output_log_prob(action)
            transition.distribution_params = tuple(p.clone() for p in actor.output_distribution_params)
            transition.observations, transition.rewards, transition.dones = obs, torch.zeros(4), torch.zeros(4)
            storage.add_transition(transition)
    padded, masks, (memory, _) = storage.window(0, torch.arange(4))
    actor(padded, masks=masks, hidden_state=memory, stochastic_output=True)
    cache = actor.update_cache
    load = actor.load_estimate(cache["latent"], cache["head_obs"])
    torch.testing.assert_close(load, storage.actions[..., D2_GAUSSIAN_DIM:], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(actor.distribution.mean, storage.distribution_params[0], rtol=1e-5, atol=1e-5)


def test_a_sapg_update_trains_on_the_on_policy_rows_with_one_memory():
    alg, layout = sapg_alg(CONFIG, mini_batches=2, epochs=2)
    sapg_rollout(alg, layout, torch.Generator().manual_seed(17))
    losses = alg.update()
    assert not any("borrowed" in name or "tether" in name for name in losses)
    assert {f"sapg/kl_block{block}" for block in range(CONFIG.blocks)} <= set(losses)
    assert all(value.shape == (1, len(BLOCKS), HIDDEN) for value in alg.actor.get_hidden_state())


def test_the_model_input_contract_places_the_identity_after_the_actor_recurrence():
    from manipulation.tasks.kestrel.core.checkpoint.shared_contract import head_layout, latent_layout

    actor, critic = sapg_models(CONFIG)
    columns = {"contact_memory_context": tuple(f"c{index}" for index in range(4))}
    actor_latent = latent_layout(actor, ["policy", SPLIT_GROUP, KEY], columns)
    assert [block["block"] for block in actor_latent] == ["policy"]
    assert sum(block["width"] for block in actor_latent) == actor.lstm.input_size
    assert [block["block"] for block in head_layout(actor, columns)] == ["recurrent_output", "policy_block_embedding"]
    assert [block["block"] for block in latent_layout(critic, ["policy", "contact_memory_context", KEY], columns)] \
        == ["policy"]
    assert [block["block"] for block in head_layout(critic, columns)] == ["recurrent_output", "contact_memory_context",
                                                                          "policy_block_embedding"]

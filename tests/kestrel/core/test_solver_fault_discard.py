"""A solver fault discards its episode from PPO (user 12-20; core/rl/sapg.py): every buffered step of the faulted
episode leaves every loss and statistic of the update, and nothing else changes - the lane's next episode, the other
lanes and the GAE of the neighbouring episodes keep their exact values."""
from __future__ import annotations

import torch

from manipulation.tasks.kestrel.core.rl import sapg
from manipulation.tasks.kestrel.core.rl.model.d2 import TEACHER_GROUP
from manipulation.tasks.kestrel.core.rl.value_normalization import ValueNormalization
from tests.kestrel.core.test_sapg_block_std_vector import _alg
from tests.kestrel.core.test_sapg_identity import observations, sapg_alg

CONFIG = sapg.SapgConfig()
STEPS, LANES = 32, 8


def test_the_discarded_episode_is_its_buffered_steps_through_the_fault_only():
    """Lane 0: an ending at 1, a fault at 4 (steps 2-4); lane 1: a fault at step 0 then an ordinary episode; lane 2: no
    ending; lane 3: an episode from before the buffer faulted at 2, the next one ends normally at 5; lane 4: a fault at
    the last step after an ending at 2."""
    dones = torch.zeros(6, 5, dtype=torch.bool)
    discards = torch.zeros(6, 5, dtype=torch.bool)
    for step, lane in ((1, 0), (4, 0), (0, 1), (3, 1), (2, 3), (5, 3), (2, 4), (5, 4)):
        dones[step, lane] = True
    for step, lane in ((4, 0), (0, 1), (2, 3), (5, 4)):
        discards[step, lane] = True
    expected = torch.zeros(6, 5, dtype=torch.bool)
    for step, lane in ((2, 0), (3, 0), (4, 0), (0, 1), (0, 3), (1, 3), (2, 3), (3, 4), (4, 4), (5, 4)):
        expected[step, lane] = True
    assert torch.equal(sapg.discarded_episodes(discards, dones[..., None].byte()), expected)


def _rollout(alg, layout, discards: torch.Tensor):
    """A synthetic rollout with endings at fixed steps; ``discards`` (steps, lanes) marks which endings are faults."""
    generator = torch.Generator().manual_seed(7)
    torch.manual_seed(11)
    dones = torch.zeros(STEPS, LANES, dtype=torch.bool)
    dones[[5, 9, 20, 26], [0, 2, 2, 5]] = True
    with torch.inference_mode():
        for step in range(STEPS):
            obs = observations(LANES, layout.train_block, generator)
            actions = alg.act(obs)
            rewards = -actions[:, 6:].square().mean(-1)
            alg.process_env_step(obs, rewards, dones[step] | discards[step], {"discards": discards[step]})
        return observations(LANES, layout.train_block, generator)


def _trained(discards: torch.Tensor, perturb: torch.Tensor | None):
    """The parameters, returns and normalized advantages after one rollout and one update; ``perturb`` (steps, lanes)
    the steps whose rewards, values and split-teacher labels are replaced by garbage before the returns."""
    alg, layout = sapg_alg(CONFIG, lanes=LANES, steps=STEPS, mini_batches=2, epochs=2)
    last = _rollout(alg, layout, discards)
    st = alg.storage
    with torch.inference_mode():
        if perturb is not None:
            st.rewards[perturb] = 1.0e3
            st.values[perturb] = -50.0
            st.observations[TEACHER_GROUP][perturb] = 7.0
        alg.compute_returns(last)
    returns, advantages = st.returns.clone(), st.advantages.clone()
    losses = alg.update()
    parameters = [p.detach().clone() for p in (*alg.actor.parameters(), *alg.critic.parameters())]
    return parameters, returns, advantages, losses, alg


def test_a_discarded_episode_leaves_every_loss_and_nothing_else_changes():
    """Lane 3's episode from before the buffer faults at step 12 (its next episode runs from 13), lane 6's at 30 (its
    next from 31). Garbage rewards, values and split-teacher labels on exactly those episodes' steps change no
    parameter, no return or advantage outside them and no value-normalization statistic; without the discard the same
    garbage changes the update."""
    discards = torch.zeros(STEPS, LANES, dtype=torch.bool)
    discards[12, 3] = discards[30, 6] = True
    episode = torch.zeros(STEPS, LANES, dtype=torch.bool)
    episode[:13, 3] = True
    episode[:31, 6] = True
    clean, returns, advantages, losses, alg = _trained(discards, None)
    dirty, returns_dirty, advantages_dirty, _, alg_dirty = _trained(discards, episode)
    # GAE of every other step (the lanes' next episodes, the other lanes) is unchanged; the episode's advantages are 0.
    outside = ~episode
    assert torch.equal(returns[outside], returns_dirty[outside])
    assert not torch.equal(returns[episode], returns_dirty[episode])
    assert torch.equal(advantages[outside], advantages_dirty[outside])
    assert advantages[episode].eq(0.0).all() and advantages_dirty[episode].eq(0.0).all()
    # Every parameter (actor, split head, critic) and the value normalization are exactly the same.
    assert all(torch.equal(a, b) for a, b in zip(clean, dirty, strict=True))
    for name in ("mean", "var", "count"):
        assert torch.equal(getattr(alg.critic.value_normalization, name),
                           getattr(alg_dirty.critic.value_normalization, name))
    # The counter: the discarded steps of this rank and their share.
    assert losses["solver/discarded_steps_per_rank"] == float(episode.sum())
    assert abs(losses["solver/discarded_step_share"] - float(episode.sum()) / episode.numel()) < 1e-12
    # Control: without the discard (same endings) the garbage reaches the update.
    plain, *_ = _trained(torch.zeros_like(discards), None)
    plain_dirty, *_ = _trained(torch.zeros_like(discards), episode)
    assert not all(torch.equal(a, b) for a, b in zip(plain, plain_dirty, strict=True))


def _scheduled(discards: torch.Tensor, perturb: torch.Tensor | None):
    """One rollout and one epoch_mean update (2 epochs x 2 minibatches); ``perturb`` (steps, lanes) the steps whose
    stored (old) action means are shifted by 3 before the update - read only by the KL."""
    alg, layout = _alg(lanes=LANES, steps=STEPS, mini_batches=2, epochs=2, kl_schedule="epoch_mean")
    last = _rollout(alg, layout, discards)
    with torch.inference_mode():
        alg.compute_returns(last)
        if perturb is not None:
            alg.storage.distribution_params[0][perturb] += 3.0
    losses = alg.update()
    parameters = [p.detach().clone() for p in (*alg.actor.parameters(), *alg.critic.parameters())]
    kls = {key: value for key, value in losses.items() if key.startswith(("kl", "sapg/kl_"))}
    return parameters, kls, alg.learning_rate


def test_a_discarded_episode_moves_neither_the_epoch_rate_nor_the_kl_readouts():
    """Codex p2heads1 Low 1 (12-20): the epoch schedule's KL and the KL readouts (kl, kl_max, the fractions, the epoch
    KLs, sapg/kl_block*) are over the valid rows only - a stale distribution on the discarded episodes' steps changes
    no rate, parameter or readout; on valid rows the same shift moves the rate."""
    discards = torch.zeros(STEPS, LANES, dtype=torch.bool)
    discards[12, 3] = discards[30, 6] = True
    episode = torch.zeros(STEPS, LANES, dtype=torch.bool)
    episode[:13, 3] = True
    episode[:31, 6] = True
    clean, clean_kls, clean_rate = _scheduled(discards, None)
    dirty, dirty_kls, dirty_rate = _scheduled(discards, episode)
    assert dirty_rate == clean_rate and dirty_kls == clean_kls
    assert {"kl", "kl_epoch_last", "sapg/kl_block0"} <= set(clean_kls)
    assert all(torch.equal(a, b) for a, b in zip(clean, dirty, strict=True))
    _, plain_kls, plain_rate = _scheduled(torch.zeros_like(discards), None)
    _, shifted_kls, shifted_rate = _scheduled(torch.zeros_like(discards), episode)
    assert shifted_rate < plain_rate and shifted_kls["kl"] > 10.0 * plain_kls["kl"]


def test_an_epoch_without_a_valid_row_keeps_the_rate():
    alg, _ = _alg(kl_schedule="epoch_mean")
    rate = alg.learning_rate
    alg._schedule_epoch([torch.zeros(2, dtype=torch.float64), torch.zeros(2, dtype=torch.float64)])
    assert alg.learning_rate == rate and alg._epoch_kls == [] and alg._epoch_sensitivity == []
    alg._schedule_epoch([torch.tensor([1.0, 1.0], dtype=torch.float64), torch.tensor([1.0, 3.0], dtype=torch.float64)])
    assert alg._epoch_kls == [0.5] and alg.learning_rate == rate / 1.5      # 2 / 4 rows, above twice 0.016


def test_the_value_normalization_takes_only_the_valid_values():
    values = torch.randn(6, 5, 1)
    valid = torch.rand(6, 5) < 0.7
    masked, selected = ValueNormalization(), ValueNormalization()
    masked.update(values, valid=valid)
    selected.update(values[valid])
    for name in ("mean", "var", "count"):
        torch.testing.assert_close(getattr(masked, name), getattr(selected, name), rtol=1e-12, atol=1e-12)

"""agent.micro_batches (core/rl/ppo.py KestrelPPO._accumulated_update): a minibatch's gradient accumulated over parts of its lanes is
the gradient of the whole minibatch, and everything taken once per minibatch - the KL, the split teacher's step, the statistics - is the
same."""
from __future__ import annotations

import contextlib

import pytest
import torch
from rsl_rl.storage import RolloutStorage

from manipulation.tasks.kestrel.core.control.command_chain import COMMAND_CHAIN_KEY, ArmChainConstants
from manipulation.tasks.kestrel.core.rl import sapg
from manipulation.tasks.kestrel.core.rl.gate_need import GateNeedLog
from manipulation.tasks.kestrel.core.rl.model.action_mapping import ARM_ACTION_LAYOUT
from manipulation.tasks.kestrel.core.rl.model.recurrent import memories
from manipulation.tasks.kestrel.core.rl.ppo import KestrelPPO
from manipulation.tasks.kestrel.core.rl.sequence_storage import minibatch_parts
from manipulation.tasks.kestrel.core.rl.split_teacher import SplitTeacher
from tests.kestrel.task.test_entity_tokens import _each, _models, _observations, _train_cfg

LANES, STEPS, MINI_BATCHES, ACTIONS = 24, 32, 2, ARM_ACTION_LAYOUT.action_dim
CONFIG = sapg.SapgConfig()


def _algorithm(parts, memory, device, dtype="bfloat16"):
    """The recipe's update - SAPG's blocks, the epoch schedule, the bounds loss, the split teacher, shut gates that the closed-gate
    loss pulls on - after one rollout with endings and discarded episodes, the same for every ``parts``."""
    train = _train_cfg(parts=parts) if memory == "one" else _each(parts=parts)
    rows, table = _observations(train, LANES * (STEPS + 1))
    layout = sapg.BlockLayout(LANES, CONFIG, device)
    steps = rows.view(STEPS + 1, LANES)
    steps["policy_block"][:] = layout.train_block.cpu().float()[None, :, None]
    generator = torch.Generator().manual_seed(4)
    chain = torch.randn(LANES * (STEPS + 1), 28, generator=generator)
    rows[COMMAND_CHAIN_KEY] = chain
    if "target_hand_geometry" in rows.keys():
        steps["target_hand_geometry"][:] = steps["target_hand_geometry"][:1].clone()
    rows = rows.to(device)
    steps = rows.view(STEPS + 1, LANES)
    actor, critic = _models(train, rows, table, device, ACTIONS)
    actor.entity_tokens.dtype = critic.entity_tokens.dtype = dtype
    with torch.no_grad():
        for lstm in (*memories(actor), *memories(critic)):
            lstm.bias_ih_l0[:lstm.hidden_size // 3] -= 7.0
    alg = KestrelPPO(actor, critic, RolloutStorage("rl", LANES, STEPS, steps[0], [ACTIONS], device), num_learning_epochs=1,
                      num_mini_batches=MINI_BATCHES, learning_rate=3e-4, desired_kl=0.02, schedule="adaptive", entropy_coef=1.0,
                      kl_schedule="epoch_mean", bounds_loss_coef=1e-2, bounds_loss_soft_bound=0.1, bounds_loss_state_coef=1e-2,
                      bounds_loss_state_allowance=0.01, device=device)
    alg._bounds_loss.bind(ArmChainConstants(
        lower=torch.full((7,), -1.0, device=device), upper=torch.ones(7, device=device), max_speed=torch.ones(7, device=device),
        windup=torch.full((7,), 0.2, device=device), acceleration_step=5.0 / 60.0, dt=1.0 / 60.0))
    alg.split_teacher = SplitTeacher(actor)
    alg.sapg = sapg.LeaderFollowerUpdate(alg, layout, distributed=False)
    alg.gate_need = GateNeedLog({"actor": actor, "critic": critic}, 1, device)
    alg.configure_micro_batches(parts)
    with torch.inference_mode():
        for step in range(STEPS):
            alg.act(steps[step])
            dones = torch.rand(LANES, generator=generator) < 0.12
            extras = {"discards": (dones & (torch.rand(LANES, generator=generator) < 0.3)).to(device)}
            alg.process_env_step(steps[step + 1], torch.randn(LANES, generator=generator).to(device), dones.to(device), extras)
        alg.compute_returns(steps[STEPS])
    return alg


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("memory", ["one", "each"])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_the_parts_of_a_minibatch_give_its_gradient_and_its_statistics(memory, device, dtype, monkeypatch):
    if dtype == "float32":
        monkeypatch.setattr(torch, "autocast", lambda *args, **kwargs: contextlib.nullcontext())
    updates = {}
    for parts in (1, 4):
        torch.manual_seed(3)
        alg = _algorithm(parts, memory, device, dtype)
        names, parameters = zip(*[(f"{role}.{name}", parameter) for role in ("actor", "critic")
                                  for name, parameter in getattr(alg, role).named_parameters()])
        gradients = []
        alg.optimizer.register_step_pre_hook(lambda optimizer, args, kwargs: gradients.append(  # noqa: B023
            [None if p.grad is None else p.grad.clone() for p in parameters]))  # noqa: B023
        torch.manual_seed(5)
        losses = alg.update()
        assert len(gradients) == MINI_BATCHES
        updates[parts] = gradients, losses, alg.sapg.finish_update(), alg.gate_need.take(), alg.learning_rate
    whole, accumulated = updates.values()
    # The first minibatch: the same weights. The keys' bias of an attention has the gradient zero: nothing but rounding.
    error = {name: float((b - a).norm() / a.norm()) for name, a, b in zip(names, whole[0][0], accumulated[0][0])
             if a is not None and float(a.norm()) > 0 and not name.endswith("key.bias")}
    # A bf16 product gives a bf16 gradient, rounded once per part (2^-9): in fp32 the surface tokens' alone.
    rounded = {name: error.pop(name) for name in list(error) if dtype == "float32" and ".surface_tokens." in name}
    assert all(value < 1e-2 for value in rounded.values())
    assert [a is None for a in whole[0][0]] == [b is None for b in accumulated[0][0]]
    worst, *others = sorted(error, key=error.get, reverse=True)
    print(f"\n{device}, {dtype}, memory {memory}: largest relative difference of {len(error)} gradients {error[worst]:.1e} ({worst}), then",
          ", ".join(f"{error[name]:.1e} ({name})" for name in others[:3]))
    assert error[worst] < (1e-4 if dtype == "float32" else 2e-2)
    if dtype == "bfloat16":
        return                                 # after a step on slightly other gradients nothing else has to be the same
    # The losses, the KL, the teacher's step and the diagnostics of the update.
    assert whole[1].keys() == accumulated[1].keys() and whole[2].keys() == accumulated[2].keys()
    assert whole[4] == accumulated[4]
    close = 1e-3                               # a share of the rows: up to two of the 768 may change sides
    for reference, value in ((whole[1], accumulated[1]), (whole[2], accumulated[2])):
        for name in reference:
            if not name.startswith("update_time/"):
                assert value[name] == pytest.approx(reference[name], rel=close, abs=close * (3 if "fraction" in name else 0.1)), name
    for name, reference in whole[3].items():
        torch.testing.assert_close(torch.as_tensor(accumulated[3][name], dtype=torch.float64),
                                   torch.as_tensor(reference, dtype=torch.float64), rtol=close, atol=1e-6 if "need" in name else 1.0)


def test_the_parts_are_whole_lanes_and_carry_their_valid_rows():
    alg = _algorithm(4, "one", "cpu")
    for batch in alg.sapg.recurrent_mini_batch_generator(MINI_BATCHES, 1):
        rows, share, lanes, trajectories = batch.masks.T.nonzero(as_tuple=True), 0.0, [], 0
        for columns, part_share, part in minibatch_parts(batch, 5):                       # 5 parts of 24 lanes: unequal ones
            own = part.masks.T.nonzero(as_tuple=True)
            assert all(torch.equal(a, b) for a, b in zip(own, part.masks.valid_rows))
            assert len(own[0]) == 16 * (columns.stop - columns.start) == part.actions[..., 0].numel()
            assert torch.equal(part.returns, batch.returns[:, columns])
            stop = trajectories + part.masks.shape[1]
            assert torch.equal(part.hidden_states[1][0], batch.hidden_states[1][0][:, trajectories:stop])
            assert torch.equal(part.observations["policy"], batch.observations["policy"][:, trajectories:stop])
            share, trajectories = share + part_share, stop
            lanes += range(columns.start, columns.stop)
        assert share == pytest.approx(1.0) and lanes == list(range(LANES)) and trajectories == batch.masks.shape[1]
        assert all(torch.equal(a, b) for a, b in zip(rows, batch.masks.valid_rows))


def test_parts_need_the_recipes_update():
    alg = _algorithm(1, "one", "cpu")
    for count in (0, 2.0, True):
        with pytest.raises(ValueError, match="positive integer"):
            alg.configure_micro_batches(count)
    alg.kl_schedule = "minibatch"
    with pytest.raises(ValueError, match="epoch_mean"):
        alg.configure_micro_batches(4)

"""The physics draws a continuation-pool restore carries (core/scene/physics_draws.py) and Codex final review #10: a
native episode on an environment that held a donor's physics gets the environment's own startup draws back, its
per-episode draws (the table height) staying its reset's; a reset's reverts and restores reach the simulator in one
write pass."""

from types import SimpleNamespace

import torch

from manipulation.tasks.kestrel.core.scene import physics_draws
from manipulation.tasks.kestrel.task.pool.runtime import ContinuationPool

N = 6


class Term:
    def __init__(self, env, key, field, per_episode=False):
        self.draw_key, self.draw_fields = key, {"value": field}
        if per_episode:
            self.draw_per_episode = True
        self.writes = []
        # The registry binds the solver's graphed model updates (an eager stand-in: no capture).
        sim = env.__dict__.setdefault("sim", SimpleNamespace())
        if not hasattr(sim, "backend_manager"):
            sim.backend_manager = SimpleNamespace(backend=SimpleNamespace(solver=SimpleNamespace(), capture=None))
        physics_draws.register(env, self)

    def write(self, ids):
        self.writes.append((ids.tolist(), self.draw_fields["value"][ids].clone()))


def _env():
    env = SimpleNamespace(num_envs=N)
    startup = torch.arange(N * 2, dtype=torch.float32).view(N, 2)
    density = Term(env, "density", startup.clone())
    table = Term(env, "table_height", torch.zeros(N), per_episode=True)
    return env, startup, density, table


def test_a_native_episode_after_a_restore_gets_its_startup_physics_back():
    env, startup, density, table = _env()
    width = 3
    # Rows of donors into environments 1 and 3: the records, then one write.
    packed = torch.tensor([[100.0, 101.0, 0.004], [300.0, 301.0, -0.002]])
    physics_draws.restore(env, torch.tensor([1, 3]), packed)
    assert density.writes == [] and physics_draws.version(env) == 0
    physics_draws.write(env, torch.tensor([1, 3]))
    assert density.writes[-1][0] == [1, 3] and torch.equal(density.writes[-1][1][0], torch.tensor([100.0, 101.0]))
    assert physics_draws.donors(env).tolist() == [False, True, False, True, False, False]
    # Environment 3 resets natively (its reset drew a new table height) while a new row restores into 5: the revert
    # and the restore reach the simulator in one write over the reset's environments.
    table.draw_fields["value"][3] = 0.007
    version = physics_draws.version(env)
    ids = torch.tensor([3, 5])
    physics_draws.revert(env, ids, torch.tensor([True, False]))
    physics_draws.restore(env, torch.tensor([5]), torch.tensor([[500.0, 501.0, 0.001]]))
    physics_draws.write(env, ids)
    assert torch.equal(density.draw_fields["value"][3], startup[3])
    assert torch.equal(table.draw_fields["value"][3], torch.tensor(0.007))           # the reset's own draw, not reverted
    written_ids, values = density.writes[-1]
    assert written_ids == [3, 5] and torch.equal(values, torch.stack((startup[3], torch.tensor([500.0, 501.0]))))
    assert len(density.writes) == 2 and len(table.writes) == 2                       # one pass per reset
    assert physics_draws.version(env) == version + 1
    assert torch.equal(density.draw_fields["value"][1], torch.tensor([100.0, 101.0]))   # still in its continued episode
    assert physics_draws.donors(env).tolist() == [False, True, False, False, False, True]
    assert width == sum(value[0].numel() for value in physics_draws.fields(env))


def test_the_own_draws_are_a_donors_startup_draw_until_its_revert_and_a_per_episode_draw_as_written():
    """physics_draws.own (the start draw's physics bin reads it before the pool's revert): every environment's own
    record before any restore; after one, a donor environment's startup draw in place of the donor's record, a
    per-episode term's record as it stands (the reset's draw), the others' records - also after a record changes
    outside a restore (a reset's own new draw)."""
    env, startup, density, table = _env()
    ids = torch.tensor([3, 1, 4])
    assert torch.equal(physics_draws.own(env, density, "value", ids), startup[ids])
    physics_draws.restore(env, torch.tensor([1, 3]), torch.tensor([[100.0, 101.0, 0.004], [300.0, 301.0, -0.002]]))
    table.draw_fields["value"][3] = 0.007
    density.draw_fields["value"][4] = torch.tensor([40.0, 41.0])
    assert torch.equal(physics_draws.own(env, density, "value", ids),
                       torch.stack((startup[3], startup[1], torch.tensor([40.0, 41.0]))))
    assert torch.equal(physics_draws.own(env, table, "value", ids), torch.tensor([0.007, 0.004, 0.0]))
    physics_draws.revert(env, torch.tensor([3]), torch.tensor([True]))
    assert torch.equal(physics_draws.own(env, density, "value", ids)[0], startup[3])


def test_the_pool_reset_reverts_a_donor_lane_without_a_row():
    """ContinuationPool._apply_restores: a lane without a pool row whose environment holds a donor's physics gets its
    startup physics back in one write; a lane that never held one is left as it is."""
    env, startup, density, table = _env()
    physics_draws.restore(env, torch.tensor([2]), torch.tensor([[200.0, 201.0, 0.0]]))
    physics_draws.write(env, torch.tensor([2]))
    runtime = object.__new__(ContinuationPool)
    runtime.env, runtime.burn_in = env, None
    runtime.restore_row = torch.full((N,), -1, dtype=torch.long)
    writes = len(density.writes)
    runtime._apply_restores(torch.tensor([0, 2, 4]))
    assert torch.equal(density.draw_fields["value"][2], startup[2])
    assert not bool(physics_draws.donors(env).any())
    assert len(density.writes) == writes + 1 and density.writes[-1][0] == [0, 2, 4]
    assert torch.equal(density.writes[-1][1], startup[[0, 2, 4]])                    # the others written back unchanged


def test_the_critic_physics_context_follows_playbacks_nominal_physics():
    """Codex final review #13: the cached critic physics context is recomputed after playback installs the nominal
    physics (physics_draws.changed), and the checkpoint records the configured table-height range."""
    from manipulation.tasks.kestrel.core.scene.physics_context import PhysicsContextObservation

    env = SimpleNamespace(num_envs=N, device="cpu", _physics_draws_version=0,
                          _object_density=SimpleNamespace(density=torch.full((N,), 1800.0), drawn=True),
                          _friction_randomization=SimpleNamespace(factors=torch.full((N, 4), 2.0), drawn=True),
                          _pad_stiffness_randomization=SimpleNamespace(factor=torch.full((N, 1), 2.0), drawn=True))
    term = object.__new__(PhysicsContextObservation)
    term._context, term._version = None, -1
    drawn = term(env).clone()
    env._object_density.density = torch.full((N,), 900.0)
    env._friction_randomization.factors = torch.ones(N, 4)
    env._pad_stiffness_randomization.factor = torch.ones(N, 1)
    assert torch.equal(term(env), drawn)              # the cache, until the change is announced
    physics_draws.changed(env)
    assert torch.equal(term(env), torch.zeros(N, 6))   # log(900 / 900), log(1)


def test_the_contract_records_the_configured_table_height_range(monkeypatch):
    from manipulation.tasks.kestrel.core.checkpoint.shared_contract import arm_actuation_contract
    from manipulation.tasks.kestrel.core.targets import derived_inputs, target_set
    from manipulation.tasks.kestrel.task.env_cfg import KestrelEnvCfg

    # The configuration binds no target set (the env binds it after Hydra, ensure_configured_targets): the contract's
    # target set and table headers (their digests, 89756f7) are doubles; both tables given.
    monkeypatch.setattr(target_set, "load", lambda path: SimpleNamespace(digest="target-set"))
    monkeypatch.setattr(derived_inputs, "read_bound", lambda path, kind, target_set: SimpleNamespace(digest=kind))
    cfg = KestrelEnvCfg()
    cfg.events.reset_scene.params["arm_start_table_path"] = __file__
    cfg.events.reset_scene.params["arm_grasp_height_table_path"] = __file__
    cfg.events.reset_scene.params["table_height_dr_m"] = 0.02
    assert arm_actuation_contract(cfg)["cell"]["table_height_shift_m"]["uniform_half_range"] == 0.02

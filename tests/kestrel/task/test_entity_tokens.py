"""The entity tokens (core/rl/model/entity_tokens.py) of the Kestrel actor and critic: which token reads which column, the
rollout, the update and the pool's replay compute the same, with one memory behind the tokens and with one per token between their
layers (core/rl/model/recurrent.py) and the object's surface tokens, and without layers nothing changes."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_callable
from tensordict import TensorDict

from manipulation.tasks.kestrel.core.checkpoint.shared_contract import (
    apply_fingertip_error_group,
    contract_diff,
    head_layout,
    latent_layout,
)
from manipulation.tasks.kestrel.core.mdp.object_velocity import OBJECT_VELOCITY_DIM
from manipulation.tasks.kestrel.core.mdp.observations import FEEDFORWARD_COMMAND_DIM, GOAL_PROGRESS_DIM
from manipulation.tasks.kestrel.core.mdp.target_hand_geometry import TARGET_HAND_GEOMETRY_KEY, TARGET_WIDTH
from manipulation.tasks.kestrel.core.rl.model.d2 import D2_ACTION_DIM, SPLIT_GROUP, TEACHER_GROUP
from manipulation.tasks.kestrel.core.rl.model.entity_tokens import (
    ENTITY_TOKENS_CONFIG,
    GOAL_GROUP,
    PRIVILEGED_TOKENS,
    SMALL_CHUNK,
    EntityLayer,
    EntityTokens,
    apply_entity_tokens,
    token_columns,
    token_keypoints,
)
from manipulation.tasks.kestrel.core.rl.model.hand_object_attention import apply_hand_object_attention
from manipulation.tasks.kestrel.core.rl.model.heads import apply_mlp_heads
from manipulation.tasks.kestrel.core.rl.model.recurrent import memories
from manipulation.tasks.kestrel.core.rl.model.surface_tokens import SURFACE_TOKENS_CONFIG, apply_surface_tokens
from manipulation.tasks.kestrel.core.rl.ppo import KestrelPPO
from manipulation.tasks.kestrel.core.rl.runner_cfg import TRUE_STATE_GROUPS
from manipulation.tasks.kestrel.core.rl.split_teacher import SplitTeacher
from manipulation.tasks.kestrel.core.scene.physics_context import PHYSICS_CONTEXT_DIM
from manipulation.tasks.kestrel.core.sensing.sensor_model import SENSOR_CONTEXT_DIM
from manipulation.tasks.kestrel.shape.keypoints import load_hand_keypoints
from manipulation.tasks.kestrel.task.guidance.best_progress import CRITIC_COLUMNS
from manipulation.tasks.kestrel.task.mdp import observations as groups
from manipulation.tasks.kestrel.task.mdp.object_goal import COLUMNS as GOAL_COLUMNS
from manipulation.tasks.kestrel.task.pool.burn_in import BurnIn
from manipulation.tasks.kestrel.task.runner_cfg import KestrelRunnerCfg
from tests.kestrel.core.test_hand_object_attention import (
    GEOMETRY,
    GEOMETRY_TRUE,
    _attach,
    _attention_inputs,
    _split_state,
    _true_snapshot,
)
from tests.kestrel.task import test_pool_burn_in as burn_in_test

LANES, STEPS, FRAMES = burn_in_test.LANES, 16, 5
GOALS = {"actor": GOAL_GROUP, "critic": TRUE_STATE_GROUPS[GOAL_GROUP]}
WIDTHS = {"policy": 192, "policy_true": 192, "feedforward_command": FEEDFORWARD_COMMAND_DIM, "object_goal": len(GOAL_COLUMNS),
          "object_goal_true": len(GOAL_COLUMNS), "object_shape": 30, "fingertip_error": 40, "goal_progress": GOAL_PROGRESS_DIM,
          "lift_context": groups.LiftContext.feature_dim, "ladder_context": groups.LadderContext.feature_dim,
          "best_progress_gap": len(CRITIC_COLUMNS), "hand_joint_reading": 22, "object_velocity": OBJECT_VELOCITY_DIM,
          "sensor_context": SENSOR_CONTEXT_DIM, "physics_context": PHYSICS_CONTEXT_DIM, TARGET_HAND_GEOMETRY_KEY: TARGET_WIDTH}
# The columns of the policy group (observations.ArmPolicyObservationCfg): palm pose and twist 0-14, arm 15-42, hand joints 43-64,
# their velocities 65-86 and command errors 87-108, the object in the palm and in the base 109-126, the palm's 127-135 and the
# joints' 136-157 errors to the target, the object index 158, the target palm pose and joints 159-189, the magnitudes 190-191.
JOINTS = {"thumb": range(0, 5), "index": range(5, 9), "middle": range(9, 13), "ring": range(13, 17), "pinky": range(17, 22)}
POLICY_COLUMNS = {**{finger: [start + joint for start in (43, 65, 87, 136) for joint in joints]
                     for finger, joints in JOINTS.items()},
                  "palm": [*range(15), *range(127, 136), 190, 191], "arm": range(15, 43), "object_pose": range(109, 127),
                  "target_grasp": range(159, 190)}


def _train_cfg(layers=4, fingertip_error=True, memory="one", surface=False, parts=1, fusion=False, before=0,
               head="gated"):
    """The runner's model settings (core/rl/runner.StageRunner) with small recurrences and heads, the gated kind."""
    cfg = KestrelRunnerCfg()
    cfg.entity_token_layers, cfg.entity_token_memory, cfg.entity_surface_tokens = layers, memory, surface
    cfg.micro_batches, cfg.entity_memory_fusion = parts, fusion
    cfg.entity_token_layers_before, cfg.actor_mlp_head, cfg.critic_mlp_head = before, head, head
    cfg.actor_readout_gain = cfg.critic_readout_gain = 0.08
    train = cfg.to_dict()
    for role in ("actor", "critic"):
        train["obs_groups"][role].insert(1, "feedforward_command")
        train[role].update(hidden_dims=[32, 16], recurrent_hidden_size=24)
    apply_fingertip_error_group(train, SimpleNamespace(fingertip_error=object() if fingertip_error else None))
    apply_hand_object_attention(train)
    apply_entity_tokens(train)
    apply_surface_tokens(train)
    apply_mlp_heads(train)
    return train


def _each(**settings):
    """The settings with a memory per token and the surface tokens."""
    return _train_cfg(memory="each", surface=True, **settings)


# The enlarged network (user 12-28).
LARGE = {"fusion": True, "layers": 8, "before": 2, "head": "gated_wide"}


def _observations(train, count, seed=1):
    """``count`` rows of every group and the attention's point table."""
    table, snapshot = _attention_inputs(count, seed=31 + seed)
    generator = torch.Generator().manual_seed(seed)
    groups = dict.fromkeys(train["obs_groups"]["actor"] + train["obs_groups"]["critic"])
    obs = {group: torch.randn(count, WIDTHS.get(group, 3), generator=generator) for group in groups}
    obs["policy_block"] = torch.randint(0, train["critic"]["policy_blocks"], (count, 1), generator=generator).float()
    obs[SPLIT_GROUP], obs[TEACHER_GROUP] = _split_state(count, generator), torch.rand(count, 22, generator=generator)
    obs[GEOMETRY], obs[GEOMETRY_TRUE] = snapshot, _true_snapshot(table, snapshot, 37 + seed)
    if TARGET_HAND_GEOMETRY_KEY in obs:
        # Another hand at the same objects, and the object frame's index.
        frame = (0x3F800000 | torch.randint(0, FRAMES, (count, 1), generator=generator, dtype=torch.int32)).view(torch.float32)
        obs[TARGET_HAND_GEOMETRY_KEY] = torch.cat(
            (_true_snapshot(table, snapshot, 43 + seed)[:, :TARGET_WIDTH - 2], snapshot[:, -1:], frame), 1)
    return TensorDict(obs, [count]), table


def _patches(table):
    """A table of made-up patch features (shape/local_features.LocalFeatureTable) for the objects of ``table``."""
    generator, objects = torch.Generator().manual_seed(11), len(table.scales)
    return SimpleNamespace(
        features=torch.randn(objects, FRAMES, 128, 256, generator=generator).half(),
        centres=torch.randint(0, 2048, (objects, FRAMES, 128), generator=generator, dtype=torch.int16),
        object_row=torch.arange(objects, dtype=torch.int32), size=torch.randn(objects, generator=generator),
        rotations=torch.linalg.qr(torch.randn(FRAMES, 3, 3, generator=generator))[0], mean=torch.zeros(256), std=torch.ones(256))


def _models(train, obs, table, device="cpu", actions=D2_ACTION_DIM):
    torch.manual_seed(0)
    models = []
    for role, outputs in (("actor", actions), ("critic", 1)):
        settings = copy.deepcopy(train[role])
        model = resolve_callable(settings.pop("class_name"))(obs, train["obs_groups"], role, outputs, **settings).to(device)
        # One normalizer with uncentred statistics for the whole test: PPO's own updates of it off.
        model.update_normalization(obs)
        model.update_normalization = lambda obs: None
        if model.surface_tokens is None:
            _attach(table, model)
        else:
            for attention in (model.surface_tokens.now, model.surface_tokens.target):
                attention.set_token_table(table.points.cpu(), table.normals.cpu(), table.scales.cpu())
            patches = _patches(table)
            model.surface_tokens.set_local_features(SimpleNamespace(**{k: v.to(device) for k, v in vars(patches).items()}))
        models.append(model)
    return models


def _alg(train, device="cpu"):
    """A PPO algorithm of both models after one rollout of STEPS steps."""
    rows, table = _observations(train, LANES * (STEPS + 1))
    rows = rows.to(device)
    steps = rows.view(STEPS + 1, LANES)
    if TARGET_HAND_GEOMETRY_KEY in rows.keys():
        steps[TARGET_HAND_GEOMETRY_KEY][:] = steps[TARGET_HAND_GEOMETRY_KEY][:1].clone()             # constant over an episode
    actor, critic = _models(train, rows, table, device)
    alg = KestrelPPO(actor, critic, RolloutStorage("rl", LANES, STEPS, steps[0], [D2_ACTION_DIM], device),
                      num_learning_epochs=1, num_mini_batches=2, learning_rate=3e-4, desired_kl=0.02, device=device)
    alg.split_teacher = SplitTeacher(actor)
    generator = torch.Generator().manual_seed(4)
    with torch.inference_mode():
        for step in range(STEPS):
            alg.act(steps[step])
            alg.process_env_step(steps[step + 1], torch.randn(LANES, generator=generator).to(device),
                                 (torch.rand(LANES, generator=generator) < 0.15).to(device), {})
        alg.compute_returns(steps[STEPS])
    return alg


def _raw_columns(model):
    """Every fused column's (group, column of the group)."""
    raw = {}
    for block in model.fused_blocks:
        columns = ([k for k in range(WIDTHS["policy"]) if k != 158] if block.normalization == "policy" else
                   [k for start, end in block.ranges or () for k in range(start, end)])
        raw.update(zip(range(block.start, block.end), [(block.group, k) for k in columns]))
    return raw


@pytest.mark.parametrize("memory", ["one", "each"])
def test_every_token_reads_its_columns_and_no_column_is_left_out(memory):
    train = _train_cfg(memory=memory)
    obs, table = _observations(train, 4)
    for role, model in zip(("actor", "critic"), _models(train, obs, table)):
        policy, goal = {"actor": "policy", "critic": "policy_true"}[role], GOALS[role]
        expected = {token: {(policy, k) for k in columns} for token, columns in POLICY_COLUMNS.items()}
        for number, (finger, joints) in enumerate(JOINTS.items()):
            expected[finger] |= {("feedforward_command", k) for k in joints}
            if role == "actor":
                expected[finger] |= {("fingertip_error", 8 * number + k) for k in range(8)}
        expected["object_shape"] = {("object_shape", k) for k in range(30)}
        expected["object_goal"] = {(goal, k) for k in range(WIDTHS[goal])}
        raw = _raw_columns(model)
        if memory == "each" and role == "critic":
            # The critic's privileged groups: their own tokens, the simulated velocity beside the object's pose.
            expected["object_pose"] |= {("object_velocity", k) for k in range(OBJECT_VELOCITY_DIM)}
            expected |= {token: {column for column in raw.values() if column[0] in read} for token, read in PRIVILEGED_TOKENS.items()}
        columns = token_columns(model)
        assert {token: {raw[k] for k in read} for token, read in columns.items()} == expected
        # No column twice. All of them, but with one memory the critic's privileged ones, which the LSTM reads.
        read = sorted(k for token in columns.values() for k in token)
        shared = {policy, goal, "feedforward_command", "object_shape", "fingertip_error"}
        assert read == [k for k, (group, _) in sorted(raw.items()) if group in shared or memory == "each"]
        if role == "actor" or memory == "each":
            assert read == list(range(model._fused_dim() - model.attention_dim))
        assert list(columns) == [*JOINTS, "palm", "arm", "object_pose", "object_shape", "target_grasp", "object_goal",
                                 *(PRIVILEGED_TOKENS if memory == "each" and role == "critic" else ())]
    links, keypoints = load_hand_keypoints()[1], token_keypoints()
    assert sorted(k for token in keypoints.values() for k in token) == list(range(18))
    for finger in JOINTS:
        assert len(keypoints[finger]) == 3 and all(finger in links[k] for k in keypoints[finger])
    assert [links[k] for k in keypoints["palm"]] == ["right_hand_C_MC"] * 3


def test_the_tokens_replace_the_attentions_readout_and_without_layers_nothing_changes():
    networks, layouts = {}, {}
    for layers in (4, 0):
        train = _train_cfg(layers)
        obs, table = _observations(train, 4)
        networks[layers] = _models(train, obs, table)
        columns = {name: tuple(f"{name}_{k}" for k in range(obs[name].shape[-1])) for name in obs.keys()}
        layouts[layers] = [latent_layout(model, train["obs_groups"][role], columns)
                           for role, model in zip(("actor", "critic"), networks[layers])]
    for role, group, model, plain, layout, reference in zip(("actor", "critic"), (GEOMETRY, GEOMETRY_TRUE), networks[4],
                                                            networks[0], layouts[4], layouts[0]):
        # Without layers: the attention's own readout, and no module or key of the tokens.
        assert plain.entity_tokens is None and not [name for name in plain.state_dict() if "entity_tokens" in name]
        assert plain.hand_object_attention.project.weight.shape == (126, 1152) and "entity_tokens" not in reference[-1]
        # With them: their 1024 columns in its place and no weight of it left; the other fused columns as they were.
        assert model.hand_object_attention.project is None
        start = plain.group_columns[group][0]
        assert model.group_columns[group] == (start, start + 1024) and model.lstm.input_size == start + 1024
        assert model.fused_blocks[:-1] == plain.fused_blocks[:-1] and layout[:-1] == reference[:-1]
        assert layout[-1]["width"] == 1024 and layout[-1]["entity_tokens"] == {**ENTITY_TOKENS_CONFIG, "goal_group": GOALS[role]}
        module = model.entity_tokens
        width = module.token_bias.shape[1]
        used = module.columns < start
        assert int(used[:6].sum(-1).max()) + 3 * 64 <= width and int(used.sum(-1).max()) <= width       # no token is squeezed
        with torch.no_grad():
            fused = model._fused_features(obs)
            torch.testing.assert_close(fused[:, :start], plain._fused_features(obs)[:, :start], rtol=0, atol=0)
            keypoints = model.hand_object_attention.keypoint_outputs(obs[group])
            torch.testing.assert_close(fused[:, start:], module(fused[:, :start], keypoints), rtol=0, atol=0)
            # The definition, token by token: a linear map of its columns, attention and gated MLP on the normalized tokens.
            module.dtype = "float32"
            fused = model._fused_features(obs)
            x = torch.stack([fused[:, k] @ module.column_weight[t, :len(k)] + module.token_bias[t]
                             for t, k in enumerate(token_columns(model).values())], 1)
            for t, k in enumerate(token_keypoints().values()):
                x[:, t] += keypoints.view(4, 18, 64)[:, k].flatten(1) @ module.keypoint_weight[t]
            assert x.shape[1] == len(module.columns)
            for layer in module.layers:
                q, k, v = layer.query_key_value(layer.attention_norm(x)).view(4, len(module.columns), 3, 8, 32).unbind(2)
                weights = torch.einsum("mthd,mshd->mhts", layer.query_norm(q), layer.key_norm(k)).div(32 ** 0.5).softmax(-1)
                x = x + layer.attention_scale * layer.attention_out(torch.einsum("mhts,mshd->mthd", weights, v).flatten(2))
                gate, hidden = layer.mlp_in(layer.mlp_norm(x)).split(704, -1)
                x = x + layer.mlp_scale * layer.mlp_out(gate * torch.sigmoid(gate) * hidden)
            torch.testing.assert_close(fused[:, start:], module.project(module.output_norm(x).flatten(1)), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("memory", ["one", "each", "fused", "large"])
def test_the_update_replays_the_rollout_and_its_gradient_reaches_every_token(memory):
    alg = _alg({"one": _train_cfg, "each": _each, "fused": lambda: _each(fusion=True), "large": lambda: _each(**LARGE)}[memory]())
    storage = alg.storage
    padded, masks, states = storage.window(0, torch.arange(LANES))
    actor_state, critic_state = (tuple(value.clone() for value in state) for state in states)
    alg.actor(padded, masks=masks, hidden_state=actor_state, stochastic_output=True)
    values = alg.critic(padded, masks=masks, hidden_state=critic_state)
    # Rows of other batches round their bf16 products alike up to single flips of the last bit.
    torch.testing.assert_close(alg.actor.output_mean, storage.distribution_params[0], rtol=0, atol=2e-4)
    torch.testing.assert_close(values, storage.values, rtol=0, atol=2e-4)
    with torch.no_grad():
        kl = alg.actor.get_kl_divergence(storage.distribution_params, alg.actor.output_distribution_params)
    print(f"rollout against update before any step: action means {(alg.actor.output_mean - storage.distribution_params[0]).abs().max():.1e}, "
          f"values {(values - storage.values).abs().max():.1e}, KL {kl.abs().max():.1e}")
    assert float(kl.abs().max()) < 1e-6
    (alg.actor.output_mean.square().mean() + values.square().mean()).backward()
    for model in (alg.actor, alg.critic):
        module = model.entity_tokens
        used = module.columns < model._fused_dim() - model.attention_dim
        reached = module.column_weight.grad.abs().sum(-1) > 0
        assert torch.equal(reached, used)
        assert module.keypoint_weight is None or bool((module.keypoint_weight.grad.abs().sum(-1) > 0).all())
        assert bool((module.token_bias.grad != 0).any(-1).all())
        # The keys' bias of an attention has the gradient zero.
        assert all(bool(parameter.grad.abs().sum() > 0) for part in (module, *memories(model), model.surface_tokens)
                   if part is not None for name, parameter in part.named_parameters() if not name.endswith("key.bias"))
    # One PPO update moves both modules; the padding stays zero. The attention's diagnostics read the tokens' columns.
    before = [model.entity_tokens.project.weight.detach().clone() for model in (alg.actor, alg.critic)]
    alg.optimizer.zero_grad(set_to_none=True)
    losses = alg.update()
    assert losses["hoa/grad_norm_module"] > 0 and losses["explained_variance"] < 1.0
    if memory == "one":
        fused = alg.actor._fused_features(storage.observations.flatten(0, 1).select(*alg.actor._fused_groups()))
        assert losses["hoa/output_variance"] == pytest.approx(fused[:, -1024:].var(0, unbiased=False).mean().item(), rel=1e-3)
        assert losses["hoa/lstm_column_norm_module"] == pytest.approx(
            alg.actor.lstm.weight_ih_l0[:, -1024:].norm(dim=0).mean().item(), rel=1e-3)
    for model, weight in zip((alg.actor, alg.critic), before):
        module = model.entity_tokens
        assert not torch.equal(module.project.weight, weight)
        assert not bool(module.column_weight[module.columns == model._fused_dim() - model.attention_dim].any())


@pytest.mark.parametrize("memory", ["one", "each", "large"])
def test_the_pools_replay_gives_the_live_memory(memory):
    train = _train_cfg() if memory == "one" else _each(**LARGE) if memory == "large" else _each()
    steps = 40
    rows, table = _observations(train, LANES * steps)
    stream = rows.view(steps, LANES)
    # Constant within an episode: the object index, the target grasp and the object's shape.
    for group in ("policy", "policy_true"):
        stream[group][..., 158:190] = stream["policy"][:1, :, 158:190]
    for group in ("object_shape", TARGET_HAND_GEOMETRY_KEY):
        if group in stream.keys():
            stream[group][:] = stream[group][:1].clone()
    models = _models(train, rows, table)
    dones = torch.zeros(steps, LANES, dtype=torch.bool)
    dones[9, 0] = True
    burn = BurnIn(models, stream[0], torch.arange(LANES), steps=burn_in_test.K, cadence=burn_in_test.CADENCE,
                  hold=burn_in_test.HOLD, providers={})
    assert TARGET_HAND_GEOMETRY_KEY not in burn.layout.groups                      # constant over the episode: not in the window
    recorded, last = burn_in_test._run(burn, models, list(stream), dones, [(13, 0, "terminal"), (37, 5, "terminal")])
    for frame in recorded:
        states = burn.replay(torch.tensor([frame["lane"]]), frame["memory"], frame["window"], frame["length"],
                             frame["length"].clone(), last)
        for state, live in zip(states, frame["live"]):
            for value, reference in zip(state, live):
                torch.testing.assert_close(value[:, 0], reference[:, frame["lane"]], rtol=0, atol=2e-4)
    assert len(recorded) == 2


def test_chunks_checkpoints_and_bf16_products_do_not_change_the_outputs_or_gradients():
    train = _train_cfg()
    obs, table = _observations(train, 40)
    actor, _ = _models(train, obs, table)
    module = actor.entity_tokens
    inputs = torch.randn(40, actor.group_columns[GEOMETRY][0], generator=torch.Generator().manual_seed(2))
    keypoints = torch.randn(40, 18 * 64, generator=torch.Generator().manual_seed(3), requires_grad=True)
    results = {}
    for case in ((16, True, "bfloat16"), (16, False, "bfloat16"), (16, True, "float32"), (64, True, "float32")):
        module.chunk_rows, module.activation_checkpoint, module.dtype = case
        out = module(inputs, keypoints)
        results[case] = [out.detach(), *torch.autograd.grad(out.square().sum(), [keypoints, *module.parameters()])]
        assert all(value.dtype == torch.float32 for value in results[case])
    half, stored, chunked, whole = results.values()
    assert all(torch.equal(a, b) for a, b in zip(half, stored))

    def errors(values, reference):
        names = ["output", "keypoints", *(name for name, _ in module.named_parameters())]
        return {name: float((a - b).norm() / b.norm()) for name, a, b in zip(names, values, reference)}

    assert max(errors(chunked, whole).values()) < 1e-5
    # The bf16 products against fp32: the output, the keypoints' gradient and every parameter's.
    error = errors(half, chunked)
    print("bf16 against fp32, relative:", ", ".join(f"{name} {value:.1e}" for name, value in sorted(
        error.items(), key=lambda item: -item[1])[:4]), f"; output {error['output']:.1e}")
    assert error["output"] < 5e-3 and max(error.values()) < 2e-2


def _layer(layer, x, surface):
    """The definition of a layer: attention of the normalized tokens over themselves and the surface tokens, then a gated MLP."""
    rows, tokens = x.shape[:2]
    q, k, v = layer.query_key_value(layer.attention_norm(x)).view(rows, tokens, 3, 8, 32).unbind(2)
    read_k, read_v = layer.surface_key_value(surface).view(rows, -1, 2, 8, 32).unbind(2)
    k, v = torch.cat((k, read_k), 1), torch.cat((v, read_v), 1)
    weights = torch.einsum("mthd,mshd->mhts", layer.query_norm(q), layer.key_norm(k)).div(32 ** 0.5).softmax(-1)
    x = x + layer.attention_scale * layer.attention_out(torch.einsum("mhts,mshd->mthd", weights, v).flatten(2))
    gate, hidden = layer.mlp_in(layer.mlp_norm(x)).chunk(2, -1)
    return x + layer.mlp_scale * layer.mlp_out(torch.nn.functional.silu(gate) * hidden)


@pytest.mark.parametrize("fusion, layers, before", [(False, 4, 0), (True, 4, 0), (True, 8, 2)])
def test_a_memory_per_token_stands_between_the_layers_that_read_the_surface_tokens(fusion, layers, before):
    train = _each(fusion=fusion, layers=layers, before=before)
    obs, table = _observations(train, LANES)
    for role, model in zip(("actor", "critic"), _models(train, obs, table)):
        module = model.entity_tokens
        module.dtype, module.chunk_rows = "float32", 4
        tokens = len(token_columns(model))
        assert (len(module.layers), module.before_layers) == (layers, 2)
        assert tokens == {"actor": 11, "critic": 16}[role] == len(model.lstm) == model.memory_shape[0]
        assert all((lstm.input_size, lstm.hidden_size) == (256, 256) for lstm in model.lstm) and model.memory_shape[1] == 256
        assert model.hand_object_attention is None and module.keypoint_weight is None
        assert model.recurrent_inputs_to_heads == (role == "critic")
        generator = torch.Generator().manual_seed(6)
        state = tuple(torch.randn(tokens, LANES, 256, generator=generator) for _ in range(2))
        with torch.no_grad():
            latent = model.get_latent(obs, hidden_state=state)
            surface = model.surface_tokens(obs[{"actor": GEOMETRY, "critic": GEOMETRY_TRUE}[role]], obs[TARGET_HAND_GEOMETRY_KEY],
                                           model.surface_tokens.patches(obs[TARGET_HAND_GEOMETRY_KEY]))
            assert surface.shape == (LANES, 36, 256)
            fused = model._fused_features(obs)
            x = torch.stack([fused[:, k] @ module.column_weight[t, :len(k)] + module.token_bias[t]
                             for t, k in enumerate(token_columns(model).values())], 1)
            for layer in module.layers[:2]:
                x = _layer(layer, x, surface)
            read = model.memory_norm(x)
            out = torch.stack([lstm(read[None, :, t], (state[0][t:t + 1], state[1][t:t + 1]))[0][0]
                               for t, lstm in enumerate(model.lstm)], 1)
            if fusion:                                        # a gated MLP of both, beside the token itself
                join = module.fusion
                gate, hidden = join.mlp_in(torch.cat((join.token_norm(x), out), 2)).chunk(2, -1)
                assert hidden.shape[-1] == 704
                x = x + join.mlp_scale * join.mlp_out(torch.nn.functional.silu(gate) * hidden)
            else:           # the actor sees the present through its memories alone, the critic also around them
                x = x + out if role == "critic" else out
            for layer in module.layers[2:]:
                x = _layer(layer, x, surface)
            expected = model._recurrent_output(module.project(module.output_norm(x).flatten(1)))
            torch.testing.assert_close(latent[:, :1024], expected, rtol=1e-4, atol=1e-4)
            # Behind it the inputs that skip every memory (the critic's) and the block embedding.
            bypass = [obs[group] for group in model.recurrent_bypass_groups]
            assert list(model.recurrent_bypass_groups) == (
                ["contact_memory_context", "fall_clawback_context"] if role == "critic" else [])
            torch.testing.assert_close(latent[:, 1024:], torch.cat(
                [*bypass, model.block_embedding[obs["policy_block"][:, 0].long()]], 1), rtol=0, atol=0)


def test_every_input_column_reaches_its_output_and_the_actors_depends_on_no_privileged_one():
    train = _each()
    obs, table = _observations(train, LANES)
    actor, critic = _models(train, obs, table)
    for model in (actor, critic):
        # Behind a remembered step: the actor's present inputs pass the memories' gates.
        state = tuple(0.1 * torch.ones(*model.memory_shape[:1], LANES, 256) for _ in range(2))
        module, inputs = model.entity_tokens, []
        before = module.before
        module.before = lambda fused, *rest: before(inputs.append(fused.detach().requires_grad_()) or inputs[0], *rest)
        model(obs, hidden_state=state).square().sum().backward()
        assert bool((inputs[0].grad.abs().sum(0) > 0).all()) and inputs[0].shape[1] == model._fused_dim()
        assert all(bool(parameter.grad.abs().sum() > 0) for parameter in model.surface_tokens.parameters())
        module.before = before
    state = actor.initial_state(LANES)
    with torch.no_grad():
        output, other = actor(obs, hidden_state=state), obs.clone()
        for group in set(train["obs_groups"]["critic"]) - set(train["obs_groups"]["actor"]):
            other[group] = other[group] + 1.0
        assert len(set(train["obs_groups"]["critic"]) - set(train["obs_groups"]["actor"])) >= 15
        assert torch.equal(actor(other, hidden_state=state), output)
        values = critic(obs, hidden_state=critic.initial_state(LANES))
        for group in critic.recurrent_bypass_groups:                     # behind the memories
            other = obs.clone()
            other[group] = other[group] + 1.0
            assert not torch.equal(critic(other, hidden_state=critic.initial_state(LANES)), values)


def test_a_reset_and_a_restore_change_one_lanes_memories_and_no_others():
    train = _each()
    obs, table = _observations(train, LANES)
    for model in _models(train, obs, table):
        model.reset()
        with torch.no_grad():
            model(obs), model(obs)
            before = model.get_hidden_state()
            dones = torch.zeros(LANES, dtype=torch.bool)
            dones[2] = True
            model.reset(dones)
            after = model.get_hidden_state()
            for old, new in zip(before, after):
                assert new.shape == (len(memories(model)), LANES, 256) and not bool(new[:, 2].any()) and bool(old[:, 2].any())
                assert torch.equal(new[:, ~dones], old[:, ~dones])
            model.restore_memory(torch.tensor([2]), tuple(value[:, 2:3] for value in before))
            assert all(torch.equal(old, new) for old, new in zip(before, model.get_hidden_state()))
            # Every token's memory is its own: another state of one token's reaches the output.
            output = model(obs, hidden_state=before)
            for token in range(len(memories(model))):
                other = tuple(value.clone() for value in before)
                other[1][token] += 0.5
                assert not torch.equal(model(obs, hidden_state=other), output)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the layers are compiled on CUDA only")
@pytest.mark.parametrize("memory", ["one", "each"])
def test_compiled_layers_match_the_eager_ones_and_are_compiled_once_per_gradient_mode(memory):
    alg = _alg(_train_cfg() if memory == "one" else _each(), "cuda")
    storage, module = alg.storage, alg.actor.entity_tokens
    # The rollout and the update before any step: the same code, the same numbers.
    padded, masks, (actor_state, critic_state) = storage.window(0, torch.arange(LANES, device="cuda"))
    with torch.no_grad():
        alg.actor(padded, masks=masks, hidden_state=tuple(value.clone() for value in actor_state), stochastic_output=True)
        values = alg.critic(padded, masks=masks, hidden_state=tuple(value.clone() for value in critic_state))
        kl = alg.actor.get_kl_divergence(storage.distribution_params, alg.actor.output_distribution_params)
    means = (alg.actor.output_mean - storage.distribution_params[0]).abs().max()
    print(f"\nmemory {memory}: rollout against update before any step: action means {means:.1e}, "
          f"values {(values - storage.values).abs().max():.1e}, KL {kl.abs().max():.1e}")
    assert float(kl.abs().max()) < 1e-5 and float(means) < 1e-3            # single flips of a bf16 product's last bit

    def read(model, rows):
        """Made-up fused columns and what the tokens read of the surface: the attention's keypoints or the surface tokens."""
        inputs = torch.randn(rows, model._fused_dim() - model.attention_dim, device="cuda")
        if memory == "one":
            return inputs, torch.randn(rows, 18 * 64, device="cuda"), None
        surface = torch.randn(rows, 36, module.width, device="cuda", dtype=torch.bfloat16, requires_grad=torch.is_grad_enabled())
        return inputs, None, list(surface.split(model.entity_tokens.chunk_rows))

    # Outputs and gradients: compiled bf16, eager bf16 and eager fp32, with a last chunk that is not full.
    inputs, keypoints, surface = read(alg.actor, 40)
    inputs.requires_grad_()
    results = {}
    for case in ((True, "bfloat16"), (False, "bfloat16"), (False, "float32")):
        module.compiled, module.dtype = case
        module.chunk_rows = module.chunk_rows if case[0] else 16
        chunks = None if surface is None else list(torch.cat(surface).detach().float().split(module.chunk_rows))
        out = module(inputs, keypoints, chunks)
        results[case] = [out.detach(), *torch.autograd.grad(out.square().sum(), [inputs, *module.parameters()])]
    names = ["output", "inputs", *(name for name, _ in module.named_parameters())]
    compiled, eager, exact = results.values()
    for title, values, reference in (("compiled against eager", compiled, eager), ("compiled against fp32", compiled, exact),
                                     ("eager against fp32", eager, exact)):
        error = {name: float((a - b).norm() / b.norm()) for name, a, b in zip(names, values, reference)}
        worst = max(error, key=error.get)
        print(f"{title}: output {error['output']:.1e}, largest gradient {error[worst]:.1e} ({worst})")
        assert error["output"] < 1e-2 and error[worst] < 2e-2              # a bf16 product rounds to 2^-9
    # One graph per number of tokens, chunk size and gradient mode; other numbers of rows are filled up, not compiled again, and
    # the update needs no other graph.
    module.compiled, module.dtype, module.chunk_rows = True, "bfloat16", alg.critic.entity_tokens.chunk_rows

    def run(rows):
        for model in (alg.actor, alg.critic):
            for mode in (torch.no_grad, torch.inference_mode, torch.enable_grad):
                with mode():
                    out = model.entity_tokens(*read(model, rows))
                if mode is torch.enable_grad:
                    out.sum().backward()

    run(40)
    run(SMALL_CHUNK + 88)
    with torch.compiler.set_stance("fail_on_recompile"):
        for rows in (1, 7, SMALL_CHUNK, SMALL_CHUNK + 1):
            run(rows)
        alg.update()


def test_the_readouts_square_decay_is_the_tokens():
    alg = _alg(_train_cfg())
    alg.configure_attention_square_decay(project=0.04, output_projection=0.0)
    assert sorted(alg.attention_square_decay_contract()["tensors"]) == [
        f"{role}.entity_tokens.project.weight" for role in ("actor", "critic")]
    module = alg.actor.entity_tokens
    weight = module.project.weight
    before = weight.detach().clone()
    rate = next(group["lr"] for group in alg.optimizer.param_groups if group["name"] == "actor")
    for parameter in (*alg.actor.parameters(), *alg.critic.parameters()):
        parameter.grad = torch.zeros_like(parameter)                     # Adam's own step is 0: the decay alone acts
    alg.optimizer.step()
    torch.testing.assert_close(weight, before * (1.0 - 0.04 * rate ** 2 * 3.0 * len(module.columns) * module.width),
                               rtol=1e-6, atol=0)


def test_the_decays_reach_every_memory_and_both_surface_attentions():
    alg = _alg(_each())
    alg.configure_attention_square_decay(project=0.04, output_projection=0.02)
    assert sorted(alg.attention_square_decay_contract()["tensors"]) == [
        f"{role}.{owner}.weight" for role in ("actor", "critic") for owner in (
            "entity_tokens.project", "surface_tokens.now.output_projection", "surface_tokens.target.output_projection")]
    alg.configure_lstm_square_decay(actor=0.04, critic=0.08)
    for role, model in (("actor", alg.actor), ("critic", alg.critic)):
        group = next(group for group in alg.optimizer.param_groups if group["name"] == f"{role}_lstm")
        matrices = [getattr(lstm, f"weight_{kind}_l0") for lstm in model.lstm for kind in ("ih", "hh")]
        assert len(matrices) == 2 * len(token_columns(model)) and [id(p) for p in group["params"]] == [id(p) for p in matrices]
    before = [lstm.weight_hh_l0.detach().clone() for lstm in alg.critic.lstm]
    for parameter in (*alg.actor.parameters(), *alg.critic.parameters()):
        parameter.grad = torch.zeros_like(parameter)                     # Adam's own step is 0: the decay alone acts
    alg.optimizer.step()
    rate = next(group["lr"] for group in alg.optimizer.param_groups if group["name"] == "critic_lstm")
    for lstm, weight in zip(alg.critic.lstm, before):
        torch.testing.assert_close(lstm.weight_hh_l0, weight * (1.0 - 0.08 * rate ** 2 * 3.0 * 256), rtol=1e-6, atol=0)


def test_the_contract_lists_every_token_and_the_surface_encoder():
    train = _each()
    obs, table = _observations(train, 4)
    columns = {name: tuple(f"{name}_{k}" for k in range(obs[name].shape[-1])) for name in obs.keys()}
    for role, model in zip(("actor", "critic"), _models(train, obs, table)):
        fused = latent_layout(model, train["obs_groups"][role], columns)
        assert sum(block["width"] for block in fused) == model._fused_dim() and not [b for b in fused if "encoder" in b]
        tokens, *rest = head_layout(model, columns)
        assert tokens["block"] == "entity_tokens" and tokens["width"] == 1024 and tokens["encoder_config"] == SURFACE_TOKENS_CONFIG
        assert tokens["tokens"] == {token: len(read) for token, read in token_columns(model).items()}
        assert sum(tokens["tokens"].values()) == model._fused_dim()
        assert [block["block"] for block in rest] == [*model.recurrent_bypass_groups, "policy_block_embedding"]
        assert sum(block["width"] for block in (tokens, *rest)) == model._get_latent_dim()
        assert model.recurrent_contract()["memories"] == list(token_columns(model))


def test_a_checkpoint_loads_with_any_number_of_rows_computed_at_once():
    train = _each()
    obs, table = _observations(train, 4)
    columns = {name: tuple(f"{name}_{k}" for k in range(obs[name].shape[-1])) for name in obs.keys()}
    for role, model in zip(("actor", "critic"), _models(train, obs, table)):
        head = head_layout(model, columns)

        def differences(name, value):
            other = copy.deepcopy(head)
            assert other[0]["entity_tokens"][name] != value
            other[0]["entity_tokens"][name] = value
            saved, live = ({"shared": {"model_inputs": {role: {"head": layout}}}} for layout in (head, other))
            return [line.split(":")[0] for line in contract_diff(saved, live, {})]

        assert differences("chunk_rows", 16) == []
        assert differences("layers", 9) == [f"contract.shared.model_inputs.{role}.head.0.entity_tokens.layers"]


def test_a_width_the_heads_cannot_split_is_refused():
    with pytest.raises(ValueError, match="multiple of the head width"):
        EntityTokens(4, [[0, 1], [2, 3]], [[0]], 64, **{**ENTITY_TOKENS_CONFIG, "width": 200})
    with pytest.raises(ValueError, match="memories of their own"):
        EntityTokens(4, [[0, 1], [2, 3]], [[0]], 64, **{**ENTITY_TOKENS_CONFIG, "fusion": True})
    for memory, before in (("one", 2), ("each", 4), ("each", -1)):
        with pytest.raises(ValueError, match="entity_token_layers_before"):
            EntityTokens(4, [[0, 1], [2, 3]], [[0]], 64, **{**ENTITY_TOKENS_CONFIG, "memory": memory, "before_layers": before})

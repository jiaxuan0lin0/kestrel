"""The MLP heads (core/rl/model/heads.py) and the heads' update diagnostics (core/rl/update_diagnostics.py):
agent.actor_mlp_head / agent.critic_mlp_head write each role's own head and its contract records it; the layernorm and
residual heads carry their LayerNorms on both roles, the residual head's parameter count is the plain big head's within
5 %, the resnet head's stream starts at LayerNorm(h_t) with identity skips within a stage and a projection at a width
change, the postln head normalizes after every addition, the gated head's blocks add a gated branch to the recurrent output,
at the measured gains (GAINS) every normalized head starts the
big-net actor's mean and the critic's value at the plain head's scale, and each role's configured readout gain scales
that role's initial output weight and its contract records it; the recurrent actor and critic run their
sequence forward and backward with each head; the diagnostics' explained variance and saturation match a direct
computation, and the forward with the hooks has no host synchronisation."""
from __future__ import annotations

import pytest
import torch
from tensordict import TensorDict

from manipulation.tasks.kestrel.core.mdp.observations import POLICY_OBSERVATION_DIM
from manipulation.tasks.kestrel.core.rl import sapg
from manipulation.tasks.kestrel.core.rl.model.heads import (
    GatedBlock, GatedInput, PostLNLayer, ResidualBlock, StreamLayer, activation_inputs, apply_mlp_heads, hidden_linear_weights,
)
from manipulation.tasks.kestrel.core.rl.model.model import OBJECT_INDEX_COLUMN
from manipulation.tasks.kestrel.core.rl.model.recurrent import RecurrentPointNetModel
from manipulation.tasks.kestrel.core.rl.runner_cfg import SqrtGaussianDistributionCfg
from manipulation.tasks.kestrel.core.rl.sapg import POLICY_BLOCK_GROUP as KEY
from manipulation.tasks.kestrel.core.rl.update_diagnostics import SATURATION_Z, UpdateDiagnostics

CONFIG = sapg.SapgConfig()
BIG_WIDTHS = [1024, 1024, 512, 512]
# The readout gains at which each head starts at the plain head's output scale (heads.py; runner_cfg's comment).
GAINS = {"plain": 1.0, "layernorm": 0.10, "residual": 0.08, "resnet": 0.08, "postln": 0.08, "gated": 0.08,
         "gated_wide": 0.08}
BIG = {name: dict(hidden_dims=BIG_WIDTHS, head=name, readout_gain=gain) for name, gain in GAINS.items()}
SMALL = {"plain": dict(hidden_dims=[32, 16]), "layernorm": dict(hidden_dims=[32, 16], head="layernorm"),
         "residual": dict(hidden_dims=[32, 16], head="residual", residual_layout=(16, 40, 2)),
         "resnet": dict(hidden_dims=[24, 24, 16, 16], head="resnet"),             # with the small LSTM's 24 units
         "postln": dict(hidden_dims=[24, 24, 16, 16], head="postln"),
         "gated": dict(hidden_dims=[32, 16], head="gated"),
         "gated_wide": dict(hidden_dims=[32, 16], head="gated_wide")}


def _obs(count, generator, device="cpu"):
    policy = torch.randn(count, POLICY_OBSERVATION_DIM, generator=generator)
    policy[:, OBJECT_INDEX_COLUMN] = 0.0
    blocks = torch.randint(0, CONFIG.blocks, (count,), generator=generator)
    return TensorDict({"policy": policy, "progress": torch.randn(count, 3, generator=generator),
                       KEY: blocks.float()[:, None]}, batch_size=[count]).to(device)


def _models(spec, seed=0, hidden=1024, device="cpu", critic_spec=None):
    """The actor and the critic with the head ``spec`` (the critic's entries overridden by ``critic_spec``)."""
    torch.manual_seed(seed)
    obs = _obs(4, torch.Generator().manual_seed(seed))
    groups = {"actor": ["policy", KEY], "critic": ["policy", "progress", KEY]}
    extra = dict(policy_block_group=KEY, policy_blocks=CONFIG.blocks, policy_block_embedding_dim=CONFIG.embedding_dim,
                 recurrent_hidden_size=hidden, obs_normalization=True)
    actor = RecurrentPointNetModel(obs, groups, "actor", 51, distribution_cfg=SqrtGaussianDistributionCfg().to_dict(),
                                   **extra, **spec)
    critic = RecurrentPointNetModel(obs, groups, "critic", 1, **extra, **{**spec, **(critic_spec or {})})
    return actor.to(device), critic.to(device)


@pytest.mark.parametrize("name", ["layernorm", "residual", "resnet", "gated", "gated_wide"])
def test_at_one_seed_every_parameter_outside_the_head_starts_as_with_the_plain_head(name):
    """Codex p2heads1 Medium 1: the head draws from its own stream, so the actor's and the critic's LSTM, block embedding
    and every other non-head parameter start bit for bit as with the plain head; the head itself is reproducible."""
    widths = dict(hidden_dims=SMALL["resnet"]["hidden_dims"]) if name == "resnet" else {}
    spec = {**SMALL[name], **widths}
    for plain_role, role, again in zip(_models({**SMALL["plain"], **widths}, seed=42, hidden=24),
                                       _models(spec, seed=42, hidden=24), _models(spec, seed=42, hidden=24)):
        plain_state, state = plain_role.state_dict(), role.state_dict()
        outside = [key for key in state if not key.startswith("mlp.")]
        assert outside == [key for key in plain_state if not key.startswith("mlp.")]
        assert any(key.startswith("lstm.") for key in outside) and "block_embedding" in outside
        for key in outside:
            assert torch.equal(state[key], plain_state[key]), key
        assert all(torch.equal(value, again.state_dict()[key]) for key, value in state.items())


@torch.no_grad()
def _output_rms(model, seed):
    obs = _obs(2048, torch.Generator().manual_seed(100 + seed))
    model.reset()
    out = model.mean_output(model.get_latent(obs), obs)
    live = model.mlp[-1].weight.abs().sum(1) > 0                   # the actor's zeroed feed-forward rows excluded
    return out[:, live].square().mean().sqrt().item()


def test_the_normalized_heads_start_at_the_plain_heads_output_scale():
    scale = {name: [0.0, 0.0] for name in BIG}
    seeds = 8                                                     # the critic's one output varies by ~15 % per seed
    for name, spec in BIG.items():
        for seed in range(seeds):
            actor, critic = _models(spec, seed)
            scale[name][0] += _output_rms(actor, seed) / seeds
            scale[name][1] += _output_rms(critic, seed) / seeds
    assert 0.03 < scale["plain"][0] < 0.08 and 0.03 < scale["plain"][1] < 0.08
    for name in ("layernorm", "residual", "resnet", "gated"):
        for role in (0, 1):
            assert 0.8 < scale[name][role] / scale["plain"][role] < 1.25, (name, role, scale)


def test_each_role_takes_its_own_head_and_readout_gain():
    """agent.actor_mlp_head / agent.critic_mlp_head (12-20, the head diagnosis) and agent.actor_readout_gain /
    agent.critic_readout_gain (12-20): each role's values are written into that role's model arguments (plain and 1.0
    when absent - the runner config's defaults); a preset head or gain, an unknown kind or a negative gain is refused."""
    train_cfg = {"actor_mlp_head": "plain", "critic_mlp_head": "resnet", "actor_readout_gain": 1.0,
                 "critic_readout_gain": 0.08, "actor": {"hidden_dims": BIG_WIDTHS}, "critic": {"hidden_dims": BIG_WIDTHS}}
    apply_mlp_heads(train_cfg)
    assert [(train_cfg[role]["head"], train_cfg[role]["readout_gain"]) for role in ("actor", "critic")] == [
        ("plain", 1.0), ("resnet", 0.08)]
    defaults = {"actor": {}, "critic": {}}
    apply_mlp_heads(defaults)
    assert defaults["actor"] == defaults["critic"] == {"head": "plain", "readout_gain": 1.0}
    with pytest.raises(ValueError, match="agent.actor.head is set by agent.actor_mlp_head"):
        apply_mlp_heads({"actor_mlp_head": "plain", "actor": {"head": "layernorm"}, "critic": {}})
    with pytest.raises(ValueError, match="agent.critic.readout_gain is set by agent.critic_readout_gain"):
        apply_mlp_heads({"actor": {}, "critic": {"readout_gain": 0.5}})
    with pytest.raises(ValueError, match="agent.critic_mlp_head must be one of"):
        apply_mlp_heads({"critic_mlp_head": "wide", "actor": {}, "critic": {}})
    with pytest.raises(ValueError, match="readout gain must be a finite number >= 0"):
        apply_mlp_heads({"actor_readout_gain": -0.1, "actor": {}, "critic": {}})


@pytest.mark.parametrize("kind", ["plain", "resnet"])
def test_each_roles_readout_starts_at_the_default_initialization_times_its_gain(kind):
    """User 12-20: at one seed, a role's output Linear weight with readout gain g is that weight at gain 1 times g (its
    bias and every other parameter unchanged), per role - the actor's and the critic's gains set independently - and
    each role's head contract records its own gain."""
    spec = dict(hidden_dims=SMALL["resnet"]["hidden_dims"], head=kind)
    unit = _models({**spec, "readout_gain": 1.0}, seed=3, hidden=24)
    for gains in ((0.25, 1.0), (1.0, 0.08)):
        actor, critic = _models({**spec, "readout_gain": gains[0]}, seed=3, hidden=24,
                                critic_spec={"readout_gain": gains[1]})
        _check_readouts(((actor, unit[0], gains[0]), (critic, unit[1], gains[1])))


def _check_readouts(models):
    for model, reference, gain in models:
        readout = f"mlp.{len(model.mlp) - 1}.weight"
        state, base = model.state_dict(), reference.state_dict()
        assert torch.equal(state[readout], base[readout] * gain) and base[readout].abs().sum() > 0
        assert all(torch.equal(value, base[key]) for key, value in state.items() if key != readout)
        assert model.head_contract()["readout_gain"] == gain


def test_the_roles_build_and_record_their_own_heads():
    """Actor plain with critic resnet and the reverse: each model carries its own head and its recurrent contract records
    that head's kind, readout gain and widths."""
    for actor_kind, critic_kind in (("plain", "resnet"), ("resnet", "plain"), ("postln", "plain")):
        actor, _ = _models(BIG[actor_kind])
        _, critic = _models(BIG[critic_kind])
        for model, kind in ((actor, actor_kind), (critic, critic_kind)):
            contract = model.recurrent_contract()["mlp_head"]
            assert (contract["kind"], contract["readout_gain"], contract["hidden_dims"]) == (
                kind, GAINS[kind], BIG_WIDTHS)
            assert (model.head_kind == "plain") == all(not isinstance(m, torch.nn.LayerNorm) for m in model.mlp.modules())


def test_the_postln_head_normalizes_after_every_addition_with_the_resnet_shortcuts():
    """User 12-20 (round 2): x0 = LN(h_t), x_i = LN_i(skip + L_i(ELU(x_{i-1}))) with skips [identity, identity, bias-free
    P 1024 -> 512, identity], the block embedding in layer 1's branch input, no extra final LayerNorm; the head square
    decay's weights are the branch Linears and P; the forward is the hand formula."""
    elu = torch.nn.functional.elu
    for model in _models(BIG["postln"]):
        stream = list(model.mlp)[:4]
        assert [type(m) for m in model.mlp] == [PostLNLayer] * 4 + [torch.nn.Linear]
        assert [layer.projection is None for layer in stream] == [True, True, False, True]
        projection = stream[2].projection
        assert (projection.in_features, projection.out_features, projection.bias) == (1024, 512, None)
        assert (stream[0].extra, stream[0].linear.in_features) == (CONFIG.embedding_dim, 1024 + CONFIG.embedding_dim)
        norms = [m for m in model.mlp.modules() if isinstance(m, torch.nn.LayerNorm)]
        assert [m.normalized_shape[0] for m in norms] == BIG_WIDTHS and all(m.elementwise_affine for m in norms)
        assert activation_inputs(model.mlp) == [layer.tap for layer in stream]
        assert hidden_linear_weights(model.mlp) == [stream[0].linear.weight, stream[1].linear.weight,
                                                    stream[2].linear.weight, projection.weight, stream[3].linear.weight]
        contract = model.recurrent_contract()["mlp_head"]
        assert (contract["kind"], contract["skips"], contract["stream_start"], contract["branch_extra_columns"],
                contract["readout_gain"]) == ("postln", ["identity", "identity", "projection", "identity"], 1024,
                                              CONFIG.embedding_dim, 0.08)
        obs = _obs(64, torch.Generator().manual_seed(7))
        model.reset()
        with torch.no_grad():
            for layer in stream:                       # off the initialization (unit gain, zero shift) on every LN
                layer.norm.weight.uniform_(0.5, 1.5), layer.norm.bias.uniform_(-0.3, 0.3)
            latent = model.get_latent(obs)
            h, e = latent[:, :1024], latent[:, 1024:]
            x1 = stream[0].norm(h + stream[0].linear(torch.cat((elu(h), e), dim=-1)))
            x2 = stream[1].norm(x1 + stream[1].linear(elu(x1)))
            x3 = stream[2].norm(projection(x2) + stream[2].linear(elu(x2)))
            x4 = stream[3].norm(x3 + stream[3].linear(elu(x3)))
            torch.testing.assert_close(model.mean_output(latent, obs), model.mlp[4](x4))
            reference = torch.nn.functional.layer_norm(x3 + stream[3].linear(elu(x3)), (512,),
                                                       stream[3].norm.weight, stream[3].norm.bias, 1e-5)
            torch.testing.assert_close(x4, reference)


@pytest.mark.parametrize("kind, inner", [("gated", 64), ("gated_wide", 192)])
@pytest.mark.parametrize("direct", [False, True])
def test_the_gated_head_adds_gated_branches_to_the_recurrent_output(direct, kind, inner):
    """x0 = LN(h_t) + W_e e, e the other head inputs (the block embedding; with ``direct`` the critic's fused inputs too), two
    blocks x + W3 (SiLU(W1 LN(x)) * W2 LN(x)), inside as wide as the recurrent output or 8/3 of it, the output Linear of x; the
    head square decay's weights are W_e and every W1, W2, W3; the forward is the hand formula, its products but the output's in
    bf16."""
    width, linear = 64, torch.nn.functional.linear
    half = lambda x, layer: linear(x.bfloat16(), layer.weight.bfloat16())  # noqa: E731
    for model in _models(BIG[kind], hidden=width, critic_spec=dict(recurrent_inputs_to_heads=direct)):
        start, first, second, output = model.mlp
        assert [type(m) for m in model.mlp] == [GatedInput, GatedBlock, GatedBlock, torch.nn.Linear]
        extra = CONFIG.embedding_dim + (model.lstm.input_size if model.recurrent_inputs_to_heads else 0)
        assert (start.width, start.extra, start.linear.weight.shape) == (width, extra, (width, extra))
        hidden = [start.linear, *(layer for block in (first, second) for layer in (block.gate, block.up, block.down))]
        assert all(a is b.weight for a, b in zip(hidden_linear_weights(model.mlp), hidden, strict=True))
        assert all(layer.bias is None for layer in hidden) and output.bias is not None
        assert [layer.out_features for layer in hidden] == [width, *2 * (inner, inner, width)]
        assert activation_inputs(model.mlp) == [first.gate, second.gate]
        contract = model.recurrent_contract()["mlp_head"]
        assert (contract["kind"], contract["width"], contract["inner_width"], contract["blocks"], contract["extra_columns"],
                contract["readout_gain"], contract["products"]) == (kind, width, inner, 2, extra, 0.08, "bfloat16")
        obs = _obs(64, torch.Generator().manual_seed(7))
        model.reset()
        with torch.no_grad():
            latent = model.get_latent(obs)
            assert latent.shape[-1] == width + extra
            x = latent[:, :width] + half(latent[:, width:], start.linear)
            for block in (first, second):
                block.norm.weight.uniform_(0.5, 1.5), block.norm.bias.uniform_(-0.3, 0.3)       # off the initialization
                z = torch.nn.functional.layer_norm(x, (width,), block.norm.weight, block.norm.bias, 1e-5)
                x = x + half(torch.nn.functional.silu(half(z, block.gate)) * half(z, block.up), block.down)
            assert x.dtype == torch.float32
            torch.testing.assert_close(model.mean_output(latent, obs), linear(x, output.weight, output.bias))


@pytest.mark.parametrize("name", ["layernorm", "residual"])
def test_both_roles_carry_the_layernorms_and_the_residual_head_keeps_the_plain_weight_count(name):
    plain = _models(BIG["plain"])
    actor, critic = _models(BIG[name])
    for model, reference in zip((actor, critic), plain):
        norms = [m for m in model.mlp.modules() if isinstance(m, torch.nn.LayerNorm)]
        if name == "layernorm":                                   # one per hidden layer, none on the output layer
            assert [m.normalized_shape[0] for m in norms] == BIG_WIDTHS
            assert isinstance(model.mlp[-1], torch.nn.Linear) and not isinstance(model.mlp[-2], torch.nn.Linear)
        else:                                                     # one per block, then the final one
            assert [m.normalized_shape[0] for m in norms] == [512, 512, 512]
            assert [type(m) for m in model.mlp] == [torch.nn.Linear, ResidualBlock, ResidualBlock, torch.nn.LayerNorm,
                                                    torch.nn.Linear]
            assert model.mlp[1].up.out_features == 1152

            def count(mlp):
                return sum(p.numel() for p in mlp.parameters())

            assert abs(count(model.mlp) / count(reference.mlp) - 1.0) < 0.05
        assert model.recurrent_output_norm is not None            # LayerNorm(h_t) before the head stays


def test_the_resnet_head_streams_from_the_recurrent_output_with_identity_and_projection_skips():
    """User 12-20: for hidden_dims [1024, 1024, 512, 512] and LSTM 1024 on both roles, the stream starts at LN(h_t) (no
    input Linear), skips [identity, identity, bias-free projection 1024 -> 512, identity], the block embedding enters
    layer 1's branch Linear, a final LayerNorm and no activation before the output Linear; the parameters are the plain
    head's plus P and the five LayerNorms; the forward is the hand formula."""
    elu = torch.nn.functional.elu
    for model, reference in zip(_models(BIG["resnet"]), _models(BIG["plain"])):
        stream = list(model.mlp)[:4]
        assert [type(m) for m in model.mlp] == [StreamLayer] * 4 + [torch.nn.LayerNorm, torch.nn.Linear]
        assert [layer.projection is None for layer in stream] == [True, True, False, True]
        projection = stream[2].projection
        assert (projection.in_features, projection.out_features, projection.bias) == (1024, 512, None)
        assert (stream[0].extra, stream[0].linear.in_features) == (CONFIG.embedding_dim, 1024 + CONFIG.embedding_dim)
        assert [layer.linear.in_features for layer in stream[1:]] == [1024, 1024, 512]
        norms = [m for m in model.mlp.modules() if isinstance(m, torch.nn.LayerNorm)]
        assert [m.normalized_shape[0] for m in norms] == [1024, 1024, 1024, 512, 512]
        assert activation_inputs(model.mlp) == [layer.norm for layer in stream]    # the final LayerNorm feeds no ELU
        count = sum(p.numel() for p in model.mlp.parameters())
        assert count == sum(p.numel() for p in reference.mlp.parameters()) + 1024 * 512 + 2 * (3 * 1024 + 2 * 512)
        contract = model.recurrent_contract()["mlp_head"]
        assert (contract["kind"], contract["skips"], contract["stream_start"], contract["branch_extra_columns"],
                contract["readout_gain"]) == ("resnet", ["identity", "identity", "projection", "identity"], 1024,
                                              CONFIG.embedding_dim, 0.08)
        obs = _obs(64, torch.Generator().manual_seed(7))
        model.reset()
        with torch.no_grad():
            latent = model.get_latent(obs)
            h, e = latent[:, :1024], latent[:, 1024:]
            torch.testing.assert_close(e, model.block_embedding[obs[KEY][:, 0].long()])
            torch.testing.assert_close(h.mean(-1), torch.zeros(64), atol=1e-5, rtol=0)     # LN(h_t) at init
            s1 = h + stream[0].linear(torch.cat((elu(stream[0].norm(h)), e), dim=-1))
            s2 = s1 + stream[1].linear(elu(stream[1].norm(s1)))
            s3 = projection(s2) + stream[2].linear(elu(stream[2].norm(s2)))
            s4 = s3 + stream[3].linear(elu(stream[3].norm(s3)))
            torch.testing.assert_close(model.mean_output(latent, obs), model.mlp[5](model.mlp[4](s4)))


@pytest.mark.parametrize("name", list(SMALL))
def test_each_head_runs_the_recurrent_sequence_forward_and_backward(name):
    actor, critic = _models(SMALL[name], hidden=24)
    if name == "layernorm":
        assert [type(m).__name__ for m in actor.mlp] == ["Linear", "LayerNorm", "ELU"] * 2 + ["Linear"]
    if name == "residual":
        assert [type(m) for m in actor.mlp][1:3] == [ResidualBlock] * 2 and isinstance(actor.mlp[3], torch.nn.LayerNorm)
    inputs = 2 if name in ("residual", "gated") else len(SMALL[name]["hidden_dims"])     # residual, gated: one per block
    assert len(activation_inputs(actor.mlp)) == inputs and actor.recurrent_contract()["mlp_head"]["kind"] == name
    steps, lanes = 16, 6
    obs = _obs(steps * lanes, torch.Generator().manual_seed(1)).reshape(steps, lanes)
    masks = torch.ones(steps, lanes, dtype=torch.bool)
    hidden = (torch.zeros(1, lanes, 24), torch.zeros(1, lanes, 24))
    mean = actor(obs, masks=masks, hidden_state=hidden)
    value = critic(obs, masks=masks, hidden_state=hidden)
    assert mean.shape[:-1] == value.shape[:-1] and value.shape[-1] == 1
    assert torch.isfinite(mean).all() and torch.isfinite(value).all()
    (mean.square().mean() + value.square().mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in actor.mlp.parameters())


def _devices():
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("name", ["plain", "layernorm", "resnet", "gated"])
def test_the_diagnostics_match_a_direct_computation_without_host_reads(name, device):
    actor, critic = _models(SMALL[name], hidden=24, device=device)
    with torch.no_grad():
        for module in activation_inputs(actor.mlp):                     # about half the ELU inputs below -3
            if name == "gated":                                         # no bias: about a third of the wider gate inputs
                module.weight.mul_(10.0)
            else:
                module.bias.fill_(SATURATION_Z)
    optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=1e-3)
    diagnostics = UpdateDiagnostics({"actor": actor, "critic": critic}, device)
    generator = torch.Generator().manual_seed(5)
    returns, values = torch.randn(64, 1, generator=generator).to(device), torch.randn(64, 1, generator=generator).to(device)
    obs = _obs(128, generator, device)
    recorded = []
    hooks = [module.register_forward_hook(lambda m, a, out: recorded.append(out.detach().clone()))
             for module in activation_inputs(actor.mlp) + activation_inputs(critic.mlp)]
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
    try:
        diagnostics.begin(optimizer, returns, values)
        for _ in range(2):
            actor.reset(), critic.reset()
            loss = actor(obs).square().mean() + critic(obs).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        diagnostics.end()
        extras = diagnostics.extras()
    finally:
        if device == "cuda":
            torch.cuda.set_sync_debug_mode(0)
        for hook in hooks:
            hook.remove()
    metrics = diagnostics.metrics(extras.cpu().tolist())
    r, e = returns.double(), (returns - values).double()
    assert metrics["explained_variance"] == pytest.approx(1.0 - (e.var(unbiased=False) / r.var(unbiased=False)).item(),
                                                          rel=1e-9)
    # Per forward pair: the actor's k ELU inputs, then the critic's k.
    k = len(activation_inputs(actor.mlp))
    actor_outputs = [out for index, out in enumerate(recorded) if index % (2 * k) < k]
    sat = sum((out < SATURATION_Z).sum().item() for out in actor_outputs) / sum(out.numel() for out in actor_outputs)
    assert 0.1 < sat < 0.9 and metrics["saturation/actor"] == pytest.approx(sat, rel=1e-9)
    assert metrics["grad_norm/actor_layer_max"] >= metrics["grad_norm/actor_layer_mean"] > 0.0
    linears = [module for module in critic.mlp.modules() if isinstance(module, torch.nn.Linear)]
    for layer, module in enumerate(linears):
        rms = module.weight.detach().double().square().mean().sqrt().item()
        assert metrics[f"weight_rms/critic_layer{layer}"] == pytest.approx(rms, rel=1e-6)
    assert diagnostics.steps == 2 and not diagnostics._handles


@pytest.mark.parametrize("device", _devices())
def test_the_lstm_gate_sums_match_a_step_by_step_cell_on_the_first_sequence_forward(device):
    """The shares of input / forget / output gates below 0.05 (12-20) and above 0.95, their logits' mean and rms and the
    share of saturated cells (12-25) over the valid steps of the update's first sequence forward (later forwards not
    counted), checked against nn.LSTM's cell stepped by hand; the count itself reads nothing back to the host."""
    actor, critic = _models(SMALL["plain"], hidden=24, device=device)
    with torch.no_grad():
        actor.lstm.bias_ih_l0[24:48].fill_(-2.5)                  # about half the forget gates below 0.05
        actor.lstm.bias_ih_l0[72:80].fill_(3.0)                   # part of the output gates above 0.95
    optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=1e-3)
    diagnostics = UpdateDiagnostics({"actor": actor, "critic": critic}, device)
    generator = torch.Generator().manual_seed(9)
    steps, lanes = 16, 6
    obs = _obs(steps * lanes, generator, device).reshape(steps, lanes)
    masks = torch.ones(steps, lanes, dtype=torch.bool)
    # Four lanes' windows: two whole, two split by an episode end into padded trajectories (10 + 6, 3 + 13 steps).
    masks[10:, 1], masks[6:, 2], masks[3:, 3], masks[13:, 4] = False, False, False, False
    masks = masks.to(device)
    # Start cells partly beyond atanh(0.99) = 2.65.
    hidden = tuple(scale * torch.randn(1, lanes, 24, generator=generator).to(device) for scale in (1.0, 20.0))
    seen = []
    record = actor.lstm.register_forward_hook(lambda m, a, out: seen.append((a[0].detach(), a[1], out[0].detach())))
    returns = torch.randn(8, 1, generator=generator).to(device)
    diagnostics.begin(optimizer, returns, returns)
    try:
        for scale in (1.0, 3.0):                                  # the second forward must not enter the count
            actor(obs, masks=masks, hidden_state=tuple(scale * h for h in hidden))
            critic(obs, masks=masks, hidden_state=hidden)
    finally:
        diagnostics.end()
        record.remove()
    metrics = diagnostics.metrics(diagnostics.extras().cpu().tolist())
    x, (h, c), _ = seen[0]
    lstm, logits, cells = actor.lstm, {"input": [], "forget": [], "output": []}, []
    with torch.no_grad():
        h, c = h[0], c[0]
        for t in range(steps):
            z = x[t] @ lstm.weight_ih_l0.T + lstm.bias_ih_l0 + h @ lstm.weight_hh_l0.T + lstm.bias_hh_l0
            i, f, g, o = z.chunk(4, -1)
            for name, gate in (("input", i), ("forget", f), ("output", o)):
                logits[name].append(gate[masks[t]])
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            h = torch.sigmoid(o) * torch.tanh(c)
            cells.append(torch.tanh(c)[masks[t]])
    total = int(masks.sum()) * 24
    for name, values in logits.items():
        z = torch.cat(values).double()
        gate = torch.sigmoid(z)
        assert z.numel() == total
        for tag, expected in (("gate_low", (gate < 0.05).double().mean()), ("gate_high", (gate > 0.95).double().mean())):
            assert metrics[f"lstm_{tag}/actor_{name}"] == pytest.approx(expected.item(), abs=2.0 / total)
        assert metrics[f"lstm_logit_mean/actor_{name}"] == pytest.approx(z.mean().item(), abs=1e-3)
        assert metrics[f"lstm_logit_rms/actor_{name}"] == pytest.approx(z.square().mean().sqrt().item(), rel=1e-3)
    saturated = (torch.cat(cells).abs() > 0.99).double().mean().item()
    assert metrics["lstm_cell_saturated/actor"] == pytest.approx(saturated, abs=2.0 / total)
    assert 0.2 < metrics["lstm_gate_low/actor_forget"] < 0.8 and saturated > 0.02
    assert 0.1 < metrics["lstm_gate_high/actor_output"] < 0.5
    tags = [f"lstm_{tag}/critic_{name}" for tag in ("gate_low", "gate_high", "logit_mean", "logit_rms") for name in logits]
    assert {*tags, "lstm_cell_saturated/critic"} <= set(metrics)
    if device == "cuda":
        diagnostics.begin(optimizer, returns, returns)
        diagnostics._gate_masks["actor"] = masks
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            diagnostics._gate_hook("actor", 0)(actor.lstm, (x, seen[0][1]), (seen[0][2], None))
        finally:
            torch.cuda.set_sync_debug_mode(0)
            diagnostics.end()

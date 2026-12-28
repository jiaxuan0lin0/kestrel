"""The task's default configuration is the training we use: a run needs no override for these values."""
from __future__ import annotations

from manipulation.tasks.kestrel.core.rl.split_head import SplitHeadConfig
from manipulation.tasks.kestrel.task.env_cfg import KestrelEnvCfg
from manipulation.tasks.kestrel.task.runner_cfg import KestrelRunnerCfg
from manipulation.tasks.kestrel.task.state.task_state import KestrelTaskStateCfg


def test_the_square_decays_are_on():
    agent = KestrelRunnerCfg().to_dict()
    decays = {"actor_lstm": 0.04, "critic_lstm": 0.08, "actor_head": 0.04, "critic_head": 0.08, "attention_project": 0.04}
    assert {name: agent[f"{name}_square_decay"] for name in decays} == decays
    assert agent["attention_output_projection_square_decay"] == 0.0
    # One decay per optimizer group: the constant decays of the LSTM matrices stay off.
    assert agent["actor_lstm_weight_decay"] == agent["critic_lstm_weight_decay"] == 0.0


def test_both_networks_are_the_entity_tokens_with_a_fused_memory_each():
    agent, env = KestrelRunnerCfg().to_dict(), KestrelEnvCfg()
    assert (agent["entity_token_layers"], agent["entity_token_width"], agent["entity_token_memory"]) == (4, 256, "each")
    assert agent["entity_memory_fusion"] and agent["entity_surface_tokens"] and agent["micro_batches"] == 4
    # What the tokens read of the environment.
    assert env.fingertip_error and env.target_hand_geometry


def test_the_heads_are_gated_and_the_split_head_has_layer_norms():
    agent = KestrelRunnerCfg().to_dict()
    assert (agent["actor_mlp_head"], agent["critic_mlp_head"]) == ("gated", "gated")
    assert (agent["actor_readout_gain"], agent["critic_readout_gain"]) == (0.08, 0.08)
    split = SplitHeadConfig(**agent["actor"]["split_head"])
    assert split.layer_norm and split.square_decay == 0.04


def test_neither_role_normalizes_the_lstm_output():
    agent = KestrelRunnerCfg().to_dict()
    assert {role: agent[role]["recurrent_output_layer_norm"] for role in ("actor", "critic")} == {"actor": False, "critic": False}


def test_the_critic_reads_the_present_past_its_lstm():
    agent = KestrelRunnerCfg().to_dict()
    assert {role: agent[role]["recurrent_inputs_to_heads"] for role in ("actor", "critic")} == {"actor": False, "critic": True}
    assert "object_velocity" in agent["obs_groups"]["critic"]


def test_both_lstms_pull_closed_gates_back():
    agent = KestrelRunnerCfg().to_dict()
    assert agent["actor"]["recurrent_closed_gate_coef"] == agent["critic"]["recurrent_closed_gate_coef"] == 1e-4


def test_the_actors_lstm_follows_the_kl_rate():
    agent = KestrelRunnerCfg().to_dict()
    algorithm = agent["algorithm"]
    assert agent["actor_lstm_learning_rate"] is None and algorithm["learning_rate"] == 3e-4
    assert algorithm["epoch_start_learning_rate"] == 1e-4 and algorithm["epoch_max_learning_rate"] == 5e-4
    assert agent["actor_lstm_rate_ratio"] == 1.0


def test_the_path_field_is_read_without_noise():
    assert KestrelTaskStateCfg(asset_name="object").hand_rope_noise_std == 0.0

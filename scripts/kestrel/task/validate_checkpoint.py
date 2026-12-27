"""Small real-simulation check of a Kestrel checkpoint's playback on the in-episode ladder.

Run on a compute node with 64 environments; ``--checkpoint`` a native Kestrel checkpoint of this tree's arm (its
task state's ``ladder_layout`` / ``palm_points``; another arm's checkpoint is refused at the load by its contract). A few
control steps of the playback runner: finite rewards, every episode's ladder state within its layout's range (h, g, the
confirmed prefix, the paid count) and its current row's tensors those of the layout's table, the 0.2 s hold, the replay
bindings classified. This checks integration, not trained-policy success rates.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main():
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab_tasks.utils import setup_preset_cli
    from manipulation.tasks.kestrel.core.targets.defaults import KESTREL_TARGET_SET
    from manipulation.tasks.kestrel.core.targets.selection import add_selection_arguments, resolve_selection

    parser = argparse.ArgumentParser(description=__doc__)
    add_launcher_args(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=64)
    add_selection_arguments(parser, default=KESTREL_TARGET_SET)
    args, _ = setup_preset_cli(parser)
    sys.argv = [sys.argv[0]]
    target_set, selected = resolve_selection(args)
    args.report.mkdir(parents=True, exist_ok=True)

    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from manipulation.tasks.kestrel.task.env_cfg import KestrelEnvCfg
    from manipulation.tasks.kestrel.task.runner_cfg import KestrelRunnerCfg
    from manipulation.tasks.kestrel.task.runner import KestrelRunner
    from manipulation.tasks.kestrel.core.rl.playback import PlaybackRunner

    cfg = KestrelEnvCfg(target_set=str(target_set.path), targets=selected.target_ids)
    cfg.scene.num_envs, cfg.sim.device, cfg.seed = args.num_envs, args.device, 42
    cfg.log_dir = str(args.report)
    agent = KestrelRunnerCfg()
    agent.device = args.device
    cfg.events.reset_scene.params["update_statistics"] = False
    report = {"checkpoint": str(args.checkpoint.resolve()), "ladder_layout": cfg.actions.task_state.ladder_layout,
              "palm_points": cfg.actions.task_state.palm_points,
              "num_envs": args.num_envs, "targets": list(selected.target_ids), "checks": []}

    with launch_simulation(cfg, args):
        from manipulation.tasks.kestrel.core.env import KestrelEnv
        raw = KestrelEnv(cfg=cfg)
        env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
        from manipulation.tasks.kestrel.core.task_state.tracker import get_task_state
        from manipulation.tasks.kestrel.task.pool.state_codec import ContinuationStateCodec
        from manipulation.tasks.kestrel.task.course.ladder import popcount

        tracker = get_task_state(raw)
        player = PlaybackRunner(env, agent.to_dict(), device=args.device, stage_runner=KestrelRunner)
        player.load(str(args.checkpoint))
        policy = player.get_inference_policy(device=args.device)
        obs = env.get_observations()
        for _ in range(8):
            with torch.inference_mode():
                obs, rewards, _, _ = env.step(policy(obs))
            assert torch.isfinite(rewards).all()
        ladder, table = tracker.ladder, tracker._ladder_table
        assert ladder.layout.name == cfg.actions.task_state.ladder_layout
        K = ladder.K
        assert bool(((ladder.h >= 0) & (ladder.h <= K) & (ladder.h0 <= ladder.h)).all())
        assert torch.equal(ladder.confirmed_mask, (torch.ones_like(ladder.h) << ladder.h) - 1)
        assert torch.equal(ladder.paid_count, popcount(ladder.paid_mask))
        assert not bool((ladder.paid_mask & ((torch.ones_like(ladder.h0) << ladder.h0) - 1)).any())
        row = ladder.band - 1
        assert torch.equal(tracker.episode_position_tolerance_m, table.position_m[row])
        assert torch.equal(tracker.episode_shape, table.shape[row])
        assert torch.equal(tracker.lift.active, table.lift_active[row])
        assert torch.all(tracker.lifecycle.success_hold_threshold == 48)
        # Lazy geometry metadata must not become unclassified replay state.
        ContinuationStateCodec(raw)
        report["checks"].append("ladder_playback_row_tensors_and_replay_bindings")
        report["passed"] = True
        (args.report / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
        env.close()


if __name__ == "__main__":
    main()

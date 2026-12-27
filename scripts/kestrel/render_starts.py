"""Render arm start-table rows: each row reset through the task's own reset, held with zero actions, filmed.

Every row is a near start of the Kestrel arm start table, given as ``TARGET:INDEX`` (the target's INDEX-th near
start in the table) or ``TARGET:O:L:C`` (orientation index within the target, level index, cell index within the
orientation: the near-start filter's columns), or read from an npz with the columns target_id, orientation, level and
cell (``--rows-file``; e.g. the filter's ``all_hold.npz``, optionally only its ``accepted`` rows). The environment is
the task's own (its configuration, P1's Newton physics, the training's domain randomization and the Kestrel
reset): ``ArmMountedResetMixin.pin_starts`` pins the row in an environment holding the target's object (at the cell
centre, table height shift 0), the environment resets, and the policy's zero action holds the written commands for
``--seconds``. One clip per row, filmed by the Newton GL visualizer (core/video.py) on this process's GPU, the source
burnt into every frame; a clip ends early at the environment's termination. ``manifest.json`` lists every clip.

    ../env_isaaclab_newton_20261218/bin/python scripts/kestrel/render_starts.py \
      --target-set h22_basic_restmodes --rows 28800062753:0,28800062754:3:1:57 --seconds 5 \
      --num_envs 16 --device cuda:0 --output /tmp/starts
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TASK = "Isaac-Kestrel-FR3-H22-v0"
KIND_NAMES = ("near, self-stable", "near, hand-supported", "HOVER FALLBACK (the near IK failed)")
# The hand view: the tracking camera on the palm body, offsets in its frame [m] (the object, fingers and table).
HAND_VIEW = {"track_path": "robot/right_hand_C_MC", "eye": (0.286, -0.328, 0.105), "lookat": (0.01, 0.0, -0.033)}


def _parse_rows(text: str | None, rows_file: Path | None, accepted_only: bool) -> list[tuple[int, ...]]:
    rows = []
    for piece in (text or "").split(","):
        if piece.strip():
            values = tuple(int(value) for value in piece.strip().split(":"))
            if len(values) not in (2, 4):
                raise ValueError(f"A row is TARGET:INDEX or TARGET:O:L:C, not {piece!r}.")
            rows.append(values)
    if rows_file is not None:
        import numpy as np

        data = np.load(rows_file)
        keep = data["accepted"].astype(bool) if accepted_only else np.ones(len(data["target_id"]), dtype=bool)
        rows += [tuple(int(v) for v in row) for row in zip(*(data[k][keep] for k in ("target_id", "orientation",
                                                                                     "level", "cell")))]
    if not rows:
        raise ValueError("No rows: give --rows or --rows-file.")
    return rows


def _resolve_rows(term, rows: list[tuple[int, ...]]) -> list[dict]:
    """Per row its target slot, stored near index, an environment holding the target's object, and its (orientation,
    level, cell) decoded from the table (the label's)."""
    import torch

    from manipulation.tasks.kestrel.core.mdp.arm_starts import grid_bins, unpack_cells

    table, device = term._arm_starts, term._device
    slot_of = {int(t): s for s, t in enumerate(term._target_ids.tolist())}
    env_object = term._object_catalog.env_object_index.tolist()
    nx, ny = grid_bins(table.grid)
    resolved = []
    for row in rows:
        slot = slot_of[row[0]]
        first, count = int(table.slot_near_first[slot]), int(table.slot_near_count[slot])
        if len(row) == 2:
            if not 0 <= row[1] < count:
                raise ValueError(f"Target {row[0]} has {count} near starts; index {row[1]} is outside them.")
            stored = first + row[1]
        else:
            stored = int(table.stored_index(*(torch.tensor([v], device=device) for v in (slot, *row[1:])))[0])
            if stored < 0:
                raise ValueError(f"The start table stores no near cell (orientation, level, cell) = {row[1:]} for "
                                 f"target {row[0]}.")
        packed, yaw_bin, x_bin, y_bin = (int(v) for v in unpack_cells(table.cell[stored].long(), table.grid))
        obj = int(term._target_slot_object[slot])
        resolved.append({"row": list(row), "target_id": row[0], "slot": slot, "stored": stored,
                         "near_index": stored - first, "orientation": packed // table.levels,
                         "level": packed % table.levels, "cell": (yaw_bin * nx + x_bin) * ny + y_bin,
                         "env": env_object.index(obj)})
    return resolved


def _label(frame, lines: list[str]):
    """The frame with ``lines`` burnt in at its top left."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    image = Image.fromarray(np.ascontiguousarray(frame[..., :3]))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=22)
    height = 28 * len(lines) + 12
    width = max(draw.textlength(line, font=font) for line in lines) + 20
    draw.rectangle((0, 0, width, height), fill=(0, 0, 0))
    for i, line in enumerate(lines):
        draw.text((10, 6 + 28 * i), line, fill=(255, 255, 255), font=font)
    return np.asarray(image)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rows", help="TARGET:INDEX or TARGET:O:L:C, comma separated.")
    parser.add_argument("--rows-file", type=Path, help="npz with target_id, orientation, level, cell columns.")
    parser.add_argument("--accepted-only", action="store_true", help="With --rows-file: only its accepted rows.")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--target-set", required=True, help="The TargetSet whose arm start table holds the rows.")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--view", choices=("hand", "scene"), default="hand")
    parser.add_argument("--output", type=Path, required=True)
    args, passthrough = parser.parse_known_args()
    rows = _parse_rows(args.rows, args.rows_file, args.accepted_only)

    from train import train as launcher
    from manipulation.tasks.kestrel.registry import register_gym_tasks

    register_gym_tasks()
    args.targets = ",".join(str(t) for t in dict.fromkeys(row[0] for row in rows))
    target_set, _ = launcher._target_arguments(args, passthrough)
    upstream = ["--task", TASK, "--external_callback", "manipulation.tasks.register_tasks_for_isaaclab",
                "--num_envs", str(args.num_envs), "--device", args.device, "--viz", "newton", *passthrough,
                *launcher.PLAY_OVERRIDES]
    args_cli = launcher._upstream_args(upstream, play=True)
    env_cfg, _ = launcher._task_configs(args_cli)

    import imageio.v2 as imageio
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab.visualizers.visualizer_cfg import TrackingCameraCfg
    from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env

    from manipulation.tasks.kestrel.core.video import follow_env, frame_video_env, use_egl_device

    if args.view == "hand":
        env_cfg.sim.visualizer_cfgs[0].cameras = [TrackingCameraCfg(**HAND_VIEW)]
    with launch_simulation(env_cfg, args_cli):
        apply_env_overrides(args_cli, env_cfg)
        frame_video_env(env_cfg, 0)
        use_egl_device(args_cli.device)
        env = create_isaaclab_env(TASK, env_cfg, args_cli, convert_marl_to_single_agent=False)
        try:
            task = env.unwrapped
            term = task.event_manager.get_term_cfg("reset_scene").func
            viz = next(v for v in task.sim.visualizers if v.cfg.backend.visualizer_type == "newton")
            resolved = _resolve_rows(term, rows)
            table_name = Path(term._arm_start_table_path).name
            actions = torch.zeros(task.num_envs, task.action_manager.total_action_dim, device=task.device)
            steps = int(round(args.seconds / task.step_dt))
            terms = task.termination_manager.active_terms
            obj = task.scene["object"]
            args.output.mkdir(parents=True, exist_ok=True)
            manifest = {"target_set": str(target_set.path), "arm_start_table": str(term._arm_start_table_path),
                        "seconds": args.seconds, "view": args.view, "clips": []}
            for index, row in enumerate(resolved):
                k = row["env"]
                ids = torch.tensor([k], device=task.device)
                # The real reset with this row pinned: the cell centre, no table height shift.
                term.pin_starts(ids, torch.tensor([row["slot"]], device=task.device),
                                torch.tensor([row["stored"]], device=task.device), True,
                                jitter=torch.zeros(1, 3, device=task.device),
                                table_shift_m=torch.zeros(1, device=task.device))
                follow_env(viz, k)
                env.reset()
                kind = KIND_NAMES[int(term.start_kind[k])]
                z0 = float(obj.data.root_pos_w[k, 2])
                source = (f"SOURCE: {table_name} near start {row['near_index']} of target {row['target_id']} "
                          f"(o {row['orientation']}, l {row['level']}, c {row['cell']})")
                path = args.output / f"start_{index:03d}_t{row['target_id']}_o{row['orientation']}_l{row['level']}" \
                                     f"_c{row['cell']}.mp4"
                ended = None
                with imageio.get_writer(path, fps=round(1.0 / task.step_dt), codec="libx264", quality=8,
                                        macro_block_size=8) as writer:
                    for step in range(steps):
                        frame = viz.render_tracking_rgb_array()
                        writer.append_data(_label(frame, [source, f"{kind}; zero actions, task reset + DR; "
                                                                  f"t = {step * task.step_dt:.2f} s"]))
                        env.step(actions)
                        if bool(task.reset_buf[k]):
                            ended = {"step": step + 1, "terms": [name for name in terms
                                                                 if bool(task.termination_manager.get_term(name)[k])]}
                            break
                term.unpin_starts(ids)
                clip = {**row, "clip": path.name, "kind": kind, "object_z0_m": z0,
                        "object_dz_m": None if ended else float(obj.data.root_pos_w[k, 2]) - z0, "ended": ended}
                manifest["clips"].append(clip)
                print(f"[RENDER] {path.name}: {kind}, ended {ended}", flush=True)
            (args.output / "manifest.json").write_text(json.dumps(manifest, indent=1))
        finally:
            close_env(env)


if __name__ == "__main__":
    main()

"""Train or play the Kestrel task with RSL-RL, without Isaac Sim (Isaac Lab + Newton).

    python train/train.py --target-set example --list-targets

train/README.md has the training commands.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import sys
from functools import partial
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _prepend_project_root() -> None:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))


_prepend_project_root()
from manipulation.tasks.kestrel.registry import RUNNER_ENTRY_POINT, TASK_ID

# Playback: no curriculum, frozen target statistics, and the nominal table height from the first reset on (the FR3
# table-height draw off).
PLAY_OVERRIDES = ("env.curriculum=null", "env.events.reset_scene.params.update_statistics=false",
                  "env.events.reset_scene.params.table_height_dr_m=0.0")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train or play the Kestrel task.", allow_abbrev=False)
    parser.add_argument("--task", default=TASK_ID, choices=(TASK_ID,), help="Registered Gym task ID.")
    parser.add_argument("--targets", metavar="ID,...", help="Ordered target labels from the selected TargetSet.")
    parser.add_argument("--target-set", help="Native TargetSet name or directory.")
    parser.add_argument("--list-targets", action="store_true", help="List selected TargetSet targets and exit.")
    parser.add_argument("--check-data", action="store_true",
                        help="Check that every file the target set needs is in the data directory and exit.")
    parser.add_argument("--device", help="cuda:N, or a comma-separated list of visible CUDA devices (one worker per "
                        "device).")
    parser.add_argument("--play", action="store_true", help="Read-only playback of a new-schema checkpoint.")
    parser.add_argument("--actuation-probe", action="store_true", help="With --play, explicitly allow an actuation intervention.")
    parser.add_argument("--amend", action="append", nargs="+", default=[], metavar="NAME=VALUE",
                        help="Explicit resume amendments; accepted names are declared by the runner.")
    parser.add_argument("--resume", action="store_true", help="Training: load a checkpoint (--checkpoint FILE, else the newest "
                        "--load_run / --checkpoint match under the experiment) and continue from it.")
    parser.add_argument("--load_run", help="With --resume or --play: the run-directory pattern to search (default: the "
                        "agent's).")
    parser.add_argument("--checkpoint", help="A checkpoint file, or with --resume a file-name pattern under the run.")
    parser.add_argument("--continue-run", action="store_true", help="With --resume, continue the checkpoint's matching experiment log.")
    parser.add_argument("--cpu-threads", type=int, help="CPU threads per worker; default: allocation share, capped at 32.")
    parser.add_argument("--startup-profile", type=Path, help="Write per-rank scene and simulation startup timings here.")
    return parser


def _parse_devices(value: str | None) -> tuple[str, ...]:
    """Validate CUDA device lists without importing torch or the simulator."""
    if value is None:
        return ()
    devices = tuple(part.strip() for part in value.split(","))
    if devices in (("cpu",), ("cuda",)):
        return devices
    if not all(re.fullmatch(r"cuda:[0-9]+", device) for device in devices):
        raise ValueError("--device must be cuda:N or a list such as cuda:0,cuda:1 (or cpu).")
    devices = tuple(f"cuda:{int(device.split(':')[1])}" for device in devices)
    if len(set(devices)) != len(devices):
        raise ValueError("--device contains duplicate GPU indices.")
    return devices


def _worker_rank() -> tuple[int, int, int] | None:
    """A torchrun worker must never recursively start another worker group."""
    names = ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    if not any(name in os.environ for name in names):
        return None
    try:
        rank, local_rank, world_size = (int(os.environ[name]) for name in names)
    except (KeyError, ValueError) as error:
        raise ValueError("Distributed workers require integer RANK, LOCAL_RANK, and WORLD_SIZE.") from error
    if world_size < 1 or not 0 <= rank < world_size or not 0 <= local_rank < world_size:
        raise ValueError("Invalid distributed RANK, LOCAL_RANK, or WORLD_SIZE.")
    return rank, local_rank, world_size


def _cuda_device_count() -> int:
    # This only queries CUDA availability; no Isaac Lab modules are imported.
    import torch

    return torch.cuda.device_count()


def _selected_gpu_tokens(devices: tuple[str, ...]) -> tuple[str, ...]:
    """Map logical indices through scheduler masks, preserving GPU/MIG UUIDs."""
    count = _cuda_device_count()
    indices = tuple(int(device.split(":")[1]) for device in devices)
    if any(index >= count for index in indices):
        raise ValueError(
            f"Requested {','.join(devices)}, but only {count} CUDA GPU(s) are visible. "
            "GPU indices are relative to CUDA_VISIBLE_DEVICES when it is set."
        )
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    tokens = tuple(token.strip() for token in visible.split(",")) if visible is not None else tuple(map(str, range(count)))
    if any(index >= len(tokens) for index in indices):
        raise ValueError("CUDA_VISIBLE_DEVICES does not contain every requested GPU.")
    return tuple(tokens[index] for index in indices)


def _replace_cli_option(arguments: list[str], name: str, value: str) -> list[str]:
    result = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument == name:
            index += 2
            continue
        if not argument.startswith(name + "="):
            result.append(argument)
        index += 1
    return [*result, name, value]


def _launch_distributed(devices: tuple[str, ...], arguments: list[str]) -> None:
    tokens = _selected_gpu_tokens(devices)
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(tokens)
    arguments = _replace_cli_option(arguments, "--device", "cuda:0")
    seed_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    seed_parser.add_argument("--seed")
    seed_args, _ = seed_parser.parse_known_args(arguments)
    if seed_args.seed == "-1":
        # Upstream adds global rank to this base seed. Choose a random base
        # once here so independently launched workers cannot choose it again.
        base_seed = secrets.randbelow(10001)
        arguments = _replace_cli_option(arguments, "--seed", str(base_seed))
        print(f"[INFO] Distributed random base seed: {base_seed}.", flush=True)
    if "--distributed" not in arguments:
        arguments.append("--distributed")
    if not any(argument == "--run_timestamp" or argument.startswith("--run_timestamp=") for argument in arguments):
        # Every rank names the same run directory (rank 0's is the run's; StageRunner shares it).
        from datetime import datetime

        arguments.append(f"--run_timestamp={datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}")
    command = [
        sys.executable, "-m", "torch.distributed.run",
        "--standalone", "--nnodes=1", f"--nproc-per-node={len(devices)}",
        str(Path(__file__).resolve()), *arguments,
    ]
    mapping = ", ".join(
        f"rank {rank}: {device} -> {token} (worker cuda:0)"
        for rank, (device, token) in enumerate(zip(devices, tokens))
    )
    print(f"[INFO] Starting {len(devices)} GPU workers: {mapping}.", flush=True)
    print("[INFO] --num_envs is per GPU; global environments = GPUs × --num_envs.", flush=True)
    # Replace the launcher so torchrun owns process cleanup, signals, and the
    # final exit status. No simulator is created in this parent process.
    os.execvpe(sys.executable, command, environment)


def _set_agent_device(arguments: list[str], device: str) -> None:
    for argument in arguments:
        if argument.lstrip("+").startswith("agent.device="):
            configured = argument.split("=", 1)[1].strip("\"'")
            if configured != device:
                raise ValueError(
                    f"agent.device={configured} conflicts with --device {device}; "
                    "simulation and policy must use the same GPU."
                )
            return
    arguments.append(f"agent.device={device}")


def _load_selection(target_set_name, raw_ids):
    from manipulation.tasks.kestrel.core.targets.target_set import load
    target_set = load(target_set_name)
    if raw_ids is None:
        selected = target_set.target_ids
    elif isinstance(raw_ids, str):
        selected = tuple(int(piece.strip()) for piece in raw_ids.split(","))
    else:
        selected = tuple(raw_ids)
    return target_set, target_set.select(selected).target_ids


def _target_arguments(args, passthrough):
    """Resolve CLI or explicit Hydra target fields once and pass native fields upstream."""
    values = {}
    retained = []
    for argument in passthrough:
        key, separator, value = argument.partition("=")
        key = key.lstrip("+")
        if separator and key in ("env.target_set", "env.targets"):
            if key in values:
                raise ValueError(f"Repeated target field {key}")
            try:
                values[key] = json.loads(value)
            except json.JSONDecodeError:
                values[key] = value
        else:
            retained.append(argument)
    if args.target_set is not None and "env.target_set" in values:
        raise ValueError("Specify target set once, through --target-set or env.target_set")
    if args.targets is not None and "env.targets" in values:
        raise ValueError("Specify targets once, through --targets or env.targets")
    from manipulation.tasks.kestrel.core.targets.defaults import (
        KESTREL_TARGET_SET, NEAR_START_ROWS_FILE, NEAR_START_ROWS_PARAMETER, BASIC_HAND_TABLES,
    )
    name = args.target_set if args.target_set is not None else values.get("env.target_set", KESTREL_TARGET_SET)
    labels = args.targets if args.targets is not None else values.get("env.targets")
    target_set, selected = _load_selection(name, labels)
    if target_set.has_prop_masses:
        from manipulation.tasks.kestrel.core.data_root import shape_table_path
        from manipulation.tasks.kestrel.core.targets.authored_mass import (
            AUTHORED_MASS_ROOT,
        )

        assets = Path(target_set.asset_roots[AUTHORED_MASS_ROOT])
        tables = {"env.point_token_table_path": "point_token_table.npz",
                  "env.shape_table_path": shape_table_path(assets),
                  "env.actions.task_state.hand_rope_sdf_path": "object_sdf_1p5mm.npz"}
        for field, filename in BASIC_HAND_TABLES.items():
            tables[f"env.actions.task_state.{field}"] = target_set.derived_directory / filename
        tables[f"env.events.reset_scene.params.{NEAR_START_ROWS_PARAMETER}"] = (
            target_set.derived_directory / NEAR_START_ROWS_FILE)
        supplied = {arg.partition("=")[0].lstrip("+") for arg in retained}
        for key, filename in tables.items():
            if key not in supplied:
                retained.append(f"{key}={json.dumps(str(assets / filename))}")
    retained.extend([f"env.target_set={json.dumps(str(target_set.path))}",
                     f"env.targets={json.dumps(list(selected), separators=(',', ':'))}"])
    passthrough[:] = retained
    return target_set, selected


def _missing_basic_inputs(target_set, arguments):
    """Report missing files before launching workers. Native loaders check contents and digests."""
    from manipulation.tasks.kestrel.core.targets.defaults import (
        KESTREL_ARTIFACTS, HAND_ROPE_FIELD_FILES, NEAR_START_ROWS_FILE, NEAR_START_ROWS_PARAMETER,
        BASIC_HAND_TABLES,
    )

    from manipulation.tasks.kestrel.core.data_root import FROZEN_ENCODER_FILE, stored

    if not target_set.has_prop_masses:
        return []
    derived = target_set.derived_directory
    kinds = set()
    for sidecar in derived.glob("*.header.json"):
        header = json.loads(sidecar.read_text())
        if header.get("target_set") == target_set.digest and Path(str(sidecar).removesuffix(".header.json")).is_file():
            kinds.add(header["kind"])
    overrides = dict(arg.lstrip("+").split("=", 1) for arg in arguments if "=" in arg)
    missing = [kind for key, kind in KESTREL_ARTIFACTS.items()
               if kind not in kinds and f"env.events.reset_scene.params.{key}" not in overrides]
    for kind in ("derived_input/reference_contact_table", "derived_input/reference_contact_patch_arrays"):
        if kind not in kinds:
            missing.append(kind)
    for field, filename in BASIC_HAND_TABLES.items():
        key = f"env.actions.task_state.{field}"
        path = Path(overrides.get(key, str(derived / filename)).strip("\"'")).expanduser()
        # The rope field is a directory of three files; the way tables are files.
        files = ([path / name for name in HAND_ROPE_FIELD_FILES.values()] if field == "hand_rope_field_path"
                 else [path])
        missing.extend(f"{field}: {stored(file)}" for file in files if not file.is_file())
    # The object files of _target_arguments' table and the near start rows; then the objects themselves.
    for key, default in {"env.events.reset_scene.params." + NEAR_START_ROWS_PARAMETER: derived / NEAR_START_ROWS_FILE,
                         "env.point_token_table_path": None, "env.shape_table_path": None,
                         "env.actions.task_state.hand_rope_sdf_path": None}.items():
        path = overrides.get(key, default)
        if path is None:
            continue
        path = Path(str(path).strip("\"'")).expanduser()
        files = [path, path.with_name(FROZEN_ENCODER_FILE)] if key == "env.shape_table_path" else [path]
        missing.extend(f"{key.rpartition('.')[2]}: {stored(file)}" for file in files if not file.is_file())
    absent = [spec["path"] for item in target_set.metadata["objects"] for spec in (item["usd"], item["geometry"])
              if not (Path(target_set.asset_roots[spec["root"]]) / spec["path"]).is_file()]
    if absent:
        missing.append(f"{len(absent)} object files, for example {absent[0]}")
    return missing


def _continued_run_dir(arguments: list[str], checkpoint_path: Path | None) -> Path | None:
    """The checkpoint's run directory when it belongs to --experiment_name, else None."""
    if checkpoint_path is None:
        return None
    experiment_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    experiment_parser.add_argument("--experiment_name")
    experiment = experiment_parser.parse_known_args(arguments)[0].experiment_name
    # Upstream resolves logs/rsl_rl/<experiment> against the working directory.
    if experiment and checkpoint_path.parent.parent == (Path("logs") / "rsl_rl" / experiment).resolve():
        return checkpoint_path.parent
    return None


def _task_runner(*, play=False, actuation_probe=False, amendments=None, log_dir_override=None):
    """Resolve exactly the registry's runner; the runner validates its declared operations."""
    import importlib

    module, attribute = RUNNER_ENTRY_POINT.split(":", 1)
    runner = getattr(importlib.import_module(module), attribute)
    if amendments and set(amendments) - runner.RESUME_AMENDMENTS.keys():
        raise ValueError(f"Unsupported resume amendments: {sorted(set(amendments) - runner.RESUME_AMENDMENTS.keys())}")
    if play:
        from manipulation.tasks.kestrel.core.rl.playback import PlaybackRunner
        return partial(PlaybackRunner, stage_runner=runner, actuation_probe=actuation_probe)
    return partial(runner, amendments=amendments, log_dir_override=log_dir_override)


def _upstream_args(argv: list[str], *, play: bool) -> argparse.Namespace:
    """Isaac Lab 3.1's RSL-RL command line (its train / play entrypoints' arguments; the remaining words become the Hydra
    overrides). The external callback registers the local tasks before the preset setup reads their Gym metadata."""
    from isaaclab.app import add_launcher_args
    from isaaclab.utils.string import list_intersection
    from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
    from isaaclab_rl.entrypoints.common import (
        add_common_play_args, add_common_train_args, enable_cameras_for_video, set_hydra_args)
    from isaaclab_tasks.utils import setup_preset_cli

    parser = argparse.ArgumentParser(description="Play a Kestrel checkpoint." if play else
                                     "Train Kestrel.")
    add_args = add_common_play_args if play else add_common_train_args
    add_args(parser, agent_default="rsl_rl_cfg_entry_point", agent_help="Name of the RL agent configuration entry point.")
    parser.add_argument("--external_callback", default=None, help="Fully qualified path of the task registration.")
    parser.add_argument("--variant", metavar="MODULE", help="A module whose configure(env_cfg, agent_cfg) changes the task's "
                        "configuration before anything is built.")
    cli_args.add_rsl_rl_args(parser)
    add_launcher_args(parser)
    # The command line upstream's entrypoint would read: the task callback returns sys.argv[1:] as the words it left,
    # and only the Hydra overrides in both lists (the launcher's target fields and play overrides included) reach Hydra.
    sys.argv = [sys.argv[0], *argv]
    registration = cli_args.register_external_tasks(argv)
    args_cli, remaining = setup_preset_cli(parser, argv)
    if registration is not None:
        _, registration = setup_preset_cli(parser, registration)
    enable_cameras_for_video(args_cli)
    set_hydra_args(list_intersection(remaining, registration))
    if args_cli.video == "viz":
        # A bare --video records the task's view: the Newton GL template's tracking camera (core/video.py).
        from manipulation.tasks.kestrel.core.video import VIDEO_SOURCE

        args_cli.video = VIDEO_SOURCE
    return args_cli


def _prepare_video(env_cfg, args_cli: argparse.Namespace) -> None:
    """After the --num_envs override, before the environment is built: a Newton visualizer (a --video recording's or
    --viz newton) frames one environment and renders on this rank's GPU (core/video.py)."""
    from manipulation.tasks.kestrel.core.video import frame_video_env, use_egl_device

    if any(not isinstance(viewer.backend, list) and viewer.backend.visualizer_type == "newton"
           for viewer in env_cfg.sim.visualizer_cfgs):
        frame_video_env(env_cfg)
        use_egl_device(args_cli.device)


def _task_configs(args_cli: argparse.Namespace):
    """The task's environment and agent configurations with the Hydra overrides applied, then changed by the --variant."""
    import importlib

    from isaaclab_tasks.utils import resolve_task_config

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent)
    if args_cli.variant is not None:
        importlib.import_module(args_cli.variant).configure(env_cfg, agent_cfg)
    return env_cfg, agent_cfg


def _checkpoint(args_cli: argparse.Namespace, agent_cfg, log_root: str, explicit: Path | None) -> str:
    """The checkpoint to load: the explicit file, else the newest match of --load_run / --checkpoint under the
    experiment (the agent configuration's load_run / load_checkpoint by default)."""
    from isaaclab_tasks.utils import get_checkpoint_path

    if explicit is not None:
        return str(explicit)
    return get_checkpoint_path(log_root, args_cli.load_run or agent_cfg.load_run,
                               args_cli.checkpoint or agent_cfg.load_checkpoint)


def _train(args_cli: argparse.Namespace, runner_type, *, resume: bool, checkpoint: Path | None,
           run_dir: Path | None) -> None:
    """Kit-less RSL-RL training on Isaac Lab 3.1's building blocks (isaaclab_rl.entrypoints.backends.train_rsl_rl) with
    the stage runner, one run directory per run (rank 0's; StageRunner shares it with the other ranks), and the
    configuration files written once, by rank 0, into that directory (a continued run's own params/)."""
    from datetime import datetime

    import torch.distributed as dist
    from isaaclab.app import launch_simulation
    from isaaclab.utils.seed import configure_seed
    from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import configure_rsl_rl_env_cfg, wrap_rsl_rl_env
    from isaaclab_rl.entrypoints.common import (
        apply_env_overrides, apply_video_recording, close_env, create_isaaclab_env, dump_train_configs,
        pre_launch_video_config)

    rank = int(os.environ.get("RANK", "0")) if args_cli.distributed else 0
    if rank != 0:
        args_cli.video = None  # rank 0 records the run's videos
    env_cfg, agent_cfg = _task_configs(args_cli)
    pre_launch_video_config(env_cfg, args_cli)
    with launch_simulation(env_cfg, args_cli):
        # launch_simulation resolved args_cli.device: this rank's GPU when distributed.
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        _prepare_video(env_cfg, args_cli)
        if args_cli.max_iterations is not None:
            agent_cfg.max_iterations = args_cli.max_iterations
        agent_cfg.seed += rank
        env_cfg.seed = agent_cfg.seed
        log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        print(f"[INFO] Logging experiment in directory: {log_root}", flush=True)
        resume_path = _checkpoint(args_cli, agent_cfg, log_root, checkpoint) if resume else None
        run_name = args_cli.run_timestamp or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        if agent_cfg.run_name:
            run_name += f"_{agent_cfg.run_name}"
        log_dir = str(run_dir) if run_dir is not None else os.path.join(log_root, run_name)
        env_cfg.log_dir = log_dir
        apply_video_recording(env_cfg, log_dir, args_cli)
        configure_rsl_rl_env_cfg(env_cfg, agent_cfg)
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        try:
            env = wrap_rsl_rl_env(env, agent_cfg)
            runner = runner_type(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
            if args_cli.deterministic:
                configure_seed(env_cfg.seed, torch_deterministic=True)
            runner.add_git_repo_to_log(__file__)
            if resume_path is not None:
                print(f"[INFO] Loading model checkpoint from: {resume_path}", flush=True)
                runner.load(resume_path, map_location=agent_cfg.device)
            if rank == 0:
                dump_train_configs(log_dir, env_cfg, agent_cfg)
            runner.learn(num_learning_iterations=agent_cfg.max_iterations,
                         init_at_random_ep_len=agent_cfg.init_at_random_ep_len)
            if dist.is_initialized():
                dist.destroy_process_group()
        finally:
            close_env(env)


def _play(args_cli: argparse.Namespace, runner_type) -> None:
    """Kit-less read-only playback with the playback runner: the checkpoint's policy steps the environment (no
    export) until --video_length steps (with --video) or an interrupt."""
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab.utils.seed import configure_seed
    from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
    from isaaclab_rl.entrypoints.backends.play_rsl_rl import play_policy
    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import configure_rsl_rl_env_cfg, wrap_rsl_rl_env
    from isaaclab_rl.entrypoints.common import (
        apply_env_overrides, apply_video_recording, close_env, create_isaaclab_env, pre_launch_video_config)
    from isaaclab.utils.assets import retrieve_file_path

    env_cfg, agent_cfg = _task_configs(args_cli)
    pre_launch_video_config(env_cfg, args_cli)
    with launch_simulation(env_cfg, args_cli):
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        _prepare_video(env_cfg, args_cli)
        log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        explicit = Path(retrieve_file_path(args_cli.checkpoint)) if args_cli.checkpoint else None
        resume_path = _checkpoint(args_cli, agent_cfg, log_root, explicit)
        log_dir = os.path.dirname(resume_path)
        env_cfg.log_dir = log_dir
        apply_video_recording(env_cfg, log_dir, args_cli, subdir="play", checkpoint_path=resume_path)
        configure_rsl_rl_env_cfg(env_cfg, agent_cfg, inference=True)
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        try:
            env = wrap_rsl_rl_env(env, agent_cfg)
            print(f"[INFO] Loading model checkpoint from: {resume_path}", flush=True)
            runner = runner_type(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
            if args_cli.deterministic:
                configure_seed(env_cfg.seed, torch_deterministic=True)
            runner.load(resume_path, map_location=agent_cfg.device)
            policy = runner.get_inference_policy(device=env.unwrapped.device)
            export_dir = os.path.join(log_dir, "exported")
            runner.export_policy_to_jit(path=export_dir, filename="policy.pt")
            runner.export_policy_to_onnx(path=export_dir, filename="policy.onnx")
            with torch.inference_mode():
                play_policy(env, policy, args_cli, env_cfg)
        finally:
            close_env(env)


def _parse_amendments(groups: list[list[str]]) -> dict[str, str]:
    result = {}
    for group in groups:
        for item in group:
            name, separator, value = item.partition("=")
            if not separator or not name or not value or name in result:
                raise ValueError("--amend requires unique nonempty NAME=VALUE pairs")
            result[name] = value
    return result


def _own_whole_cores() -> None:
    """Linux core scheduling: while a thread of this process runs, the second hardware thread of its core runs no other process.
    A busy neighbour there halves the speed of the one thread that launches the GPU programs. Children inherit it; a kernel
    without it refuses and nothing changes."""
    import ctypes

    PR_SCHED_CORE, CREATE, THREAD_GROUP = 62, 1, 1
    ctypes.CDLL(None).prctl(PR_SCHED_CORE, CREATE, 0, THREAD_GROUP, 0)


def main() -> None:
    parser = _parser()
    args, passthrough = parser.parse_known_args()
    if args.cpu_threads is not None and args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive.")
    try:
        devices, worker = _parse_devices(args.device), _worker_rank()
        amendments = _parse_amendments(args.amend)
    except ValueError as error:
        parser.error(str(error))
    if amendments and (args.play or not args.resume):
        parser.error("--amend requires training with --resume.")
    if args.continue_run and (args.play or not args.resume):
        parser.error("--continue-run requires training with --resume.")
    if args.actuation_probe and not args.play:
        parser.error("--actuation-probe requires --play.")
    from manipulation.tasks.kestrel.registry import register_gym_tasks
    register_gym_tasks()  # Every launcher and torchrun worker registers explicitly before the upstream hand-over.
    try:
        target_set, selected_ids = _target_arguments(args, passthrough)
    except (FileNotFoundError, TypeError, ValueError) as error:
        parser.error(str(error))
    if args.list_targets:
        print(f"target_set: {target_set.path} digest={target_set.digest}")
        for target in target_set.select(selected_ids):
            print(f"target {target.target_id}: object={target.object_key} slot={target.slot}")
        return
    missing = _missing_basic_inputs(target_set, passthrough)
    if missing:
        from manipulation.tasks.kestrel.core.data_root import missing as missing_data

        parser.error(str(missing_data("\n  ".join([f"inputs of {target_set.path.name}", *missing]))))
    if args.check_data:
        print(f"All inputs of {target_set.path.name} are there.")
        return
    if any(value == "--external_callback" or value.startswith("--external_callback=") for value in passthrough):
        parser.error("The local training launcher owns --external_callback.")
    if args.play and (len(devices) > 1 or worker is not None or "--distributed" in passthrough):
        parser.error("--play supports one device; multi-GPU execution is for training.")
    if worker is not None and len(devices) > 1:
        parser.error("Pass the GPU list directly to train.py; torchrun workers must receive a single device.")
    if worker is None and len(devices) <= 1 and "--distributed" in passthrough:
        parser.error("Use --device cuda:0,cuda:1 to launch distributed training, or launch with torchrun.")
    if len(devices) > 1:
        if any(argument.lstrip("+").startswith("agent.device=") for argument in passthrough):
            parser.error("Multi-GPU training chooses agent.device per rank; remove the agent.device override.")
        try:
            _launch_distributed(devices, sys.argv[1:])
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return
    if worker is not None:
        if devices == ("cpu",):
            parser.error("Distributed training requires CUDA devices.")
        _, local_rank, _ = worker
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        tokens = [token.strip() for token in visible.split(",")] if visible else None
        if tokens is not None and local_rank >= len(tokens):
            parser.error(
                "The worker LOCAL_RANK exceeds its visible GPU count. Launch train.py "
                "with a GPU list so every worker sees all selected GPUs."
            )
        # Expose only this worker's GPU before anything initializes CUDA, so no library opens a context on another
        # rank's GPU; it becomes cuda:0 here (launch_simulation resolves a masked rank to cuda:0).
        os.environ["CUDA_VISIBLE_DEVICES"] = tokens[local_rank] if tokens is not None else str(local_rank)
        device = "cuda:0"
        passthrough.extend(["--device", device])
        if "--distributed" not in passthrough:
            passthrough.append("--distributed")
    elif devices:
        device = devices[0]
        passthrough.extend(["--device", device])
        try:
            _set_agent_device(passthrough, device)
        except ValueError as error:
            parser.error(str(error))

    if args.play:
        passthrough.extend(PLAY_OVERRIDES)
    _own_whole_cores()
    path_entries = tuple(entry for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep) if entry)
    if str(PROJECT_ROOT) not in path_entries:
        os.environ["PYTHONPATH"] = os.pathsep.join((str(PROJECT_ROOT), *path_entries))
    checkpoint = None
    if args.resume and args.checkpoint is not None and ("/" in args.checkpoint or Path(args.checkpoint).expanduser().is_file()):
        checkpoint = Path(args.checkpoint).expanduser().resolve(strict=True)
        if not checkpoint.is_file():
            parser.error(f"Checkpoint must be a file: {checkpoint}")
    run_dir = _continued_run_dir(passthrough, checkpoint) if args.continue_run else None
    if args.continue_run:
        print(f"[INFO] Continuing run directory {run_dir}." if run_dir is not None else
              "[INFO] Checkpoint is outside this experiment; starting a new run directory.", flush=True)
    upstream = ["--task", args.task, "--external_callback", "manipulation.tasks.register_tasks_for_isaaclab", *passthrough]
    if args.checkpoint is not None:
        upstream += ["--checkpoint", args.checkpoint]
    print(f"[INFO] {'Playing' if args.play else 'Training'} {args.task} with target IDs {','.join(map(str, selected_ids))}.")
    from scripts.kestrel.performance_support import cpu_thread_budget, profile_gym_startup

    args_cli = _upstream_args(upstream, play=args.play)
    args_cli.load_run = args.load_run
    runner_type = _task_runner(play=args.play, actuation_probe=args.actuation_probe, amendments=amendments or None,
                               log_dir_override=str(run_dir) if run_dir is not None else None)
    with cpu_thread_budget(args.cpu_threads), profile_gym_startup(args.startup_profile):
        if args.play:
            _play(args_cli, runner_type)
        else:
            _train(args_cli, runner_type, resume=args.resume, checkpoint=checkpoint, run_dir=run_dir)


if __name__ == "__main__":
    main()

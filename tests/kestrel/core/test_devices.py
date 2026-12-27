"""GPU selection and worker delegation without starting Isaac Sim."""

from __future__ import annotations

import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from train import train


@pytest.fixture(autouse=True)
def isolated_worker_environment(monkeypatch):
    # Workers narrow CUDA_VISIBLE_DEVICES in place; keep that inside each test.
    monkeypatch.setattr(os, "environ", os.environ.copy())
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, ()),
        ("cuda:0", ("cuda:0",)),
        ("cuda:6,cuda:2", ("cuda:6", "cuda:2")),
        ("cuda:0, cuda:1,cuda:2,cuda:3,cuda:4", tuple(f"cuda:{i}" for i in range(5))),
        ("cuda:00", ("cuda:0",)),
        ("cpu", ("cpu",)),
        ("cuda", ("cuda",)),
    ],
)
def test_device_parser_supports_arbitrary_gpu_count_and_order(value, expected):
    assert train._parse_devices(value) == expected


@pytest.mark.parametrize(
    "value",
    ["0", "0,1", "cuda:-1", "cuda:1.0", "cuda:", "", "cuda:0,", "cpu,cuda:0", "cuda,cuda:0", "cuda:1,cuda:01"],
)
def test_device_parser_rejects_invalid_and_duplicate_indices(value):
    with pytest.raises(ValueError):
        train._parse_devices(value)


@pytest.mark.parametrize("mask", ["7,4,2", "GPU-aaaa,GPU-bbbb,GPU-cccc", "MIG-aaaa,MIG-bbbb,MIG-cccc"])
def test_gpu_selection_maps_current_visible_indices_and_preserves_tokens(monkeypatch, mask):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    monkeypatch.setattr(train, "_cuda_device_count", lambda: 3)
    tokens = mask.split(",")
    assert train._selected_gpu_tokens(("cuda:2", "cuda:0")) == (tokens[2], tokens[0])


def test_gpu_selection_without_mask_uses_cuda_ordinals(monkeypatch):
    monkeypatch.setattr(train, "_cuda_device_count", lambda: 8)
    assert train._selected_gpu_tokens(("cuda:7", "cuda:2")) == ("7", "2")


def test_out_of_range_gpu_is_rejected_before_startup(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6,3")
    monkeypatch.setattr(train, "_cuda_device_count", lambda: 2)
    with pytest.raises(ValueError, match="only 2 CUDA GPU"):
        train._selected_gpu_tokens(("cuda:0", "cuda:2"))


AOT = 'Isaac-Kestrel-FR3-H22-v0'


def _main_command(monkeypatch, *arguments):
    """Run train.main up to the run itself (kit-less since 988fa85: train._train / train._play build it from Isaac Lab
    3.1's entrypoint pieces). Returns each run's upstream command line (the words train._upstream_args parses) and its
    local options (the stage runner's, the CPU budget, the startup profile and the run's own)."""
    from scripts.kestrel import performance_support

    commands = []
    local = {}

    def budget(threads):
        local["cpu_threads"] = threads
        return nullcontext()

    def profile(path):
        local["startup_profile"] = path
        return nullcontext()

    def run(args_cli, runner_type, **options):
        commands.append((args_cli.command, {**local, **options}))

    monkeypatch.setattr(performance_support, "cpu_thread_budget", budget)
    monkeypatch.setattr(performance_support, "profile_gym_startup", profile)
    monkeypatch.setattr(train, "_upstream_args", lambda upstream, *, play: SimpleNamespace(command=list(upstream)))
    monkeypatch.setattr(train, "_task_runner", lambda **options: local.update(options))
    monkeypatch.setattr(train, "_train", run)
    monkeypatch.setattr(train, "_play", run)
    monkeypatch.setattr(sys, "argv", ["train.py", "--target-set", "dex_cube", "--targets", "1,2", *arguments])
    train.main()
    return commands


def test_single_gpu_uses_same_simulation_and_policy_device(monkeypatch):
    commands = _main_command(monkeypatch, "--device", "cuda:3", "--num_envs", "8192")
    command, options = commands[0]
    assert command[command.index("--device") + 1] == "cuda:3"
    assert "agent.device=cuda:3" in command
    assert command[command.index("--num_envs") + 1] == "8192"
    assert "--distributed" not in command
    assert options == {"play": False, "actuation_probe": False, "amendments": None,
                       "log_dir_override": None, "cpu_threads": None, "startup_profile": None,
                       "resume": False, "checkpoint": None, "run_dir": None}


def test_performance_options_are_local_and_do_not_reach_hydra(monkeypatch, tmp_path):
    command, options = _main_command(monkeypatch, "--device", "cuda:0", "--cpu-threads", "6",
                                    "--startup-profile", str(tmp_path))[0]
    assert options["cpu_threads"] == 6
    assert options["startup_profile"] == tmp_path
    assert "--cpu-threads" not in command and "--startup-profile" not in command


@pytest.mark.parametrize("override", ["agent.device=cuda:1", "+agent.device=cuda:1", "++agent.device=cuda:1"])
def test_conflicting_policy_device_is_rejected(monkeypatch, override):
    with pytest.raises(SystemExit) as error:
        _main_command(monkeypatch, "--device", "cuda:3", override)
    assert error.value.code == 2


def test_multi_gpu_execs_torchrun_without_entering_simulator(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaaa,GPU-bbbb,GPU-cccc")
    monkeypatch.setattr(train, "_cuda_device_count", lambda: 3)
    executed = []
    monkeypatch.setattr(os, "execvpe", lambda executable, command, env: executed.append((executable, command, env)))
    commands = _main_command(
        monkeypatch, "--device=cuda:2,cuda:0", "--num_envs", "8192", "--targets", "1,2",
        "--checkpoint", "/tmp/model with spaces.pt", "--resume", "agent.save_interval=20",
    )
    assert commands == []
    executable, command, environment = executed[0]
    assert executable == sys.executable
    assert command[:4] == [sys.executable, "-m", "torch.distributed.run", "--standalone"]
    assert "--nproc-per-node=2" in command
    assert environment["CUDA_VISIBLE_DEVICES"] == "GPU-cccc,GPU-aaaa"
    assert command[command.index("--device") + 1] == "cuda:0"
    assert "--distributed" in command
    assert command[command.index("--num_envs") + 1] == "8192"
    assert command[command.index("--checkpoint") + 1] == "/tmp/model with spaces.pt"
    assert "agent.save_interval=20" in command


@pytest.mark.parametrize("count", [2, 3, 4, 5, 8])
def test_torchrun_worker_count_tracks_selection(monkeypatch, count):
    monkeypatch.setattr(train, "_cuda_device_count", lambda: count)
    executed = []
    monkeypatch.setattr(os, "execvpe", lambda executable, command, env: executed.append(command))
    _main_command(monkeypatch, "--device", ",".join(f"cuda:{i}" for i in range(count)))
    assert f"--nproc-per-node={count}" in executed[0]


def test_worker_routes_local_rank_and_does_not_spawn_again(monkeypatch):
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,3")
    monkeypatch.setattr(os, "execvpe", lambda *args: pytest.fail("Worker must not relaunch torchrun"))
    commands = _main_command(monkeypatch, "--device", "cuda:0", "--distributed", "--num_envs", "8192")
    command = commands[0][0]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"
    assert command[command.index("--device") + 1] == "cuda:0"
    assert command.count("--distributed") == 1
    assert command[command.index("--num_envs") + 1] == "8192"


def test_unmasked_worker_sees_only_its_cuda_ordinal(monkeypatch):
    monkeypatch.setenv("RANK", "5")
    monkeypatch.setenv("LOCAL_RANK", "2")
    monkeypatch.setenv("WORLD_SIZE", "8")
    command = _main_command(monkeypatch, "--device", "cuda:0", "--distributed")[0][0]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2"
    assert command[command.index("--device") + 1] == "cuda:0"


@pytest.mark.parametrize("seed_arguments", [("--seed", "-1"), ("--seed=-1",)])
def test_random_seed_is_selected_once_and_forwarded_to_workers(monkeypatch, seed_arguments):
    monkeypatch.setattr(train, "_cuda_device_count", lambda: 2)
    selected_seeds = []
    executed = []

    def choose_seed(limit):
        selected_seeds.append(limit)
        return 731

    monkeypatch.setattr(train.secrets, "randbelow", choose_seed)
    monkeypatch.setattr(os, "execvpe", lambda executable, command, env: executed.append(command))
    _main_command(monkeypatch, "--device", "cuda:0,cuda:1", *seed_arguments)
    command = executed[0]
    assert command[command.index("--seed") + 1] == "731"
    child_arguments = command[command.index(str(train.Path(train.__file__).resolve())) + 1:]
    for rank in range(2):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
        monkeypatch.setenv("RANK", str(rank))
        monkeypatch.setenv("LOCAL_RANK", str(rank))
        monkeypatch.setenv("WORLD_SIZE", "2")
        child_command = _main_command(monkeypatch, *child_arguments)[0][0]
        assert child_command[child_command.index("--seed") + 1] == "731"
    assert selected_seeds == [10001]
    assert len(executed) == 1


def test_externally_masked_worker_fails_when_local_rank_is_not_visible(monkeypatch):
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("LOCAL_RANK", "2")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-cccc")
    with pytest.raises(SystemExit) as error:
        _main_command(monkeypatch)
    assert error.value.code == 2


@pytest.mark.parametrize("arguments", [
    ("--play", "--device", "cuda:0,cuda:1"),
    # (--video with several GPUs is allowed since 988fa85: rank 0 records the run's videos.)
    ("--device", "cuda:0,cuda:1", "agent.device=cuda:0"),
    ("--distributed", "--device", "cuda:0"),
])
def test_invalid_distributed_modes_fail_before_launch(monkeypatch, arguments):
    monkeypatch.setattr(os, "execvpe", lambda *args: pytest.fail("Must reject before launch"))
    with pytest.raises(SystemExit) as error:
        _main_command(monkeypatch, *arguments)
    assert error.value.code == 2


def test_incomplete_worker_environment_fails_instead_of_recursing(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    with pytest.raises(SystemExit) as error:
        _main_command(monkeypatch, "--device", "cuda:0,cuda:1")
    assert error.value.code == 2


def test_exec_failure_is_reported_as_failure(monkeypatch):
    monkeypatch.setattr(train, "_cuda_device_count", lambda: 2)

    def fail_exec(*args):
        raise OSError("exec failure")

    monkeypatch.setattr(os, "execvpe", fail_exec)
    with pytest.raises(SystemExit) as error:
        _main_command(monkeypatch, "--device", "cuda:0,cuda:1")
    assert error.value.code != 0


def test_resume_stage_override_is_forwarded_to_local_runner_only(monkeypatch):
    commands = _main_command(monkeypatch, '--resume', '--amend', 'kl_threshold=0.016')
    command, options = commands[0]
    assert options['amendments'] == {'kl_threshold': '0.016'} and options['resume']
    # --resume is a launcher flag since 988fa85: train._train loads the checkpoint itself.
    assert '--resume' not in command and '--amend' not in command and 'kl_threshold=0.016' not in command


@pytest.mark.parametrize('groups', [[['bad']], [['=3']], [['course.level=']], [['course.level=3', 'course.level=4']]])
def test_amendment_parser_rejects_missing_or_duplicate_values(groups):
    with pytest.raises(ValueError):
        train._parse_amendments(groups)


def test_playback_uses_explicit_read_only_overrides_and_local_options(monkeypatch):
    command, options = _main_command(monkeypatch, '--play', '--actuation-probe')[0]
    assert options['play'] and options['actuation_probe']
    assert all(value in command for value in train.PLAY_OVERRIDES)
    assert '--actuation-probe' not in command


def test_the_actuation_probe_requires_playback(monkeypatch):
    with pytest.raises(SystemExit):
        _main_command(monkeypatch, '--actuation-probe')


def test_registry_runner_selection_and_playback_binding(monkeypatch):
    import importlib
    from functools import partial
    from types import SimpleNamespace
    from manipulation.tasks.kestrel.registry import RUNNER_ENTRY_POINT
    from manipulation.tasks.kestrel.core.rl.playback import PlaybackRunner

    module, name = RUNNER_ENTRY_POINT.split(':')
    runner = type(name, (), {'RESUME_AMENDMENTS': {}})
    original = importlib.import_module
    monkeypatch.setattr(importlib, 'import_module', lambda value: SimpleNamespace(**{name: runner})
                        if value == module else original(value))
    bound = train._task_runner()
    assert isinstance(bound, partial) and bound.func is runner
    played = train._task_runner(play=True)
    assert played.func is PlaybackRunner
    assert played.keywords == {'stage_runner': runner, 'actuation_probe': False}


def test_training_launcher_uses_exact_checkpoint_outside_experiment(monkeypatch, tmp_path):
    checkpoint = tmp_path / "source run" / "model_750.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"resolver test; no weights loaded")
    _, options = _main_command(monkeypatch, "--resume", "--checkpoint", str(checkpoint))[0]
    assert options["resume"] and options["checkpoint"] == checkpoint.resolve()
    # A new output experiment need not contain any source runs: the explicit file is the one loaded.
    agent = SimpleNamespace(load_run=".*", load_checkpoint="model_.*.pt")
    args_cli = SimpleNamespace(load_run=None, checkpoint=str(checkpoint))
    resolved = train._checkpoint(args_cli, agent, str(tmp_path / "new_experiment"), options["checkpoint"])
    assert resolved == str(checkpoint.resolve())


def test_training_launcher_rejects_missing_checkpoint_before_simulation(monkeypatch, tmp_path):
    with pytest.raises(FileNotFoundError):
        _main_command(monkeypatch, "--resume", "--checkpoint", str(tmp_path / "missing.pt"))

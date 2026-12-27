"""Resumed allocations keep one run directory and one TensorBoard curve."""

from __future__ import annotations

from train import train


def test_continued_run_dir_only_for_checkpoints_of_the_same_experiment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = tmp_path / "logs" / "rsl_rl" / "grasp_exp" / "2026-09-26_22-25-00_grasp_replay_1"
    run.mkdir(parents=True)
    checkpoint = run / "model_100.pt"
    checkpoint.touch()
    other = tmp_path / "logs" / "rsl_rl" / "contact_exp" / "run" / "model_71.pt"
    other.parent.mkdir(parents=True)
    other.touch()
    arguments = ["--resume", "--experiment_name", "grasp_exp"]
    assert train._continued_run_dir(arguments, checkpoint.resolve()) == run.resolve()
    assert train._continued_run_dir(arguments, other.resolve()) is None
    assert train._continued_run_dir(["--resume"], checkpoint.resolve()) is None
    assert train._continued_run_dir(arguments, None) is None


def test_continue_run_requires_resume(monkeypatch):
    monkeypatch.setattr(train, "_load_selection", lambda ids: (1,))
    monkeypatch.setattr(train, "_train", lambda *args, **options: None)
    monkeypatch.setattr(train.sys, "argv", ["train.py", "--task", "Isaac-Kestrel-FR3-H22-v0", "--continue-run"])
    try:
        train.main()
    except SystemExit as error:
        assert error.code == 2
    else:
        raise AssertionError("--continue-run without --resume must be rejected")


def test_resume_purges_tensorboard_steps_from_the_checkpoint(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from torch.utils.tensorboard import SummaryWriter
    from manipulation.tasks.kestrel.core.rl.task_logger import TaskLogger

    first = SummaryWriter(log_dir=str(tmp_path))
    for step in range(150):  # the job died at 149 after saving model_100
        first.add_scalar("x", 0.0, step)
    first.close()

    # StageRunner.learn of a continued run sets the logger's purge_step to the resumed iteration; the writer process
    # opens its TensorBoard writer with it (9180833c9 replaced StageRunner._purge_logs_from_resume_step).
    logger = TaskLogger.writer_process_logger({"log_dir": str(tmp_path), "purge_step": 100})
    for step in range(100, 120):
        logger.writer.add_scalar("x", 1.0, step)
    logger.writer.close()

    events = EventAccumulator(str(tmp_path))
    events.Reload()
    scalars = events.Scalars("x")
    assert [event.step for event in scalars] == list(range(120))
    assert all(event.value == (step >= 100) for step, event in enumerate(scalars))

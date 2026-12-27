"""Explicit registration of the Kestrel task."""
import sys


def register_tasks() -> list[str]:
    from .kestrel.registry import register_gym_tasks
    return list(register_gym_tasks())


def register_tasks_for_isaaclab() -> list[str]:
    register_tasks()
    return sys.argv[1:]


__all__ = ["register_tasks", "register_tasks_for_isaaclab"]

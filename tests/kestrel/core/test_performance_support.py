"""Allocation-aware CPU limits without a GPU."""
import os

import pytest

from scripts.kestrel.performance_support import cpu_budget


def test_budget_uses_local_allocation_and_local_workers(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 128)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(48)))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("WORLD_SIZE", "16")
    assert cpu_budget() == 12
    assert cpu_budget(6) == 6
    with pytest.raises(ValueError, match="positive"):
        cpu_budget(0)


def test_budget_has_single_thread_floor(monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {7})
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    assert cpu_budget() == 1


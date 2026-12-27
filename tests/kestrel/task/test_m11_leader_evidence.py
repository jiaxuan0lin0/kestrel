"""M11's evidence on the integrated line (merge of the 60 Hz baseline into main, 2026-11-17): K's per-target log reads
every lane (all of them PPO training lanes since 2026-12-18) but a solver-faulted one. (Its airborne-hold level cases
went with the levels on 11-22.)"""
from __future__ import annotations

from types import SimpleNamespace

import torch


def test_the_kept_endpoint_log_reads_every_lane_but_a_faulted_one():
    from manipulation.tasks.kestrel.core.mdp.reference_contact import ReferenceContactGuidance

    class _Term(ReferenceContactGuidance):
        num_envs, device, kept_scope = 4, torch.device("cpu"), True

    calls = []
    term = _Term.__new__(_Term)
    term.tracker = SimpleNamespace(sync_latest=lambda: None)
    term.credit = SimpleNamespace(settle=lambda step, value, dones: torch.zeros(4))
    term.endpoint_credit = SimpleNamespace(last_step=None, settle=lambda step, endpoint, dones, failed: torch.zeros(4))
    term.diagnostics = SimpleNamespace(episode_credit=torch.zeros(4))
    every = torch.ones(4, dtype=torch.bool)
    term._potentials = lambda ids: (torch.zeros(4), torch.zeros(4), every, None)
    term._log_step = lambda live, ended, details: calls.append((live.clone(), ended.clone()))
    import manipulation.tasks.kestrel.core.mdp.reference_contact as module
    original = module.failure_terminations
    module.failure_terminations = lambda env: torch.zeros(4, dtype=torch.bool)
    try:
        # Env 3's step ended in a solver fault (core/newton/solver_health.py): no outcome, no episode metric.
        fault = torch.tensor([False, False, False, True])
        env = SimpleNamespace(num_envs=4, device="cpu", common_step_counter=1, step_dt=1 / 60,
                              termination_manager=SimpleNamespace(dones=every.clone(), active_terms=["solver_fault"],
                                                                  get_term=lambda name: fault))
        term(env)
    finally:
        module.failure_terminations = original
    (live, ended), = calls
    assert ended.tolist() == [True, True, True, False] and live[:3].all() and not live[3]

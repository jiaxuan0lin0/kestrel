"""Shared test fixtures."""
import pytest


class _NeutralHandNodes:
    """The finger-node term of a tracker built from the fakes (no way tables, no simulated links): every node at its
    place (W_k = theta_k = 0), H = 0 and the reference hand above the table (D = 0), approaching straight down (the
    approach angle 0).
    tests/kestrel/task/test_hand_nodes.py tests the term, test_reference_depth.py the depth."""

    def __call__(self, tracker):
        for name in ("target_node_way_m", "target_node_angle_rad", "target_node_way_max_m", "target_node_angle_max_rad",
                     "target_chain_value_m", "target_node_excess_max_m", "target_approach_angle_rad",
                     "target_reference_height_m"):
            if hasattr(tracker, name):                   # a tracker rebuilt from a recorded tick may predate a buffer
                getattr(tracker, name).zero_()

    def reset(self, env_ids, count):
        """No rope field: no noise to draw."""

    def exposure_tables(self):
        """No target table: every seated exposure NaN (the finger families pay nothing in a fake environment)."""
        import torch

        empty = torch.zeros(0, 3)
        none = torch.zeros(0, dtype=torch.int32)
        return torch.zeros(0, dtype=torch.int64), empty, torch.zeros(0, 4), empty, none, empty, none, none, 1

    def gate_errors(self, goal, poses, objects, origins, table_height):
        import torch

        zero = torch.zeros(len(goal), device=goal.device)
        # The reference hand 1 m above the table top: the effective depth D* = 0 (reachable).
        return zero, zero.clone(), torch.ones_like(zero)


@pytest.fixture(autouse=True)
def neutral_hand_nodes(monkeypatch):
    """exp/way-potential-20261122: a Kestrel task state of a test takes _NeutralHandNodes unless the test installs
    its own term (tracker.hand_nodes). exp/fr3-nodes-20261123: the recipe configures the
    cluster's way tables by default, so the fakes' configuration no longer tells - a fake environment never loads the
    real 1.5 GB tables."""
    try:
        from manipulation.tasks.kestrel.task.state.task_state import KestrelTaskState
    except ImportError:
        return
    real, real_term = KestrelTaskState.hand_node_way, KestrelTaskState._node_term

    def hand_node_way(self):
        if getattr(self, "hand_nodes", None) is None:
            return _NeutralHandNodes()
        return real(self)

    def _node_term(self):
        if getattr(self, "hand_nodes", None) is None:
            return _NeutralHandNodes()
        return real_term(self)

    monkeypatch.setattr(KestrelTaskState, "hand_node_way", hand_node_way)
    monkeypatch.setattr(KestrelTaskState, "_node_term", _node_term)


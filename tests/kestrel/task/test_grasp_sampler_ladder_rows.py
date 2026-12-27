"""The grasp-keyed ladder sampler on layout T: the stage's reset term hands the sampler the arm's K rows (28; A0 .. A10,
B0 .. B9, the final hold B10 at 22, the lift rows and 12 at K), its per-grasp reach is (G, K) and an ended episode's
h - the prefix count of its confirmed rows - raises rows 1 .. h of its grasp, whichever rest mode (row) of the grasp
it ran. CPU."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from manipulation.tasks.kestrel.core.targets.target_sampling import LadderTargetSampler
from manipulation.tasks.kestrel.task.course.ladder import ladder_layout
from manipulation.tasks.kestrel.task.mdp.reset import KestrelReset
from manipulation.tasks.kestrel.task.state.task_state import (
    KestrelTaskStateCfg,
    course_tolerance_bounds,
)

# One object: grasp 7 in two rest modes (slots 0 and 1), grasp 9 in one (slot 2).
TARGETS, GRASPS = (70, 71, 90), (7, 7, 9)


def _sampler(labels):
    return LadderTargetSampler(TARGETS, torch.zeros(len(TARGETS), dtype=torch.long), 1, "cpu",
                               near_share=0.5, row_labels=labels,
                               grasp_of_target=GRASPS)


@pytest.mark.parametrize("name,rows,final_hold", [("T", 28, 22)])
def test_the_grasp_sampler_takes_the_arms_rows_and_an_endings_h_raises_its_grasps_prefix(name, rows, final_hold):
    cfg = KestrelTaskStateCfg()
    cfg.ladder_layout = name
    labels = KestrelReset._ladder_row_labels(None, SimpleNamespace(
        cfg=SimpleNamespace(actions=SimpleNamespace(task_state=cfg))))
    layout = ladder_layout(name, course_tolerance_bounds(cfg))
    assert labels == layout.labels() and len(labels) == layout.K == rows
    assert layout.contact_rows == (1, layout.b0_row) and layout.rows[layout.b0_row - 1].kind == "contact_hold"
    assert (layout.final_hold_row, layout.lift_row, layout.strict_row) == (final_hold, final_hold + 1, rows)
    assert [layout.rows[k - 1].kind for k in (final_hold, final_hold + 1, rows - 1, rows)] == [
        "final_hold", "lift", "lift", "strict"]
    sampler = _sampler(labels)
    assert sampler.rows == rows and tuple(sampler.row_reach.shape) == (2, rows)
    for h in (0, 1, layout.b0_row, final_hold, rows - 2, rows - 1, rows):
        sampler = _sampler(labels)
        # One native hover ending of grasp 7 in its second rest mode (slot 1): (step, rank, env, slot, h, near).
        sampler.apply(torch.tensor([[0, 0, 0, 1, h, 0]], dtype=torch.long))
        expected = (torch.arange(1, rows + 1) <= h).to(torch.float64)
        assert torch.equal(sampler.row_reach[0], expected), h
        assert not sampler.row_reach[1].any() and sampler.outcomes.tolist() == [1, 0]
        assert float(sampler.final_reach[0]) == float(h == rows)
        # Both rest modes of grasp 7 share its probability; grasp 9's row keeps its own.
        assert torch.equal(sampler.probability[0], sampler.probability[1])

"""The contact direction against the reference grasp (core/sensing/reference_direction.py: the scores of the contact
walk's direction sums, B3's direction-aware recall reads them). The walk's reduction itself is tested on Newton's
contact rows in test_contact_sensing.py."""

import torch

from manipulation.tasks.kestrel.core.sensing import reference_direction as rd


def test_scores_are_the_load_weighted_means_of_the_reduction():
    sums = torch.tensor([[1.0, -0.5, 0.0, 0.0, 0.0]])
    loads = torch.tensor([[2.0, 0.5, 0.0, 0.0, 0.0]])
    torch.testing.assert_close(rd.direction_scores(sums, loads), torch.tensor([[0.5, -1.0, 0.0, 0.0, 0.0]]))

"""The side test of the side-realized witnesses (core/sensing/reference_direction.py's numpy reference; the contact
walk applies it to Newton's contact rows, tested against this reference in test_contact_sensing.py)."""

import math

import numpy as np
import pytest

from manipulation.tasks.kestrel.core.sensing import reference_direction as rd

OFFSET, CONE = rd.REFERENCE_SIDE_OFFSET_M, rd.REFERENCE_SIDE_CONE_RAD


def test_the_four_side_cases_and_the_tolerances():
    p, u = np.zeros(3), np.array([0.0, 0.0, 1.0])     # contact point and push; the object normal there is nu = -u
    nu = -u

    def wrong(rows_points, rows_normals, point=p):
        return bool(rd.reference_side_np([point], [nu], rows_points, rows_normals)[0])

    # Behind the face (sigma -10 mm) but facing the row's normal: matched (a shifted contact is tolerated).
    assert not wrong([p - 0.01 * u], [-u])
    # Facing away (180 deg) but not behind (sigma +10 mm): matched.
    assert not wrong([p - 0.01 * u], [u])
    # Both: the wrong side.
    assert wrong([p + 0.01 * u], [u])
    # The tolerances: 4 mm behind is not behind; a row normal 44 deg from nu is inside the cone, 46 deg outside it
    # (both rows 10 mm in front of the contact along their normal: the contact 10 mm behind their face).
    assert not wrong([p + 0.004 * u], [u])
    tilt = lambda degrees: np.array([math.sin(math.radians(degrees)), 0.0, -math.cos(math.radians(degrees))])
    assert not wrong([p + 0.01 * tilt(44.0)], [tilt(44.0)])
    assert wrong([p + 0.01 * tilt(46.0)], [tilt(46.0)])
    # The offset is the nearest row's; the cone is over every row of the finger: a far row facing right keeps it matched.
    assert not wrong([p + 0.006 * u, p + np.array([0.05, 0.0, 0.0])], [u, -u])
    assert wrong([p + 0.006 * u, p + np.array([0.05, 0.0, 0.0])], [u, u])
    # No rows: nothing is on the wrong side (and nothing matched either - the walk's rule).
    assert not rd.reference_side_np([p], [nu], np.zeros((0, 3)), np.zeros((0, 3))).any()
    assert OFFSET == 0.005 and CONE == pytest.approx(math.radians(45.0))

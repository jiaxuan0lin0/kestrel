"""Names of objects at a size: the published names stay, close sizes stay apart."""

import numpy as np

from manipulation.object_names import object_key


def test_names():
    for scale, text in ((0.11, "0.11"), (1.0, "1.00"), (0.2, "0.20"), (0.055, "0.055"), (0.17 * 1.075, "0.18275")):
        assert object_key("cup", scale) == object_key("cup", float(np.float32(scale))) == f"cup_s{text}"
    sizes = [base * factor for base in (0.05, 0.06, 0.08, 0.11, 0.14, 0.17, 0.2) for factor in (1.0, 1.075, 1.15, 1.225, 1.3)]
    assert len({object_key("cup", s) for s in sizes}) == len(sizes)

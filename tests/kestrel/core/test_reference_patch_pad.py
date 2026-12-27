"""The hand-patch loader keeps every fingertip region on its DP's pad faces (core/mdp/reference_contact.ReferencePatches:
the producer's pad mask, reference_patches.py), on a Newton-port TargetSet's patch table (v5 arrays). A DP's accepted
range holds its rigid shell first, then its pad."""
import numpy as np
import pytest

from manipulation.tasks.kestrel.core.mdp import reference_contact as rc
from manipulation.tasks.kestrel.core.sensing.palmar_contacts import ANNOTATION_PATH
from manipulation.tasks.kestrel.core.targets.reference_contacts import read_reference_table
from manipulation.tasks.kestrel.core.targets.target_set import resolve


def test_a_fingertip_region_on_the_dp_shell_is_refused():
    path = resolve("newton_pilot100x10_restmodes")
    distance = rc.ReferenceDistance(ANNOTATION_PATH)
    table_payload, table_digest = read_reference_table(path)
    table = rc.ReferenceTable(table_payload, distance.body_names)
    metadata, members, _ = rc.read_reference_patches(path)
    rc.ReferencePatches(metadata, members, table, distance.body_names, distance.ranges, table_digest=table_digest,
                        pad_faces=distance.pad_faces)
    ranges = distance.ranges.tolist()
    names = metadata["body_names"]
    shell = {key: np.array(value) for key, value in members.items()}
    finger = next(k for k, b in enumerate(shell["finger_body"].tolist()) if names[b].endswith("_DP"))
    start, count = ranges[distance.body_names.index(names[int(shell["finger_body"][finger])])]
    patch = shell["patch_local"][shell["patch_first"][finger]:shell["patch_first"][finger + 1]]
    assert all(distance.pad_faces[start + int(k)] for k in patch)
    assert not distance.pad_faces[start]                                    # the shell's first accepted face
    patch[0] = 0                                                            # (a view: the region's first id)
    with pytest.raises(ValueError, match="leaves its pad"):
        rc.ReferencePatches(metadata, shell, table, distance.body_names, distance.ranges, table_digest=table_digest,
                            pad_faces=distance.pad_faces)

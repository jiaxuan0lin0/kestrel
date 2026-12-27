"""The pad geometry in the DP frame (Newton port): every annotated body is an articulation body of the Newton asset, a
DP body's accepted triangles are its rigid shell's followed by its pad's, and a reference row's body is its own link."""

from __future__ import annotations

import numpy as np

from manipulation.tasks.kestrel.core.mdp.reference_contact import (
    ANNOTATION_PATH,
    FINGERS,
    ReferenceTable,
    accepted_surfaces,
    geometry_arrays,
)
from manipulation.tasks.kestrel.core.sensing.palmar_contacts import load_annotation_geometry


def test_dp_bodies_carry_their_pads():
    names, triangles, normals, palmar, pad, ranges = accepted_surfaces(ANNOTATION_PATH)
    assert len(set(names)) == len(names) == 20
    assert not any("elastomer" in name for name in names)
    geometry = load_annotation_geometry()
    for finger in FINGERS:
        dp = f"right_{finger}_DP"
        start, count = ranges[names.index(dp)]
        flags = pad[start:start + count]
        # The rigid shell first, then the pad (the patch table's triangle ids rely on it).
        shell = int((~flags).sum())
        assert shell > 0 and flags[:shell].sum() == 0 and flags[shell:].all()
        binding = next(b for b in geometry.bodies if b.body_name == dp and b.surface == "pad")
        mesh_start, mesh_count = geometry.mesh_ranges[binding.mesh]
        accepted = np.isin(geometry.labels[mesh_start:mesh_start + mesh_count], (0, 2))
        np.testing.assert_allclose(triangles[start + shell:start + count],
                                   geometry.triangles[mesh_start:mesh_start + mesh_count][accepted], atol=1e-7)
    assert not pad[np.concatenate([np.arange(s, s + c) for n, (s, c) in zip(names, ranges) if not n.endswith("_DP")])].any()
    unit = np.linalg.norm(normals, axis=1)
    np.testing.assert_allclose(unit, 1.0, atol=1e-6)
    assert geometry_arrays(ANNOTATION_PATH)[1].shape == triangles.shape


def test_reference_rows_are_on_their_links():
    names = geometry_arrays(ANNOTATION_PATH)[0]
    contacts = [
        {"link": "right_index_DP", "finger": 1, "point_object": [0.0, 0.0, 0.0], "normal_object": [0.0, 0.0, 1.0],
         "validated": True},
        {"link": "right_thumb_PP", "finger": 0, "point_object": [0.0, 0.0, 0.0], "normal_object": [0.0, 0.0, 1.0],
         "validated": True},
        {"link": "right_hand_C_MC", "finger": -1, "point_object": [0.0, 0.0, 0.0], "normal_object": [0.0, 0.0, 1.0],
         "validated": True},
    ]
    table = ReferenceTable({"schema": "reference_contact_guidance_v1", "geometry_sha256": "", "validation": {},
                            "target_set": "", "targets": [{"target_id": 7, "contacts": contacts}]}, names)
    assert table.bodies.shape == (1, 3)
    assert table.bodies[0, 0] == names.index("right_index_DP")
    assert table.bodies[0, 2] == -1 and not bool(table.valid[0, 2])


def test_pad_bindings_are_the_newton_pad_hulls():
    """Schema 3: each pad binding's geometry is its DP's pad collider in the Newton asset (the physics' geometry)."""
    from pathlib import Path

    from pxr import Usd, UsdGeom

    root = Path(__file__).resolve().parents[3]
    stage = Usd.Stage.Open(str(root / "assets" / "robots" / "h22_hifi_newton" / "right_h22_wave_high_res_MITmode.usda"))
    hulls = {prim.GetParent().GetName(): prim for prim in stage.Traverse()
             if prim.IsA(UsdGeom.Mesh) and "_elastomer_elastomer_" in prim.GetName()}
    payload = __import__("json").loads(Path(ANNOTATION_PATH).read_text())
    assert payload["schema_version"] == 3
    for binding in (b for b in payload["bodies"] if b["surface"] == "pad"):
        prim = hulls[binding["body_name"]]
        mesh, record = UsdGeom.Mesh(prim), payload["meshes"][binding["mesh"]]
        np.testing.assert_array_equal(UsdGeom.Xformable(prim).GetLocalTransformation(), np.eye(4))
        np.testing.assert_allclose(record["vertices_local"], np.asarray(mesh.GetPointsAttr().Get(), np.float64), atol=1e-12)
        usd_faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        assert sorted(map(sorted, record["faces"])) == sorted(map(sorted, usd_faces.tolist()))

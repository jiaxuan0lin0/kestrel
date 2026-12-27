"""Compose the Newton asset of the FR3 with the H22 high-fidelity hand on the V3 AxialNut bracket.

Input: the PhysX line's composed asset (``assets/robots/fr3_h22/fr3_h22_arm_v3_axialnut.usda``, written by its
``build_fr3_h22_asset.py``: the FR3 with the SRDF collision filters, joint limits / force limits, the bracket body
with its colliders and mass, and the bracket-to-hand fixed joint) and the Newton hand asset
(``assets/robots/h22_hifi_newton``, from ``build_h22_hifi_newton_asset.py``).

Changes against the PhysX composition:

- The FR3 comes from its UsdPhysics payload (``franka3/payloads/Physics/physics.usda``) instead of the PhysX one.
- The joint attributes the PhysX schema carried are written as Newton's (``physxJoint:armature`` ->
  ``newton:armature``, ``physxJoint:jointFriction`` -> ``newton:friction``, ``physxJoint:maxJointVelocity`` ->
  ``newton:velocityLimit``). The task's actuator configuration sets the arm's values again; the asset stays
  self-consistent.
- The URDF-derived floating hand and every override of it are replaced by the hand asset, referenced as the child
  ``h22_hand``, placed at the pose the PhysX asset gave ``right_hand_C_MC`` (all joints at zero). The hand's own
  articulation root and its weld to the world (the MJCF root body has no joint) are removed; the bracket's fixed joint attaches its ``right_hand_C_MC`` with the same mount frames.
- The two joints of a coupled pair get equal MIT gains (``HAND_PAIR_GAINS``): the hand's SDK 5.2 refuses unequal ones.

It also writes the collider hulls of the composed asset (``--hulls``, :func:`write_collision_hulls`).

Usage::

    python scripts/kestrel/build_fr3_h22_hifi_newton_asset.py
"""

from __future__ import annotations

import argparse
import pathlib

from pxr import Sdf, Usd, UsdPhysics

ROOT = "/fr3_h22"
HAND = f"{ROOT}/h22_hand"
HAND_ROOT_BODY = f"{HAND}/Geometry/right_hand_C_MC"
# Kp [N m/rad], Kd [N m s/rad] of both joints (FE, AA) of each coupled pair: the lower of the official MIT USD's two.
HAND_PAIR_GAINS = {
    "right_thumb_CMC": (13.375, 0.355),
    "right_thumb_MCP": (23.49, 0.38),
    **{f"right_{finger}_MCP": (4.017, 0.157) for finger in ("index", "middle", "ring", "pinky")},
}
PHYSX_TO_NEWTON = {
    "physxJoint:armature": "newton:armature",
    "physxJoint:jointFriction": "newton:friction",
    "physxJoint:maxJointVelocity": "newton:velocityLimit",
}


def _is_hand_override(name: str) -> bool:
    return name.startswith("right_") or name == "base_root"


def build(arm_usd: pathlib.Path, hand_usd: pathlib.Path, out: pathlib.Path) -> None:
    src = Sdf.Layer.FindOrOpen(str(arm_usd))
    out.unlink(missing_ok=True)
    layer = Sdf.Layer.CreateNew(str(out))
    layer.TransferContent(src)
    rel = lambda p: pathlib.Path(p).resolve().relative_to(out.parent.resolve(), walk_up=True).as_posix()  # noqa: E731
    root = layer.GetPrimAtPath(ROOT)

    # FR3 from its UsdPhysics payload; the floating hand reference is dropped.
    franka = arm_usd.parent / "../franka3/payloads"
    root.referenceList.ClearEditsAndMakeExplicit()
    root.referenceList.explicitItems = [
        Sdf.Reference(rel(franka / "Physics/physics.usda"), "/fr3"),
        Sdf.Reference(rel(franka / "base.usda"), "/fr3"),
    ]

    # The hand's pose in the PhysX asset, then every override of the URDF hand goes.
    old_hand = root.nameChildren["right_hand_C_MC"]
    translate = old_hand.attributes["xformOp:translate"].default
    orient = old_hand.attributes["xformOp:orient"].default
    for name in [c.name for c in root.nameChildren if _is_hand_override(c.name)]:
        del root.nameChildren[name]
    # The joints scope keeps only the mount joint (the floating base joints were the URDF hand's); it was an override of
    # the hand asset's scope and is now defined here.
    joints = root.nameChildren["joints"]
    for name in [c.name for c in joints.nameChildren if c.name != "h22_mount_joint"]:
        del joints.nameChildren[name]
    joints.specifier = Sdf.SpecifierDef
    joints.typeName = "Scope"

    # PhysX joint attributes -> Newton's.
    renamed = 0

    def convert(spec: Sdf.PrimSpec) -> None:
        nonlocal renamed
        for old, new in PHYSX_TO_NEWTON.items():
            attr = spec.attributes.get(old)
            if attr is None:
                continue
            value = attr.default
            spec.RemoveProperty(attr)
            Sdf.AttributeSpec(spec, new, Sdf.ValueTypeNames.Float, Sdf.VariabilityVarying).default = value
            renamed += 1
        for child in spec.nameChildren:
            convert(child)

    convert(root)
    leftover = [p for p in _all_property_names(root) if p.startswith("physx")]
    if leftover:
        raise ValueError(f"PhysX attributes left: {sorted(set(leftover))}")

    # The hand asset as a child, at the PhysX asset's hand pose; its articulation root removed.
    hand = Sdf.PrimSpec(root, "h22_hand", Sdf.SpecifierDef, "Xform")
    hand.referenceList.Prepend(Sdf.Reference(rel(hand_usd)))
    Sdf.AttributeSpec(hand, "xformOp:translate", Sdf.ValueTypeNames.Double3).default = translate
    Sdf.AttributeSpec(hand, "xformOp:orient", Sdf.ValueTypeNames.Quatd).default = orient
    Sdf.AttributeSpec(hand, "xformOpOrder", Sdf.ValueTypeNames.TokenArray, Sdf.VariabilityUniform).default = [
        "xformOp:translate", "xformOp:orient"]
    geometry = Sdf.PrimSpec(hand, "Geometry", Sdf.SpecifierOver)
    hand_root = Sdf.PrimSpec(geometry, "right_hand_C_MC", Sdf.SpecifierOver)
    schemas = Sdf.TokenListOp()
    schemas.deletedItems = ["PhysicsArticulationRootAPI", "NewtonArticulationRootAPI"]
    hand_root.SetInfo("apiSchemas", schemas)
    for path in _world_welds(hand_usd):
        spec = geometry
        first, *rest = path.pathString.split("/")
        if first != "Geometry":
            raise ValueError(f"world weld outside the Geometry scope: {path}")
        for name in rest:
            spec = spec.nameChildren.get(name) or Sdf.PrimSpec(spec, name, Sdf.SpecifierOver)
        spec.active = False

    stage = Usd.Stage.Open(str(hand_usd))
    actuators = {prim.GetName(): prim.GetPath() for prim in stage.Traverse()
                 if prim.GetTypeName() == "NewtonActuator"}
    for pair, gains in HAND_PAIR_GAINS.items():
        for axis in ("FE", "AA"):
            _, *rest = actuators[f"{pair}_{axis}_actuator"].pathString.strip("/").split("/")
            spec = hand
            for name in rest:
                spec = spec.nameChildren.get(name) or Sdf.PrimSpec(spec, name, Sdf.SpecifierOver)
            for attribute, value in zip(("newton:kp", "newton:kd"), gains):
                Sdf.AttributeSpec(spec, attribute, Sdf.ValueTypeNames.Float).default = value

    # The bracket's fixed joint now holds the hand asset's root body (mount frames unchanged).
    mount = layer.GetPrimAtPath(f"{ROOT}/joints/h22_mount_joint")
    mount.relationships["physics:body1"].targetPathList.explicitItems = [Sdf.Path(HAND_ROOT_BODY)]

    layer.documentation = (
        f"FR3 + H22 high-fidelity hand (Newton asset), composed from {arm_usd.name} and "
        f"{hand_usd.parent.name}/{hand_usd.name} by scripts/kestrel/build_fr3_h22_hifi_newton_asset.py; "
        "do not edit by hand."
    )
    layer.Save()
    print(f"wrote {out}: {renamed} PhysX joint attributes renamed, hand at {tuple(translate)} {orient}")


def _world_welds(hand_usd: pathlib.Path) -> list[Sdf.Path]:
    """Joints of the hand asset whose body0 is not a rigid body (the weld of the root body to the world), as paths
    relative to the asset's default prim."""
    stage = Usd.Stage.Open(str(hand_usd))
    root = stage.GetDefaultPrim().GetPath()
    welds = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        targets = UsdPhysics.Joint(prim).GetBody0Rel().GetTargets()
        body0 = stage.GetPrimAtPath(targets[0]) if targets else None
        if body0 is None or not body0.HasAPI(UsdPhysics.RigidBodyAPI):
            welds.append(prim.GetPath().MakeRelativePath(root))
    if len(welds) != 1:
        raise ValueError(f"{hand_usd}: expected one world weld, found {welds}")
    return welds


def _all_property_names(spec: Sdf.PrimSpec) -> list[str]:
    names = [p.name for p in spec.properties]
    for child in spec.nameChildren:
        names += _all_property_names(child)
    return names


def _shape_points(builder, s: int):
    """Collider points of shape ``s`` in its body frame: mesh vertices, or the corners / a surface sampling of a
    primitive."""
    import numpy as np
    import warp as wp

    import newton

    kind = builder.shape_type[s]
    scale = np.asarray(builder.shape_scale[s], dtype=np.float64)
    if kind in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH):
        local = np.asarray(builder.shape_source[s].vertices, dtype=np.float64) * scale
    elif kind == newton.GeoType.BOX:
        local = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64) * scale
    elif kind in (newton.GeoType.SPHERE, newton.GeoType.CAPSULE, newton.GeoType.CYLINDER):
        # Newton primitives: scale = (radius, half height, -), axis z; 64 x 9 surface samples.
        radius, half = scale[0], (0.0 if kind == newton.GeoType.SPHERE else scale[1])
        phi = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
        ring = np.stack([np.cos(phi), np.sin(phi), np.zeros_like(phi)], axis=1)
        if kind == newton.GeoType.CYLINDER:
            local = np.concatenate([ring * radius + [0.0, 0.0, z] for z in (-half, half)])
        else:
            theta = np.linspace(-np.pi / 2, np.pi / 2, 9)
            caps = [np.concatenate([ring * radius * np.cos(t) + [0.0, 0.0, radius * np.sin(t) + np.sign(t) * half]])
                    for t in theta]
            local = np.concatenate(caps)
    else:
        raise ValueError(f"{builder.shape_label[s]}: unsupported collider type {kind}.")
    tf = builder.shape_transform[s]
    rot = np.array(wp.quat_to_matrix(wp.transform_get_rotation(tf)), dtype=np.float64).reshape(3, 3)
    return local @ rot.T + np.array(wp.transform_get_translation(tf), dtype=np.float64)


def write_collision_hulls(asset: pathlib.Path, out: pathlib.Path) -> None:
    """The collider hulls the reset IK's self-collision check and the arm start table use, from the Newton model of
    ``asset`` (what the solver collides), in the format of the PhysX line's ``build_fr3_h22_asset.py``: one convex
    hull per FR3 link and of the palm (link / palm frame), every hand body's hull and each of its colliders' hulls
    (blocks), and the hand's joint tree (body0 -> body1 local frames; revolute joints turn about local z: frames whose
    axis is another are rotated onto it on both sides, which leaves the kinematics unchanged)."""
    import numpy as np
    import warp as wp
    from scipy.spatial import ConvexHull

    import newton
    from newton.solvers import SolverMuJoCo

    builder = newton.ModelBuilder()
    SolverMuJoCo.register_custom_attributes(builder)
    builder.add_usd(str(asset), floating=False, load_visual_shapes=False)
    short = [label.split("/")[-1] for label in builder.body_label]
    collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
    points = {}
    for s in range(len(builder.shape_type)):
        if builder.shape_body[s] >= 0 and builder.shape_flags[s] & collide:
            points.setdefault(builder.shape_body[s], []).append(_shape_points(builder, s))
    index = {name: b for b, name in enumerate(short)}
    arrays = {}
    for name in [f"fr3_link{i}" for i in range(8)] + [HAND_ROOT_BODY.split("/")[-1]]:
        if index.get(name) not in points:
            raise ValueError(f"{name} has no collider.")
        union = np.concatenate(points[index[name]])
        arrays[f"{name}_vertices_m"] = union[ConvexHull(union).vertices]
    hand = [b for b, name in enumerate(short) if name.startswith("right_")]
    for b in hand:
        if b in points:
            union = np.concatenate(points[b])
            arrays[f"hand_body_{short[b]}_vertices_m"] = union[ConvexHull(union).vertices]
            blocks = [block[ConvexHull(block).vertices] for block in points[b]]
            arrays[f"hand_block_{short[b]}_vertices_m"] = np.concatenate(blocks)
            arrays[f"hand_block_{short[b]}_counts"] = np.array([len(block) for block in blocks], dtype=np.int64)
    hand_set = set(hand)
    joints = []
    for j in range(len(builder.joint_type)):
        parent, child = builder.joint_parent[j], builder.joint_child[j]
        if parent not in hand_set or child not in hand_set or not builder.joint_enabled[j]:
            continue
        kind = builder.joint_type[j]
        if kind not in (newton.JointType.REVOLUTE, newton.JointType.FIXED):
            raise ValueError(f"{builder.joint_label[j]}: joint type {kind} is neither revolute nor fixed.")
        x_p, x_c = builder.joint_X_p[j], builder.joint_X_c[j]
        if kind == newton.JointType.REVOLUTE:
            axis = np.asarray(builder.joint_axis[builder.joint_qd_start[j]], dtype=np.float64)
            axis /= np.linalg.norm(axis)
            onto = wp.quat_between_vectors(wp.vec3(0.0, 0.0, 1.0), wp.vec3(*axis))
            x_p = wp.transform(wp.transform_get_translation(x_p), wp.transform_get_rotation(x_p) * onto)
            x_c = wp.transform(wp.transform_get_translation(x_c), wp.transform_get_rotation(x_c) * onto)
        wxyz = lambda q: [q[3], q[0], q[1], q[2]]  # noqa: E731
        joints.append((builder.joint_label[j].split("/")[-1], short[parent], short[child],
                       kind == newton.JointType.REVOLUTE,
                       list(wp.transform_get_translation(x_p)), wxyz(wp.transform_get_rotation(x_p)),
                       list(wp.transform_get_translation(x_c)), wxyz(wp.transform_get_rotation(x_c))))
    arrays["hand_joint_names"] = np.array([j[0] for j in joints])
    arrays["hand_joint_parent"] = np.array([j[1] for j in joints])
    arrays["hand_joint_child"] = np.array([j[2] for j in joints])
    arrays["hand_joint_revolute"] = np.array([j[3] for j in joints])
    arrays["hand_joint_pos0_m"] = np.array([j[4] for j in joints], dtype=np.float64)
    arrays["hand_joint_rot0_wxyz"] = np.array([j[5] for j in joints], dtype=np.float64)
    arrays["hand_joint_pos1_m"] = np.array([j[6] for j in joints], dtype=np.float64)
    arrays["hand_joint_rot1_wxyz"] = np.array([j[7] for j in joints], dtype=np.float64)
    np.savez(out, **arrays)
    print(f"[INFO] Wrote {out} ({', '.join(f'{k}: {len(v)}' for k, v in arrays.items())})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--arm-usd", type=pathlib.Path, default=pathlib.Path("assets/robots/fr3_h22/fr3_h22_arm_v3_axialnut.usda"))
    parser.add_argument("--hand-usd", type=pathlib.Path,
                        default=pathlib.Path("assets/robots/h22_hifi_newton/right_h22_wave_high_res_MITmode.usda"))
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("assets/robots/fr3_h22/fr3_h22_hifi_newton.usda"))
    parser.add_argument("--hulls", type=pathlib.Path,
                        default=pathlib.Path("assets/robots/fr3_h22/fr3_h22_hifi_newton_collision_hulls.npz"),
                        help="Collider hulls of the composed asset (reset IK self-collision check, arm start table).")
    args = parser.parse_args()
    build(args.arm_usd, args.hand_usd, args.out)
    write_collision_hulls(args.out, args.hulls)


if __name__ == "__main__":
    main()

"""Compose the FR3 + hand mount (fr3_h22_geometry.HAND_MOUNT) + H22 (MIT mode) articulation as one USD layer.

    [FR3_ADAPTER=<adapter>] <python with a standalone pxr (usd-core)> scripts/kestrel/build_fr3_h22_asset.py

The output defaults to the mount's own asset (fr3_h22_geometry.HAND_MOUNT.usd; FR3_ADAPTER selects the S2 mount's
adapter, default the no-tie-ears one: assets/robots/fr3_h22/fr3_h22_arm.usda).

(Isaac Lab's environment imports pxr only inside Kit; any usd-core interpreter works, e.g. ws/env_mujoco4.)

The output layer references, onto one root prim, the FR3 physics + geometry layers (directly, so the FR3 asset's own
"Physics" variant set does not collide with the H22 asset's) and the project's floating H22 layer
(assets/robots/h22_floating/h22_floating_rubber.usda: the official MIT-mode hand with the project's colliders and rubber
materials; every hand body keeps its name and stays a direct child of the root, so "{ENV_REGEX_NS}/Robot/<body>"
sensor paths are unchanged). It then

- deactivates the Franka gripper (fr3_hand, fingers, TCP) and the hand's six virtual base bodies / joints;
- turns the hand's articulation root joint into the FR3's fixed root joint (one fixed-base articulation);
- adds the rigid bracket body (the mount's colliders - plate boxes and collar prism, or the adapter's convex pieces -
  and its mass properties) on link8 and the fixed bracket -> palm mount
  (manipulation/robots/fr3_h22_geometry.py);
- moves every hand body to its pose on the arm at q = 0, so the USD body transforms agree with the joint chain;
- zeroes the FR3 USD's per-degree drive gains (60000 / 6000; the actuator configuration, robots/fr3_h22_cfg.py, sets
  the implicit joint drive's K / D at runtime) and sets the armature, effort and velocity limits of fr3_h22_geometry;
- filters only the FR3 link pairs Franka's SRDF disables (adjacent and never colliding,
  fr3_h22_geometry.FR3_SRDF_DISABLED_LINK_PAIRS) and the bracket against link7 (bolted onto its flange face); every
  other link pair, the hand and the bracket collide with the arm links (and with the table and the object);
- writes the collider hulls of this composition (assets/robots/fr3_h22/fr3_h22_collision_hulls.npz, not in git):
  the convex-hull vertices of each FR3 link's collider (PhysX's convexHull approximation) in the link's frame and of
  the palm's in the palm (C_MC) frame; and the hand's kinematic tree (every hand body's collider hull in its frame,
  every hand joint's frames) for the arm start table's partly opened hand.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[2]
HULLS = ROOT / "assets" / "robots" / "fr3_h22" / "fr3_h22_collision_hulls.npz"
PALM_BODY = "right_hand_C_MC"
FR3_PHYSX = ROOT / "assets" / "robots" / "franka3" / "payloads" / "Physics" / "physx.usda"
FR3_BASE = ROOT / "assets" / "robots" / "franka3" / "payloads" / "base.usda"
H22 = ROOT / "assets" / "robots" / "h22_floating" / "h22_floating_rubber.usda"
ROBOT_PRIM = "/fr3_h22"
FR3_GRIPPER_PRIMS = ("fr3_hand", "fr3_leftfinger", "fr3_rightfinger", "fr3_hand_tcp", "fr3_link8/fr3_hand_joint")
H22_VIRTUAL_BODIES = ("base_root", "right_root_1", "right_root_2", "right_root_3", "right_root_4", "right_root_5")
H22_VIRTUAL_JOINTS = ("right_x_joint", "right_y_joint", "right_z_joint", "right_roll_joint", "right_pitch_joint",
                         "right_yaw_joint")
BRACKET_COLOR = (0.72, 0.73, 0.76)
COLLAR_COLOR = (0.15, 0.15, 0.16)


def _geometry():
    spec = importlib.util.spec_from_file_location("fr3_h22_geometry",
                                                  ROOT / "manipulation" / "robots" / "fr3_h22_geometry.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _matrix(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rotation, translation
    return out


def _gf_quatf(wxyz) -> Gf.Quatf:
    return Gf.Quatf(float(wxyz[0]), Gf.Vec3f(*(float(v) for v in wxyz[1:])))


def _local_matrix(prim: Usd.Prim) -> np.ndarray:
    return np.array(UsdGeom.Xformable(prim).GetLocalTransformation(), dtype=np.float64).T


def build(output: Path) -> None:
    geometry = _geometry()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()
    # A layer at its final path, so the relative references resolve while the overrides are authored.
    stage = Usd.Stage.CreateNew(str(output))
    layer = stage.GetRootLayer()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = stage.DefinePrim(ROBOT_PRIM, "Xform")
    stage.SetDefaultPrim(root)
    relative = lambda path: "../" + path.relative_to(ROOT / "assets" / "robots").as_posix()  # noqa: E731
    references = root.GetReferences()
    # Strongest first: the FR3 physics layer (it sublayers physics.usda) over the FR3 geometry, then the hand.
    references.AddReference(relative(FR3_PHYSX), "/fr3")
    references.AddReference(relative(FR3_BASE), "/fr3")
    references.AddReference(relative(H22), "/right_h22_wave")

    for name in FR3_GRIPPER_PRIMS + H22_VIRTUAL_BODIES:
        stage.GetPrimAtPath(f"{ROBOT_PRIM}/{name}").SetActive(False)
    for name in H22_VIRTUAL_JOINTS:
        stage.GetPrimAtPath(f"{ROBOT_PRIM}/joints/{name}").SetActive(False)

    # One fixed-base articulation rooted at the FR3 (the articulation root API stays on the root prim).
    root_joint = stage.GetPrimAtPath(f"{ROBOT_PRIM}/root_joint")
    root_joint.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    UsdPhysics.Joint(root_joint).GetBody1Rel().SetTargets([Sdf.Path(f"{ROBOT_PRIM}/fr3_link0")])

    # No drive gains in the USD: the actuator configuration (robots/fr3_h22_cfg.py) writes the implicit drive's K / D.
    for index, joint_name in enumerate(geometry.FR3_JOINT_NAMES):
        joint = stage.GetPrimAtPath(f"{ROBOT_PRIM}/fr3_link{index}/{joint_name}")
        drive = UsdPhysics.DriveAPI(joint, "angular")
        drive.GetStiffnessAttr().Set(0.0)
        drive.GetDampingAttr().Set(0.0)
        drive.GetMaxForceAttr().Set(geometry.FR3_EFFORT_LIMITS_NM[index])
        joint.CreateAttribute("physxJoint:armature", Sdf.ValueTypeNames.Float).Set(geometry.FR3_ARMATURE_KG_M2[index])
        joint.CreateAttribute("physxJoint:jointFriction", Sdf.ValueTypeNames.Float).Set(geometry.FR3_FRICTION_NM[index])
        joint.CreateAttribute("physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float).Set(
            math.degrees(geometry.FR3_VELOCITY_LIMITS_RAD_S[index]))

    # Only the link pairs Franka's SRDF disables are filtered (the adjacent ones PhysX filters anyway).
    links = [f"{ROBOT_PRIM}/fr3_link{index}" for index in range(8)]
    for index, path in enumerate(links[:-1]):
        others = [b for a, b in geometry.FR3_SRDF_DISABLED_LINK_PAIRS if a == index]
        api = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(path))
        api.CreateFilteredPairsRel().SetTargets([Sdf.Path(links[other]) for other in others])

    # The bracket body, in the link8 frame at q = 0.
    link8 = stage.GetPrimAtPath(f"{ROBOT_PRIM}/fr3_link8")
    link8_matrix = _local_matrix(link8)
    bracket_path = f"{ROBOT_PRIM}/{geometry.BRACKET_BODY_NAME}"
    bracket = UsdGeom.Xform.Define(stage, bracket_path)
    bracket.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*link8_matrix[:3, 3]))
    bracket.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Quatd(*geometry.matrix_to_quat_wxyz(link8_matrix[:3, :3])))
    bracket_prim = bracket.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(bracket_prim)
    mass_api = UsdPhysics.MassAPI.Apply(bracket_prim)
    mass, com, moments, axes = geometry.bracket_mass_properties()
    mass_api.CreateMassAttr(float(mass))
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*(float(v) for v in com)))
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*(float(v) for v in moments)))
    mass_api.CreatePrincipalAxesAttr(_gf_quatf(geometry.matrix_to_quat_wxyz(axes)))
    UsdPhysics.FilteredPairsAPI.Apply(bracket_prim).CreateFilteredPairsRel().SetTargets(
        [Sdf.Path(links[index]) for index in geometry.BRACKET_FILTERED_LINKS])
    stage.DefinePrim(f"{bracket_path}/collisions", "Xform")
    for name, center, rotation, size, _ in geometry.bracket_boxes_link8():
        cube = UsdGeom.Cube.Define(stage, f"{bracket_path}/collisions/{name}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*center))
        cube.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*geometry.matrix_to_quat_wxyz(rotation)))
        cube.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*size))
        cube.CreateDisplayColorAttr([Gf.Vec3f(*BRACKET_COLOR)])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    for name, vertices, triangles in geometry.adapter_pieces():
        # The adapter's convex pieces (<= 64 vertices each: PhysX's convex hull keeps them all).
        mesh = UsdGeom.Mesh.Define(stage, f"{bracket_path}/collisions/{name}")
        mesh.CreatePointsAttr([Gf.Vec3f(*(float(v) for v in vertex)) for vertex in vertices])
        mesh.CreateFaceVertexCountsAttr([3] * len(triangles))
        mesh.CreateFaceVertexIndicesAttr([int(index) for triangle in triangles for index in triangle])
        mesh.CreateDisplayColorAttr([Gf.Vec3f(*(COLLAR_COLOR if name == "vendor_collar" else BRACKET_COLOR))])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr().Set("convexHull")

    flange_joint = UsdPhysics.FixedJoint.Define(stage, f"{bracket_path}/h22_bracket_joint")
    flange_joint.CreateBody0Rel().SetTargets([link8.GetPath()])
    flange_joint.CreateBody1Rel().SetTargets([Sdf.Path(bracket_path)])
    for attr in (flange_joint.CreateLocalPos0Attr(), flange_joint.CreateLocalPos1Attr()):
        attr.Set(Gf.Vec3f(0.0, 0.0, 0.0))
    for attr in (flange_joint.CreateLocalRot0Attr(), flange_joint.CreateLocalRot1Attr()):
        attr.Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))

    mount_rotation, mount_translation = geometry.mount_transform()
    mount_joint = UsdPhysics.FixedJoint.Define(stage, f"{ROBOT_PRIM}/joints/h22_mount_joint")
    mount_joint.CreateBody0Rel().SetTargets([Sdf.Path(bracket_path)])
    mount_joint.CreateBody1Rel().SetTargets([Sdf.Path(f"{ROBOT_PRIM}/right_hand_C_MC")])
    mount_joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*(float(v) for v in mount_translation)))
    mount_joint.CreateLocalRot0Attr().Set(_gf_quatf(geometry.matrix_to_quat_wxyz(mount_rotation)))
    mount_joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    mount_joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))

    # Every hand body moves with the palm: the floating asset authors them relative to the palm at the identity.
    palm_rest = link8_matrix @ _matrix(mount_rotation, mount_translation)
    for prim in root.GetChildren():
        if not prim.GetName().startswith("right_") or not prim.HasAPI(UsdPhysics.RigidBodyAPI) or not prim.IsActive():
            continue
        moved = palm_rest @ _local_matrix(prim)
        prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*moved[:3, 3]))
        prim.GetAttribute("xformOp:orient").Set(Gf.Quatd(*geometry.matrix_to_quat_wxyz(moved[:3, :3])))

    layer.documentation = (f"FR3 + H22 MIT mode, hand mount {geometry.HAND_MOUNT.name}, generated by "
                           "scripts/kestrel/build_fr3_h22_asset.py; do not edit by hand.")
    layer.Save()
    print(f"[INFO] Wrote {output}")


def write_collision_hulls(asset: Path, output: Path) -> None:
    """The convex-hull vertices of every FR3 link's collider in the link frame and of the palm's in the palm frame."""
    from scipy.spatial import ConvexHull

    stage = Usd.Stage.Open(str(asset))
    cache = UsdGeom.XformCache()
    arrays = {}
    for name in [f"fr3_link{index}" for index in range(8)] + [PALM_BODY]:
        body = stage.GetPrimAtPath(f"{ROBOT_PRIM}/{name}")
        to_body = np.linalg.inv(np.array(cache.GetLocalToWorldTransform(body), dtype=np.float64).T)
        points = []
        for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
                if prim.GetAttribute("physics:approximation").Get() != "convexHull":
                    raise ValueError(f"{prim.GetPath()} is not a convex-hull collider.")
                mesh = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
                transform = to_body @ np.array(cache.GetLocalToWorldTransform(prim), dtype=np.float64).T
                points.append(mesh @ transform[:3, :3].T + transform[:3, 3])
        if len(points) != 1:
            raise ValueError(f"{name} has {len(points)} mesh colliders; the hull file expects one.")
        hull = points[0][ConvexHull(points[0]).vertices]
        arrays[f"{name}_vertices_m"] = hull
    # The hand's kinematic tree for the arm start table's partly opened hand: every hand body's collider hull in its own
    # frame, and every hand joint (body0 -> body1, local frames, revolute about local z or fixed).
    hand_bodies = [body for body in stage.GetPrimAtPath(ROBOT_PRIM).GetChildren()
                   if body.GetName().startswith("right_") and body.IsActive() and body.HasAPI(UsdPhysics.RigidBodyAPI)]
    for body in hand_bodies:
        to_body = np.linalg.inv(np.array(cache.GetLocalToWorldTransform(body), dtype=np.float64).T)
        points = []
        for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
                mesh = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
                transform = to_body @ np.array(cache.GetLocalToWorldTransform(prim), dtype=np.float64).T
                points.append(mesh @ transform[:3, :3].T + transform[:3, 3])
        if points:
            union = np.concatenate(points)
            arrays[f"hand_body_{body.GetName()}_vertices_m"] = union[ConvexHull(union).vertices]
    names = {body.GetPath() for body in hand_bodies}
    joints = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(ROBOT_PRIM)):
        if not (prim.IsA(UsdPhysics.Joint) and prim.IsActive()):
            continue
        joint = UsdPhysics.Joint(prim)
        body0, body1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if not (body0 and body1 and body0[0] in names and body1[0] in names):
            continue
        revolute = prim.IsA(UsdPhysics.RevoluteJoint)
        if revolute and UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get() != "Z":
            raise ValueError(f"{prim.GetPath()} turns about another axis than z.")
        rot0, rot1 = joint.GetLocalRot0Attr().Get(), joint.GetLocalRot1Attr().Get()
        joints.append((prim.GetName(), body0[0].name, body1[0].name, revolute,
                       list(joint.GetLocalPos0Attr().Get()), [rot0.GetReal(), *rot0.GetImaginary()],
                       list(joint.GetLocalPos1Attr().Get()), [rot1.GetReal(), *rot1.GetImaginary()]))
    arrays["hand_joint_names"] = np.array([j[0] for j in joints])
    arrays["hand_joint_parent"] = np.array([j[1] for j in joints])
    arrays["hand_joint_child"] = np.array([j[2] for j in joints])
    arrays["hand_joint_revolute"] = np.array([j[3] for j in joints])
    arrays["hand_joint_pos0_m"] = np.array([j[4] for j in joints], dtype=np.float64)
    arrays["hand_joint_rot0_wxyz"] = np.array([j[5] for j in joints], dtype=np.float64)
    arrays["hand_joint_pos1_m"] = np.array([j[6] for j in joints], dtype=np.float64)
    arrays["hand_joint_rot1_wxyz"] = np.array([j[7] for j in joints], dtype=np.float64)
    np.savez(output, **arrays)
    print(f"[INFO] Wrote {output} ({', '.join(f'{k}: {len(v)}' for k, v in arrays.items())})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / _geometry().HAND_MOUNT.usd)
    parser.add_argument("--hulls", type=Path, default=HULLS)
    args = parser.parse_args()
    build(args.output)
    write_collision_hulls(args.output, args.hulls)


if __name__ == "__main__":
    main()

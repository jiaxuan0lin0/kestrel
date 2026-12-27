"""Build the Newton asset of the right H22 high-fidelity hand from the official MJCF.

The official MJCF (sharpa-urdf-usd-xml ``wave_01/h22_wave_high_fidelity/right_h22_wave_high_fidelity/
right_h22_wave_MITmode.xml``) carries the 56 convex colliders (the five elastomer pads included), the per-geom
friction, the body tree, the inertials and the passive joint dynamics (armature, frictionloss, damping).
mujoco-usd-converter writes it as UsdPhysics + ``mjc:*`` + ``newton:*``, which Newton's ``add_usd`` reads directly.

Two edits follow the conversion, both authored in the asset's root layer:

- The MJCF's MuJoCo position servos (``kp`` with ``dampratio 0.9``) are deactivated. The hand law is the MIT PD with
  the official MIT asset's fixed Kp / Kd and a torque feed-forward, computed explicitly as on the real hand; a servo
  inside MuJoCo would add a second stiffness toward a zero control.
- Every hand joint gets a Newton actuator (``NewtonActuator`` prim, ``NewtonPDControlAPI`` + ``NewtonMaxEffortClampingAPI``)
  with the official MIT USD's Kp / Kd converted to N m/rad and N m s/rad and its force limit, and the joint gets
  ``newton:velocityLimit`` from its velocity limit (deg/s). Newton's ``add_usd`` builds the explicit PD actuators from
  these prims, and Isaac Lab's ``IdealPDActuatorCfg(stiffness=None, damping=None)`` keeps their gains, so the asset
  alone defines the gains, as the PhysX asset did. No UsdPhysics drive is authored: an implicit drive next to the
  explicit actuator would apply the PD twice in a plain Newton import.

The physics scene is not written (the simulation defines it). The contact attributes stay as the converter writes
them from the official MJCF (per-material friction, torsional 5 mm and rolling 0.1 mm friction, the pads' solref
0.06 / 0.9 and the contact stiffness the converter derives from it, contact gap 0); the contact model of the scene
(the D3 / D4 decisions) sets the values the simulation uses.

Usage::

    python scripts/kestrel/build_h22_hifi_newton_asset.py \
        --source <sharpa-urdf-usd-xml checkout> --out assets/robots/h22_hifi_newton
"""

from __future__ import annotations

import argparse
import math
import pathlib
import shutil
import subprocess

from pxr import Sdf, Usd, UsdPhysics

HIFI_DIR = pathlib.Path("wave_01/h22_wave_high_fidelity/right_h22_wave_high_fidelity")
MJCF_NAME = "right_h22_wave_MITmode.xml"
MIT_USD_NAME = "right_h22_wave_MITmode.usda"
NUM_HAND_JOINTS = 22


def official_mit_drives(mit_usd: pathlib.Path) -> dict[str, dict[str, float]]:
    """Per-joint Kp / Kd [per degree], force limit [N m] and velocity limit [deg/s] of the official MIT USD."""
    stage = Usd.Stage.Open(str(mit_usd))
    drives = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        drive = UsdPhysics.DriveAPI(prim, "angular")
        stiffness = drive.GetStiffnessAttr().Get()
        if stiffness is None:
            continue
        velocity = prim.GetAttribute("physxJoint:maxJointVelocity").Get()
        drives[prim.GetName()] = {
            "stiffness": float(stiffness),
            "damping": float(drive.GetDampingAttr().Get()),
            "max_force": float(drive.GetMaxForceAttr().Get()),
            "velocity_limit": float(velocity),
        }
    if len(drives) != NUM_HAND_JOINTS:
        raise ValueError(f"{mit_usd}: expected {NUM_HAND_JOINTS} driven joints, found {len(drives)}")
    return drives


def source_revision(source: pathlib.Path) -> str:
    result = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip()[:12] if result.returncode == 0 else "unknown"


def build(source: pathlib.Path, out: pathlib.Path) -> pathlib.Path:
    from mujoco_usd_converter import Converter

    mjcf = source / HIFI_DIR / MJCF_NAME
    drives = official_mit_drives(source / HIFI_DIR / MIT_USD_NAME)
    revision = source_revision(source)
    if out.exists():
        shutil.rmtree(out)
    comment = f"converted from sharpa-urdf-usd-xml@{revision} {HIFI_DIR / MJCF_NAME}"
    asset = Converter(scene=False, comment=comment).convert(str(mjcf), str(out))
    stage = Usd.Stage.Open(asset.path)
    stage.SetEditTarget(stage.GetRootLayer())

    servos, joints = [], []
    for prim in stage.Traverse():
        if prim.GetTypeName() == "MjcActuator":
            servos.append(prim)
        elif prim.IsA(UsdPhysics.RevoluteJoint):
            joints.append(prim)
    for prim in servos:
        prim.SetActive(False)
    found = {prim.GetName() for prim in joints}
    if found != set(drives):
        raise ValueError(f"joint names differ: MJCF only {sorted(found - set(drives))}, USD only {sorted(set(drives) - found)}")
    root = stage.GetDefaultPrim()
    per_degree = 180.0 / math.pi
    for prim in joints:
        values = drives[prim.GetName()]
        prim.CreateAttribute("newton:velocityLimit", Sdf.ValueTypeNames.Float).Set(values["velocity_limit"])
        actuator = stage.DefinePrim(root.GetPath().AppendChild(f"{prim.GetName()}_actuator"), "NewtonActuator")
        actuator.CreateRelationship("newton:targets").SetTargets([prim.GetPath()])
        actuator.AddAppliedSchema("NewtonPDControlAPI")
        actuator.AddAppliedSchema("NewtonMaxEffortClampingAPI")
        actuator.CreateAttribute("newton:kp", Sdf.ValueTypeNames.Float).Set(values["stiffness"] * per_degree)
        actuator.CreateAttribute("newton:kd", Sdf.ValueTypeNames.Float).Set(values["damping"] * per_degree)
        actuator.CreateAttribute("newton:maxEffort", Sdf.ValueTypeNames.Float).Set(values["max_force"])

    stage.GetRootLayer().customLayerData = {
        **stage.GetRootLayer().customLayerData,
        "h22_source": f"sharpa-urdf-usd-xml@{revision}",
        "h22_gains": f"MIT PD from {MIT_USD_NAME} (fixed Kp / Kd) as Newton actuators; "
                        f"{len(servos)} MJCF position servos deactivated",
    }
    stage.GetRootLayer().Save()
    print(f"asset {asset.path}: {len(joints)} Newton PD actuators authored, {len(servos)} servos deactivated")
    for name in sorted(drives):
        v = drives[name]
        print(f"  {name:22s} Kp {v['stiffness'] * 180.0 / math.pi:8.4f} N m/rad  Kd {v['damping'] * 180.0 / math.pi:7.4f} "
              f"N m s/rad  effort {v['max_force']:6.3f} N m  vmax {math.radians(v['velocity_limit']):6.2f} rad/s")
    return pathlib.Path(asset.path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", type=pathlib.Path, required=True, help="Checkout of sharpa-urdf-usd-xml.")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("assets/robots/h22_hifi_newton"))
    args = parser.parse_args()
    build(args.source, args.out)


if __name__ == "__main__":
    main()

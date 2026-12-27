"""Bind the settled-bank builder's explicit sampling parameters to this tree's configured physics and source."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[2]
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))


def main():
    from manipulation.tasks.kestrel.core.constants import PHYSICS_FREQUENCY_HZ
    from manipulation.tasks.kestrel.core.env_cfg import SimulationCfg
    from manipulation.tasks.kestrel.core.mdp.settled_poses import SETTLED_POSE_BANK_MIN_POSES
    from manipulation.tasks.kestrel.core.targets.derive_backend import bind_controls
    from manipulation.tasks.kestrel.core.targets.derive_settled import validate_sampling_controls
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", type=Path, required=True,
                        help="Explicit settled-builder sampling/acceptance parameters.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = SimulationCfg(dt=1. / PHYSICS_FREQUENCY_HZ)
    controls = json.loads(args.parameters.read_text())
    if any(key in controls for key in ("seed", "physics_dt_s", "consumer_minimum_poses", "builder", "runtime_contract_sha256")):
        raise ValueError("Sampling parameters cannot override captured runtime/source fields")
    controls.update(seed=args.seed, physics_dt_s=float(cfg.dt), consumer_minimum_poses=SETTLED_POSE_BANK_MIN_POSES)
    validate_sampling_controls(controls)
    result = bind_controls("derived_input/settled_pose_bank", controls, source_root=SOURCE, overlay_root=SOURCE)
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite a controls capture")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    provenance = {"source": "SimulationCfg / PHYSICS_FREQUENCY_HZ / settled reader of this tree",
                  "sampling_and_acceptance": "explicit parameters file"}
    args.output.with_suffix(args.output.suffix + ".source.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "source": provenance}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""The posture rule on the arm the reset actually writes (information for the user, 12-01): per kind, the accepted near
pairs whose written arm (the physics filter's pinned reset, pass 1) is another IK solution than the generator's, and
those that fail the posture rule evaluated on that written arm.

Of the rule's clauses (posture.py) r1 (reach_phi), r2 (wrist beyond the object, approach, phi) and r4 (flange_y . r_hat)
are functions of the palm pose alone (link8 and the flange are rigid to the palm), and r5 (the joint-7 point, on the
flange axis 0.107 m behind link8) too: any IK branch of one palm pose has the same values. Only r3 - links 4-7 and the
bracket at most 10 mm below the table top's plane - depends on the branch (links 4-6). So a pair fails on the written
arm iff it fails r3 there (it passed r1-r5 on the generator's arm: the fold kept it).
    python scripts/kestrel/task/regen/posture_reset_arm.py <pair file> <all_hold.npz> \
        [<final table npz | whole-pair reject list npz>]
(with the final table: only the accepted pairs it still stores - after every fold; with a whole-pair reject list -
the 11-26 force rule's - the accepted pairs it does not name.) The 12-01 script
logs/analysis/fr3_s2mount_20261201/posture_reset_arm.py, unchanged but for the arguments."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parallel  # noqa: E402,F401  (first: the repository on sys.path, TorchScript off)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from derive_arm_starts import PLANE_TOLERANCE_M, ArmGeometry  # noqa: E402

PAIRS, HOLD = sys.argv[1:3]
FINAL = sys.argv[3] if len(sys.argv) > 3 else None

dev = torch.device("cuda:0")
h = dict(np.load(HOLD))
p = dict(np.load(PAIRS))
rows = h["row"]
accepted = h["reject"] < 0
# The accepted pairs the final table still stores (a later fold may have cleared a pair's every cell).
kept = accepted.copy()
if FINAL is not None and "metadata" not in np.load(FINAL).files:
    # a whole-pair reject list (regen.sh's call: the 11-26 force rule's), not a table
    z = np.load(FINAL)
    key = lambda t, o, l: (t.astype(np.int64) * 4096 + o) * 16 + l  # noqa: E731
    kept &= ~np.isin(key(p["target_id"][rows], p["orientation"][rows], p["level"][rows]),
                     key(z["target_id"], z["orientation"], z["level"]))
elif FINAL is not None:
    from manipulation.tasks.kestrel.core.mdp import arm_starts

    table = arm_starts.read_entries(FINAL, np.unique(p["target_id"][rows[accepted]]).tolist())[1]
    present = {t: np.unpackbits(e["near_mask"], axis=-1).any(-1) for t, e in table.items()}
    for i in np.flatnonzero(accepted):
        t, o, l = int(p["target_id"][rows[i]]), int(p["orientation"][rows[i]]), int(p["level"][rows[i]])
        kept[i] = bool(present[t][o, l])
written = h["start_arm_q"][0]
generator = p["arm_q"][rows]
other = np.abs(written - generator).max(-1) > 1e-3
arm = ArmGeometry(dev)
q = torch.tensor(written[kept], dtype=torch.float32, device=dev)
low = torch.full((len(q),), float("inf"), device=dev)
for a in range(0, len(q), 1 << 17):
    rot, pos = arm.frames(q[a:a + (1 << 17)])
    lowest = torch.full((len(rot),), float("inf"), device=dev)
    # links 4..7 (frames index 3..6) and the bracket (link8, index 7), the base frame (the table top at z = 0, dh = 0)
    for frame, shape in [(i - 1, arm.below_shapes[i - 1]) for i in (4, 5, 6, 7)] + [(7, arm.below_shapes[7])]:
        z = torch.einsum("nj,vj->nv", rot[:, frame, 2, :], shape).amin(-1) + pos[:, frame, 2]
        lowest = torch.minimum(lowest, z)
    low[a:a + len(rot)] = lowest
r3 = (low < -PLANE_TOLERANCE_M).cpu().numpy()
kind = p["kind"][rows][kept]
out = {}
for k, name in ((0, "self_stable"), (1, "hand_supported")):
    m = kind == k
    out[name] = {"accepted_kept": int(m.sum()), "written_arm_other_branch": int((other[kept] & (kind == k)).sum()),
                 "fail_posture_on_the_written_arm": int((r3 & m).sum()),
                 "of_those_other_branch": int((r3 & m & other[kept]).sum())}
print(json.dumps(out, indent=1))

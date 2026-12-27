"""No tracked text file names a directory of one machine or person: another machine only sets KESTREL_DATA."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# An absolute path into somebody's home or a folder of a shared data disk, not the end of a relative one such as
# kestrel/data/target_sets/. This file is searched too.
PRIVATE = r"(?<![\w./~{}$<>*-])/(home|data)/[\w.-]+/"
ALLOWED = {
    "AGENTS.md",  # The working rules of this project's own machines.
    # Its sha256 is in every checkpoint's contract (hand_nodes.nodes_sha256): editing the source note refuses a resume.
    "assets/robots/h22_wave/hand_nodes/hand_nodes_usd.json",
}


def test_tracked_text_has_no_private_paths():
    found = subprocess.run(["git", "grep", "-lIP", PRIVATE], cwd=ROOT, text=True, capture_output=True)
    assert found.returncode in (0, 1), found.stderr
    assert set(found.stdout.splitlines()) <= ALLOWED

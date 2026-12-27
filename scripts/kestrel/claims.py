"""Pieces of work shared by several processes, also on several machines with one shared folder: whoever creates a
piece's claim file first does it. No locks (network file systems do not all have them). A claim carries the name of the
start it belongs to (KESTREL_START: train/prepare.sh sets it), so what a killed start had claimed is free again for the
next.
"""

from __future__ import annotations

import os
import socket
from pathlib import Path

START = os.environ.get("KESTREL_START") or f"{socket.gethostname()}-{os.getpid()}"


def claim(folder: Path, piece) -> bool:
    """Whether this process is to do ``piece``: nobody claimed it in ``folder`` since this start began."""
    folder = Path(folder) / f"claims-{START}"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        os.close(os.open(folder / str(piece), os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        return False
    return True

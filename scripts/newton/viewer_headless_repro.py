"""Minimal headless Newton ViewerGL frame grab over EGL (no Isaac Lab, no task).

On crane7 (Slurm job, 1 of 4 H200 visible, driver 580.178.04) ``viewer.get_frame()``
never returns: the first Warp module load after the EGL context exists spins in
``cuModuleLoad``. ``--video --viz newton`` playback hangs the same way. Run this on
another machine to check whether recording can work there::

    PYGLET_HEADLESS=1 uv run python scripts/newton/viewer_headless_repro.py

Environment switches: ``PRELOAD=1`` loads the viewer module before the GL context,
``CUBIN=1`` makes Warp emit CUBIN instead of PTX (neither helps on crane7).
Exits with a traceback after 240 s if it hangs.
"""

from __future__ import annotations

import faulthandler
import os
import time

import warp as wp

import newton

faulthandler.dump_traceback_later(240, exit=True)
if os.environ.get("CUBIN") == "1":
    wp.config.cuda_output = "cubin"

started = time.time()
builder = newton.ModelBuilder()
builder.add_ground_plane()
body = builder.add_body(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()))
builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
model = builder.finalize("cuda:0")
state = model.state()
if os.environ.get("PRELOAD") == "1":
    import newton._src.viewer.viewer_gl as viewer_gl

    wp.load_module(viewer_gl, device="cuda:0")
    print(f"preloaded the viewer_gl module at {time.time() - started:.1f} s", flush=True)
viewer = newton.viewer.ViewerGL(width=640, height=480, headless=True)
viewer.set_model(model)
print(f"viewer ready at {time.time() - started:.1f} s", flush=True)
for index in range(3):
    viewer.begin_frame(index * 0.01)
    viewer.log_state(state)
    viewer.end_frame()
    frame = viewer.get_frame()
    wp.synchronize()
    print(f"frame {index}: {tuple(frame.shape)}, mean {float(frame.numpy().mean()):.1f}, "
          f"{time.time() - started:.1f} s", flush=True)
print("OK")

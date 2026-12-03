"""Verify the fixed `wrist` camera equals the specified MjvCamera free view:
lookat=(cup_x,cup_y,0.15), distance 0.16, elevation -45, azimuth 0, fovy 45.
Renders both at the episode resolution and compares pixels."""
import os
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inhandcell import cell as cellmod, config, model, sampling  # noqa: E402

cfg = config.DEFAULT_CONFIG
ep = sampling.episode_from_seed(7000, cfg, forced_shape="cuboid")
c = cellmod.Cell(ep, sampling.hand_nuisance(cfg["hand_seed"]), cfg,
                 model.leap_dir())
c.reset()
w, h = cfg["camera"]["width"], cfg["camera"]["height"]

r = mj.Renderer(c.model, height=h, width=w)
r.update_scene(c.data, camera="wrist")
fixed = r.render().copy()

cam = mj.MjvCamera()
cam.type = mj.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = [*cfg["cup_xy"], 0.15]
cam.distance, cam.elevation, cam.azimuth = 0.16, -45.0, 0.0
r.update_scene(c.data, camera=cam)
free = r.render().copy()
c.close()

diff = np.abs(fixed.astype(int) - free.astype(int))
print({"max_pixel_diff": int(diff.max()),
       "mean_pixel_diff": round(float(diff.mean()), 4)})

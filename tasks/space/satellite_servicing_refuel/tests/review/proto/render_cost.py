"""Render cost of the two cameras (nav, wrist) with the hard sun and shadows. Usage: MUJOCO_GL=egl render_cost.py"""
import os, time, numpy as np, mujoco, sat_sim as S
if os.environ.get("FILL"):                       # variant: dim earth-albedo fill light, smaller shadow map
    _b = S.build_xml
    S.build_xml = lambda p: _b(p).replace('shadowsize="2048"', 'shadowsize="1024"').replace(
        '<light name="sun"', '<light name="albedo" directional="true" dir="0.2 -0.3 0.93" diffuse=".12 .13 .16" '
        'specular="0 0 0" castshadow="false"/>\n    <light name="sun"')
from PIL import Image
p = S.draw_client(np.random.default_rng(1000)); s = S.Sim(p, 0)
s.d.qpos[s.cq:s.cq + 3] = [3.0, 0, 0.3]; mujoco.mj_forward(s.m, s.d)
for W, H in ((320, 240), (640, 480)):
    r = mujoco.Renderer(s.m, H, W)
    for cam in ("nav", "wrist"):
        r.update_scene(s.d, camera=cam); r.render()
        t = time.time()
        for _ in range(50):
            mujoco.mj_step(s.m, s.d); r.update_scene(s.d, camera=cam); img = r.render()
        print(f"{cam} {W}x{H}: {(time.time()-t)/50*1000:.1f} ms/frame, mean px {img.mean():.1f}")
        Image.fromarray(img).save(f"out/{cam}_{W}{os.environ.get('FILL', '')}.png")
    r.close()

"""Checkpoint B render cost (run in the task-family image, OSMesa, 1 CPU): one stereo pair = 2 renders + SGBM + cloud,
and the pose fit, for the nav pair at 2.4 m and the wrist pair near the ring."""
import time, numpy as np, mujoco, simb as S, camb as C
p = S.draw_client(np.random.default_rng(1000)); s = S.Sim(p, 0)
s.d.qpos[s.cq:s.cq + 3] = [3.2, 0, 0.3]; mujoco.mj_forward(s.m, s.d)
cams = C.Cameras(s, 0); cp, cR = s.pose("client")
cam = s.d.cam_xpos[cams.cam["navL"]].copy()
for name, kw in (("nav", {}), ("wrist", dict(pair=("wL", "wR"), base=S.WRIST_B, fovy=S.WRIST_FOVY, zmin=0.12, ndisp=112))):
    cams.cloud(**kw)
    t = time.time(); r0 = cams.frames
    for _ in range(10):
        mujoco.mj_step(s.m, s.d); P, _ = cams.cloud(**kw)
    dt = (time.time() - t) / 10
    print(f"{name} pair: {dt*1000:.0f} ms per stereo frame ({(cams.frames-r0)//10} renders), {len(P)} pts")
P, _ = cams.cloud()
t = time.time()
for _ in range(5): C.icp(P, cR, cp, cam=cam, iters=10, gate=0.12)
print(f"pose fit (10 iters): {(time.time()-t)/5*1000:.0f} ms")
t = time.time(); C.init_hypotheses(P, cam, np.random.default_rng(0), keep=3); print(f"cold start: {time.time()-t:.1f} s")

"""static check of the stereo + ICP pose fit at a few distances; prints pose error vs truth (truth used ONLY here)."""
import math, sys, time, numpy as np, mujoco, simb as S, camb as C
from PIL import Image
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
p = S.draw_client(np.random.default_rng(1000 + seed)); s = S.Sim(p, seed)
cams = C.Cameras(s, seed)
rng = np.random.default_rng(5)
for dist in (5.5, 3.5, 2.4):
    s.d.qpos[s.cq:s.cq + 3] = [dist, 0.1, 0.3]; mujoco.mj_forward(s.m, s.d)
    cp, cR = s.pose("client")
    t = time.time(); P, L = cams.cloud(); tc = time.time() - t
    Image.fromarray(L).save(f"outb/cam_{seed}_{dist}.png")
    t = time.time(); cam = s.d.cam_xpos[cams.cam['navL']].copy(); R, tt, rms, frac = C.init_pose(P, cam, rng); ti = time.time() - t
    eang = math.degrees(np.linalg.norm(S.rotvec(R @ cR.T)))
    print(f"dist {dist}: {len(P)} pts, cloud {tc*1000:.0f} ms, init {ti:.1f} s, pos err {np.linalg.norm(tt-cp)*100:.1f} cm, att err {eang:.1f} deg, rms {rms*100:.1f} cm frac {frac:.2f}")
    # tracking from a perturbed start
    dR = S.mat_from_quat(np.r_[1, rng.normal(0, 0.05, 3)] / np.linalg.norm(np.r_[1, rng.normal(0, 0.05, 3)]))
    t = time.time(); R2, t2, rms2, _ = C.icp(P, dR @ cR, cp + rng.normal(0, 0.05, 3), cam=cam); tk = time.time() - t
    print(f"   track from 6 deg/5 cm: pos {np.linalg.norm(t2-cp)*100:.1f} cm att {math.degrees(np.linalg.norm(S.rotvec(R2 @ cR.T))):.2f} deg ({tk*1000:.0f} ms)")

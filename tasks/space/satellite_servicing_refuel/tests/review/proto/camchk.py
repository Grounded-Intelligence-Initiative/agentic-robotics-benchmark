import sys, numpy as np, mujoco, simb as S, camb as C
seed = int(sys.argv[1]); dist = float(sys.argv[2])
p = S.draw_client(np.random.default_rng(1000 + seed)); s = S.Sim(p, seed); cams = C.Cameras(s, seed)
s.d.qpos[s.cq:s.cq + 3] = [dist, 0.1, 0.3]; mujoco.mj_forward(s.m, s.d)
cp, cR = s.pose("client")
P, L = cams.cloud()
Q = (P - cp) @ cR
d, _ = C.TREE.query(Q)
print("pts", len(P), "dist to true model: median %.3f  p90 %.3f" % (np.median(d), np.quantile(d, 0.9)))
print("cloud centroid", P.mean(0).round(2), "client", cp.round(2), "| Q range", Q.min(0).round(2), Q.max(0).round(2))
import math
for it in (0, 1, 3, 10, 30):
    R, t, rms, frac = C.icp(P, cR, cp, cam=s.d.cam_xpos[cams.cam["navL"]].copy(), iters=it, gate=0.15) if it else (cR, cp, 0, 0); print("   dpos", np.round(cR.T @ (t - cp) * 100, 1))
    print(f"icp from truth, {it} iters: pos {np.linalg.norm(t-cp)*100:.1f} cm att {math.degrees(np.linalg.norm(S.rotvec(R @ cR.T))):.2f} deg rms {rms*100:.1f}")

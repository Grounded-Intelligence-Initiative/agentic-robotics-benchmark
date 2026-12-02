"""tracking test with the Tracker (multi-hypothesis start, motion-model prediction). Truth used ONLY to score."""
import math, sys, time, numpy as np, mujoco, simb as S, camb as C
seed, d, hz, T = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
p = S.draw_client(np.random.default_rng(1000 + seed)); s = S.Sim(p, seed)
s.d.qpos[s.cq:s.cq + 3] = [d + 0.8, 0.0, 0.3]; mujoco.mj_forward(s.m, s.d)
cams = C.Cameras(s, seed); tk = C.Tracker(cams, np.random.default_rng(seed))
cam = lambda: s.d.cam_xpos[cams.cam["navL"]].copy()
k = int(round(1 / hz / S.DTC)); errs = []; tw = time.time()
while s.t < T:
    P, _ = cams.cloud(); tk.update(s.t, P, cam())
    if tk.ready:
        R, o = tk.pose(s.t); cp, cR = s.pose("client"); v, w = tk.rates(); vt, wt = s.body_vel("client")
        errs.append((s.t, np.linalg.norm(o - cp), math.degrees(np.linalg.norm(S.rotvec(R @ cR.T))), math.degrees(np.linalg.norm(w - wt)), np.linalg.norm(tk.com(s.t) - s.d.xipos[s.bid["client"]])))
    for _ in range(k):
        s.step({"q_des": s.d.qpos[s.arm_q].copy(), "gains": "track"})
e = np.array(errs); e2 = e[e[:, 0] > 20]
print(f"seed {seed} w={p['omega_deg']:.1f} d {d} {hz} Hz: pos med {np.median(e2[:,1])*100:.1f} p90 {np.quantile(e2[:,1],.9)*100:.1f} cm; att med {np.median(e2[:,2]):.1f} p90 {np.quantile(e2[:,2],.9):.1f} deg; rate err med {np.median(e2[:,3]):.2f} p90 {np.quantile(e2[:,3],.9):.2f} deg/s; com med {np.median(e2[:,4])*100:.1f} cm; frames {cams.frames} wall {time.time()-tw:.0f}s")

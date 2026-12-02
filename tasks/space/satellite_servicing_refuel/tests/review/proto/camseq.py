"""closed-loop-like tracking test: the client tumbles in front of a parked servicer (station at d m); cold start once,
then track at hz with the previous estimate propagated by a constant-rate fit. Truth used ONLY to score."""
import math, sys, time, numpy as np, mujoco, simb as S, camb as C
seed, d, hz, T = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
p = S.draw_client(np.random.default_rng(1000 + seed)); s = S.Sim(p, seed)
s.d.qpos[s.cq:s.cq + 3] = [d + 0.8, 0.0, 0.3]; s.d.qvel[s.cv:s.cv + 3] = 0; mujoco.mj_forward(s.m, s.d)
cams = C.Cameras(s, seed); rng = np.random.default_rng(seed)
cam = lambda: s.d.cam_xpos[cams.cam["navL"]].copy()
P, _ = cams.cloud(); t0 = time.time()
R, t, rms, frac = C.init_pose(P, cam(), rng)
hist = [(s.t, R, t)]
cp, cR = s.pose("client")
print(f"init: {time.time()-t0:.1f}s pos {np.linalg.norm(t-cp)*100:.1f} cm att {math.degrees(np.linalg.norm(S.rotvec(R @ cR.T))):.1f} deg")
k = int(round(1 / hz / S.DTC)); errs = []
while s.t < T:
    for _ in range(k):
        s.step({"q_des": s.d.qpos[s.arm_q].copy(), "gains": "track"})
    # predict with a constant world rate fitted on the last few estimates
    if len(hist) >= 3:
        (ta, Ra, _), (tb, Rb, _) = hist[-3], hist[-1]
        w = S.rotvec(Rb @ Ra.T) / (tb - ta)
        v = (hist[-1][2] - hist[-3][2]) / (tb - ta)
        dtp = s.t - tb
        Rp = C._rodrigues(w * dtp) @ Rb; tp = hist[-1][2] + v * dtp
    else:
        Rp, tp = hist[-1][1], hist[-1][2]
    P, _ = cams.cloud()
    R, t, rms, frac = C.icp(P, Rp, tp, cam=cam(), iters=15, gate=0.15)
    hist.append((s.t, R, t))
    cp, cR = s.pose("client")
    errs.append((np.linalg.norm(t - cp), math.degrees(np.linalg.norm(S.rotvec(R @ cR.T))), len(P)))
e = np.array(errs)
print(f"seed {seed} d {d} {hz} Hz: pos err median {np.median(e[:,0])*100:.1f} cm p90 {np.quantile(e[:,0],.9)*100:.1f}; att median {np.median(e[:,1]):.1f} p90 {np.quantile(e[:,1],.9):.1f} max {e[:,1].max():.1f} deg; pts median {np.median(e[:,2]):.0f}; frames {cams.frames}")

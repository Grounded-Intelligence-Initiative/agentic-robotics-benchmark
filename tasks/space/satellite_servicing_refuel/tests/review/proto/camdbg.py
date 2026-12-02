import math, sys, numpy as np, mujoco, simb as S, camb as C
seed = int(sys.argv[1]); d = 2.4
p = S.draw_client(np.random.default_rng(1000 + seed)); s = S.Sim(p, seed)
s.d.qpos[s.cq:s.cq + 3] = [d + 0.8, 0.0, 0.3]; mujoco.mj_forward(s.m, s.d)
cams = C.Cameras(s, seed); tk = C.Tracker(cams, np.random.default_rng(seed))
cam = lambda: s.d.cam_xpos[cams.cam["navL"]].copy()
while s.t < 25:
    P, _ = cams.cloud(); tk.update(s.t, P, cam())
    cp, cR = s.pose("client")
    out = []
    for tr in tk.tracks:
        R, o = tr.pose_at(s.t)
        out.append("[%.2f | %.0fcm %.0fdeg w%.1f]" % (tr.score or -1, np.linalg.norm(o - cp) * 100, math.degrees(np.linalg.norm(S.rotvec(R @ cR.T))), math.degrees(np.linalg.norm(tr.w))))
    print(round(s.t, 1), len(P), " ".join(out))
    for _ in range(5): s.step({"q_des": s.d.qpos[s.arm_q].copy(), "gains": "track"})
print("true w", p["omega_deg"])

import sys, numpy as np, mujoco, cv2, simb as S, camb as C
seed = int(sys.argv[1]); dist = float(sys.argv[2])
p = S.draw_client(np.random.default_rng(1000 + seed)); s = S.Sim(p, seed); cams = C.Cameras(s, seed)
s.d.qpos[s.cq:s.cq + 3] = [dist, 0.1, 0.3]; mujoco.mj_forward(s.m, s.d)
L, R_ = cams.grab("navL"), cams.grab("navR")
cams.r.enable_depth_rendering(); cams.r.update_scene(s.d, camera="navL"); Zt = cams.r.render(); cams.r.disable_depth_rendering()
for bs in (5, 7, 11):
    sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=96, blockSize=bs, P1=8 * bs * bs, P2=32 * bs * bs, uniquenessRatio=10, speckleWindowSize=60, speckleRange=2)
    disp = sgbm.compute(L, R_).astype(np.float32) / 16.0
    m = (disp > 2) & (L > 8) & (Zt < 20)
    Z = cams.f * S.STEREO_B / disp[m]
    e = Z - Zt[m]
    print(f"block {bs}: n {m.sum()}, depth err median {np.median(e)*100:.1f} cm, MAD {np.median(np.abs(e - np.median(e)))*100:.1f} cm, |e|>10cm {np.mean(np.abs(e) > 0.1):.2f}; true-object px {np.sum(Zt < 20)}")

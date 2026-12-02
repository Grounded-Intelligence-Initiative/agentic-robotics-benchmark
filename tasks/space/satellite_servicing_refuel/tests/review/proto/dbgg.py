import sys, math, numpy as np, simb as S, refb as R
seed = int(sys.argv[1]); T0 = float(sys.argv[2]) if len(sys.argv) > 2 else 125
p = S.draw_client(np.random.default_rng(1000 + seed)); s = S.Sim(p, seed); r = R.Ref(s); g = r.plan()
lip_l = np.array([S.RING_X, 0.0, S.RING_R])
while not s.fail:
    try: s.step(next(g))
    except StopIteration: break
    if r.phase == "grapple" and s.t > T0:
        vl, wl = s.body_vel("client", lip_l); vh, wh = s.site_vel(s.tcp)
        print(round(s.t, 1), "diag", r.diag[:2] if hasattr(r, "diag") else None, "dv %.3f dw %.2f deg/s  |wc| %.2f |wh| %.2f" % (np.linalg.norm(vl - vh), math.degrees(np.linalg.norm(wl - wh)), math.degrees(np.linalg.norm(wl)), math.degrees(np.linalg.norm(wh))), "q", s.d.qpos[s.arm_q].round(2))
print([e for e in s.events if e[0] == "grapple_try"])

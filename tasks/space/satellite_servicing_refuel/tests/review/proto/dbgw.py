import math, numpy as np, simb as S, refb as R
p = S.draw_client(np.random.default_rng(1000)); s = S.Sim(p, 0); r = R.Ref(s); g = r.plan()
prev = None
while s.t < 146:
    s.step(next(g))
    if s.t > 144:
        _, tR = s.tcp_pose(); _, cR = s.pose("client")
        vh, wh = s.site_vel(s.tcp); vc, wc = s.body_vel("client")
        if prev:
            a = math.degrees(np.linalg.norm(S.rotvec(tR @ prev[0].T))) / S.DTC
            b = math.degrees(np.linalg.norm(S.rotvec(cR @ prev[1].T))) / S.DTC
            print(round(s.t, 1), "fd hand %.2f client %.2f | jac hand %.2f client %.2f" % (a, b, math.degrees(np.linalg.norm(wh)), math.degrees(np.linalg.norm(wc))))
        prev = (tR, cR)

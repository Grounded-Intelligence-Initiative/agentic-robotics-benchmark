import sys, math, numpy as np, mujoco, simb as S, refb as R
seed = int(sys.argv[1]); t_from = float(sys.argv[2])
p = S.draw_client(np.random.default_rng(1000 + seed)); s = S.Sim(p, seed); r = R.Ref(s); g = r.plan()
while not s.fail:
    try: s.step(next(g))
    except StopIteration: break
    if s.t >= t_from and round(s.t * 10) % 5 == 0 or s.fail:
        sp, sR = s.pose("serv"); cp, cR = s.pose("client"); tp, _ = s.tcp_pose()
        cons = []
        for i in range(s.d.ncon):
            c = s.d.contact[i]; f6 = np.zeros(6); mujoco.mj_contactForce(s.m, s.d, i, f6)
            cons.append((mujoco.mj_id2name(s.m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1), mujoco.mj_id2name(s.m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2), s.m.geom_bodyid[c.geom2], round(f6[0])))
        print(round(s.t, 1), r.phase, "cl_in_S", (sR.T @ (cp - sp)).round(2), "tcp_in_S", (sR.T @ (tp - sp)).round(2), getattr(r, "diag", None) and r.diag[:2], cons, s.fail)
    if s.t > t_from + 60: break
print(s.events[-4:])

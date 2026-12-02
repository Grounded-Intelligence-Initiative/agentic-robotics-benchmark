import sys, numpy as np, mujoco, simb as S, camref as CR
seed = int(sys.argv[1])
p = S.draw_client(np.random.default_rng(1000 + seed)); s = S.Sim(p, seed); r = CR.CamRef(s, seed)
g = r.plan()
while not s.fail:
    try: s.step(next(g))
    except StopIteration: break
print(s.fail, r.phase, round(s.t, 1))
for i in range(s.d.ncon):
    c = s.d.contact[i]; f6 = np.zeros(6); mujoco.mj_contactForce(s.m, s.d, i, f6)
    print(mujoco.mj_id2name(s.m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1), mujoco.mj_id2name(s.m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2), round(f6[0]))
sp, sR = s.pose("serv"); cp, cR = s.pose("client")
print("client in S", (sR.T @ (cp - sp)).round(2), "client x axis in S", (sR.T @ cR[:, 0]).round(2), "q", s.d.qpos[s.arm_q].round(2))
print([e for e in s.events if e[0] in ("grappled", "berth_try")][-3:])

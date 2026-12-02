import sys, numpy as np, mujoco, sat_sim as S, ref as R
seed = int(sys.argv[1]); tmax=float(sys.argv[2])
p = S.draw_client(np.random.default_rng(1000 + seed))
s = S.Sim(p, seed); r = R.Ref(s); g = r.plan()
k=0
while s.t < tmax and not s.fail:
    s.step(next(g)); k+=1
    if k % int(sys.argv[3] if len(sys.argv)>3 else 20) == 0 and s.t>float(sys.argv[4] if len(sys.argv)>4 else 0) or s.fail:
        sp,sR=s.pose("serv"); cp,cR=s.pose("client"); tp,_=s.tcp_pose()
        loc = sR.T@(cp-sp)
        print(round(s.t,1), r.phase, "client_in_S", loc.round(2), "tcp_in_S", (sR.T@(tp-sp)).round(2), "q", s.d.qpos[s.arm_q].round(2), s.fail, getattr(r,"diag",None))
for i in range(s.d.ncon):
    c=s.d.contact[i]; print(mujoco.mj_id2name(s.m,mujoco.mjtObj.mjOBJ_GEOM,c.geom1), mujoco.mj_id2name(s.m,mujoco.mjtObj.mjOBJ_GEOM,c.geom2), s.m.geom_bodyid[c.geom1], s.m.geom_bodyid[c.geom2])

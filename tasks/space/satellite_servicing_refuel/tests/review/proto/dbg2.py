import sys, math, numpy as np, sat_sim as S, ref as R
seed=int(sys.argv[1]); tmax=float(sys.argv[2]); every=int(sys.argv[3]); ph=sys.argv[4]
p=S.draw_client(np.random.default_rng(1000+seed)); s=S.Sim(p,seed); r=R.Ref(s); g=r.plan(); k=0
while s.t<tmax and not s.fail:
    try: s.step(next(g))
    except StopIteration: break
    k+=1
    if r.phase.startswith(ph) and k%every==0:
        vs,ws=s.body_vel("serv"); vc,wc=s.body_vel("client")
        print(round(s.t,1), r.phase, "ws %.3f wc %.3f dv %.4f"%(math.degrees(np.linalg.norm(ws)),math.degrees(np.linalg.norm(wc)),np.linalg.norm(vc-vs)), "q",s.d.qpos[s.arm_q].round(2), "fuel %.0f"%(S.FUEL0-s.fuel), getattr(r,'diag',None) and r.diag[:2], {k:round(float(v),1) for k,v in s.max.items()})
print(s.fail, r.log, s.events[-5:])

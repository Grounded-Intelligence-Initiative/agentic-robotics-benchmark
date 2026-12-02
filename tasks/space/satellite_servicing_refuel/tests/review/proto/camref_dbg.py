import sys, math, numpy as np, simb as S, camref as CR
seed = int(sys.argv[1])
p = S.draw_client(np.random.default_rng(1000 + seed)); s = S.Sim(p, seed); r = CR.CamRef(s, seed)
g = r.plan(); last = None
while not s.fail and s.t < float(sys.argv[2]):
    try: s.step(next(g))
    except StopIteration: break
    if r.err and r.err[-1] is not last and round(r.err[-1][0]) % 4 == 0:
        last = r.err[-1]
        sp, sR = s.pose("serv"); cp, _ = s.pose("client")
        def eatt(tr):
            Rr, oo = tr.pose_at(s.t); return math.degrees(np.linalg.norm(S.rotvec(Rr @ s.pose("client")[1].T)))
        alts = sorted((round(tr.score, 3), round(eatt(tr))) for tr in r.trk.tracks)
        print(r.phase, last[0], "pos %.0fcm att %.1f rate %.2f" % (last[1] * 100, last[2], last[3]), "dist %.1f" % np.linalg.norm(cp - sp), "last", getattr(r.trk.best(), "last", None), "n", len(r.trk.tracks), alts[:5], "t*", r.W.get("t_star") if hasattr(r, "W") else None)
print(r.log)

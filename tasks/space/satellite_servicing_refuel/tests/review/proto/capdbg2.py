import sys, numpy as np, simb as S, capreader as CR
seed = int(sys.argv[1])
p = S.draw_client(np.random.default_rng(1000 + seed)); s = S.Sim(p, seed); r = CR.ReaderRef(s)
ok, why = r.run(t_max=4000.0)
print(seed, ok, why, r.phase, round(s.t), [p[c]["form"] for c in ("co", "ci")])
for c in ("co", "ci"):
    q = p[c]; st = s.cap[c]
    print(c, q["form"], "tau_b0 %.1f tau_b %.1f ty %.1f tau_s %.1f gall %.2f run %.2f" % (q["tau_b"], st["tau_b"], q["tau_y"], q["tau_s"] if q["tau_s"] < 1e8 else -1, q["gall"], q["tau_run"]), "state", st["state"], "dmg %.3f" % st["dmg"], "h %.2f" % st["h"])
print([str(x) for x in r.log][-8:])
print(s.events[-8:])

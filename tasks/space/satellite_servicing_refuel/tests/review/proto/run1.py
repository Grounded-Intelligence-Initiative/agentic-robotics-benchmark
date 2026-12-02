import sys, time, numpy as np, sat_sim as S, ref as R
seed = int(sys.argv[1]); naive = len(sys.argv) > 2 and sys.argv[2] == "naive"
p = S.draw_client(np.random.default_rng(1000 + seed))
s = S.Sim(p, seed)
r = R.Ref(s, naive=naive)
t = time.time()
ok, why = r.run()
print(f"seed {seed} ok={ok} why={why} phase={r.phase} t_sim={s.t:.0f} wall={time.time()-t:.1f}s fuel_used={S.FUEL0-s.fuel:.0f}")
print(" log", r.log)
print(" max", {k: round(v, 1) for k, v in s.max.items()}, "ringF", round(p['ring_F']), "ringM", round(p['ring_M']))
for e in s.events[-25:]: print("  ", e)

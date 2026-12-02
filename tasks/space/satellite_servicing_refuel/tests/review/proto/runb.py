"""One episode of the checkpoint-B model. Usage: runb.py seed [mode] ; mode = ref | naive | ablate:<step>"""
import sys, time, numpy as np, simb as S, refb as R
seed = int(sys.argv[1]); mode = sys.argv[2] if len(sys.argv) > 2 else "ref"
p = S.draw_client(np.random.default_rng(1000 + seed))
s = S.Sim(p, seed)
r = R.Ref(s, naive=mode == "naive", cfg={"ablate": [mode.split(":")[1]]} if mode.startswith("ablate") else None)
t = time.time()
ok, why = r.run()
print(f"seed {seed} ok={ok} why={why} phase={r.phase} t_sim={s.t:.0f} wall={time.time()-t:.1f}s fuel_used={S.FUEL0-s.fuel:.0f} w={p['omega_deg']:.1f}")
print(" log", r.log)
print(" max", {k: round(float(v), 1) for k, v in s.max.items()}, "ringF", round(p['ring_F']), "ringM", round(p['ring_M']))
for e in s.events[-12:]: print("  ", e)

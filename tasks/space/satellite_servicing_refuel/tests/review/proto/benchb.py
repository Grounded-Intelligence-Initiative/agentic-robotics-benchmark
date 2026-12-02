"""Run the reference (or the naive baseline) on N random clients, 4 workers. Usage: bench.py ref|naive N [first]"""
import json, sys, time
from multiprocessing import Pool
import numpy as np
import simb as S, refb as R


def one(args):
    mode, seed = args
    p = S.draw_client(np.random.default_rng(1000 + seed))
    s = S.Sim(p, seed)
    if mode == "ref":
        r = R.Ref(s)
    elif mode == "naive":
        r = R.Ref(s, naive=True)
    else:                                   # ablate:<step> -> the reference with that one step done naively
        r = R.Ref(s, cfg={"ablate": [mode.split(":")[1]]})
    t = time.time()
    ok, why = r.run(t_max=3000.0)
    return dict(seed=seed, ok=ok, why=why, phase=r.phase, t_sim=round(s.t), wall=round(time.time() - t, 1),
                steps=round(s.t / S.DTC), fuel=round(S.FUEL0 - s.fuel), log=[str(x) for x in r.log],
                ringF=round(float(s.max["ring_F"]), 1), ringM=round(float(s.max["ring_M"]), 1), w=round(p["omega_deg"], 1), ringF_lim=round(p["ring_F"]), strike=round(float(s.max["strike"]), 1),
                co=(p["co"]["form"], round(p["co"]["tau_b"], 1), round(p["co"]["tau_y"], 1)), ci=(p["ci"]["form"], round(p["ci"]["tau_b"], 1), round(p["ci"]["tau_y"], 1)),
                ringM_lim=round(p["ring_M"]))


if __name__ == "__main__":
    mode, n = sys.argv[1], int(sys.argv[2])
    first = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    with Pool(4) as pool:
        res = pool.map(one, [(mode, k) for k in range(first, first + n)])
    for r in res:
        print(json.dumps(r))
    print(f"SUMMARY {mode}: {sum(r['ok'] for r in res)}/{len(res)} done; mean wall {np.mean([r['wall'] for r in res]):.1f}s, "
          f"mean steps {np.mean([r['steps'] for r in res]):.0f}")

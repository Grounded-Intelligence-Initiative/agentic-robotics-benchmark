import sys, numpy as np, simb as S, capreader as CR
seed, c = int(sys.argv[1]), sys.argv[2]
p = S.draw_client(np.random.default_rng(1000 + seed)); s = S.Sim(p, seed)
r = CR.ReaderRef(s); r.rng_m = np.random.default_rng(0)
trace = []
orig = r.probe
def probe(hold_q, cc, heat, level_cap=None):
    q0 = s.d.qpos[s.arm_q[6]]; tau = 0.0
    while tau < 25:
        tau += 0.8 * S.DTC
        yield r.j7_cmd(hold_q, -tau, heat=heat)
        trace.append((tau, q0 - s.d.qpos[s.arm_q[6]], s.cap[cc]["stick"], s.cap[cc]["dmg"]))
        if not s.cap[cc]["stick"] or s.fail: break
    raise SystemExit
r.probe = probe
g = r.plan()
try:
    while True:
        if r.phase == f"remove_{c}" and s.cap[c].get("engaged_once") is None and s.d.eq_active[s.eid[c]]:
            pass
        s.step(next(g))
except (SystemExit, StopIteration):
    pass
a = np.array([(t, tw) for t, tw, _, _ in trace]); k = a[:, 0] < 2.0
fit = np.polyfit(a[k, 0], a[k, 1], 1)
print(p[c]["form"], "tau_b %.1f ty %.1f k_s %.0f" % (p[c]["tau_b"], p[c]["tau_y"], p[c]["k_s"]), "slope 1/k %.5f fit %.5f" % (1 / p[c]["k_s"], fit[0]))
for i in range(0, len(trace), 10):
    t, tw, st, dm = trace[i]
    print("tau %.2f resid %.2f mrad step %.2f stick %s dmg %.3f" % (t, (tw - np.polyval(fit, t)) * 1000, (trace[i][1] - trace[i - 1][1]) * 1000 if i else 0, st, dm))

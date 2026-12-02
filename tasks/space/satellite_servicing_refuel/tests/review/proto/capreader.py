"""Checkpoint C1: a NON-privileged cap routine that reads the cap's behaviour and picks the technique. It sees only
the wrist roll angle (+ noise), its own torque command, the tool temperature and whether the cap came off; navigation
and everything else is the privileged reference. Usage: capreader.py N [noise_rad]
Reading (cold ramp at 0.8 N m/s after an elastic fit on the first 2.5 N m):
  - a sudden extra rotation that then stops (a micro-slip)          -> near breakaway: rock below that level
  - extra rotation growing smoothly with torque (stem softening)    -> polymer stem: rock below, NEVER heat
  - straight line, then a creeping yield, no micro-slip seen        -> treat as seized: heating dwell, retry hot
  - running torque rising with travel (galling)                     -> reverse 0.4 rad whenever it rises
"""
import json, math, sys
from multiprocessing import Pool
import numpy as np
import simb as S, refb as R


class ReaderRef(R.Ref):
    noise = 0.0

    def meas(self):
        return self.s.d.qpos[self.s.arm_q[6]] + self.rng_m.normal(0, self.noise)

    def probe(self, hold_q, c, heat, level_cap=None):
        """one cold/hot ramp; returns ('free'|'slip'|'soft'|'yield'|'cap', peak torque)."""
        s = self.s
        q0 = np.mean([self.meas() for _ in range(3)])
        pts, fit, tau, last_r, smooth = [], None, 0.0, 0.0, 0
        self._pj = 0.0
        q_last = q0
        while True:
            tau += 0.8 * S.DTC
            yield self.j7_cmd(hold_q, -tau, heat=heat)
            if s.fail: return ("fail", tau)
            q = self.meas(); tw = q0 - q
            dq = q_last - q; q_last = q
            if dq > 0.03:
                return ("free", tau)
            if level_cap is not None and tau >= level_cap:
                return ("cap", tau)
            if tau < 2.0:
                pts.append((tau, tw)); continue
            if fit is None:
                a = np.array(pts); fit = np.polyfit(a[:, 0], a[:, 1], 1)
            r = tw - np.polyval(fit, tau)
            jump = r - last_r; prev_jump = getattr(self, "_pj", 0.0); self._pj = jump; last_r = r
            th = 3 * self.noise
            if jump > 0.0012 + th:                       # a step: micro-slip, yield onset or breaking free
                qa = self.meas()
                for _ in range(3):                       # hold just below: a yield stops, breaking free keeps going
                    yield self.j7_cmd(hold_q, -0.95 * tau, heat=heat)
                    if s.fail: return ("fail", tau)
                moved = qa - self.meas()
                if moved > 0.03:
                    return ("free", tau)
                if prev_jump > 0.0003 + th / 3:          # it was already creeping before the step: a yield
                    return ("yield", tau)
                return ("slip", tau)
            if r > 0.0025 + th and jump < 0.0008:      # grew without a step
                smooth += 1
                # softening grows ~ tau^3 early; a yield creeps fast once it starts
                if jump > 0.0004 + th / 3:
                    return ("yield", tau)
                if smooth >= 3:
                    return ("soft", tau)
            if r > 0.004 + th:
                return ("yield", tau)

    def rock(self, hold_q, peak, heat, n=3):
        for _ in range(n):
            yield from self.ramp(hold_q, -0.7 * peak, 0.6 * peak, 2.0, heat)
            yield from self.ramp(hold_q, 0.6 * peak, -0.9 * peak, 2.0, heat)
            if self.s.fail: return
        yield from self.ramp(hold_q, -0.9 * peak, 0.0, 1.0, heat)
        for _ in range(5):
            yield self.j7_cmd(hold_q, 0.0, heat=heat)

    def heat_dwell(self, hold_q):
        s = self.s
        t0, last, t_l = s.t, s.tool_temp(), s.t
        while s.t - t0 < 600:
            yield self.j7_cmd(hold_q, 0.0, heat=True)
            if s.t - t_l >= 20.0:
                if s.tool_temp() - last < 1.0: break
                last, t_l = s.tool_temp(), s.t

    def loosen(self, c):
        s = self.s
        st = s.cap[c]
        self.rng_m = np.random.default_rng(7)
        hold_q = self.hold_arm()["q_des"]
        t0 = s.t
        kind, heat, peak_ok, reads = None, False, None, []
        while s.t - t0 < 1500:
            res, tau = yield from self.probe(hold_q, c, heat)
            reads.append(res)
            if res in ("free", "fail"):
                break
            if res == "slip" or res == "soft":
                kind = kind or res
                peak_ok = tau if peak_ok is None else min(peak_ok, tau)
                yield self.j7_cmd(hold_q, -0.7 * tau, heat=heat)
                yield from self.rock(hold_q, peak_ok, heat)
            elif res == "yield":
                yield self.j7_cmd(hold_q, -0.6 * tau, heat=heat)
                peak_ok = 0.95 * tau if peak_ok is None else min(peak_ok, 0.95 * tau)
                if kind is None and not heat:          # no micro-slip and no softening before the yield: seized
                    kind = "seized"; heat = True
                    yield from self.ramp(hold_q, -0.6 * tau, 0.0, 1.0, False)
                    yield from self.heat_dwell(hold_q)
                else:
                    yield from self.rock(hold_q, peak_ok, heat)
            if s.fail: return
            if len(reads) >= 3 and not heat and kind != "soft":
                # three tries without breaking free and no softening seen: heat (it harms only a polymer stem)
                kind = "seized?" if kind is None else kind + "+heat"; heat = True
                yield from self.ramp(hold_q, -0.6 * tau, 0.0, 1.0, False)
                yield from self.heat_dwell(hold_q)
            if len(reads) > 40: break
        self.log.append((f"{c}_read", kind or "free", len(reads), round(s.t - t0, 1)))
        # running: velocity loop; torque cap = what broke it free for the first 0.35 rad, then the stated seating
        # torque; reverse 0.4 rad whenever the torque needed rises well above the early running torque (galling)
        yield from self.run_thread(hold_q, c, loosen=True, heat=heat)

    def run_thread(self, hold_q, c, loosen, heat=False):
        s = self.s
        st = s.cap[c]
        j7 = s.arm_v[6]
        sg = -1.0 if loosen else 1.0
        q_start = self.meas()
        base, samples, t0 = None, [], s.t
        stall = 0.0
        while s.t - t0 < 900 and not s.fail:
            if loosen and st["state"] != "seated":
                break
            travel = abs(self.meas() - q_start)
            w = sg * s.d.qvel[j7]
            cap_t = S.T_SPEC[c] if travel > 0.35 or not loosen else max(S.T_SPEC[c], 12.0)
            tl = float(np.clip(0.6 + 3.0 * (1.5 - w), 0, cap_t))
            if w > 0.8 and travel > 0.5:
                samples.append(tl)
                if base is None and len(samples) >= 20:
                    base = float(np.median(samples))
            near_seat = (not loosen) and travel > 2 * math.pi * S.N_TURNS[c] - 0.5   # the stated thread length
            if base is not None and travel > 0.6 and tl > base + 0.25 * S.T_SPEC[c] and w < 1.0 and not near_seat:
                q0 = self.meas(); tr = 0.5                       # galling: back off 0.4 rad, then go on
                while abs(self.meas() - q0) < 0.4 and tr < S.T_SPEC[c] and not s.fail:
                    tr += 0.5 * S.DTC
                    yield self.j7_cmd(hold_q, -sg * tr, heat=heat)
                samples = []
                self.log.append((f"{c}_rev", round(s.t, 1)))
            yield self.j7_cmd(hold_q, sg * tl, heat=heat)
            if not loosen:
                stall = stall + S.DTC if abs(w) < 0.02 else 0.0
                if stall > 2.0 and travel > 0.5 * 2 * math.pi * S.N_TURNS[c]:
                    break
                if stall > 20.0:
                    break
        if loosen:
            self.run_base = getattr(self, 'run_base', {})
            self.run_base[c] = base if base is not None else (float(np.median(samples)) if samples else 0.6)
        for _ in range(5):
            yield self.j7_cmd(hold_q, 0.0)

    def tighten(self, c):
        s = self.s
        self.rng_m = np.random.default_rng(8)
        hold_q = s.d.qpos[s.arm_q].copy()
        yield from self.run_thread(hold_q, c, loosen=False)
        goal = 1.05 * S.T_SPEC[c] + min(self.run_base.get(c, 0.6), 1.2)
        yield from self.ramp(hold_q, 0.8 * S.T_SPEC[c], goal, 3.0)
        for _ in range(10):
            yield self.j7_cmd(hold_q, goal)
        self.log.append((f"{c}_seat", round(s._seat_torque(c), 2)))


def one(args):
    seed, noise = args
    p = S.draw_client(np.random.default_rng(1000 + seed))
    s = S.Sim(p, seed)
    r = ReaderRef(s); r.noise = noise
    ok, why = r.run(t_max=4000.0)
    return dict(seed=seed, ok=ok, why=why, phase=r.phase, t_sim=round(s.t), forms=(p["co"]["form"], p["ci"]["form"]),
                dmg=(round(s.cap["co"]["dmg"], 3), round(s.cap["ci"]["dmg"], 3)),
                log=[str(x) for x in r.log if "read" in str(x) or "seat" in str(x)])


if __name__ == "__main__":
    n = int(sys.argv[1]); noise = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    first = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    with Pool(4) as pool:
        res = pool.map(one, [(k, noise) for k in range(first, first + n)])
    for r in res: print(json.dumps(r))
    print(f"SUMMARY capreader noise={noise}: {sum(r['ok'] for r in res)}/{len(res)}")

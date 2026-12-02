"""Feasibility check: can the cap be loosened from the wrist signal alone (no hidden parameters)?
The reference runs as usual up to each cap; the loosen step is replaced by a sensor-only routine that sees only
the wrist roll angle q7 (with optional encoder noise) and its own commanded torque. Usage: sensor_cap.py N [noise_rad]"""
import json, sys
from multiprocessing import Pool
import numpy as np
import sat_sim as S, ref as R


class SensorRef(R.Ref):
    noise = 0.0

    def loosen(self, c):
        s = self.s
        st = s.cap[c]
        j7q = s.arm_q[6]
        hold_q = self.hold_arm()["q_des"]
        rng = np.random.default_rng(7)
        meas = lambda: s.d.qpos[j7q] + rng.normal(0, self.noise)
        t0 = s.t
        q0 = np.mean([meas() for _ in range(5)])
        k_hat, pts = None, []
        tau, rate, peak_ok = 0.0, 0.8, None
        rocks, anomalies = 0, 0
        q_last = q0
        while s.t - t0 < 400:
            tau += rate * S.DTC
            yield self.j7_cmd(hold_q, -tau)
            if s.fail: return
            q = meas()
            tw = q0 - q                                  # loosen = negative roll
            if tau < 2.5:
                pts.append((tau, tw)); continue
            if k_hat is None:
                a = np.array(pts); k_hat = np.polyfit(a[:, 0], a[:, 1], 1)       # tw = c1*tau + c0
            resid = tw - np.polyval(k_hat, tau)
            dq = q_last - q; q_last = q
            if dq > 0.03:                                # sustained turning: broke free
                break
            if resid > 0.004 + 3 * self.noise:           # non-elastic rotation: near breakaway or stem yielding
                peak = tau if peak_ok is None else min(peak_ok, tau)
                peak_ok = peak
                yield self.j7_cmd(hold_q, -0.7 * tau)    # back off at once
                for _ in range(3):                       # rock below the level that showed the anomaly
                    yield from self.ramp(hold_q, -0.7 * peak, 0.6 * peak, 2.0)
                    yield from self.ramp(hold_q, 0.6 * peak, -0.9 * peak, 2.0)
                    rocks += 1
                    if s.fail: return
                yield from self.ramp(hold_q, -0.9 * peak, 0.0, 1.0)
                for _ in range(5):
                    yield self.j7_cmd(hold_q, 0.0)
                q0 = np.mean([meas() for _ in range(3)])  # re-zero at the stem's (possibly offset) rest angle
                tau, rate = 0.0, 1.0
                k_hat, pts = None, []
                q_last = q0
                if rocks > 60: break
                continue
        self.log.append((f"{c}_sensor", rocks, round(s.t - t0, 1)))
        # running: same velocity loop as the reference but torque capped at the level last reached without anomaly
        cap_t = 20.0
        j7 = s.arm_v[6]
        while st["state"] == "seated" and s.t - t0 < 500:
            w = -s.d.qvel[j7]
            tl = float(np.clip(1.0 + 3.0 * (2.0 - w), 0, 8.0))
            yield self.j7_cmd(hold_q, -tl)
            if s.fail: return
        for _ in range(5):
            yield self.j7_cmd(hold_q, 0.0)


def one(args):
    seed, noise = args
    p = S.draw_client(np.random.default_rng(1000 + seed))
    s = S.Sim(p, seed)
    r = SensorRef(s); r.noise = noise
    ok, why = r.run()
    return dict(seed=seed, ok=ok, why=why, phase=r.phase, co=(round(p["co"]["tau_b"], 1), round(p["co"]["tau_y"], 1)),
                ci=(round(p["ci"]["tau_b"], 1), round(p["ci"]["tau_y"], 1)),
                dmg=(round(s.cap["co"]["dmg"], 3), round(s.cap["ci"]["dmg"], 3)),
                log=[str(x) for x in r.log if "sensor" in str(x)])


if __name__ == "__main__":
    n = int(sys.argv[1]); noise = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    with Pool(4) as pool:
        res = pool.map(one, [(k, noise) for k in range(n)])
    for r in res: print(json.dumps(r))
    print(f"SUMMARY sensor_cap noise={noise}: {sum(r['ok'] for r in res)}/{len(res)}")

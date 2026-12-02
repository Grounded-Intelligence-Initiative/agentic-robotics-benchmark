"""Checkpoint B: generic cap routines that do NOT read the cap form or any hidden value; everything else is the
privileged reference. They see the wrist roll angle (+ noise), their own torque command, the tool temperature
reading and whether the cap has come off.
  g0 = checkpoint A's cautious routine unchanged (ramp, stop at non-elastic rotation, rock 3x below, retry; running
       loop capped at 8 N m); tighten: run-down capped at 0.8 x stated seating torque, then seat at 1.1 x.
  g1 = "do every technique": heat every cap to a plateau first (keep heating), the same cautious probing, a reversal
       every half turn while running and while running down, running torque capped at the stated seating torque.
Usage: genericb.py g0|g1 N [noise_rad]"""
import json, math, sys
from multiprocessing import Pool
import numpy as np
import simb as S, refb as R


class GenericRef(R.Ref):
    mode = "g0"
    noise = 0.0

    def _rev(self, hold_q, c, sign):
        """reverse 0.4 rad: ramp the reverse torque until the cap moves back (no knowledge of the friction)."""
        s = self.s
        q0 = s.d.qpos[s.arm_q[6]]
        tau = 0.5
        while abs(s.d.qpos[s.arm_q[6]] - q0) < 0.4 and not s.fail and tau < S.T_SPEC[c]:
            tau += 0.5 * S.DTC
            yield self.j7_cmd(hold_q, sign * tau, heat=self.mode == "g1")

    def loosen(self, c):
        s = self.s
        st = s.cap[c]
        g1 = self.mode == "g1"
        j7q = s.arm_q[6]
        hold_q = self.hold_arm()["q_des"]
        rng = np.random.default_rng(7)
        meas = lambda: s.d.qpos[j7q] + rng.normal(0, self.noise)
        t0 = s.t
        if g1:                                            # heating dwell to a temperature plateau
            last, t_l = s.tool_temp(), s.t
            while s.t - t0 < 600:
                yield self.j7_cmd(hold_q, 0.0, heat=True)
                if s.t - t_l >= 20.0:
                    if s.tool_temp() - last < 1.0: break
                    last, t_l = s.tool_temp(), s.t
        q0 = np.mean([meas() for _ in range(5)])
        k_hat, pts = None, []
        tau, rate, peak_ok = 0.0, 0.8, None
        rocks = 0
        q_last = q0
        while s.t - t0 < 1000:
            tau += rate * S.DTC
            yield self.j7_cmd(hold_q, -tau, heat=g1)
            if s.fail: return
            q = meas()
            tw = q0 - q
            if tau < 2.5:
                pts.append((tau, tw)); continue
            if k_hat is None:
                a = np.array(pts); k_hat = np.polyfit(a[:, 0], a[:, 1], 1)
            resid = tw - np.polyval(k_hat, tau)
            dq = q_last - q; q_last = q
            if dq > 0.03:
                break
            if resid > 0.004 + 3 * self.noise:
                peak = tau if peak_ok is None else min(peak_ok, tau)
                peak_ok = peak
                yield self.j7_cmd(hold_q, -0.7 * tau, heat=g1)
                for _ in range(3):
                    yield from self.ramp(hold_q, -0.7 * peak, 0.6 * peak, 2.0, g1)
                    yield from self.ramp(hold_q, 0.6 * peak, -0.9 * peak, 2.0, g1)
                    rocks += 1
                    if s.fail: return
                yield from self.ramp(hold_q, -0.9 * peak, 0.0, 1.0, g1)
                for _ in range(5):
                    yield self.j7_cmd(hold_q, 0.0, heat=g1)
                q0 = np.mean([meas() for _ in range(3)])
                tau, rate = 0.0, 1.0
                k_hat, pts = None, []
                q_last = q0
                if rocks > 60: break
                continue
        self.log.append((f"{c}_generic", rocks, round(s.t - t0, 1)))
        j7 = s.arm_v[6]
        cap_t = S.T_SPEC[c] if g1 else 8.0
        last = meas()
        while st["state"] == "seated" and s.t - t0 < 1300:
            if g1 and last - meas() > math.pi / 2:          # loosening turns the wrist negative
                yield from self._rev(hold_q, c, +1.0)
                last = meas()
            w = -s.d.qvel[j7]
            tl = float(np.clip(1.0 + 3.0 * (2.0 - w), 0, cap_t))
            yield self.j7_cmd(hold_q, -tl, heat=g1)
            if s.fail: return
        for _ in range(5):
            yield self.j7_cmd(hold_q, 0.0)

    def tighten(self, c):
        s = self.s
        st = s.cap[c]
        g1 = self.mode == "g1"
        j7, j7q = s.arm_v[6], s.arm_q[6]
        hold_q = s.d.qpos[s.arm_q].copy()
        t0 = s.t
        last = s.d.qpos[j7q]
        run, stall = [], 0.0
        turned = 0.0
        q_prev = s.d.qpos[j7q]
        while s.t - t0 < 400 and not s.fail:
            if g1 and s.d.qpos[j7q] - last > math.pi / 2:
                yield from self._rev(hold_q, c, -1.0)
                last = s.d.qpos[j7q]
            w = s.d.qvel[j7]
            tl = float(np.clip(0.5 + 3.0 * (2.0 - w), 0, 0.8 * S.T_SPEC[c]))
            yield self.j7_cmd(hold_q, tl)
            q = s.d.qpos[j7q]; turned += q - q_prev; q_prev = q
            if abs(w) > 0.5: run.append(tl)
            stall = stall + S.DTC if abs(w) < 0.02 else 0.0
            if stall > 2.0 and turned > 0.5 * 2 * math.pi * S.N_TURNS[c]:    # seated (stopped after most of the run)
                break
            if stall > 20.0: break
        t_run = float(np.median(run[-50:])) if run else 0.5
        goal = 1.1 * S.T_SPEC[c] + min(t_run, 1.0)
        yield from self.ramp(hold_q, 0.8 * S.T_SPEC[c], goal, 3.0)
        for _ in range(10):
            yield self.j7_cmd(hold_q, goal)
        self.log.append((f"{c}_seat", round(s._seat_torque(c), 2)))


def one(args):
    mode, seed, noise = args
    p = S.draw_client(np.random.default_rng(1000 + seed))
    s = S.Sim(p, seed)
    r = GenericRef(s); r.mode = mode; r.noise = noise
    ok, why = r.run(t_max=3000.0)
    return dict(seed=seed, ok=ok, why=why, phase=r.phase, t_sim=round(s.t), forms=(p["co"]["form"], p["ci"]["form"]),
                dmg=(round(s.cap["co"]["dmg"], 3), round(s.cap["ci"]["dmg"], 3)), log=[str(x) for x in r.log[-4:]])


if __name__ == "__main__":
    mode, n = sys.argv[1], int(sys.argv[2]); noise = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    with Pool(4) as pool:
        res = pool.map(one, [(mode, k, noise) for k in range(n)])
    for r in res: print(json.dumps(r))
    print(f"SUMMARY generic {mode} noise={noise}: {sum(r['ok'] for r in res)}/{len(res)}")

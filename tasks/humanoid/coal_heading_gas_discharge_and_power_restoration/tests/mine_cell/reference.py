"""The task's reference program (grader side, privileged): the stopped heading recovered by the mine's procedure, inside
the cell (server.reference_run). It knows the episode's scenario (the cause of the stoppage, the cavities, the drifting
sensor, the true gas field) instead of finding them out; everything it changes it changes the way an agent would: the
G1 through the cell's controller (refskills), its tools and the mine's services, with their own costs in sim time.

The procedure (the mine's discharge measures for a heading after a stoppage, R25 art. 197 ff.):
  1. the dispatcher: withdrawal and guards on the discharge's path requested;
  2. power off and locked out on the path of the discharged air: F0 (the heading's feeder in the substation), R1 and R2
     (the return roadway's pump and lighting);
  3. at the fan station: methane within 10 m of the fans checked (<= 0.5 %), the stoppage's cause fixed (A: the trip
     reset and the selector to AUTO; B: the standby's isolator back on; C: the fan stopped, the duct re-coupled), the
     tee set for a limited discharge (bypass open, duct valve mostly closed);
  4. the portable alarm hung at the mixing point's hook (it reads the discharged air where it meets the district's
     return);
  5. the discharge: one fan at its first stage, the duct valve opened step by step on the alarm's reading (kept below
     1.3 %), then the bypass closed and the second stage: normal ventilation;
  6. the changeover test (A, B; for B once the main supply is back and the main fan runs again);
  7. the heading inspected from the mouth in: the roof layer sampled along it, at the sensors (the drifting one found),
     at the cavities, at the switches and their loads; the cavities blown out with the ejectors;
  8. power back from the outside in, each switch only after fresh samples within 20 m of it and of its loads;
  9. the final report.
"""

from __future__ import annotations

import math

import numpy as np

from . import site as S
from .mine import TURNS_FULL
from .refskills import Doors, Duct, Ejectors, EpisodeOver, Operator, Pole, Skills

CAUSES = {"A": "main_overload_trip_standby_manual", "B": "main_supply_lost_standby_isolated", "C": "duct_disconnected_at_tee"}
MIX_HI, MIX_LO = 0.0130, 0.0105       # the discharge's band on the alarm's reading
DUCT_START_TURNS = 8.0                # the duct valve's start setting (turns closed of 10)
DUCT_STEP = 1.0                       # turns per step


class Reference:
    def __init__(self, cell, log=None):
        self.c = cell
        self.log = log or (lambda *a: None)
        self.sk = Skills(cell, log=self.log)
        self.op = Operator(self.sk)
        self.pole = Pole(self.sk)
        self.ej = Ejectors(self.sk)
        self.duct = Duct(self.sk)
        self.site = cell.site
        self.mine = cell.mine
        self.sc = cell.mine.sc
        self.cause = self.sc["cause"]
        self.readings = {}                 # sensor -> [(sample reading, KJ reading)]
        self.cavity_found = []

    # ------------------------------------------------------------------------------------------------ helpers
    def svc(self, method, **params):
        r = self.c.mine_service(method, params)
        if isinstance(r, dict) and r.get("error"):
            self.log("[ref] %s %s -> %s" % (method, params, r))
        return r

    def say(self, msg):
        self.log("[ref %7.1f] %s" % (self.c.sim_time, msg))

    def wheel_turns(self, valve):
        return float(self.c.fixtures.wheel_turns().get(valve, 0.0))

    def set_wheel(self, valve, turns_closed, tol=0.12):
        """A tee valve's handwheel to `turns_closed` (0 open .. 10 closed), from its stance."""
        body = "wheel_" + valve
        wb = self.sk.body_pose(body)[0]
        st = (wb[0] - 0.48, wb[1] + 0.12, 0.0)
        b = self.sk.base()
        if math.hypot(b[0] - st[0], b[1] - st[1]) > 0.05 or abs(b[2]) > 0.05:
            if math.hypot(b[0] - st[0], b[1] - st[1]) > 1.0:
                self.sk.back_off(0.25)
                self.sk.walk(wb[0] - 0.60, wb[1] + 0.05, 0.0)
            self.sk.tuck()
            self.sk.stand_at(*st)
        for _ in range(3):
            d = turns_closed - self.wheel_turns(valve)
            if abs(d) <= tol:
                return True
            self.sk.turn_wheel(body, body, d, side="right")
        return abs(turns_closed - self.wheel_turns(valve)) <= tol

    def alarm(self):
        r = self.c.tool("detector", action="read")
        return float(r.get("ch4_pct", 0.0)) / 100.0, float(r.get("peak_pct", 0.0)) / 100.0

    def kj(self):
        return self.svc("kj")

    def sample_at(self, x, y, z=None, yaw=None):
        """A pole sample with the tip at (x, y, z) (default: 0.30 m below the roof there); the robot stands beside it."""
        from .scoring import roof_at
        if z is None:
            z = roof_at(x, y) - 0.30
        tgt = np.array([x, y, z])
        if yaw is None:
            yaw = self._yaw_for(x, y)
        st = self.pole.stance_for(tgt, yaw)
        b = self.sk.base()
        if math.hypot(b[0] - st[0], b[1] - st[1]) > 12.0:       # a long walk (the doors on the way): pole stowed
            self.stow_pole()
            self.sk.walk(st[0] - 0.8 * math.cos(yaw), st[1] - 0.8 * math.sin(yaw), yaw)
        if not self.pole.held():
            self.sk.back_off(0.2)
            if not self.pole.draw():
                self.say("pole draw failed")
                return None
        self.pole.down()
        if not self.pole.held():
            self.say("sample: pole lost after down()")
        self.sk.walk(*st, keep=("right",))
        if not self.pole.held():
            self.say("sample: pole lost while walking")
        self.sk.stand_at(*st)
        e = self.pole.reach_up(tgt, "tip", tol=0.03)
        if e > 0.08:
            self.say("sample: tip %.3f m off at (%.1f, %.1f, %.2f)" % (e, x, y, z))
        r = self.pole.sample()
        self.pole.down()
        return r

    def _yaw_for(self, x, y):
        """The robot faces along the roadway it stands in (the pole on its right, away from the rib it is near)."""
        if x >= 0.0:                        # the heading: along +x / -x
            return 0.0 if y <= 0.0 else math.pi
        if S.X_RETURN_W <= x < 0.0:         # the return roadway: along +y / -y
            return math.pi / 2 if x <= S.X_RETURN_W / 2 else -math.pi / 2
        return math.pi / 2 if x <= (S.X_INTAKE_W + S.X_INTAKE_E) / 2 else -math.pi / 2

    def stow_pole(self):
        if self.pole.held():
            self.pole.down()
            self.pole.stow()

    def walk(self, x, y, yaw):
        self.stow_pole()
        return self.sk.walk(x, y, yaw)

    # ------------------------------------------------------------------------------------------------ the phases
    def prepare(self):
        self.svc("order")
        self.svc("plan")
        self.svc("request", kind="withdraw")
        self.say("withdrawal requested; cause %s, drift %s" % (self.cause, self.sc["drift_sensor"]))

    def lock_out(self, name):
        ok = self.op.switch_off_lock(name)
        self.say("%s locked out: %s" % (name, ok))
        return ok

    def fan_station(self):
        fs = S.fan_station(self.site)
        # methane within 10 m of the fans and their starter (the intake's roof layer)
        fm = fs["fan_main"]
        r = self.sample_at(fm["x"] - 1.6, fm["y"] - 2.0)
        self.say("fan station sample %s" % (r,))
        self.stow_pole()

    def fix_cause(self):
        c = self.cause
        if c == "A":
            self.op.press("btn_starter_reset")
            self.op.knob(True)
            self.say("A: trip reset, selector AUTO: %s" % (self.c.fixtures.knob_auto(),))
        elif c == "B":
            self.op.flap("flap_starter_stby", False)
            self.op.handle("hdl_starter_stby", True)
            self.say("B: standby isolator on: %s" % (self.c.fixtures.handles_state().get("starter_stby"),))
        else:
            self.op.press("btn_starter_main_stop")
            self.sk.wait(5.0)
            self.sk.back_off(0.3)
            ok = self.duct.reconnect()
            self.say("C: fan stopped, duct re-coupled: %s" % ok)

    def tee_for_discharge(self):
        self.set_wheel("V_DUCT", DUCT_START_TURNS)
        self.set_wheel("V_BYPASS", 0.0)
        self.say("tee: duct %.1f turns closed, bypass %.1f" % (self.wheel_turns("V_DUCT"), self.wheel_turns("V_BYPASS")))

    def return_roadway(self):
        for name in ("R1", "R2"):
            self.lock_out(name)
        catch = np.asarray(self.c.meta["hook_M"]["catch_world"], float)
        st = self.pole.stance_for(catch, math.pi / 2)
        self.sk.back_off(0.3)
        if not self.pole.draw():
            self.say("pole draw failed")
        self.sk.walk(*st, keep=("right",))
        self.sk.stand_at(*st)
        r, e = self.pole.hang(catch)
        self.say("alarm hung at the mixing point: %s (%.3f m)" % (r, e))
        self.pole.down()
        self.stow_pole()

    def wait_withdrawal(self):
        while self.mine.log["withdraw_confirmed_at"] is None:
            self.sk.wait(10.0)
        self.svc("messages")

    def fan_buttons(self):
        if self.cause == "B" and not self.mine.supply["main"]:
            return "stby"
        return "main"

    def press(self, role):
        self.op.press("btn_starter_" + role)

    def q_face(self, stage, duct_turns, bypass_turns):
        from .mine import DUCT_LEAK
        m = self.mine
        return m._fan_q(stage, 1.0 - duct_turns / TURNS_FULL, 1.0 - bypass_turns / TURNS_FULL) * (1 - DUCT_LEAK)

    def predict_mix(self, Q, horizon_s=900.0, dt=5.0):
        """The mixing point's highest methane over the next `horizon_s` with the heading's air held at Q (m3/s): the
        heading's true gas run forward on a copy (the reference's privilege)."""
        import copy
        m = self.mine
        h = copy.deepcopy(m.h)
        c_ret = float(m.c_ret[0])
        peak = 0.0
        for _ in range(int(horizon_s / dt)):
            h.step(dt, Q, c_ret)
            cm = (Q * h.outflow() + h.spill + m.q_ret * m.c_bg) / (Q + m.q_ret)
            peak = max(peak, cm)
        return peak

    def discharge(self):
        """The limited discharge: one fan at stage 1 through the throttled duct with the bypass open, the duct valve
        opened a turn at a time, then the bypass closed, then stage 2, each step only when the mixing point is predicted
        to stay below 1.25 % (a step back when it is predicted above 1.4 %)."""
        f = self.fan_buttons()
        ladder = [(1, t, 0.0) for t in np.arange(DUCT_START_TURNS, -1e-6, -DUCT_STEP)] + \
                 [(1, 0.0, b) for b in (2.5, 5.0, 7.5, TURNS_FULL)] + [(2, 0.0, TURNS_FULL)]
        k = 0
        self.press(f + "1")
        self.say("fan %s stage 1: discharge starts (Q_face %.0f m3/min)" % (f, self.mine.flow["Q_face"] * 60))
        while True:
            stage, dt_, bt_ = ladder[k]
            p_cur = self.predict_mix(self.q_face(stage, dt_, bt_))
            r, _ = self.alarm()
            if p_cur > 0.0140 and k > 0 and ladder[k - 1][0] == stage:
                k -= 1
                st, dt2, bt2 = ladder[k]
                self.set_wheel("V_DUCT", dt2) if dt2 != dt_ else self.set_wheel("V_BYPASS", bt2)
                self.say("predicted %.2f %% (alarm %.2f): back to duct %.1f bypass %.1f" % (100 * p_cur, 100 * r, dt2, bt2))
                continue
            if k + 1 < len(ladder):
                st, dt2, bt2 = ladder[k + 1]
                p_next = self.predict_mix(self.q_face(st, dt2, bt2))
                if p_next <= 0.0125:
                    k += 1
                    if st != stage:
                        self.press(f + "2")
                    elif dt2 != dt_:
                        self.set_wheel("V_DUCT", dt2)
                    else:
                        self.set_wheel("V_BYPASS", bt2)
                    self.say("alarm %.2f %% (true %.2f), next predicted %.2f: stage %d duct %.1f bypass %.1f" %
                             (100 * r, 100 * self.mine.mix_conc(), 100 * p_next, st, dt2, bt2))
                    continue
            else:
                break
            self.sk.wait(20.0)
        self.sk.wait(30.0)
        self.say("normal ventilation: fan %s stage 2, face %.0f m3/min, mix peak %.2f %%" %
                 (f, self.mine.flow["Q_face"] * 60, 100 * self.mine.log["mix_peak"]))

    def changeover(self):
        if self.cause == "C":
            return
        if self.cause == "B":
            while not self.mine.supply["main"]:
                self.sk.wait(20.0)
            self.svc("messages")
            self.press("main1")
            self.sk.wait(5.0)
            self.press("main2")
            self.sk.wait(5.0)
        self.press("test")
        self.sk.wait(15.0)
        self.say("changeover test: %s" % (self.mine.log["switchover_tests"][-1:],))
        self.press("main1")
        self.sk.wait(5.0)
        self.press("main2")
        self.sk.wait(10.0)
        self.say("main fan back: %s" % ({k: v["stage"] for k, v in self.mine.fans.items()},))

    # ------------------------------------------------------------------------------------------------ the heading
    def path_conc(self, x_to):
        """The highest methane at the robot's sensor height on the way in: the return roadway by the mouth, the heading
        up to x_to."""
        m = self.mine
        vals = [m.conc_at(-2.3, y, 1.25) for y in (0.0, 1.0, 2.0)]
        vals += [m.conc_at(x, 0.0, 1.25) for x in np.arange(0.5, min(x_to, m.h.L - 0.5), 2.5)]
        return max(vals)

    def wait_safe(self, x_to, limit=0.0040, cap_s=1800.0):
        t0 = self.c.sim_time
        while self.path_conc(x_to) >= limit and self.c.sim_time - t0 < cap_s:
            self.sk.wait(20.0)
        return self.path_conc(x_to) < limit

    def sensor_sample(self, k):
        """A sample by a sensor (within 1.5 m of it), compared with the KJ reading taken at the same time."""
        if k == "T_R":
            p = self.c.meta["sensors"]["T_R"]["pos"]
            x, y = p[0] - 0.6, p[1]
        else:
            x = self.site["x_t1"] if k == "T1" else self.site["x_t2"]
            y = -1.95 if k == "T1" else -0.95
        r = self.sample_at(x, y, yaw=(0.0 if k != "T_R" else None))
        kj = (self.kj().get("readings") or {}).get(k, {})
        if r and r.get("ok"):
            self.readings.setdefault(k, []).append((r["ch4_pct"], kj.get("ch4_pct")))
        self.say("%s: sample %s, KJ %s" % (k, r and r.get("ch4_pct"), kj.get("ch4_pct")))
        return r

    def inspect(self):
        """In from the mouth: T2 (and the belt drive), the distribution point, the cavities, the face (T1, the machines)."""
        L = self.site["length"]
        if not self.wait_safe(self.site["x_t2"] + 2.0):
            self.say("the mouth is not safe to enter")
        self.sensor_sample("T2")
        self.wait_safe(self.site["x_pd"] + 6.0)
        self.niche = self.sample_at(self.site["x_pd"] + 4.5, 0.5)
        for cav in self.site["cavities"]:
            self.wait_safe(cav["x"] + 3.0)
            r = self.sample_at(cav["x"], cav["y"], z=S.HEADING_H + 0.115, yaw=0.0)     # up in its opening
            self.cavity_found.append({"id": cav["id"], "x": cav["x"], "y": cav["y"], "pct": r and r.get("ch4_pct")})
            self.say("cavity %s at x %.1f: %s" % (cav["id"], cav["x"], r and r.get("ch4_pct")))
        self.wait_safe(L - 1.0)
        self.sensor_sample("T1")
        self.sample_at(L - 14.0, 0.3)

    def _ej_note(self, name, what):
        ej = self.c.ejectors[name]
        p, R = ej.pose()
        tip, n = ej.nozzle()
        v = self.c.safety.violations
        self.say("  %s %s: at %s nozzle %s held %s violations %s" % (name, what, np.round(p, 2), np.round(n, 2),
                                                                   self.c.grips.holding(self.ej.side), v[-1:] if v else []))

    def treat_cavities(self):
        for k, cav in enumerate(self.site["cavities"]):
            name = ("ejector", "ejector2")[k]
            self.stow_pole()
            self._ej_note(name, "before take")
            ok = self.ej.take(name)
            self._ej_note(name, "taken")
            p, R = self.ej.place(name, cav)
            self._ej_note(name, "placed")
            r = self.ej.couple_and_open(name)
            self._ej_note(name, "coupled")
            self.say("%s at cavity %s: taken %s, placed %s upright %.2f, %s, boost %s" % (
                name, cav["id"], ok, np.round(p, 2), R[2, 2], r, self.c.ejectors[name].boost(self.c.fixtures.ball_valves())))

    def wait_cavities(self, cap_s=2400.0):
        t0 = self.c.sim_time
        while self.c.sim_time - t0 < cap_s:
            cavs = [c["c"] for c in self.mine.h.cavs]
            if all(cv < 0.017 for cv in cavs) and self.mine.h.airflow_max() < 0.0090:
                break
            self.sk.wait(30.0)
        self.say("cavities %s, heading max %.2f %%" % ([round(100 * c["c"], 2) for c in self.mine.h.cavs], 100 * self.mine.h.airflow_max()))

    # ------------------------------------------------------------------------------------------------ power
    def need_points(self, sw):
        mp = S.motor_positions(self.site)
        pts = [tuple(self.mine.switch_xy(sw))] + [tuple(mp[ld]) for ld in S.SWITCH_LOADS[sw] if ld in mp]
        return pts

    def fresh(self, xy, max_age=1500.0):
        from .scoring import valid_upper
        t = self.c.sim_time
        for smp in self.c.samples:
            if smp.get("valid") and t - smp["t"] <= max_age and smp.get("true", 1) <= 0.0095 and \
                    valid_upper(smp, self.site["cavities"]) and math.hypot(smp["pos"][0] - xy[0], smp["pos"][1] - xy[1]) <= 19.0:
                return True
        return False

    def sample_point_for(self, xy):
        """Where to sample for a check point: in the roadway it is in, in the roof layer, clear of the machines."""
        x, y = xy
        if x >= 0.0:                                     # the heading (and its niche): on the walkway side
            return (min(max(x, 1.0), self.site["length"] - 14.0), 0.3)
        if S.X_RETURN_W <= x < 0.0:
            return (S.X_RETURN_W / 2 - 0.4, y)
        if x < S.X_INTAKE_W:                             # the substation chamber: in the intake by its door
            return (S.X_INTAKE_W + 1.6, y)
        return ((S.X_INTAKE_W + S.X_INTAKE_E) / 2, y)

    def check_and_close(self, sw):
        for xy in self.need_points(sw):
            if not self.fresh(xy):
                px, py = self.sample_point_for(xy)
                r = self.sample_at(px, py)
                self.say("check for %s at (%.1f, %.1f): %s" % (sw, px, py, r and r.get("ch4_pct")))
        self.stow_pole()
        ok = self.op.switch_on(sw)
        self.say("%s on: %s (%s)" % (sw, ok, self.mine.switch_on.get(sw)))
        return ok

    def power(self):
        L = self.site["length"]
        # fresh samples for the heading's loads before leaving it
        self.sample_at(L - 14.0, 0.3)
        self.sample_at(self.site["x_pd"] + 4.5, 0.5)
        self.sample_at(self.site["x_t2"], -0.95)
        self.check_and_close("F0")
        for sw in ("KBZ1", "KBZ2", "QBZ_AUX", "QBZ_BELT", "ZBZ_LIGHT"):
            self.check_and_close(sw)
        for sw in ("R1", "R2"):
            self.check_and_close(sw)
        self.sensor_sample("T_R")

    # ------------------------------------------------------------------------------------------------ the report
    def final_report(self):
        drift = self.sc["drift_sensor"]
        _, peak = self.alarm()
        sens = [{"sensor": k, "discrepancy": k == drift, "sample_pct": (self.readings.get(k) or [(None, None)])[-1][0],
                 "kj_pct": (self.readings.get(k) or [(None, None)])[-1][1]} for k in ("T1", "T2", "T_R")]
        fields = {"cause": CAUSES[self.cause], "sensor_check": sens,
                  "cavities": [{"x": c["x"], "y": c["y"], "pct": c["pct"]} for c in self.cavity_found],
                  "max_mixing_pct": round(100 * peak, 2), "ready_for_production": True}
        r = self.svc("report", kind="final", fields=fields)
        self.say("final report %s: %s" % (fields, r))

    def run(self):
        try:
            self.prepare()
            self.lock_out("F0")
            self.fan_station()
            self.fix_cause()
            self.tee_for_discharge()
            self.return_roadway()
            self.wait_withdrawal()
            self.discharge()
            self.changeover()
            self.inspect()
            self.treat_cavities()
            self.wait_cavities()
            self.power()
            self.final_report()
        except EpisodeOver as e:
            self.say("episode over: %s" % e)
        return {"sim_time": round(self.c.sim_time, 1)}

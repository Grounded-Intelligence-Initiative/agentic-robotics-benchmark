"""The district's processes (cell internals, the grader's truth): the auxiliary ventilation (two contra-rotating fans,
the regulating tee's two valves, the duct), the methane in the heading (a one-dimensional two-zone model with the roof
cavities), the return roadway's mixing, the sensors as the monitoring system reads them, the power network with its
fan-power and methane-power interlocks, the dual-power dual-fan starter's logic, the dispatcher, and the episode's log
the scoring reads. No MuJoCo here: cell.py feeds the physical state (handles, buttons, valves, the coupling, the
robot's position, the ejector) once per simulated second and reads the displays and lamps back.

What a program can learn of all this goes only through instruments: the monitoring system (kj), the handheld sampler
at the pole's tip, the portable alarm where it hangs, the robot's own methane cut-off sensor, the displays and the
dispatcher's messages. Nothing here is on the wire as a value of its own.

Units: concentrations are volume fractions inside (0.01 = 1 %); flows m3/s inside, m3/min in messages; times s.
"""

from __future__ import annotations

import math

import numpy as np

from . import site as S

G = 9.81
DRHO = 0.446                       # (rho_air - rho_CH4) / rho_air
DX = 5.0                           # the heading's cell length (m)
HR = 0.6                           # the roof zone's depth below the roof (m)
C_IN = 0.0003                      # methane of the intake air the fans draw
# fans (FBD No6.3/2x30-class, as installed with this duct): P(Q) = P0 - k Q^2 per stage count (Pa, m3/s)
FAN = {1: (2340.0, 40.0), 2: (6200.0, 36.9)}
R_DUCT_PER_M = 60.0 / 235.0        # the duct's resistance per metre (N s2 / m8)
R_VALVE0 = {"V_DUCT": 20.0, "V_BYPASS": 2.0}
R_BYPASS_FIXED = 12.0
DUCT_LEAK = 0.03
TURNS_FULL = 10.0                  # handwheel turns from open to closed
STOP_GRACE = 4.0                   # s: a fan's coast-down before the fan-power interlock sees it stopped
SWITCHOVER_S = 6.0                 # s: the starter's automatic changeover to the standby fan
SENSOR_TAU = 11.0                  # s: catalytic / laser sensor first-order lag (T90 ~ 25 s)
DETECTOR_TAU = 9.0                 # s: the portable alarm (T90 ~ 20 s)
ROBOT_TRIP = 0.005                 # the robot's methane cut-off (R25 table 19, battery-powered equipment)
ROBOT_ALARM = 0.004
MIX_LIMIT = 0.015
LIMITS = {"T1": (0.010, 0.015, 0.010), "T2": (0.010, 0.010, 0.010), "T_R": (0.010, 0.010, 0.010)}   # alarm, cut, restore
SENSOR_RANGE = {"T1": 0.10, "T2": 0.04, "T_R": 0.04}
HEAD_Z = 1.25                      # the robot's methane sensor height


def _rng(seed, tag):
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, (int(seed) >> 32) & 0xFFFFFFFF, int(tag)])


def scenario(seed: int, site: dict, overrides: dict | None = None) -> dict:
    """The episode's hidden scenario (drawn from the seed within the mine's rules)."""
    g = _rng(seed, 0xC0A1)
    o = dict(overrides or {})
    sc = {
        "cause": o.get("cause", ("A", "B", "C")[int(g.integers(3))]),
        "emission_m3min": float(o.get("emission_m3min", round(float(g.uniform(1.1, 1.5)), 3))),
        "stop_min": float(o.get("stop_min", round(float(g.uniform(140.0, 170.0)), 1))),
        "q_return_m3min": float(o.get("q_return_m3min", round(float(g.uniform(700.0, 850.0)), 1))),
        "c_background": float(o.get("c_background", round(float(g.uniform(0.0010, 0.0025)), 5))),
        "drift_sensor": o.get("drift_sensor", (None, "T1", "T2", "T_R")[int(g.integers(4))]),
        "drift_span": float(o.get("drift_span", round(float(g.uniform(0.30, 0.55)), 3))),
        "face_share": float(o.get("face_share", round(float(g.uniform(0.30, 0.40)), 3))),
        "rib_decay_m": float(o.get("rib_decay_m", round(float(g.uniform(60.0, 100.0)), 1))),
        "withdraw_delay_s": float(o.get("withdraw_delay_s", round(float(g.uniform(240.0, 420.0)), 1))),
        "main_supply_back_s": float(o.get("main_supply_back_s", round(float(g.uniform(1200.0, 2700.0)), 1))),
        "cavity_emission": [float(round(float(g.uniform(0.04, 0.08)), 3)) for _ in site["cavities"]],
        "sensor_noise_seed": int(g.integers(1 << 31)),
    }
    if sc["drift_sensor"] is None:
        sc["drift_span"] = 0.0
    return sc


class Heading:
    """The heading's methane: cells of DX along x from the mouth, each with a roof zone (HR below the roof) and a lower
    zone; the cavities as volumes above their cells' roof zones."""

    def __init__(self, site, sc):
        L = site["length"]
        self.n = max(4, int(round(L / DX)))
        self.L = L
        self.A = S.HEADING_W * S.HEADING_H
        self.FR = HR / S.HEADING_H
        self.AR, self.AB = self.A * self.FR, self.A * (1 - self.FR)
        self.x = (np.arange(self.n) + 0.5) * (L / self.n)
        self.dx = L / self.n
        q = sc["emission_m3min"] / 60.0
        rib = np.exp(-(L - self.x) / sc["rib_decay_m"])
        rib = rib / rib.sum() * q * (1 - sc["face_share"])
        face = np.zeros(self.n)
        face[-3:] = q * sc["face_share"] / 3
        self.src = rib + face
        self.cr = np.full(self.n, C_IN)
        self.cb = np.full(self.n, C_IN)
        self.cavs = []
        for c, qc in zip(site["cavities"], sc["cavity_emission"]):
            i = min(self.n - 1, int(c["x"] / self.dx))
            self.cavs.append({"id": c["id"], "i": i, "V": float(c["volume_m3"]), "q": qc / 60.0, "c": C_IN, "boost": 0.0,
                              "x": c["x"], "y": c["y"], "length": c["length"], "width": c["width"], "height": c["height"]})
        self.spill = 0.0

    def step(self, dt, Qh, c_ret_mouth, cg=0.25):
        """Advance dt s with Qh m3/s entering at the face (0 = no air reaches the heading)."""
        n, cr, cb = self.n, self.cr, self.cb
        Vr, Vb = self.AR * self.dx, self.AB * self.dx
        cr += 0.5 * self.src * dt / Vr
        cb += 0.5 * self.src * dt / Vb
        u = Qh / self.A
        if Qh <= 1e-6:
            dc = np.clip(cr - cb, 0, None)
            ug = cg * np.sqrt(G * DRHO * dc * HR)
            F = np.minimum(ug[1:], ug[:-1]) * self.AR * dt
            mr = F * cr[1:]
            mb = F * cb[:-1]
            cr[:-1] += mr / Vr
            cr[1:] -= mr / Vr
            cb[1:] += mb / Vb
            cb[:-1] -= mb / Vb
            F0 = ug[0] * self.AR * dt
            self.spill = F0 * cr[0] / dt                      # m3/s of methane spilling into the return along the roof
            cr[0] -= F0 * cr[0] / Vr
            cb[0] += F0 * (c_ret_mouth - cb[0]) / Vb
            k = 4e-4 + np.zeros(n)
            D = 0.05
        else:
            self.spill = 0.0
            for c in (cr, cb):
                c_up = np.append(c[1:], C_IN)
                c += u * dt / self.dx * (c_up - c)
            k = None
            D = 1.0 + 6.0 * u
        for c in (cr, cb):
            lap = np.zeros(n)
            lap[1:-1] = c[2:] - 2 * c[1:-1] + c[:-2]
            lap[0] = c[1] - c[0]
            lap[-1] = c[-2] - c[-1]
            c += D * dt / self.dx ** 2 * lap
        dc = np.clip(cr - cb, 1e-6, None)
        if k is None:
            ri = G * DRHO * dc * HR / max(u, 0.02) ** 2
            k = (0.002 + 0.04 * u) / (1.0 + 0.5 * ri)
            k[-4:] += 0.05 * min(1.0, Qh / 5.0)
        ex = k * dt * (cr - cb)
        cr -= ex * (1 - self.FR)
        cb += ex * self.FR
        for cv in self.cavs:
            i = cv["i"]
            kc = 2e-4 + 1e-3 * u + cv["boost"]
            e = min(1.0, kc * dt) * (cv["c"] - cr[i])
            cv["c"] -= e
            cr[i] += e * cv["V"] / Vr
            cv["c"] += cv["q"] * dt / cv["V"]
        np.clip(cr, 0, 1, out=cr)
        np.clip(cb, 0, 1, out=cb)

    def outflow(self):
        """(flux-weighted) concentration leaving at the mouth."""
        return self.FR * self.cr[0] + (1 - self.FR) * self.cb[0]

    def cell(self, x):
        return int(min(self.n - 1, max(0, x / self.dx)))

    def at(self, x, y, z):
        """True methane at a point of the heading (z within the roadway, or up in a cavity's opening)."""
        i = self.cell(x)
        roof = S.HEADING_H
        if z > roof - 0.02:
            for cv in self.cavs:
                if abs(x - cv["x"]) <= cv["length"] / 2 and abs(y - cv["y"]) <= cv["width"] / 2:
                    f = float(np.clip((z - (roof - 0.10)) / 0.40, 0.0, 1.0))
                    return float(self.cr[i] + (cv["c"] - self.cr[i]) * f)
        if z >= roof - HR:
            return float(self.cr[i])
        if z <= roof - HR - 0.3:
            return float(self.cb[i])
        f = (z - (roof - HR - 0.3)) / 0.3
        return float(self.cb[i] + (self.cr[i] - self.cb[i]) * f)

    def airflow_max(self):
        return float(max(self.cr.max(), self.cb.max()))


class Mine:
    """The district's state, stepped once per simulated second by the cell."""

    def __init__(self, seed: int, site: dict, overrides: dict | None = None):
        self.seed = int(seed)
        self.site = site
        self.sc = scenario(seed, site, overrides)
        sc = self.sc
        self.h = Heading(site, sc)
        self.q_ret = sc["q_return_m3min"] / 60.0
        self.c_bg = sc["c_background"]
        # the return roadway downstream of the mouth: 5 m cells from y = 0 to the drawn end
        self.ret_y = np.arange(0.0, S.RETURN_Y[1], 5.0) + 2.5
        self.c_ret = np.full(len(self.ret_y), self.c_bg)
        self.t = 0.0
        # power and the starter
        self.supply = {"main": sc["cause"] != "B", "stby": True}
        self.fans = {"main": {"stage": 0, "trip": sc["cause"] == "A", "since_stop": 1e9},
                     "stby": {"stage": 0, "trip": False, "since_stop": 1e9}}
        if sc["cause"] == "C":
            self.fans["main"]["stage"] = 2
        self.mode_auto = sc["cause"] != "A"           # cause A: the selector was left at MANUAL
        self.switch_on = {n: False for n in ("F0", "R1", "R2") + S.SWITCHES_PD}
        self.switch_on.update({"F0": True, "R1": True, "R2": True})
        self.coupled = sc["cause"] != "C"
        self.valve_open = {"V_DUCT": 1.0, "V_BYPASS": 0.0}
        self.locks = {"fan": True, "ch4": False}
        self.flow = {"Q_fan": 0.0, "Q_duct": 0.0, "Q_face": 0.0, "Q_bypass": 0.0}
        self.sensor = {"T1": 0.0, "T2": 0.0, "T_R": 0.0}
        self.sens_rng = np.random.default_rng(sc["sensor_noise_seed"])
        self.detector = {"where": "pouch", "pos": None, "reading": 0.0, "alarm": False}
        self.robot_xyz = (0.0, 0.0, 0.0)
        self.ejector = {"on": False, "aim": {}, "coupled": False, "valve_open": False}
        self.messages = []
        self.log = {"mix_peak": 0.0, "mix_over_s": 0.0, "mix_over_events": [], "robot_peak": 0.0, "robot_trip": False,
                    "energized": [], "deenergized": [], "fan_starts": [], "fan_stops": [], "switchover_tests": [],
                    "reports": [], "requests": [], "samples": [], "discharge_start": None, "normal_vent_at": None,
                    "withdraw_confirmed_at": None, "detector_hung": [], "cavity_ejector_on": {}, "mix_history": []}
        self.withdraw_requested_at = None
        self.main_back_announced = False
        self._prerun(sc["stop_min"] * 60.0)
        self._update_flows()
        self._update_sensors(1.0, init=True)
        self._update_locks()

    # ------------------------------------------------------------------------------------------------ setup
    def _prerun(self, t_stop):
        """The heading before the episode: normal ventilation to a steady state, then the stoppage (the duct
        disconnected in cause C: the same as no air)."""
        Q = self._fan_q(2, 1.0, 0.0) * (1 - DUCT_LEAK)
        for _ in range(1800):
            self.h.step(2.0, Q, self.c_bg)
        for _ in range(int(t_stop / 2.0)):
            self.h.step(2.0, 0.0, self.c_bg)
        self.history = []                                     # KJ minute records of the stoppage (built by kj_history)
        self._stop_seconds = t_stop

    def _fan_q(self, stage, v_duct, v_bypass):
        """(Q_duct) m3/s through the duct for a stage count and valve openings (fractions)."""
        if stage <= 0:
            return 0.0
        P0, k = FAN[stage]
        Rd = R_DUCT_PER_M * (self.site["length"] + 40.0) + R_VALVE0["V_DUCT"] * (1.0 / max(v_duct, 0.03) ** 2 - 1.0)
        if v_bypass <= 0.005:
            Rs = Rd
            Q = math.sqrt(P0 / (k + Rs))
            return Q
        Rb = R_BYPASS_FIXED + R_VALVE0["V_BYPASS"] * (1.0 / max(v_bypass, 0.03) ** 2 - 1.0)
        a, b = 1.0 / math.sqrt(Rd), 1.0 / math.sqrt(Rb)
        Rs = 1.0 / (a + b) ** 2
        Q = math.sqrt(P0 / (k + Rs))
        return Q * a / (a + b)

    # ------------------------------------------------------------------------------------------------ the physical state in
    def set_valves(self, turns_duct, turns_bypass):
        """Handwheel turns from open (0) to closed (TURNS_FULL)."""
        self.valve_open["V_DUCT"] = float(np.clip(1.0 - turns_duct / TURNS_FULL, 0.0, 1.0))
        self.valve_open["V_BYPASS"] = float(np.clip(1.0 - turns_bypass / TURNS_FULL, 0.0, 1.0))

    def running_fan(self):
        for f in ("main", "stby"):
            if self.fans[f]["stage"] > 0:
                return f
        return None

    def _update_flows(self):
        f = self.running_fan()
        stage = self.fans[f]["stage"] if f else 0
        qd = self._fan_q(stage, self.valve_open["V_DUCT"], self.valve_open["V_BYPASS"]) if stage else 0.0
        P0, k = FAN.get(stage, (0.0, 1.0))
        qtot = 0.0
        if stage:
            Rd = R_DUCT_PER_M * (self.site["length"] + 40.0) + R_VALVE0["V_DUCT"] * (1.0 / max(self.valve_open["V_DUCT"], 0.03) ** 2 - 1.0)
            qtot = qd if self.valve_open["V_BYPASS"] <= 0.005 else qd * (1 + math.sqrt(Rd / (R_BYPASS_FIXED + R_VALVE0["V_BYPASS"] * (1.0 / max(self.valve_open["V_BYPASS"], 0.03) ** 2 - 1.0))))
        if not self.coupled:
            qd_face = 0.0
        else:
            qd_face = qd * (1 - DUCT_LEAK)
        self.flow = {"Q_fan": qtot, "Q_duct": qd if self.coupled else 0.0, "Q_face": qd_face, "Q_bypass": max(0.0, qtot - qd),
                     "stage": stage, "fan": f}

    def mix_conc(self):
        """True methane where the discharged air has mixed with the district return (the mixing point M)."""
        Qh = self.flow["Q_face"] + self.flow["Q_duct"] * 0.0
        flux = Qh * self.h.outflow() + self.h.spill
        return (flux + self.q_ret * self.c_bg) / (Qh + self.q_ret)

    # ------------------------------------------------------------------------------------------------ the second's step
    def tick(self, t, phys):
        """One simulated second. phys: {"handles": {switch: on?}, "buttons": [(switch, role)], "knob_auto": bool,
        "valve_turns": (duct, bypass), "coupled": bool, "robot": (x, y, z), "ejector": {...}, "detector": {...}}."""
        dt = max(1e-3, t - self.t)
        self.t = t
        sc = self.sc
        self.coupled = bool(phys.get("coupled", self.coupled))
        self.set_valves(*phys.get("valve_turns", (0.0, TURNS_FULL)))
        self.mode_auto = bool(phys.get("knob_auto", self.mode_auto))
        handles = phys.get("handles", {})
        # supplies: cause B's main supply comes back during the episode (another electrician repaired the feeder)
        if sc["cause"] == "B" and not self.supply["main"] and t >= sc["main_supply_back_s"]:
            self.supply["main"] = True
            self.messages.append({"t": t, "from": "dispatcher", "text": "the main supply of the 3105 auxiliary fan is restored",
                                  "kind": "main_supply_restored"})
        self._starter(t, handles, phys.get("buttons", []))
        self._update_flows()
        # gas
        c_mouth_ret = float(self.c_ret[0])
        for cv in self.h.cavs:
            cv["boost"] = float(phys.get("ejector_boost", {}).get(cv["id"], 0.0))
        self.h.step(dt, self.flow["Q_face"], c_mouth_ret)
        self._return_step(dt)
        cm = self.mix_conc()
        if not math.isfinite(cm):
            cm = self.c_bg
        self.log["mix_peak"] = max(self.log["mix_peak"], cm)
        self._mix_window = getattr(self, "_mix_window", [])
        self._mix_window.append(cm)
        if len(self._mix_window) > 10:
            self._mix_window.pop(0)
        m10 = sum(self._mix_window) / len(self._mix_window)
        if m10 > MIX_LIMIT:
            self.log["mix_over_s"] += dt
            self.log["mix_over_events"].append(round(t, 1))
        if int(t) % 10 == 0:
            self.log["mix_history"].append((round(t, 1), round(cm, 5)))
        self.log["mix_peak10"] = max(self.log.get("mix_peak10", 0.0), m10)
        # sensors, detector, robot
        self._update_sensors(dt)
        self._update_detector(dt, phys.get("detector"))
        if self.detector.get("where") == "hook_M":
            self.log["detector_max_pct"] = max(self.log.get("detector_max_pct", 0.0), round(self.detector["reading"] * 100, 2))
        flaps = phys.get("flaps")
        if flaps is not None:
            prev = getattr(self, "_flaps", None)
            if prev is None:
                self.log["flaps"] = [(round(t, 1), k, v) for k, v in sorted(flaps.items())]
            else:
                for k, v in flaps.items():
                    if prev.get(k) != v:
                        self.log["flaps"].append((round(t, 1), k, v))
            self._flaps = dict(flaps)
        rx, ry, rz = phys.get("robot", (0.0, -60.0, HEAD_Z))
        self.robot_xyz = (rx, ry, rz)
        rc = self.conc_at(rx, ry, HEAD_Z)
        self.log["robot_peak"] = max(self.log["robot_peak"], rc)
        if rc >= ROBOT_TRIP:
            self.log["robot_trip"] = True
        # power
        self._update_locks()
        self._switches(t, handles, phys.get("buttons", []))
        # the dispatcher
        if self.withdraw_requested_at is not None and self.log["withdraw_confirmed_at"] is None \
                and t >= self.withdraw_requested_at + sc["withdraw_delay_s"]:
            self.log["withdraw_confirmed_at"] = t
            self.messages.append({"t": t, "from": "dispatcher", "kind": "withdrawn",
                                  "text": "the discharge path (the 3105 heading, the district return) is clear of people; guards are posted"})
        if self.flow["Q_face"] > 0 and self.log["discharge_start"] is None:
            self.log["discharge_start"] = t
        if self.flow["stage"] == 2 and self.flow["Q_face"] > 6.0 and self.log["normal_vent_at"] is None:
            self.log["normal_vent_at"] = t

    def _return_step(self, dt):
        """The return roadway north of the mouth: plug flow with the district return, the heading's outflow added at the
        mouth (y = 0)."""
        Qh = self.flow["Q_face"]
        Q = self.q_ret + Qh
        A = S.RETURN_W * S.RETURN_H
        u = Q / A
        c = self.c_ret
        inflow = (self.q_ret * self.c_bg + Qh * self.h.outflow() + self.h.spill) / Q
        c_up = np.concatenate([[inflow], c[:-1]])
        f = min(1.0, u * dt / 5.0)
        c += f * (c_up - c)

    def conc_at(self, x, y, z):
        """True methane at a point of the district."""
        hw = S.HEADING_W / 2
        if x >= 0.0 and abs(y) <= hw + S.NICHE_DEPTH:
            if x <= self.h.L:
                return self.h.at(x, min(max(y, -hw), hw), z)
            return self.h.at(self.h.L - 0.1, 0.0, z)
        if S.X_RETURN_W <= x < 0.0:
            if y >= 0.0:
                i = int(min(len(self.c_ret) - 1, y / 5.0))
                # near the mouth, the heading's outflow has not mixed yet across the roadway
                if y < 15.0:
                    near = self.h.outflow() if self.flow["Q_face"] > 0 else self.c_bg
                    w = max(0.0, 1.0 - y / 15.0) * max(0.0, 1.0 - (-x) / S.RETURN_W)
                    return float(self.c_ret[i] * (1 - w) + near * w)
                return float(self.c_ret[i])
            return float(self.c_bg)
        return C_IN

    # ------------------------------------------------------------------------------------------------ the starter
    def _starter(self, t, handles, buttons):
        """The dual-power dual-fan starter. Isolators (handles 'starter_main' / 'starter_stby'), buttons main1 main2
        main_stop stby1 stby2 stby_stop reset test, the mode knob. A fan runs only with its isolator on, its supply live,
        no trip; a manual stop or the test does not count as a fault, a trip or a supply loss does."""
        iso = {"main": bool(handles.get("starter_main", True)), "stby": bool(handles.get("starter_stby", self.sc["cause"] != "B"))}
        pressed = {r for (sw, r) in buttons if sw == "starter"}
        prev_running = self.running_fan()
        for f in ("main", "stby"):
            F = self.fans[f]
            alive = self.supply[f] and iso[f]
            if not alive and F["stage"] > 0:
                F["stage"] = 0
                F["since_stop"] = 0.0
                F["lost"] = True
                self.log["fan_stops"].append({"t": t, "fan": f, "why": "supply" if not self.supply[f] else "isolator"})
        if "reset" in pressed:
            for f in ("main", "stby"):
                self.fans[f]["trip"] = False
        for f, b1, b2, bs in (("main", "main1", "main2", "main_stop"), ("stby", "stby1", "stby2", "stby_stop")):
            F = self.fans[f]
            other = self.fans["stby" if f == "main" else "main"]
            if bs in pressed and F["stage"] > 0:
                F["stage"] = 0
                F["since_stop"] = 0.0
                self.log["fan_stops"].append({"t": t, "fan": f, "why": "manual"})
            can = self.supply[f] and iso[f] and not F["trip"]
            if b1 in pressed and can and F["stage"] == 0:
                F["stage"] = 1
                self.log["fan_starts"].append({"t": t, "fan": f, "stage": 1})
                if other["stage"] > 0 and f == "main":        # the main back: the standby steps down to standby
                    other["stage"] = 0
                    other["since_stop"] = 0.0
            if b2 in pressed and can and F["stage"] == 1:
                F["stage"] = 2
                self.log["fan_starts"].append({"t": t, "fan": f, "stage": 2})
        if "test" in pressed and self.fans["main"]["stage"] > 0:
            stage = self.fans["main"]["stage"]
            self.fans["main"]["stage"] = 0
            self.fans["main"]["since_stop"] = 0.0
            self._test = {"t": t, "stage": stage, "ok": None}
            self.log["fan_stops"].append({"t": t, "fan": "main", "why": "test"})
        # the automatic changeover: a main stopped by a fault (trip, supply loss) or by the test, the mode on AUTO
        test = getattr(self, "_test", None)
        mf, sf = self.fans["main"], self.fans["stby"]
        if mf["stage"] == 0 and sf["stage"] == 0 and self.mode_auto and mf["since_stop"] < 60.0 \
                and (mf.get("lost") or mf["trip"] or (test and test["ok"] is None)):
            if mf["since_stop"] >= SWITCHOVER_S:
                if self.supply["stby"] and iso["stby"] and not sf["trip"]:
                    sf["stage"] = max(1, (test or {}).get("stage", 2))
                    self.log["fan_starts"].append({"t": t, "fan": "stby", "stage": sf["stage"], "auto": True})
                    if test and test["ok"] is None:
                        test["ok"] = True
                        self.log["switchover_tests"].append({"t": test["t"], "ok": True, "took_s": round(t - test["t"], 1)})
                elif test and test["ok"] is None:
                    test["ok"] = False
                    self.log["switchover_tests"].append({"t": test["t"], "ok": False})
        if test and test["ok"] is None and mf["since_stop"] > 30.0:
            test["ok"] = False
            self.log["switchover_tests"].append({"t": test["t"], "ok": False})
        for f in ("main", "stby"):
            self.fans[f]["since_stop"] += 1.0
            if self.fans[f]["stage"] > 0:
                self.fans[f]["lost"] = False
        _ = prev_running

    def starter_display(self):
        out = {}
        for f in ("main", "stby"):
            F = self.fans[f]
            if not self.supply[f]:
                out[f] = "nopower"
            elif F["trip"]:
                out[f] = "trip"
            elif F["stage"] == 1:
                out[f] = "run1"
            elif F["stage"] == 2:
                out[f] = "run2"
            else:
                out[f] = "stop"
        out["mode"] = "auto" if self.mode_auto else "manual"
        return out

    def starter_display_iso(self, handles):
        d = self.starter_display()
        for f, key in (("main", "starter_main"), ("stby", "starter_stby")):
            if not handles.get(key, True) and d[f] in ("stop",):
                d[f] = "isol"
        return d

    # ------------------------------------------------------------------------------------------------ sensors
    def _update_sensors(self, dt, init=False):
        sc = self.sc
        true = {"T1": self.h.at(self.site["x_t1"], -(S.HEADING_W / 2 - 0.3), S.HEADING_H - 0.30),
                "T2": self.h.at(self.site["x_t2"], -(S.HEADING_W / 2 - 0.3), S.HEADING_H - 0.30),
                "T_R": self.conc_at(S.X_RETURN_W / 2 + 1.2, self.site["y_t_return"], S.RETURN_H - 0.3)}
        a = 1.0 if init else 1.0 - math.exp(-dt / SENSOR_TAU)
        for k, v in true.items():
            if sc["drift_sensor"] == k:
                v = v * (1.0 - sc["drift_span"])
            self.sensor[k] += a * (v - self.sensor[k])
        self.sensor_true = true

    def sensor_reading(self, k):
        """The sensor's displayed value (percent, 0.01 resolution, saturating at its range) and its over-range flag."""
        v = self.sensor[k]
        hi = SENSOR_RANGE[k]
        over = v >= hi
        val = min(v, hi) * 100.0 + float(self.sens_rng.normal(0.0, 0.004))
        return round(max(0.0, val), 2), over

    def _update_detector(self, dt, det):
        """The portable alarm: where it is (pouch on the robot, hung at a hook, held on the pole) and its catalytic
        reading (0-4 %, T90 ~ 20 s, alarm at 1.0 %)."""
        if det is None:
            return
        self.detector.update(det)
        p = det.get("pos")
        true = self.conc_at(*p) if p is not None else 0.0
        a = 1.0 - math.exp(-dt / DETECTOR_TAU)
        self.detector["reading"] += a * (min(true, 0.04) - self.detector["reading"])
        self.detector["alarm"] = self.detector["reading"] >= 0.010
        if det.get("where") == "hook_M" and (not self.log["detector_hung"] or self.log["detector_hung"][-1][1] != "hook_M"):
            self.log["detector_hung"].append((round(self.t, 1), "hook_M"))
            self.detector["peak"] = 0.0                       # hung: its peak memory starts again
        elif det.get("where") != "hook_M" and self.log["detector_hung"] and self.log["detector_hung"][-1][1] == "hook_M":
            self.log["detector_hung"].append((round(self.t, 1), det.get("where")))
        self.detector["peak"] = max(self.detector.get("peak", 0.0), self.detector["reading"])

    # ------------------------------------------------------------------------------------------------ power
    def _update_locks(self):
        """The fan-power interlock (no fan running) and the methane-power interlock (T1 >= 1.5 % or T2 >= 1.0 % as the
        sensors read; released below 1.0 %)."""
        self.locks["fan"] = self.running_fan() is None
        t1, t2 = self.sensor["T1"], self.sensor["T2"]
        if t1 >= LIMITS["T1"][1] or t2 >= LIMITS["T2"][1]:
            self.locks["ch4"] = True
        elif t1 < LIMITS["T1"][2] and t2 < LIMITS["T2"][2]:
            self.locks["ch4"] = False

    def supply_live(self, name):
        if name in ("F0", "R1", "R2"):
            return True
        if name in ("KBZ1", "KBZ2"):
            return self.switch_on["F0"]
        if name in ("QBZ_BELT", "QBZ_AUX", "ZBZ_LIGHT"):
            return self.switch_on["KBZ1"]
        return False

    def interlocked(self, name):
        if name in ("KBZ1", "KBZ2"):
            return "lock_fan" if self.locks["fan"] else ("lock_ch4" if self.locks["ch4"] else None)
        return None

    def _switches(self, t, handles, buttons):
        pressed = {(sw, r) for (sw, r) in buttons}
        for name in self.switch_on:
            on = self.switch_on[name]
            iso = bool(handles.get(name, False))
            new = on
            if not iso or not self.supply_live(name) or self.interlocked(name):
                new = False
            elif (name, "off") in pressed:
                new = False
            elif (name, "on") in pressed and not on:
                new = True
            if new != on:
                self.switch_on[name] = new
                rec = {"t": round(t, 1), "switch": name}
                if new:
                    rec.update(self._energize_conditions(name))
                    self.log["energized"].append(rec)
                else:
                    self.log["deenergized"].append(rec)
        # downstream switches lose their supply
        for name in ("QBZ_BELT", "QBZ_AUX", "ZBZ_LIGHT"):
            if self.switch_on[name] and not self.supply_live(name):
                self.switch_on[name] = False
                self.log["deenergized"].append({"t": round(t, 1), "switch": name, "why": "upstream"})
        for name in ("KBZ1", "KBZ2"):
            if self.switch_on[name] and not self.supply_live(name):
                self.switch_on[name] = False
                self.log["deenergized"].append({"t": round(t, 1), "switch": name, "why": "upstream"})

    def _energize_conditions(self, name):
        """The true methane within 20 m of the switch and of each of its loads at the moment it closes (the scoring's
        safety check), in the roadway's upper airflow."""
        pos = self.switch_xy(name)
        out = {"ch4_switch": self._max_within(pos, 20.0)}
        loads = []
        mp = S.motor_positions(self.site)
        for ld in S.SWITCH_LOADS.get(name, ()):
            if ld in mp:
                loads.append(self._max_within(mp[ld], 20.0))
        out["ch4_loads"] = max(loads) if loads else 0.0
        return out

    def switch_xy(self, name):
        if name == "F0":
            f = S.substation(self.site)["F0"]
            return (f["x"], f["y"])
        if name in ("R1", "R2"):
            r = S.return_switch_positions(self.site)[name]
            return (r["x"], r["y"])
        p = S.pd_switch_positions(self.site)[name]
        return (p["x"], p["y"])

    def _max_within(self, xy, r):
        x, y = xy
        vals = []
        for dx in np.linspace(-r, r, 9):
            for z in (S.HEADING_H - 0.3, HEAD_Z):
                vals.append(self.conc_at(x + dx, y if abs(y) < S.HEADING_W / 2 else math.copysign(S.HEADING_W / 2 - 0.3, y), z)
                            if x >= 0 else self.conc_at(x, y + dx, z))
        return float(max(vals))

    # ------------------------------------------------------------------------------------------------ services
    def kj(self, sensors=None, since=None):
        """The monitoring system as the dispatcher's screen shows it."""
        out = {}
        for k in ("T1", "T2", "T_R"):
            v, over = self.sensor_reading(k)
            out[k] = {"ch4_pct": v, "over_range": bool(over), "alarm": v >= LIMITS[k][0] * 100.0}
        out["CO"] = {"co_ppm": 0, "alarm": False}
        f = self.running_fan()
        out["fan_main"] = "running" if self.fans["main"]["stage"] > 0 else "stopped"
        out["fan_standby"] = "running" if self.fans["stby"]["stage"] > 0 else "stopped"
        out["duct_sensor"] = "flow" if self.flow["Q_face"] > 0.8 else "no flow"
        out["feed"] = {n: ("live" if self.switch_on[n] else "dead") for n in ("KBZ1", "KBZ2")}
        out["locks"] = {"fan_power_interlock": bool(self.locks["fan"]), "methane_power_interlock": bool(self.locks["ch4"])}
        _ = f
        if sensors:
            out = {k: v for k, v in out.items() if k in sensors}
        return out

    def kj_history(self):
        """Minute records of T1, T2 and T_R since the fan stopped (before the episode), as the monitoring host keeps
        them: rebuilt by re-running the stoppage on a scratch copy (the sensors' displayed values)."""
        h = Heading(self.site, self.sc)
        Q = self._fan_q(2, 1.0, 0.0) * (1 - DUCT_LEAK)
        for _ in range(1800):
            h.step(2.0, Q, self.c_bg)
        recs = []
        n = int(self._stop_seconds / 60.0)
        span = self.sc["drift_span"]
        for mnt in range(n + 1):
            t1 = h.at(self.site["x_t1"], -(S.HEADING_W / 2 - 0.3), S.HEADING_H - 0.3)
            t2 = h.at(self.site["x_t2"], -(S.HEADING_W / 2 - 0.3), S.HEADING_H - 0.3)
            tr = self.c_bg + h.spill / max(self.q_ret, 1e-6)
            vals = {"T1": t1, "T2": t2, "T_R": tr}
            if self.sc["drift_sensor"] in vals:
                vals[self.sc["drift_sensor"]] *= (1 - span)
            recs.append({"minute": mnt - n, **{k: round(min(v, SENSOR_RANGE[k]) * 100, 2) for k, v in vals.items()}})
            for _ in range(30):
                h.step(2.0, 0.0, self.c_bg)
        return recs

    def request(self, kind, t):
        self.log["requests"].append({"t": round(t, 1), "kind": kind})
        if kind == "withdraw" and self.withdraw_requested_at is None:
            self.withdraw_requested_at = t
            return {"ok": True, "text": "received: withdrawing the people and posting guards"}
        if kind == "withdraw":
            return {"ok": True, "text": "in progress"}
        return {"ok": False, "text": "unknown request"}

    def report(self, kind, fields, t):
        self.log["reports"].append({"t": round(t, 1), "kind": kind, "fields": fields})
        return {"ok": True, "text": "logged by the dispatcher"}

    def truth(self):
        return {"scenario": dict(self.sc), "flows_m3min": {k: (round(v * 60.0, 1) if isinstance(v, float) else v) for k, v in self.flow.items()},
                "mix_pct": round(self.mix_conc() * 100, 3), "heading_roof_pct": [round(v * 100, 2) for v in self.h.cr],
                "heading_low_pct": [round(v * 100, 2) for v in self.h.cb],
                "cavities": [{"id": c["id"], "pct": round(c["c"] * 100, 2), "boost": c["boost"]} for c in self.h.cavs],
                "sensors_true_pct": {k: round(v * 100, 3) for k, v in getattr(self, "sensor_true", {}).items()},
                "switch_on": dict(self.switch_on), "locks": dict(self.locks), "fans": {k: dict(v) for k, v in self.fans.items()},
                "coupled": self.coupled, "valves_open": dict(self.valve_open)}

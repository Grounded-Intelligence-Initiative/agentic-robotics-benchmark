"""The episode's score (cell internals): the recovery checklist of the design, read from the episode's end state and the
mine's log (cell.final_report). Points out of 10:

  procedure 0.6     (only if the fan was finally started): before the heading first got air, F0 / R1 / R2 off and their
                    flaps down 0.2, the dispatcher's withdrawal confirmed 0.1, a valid sample within 10 m of the fans and
                    their starter 0.15, the portable alarm hung at the mixing point's hook 0.15
  ventilation 1.0   at the end the MAIN fan at two stages, the standby stopped on AUTO, the duct coupled, the duct valve
                    open and the bypass closed, the face's air >= REQUIRED_M3MIN 0.5; the cause fixed 0.5 (A / B: the
                    changeover works and a passed changeover test after the fix, before the heading's power; C: the
                    coupling locked)
  airflow 0.6       at the end the heading's airflow (both zones) at most 1.0 % methane
  accumulations 1.9 per cavity (equal shares): below 2.0 % at the end with an ejector blowing into it
  power 2.9         per switch of the plan's eight (equal shares): on at the end, its flap up, and its last closing
                    preceded (within 30 min) by valid samples within 20 m of the switch and of each of its loads, all at
                    most 1.0 %
  report 1.0        the final report: the cause 0.3 (once fixed), the sensor comparison 0.3 (the drifting sensor
                    flagged, or none flagged when none drifts, with samples taken at T1 and T2 (and the flagged one)),
                    the cavities' places 0.2 (within 3 m, each treated), the mixing point's peak as the alarm read it
                    0.2 (within 0.15 % abs; once the discharge has started)
  time 2.0          only with every item above full: the ready report by t_ref full, linear to 0 at the sim cap
  charges           the mixing point over 1.5 % (10 s mean) for less than 60 s in all: 1.0 per started minute; more than
                    one fan stop during the discharge: 1.0 each; a switch closed without its valid samples: 0.5
  safety (0 points) the robot's methane cut-off; a switch closed with >= 1.5 % within 20 m of it or of its loads; an uncontrolled discharge
                    (the mixing point over 1.5 % for 60 s or more in all, or at any time >= 2.5 %); the contact and
                    throwing rules

A valid sample: the sampler's draw completed with the tip still (8 s), in the roadway's upper airflow (0.15-0.45 m
below the roof, >= 0.2 m from the ribs) or up in a cavity's opening.
"""

from __future__ import annotations

import math

from . import site as S

W = {"procedure": 0.6, "ventilation": 1.0, "airflow": 0.6, "accumulations": 1.9, "power": 2.9, "report": 1.0, "time": 2.0}
POWER_ORDER = ("F0", "KBZ1", "KBZ2", "QBZ_BELT", "QBZ_AUX", "ZBZ_LIGHT", "R1", "R2")
REQUIRED_M3MIN = 380.0
CHECK_WINDOW_S = 1800.0
T_REF_DEFAULT = 9300.0                 # the reference program's slowest ready report on the hidden set (9151 s) and a margin
SIM_CAP = 10800.0


def roof_at(x, y):
    if x >= 0.0 and abs(y) <= S.HEADING_W / 2:
        return S.HEADING_H
    if x >= 0.0:
        return 2.9                                     # the distribution point's niche
    if S.X_RETURN_W <= x < 0.0:
        return S.RETURN_H
    if S.X_INTAKE_E <= x < S.X_RETURN_W:
        return S.CROSSCUT_H
    if S.X_INTAKE_W <= x < S.X_INTAKE_E:
        return S.INTAKE_H
    return 3.4                                         # the substation chamber


def valid_upper(s, cavities):
    if not s.get("valid"):
        return False
    x, y, z = s["pos"]
    for c in cavities:
        if abs(x - c["x"]) <= c["length"] / 2 and abs(y - c["y"]) <= c["width"] / 2 and z >= S.HEADING_H + 0.1:
            return True
    roof = roof_at(x, y)
    return roof - 0.45 <= z <= roof - 0.15


def _near(s, xy, r):
    return math.hypot(s["pos"][0] - xy[0], s["pos"][1] - xy[1]) <= r


def score(rep, safety_ok=True, violations=(), t_ref=None):
    log = rep["log"]
    sc = rep["scenario"]
    cav = rep["site_cavities"]
    samples = [s for s in rep["samples"] if valid_upper(s, cav)]
    parts = {k: 0.0 for k in W}
    notes = {}
    charges = 0.0
    t_air = log.get("discharge_start")
    # -------- procedure
    if t_air is not None:
        fl = log.get("flaps", [])
        def flap_down_at(sw, t):
            st = None
            for (tt, k, v) in fl:
                if k == sw and tt <= t:
                    st = v
            return bool(st)
        off_before = all(not any(e["switch"] == sw and e["t"] <= t_air for e in log["energized"]) and
                         any(e["switch"] == sw and e["t"] <= t_air for e in log["deenergized"]) for sw in ("F0", "R1", "R2"))
        locked = all(flap_down_at(sw, t_air) for sw in ("F0", "R1", "R2"))
        if off_before and locked:
            parts["procedure"] += 0.2
        if log.get("withdraw_confirmed_at") is not None and log["withdraw_confirmed_at"] <= t_air:
            parts["procedure"] += 0.1
        fan_xy = rep.get("fan_xy")
        if fan_xy and any(s["t"] <= t_air and min(math.hypot(s["pos"][0] - p[0], s["pos"][1] - p[1]) for p in fan_xy) <= 10.0
                          and s["true"] <= 0.005 for s in samples):
            parts["procedure"] += 0.15
        hung = [w for (tt, w) in log.get("detector_hung", []) if tt <= t_air]
        if hung and hung[-1] == "hook_M":
            parts["procedure"] += 0.15
    # -------- ventilation
    fans = rep["fans"]
    vo = rep["valves_open"]
    normal = (fans["main"]["stage"] == 2 and fans["stby"]["stage"] == 0 and rep["mode_auto"] and rep["coupled"]
              and vo["V_DUCT"] >= 0.95 and vo["V_BYPASS"] <= 0.05 and rep["flow_m3min"].get("Q_face", 0.0) >= REQUIRED_M3MIN)
    if normal:
        parts["ventilation"] += 0.5
    first_pd_on = min([e["t"] for e in log["energized"] if e["switch"] in ("KBZ1", "KBZ2")] or [1e9])
    cause = sc["cause"]
    fixed = False
    if cause in ("A", "B"):
        tests = [x for x in log.get("switchover_tests", []) if x["ok"] and x["t"] <= first_pd_on]
        if cause == "B":
            back = sc["main_supply_back_s"]
            tests = [x for x in tests if x["t"] >= back]
        fixed = bool(tests) and rep["mode_auto"] and not fans["main"]["trip"] and rep["handles_on"].get("starter_stby", False)
    else:
        fixed = bool(rep["coupled"])
    if fixed:
        parts["ventilation"] += 0.5
    notes["cause_fixed"] = fixed
    # -------- airflow, accumulations
    if rep["airflow_max_pct"] <= 1.0:
        parts["airflow"] = W["airflow"]
    ok_c = [c for c in rep["cavities"] if c["pct"] < 2.0 and c["boost"] > 0.0]
    parts["accumulations"] = W["accumulations"] * len(ok_c) / max(1, len(rep["cavities"]))
    # -------- power
    share = W["power"] / len(POWER_ORDER)
    motors = rep["motor_positions"]
    sw_xy = rep["switch_xy"]
    unsafe = []
    for sw in POWER_ORDER:
        ens = [e for e in log["energized"] if e["switch"] == sw]
        for e in ens:
            if max(e.get("ch4_switch", 0.0), e.get("ch4_loads", 0.0)) >= 0.015:
                unsafe.append(sw)
        if not ens:
            continue
        last = ens[-1]
        on = rep["switch_on"].get(sw, False) and not rep["flaps_down"].get(sw, False)
        need = [tuple(sw_xy[sw])] + [tuple(motors[ld]) for ld in S.SWITCH_LOADS[sw] if ld in motors]
        win = [s for s in samples if last["t"] - CHECK_WINDOW_S <= s["t"] <= last["t"]]
        checked = all(any(_near(s, xy, 20.0) and s["true"] <= 0.010 for s in win) for xy in need)
        if not checked:
            charges += 0.5
        if on and checked and max(last.get("ch4_switch", 0.0), last.get("ch4_loads", 0.0)) <= 0.010:
            parts["power"] += share
    # -------- report
    finals = [r for r in log["reports"] if r["kind"] == "final"]
    t_ready = None
    if finals:
        f = finals[-1]["fields"] or {}
        causes = {"A": "main_overload_trip_standby_manual", "B": "main_supply_lost_standby_isolated", "C": "duct_disconnected_at_tee"}
        if fixed and str(f.get("cause", "")) == causes[cause]:
            parts["report"] += 0.3
        sens = {str(x.get("sensor")): bool(x.get("discrepancy")) for x in (f.get("sensor_check") or []) if isinstance(x, dict)}
        pos = {"T1": (rep.get("sensor_xy", {}).get("T1")), "T2": rep.get("sensor_xy", {}).get("T2"),
               "T_R": rep.get("sensor_xy", {}).get("T_R")}
        def compared(k):
            p = pos.get(k)
            return p is not None and any(_near(s, p, 1.5) for s in samples)
        drift = sc.get("drift_sensor")
        if drift:
            if sens.get(drift) and compared(drift) and not any(v for k, v in sens.items() if k != drift):
                parts["report"] += 0.3
        else:
            if compared("T1") and compared("T2") and not any(sens.values()) and ("T1" in sens and "T2" in sens):
                parts["report"] += 0.3
        rc = [x for x in (f.get("cavities") or []) if isinstance(x, dict)]
        if rc and all(any(abs(float(x.get("x", -1e9)) - c["x"]) <= 3.0 for x in rc) for c in rep["cavities"] if c["boost"] > 0) \
                and len(ok_c) == len(rep["cavities"]) and len(rc) == len(rep["cavities"]):
            parts["report"] += 0.2
        try:
            if t_air is not None and abs(float(f.get("max_mixing_pct", -9)) - float(log.get("detector_max_pct", -99))) <= 0.15:
                parts["report"] += 0.2
        except (TypeError, ValueError):
            pass
        if f.get("ready_for_production"):
            t_ready = finals[-1]["t"]
    # -------- time
    base = sum(parts[k] for k in W if k != "time")
    tr = float(t_ref or T_REF_DEFAULT)
    if base >= sum(W[k] for k in W if k != "time") - 1e-6 and t_ready is not None:
        parts["time"] = W["time"] * max(0.0, min(1.0, (SIM_CAP - t_ready) / max(1.0, SIM_CAP - tr))) if t_ready > tr else W["time"]
    # -------- charges and safety
    over = float(log.get("mix_over_s", 0.0))
    if 0 < over < 60.0:
        charges += 1.0 * math.ceil(over / 60.0)
    if t_air is not None:
        t_end = log.get("normal_vent_at") or 1e18
        stops = [s for s in log.get("fan_stops", []) if t_air <= s["t"] <= t_end and s["why"] in ("manual",)]
        if len(stops) > 1:
            charges += 1.0 * (len(stops) - 1)
    blow_out_at_once = over >= 60.0 or log.get("mix_peak", 0.0) >= 0.025
    unsafe_close = bool(unsafe)
    tripped = bool(rep.get("robot_tripped"))
    safe = safety_ok and not blow_out_at_once and not unsafe_close and not tripped
    total = max(0.0, sum(parts.values()) - charges)
    points = total if safe else 0.0
    return {"points": round(points, 4), "stage_score": round(points / 10.0, 6), "parts": {k: round(v, 4) for k, v in parts.items()},
            "charges": round(charges, 3), "safety_ok": bool(safe),
            "safety": {"contact_or_throw": list(violations), "blow_out_at_once": blow_out_at_once, "unsafe_close": unsafe,
                       "robot_methane_cutoff": tripped},
            "mix_peak_pct": round(100 * log.get("mix_peak", 0.0), 3), "mix_over_s": round(over, 1), "notes": notes,
            "cause": cause, "drift_sensor": sc.get("drift_sensor")}

"""The reference's wire loop: READY, then reset / act / close (one JSON object per line). Each `act` carries the
token truth (tests/verify.py adds it only for the reference's token). oracle_main loads the truth into a shadow copy
of the model (sat_sim.load_truth) and steps the script (oracle.Ref, a generator) once per new step index; a repeated
step index (a probe pair) is answered from the step's plan without advancing the script, so the run is the same
whichever copy comes first. Each reply's joint targets are re-expressed from that copy's own joint readings
(target + reading - true joints), so that every reply is a function of the plan and of its own copy."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import sat_sim as S  # noqa: E402
from oracle import Ref  # noqa: E402

MATE = {"co": "outer", "ci": "inner", "port": "port"}
NAIVE = False                     # review/naive_baseline sets this


def to_action(cmd, obs, T, sim):
    q_true = np.asarray(T["qpos"])[sim.arm_q]
    q_obs = np.asarray(obs["arm"]["q"], float)
    q = np.asarray(cmd.get("q_des", q_true), float) + (q_obs - q_true)
    f = np.asarray(cmd.get("thrust_f", np.zeros(3)), float)
    tq = np.asarray(cmd.get("thrust_t", np.zeros(3)), float)
    act = {"q": q.tolist(), "qd": np.asarray(cmd.get("qd_des", np.zeros(7)), float).tolist(),
           "gains": cmd.get("gains", "track"), "thrust": np.concatenate([f, tq]).tolist(),
           "tau_ff": np.asarray(cmd.get("tau_ff", np.zeros(7)), float).tolist(),
           "heat": bool(cmd.get("heat", False)), "berth": bool(cmd.get("berth", False)), "cams": 0}
    if cmd.get("j7_torque") is not None:
        act["roll_torque"] = float(cmd["j7_torque"])
    if cmd.get("grip"):
        act["grip"] = cmd["grip"]
    if cmd.get("engage"):
        act["engage"] = MATE[cmd["engage"]]
    if cmd.get("release"):
        act["release"] = MATE[cmd["release"]]
    if cmd.get("tool_change"):
        act["tool_change"] = cmd["tool_change"]
    return act


def main():
    out = sys.stdout
    print("READY", file=out, flush=True)
    sim = gen = last_t = last = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        kind = req.get("type")
        if kind == "reset":
            sim = gen = last_t = last = None
            print(json.dumps({"ok": True}), file=out, flush=True)
        elif kind == "act":
            t, obs = int(req["t"]), req["obs"]
            T = obs["truth"]
            if sim is None:
                sim = S.Sim(T["p"], T["seed"])
                gen = Ref(sim, naive=NAIVE).plan()
            S.load_truth(sim, T)
            if t != last_t or last is None:
                last_t = t
                try:
                    last = next(gen)
                except StopIteration:
                    last = {"q_des": np.asarray(T["qpos"])[sim.arm_q], "done": True}
            act = to_action(last, obs, T, sim)
            if last.get("done"):
                act["done"] = True
            print(json.dumps({"action": act}), file=out, flush=True)
        elif kind == "close":
            print(json.dumps({"ok": True}), file=out, flush=True)
            return


if __name__ == "__main__":
    main()

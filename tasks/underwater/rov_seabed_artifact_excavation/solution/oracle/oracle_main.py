"""The reference's wire loop: READY, then reset / act / close (one JSON object per line). Each `act` carries the
token truth (tests/verify.py adds it only for the reference's token). The script (oracle.py) plans from the truth
alone, so it runs the same whichever copy of a repeated step (a probe pair) comes first; a reply's Cartesian steps
are measured from that copy's observed tool position, and its roll and pitch moments from that copy's attitude
reading. A repeated step index is answered from the step's plan without advancing the script."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from oracle import Oracle  # noqa: E402

ATT_GAIN = 30.0


def measured(act, obs, sign):
    """Re-express the plan's Cartesian steps from the observed tool positions and its roll/pitch moments from the
    observed attitude, so that every reply is a function of the plan (the truth) and of its own copy's readings."""
    act = json.loads(json.dumps(act))
    T = obs["truth"]
    for s in ("d", "g"):
        a = act[s]
        if "cart" in a and any(abs(x) > 1e-9 for x in a["cart"][:6]):
            for i in range(3):
                a["cart"][i] += sign * (T["tools"][s]["rel_pos"][i] - obs[s]["pos"][i])
    if any(abs(x) > 1e-9 for x in act["thr"]):
        r_true = T["rpy"]
        for i in range(2):
            act["thr"][3 + i] += sign * ATT_GAIN * (r_true[i] - obs["nav"]["rpy"][i])
    return act


def main():
    out = sys.stdout
    print("READY", file=out, flush=True)
    orc, last_t, last = None, None, None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        kind = req.get("type")
        if kind == "reset":
            orc, last_t, last = Oracle(), None, None
            print(json.dumps({"ok": True}), file=out, flush=True)
        elif kind == "act":
            t, obs = int(req["t"]), req["obs"]
            if t != last_t or last is None:
                last_t, last = t, orc.act(obs)       # the step's plan, from the truth alone
            act = measured(last, obs, 1.0)
            print(json.dumps({"action": act}), file=out, flush=True)
        elif kind == "close":
            print(json.dumps({"ok": True}), file=out, flush=True)
            return


if __name__ == "__main__":
    main()

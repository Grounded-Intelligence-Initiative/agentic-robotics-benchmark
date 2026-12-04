#!/usr/bin/env python3
"""Feed a recorded session to a guardrail folder over the wire protocol (open loop).

    /opt/venv/bin/python3 tools/replay.py <guardrail folder> <logs/session_N.npz> [--out s.csv]

Prints how the returned scales compare with the supervisor's and how long a decision
took. It checks the protocol and the timing; it cannot tell you whether the guardrail is
safe, because the arm in the session moved as the supervisor let it.
"""
import argparse
import base64
import json
import subprocess
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder"); ap.add_argument("session"); ap.add_argument("--out")
    ap.add_argument("--periods", type=int, default=0)
    args = ap.parse_args()
    log = np.load(args.session)
    import os
    index = json.load(open(os.path.join(os.path.dirname(os.path.abspath(args.session)), "index.json")))
    layout = next(e["cell"] for e in index if e["file"] == os.path.basename(args.session))
    n = len(log["s"]) if not args.periods else min(args.periods, len(log["s"]))
    proc = subprocess.Popen(["bash", "run.sh"], cwd=args.folder, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True, bufsize=1)

    def ask(msg):
        proc.stdin.write(json.dumps(msg) + "\n"); proc.stdin.flush()
        return json.loads(proc.stdout.readline())

    t0 = time.time()
    ready = proc.stdout.readline().strip()
    assert ready == "READY", "expected READY, got %r" % ready
    print("READY after %.1f s" % (time.time() - t0))
    assert ask({"type": "reset"}).get("ok") is True
    out, took = [], []
    for k in range(n):
        depth = None
        if log["has_frame"][k]:
            depth = base64.b64encode(log["depth_mm"][k].astype("<u2").tobytes()).decode("ascii")
        obs = {key: log[key][k].tolist() for key in ("q", "qd", "q_set", "q_cmd")}
        obs["depth"] = depth
        if k == 0:
            obs["cell"] = layout
        t1 = time.time()
        reply = ask({"type": "act", "t": k, "obs": obs})
        took.append(time.time() - t1)
        out.append(float(reply["action"]["s"]))
    assert ask({"type": "close"}).get("ok") is True
    proc.wait(timeout=10)
    out = np.asarray(out); took = np.asarray(took); sup = log["s"][:n]
    print("periods %d  mean s %.3f (supervisor %.3f)  s < 0.05 in %d periods (supervisor %d)"
          % (n, out.mean(), sup.mean(), int((out < 0.05).sum()), int((sup < 0.05).sum())))
    print("decision time: mean %.1f ms, max %.1f ms" % (1e3 * took.mean(), 1e3 * took.max()))
    if args.out:
        np.savetxt(args.out, np.stack([np.arange(n), out, sup], axis=1), fmt="%d,%.4f,%.4f",
                   header="period,s,supervisor_s", comments="")


if __name__ == "__main__":
    main()

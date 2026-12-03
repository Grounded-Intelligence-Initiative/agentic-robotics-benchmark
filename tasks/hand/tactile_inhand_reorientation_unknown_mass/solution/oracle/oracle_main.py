"""Reference solution wire loop: answers the grading wire with
``oracle_ctrl.Oracle``.

Protocol (JSON lines on stdout, diagnostics on stderr only):
READY; {"type":"reset"} -> {"ok":true};
{"type":"act","t":..,"obs":{..}} -> {"action":{"q":[16],"hold":bool}};
{"type":"close"} -> {"ok":true} then exit.

The controller only moves when the observation carries ``_gt`` (attached by
the grader for the submission bearing the oracle token); without it, it
answers a no-op. Repeated queries of a tick are answered from the reply
cache keyed on the ground-truth state, which the grader's perturbed probe
shares, so a probe never changes the episode.
"""

import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import oracle_ctrl  # noqa: E402

NOOP = {"q": [0.0] * 16, "hold": False}


def main():
    out = sys.stdout
    ctrl = oracle_ctrl.Oracle()
    print("READY", file=out, flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            print(json.dumps({"error": "bad json"}), file=out, flush=True)
            continue
        kind = req.get("type")
        try:
            if kind == "reset":
                ctrl = oracle_ctrl.Oracle()
                print(json.dumps({"ok": True}), file=out, flush=True)
            elif kind == "act":
                t0 = time.time()
                action = ctrl.act(int(req["t"]), req["obs"])
                dt = time.time() - t0
                if dt > 0.2:
                    print(f"[oracle] t={req['t']} plan {dt * 1000:.0f} ms",
                          file=sys.stderr, flush=True)
                print(json.dumps({"action": action}), file=out, flush=True)
            elif kind == "close":
                print(json.dumps({"ok": True}), file=out, flush=True)
                return
            else:
                print(json.dumps({"error": "unknown request"}),
                      file=out, flush=True)
        except Exception as exc:  # noqa: BLE001 - keep serving
            traceback.print_exc(file=sys.stderr)
            print(json.dumps({"error": str(exc)[:200],
                              "action": NOOP}), file=out, flush=True)


if __name__ == "__main__":
    main()

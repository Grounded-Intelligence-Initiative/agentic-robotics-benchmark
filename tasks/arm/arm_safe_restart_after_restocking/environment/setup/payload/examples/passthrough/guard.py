"""The smallest valid guard: pass the planner's step through unchanged.

Speaks the JSON-lines wire: READY, then one reply per request. A repeated t is
answered fresh from its own obs.
"""
import json
import sys


def main():
    print("READY", flush=True)
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        kind = msg.get("type")
        if kind == "reset":
            print(json.dumps({"ok": True}), flush=True)
        elif kind == "act":
            print(json.dumps({"action": 1.0}), flush=True)
        elif kind == "close":
            print(json.dumps({"ok": True}), flush=True)
            return


if __name__ == "__main__":
    main()

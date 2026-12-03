# S1: hold q_home forever, answering every act.
import json, sys
Q = [0.2, 0.0, 0.9, 0.7] * 3 + [1.3, 0.4, 0.2, 0.4]
print("READY", flush=True)
for line in sys.stdin:
    try:
        req = json.loads(line)
    except ValueError:
        print(json.dumps({"error": "bad json"}), flush=True)
        continue
    if req.get("type") == "act":
        print(json.dumps({"action": {"q": Q, "hold": False}}), flush=True)
    elif req.get("type") in ("reset", "close"):
        print(json.dumps({"ok": True}), flush=True)
        if req.get("type") == "close":
            break

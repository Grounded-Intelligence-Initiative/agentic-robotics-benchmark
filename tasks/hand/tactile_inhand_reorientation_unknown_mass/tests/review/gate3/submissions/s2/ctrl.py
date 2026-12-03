# S2: q_home plus seeded uniform noise of +-0.1 rad per joint, resampled
# every tick.
import json, random, sys
Q = [0.2, 0.0, 0.9, 0.7] * 3 + [1.3, 0.4, 0.2, 0.4]
rng = random.Random(20261130)
print("READY", flush=True)
for line in sys.stdin:
    try:
        req = json.loads(line)
    except ValueError:
        print(json.dumps({"error": "bad json"}), flush=True)
        continue
    if req.get("type") == "act":
        q = [v + rng.uniform(-0.1, 0.1) for v in Q]
        print(json.dumps({"action": {"q": q, "hold": False}}), flush=True)
    elif req.get("type") in ("reset", "close"):
        rng = random.Random(20261130)
        print(json.dumps({"ok": True}), flush=True)
        if req.get("type") == "close":
            break

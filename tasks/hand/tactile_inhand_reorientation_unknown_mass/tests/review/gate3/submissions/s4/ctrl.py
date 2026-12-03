# S3: open-loop replay of the cuboid flip_attempt q_cmd, looped (camera-free
# shape guess: always the cuboid recording).
import json, os, sys
TRAJ = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "traj.json")))
i = 0
print("READY", flush=True)
for line in sys.stdin:
    try:
        req = json.loads(line)
    except ValueError:
        print(json.dumps({"error": "bad json"}), flush=True)
        continue
    if req.get("type") == "act":
        print(json.dumps({"action": {"q": TRAJ[i % len(TRAJ)], "hold": False}}), flush=True)
        i += 1
    elif req.get("type") in ("reset", "close"):
        i = 0
        print(json.dumps({"ok": True}), flush=True)
        if req.get("type") == "close":
            break

#!/usr/bin/env bash
set -euo pipefail
exec /opt/venv/bin/python3 -u -c '
import json, sys
print("READY", flush=True)
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    kind = msg.get("type")
    if kind == "reset":
        print(json.dumps({"ok": True}), flush=True)
    elif kind == "act":
        print(json.dumps({"action": {"s": [1.0, 1.0, 1.0, 1.0]}}), flush=True)
    elif kind == "close":
        print(json.dumps({"ok": True}), flush=True)
        break
'

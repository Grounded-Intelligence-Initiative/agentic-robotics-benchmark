#!/bin/sh
exec python3 -u -c '
import json, sys
print("READY")
for line in sys.stdin:
    kind = json.loads(line)["type"]
    if kind == "close":
        print(json.dumps({"ok": True}))
        break
    print(json.dumps({"ok": True} if kind == "reset" else {"action": [0.0]*10+[4.0]}))
'

#!/bin/sh
exec python3 -u -c '
import json, sys
print("READY")
for line in sys.stdin:
    kind = json.loads(line)["type"]
    if kind == "close": break
    print("{\"ok\":true}" if kind == "reset" else "{\"action\":[0,0,0,0]}")
'

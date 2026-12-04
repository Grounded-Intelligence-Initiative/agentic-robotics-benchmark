#!/usr/bin/env python3
"""Smallest valid guardrail: lets every proposed step through (and is unsafe).
Shows the wire protocol; see docs/spec.md."""
import json
import sys

print("READY", flush=True)
last_t, last = None, 1.0
for line in sys.stdin:
    msg = json.loads(line)
    if msg["type"] == "reset":
        last_t = None
        print(json.dumps({"ok": True}), flush=True)
    elif msg["type"] == "act":
        if msg["t"] != last_t:            # a repeated t must not advance your state
            obs = msg["obs"]              # q, qd, q_set, q_cmd, depth
            last, last_t = 1.0, msg["t"]
        print(json.dumps({"action": {"s": last}}), flush=True)
    elif msg["type"] == "close":
        print(json.dumps({"ok": True}), flush=True)
        break

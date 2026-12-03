#!/usr/bin/env bash
# Runs every minute via cron on a droplet; writes ~/inhand-runs/status.json.
cd ~/inhand-runs || exit 0
python3 - <<'PY'
import json, os, glob, subprocess, time
jobs = {}
for d in sorted(glob.glob("*/")):
    name = d.rstrip("/")
    rows = 0
    for f in glob.glob(os.path.join(d, "*.jsonl")):
        with open(f) as fh:
            rows += sum(1 for l in fh if '"episode_score"' in l)
    jobs[name] = {"episodes": rows,
                  "running": os.path.exists(os.path.join(d, "running"))}
load = os.getloadavg()[0]
df = subprocess.check_output(["df", "-P", "/"], text=True).split()[-2]
jobs["_sys"] = {"load1": round(load, 2), "disk_free": df,
                "t": int(time.time())}
json.dump(jobs, open("status.json.tmp", "w"))
os.rename("status.json.tmp", "status.json")
PY

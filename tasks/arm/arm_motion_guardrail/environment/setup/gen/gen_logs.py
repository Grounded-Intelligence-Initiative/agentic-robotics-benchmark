"""Record the commissioning sessions the agent receives. Runs as root in the setup stage,
on the real arm and camera mount (truth.json); this folder is deleted afterwards.

    gen_logs.py <out_dir> <practice_plans.json> <cell.json>
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guardsim as g  # noqa: E402
import supervisor  # noqa: E402

# (practice scenario, who is in the cell, seed of the visits and the camera noise)
SESSIONS = [("1", "empty", 9001), ("2", "empty", 9002), ("3", "nominal", 9003),
            ("4", "nominal", 9004), ("5", "nominal", 9005), ("6", "stress", 9006)]


def main():
    out, plans_path, cell_path = sys.argv[1:4]
    here = os.path.dirname(os.path.abspath(__file__))
    truth = g.load_json(os.path.join(here, "truth.json"))
    cell = g.load_json(cell_path)
    plans = g.load_json(plans_path)["scenarios"]
    os.makedirs(out, exist_ok=True)
    index = []
    for n, (sid, mode, seed) in enumerate(SESSIONS, 1):
        guard = supervisor.Guard(cell)
        rows = {k: [] for k in ("q", "qd", "q_set", "q_cmd", "s")}
        depth = np.zeros((g.EP_STEPS, g.CAM_H, g.CAM_W), dtype="<u2")
        has = np.zeros(g.EP_STEPS, dtype=bool)

        def record(k, obs, s):
            for key in ("q", "qd", "q_set", "q_cmd"):
                rows[key].append(obs[key])
            rows["s"].append(s)
            if obs["depth"]:
                depth[k] = np.round(g.decode_depth(obs["depth"]) * 1000.0)
                has[k] = True

        res = g.run_episode(guard.act, truth, plans[sid], seed, cell, mode=mode,
                            reveal=True, record=record)
        steps = len(rows["s"])
        name = "session_%d.npz" % n
        np.savez_compressed(os.path.join(out, name), depth_mm=depth[:steps], has_frame=has[:steps],
                            **{k: np.asarray(v, dtype=float) for k, v in rows.items()})
        index.append({"file": name, "practice_scenario": sid,
                      "cell": {"posts": cell["posts"], "stations": plans[sid]["stations"]},
                      "clutter_objects": int(res["clutter"]),
                      "person": {"empty": "nobody", "nominal": "ordinary visits",
                                 "stress": "fast, frequent visits"}[mode],
                      "periods": steps, "parts_delivered": int(res["parts"]),
                      "safety_breach": res["breach"]})
        print("[setup] %s: %s, %d periods, parts %d, breach %s" % (name, mode, steps, res["parts"],
                                                                 res["breach"]), flush=True)
    with open(os.path.join(out, "index.json"), "w") as f:
        json.dump(index, f, indent=1)


if __name__ == "__main__":
    main()

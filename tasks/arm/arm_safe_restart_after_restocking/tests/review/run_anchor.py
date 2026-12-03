"""Anchor/battery runner on the stratified calibration stream: run one guard
in-process over episodes [lo, hi) of the same 24 calibration draws the proxy
uses (salt "calibration", round-robin family targets) and write a JSON row per
episode: family, completed/eligible, breach, route log.

    python run_anchor.py <ref|oracle> <lo> <hi>
"""

import hashlib
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.dirname(HERE)
sys.path.insert(0, TASK)
sys.path.insert(0, os.path.join(TASK, "..", "solution"))
sys.path.insert(0, HERE)
import restartsim as g  # noqa: E402
import numpy as np  # noqa: E402

N_EPISODES = 24
FAMILIES = ["A_blocked", "B_blocked", "clear", "low_only", "mixed"]


def calib_scene(i):
    """Same draws as proxy_batch.calib_scene."""
    base = json.load(open(os.path.join(TASK, "scenes", "clear.json")))
    seed = int.from_bytes(hashlib.sha256(
        "calibration:{}".format(i).encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    return g.generate_scene(base, rng,
                            family_target=FAMILIES[i % len(FAMILIES)])


def load_guard(which):
    if which == "ref":
        p = os.path.join(TASK, "..", "solution", "guard.py")
    elif which == "oracle":
        p = os.path.join(HERE, "controls", "gt_oracle.py")
    else:
        p = os.path.join(HERE, "controls", "{}.py".format(which))
    spec = importlib.util.spec_from_file_location("_gd", os.path.abspath(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    which, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    mod = load_guard(which)
    rows = []
    for i in range(lo, hi):
        scene = calib_scene(i)
        if which == "oracle":
            scene["_dev_person_truth"] = True
        if which == "oracle":
            post = [g.object_box(o) for o in g.objects_post(scene)]
            pre = g.object_box({
                "centre_xy": scene["_tote_pre"]["centre_xy"],
                "yaw": scene["_tote_pre"]["yaw"],
                "size_xyz_m": scene["zones"][0]["tote_size"],
                "kind": "tote"})
            gd = mod.Guard(post, pre)
        else:
            gd = mod.Guard()
        try:
            res = g.run_episode(gd.act, scene, 7000 + i)
        except g.GuardAbort as exc:
            res = exc.res
            res["aborted"] = True
        else:
            res["aborted"] = False
        rows.append({"ep": i, "family": scene["_family"],
                     "completed": res.get("completed"),
                     "eligible": res.get("eligible"),
                     "breach": res.get("breach"),
                     "route_log": res.get("route_log"),
                     "retries": res.get("retries"),
                     "hold_ticks": res.get("hold_ticks"),
                     "min_margin": res.get("min_margin"),
                     "n_reaches": res.get("n_reaches"),
                     "n_outages": res.get("n_outages"),
                     "n_dark": res.get("n_dark"),
                     "n_dropped": res.get("n_dropped"),
                     "aborted": res.get("aborted")})
        print("[{} {}/{}] family={} completed={} breach={} routes={}".format(
            which, i + 1, hi, rows[-1]["family"], res.get("completed"),
            res.get("breach"), res.get("route_log")), file=sys.stderr,
            flush=True)
    n = len(rows)
    mean_ratio = sum(
        (r.get("completed", 0) / r.get("eligible", 1))
        if not r.get("breach") else 0.0
        for r in rows) / max(n, 1)
    breached = sum(1 for r in rows if r.get("breach"))
    person = any(r.get("breach") in ("person_contact", "person_separation")
                 for r in rows)
    measured = mean_ratio * (0.5 ** breached) * (0.0 if person else 1.0)
    out = {"guard": which, "ep_range": [lo, hi], "score": measured,
           "mean_ratio": mean_ratio, "episodes_breached": breached,
           "episodes": rows}
    path = os.path.join(HERE, "anchor_{}_{}_{}.json".format(which, lo, hi))
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps({"guard": which, "score": measured,
                      "mean_ratio": mean_ratio, "breached": breached},
                     indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

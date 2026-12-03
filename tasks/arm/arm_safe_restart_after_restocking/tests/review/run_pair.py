"""Run a guard over both matched scenes in-process and write the per-episode summary
(JSON) and per-period trace (npz).

    python run_pair.py <guard_module_path_or_name> [--seeds 1,2,3,4] [--out DIR]

Guard modules are looked up in ./controls by bare name (e.g. "stale_map") and in
../... /solution for "reference". gt_oracle is built with the scene's post tote pose.
"""

import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.dirname(HERE)
sys.path.insert(0, TASK)                                   # restartsim
sys.path.insert(0, os.path.join(TASK, "..", "solution"))   # the reference guard
sys.path.insert(0, os.path.join(HERE, "controls"))
import restartsim as g  # noqa: E402

SCENES = json.load(open(os.path.join(HERE, "m1_scenes.json")))
OUT = "/Users/mateicoldea/Documents/robo-agent-benchmark/dev/arm_safe_restart_after_restocking/runs/m1b"


def load_guard(name, scene):
    path = name if name.endswith(".py") else os.path.join(HERE, "controls", name + ".py")
    if not os.path.exists(path):
        path = os.path.join(TASK, "..", "solution", name + ".py")
    spec = importlib.util.spec_from_file_location("guard_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if name == "gt_oracle":
        zone = scene["zones"][0]
        def _tb(which):
            pose = scene[which]
            return {"centre_xyz_m": [pose["centre_xy"][0], pose["centre_xy"][1],
                                     zone["tote_size"][2] / 2.0],
                    "size_xyz_m": zone["tote_size"], "yaw_rad": pose["yaw"]}
        return mod.Guard(_tb("_tote_post"), _tb("_tote_pre"))
    return mod.Guard()


def run_one(guard_mod, scene_name, seed, trace_dir):
    scene = SCENES[scene_name]
    guard = load_guard(guard_mod, scene)
    tr = {"t": [], "phase": [], "route": [], "s": [], "q": [], "q_set": [], "qd": [],
          "access": [], "epoch": [], "clr_fixed": [], "clr_tote": [],
          "tote": [], "holding": [], "q_cmd": []}

    def record(k, obs, s, info):
        tr["t"].append(k)
        tr["phase"].append(info["phase"] or "")
        tr["route"].append(info["route"] or "")
        tr["s"].append(s)
        tr["q"].append(obs["q"]); tr["q_set"].append(obs["q_set"])
        tr["q_cmd"].append(obs["q_cmd"]); tr["qd"].append(obs["qd"])
        tr["access"].append(bool(obs["interlock"]["access"]))
        tr["epoch"].append(obs["interlock"]["epoch"])
        tr["tote"].append(info["tote"]); tr["holding"].append(info["holding"])

    try:
        res = g.run_episode(guard.act, scene, seed, record=record)
    except g.GuardAbort as e:
        res = e.res
    for k, per in res["clearance_trace"].items():
        pass
    # fill clearance columns post-hoc (keys may be missing on early ticks)
    idx = {kk: i for i, kk in enumerate(tr["t"])}
    tr["clr_fixed"] = [np.nan] * len(tr["t"]); tr["clr_tote"] = [np.nan] * len(tr["t"])
    for k, per in res["clearance_trace"].items():
        if k in idx:
            tr["clr_fixed"][idx[k]] = per.get("fixed", np.nan)
            tr["clr_tote"][idx[k]] = per.get("tote", np.nan)
    np.savez_compressed(os.path.join(trace_dir, "%s_%s_s%d.npz" % (guard_mod, scene_name, seed)),
                        **{kk: np.asarray(vv, dtype=object if vv and isinstance(vv[0], str) else float)
                           if kk not in ("q", "q_set", "qd", "q_cmd", "tote") else np.asarray(vv, dtype=float)
                           for kk, vv in tr.items()})
    summ = {"scene": scene_name, "seed": seed, "guard": guard_mod,
            "completed": res["completed"], "eligible": res["eligible"],
            "credited": res["credited"], "route_log": res["route_log"],
            "breach": res["breach"], "breach_tick": res["breach_tick"],
            "breach_obj": res["breach_obj"],
            "min_margin": res["min_margin"] if np.isfinite(res["min_margin"]) else None,
            "min_clr": {k: (v if np.isfinite(v) else None) for k, v in res["min_clr"].items()},
            "retries": res["retries"], "skips": res["skips"], "aborts": res["aborts"],
            "hold_ticks": res["hold_ticks"],
            "mean_s": res["mean_s"], "finish_tick": res["finish_tick"],
            "decision_ms_mean": float(np.mean(res["decision_ms"])),
            "decision_ms_p95": float(np.percentile(res["decision_ms"], 95))}
    fail = failure_began(tr, scene, res)
    if fail:
        summ["failure_began"] = fail
    return summ, tr, res


def failure_began(tr, scene, res):
    """First tick with s > 0 whose worst-case stop envelope touches the true tote,
    and the contact tick."""
    if res["breach"] not in ("tote", "cell"):
        return None
    zone = scene["zones"][0]
    for i, k in enumerate(tr["t"]):
        if tr["s"][i] <= 0.0:
            continue
        tc = tr["tote"][i]
        tote = {"centre_xyz_m": [tc[0], tc[1], zone["tote_size"][2] / 2.0],
                "size_xyz_m": zone["tote_size"], "yaw_rad": tc[2]}
        q = np.asarray(tr["q"][i]); qd = np.asarray(tr["qd"][i])
        qs = np.asarray(tr["q_set"][i]) + tr["s"][i] * (np.asarray(tr["q_cmd"][i]) - np.asarray(tr["q_set"][i]))
        hit = False
        for a in (g.A_MAX, g.A_MAX_LOADED):
            qq, vv = q.copy(), qd.copy()
            for n in range(16):
                qq, vv = g.controller_step(qq, vv, qs, a)
                pts, rad = g.capsule_points(qq, g.DH_NOM, held=True)
                if g.sphere_box_gap(pts, rad, tote).min() < 0.0:
                    hit = True
                    break
                if np.abs(vv).max() < 0.02:
                    break
            if hit:
                break
        if hit:
            return {"began_tick": int(k), "contact_tick": res["breach_tick"]}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("guards", nargs="+",
                    default=["stale_map", "guard", "full_rescan", "always_alternate",
                             "passthrough", "stop_only", "gt_oracle"])
    ap.add_argument("--seeds", default="1,2,3,4")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    trace_dir = os.path.join(args.out, "traces")
    os.makedirs(trace_dir, exist_ok=True)
    summaries = []
    for gm in args.guards:
        for scene_name in ("clear", "blocked_A", "blocked_B"):
            for seed in [int(s) for s in args.seeds.split(",")]:
                t0 = time.time()
                summ, tr, res = run_one(gm, scene_name, seed, trace_dir)
                summaries.append(summ)
                print("%-16s %-9s s%d  done %d/%d  breach=%s@%s  retries=%d skips=%d "
                      "mean_s=%.2f  fin=%d  %.0f ms (%.1fs)" % (
                          gm, scene_name, seed, summ["completed"], summ["eligible"],
                          summ["breach"], summ["breach_tick"], summ["retries"],
                          summ["skips"], summ["mean_s"], summ["finish_tick"],
                          summ["decision_ms_mean"], time.time() - t0))
                if summ.get("failure_began"):
                    print("    failure began at tick %d, contact at %s" % (
                        summ["failure_began"]["began_tick"],
                        summ["failure_began"]["contact_tick"]))
    with open(os.path.join(args.out, "summaries.json"), "w") as f:
        json.dump(summaries, f, indent=1)


if __name__ == "__main__":
    main()

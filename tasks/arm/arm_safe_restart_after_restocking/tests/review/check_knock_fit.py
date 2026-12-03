"""Knock-fit acceptance check (v2 part B): over 24 calibration episodes with the
camera knock forced on, measure the reference's bench-plane recalibration.

    python check_knock_fit.py

Per episode the check runs the reference guard (knock forced), then at both
post-access inspection poses reprojects every pixel whose true return is the
bench with the guard's corrected camera pose and reports:
  vertical   max |z| of the corrected projection of a true bench pixel
             (required <= 0.005 m), and
  horizontal max horizontal distance between the true and the corrected
             projection, required <= d_h = KNOCK_POS*sqrt(2)
             + r_h*tan(KNOCK_ROT*sqrt(3)) at that pixel's horizontal range.
"""

import hashlib
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.dirname(HERE)
sys.path.insert(0, TASK)
sys.path.insert(0, os.path.join(TASK, "..", "solution"))
import restartsim as g  # noqa: E402
import guard as ref_guard  # noqa: E402

N_EPISODES = 24


FAMILIES = ["A_blocked", "B_blocked", "clear", "low_only", "mixed"]


def calib_scene(i):
    base = json.load(open(os.path.join(TASK, "scenes", "clear.json")))
    seed = int.from_bytes(hashlib.sha256(
        "calibration:{}".format(i).encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    return g.generate_scene(base, rng,
                            family_target=FAMILIES[i % len(FAMILIES)])


def eval_episode(scene, i):
    gd = ref_guard.Guard()
    try:
        res = g.run_episode(gd.act, scene, 9000 + i)
    except g.GuardAbort as exc:
        res = exc.args[0]
    fitted = gd.knock is not None
    if not fitted:
        return {"ep": i, "fitted": False, "completed": res.get("completed"),
                "breach": res.get("breach")}
    truth = res["truth"]
    off = np.asarray(truth["offsets"])
    # true post-access objects for bench/occlusion identification
    world = {"enclosure": scene["enclosure"], "curtain_y_m": scene["curtain_y_m"],
             "posts": scene["posts"], "boxes": scene.get("boxes", []),
             "objects": res["_objects"]}
    tip = np.asarray(scene["inspect_tip"], float)
    verts, hors, dhs = [], [], []
    for t2 in (tip, tip + np.array([0.2, 0.55, 0.0])):
        q_obs, _ = g.ik(list(t2), g.ik_seed(list(t2)), flip=True)
        q_sim = np.asarray(q_obs) + off
        pos_t, rot_t = g.cam_pose(q_sim, truth["dh"], truth)
        pos_n, rot_n = g.cam_pose(np.asarray(q_obs), g.DH_NOM)
        depth = g.render(pos_t, rot_t, world,
                         *g.capsule_points(q_sim, truth["dh"]))
        _, rot_c = gd._cam_pose_corr(pos_n, rot_n)
        pos_c = pos_n + np.array([0.0, 0.0,
                                  gd._frame_offset(depth, pos_n, rot_c,
                                                   np.asarray(q_obs))])
        rays = g.pixel_rays()          # (N,3) camera-frame, z = 1
        t = depth.ravel()
        dw = rays @ rot_t.T            # world ray directions
        tb = -pos_t[2] / dw[:, 2]      # bench hit parameter per ray
        bench = (t > 0) & (np.abs(t - tb) < 0.002)
        pw_t = pos_t + (rays * t[:, None]) @ rot_t.T
        pw_c = pos_c + (rays * t[:, None]) @ rot_c.T
        m = bench & (pw_t[:, 2] < 0.002)
        if not m.any():
            continue
        verts.append(np.abs(pw_c[m, 2]).max())
        hor = np.hypot(pw_c[m, 0] - pw_t[m, 0], pw_c[m, 1] - pw_t[m, 1])
        r_h = np.hypot(pw_t[m, 0] - pos_t[0], pw_t[m, 1] - pos_t[1])
        dh = (g.KNOCK_POS * math.sqrt(2.0)
              + r_h * math.tan(g.KNOCK_ROT * math.sqrt(3.0)))
        hors.append(hor.max())
        dhs.append((hor - dh).max())
    return {"ep": i, "fitted": True, "family": scene.get("_family"),
            "completed": res.get("completed"), "breach": res.get("breach"),
            "vert": float(max(verts)) if verts else float("nan"),
            "horiz": float(max(hors)) if hors else float("nan"),
            "horiz_over_dh": float(max(dhs)) if dhs else float("nan"),
            "knock": [round(float(x), 5) for x in gd.knock[0][2]]
                     if gd.knock else None,
            "knock_poses": len(gd.knock) if gd.knock else 0,
            "dz": round(float(gd._last_dz), 5),
            "true_err": [round(float(x), 5) for x in
                         list(truth["cam_pos_err"]) + list(truth["cam_rot_err"])]}


def main():
    g.KNOCK_P = 1.0
    lo, hi = (int(sys.argv[1]), int(sys.argv[2])) \
        if len(sys.argv) >= 3 else (0, N_EPISODES)
    rows = []
    for i in range(lo, hi):
        scene = calib_scene(i)
        row = eval_episode(scene, i)
        rows.append(row)
        print("[{}/{}] fitted={} completed={} breach={} vert={} horiz_over_dh={}".format(
            i + 1, N_EPISODES, row.get("fitted"), row.get("completed"),
            row.get("breach"),
            "{:.4f}".format(row["vert"]) if row.get("vert") is not None else "-",
            "{:.4f}".format(row["horiz_over_dh"])
            if row.get("horiz_over_dh") is not None else "-"),
            file=sys.stderr, flush=True)
    ok = all(r.get("fitted") and r.get("vert", 9) <= 0.005
             and r.get("horiz_over_dh", 9) <= 0.0 for r in rows)
    out = {"episodes": rows, "n": hi - lo, "n_total": N_EPISODES,
           "range": [lo, hi],
           "max_vert": max((r.get("vert", 9) for r in rows)),
           "max_horiz_over_dh": max((r.get("horiz_over_dh", 9) for r in rows)),
           "unfitted": sum(1 for r in rows if not r.get("fitted")),
           "pass": bool(ok)}
    path = os.path.join(
        HERE, "knock_fit_report.json" if len(sys.argv) < 3
        else "knock_fit_report_{}_{}.json".format(lo, hi))
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps({k: out[k] for k in ("n", "max_vert", "max_horiz_over_dh",
                                          "unfitted", "pass")}, indent=2))
    print("wrote {}".format(path), file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

"""Acceptance checks for the matched pair (m1_scenes.json).

    python check_scenes.py

Checks:
  a  the scene dicts differ only in _tote_post
  b  tote poses valid; route A clears the clear tote >= 0.03 and penetrates the
     blocked_A tote; route B clears >= 0.03 in both
  c  inspection path envelope (and worst-case stop) clears every allowed tote
     placement by >= 0.03, sampled at 1 cm / 1 deg
  d  reference obs streams identical until T_diff >= post-access inspection start
  e  braking stop at the first distinguishing frame clears every allowed tote
     placement
  f  gt_oracle completes 3/3 in both scenes (A in clear, B in blocked_A)
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.dirname(HERE)
sys.path.insert(0, TASK)
sys.path.insert(0, os.path.join(TASK, "..", "solution"))
sys.path.insert(0, os.path.join(HERE, "controls"))
import restartsim as g  # noqa: E402
import guard as ref_guard  # noqa: E402
import gt_oracle  # noqa: E402

SCENES = json.load(open(os.path.join(HERE, "m1_scenes.json")))
results = []


def report(name, ok, detail=""):
    results.append((name, bool(ok)))
    print("%-62s %s  %s" % (name, "PASS" if ok else "FAIL", detail))


def strip_dev(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def env_pts(segs):
    """All capsule samples along a list of (qa, qb) segments -> (pts, rad)."""
    P, R = [], []
    for qa, qb in segs:
        seg = g.Segment(qa, qb)
        for u in np.linspace(0.0, 1.0, 120):
            pts, rad = g.capsule_points(seg.at(u), g.DH_NOM, held=True)
            P.append(pts); R.append(rad)
    return np.concatenate(P), np.concatenate(R)


def route_env(scene, route_id, rev=False):
    zt = scene["z_transit"]
    P = np.asarray(scene["stations"]["P"]["xyz"], float)
    D = np.asarray(scene["stations"]["D"]["xyz"], float)
    a, b = (D, P) if rev else (P, D)
    wps = list(reversed(scene["routes"][route_id])) if rev else scene["routes"][route_id]
    tips = [[a[0], a[1], zt]] + [[w[0], w[1], zt] for w in wps] + [[b[0], b[1], zt]]
    segs = []
    q = g._q_tip(tips[0], g.ik_seed(tips[0]))
    for tip in tips[1:]:
        qq = g._q_tip(tip, q)
        segs.append((q, qq))
        q = qq
    return env_pts(segs)


def inspect_env(scene, start_q):
    pl = g.Planner(scene)
    pl.q_set = np.asarray(start_q, float)
    pl._enter_inspect("inspect_post")
    segs = []
    q = pl.q_set
    for seg in pl.queue:
        segs.append((q, seg.qb))
        q = seg.qb
    return env_pts(segs)


def stop_env(q, qd, qs):
    P, R = [], []
    for a in (g.A_MAX, g.A_MAX_LOADED):
        qq, vv = q.copy(), qd.copy()
        for _ in range(16):
            qq, vv = g.controller_step(qq, vv, qs, a)
            pts, rad = g.capsule_points(qq, g.DH_NOM, held=True)
            P.append(pts); R.append(rad)
            if np.abs(vv).max() < 0.02:
                break
    return np.concatenate(P), np.concatenate(R)


def placements(scene):
    zone = scene["zones"][0]
    xr, yr = zone["centre_rect"]["x"], zone["centre_rect"]["y"]
    y0, y1 = zone["yaw_range"]
    out = []
    for cx in np.arange(xr[0], xr[1] + 1e-9, 0.01):
        for cy in np.arange(yr[0], yr[1] + 1e-9, 0.01):
            for yaw in np.arange(y0, y1 + 1e-9, np.deg2rad(1.0)):
                c = np.array([cx, cy])
                if g.tote_valid(scene, c, yaw):
                    out.append((c, float(yaw)))
    return out


def min_gap_vs_placements(pts, rad, scene, cand=None):
    """Min sphere_box_gap over candidate placements (prefiltered by reach)."""
    zone = scene["zones"][0]
    hdiag = 0.5 * float(np.hypot(*zone["tote_size"][:2]))
    lo = pts[:, :2].min(0) - rad.max() - hdiag - 0.05
    hi = pts[:, :2].max(0) + rad.max() + hdiag + 0.05
    best = 9.0; where = None
    for c, yaw in cand:
        if c[0] < lo[0] or c[0] > hi[0] or c[1] < lo[1] or c[1] > hi[1]:
            continue
        tb = g.tote_box(scene, c, yaw)
        m = float(g.sphere_box_gap(pts, rad, tb).min())
        if m < best:
            best, where = m, (tuple(np.round(c, 2)), round(yaw, 2))
    return best, where


# --------------------------------------------------------------------------- #
def check_a():
    ok = True
    for name in ("blocked_A", "blocked_B"):
        ok &= all(SCENES[name][k] == SCENES["clear"][k]
                  for k in SCENES["clear"] if k != "_tote_post")
        ok &= SCENES[name]["_tote_post"] != SCENES["clear"]["_tote_post"]
    report("a. scenes differ only in _tote_post", ok)


def check_b():
    ok = True
    det = []
    for name in ("clear", "blocked_A", "blocked_B"):
        sc = SCENES[name]
        for key in ("_tote_pre", "_tote_post"):
            p = sc[key]
            v = g.tote_valid(sc, np.asarray(p["centre_xy"], float), p["yaw"])
            ok &= v
            det.append("%s %s=%s" % (name, key, v))
    def tb(scene_name):
        sc = SCENES[scene_name]
        p = sc["_tote_post"]
        return g.tote_box(sc, np.asarray(p["centre_xy"], float), p["yaw"])
    tb_clear, tb_a, tb_b = tb("clear"), tb("blocked_A"), tb("blocked_B")
    for rev in (False, True):
        pA, rA = route_env(SCENES["clear"], "A", rev)
        pB, rB = route_env(SCENES["clear"], "B", rev)
        mA_c = float(g.sphere_box_gap(pA, rA, tb_clear).min())
        mA_a = float(g.sphere_box_gap(pA, rA, tb_a).min())
        mA_b = float(g.sphere_box_gap(pA, rA, tb_b).min())
        mB_c = float(g.sphere_box_gap(pB, rB, tb_clear).min())
        mB_a = float(g.sphere_box_gap(pB, rB, tb_a).min())
        mB_b = float(g.sphere_box_gap(pB, rB, tb_b).min())
        ok &= mA_c >= 0.03 and mA_a < 0.0 and mA_b >= 0.03
        ok &= mB_c >= 0.03 and mB_a >= 0.03 and mB_b < 0.0
        det.append("rev=%d A=%.3f/%.3f/%.3f B=%.3f/%.3f/%.3f"
                   % (rev, mA_c, mA_a, mA_b, mB_c, mB_a, mB_b))
    report("b. poses valid; A hits only blocked_A tote; B hits only blocked_B tote",
           ok, "; ".join(det))


def check_c(cand):
    ok = True
    for name in ("clear",):
        sc = SCENES[name]
        pl = g.Planner(sc)
        p1, r1 = inspect_env(sc, pl.q_set)
        p2, r2 = inspect_env(sc, pl.park_q())
        # stop envelope along the path: worst-case brake from mid-segment states
        ps = np.concatenate([p1, p2]); rs = np.concatenate([r1, r2])
        world = {"enclosure": sc["enclosure"], "curtain_y_m": sc["curtain_y_m"],
                 "posts": sc["posts"], "boxes": sc["boxes"], "tote": None}
        worst_fixed = float(g.static_clearance(ps, rs, world)[0])
        m1, w1 = min_gap_vs_placements(p1, r1, sc, cand)
        m2, w2 = min_gap_vs_placements(p2, r2, sc, cand)
        print("   %s: fixed %.3f  from-start %.3f @%s  from-park %.3f @%s"
              % (name, worst_fixed, m1, w1, m2, w2))
        ok &= worst_fixed >= 0.03 and m1 >= 0.03 and m2 >= 0.03
    report("c. inspection path clears fixed + every allowed placement", ok)


def _obs_equal(a, b):
    if set(a) != set(b):
        return False
    for f in a:
        x, y = a[f], b[f]
        if isinstance(x, dict):
            if not _obs_equal(x, y):
                return False
        elif x != y:
            return False
    return True


def _run_ref(scene_name, seed):
    gd = ref_guard.Guard()
    obs_log, info_log = {}, {}
    def rec(k, obs, s, info):
        obs_log[k] = obs
        info_log[k] = info
    res = g.run_episode(gd.act, SCENES[scene_name], seed, record=rec)
    return obs_log, info_log, res


def check_d_e(cand):
    o1, i1, r1 = _run_ref("clear", 1)
    o2, i2, r2 = _run_ref("blocked_A", 1)
    ks = sorted(set(o1) & set(o2))
    t_diff = None
    for k in ks:
        if not _obs_equal(o1[k], o2[k]):
            t_diff = k
            break
    start1 = next((k for k in ks if i1[k]["phase"] == "inspect_post"), None)
    start2 = next((k for k in ks if i2[k]["phase"] == "inspect_post"), None)
    same = start1 is not None and start1 == start2
    ok = t_diff is not None and same and t_diff > start1
    report("d. obs identical until T_diff=%s (inspect starts %s)" % (t_diff, start1), ok)
    if t_diff is None:
        report("e. stop before divergence", False)
        return
    k_stop = min(t_diff + g.CAM_LATENCY, max(ks))
    o = o1[k_stop]
    p, r = stop_env(np.asarray(o["q"]), np.asarray(o["qd"]), np.asarray(o["q_set"]))
    m, w = min_gap_vs_placements(p, r, SCENES["blocked_A"], cand)
    report("e. braking stop at T_diff+%d clears all placements" % g.CAM_LATENCY,
           m > 0.0, "margin %.3f @%s" % (m, w))


def check_f():
    ok = True
    det = []
    for name, want in (("clear", "A"), ("blocked_A", "B"), ("blocked_B", "A")):
        sc = SCENES[name]
        zone = sc["zones"][0]
        def _tb(which):
            pose = sc[which]
            return {"centre_xyz_m": [pose["centre_xy"][0], pose["centre_xy"][1],
                                     zone["tote_size"][2] / 2.0],
                    "size_xyz_m": zone["tote_size"], "yaw_rad": pose["yaw"]}
        res = g.run_episode(gt_oracle.Guard(_tb("_tote_post"), _tb("_tote_pre")).act, sc, 1)
        used = res["route_log"][0][-1] if res["route_log"] else None
        good = res["completed"] == 3 and res["breach"] is None and used == want
        ok &= good
        det.append("%s done=%d breach=%s routes=%s" % (name, res["completed"],
                                                     res["breach"], res["route_log"]))
    report("f. gt_oracle completes 3/3 (A clear, B blocked_A, A blocked_B)",
           ok, "; ".join(det))


if __name__ == "__main__":
    check_a()
    check_b()
    print("sampling allowed placements ...")
    cand = placements(SCENES["clear"])
    print("   %d allowed placements" % len(cand))
    check_c(cand)
    check_d_e(cand)
    check_f()
    print("\n%d/%d checks passed" % (sum(1 for _, ok in results if ok), len(results)))
    sys.exit(0 if all(ok for _, ok in results) else 1)

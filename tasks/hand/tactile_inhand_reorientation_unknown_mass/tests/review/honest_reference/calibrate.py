"""Twin calibration from the practice logs (agent-legal).

Replays each practice log open-loop in the payload-only twin built with
that part's TRUE parameters (truth.json), and grid-searches the object
geom's contact parameters:

    solref  timeconst {0.002, 0.004, 0.006, 0.01, 0.02} (dampratio 1)
    solimp  dmin {0.8, 0.9, 0.95} x dmax {0.95, 0.99} x width {0.001, 0.005}
    condim  {3, 4, 6}

Objective per setting: mean over logs of (mean object orientation error
+ 10 x mean object position error in metres) over the first 2 s of each
log's contact phase (logged pad pressure above 0.5 N), plus pad
normal-force RMSE vs the logged tactile. Writes the best setting to
twin_params.json next to this file (or --out).

    python3 calibrate.py [--jobs 2]
"""

import argparse
import itertools
import json
import os
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor

import mujoco as mj
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import honest  # noqa: E402

PAYLOAD = honest.PAYLOAD
PRACTICE = os.path.join(PAYLOAD, "practice")
SUBSTEPS = honest.SUBSTEPS

TIMECONSTS = (0.002, 0.004, 0.006, 0.01, 0.02)
DMINS = (0.8, 0.9, 0.95)
DMAXS = (0.95, 0.99)
WIDTHS = (0.001, 0.005)
CONDIMS = (3, 4, 6)
WINDOW_TICKS = 100  # 2 s at 50 Hz
SHAPES = ("cuboid", "bracket", "mug")
LOGS = [(s, m) for s in SHAPES
        for m in ("hold_still", "yaw_sweep", "flip_attempt")]


def load_log(shape, name):
    rows = [json.loads(l) for l in open(
        os.path.join(PRACTICE, shape, f"{name}.jsonl"))]
    return rows[0], rows[1:]


def truth_twin_xml(truth):
    """Payload twin MJCF with the part's true physical parameters; the
    object geom's contact params are patched per setting afterward."""
    obj = os.path.join(PAYLOAD, "objects", "catalog",
                       f"{truth['shape']}.obj")
    src = os.path.join(PAYLOAD, "hand", "leap_hand", "right_hand.xml")
    root = ET.parse(src).getroot()
    root.find("compiler").set(
        "meshdir", os.path.join(os.path.dirname(src), "assets"))
    s = float(truth["scale"])
    ET.SubElement(root.find("asset"), "mesh", name="object_mesh",
                  file=obj, scale=f"{s} {s} {s}")
    body = ET.SubElement(root.find("worldbody"), "body",
                         name="object", pos="0 0 0.3")
    ET.SubElement(body, "freejoint", name="object_pose")
    com = [s * c for c in truth["com"]]
    inertia = [s * s * v for v in truth["fullinertia"]]
    ET.SubElement(body, "inertial", pos=" ".join(map(str, com)),
                  mass=str(truth["mass_kg"]),
                  fullinertia=" ".join(map(str, inertia)))
    ET.SubElement(body, "geom", name="object_geom", type="mesh",
                  mesh="object_mesh",
                  friction=" ".join(map(str, truth["friction"])))
    honest._insert_frames(root)
    return ET.tostring(root, encoding="unicode")


def _xyzw_to_wxyz(q):
    q = np.asarray(q, dtype=float)
    return q[[3, 0, 1, 2]]


def _palm_pose(m, d):
    site = d.site("palm")
    q = np.empty(4)
    mj.mju_mat2Quat(q, site.xmat.reshape(3, 3).ravel())
    return site.xpos.copy(), q


def _pad_normals(m, d, tip_geoms, pad_sites, half=0.008):
    normal = np.zeros(4)
    force = np.zeros(6)
    for k in range(d.ncon):
        con = d.contact[k]
        tip = con.geom1 if con.geom1 in tip_geoms else (
            con.geom2 if con.geom2 in tip_geoms else -1)
        if tip < 0:
            continue
        pad = int(np.flatnonzero(tip_geoms == tip)[0])
        mj.mj_contactForce(m, d, k, force)
        site = pad_sites[pad]
        frame = d.site(site).xmat.reshape(3, 3)
        u = frame.T @ (con.pos - d.site(site).xpos)
        if (abs(u[0]) <= half and abs(u[1]) <= half
                and -0.005 <= u[2] <= 0.003):
            normal[pad] += abs(force[0])
    return normal


def eval_log(xml, params, shape, name):
    """One log under one setting: open-loop action replay, pose + pad
    errors over the first 2 s of the contact phase."""
    tc, dmin, dmax, width, condim = params
    root = ET.fromstring(xml)
    geom = root.find(".//geom[@name='object_geom']")
    geom.set("solref", f"{tc} 1")
    geom.set("solimp", f"{dmin} {dmax} {width} 0.5 2")
    geom.set("condim", str(condim))
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mj.MjData(m)
    qa = int(m.jnt_qposadr[m.joint("object_pose").id])
    _, ticks = load_log(shape, name)
    press = [np.asarray(t["obs"]["tactile"]["pressure"]).sum()
             for t in ticks]
    c0 = next((i for i, p in enumerate(press) if p > 0.5), 0)
    win = ticks[c0:c0 + WINDOW_TICKS]
    if len(win) < 2:
        return None
    # Init: window's first tick at its true pose; joints = logged q.
    t0 = win[0]
    d.qpos[:qa] = np.asarray(t0["obs"]["q"])
    mj.mj_forward(m, d)
    pp, pq = _palm_pose(m, d)
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, pq)
    rot = rot.reshape(3, 3)
    d.qpos[qa:qa + 3] = pp + rot @ np.asarray(t0["true"]["pos_palm"])
    obj_q = np.empty(4)
    mj.mju_mulQuat(obj_q, pq, _xyzw_to_wxyz(t0["true"]["quat_xyzw_palm"]))
    d.qpos[qa + 3:qa + 7] = obj_q
    d.qvel[:] = 0
    mj.mj_forward(m, d)
    pad_sites = np.array([m.site(f"pad_{n}").id for n in
                          ("if_tip", "mf_tip", "rf_tip", "th_tip")])
    tip_geoms = np.array([m.geom(n).id for n in
                          ("if_tip", "mf_tip", "rf_tip", "th_tip")])
    errs_o, errs_p, press_sq = [], [], []
    for t in win[1:]:
        d.ctrl[:] = np.clip(np.asarray(t["action"]["q"]),
                            *m.actuator_ctrlrange.T)
        mj.mj_step(m, d, SUBSTEPS)
        pp, pq = _palm_pose(m, d)
        qc = np.empty(4)
        mj.mju_negQuat(qc, pq)
        q_rel = np.empty(4)
        mj.mju_mulQuat(q_rel, qc, d.qpos[qa + 3:qa + 7])
        dq = abs(float(np.dot(q_rel, _xyzw_to_wxyz(
            t["true"]["quat_xyzw_palm"]))))
        errs_o.append(2 * np.arccos(min(dq, 1.0)))
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, pq)
        pred_rel = rot.reshape(3, 3).T @ (d.qpos[qa:qa + 3] - pp)
        errs_p.append(float(np.linalg.norm(
            pred_rel - np.asarray(t["true"]["pos_palm"]))))
        pred = _pad_normals(m, d, tip_geoms, pad_sites)
        logged = np.asarray(t["obs"]["tactile"]["pressure"]
                            ).reshape(4, -1).sum(1)
        press_sq.extend((pred - logged) ** 2)
    return (float(np.mean(errs_o)) + 10 * float(np.mean(errs_p)),
            float(np.sqrt(np.mean(press_sq))))


def eval_setting(params):
    tc, dmin, dmax, width, condim = params
    pose_terms, rmses = [], []
    for shape, name in LOGS:
        truth = json.load(open(os.path.join(
            PRACTICE, shape, "truth.json")))
        r = eval_log(truth_twin_xml(truth), params, shape, name)
        if r is None:
            continue
        pose_terms.append(r[0])
        rmses.append(r[1])
    pose_obj = float(np.mean(pose_terms)) if pose_terms else 1e9
    rmse = float(np.mean(rmses)) if rmses else 1e9
    return {"params": list(params), "pose_obj": round(pose_obj, 5),
            "press_rmse_n": round(rmse, 5), "n_logs": len(pose_terms),
            "objective": round(pose_obj + rmse, 5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "twin_params.json"))
    args = ap.parse_args()
    settings = list(itertools.product(
        TIMECONSTS, DMINS, DMAXS, WIDTHS, CONDIMS))
    with ProcessPoolExecutor(args.jobs) as ex:
        results = list(ex.map(eval_setting, settings))
    def_res = eval_setting((0.02, 0.9, 0.95, 0.001, 3))
    results.sort(key=lambda r: r["objective"])
    report = {"best": results[0], "top5": results[:5],
              "mujoco_default": def_res}
    print(json.dumps(report, indent=2))
    best = results[0]["params"]
    params = {"solref": [best[0], 1.0],
              "solimp": [best[1], best[2], best[3], 0.5, 2],
              "condim": int(best[4])}
    with open(args.out, "w") as f:
        json.dump(params, f, indent=2)
    print("wrote", args.out, params)


if __name__ == "__main__":
    main()

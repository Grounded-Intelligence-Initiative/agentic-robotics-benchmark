"""Diff the hidden training cell's model vs the payload twin (published=True).

For training-pool parts, sets the twin's object scale/mass/COM/friction
(and, for the ceiling variant, fullinertia) to the episode's TRUE values,
then diffs every MjModel array field by field. The intended remaining
differences are the per-unit hand nuisance (encoder offsets, gain_scale,
dead taxels, taxel bias) and nothing else.

Then replays a practice q_cmd sequence open-loop in both models from the
cell's settled state and reports object pose divergence per tick.

Usage (repo root, inside the task image):
    INHAND_LEAP_DIR=$T/tests/leap_hand \
        python3 tests/review/honest_reference/model_diff_pub.py
"""

import json
import os
import sys

import mujoco as mj
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(TASK, "solution", "oracle"))
sys.path.insert(0, os.path.join(TASK, "tests"))
sys.path.insert(0, HERE)

from inhandcell import cell as cellmod, catalog, config, sampling, quat  # noqa: E402
import honest  # noqa: E402

POOL = os.path.join(TASK, "environment", "training_ground", "pool.json")
PRACTICE = os.path.join(TASK, "environment", "setup", "payload", "practice")

SUBSTEPS = 10
PREFIXES = ("opt.",) + tuple(p + "_" for p in (
    "geom", "body", "jnt", "dof", "actuator", "sensor", "sensordata",
    "site", "cam", "mesh", "pair", "exclude", "eq", "tendon", "wrap",
    "mat", "light", "hfield", "tex", "skin", "key", "name", "stat"))

SCALARS = ("nq", "nv", "nu", "na", "nbody", "nbvh", "ngeom", "njnt",
           "nmesh", "nsensor", "nsensordata", "nsite", "ncam", "nmat",
           "npair", "nexclude", "neq", "ntendon", "nwrap", "nkey",
           "nM", "nflex", "nhfield", "ntex", "nskin", "nmocap")


def opt_fields(model):
    o = model.opt
    out = {}
    for f in dir(o):
        if f.startswith("_"):
            continue
        v = getattr(o, f)
        if isinstance(v, (int, float)):
            out["opt." + f] = v
        elif isinstance(v, np.ndarray) and v.dtype != object:
            out["opt." + f] = np.asarray(v)
    return out


def model_arrays(model):
    out = dict(opt_fields(model))
    for a in dir(model):
        if a.startswith("_") or not a.startswith(PREFIXES[1:]):
            continue
        try:
            v = getattr(model, a)
        except Exception:
            continue
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.dtype != object:
            out[a] = v
    return out


def diff_models(name, m1, m2, atol=0.0):
    """Field-by-field diff; returns [(field, shape_info, max_abs_diff)]."""
    a1, a2 = model_arrays(m1), model_arrays(m2)
    out = []
    for k in sorted(set(a1) | set(a2)):
        if k not in a1:
            out.append((k, "only in twin", None))
            continue
        if k not in a2:
            out.append((k, "only in cell", None))
            continue
        x, y = np.asarray(a1[k]), np.asarray(a2[k])
        if x.shape != y.shape:
            out.append((k, f"shape {x.shape} vs {y.shape}", None))
            continue
        d = np.abs(x.astype(float) - y.astype(float))
        md = float(d.max()) if d.size else 0.0
        if md > atol:
            i = int(d.argmax())
            out.append((k, f"idx {i}", md))
    for k in SCALARS:
        v1, v2 = getattr(m1, k, None), getattr(m2, k, None)
        if v1 != v2:
            out.append((k, f"{v1} vs {v2}", None))
    return out


def obj_adr(model):
    j = model.joint("object_pose").id
    return (int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j]))


def replay_divergence(cell, twin_model, actions, ticks=100):
    """Step cell.data and a twin MjData with the same ctrl sequence from
    the cell's settled state; per-tick object pos/quat divergence."""
    m1, d1 = cell.model, cell.data
    d2 = mj.MjData(twin_model)
    if twin_model.nq != m1.nq or twin_model.nv != m1.nv:
        return {"error": f"nq/nv mismatch {m1.nq},{m1.nv} vs "
                         f"{twin_model.nq},{twin_model.nv}"}
    d2.qpos[:] = d1.qpos
    d2.qvel[:] = d1.qvel
    qa1, _ = obj_adr(m1)
    qa2, _ = obj_adr(twin_model)
    rows = []
    for t in range(min(ticks, len(actions))):
        ctrl = np.clip(np.asarray(actions[t], float),
                       m1.actuator_ctrlrange[:, 0],
                       m1.actuator_ctrlrange[:, 1])
        d1.ctrl[:] = ctrl
        d2.ctrl[:] = np.clip(ctrl, twin_model.actuator_ctrlrange[:, 0],
                             twin_model.actuator_ctrlrange[:, 1])
        for _ in range(SUBSTEPS):
            mj.mj_step(m1, d1)
            mj.mj_step(twin_model, d2)
        p1, q1 = d1.qpos[qa1:qa1 + 3], d1.qpos[qa1 + 3:qa1 + 7]
        p2, q2 = d2.qpos[qa2:qa2 + 3], d2.qpos[qa2 + 3:qa2 + 7]
        pos_err = float(np.linalg.norm(p1 - p2))
        dot = abs(float(np.dot(q1, q2)))
        quat_err = 2.0 * np.arccos(min(1.0, dot))
        rows.append({"t": t, "pos_err_m": pos_err, "quat_err_rad": quat_err})
    return rows


def main():
    pool = json.load(open(POOL))
    hand_seed = int(pool["hand_seed"])
    cfg = config.DEFAULT_CONFIG
    shapes = [("cuboid", 0), ("bracket", 0), ("mug", 0)]
    for shape, idx in shapes:
        seed = int(pool["seeds"][shape][idx])
        ep = sampling.episode_from_seed(seed, cfg, forced_shape=shape)
        cell = cellmod.Cell(ep, sampling.hand_nuisance(hand_seed), cfg,
                            leap_dir=os.environ["INHAND_LEAP_DIR"])
        try:
            cell.reset()
        except sampling.TargetsUnavailable:
            print(f"== {shape}[{idx}] TargetsUnavailable"); continue
        sc = ep.scale
        variants = {
            "twin_ud": dict(com=tuple((np.asarray(ep.com) * sc).tolist())),
            "twin_true": dict(
                com=tuple((np.asarray(ep.com) * sc).tolist()),
                fullinertia=tuple(
                    (np.asarray(ep.fullinertia) * sc * sc).tolist())),
        }
        for vname, kw in variants.items():
            twin = honest.build_twin(
                shape, published=True, cfg=cfg, scale=ep.scale,
                mass=ep.mass_kg, friction=ep.friction, **kw)
            print(f"== {shape}[{idx}] {vname} "
                  f"(seed {seed}, scale {ep.scale:.4f}, "
                  f"mass {ep.mass_kg:.4f})")
            diffs = diff_models(vname, cell.model, twin)
            for f, info, md in diffs:
                print(f"   DIFF {f:28s} {info:24s} "
                      + (f"max {md:.6g}" if md is not None else ""))
            if not diffs:
                print("   (identical)")
            print(json.dumps({"shape": shape, "variant": vname,
                              "n_diffs": len(diffs),
                              "diffs": [d[0] for d in diffs]}))
        # stepping test on the true-inertia twin
        twin = honest.build_twin(
            shape, published=True, cfg=cfg, scale=ep.scale,
            mass=ep.mass_kg, friction=ep.friction,
            com=tuple((np.asarray(ep.com) * sc).tolist()),
            fullinertia=tuple(
                (np.asarray(ep.fullinertia) * sc * sc).tolist()))
        log = os.path.join(PRACTICE, shape, "yaw_sweep.jsonl")
        actions = [json.loads(l)["action"]["q"] for l in open(log)
                   if "action" in json.loads(l)]
        rows = replay_divergence(cell, twin, actions)
        if isinstance(rows, dict):
            print("   replay:", rows)
        else:
            for r in rows[::10] + [rows[-1]]:
                print(f"   t={r['t']:3d} pos_err {r['pos_err_m']:.5f} m "
                      f"quat_err {r['quat_err_rad']:.4f} rad")


if __name__ == "__main__":
    main()

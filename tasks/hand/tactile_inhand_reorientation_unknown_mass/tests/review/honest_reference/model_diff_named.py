"""Second-pass diff: hidden cell vs published twin, named elements only.

Physics-relevant fields, matched by name (geoms, bodies, joints/dofs,
actuators); lists names only in one model, then per-field differences
with indices decoded to the owning element's name.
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

from inhandcell import cell as cellmod, config, sampling  # noqa: E402
import honest  # noqa: E402

POOL = os.path.join(TASK, "environment", "training_ground", "pool.json")


def names(model, objtype):
    n = getattr(model, {mj.mjtObj.mjOBJ_GEOM: "ngeom",
                        mj.mjtObj.mjOBJ_BODY: "nbody",
                        mj.mjtObj.mjOBJ_JOINT: "njnt",
                        mj.mjtObj.mjOBJ_ACTUATOR: "nu",
                        mj.mjtObj.mjOBJ_SITE: "nsite",
                        mj.mjtObj.mjOBJ_SENSOR: "nsensor",
                        mj.mjtObj.mjOBJ_MESH: "nmesh"}[objtype])
    return [mj.mj_id2name(model, objtype, i) or f"#{i}" for i in range(n)]


def _fdict(model, fields):
    return {f: getattr(model, f) for f in fields if hasattr(model, f)}


def geom_fields(model):
    return _fdict(model, (
        "geom_type", "geom_contype", "geom_conaffinity", "geom_condim",
        "geom_bodyid", "geom_pos", "geom_quat", "geom_size", "geom_friction",
        "geom_solref", "geom_solimp", "geom_margin", "geom_gap",
        "geom_priority", "geom_solmix", "geom_sameframe",
        "geom_dataid"))


def _avail(m, fields):
    return [f for f in fields if hasattr(m, f)]


def compare_named(m1, m2, objtype, field_fn, fields):
    n1, n2 = names(m1, objtype), names(m2, objtype)
    only1 = [n for n in n1 if n not in n2]
    only2 = [n for n in n2 if n not in n1]
    out = {"only_cell": only1, "only_twin": only2, "field_diffs": []}
    f1, f2 = field_fn(m1), field_fn(m2)
    idx1 = {n: i for i, n in enumerate(n1)}
    idx2 = {n: i for i, n in enumerate(n2)}
    for name in n1:
        if name not in idx2:
            continue
        i, j = idx1[name], idx2[name]
        for f in fields:
            a, b = np.asarray(f1[f][i], float), np.asarray(f2[f][j], float)
            d = np.abs(a - b).max() if a.size else abs(float(a) - float(b))
            if d > 0:
                out["field_diffs"].append(
                    f"  {name:24s} {f:22s} {np.array2string(a, precision=4, max_line_width=200)[:110]}  vs  {np.array2string(b, precision=4, max_line_width=200)[:110]}")
    return out


def main():
    pool = json.load(open(POOL))
    hand_seed = int(pool["hand_seed"])
    cfg = config.DEFAULT_CONFIG
    for shape, idx in [("cuboid", 0), ("bracket", 0), ("mug", 0)]:
        seed = int(pool["seeds"][shape][idx])
        ep = sampling.episode_from_seed(seed, cfg, forced_shape=shape)
        cell = cellmod.Cell(ep, sampling.hand_nuisance(hand_seed), cfg,
                            leap_dir=os.environ["INHAND_LEAP_DIR"])
        cell.reset()
        twin = honest.build_twin(
            shape, published=True, cfg=cfg, scale=ep.scale,
            mass=ep.mass_kg, friction=ep.friction,
            com=ep.com, fullinertia=ep.fullinertia)
        m1, m2 = cell.model, twin
        print(f"===== {shape} =====")
        g = compare_named(m1, m2, mj.mjtObj.mjOBJ_GEOM, geom_fields,
                          _avail(m1, list(geom_fields(m1))))
        print("geoms only in CELL:", g["only_cell"])
        print("geoms only in TWIN:", g["only_twin"])
        for l in g["field_diffs"]:
            print(l)
        # bodies
        bf = lambda m: _fdict(m, (
            "body_pos", "body_quat", "body_ipos", "body_iquat",
            "body_mass", "body_inertia", "body_gravcomp"))
        b = compare_named(m1, m2, mj.mjtObj.mjOBJ_BODY, bf, _avail(m1, list(bf(m1))))
        print("bodies only in CELL:", b["only_cell"])
        print("bodies only in TWIN:", b["only_twin"])
        for l in b["field_diffs"]:
            print(l)
        # joints
        jf = lambda m: _fdict(m, (
            "jnt_pos", "jnt_axis", "jnt_stiffness",
            "jnt_range", "jnt_margin", "jnt_solref_limit",
            "jnt_solimp_limit", "jnt_solref", "jnt_solimp",
            "jnt_limited", "jnt_actfrclimited", "jnt_actfrcrange"))
        j = compare_named(m1, m2, mj.mjtObj.mjOBJ_JOINT, jf, _avail(m1, list(jf(m1))))
        print("joints only in CELL:", j["only_cell"])
        print("joints only in TWIN:", j["only_twin"])
        for l in j["field_diffs"]:
            print(l)
        # dofs via jnt index (same count as jnt dofadr mapping differs)
        df = lambda m: _fdict(m, (
            "dof_damping", "dof_armature", "dof_frictionloss",
            "dof_solref_friction", "dof_solimp_friction",
            "dof_invweight0", "dof_M0"))
        # map dof index -> owning joint name
        def dof_name(m, d):
            ji = int(np.argmax(m.jnt_dofadr > d) - 1) if np.any(m.jnt_dofadr > d) else m.njnt - 1
            return mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, ji) or f"j{ji}"
        ddd = compare_named(m1, m2, mj.mjtObj.mjOBJ_JOINT,
                            lambda m: {k: np.asarray([v[int(m.jnt_dofadr[ji])] for ji in range(m.njnt)]) for k, v in df(m).items()},
                            _avail(m1, list(df(m1))))
        for l in ddd["field_diffs"]:
            print("dof:" + l)
        # actuators
        af = lambda m: _fdict(m, (
            "actuator_gainprm", "actuator_biasprm", "actuator_dynprm",
            "actuator_forcerange", "actuator_ctrlrange", "actuator_gear",
            "actuator_actrange", "actuator_trntype", "actuator_dyntype",
            "actuator_gaintype", "actuator_forcelimited",
            "actuator_ctrllimited", "actuator_actlimited"))
        a = compare_named(m1, m2, mj.mjtObj.mjOBJ_ACTUATOR, af, _avail(m1, list(af(m1))))
        print("actuators only in CELL:", a["only_cell"])
        print("actuators only in TWIN:", a["only_twin"])
        for l in a["field_diffs"]:
            print(l)
        # scalars + option
        print("counts:", {k: (getattr(m1, k), getattr(m2, k)) for k in
              ("nq", "nv", "ngeom", "nmesh", "nsensor", "npair", "nexclude")
              if getattr(m1, k) != getattr(m2, k)})
        for f in dir(m1.opt):
            if f.startswith("_"):
                continue
            v1, v2 = getattr(m1.opt, f), getattr(m2.opt, f)
            if isinstance(v1, (int, float)) and v1 != v2:
                print(f"opt.{f}: {v1} vs {v2}")
            elif isinstance(v1, np.ndarray) and v1.dtype != object:
                d = float(np.abs(v1 - v2).max()) if v1.shape == v2.shape else -1
                if d != 0:
                    print(f"opt.{f}: shape {v1.shape} vs {v2.shape} maxd {d}")
        sys.stdout.flush()


if __name__ == "__main__":
    main()

"""Honest-reference diagnostics ladder (H0 / H1 / H2).

Runs the frozen G3 oracle planner (solution/oracle/oracle_ctrl.py) on the
TRAINING pool's first 2 seeds per shape (12 episodes, training hand from
environment/training_ground/pool.json), each level removing one more piece
of privileged knowledge:

- H0: exact cell model, true full state every tick, but the planner's
  object model uses NOMINAL parameters (scale 1.0, mass = public-catalog
  midpoint, uniform density = COM at the mesh centroid + solid inertia,
  friction = midpoints of the cell's ranges) and zero hand nuisance.
- H1: the planner's model is a PAYLOAD-ONLY twin: built solely from the
  files the agent gets (payload/hand/leap_hand/right_hand.xml +
  hand/cell_frames.xml + objects/catalog/<shape>.obj + catalog.json);
  MuJoCo defaults for anything the payload does not state. The twin is
  fed each tick with the true object pose + velocity (from _gt) and the
  MEASURED q/dq (encoder offsets included).
- H2: H1, but the object pose/velocity is propagated by the twin itself
  (last applied command, joints overwritten by the measured q/dq every
  tick), initialised once from the true pose at t=0.

H0 parameter ablations (H0 landed < 0.45, so which parameters matter):

- H0g:  true scale; mass = catalog midpoint, uniform-density COM/inertia
        (at the true scale), friction midpoints.
- H0gm: true scale + true mass; uniform-density COM/inertia; friction
        midpoints.
- H0gmc: true scale + mass + COM + fullinertia; friction midpoints.
- H0s:  all nominal as H0, but the planner's own safety limits halved
        (10 N object load, 6 N pad — margins, nothing from the cell).

Usage (repo root):
    INHAND_LEAP_DIR=$T/tests/leap_hand \
        python3 tests/review/honest_reference/honest.py \
        --level h0 [--shard K/N] [--jobs 2] [--out rows_h0.jsonl]
"""

import argparse
import dataclasses
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor

import mujoco as mj
import numpy as np
from mujoco import rollout

TASK = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(TASK, "solution", "oracle"))
sys.path.insert(0, os.path.join(TASK, "tests"))

from inhandcell import cell as cellmod, catalog, config, quat, sampling, wire  # noqa: E402
import inhandcell.model as model_mod  # noqa: E402
import oracle_ctrl  # noqa: E402

PAYLOAD = os.path.join(TASK, "environment", "setup", "payload")
POOL = os.path.join(TASK, "environment", "training_ground", "pool.json")
PUBLIC_CATALOG = os.path.join(PAYLOAD, "objects", "catalog", "catalog.json")

STATE = mj.mjtState.mjSTATE_INTEGRATION
SUBSTEPS = 10  # 10 x 2 ms = one 50 Hz control tick

ZERO_NUISANCE = sampling.HandNuisance(
    encoder_offset=(0.0,) * 16, gain_scale=(1.0,) * 16,
    dead_taxels=(), taxel_bias=(0.0,) * 4)


def eval_set(per_shape=2):
    pool = json.load(open(POOL))
    jobs = []
    for shape in pool["shapes"]:
        for idx, seed in enumerate(pool["seeds"][shape][:per_shape]):
            jobs.append((shape, idx, int(seed)))
    return jobs, int(pool["hand_seed"])


def _public_entry(shape):
    return json.load(open(PUBLIC_CATALOG))["shapes"][shape]


def nominal_props(shape, mass_mid, step):
    """Uniform-density COM (voxel centroid) and fullinertia about it."""
    grid, mask, _ = catalog.voxel_grid(shape, step)
    pts = grid[mask.ravel()]
    com = pts.mean(0)
    r = pts - com
    inertia = np.zeros((3, 3))
    for p in r:
        inertia += (p @ p) * np.eye(3) - np.outer(p, p)
    inertia *= mass_mid / len(pts)
    full = (inertia[0, 0], inertia[1, 1], inertia[2, 2],
            inertia[0, 1], inertia[0, 2], inertia[1, 2])
    return com, full


# Ablation levels: which true fields the planner's episode keeps; the rest
# become the public nominal. All levels run the exact cell model with the
# true full state every tick and zero hand nuisance.
KEEP = {"h0": (), "h0s": (), "r0": (),
        "h0g": ("scale",),
        "h0gm": ("scale", "mass_kg"),
        "h0gmc": ("scale", "mass_kg", "com", "fullinertia")}

# R0: robust planning. The frozen G3 planner, true full state every tick,
# but every sampled plan is rolled out over an ensemble of K models drawn
# from the PUBLIC payload ranges only: mass ~ U(catalog mass_range_kg of
# the shape) and scale ~ U(0.9, 1.1) (the catalog's +-10 %). The COM
# distribution and the friction ranges are stated as "not given" in the
# payload, so those ensemble members keep the nominal value: uniform-
# density COM/inertia and the friction midpoints used by every other
# nominal level (they are what an agent's payload twin would use too).
ENSEMBLE_K = int(os.environ.get("INHAND_ENSEMBLE_K", "8"))
ENSEMBLE_RISK = 1.0   # weight on the ensemble max of the safety terms


def ensemble_draws(ep, k):
    """k (scale, mass) draws from the public ranges, seeded per episode."""
    entry = _public_entry(ep.shape)
    lo_m, hi_m = entry["mass_range_kg"]
    rng = np.random.default_rng(ep.seed ^ 0xE05E11E)
    return [(float(rng.uniform(0.9, 1.1)),
             float(rng.uniform(lo_m, hi_m))) for _ in range(k)]


# R1': the ensemble now draws from EVERY published tolerance — scale and
# mass as before, the friction triple, and a COM offset uniform within
# +-com_offset_fraction_max of each half-extent per part axis (all read
# from the public catalog.json).
def ensemble_draws_pub(ep, cfg, k):
    """k (scale, mass, com, friction) draws from the published tolerances."""
    pub = json.load(open(PUBLIC_CATALOG))
    tol = pub["tolerances"]
    entry = pub["shapes"][ep.shape]
    lo_m, hi_m = entry["mass_range_kg"]
    lo_s, hi_s = tol["scale"]
    fr = tol["friction"]
    bound = np.asarray(entry["com_offset_fraction_max"], dtype=float)
    half = np.array([catalog.half_extent(ep.shape, a) for a in np.eye(3)])
    rng = np.random.default_rng(ep.seed ^ 0xE05E11E)
    draws = []
    for _ in range(k):
        s = float(rng.uniform(lo_s, hi_s))
        m = float(rng.uniform(lo_m, hi_m))
        com = tuple((rng.uniform(-1.0, 1.0, 3) * bound * half * s).tolist())
        f = tuple(float(rng.uniform(a, b)) for a, b in (
            fr["sliding"], fr["torsional_m"], fr["rolling_m"]))
        draws.append((s, m, com, f))
    return draws


def _fullinertia_about(com, shape, mass, scale, voxel_m):
    """Uniform-density fullinertia about an off-centre point `com`:
    parallel axis from the centroid inertia."""
    c0, full0 = nominal_props(shape, mass, voxel_m)
    ixx, iyy, izz, ixy, ixz, iyz = full0
    I = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
    I *= scale * scale
    d = np.asarray(com, dtype=float) - np.asarray(c0) * scale
    I += mass * (float(d @ d) * np.eye(3) - np.outer(d, d))
    return (I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2])


def ensemble_episodes(ep, cfg, k):
    """k perturbed planner episodes from the public ranges (see above)."""
    fr = cfg["friction"]
    fr_mid = tuple((a + b) / 2.0 for a, b in (
        fr["sliding"], fr["torsional_m"], fr["rolling_m"]))
    out = []
    for s, m in ensemble_draws(ep, k):
        com, full = nominal_props(ep.shape, m, cfg["mass"]["voxel_m"])
        out.append(dataclasses.replace(
            ep, scale=s, mass_kg=m,
            com=tuple((np.asarray(com) * s).tolist()),
            fullinertia=tuple((np.asarray(full) * s * s).tolist()),
            friction=fr_mid))
    return out


class EnsembleOracle(oracle_ctrl.Oracle):
    """G3 planner scoring each sampled plan over K perturbed models."""

    k = ENSEMBLE_K

    def _build(self, gt):
        super()._build(gt)
        self.models = [self.model]
        self.models += [
            model_mod.build_model(
                model_mod.leap_dir(), ep_k, self._zero_nuisance(),
                config.DEFAULT_CONFIG, extra_xml=oracle_ctrl._pad_sensors)
            for ep_k in ensemble_episodes(
                self.episode, config.DEFAULT_CONFIG, self.k - 1)]

    @staticmethod
    def _zero_nuisance():
        return sampling.HandNuisance(
            encoder_offset=(0.0,) * 16, gain_scale=(1.0,) * 16,
            dead_taxels=(), taxel_bias=(0.0,) * 4)

    def _safety(self, states, sensors, ctrl):
        """The plan-cost safety terms only: per-pad (tip) load, object
        crush load and the drop/rim margins (out of the workspace box)."""
        q = states[:, :, 1 + self.object_qpos:1 + self.object_qpos + 7]
        pos = q[..., :3]
        low = np.maximum(self.palm_pos[2] - 0.012 - pos[..., 2], 0)
        away = np.maximum(
            np.linalg.norm(pos - self.palm_pos, axis=-1) - 0.04, 0)
        box = config.DEFAULT_CONFIG["drop_workspace_box"]
        box_lo = np.array([box["x"][0], box["y"][0], box["z"][0]])
        box_hi = np.array([box["x"][1], box["y"][1], box["z"][1]])
        outside = (np.maximum(box_lo - pos, 0)
                   + np.maximum(pos - box_hi, 0)).sum(-1)
        pads = sensors[:, :, 16:20]
        force = sensors[:, :, 20:116].reshape(
            sensors.shape[0], sensors.shape[1],
            len(oracle_ctrl.CHAINS), oracle_ctrl.CONTACT_SLOTS, 3)
        load = np.abs(force[..., 0]).sum((2, 3))
        pad_over = np.maximum(pads - oracle_ctrl.PAD_STOP, 0).max(-1)
        load_over = np.maximum(load - oracle_ctrl.LOAD_STOP, 0)
        return (1e3 * pad_over.max(1) + 1e3 * load_over.max(1)
                + 50 * load_over.mean(1)
                + 300 * low.max(1) + 200 * away.max(1)
                + 300 * outside.max(1))

    def _plan(self, t):
        full0 = np.empty(mj.mj_stateSize(self.model, oracle_ctrl.SPEC))
        mj.mj_getState(self.model, self.data, full0, oracle_ctrl.SPEC)
        rng = np.random.default_rng(
            (self.seed * 6364136223846793005 + t * 1442695040888963407)
            % (2 ** 63))
        lo, hi = self.ctrlrange.T
        n_s = oracle_ctrl.N_SAMPLES_FLIP if self.goal_is_flip \
            else oracle_ctrl.N_SAMPLES
        hz = oracle_ctrl.HORIZON_FLIP if self.goal_is_flip \
            else oracle_ctrl.HORIZON
        base = self.nominal.copy()
        base[0] = self.last_cmd
        noise = rng.normal(0, oracle_ctrl.SIGMA, (n_s, oracle_ctrl.KNOTS, 16))
        noise[:, 0] = 0
        noise[0] = 0
        knots = np.clip(base[None] + noise, lo, hi)
        ctrl = self._knots_to_ctrl(knots, hz)
        true_ctrl = np.clip(np.clip(ctrl, lo, hi) - self.offset, lo, hi)
        k = len(self.models)
        st, sens = rollout.rollout(
            [m for m in self.models for _ in range(n_s)],
            self.datas,
            np.tile(full0, (k * n_s, 1)),
            np.tile(true_ctrl, (k, 1, 1)))
        st = st[:, 9::10]
        sens = sens[:, 9::10]
        cost = np.mean([self._cost(st[i * n_s:(i + 1) * n_s],
                                 sens[i * n_s:(i + 1) * n_s], true_ctrl)
                        for i in range(k)], axis=0)
        risk = np.max([self._safety(st[i * n_s:(i + 1) * n_s],
                                    sens[i * n_s:(i + 1) * n_s], true_ctrl)
                       for i in range(k)], axis=0)
        cost = cost + ENSEMBLE_RISK * risk
        best_i = int(np.argmin(cost))
        shifted = self._knots_to_ctrl(knots[best_i][None], hz)[0]
        idx = np.clip(np.round(np.linspace(0, hz, oracle_ctrl.KNOTS) * 10)
                      .astype(int) + 9, 0, hz * 10 - 1)
        self.nominal = shifted[idx]
        self.best_ctrl = ctrl[best_i]
        self.best_tick = 0
        return ctrl[best_i, 9]


def nominal_episode(ep, cfg, keep=()):
    """The true episode with every hidden physical draw replaced by the
    public nominal (scale 1.0, catalog mass midpoint, uniform-density
    COM/inertia, friction midpoints), except the fields in `keep`.
    Targets/start stay true."""
    entry = _public_entry(ep.shape)
    mass_mid = sum(entry["mass_range_kg"]) / 2.0
    com, full = nominal_props(ep.shape, mass_mid, cfg["mass"]["voxel_m"])
    fr = cfg["friction"]
    nominal = {
        "scale": 1.0, "mass_kg": mass_mid,
        "com": tuple(com.tolist()), "fullinertia": tuple(full),
        "friction": tuple((lo + hi) / 2.0 for lo, hi in (
            fr["sliding"], fr["torsional_m"], fr["rolling_m"]))}
    return dataclasses.replace(
        ep, **{k: getattr(ep, k) if k in keep else v
               for k, v in nominal.items()})


# ---- payload-only twin -----------------------------------------------------

def _mesh_volume(path):
    verts, faces = [], []
    for line in open(path):
        f = line.split()
        if not f:
            continue
        if f[0] == "v":
            verts.append([float(x) for x in f[1:4]])
        elif f[0] == "f":
            faces.append([int(t.split("/")[0]) - 1 for t in f[1:]])
    v = np.asarray(verts)
    vol = sum(a @ np.cross(b, c) for a, b, c in v[np.asarray(faces)])
    return abs(vol) / 6.0


def _insert_frames(root):
    """Apply payload/hand/cell_frames.xml: each element goes into the body
    its preceding comment names; 'world level' elements go to worldbody."""
    text = open(os.path.join(PAYLOAD, "hand", "cell_frames.xml")).read()
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    frag = ET.fromstring(f"<root>{text}</root>", parser)
    parent = root.find("worldbody")
    for el in frag:
        if not isinstance(el.tag, str):  # comment node
            note = el.text or ""
            m = re.search(r'body name="(\w+)"', note)
            if m:
                parent = root.find(f".//body[@name='{m.group(1)}']")
            elif "world" in note:
                parent = root.find("worldbody")
        else:
            parent.append(el)


# Twin variants: level -> calibrated contact params (twin_params.json,
# written by calibrate.py). Uncalibrated twins keep MuJoCo defaults.
CALIBRATED = {"h1c": True, "h2c": True, "h3": True, "r1": True, "r2": True}
TWIN_LEVELS = ("h1", "h2", "h1c", "h2c", "h3", "r1", "r1p", "r2", "t0", "t1")
PROPAGATED = ("h2", "h2c", "h3", "r2")   # object state carried by the twin


# ---- R2: wrist-camera pose estimation on the twin --------------------------
#
# Render-and-compare. At the first frame: hypotheses = shape x rest
# orientation x yaw (10 deg bins) x scale {0.9, 1.0, 1.1} at the cup
# position; the pose used is the best WITHIN the episode's true shape --
# the global best shape is recorded as the shape-ID diagnostic instead of
# switching the planner's shape (an honest agent that mis-IDs the shape is
# a different failure mode; kept separate so R2 measures tracking only).
# Between frames the twin propagates the object with the applied command;
# on every camera frame a local search (+-0.1 rad about the 3 axes, +-5 mm)
# overwrites the twin object pose whenever it lowers the image loss.

def _render(renderer, model, data):
    renderer.update_scene(data, camera="wrist")
    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
    return renderer.render()


def _loss(a, b):
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


class CameraEstimator:
    """One per episode; holds a nominal search twin per (shape, scale)."""

    def __init__(self, shape_true, shapes, cfg):
        self.shape_true = shape_true
        self.cfg = cfg
        self.cfg_shapes = shapes
        self.twins = {}           # (shape, scale) -> (model, data, renderer)
        self.shape_guess = None
        self.init_err = None
        self.track_errs = []

    def _twin(self, shape, scale):
        key = (shape, scale)
        if key not in self.twins:
            m = build_twin(shape, calibrated=True, cfg=self.cfg, scale=scale)
            d = mj.MjData(m)
            r = mj.Renderer(m, height=self.cfg["camera"]["height"],
                            width=self.cfg["camera"]["width"])
            self.twins[key] = (m, d, r)
        return self.twins[key]

    def _place(self, m, d, quat_c, xy):
        """Bisect the drop height like the cell's placement (no
        interpenetration); returns the resting z or None."""
        tj = m.joint("object_pose").id
        qa = int(m.jnt_qposadr[tj])
        pts = catalog.surface_points(self._shape) * self._scale
        rot = quat.to_matrix(np.asarray(quat_c, dtype=float))
        lowest = (pts @ rot.T)[:, 2].min()

        def pen(z):
            d.qpos[qa:qa + 3] = (xy[0], xy[1], z - lowest)
            d.qpos[qa + 3:qa + 7] = quat_c
            d.qvel[:] = 0
            mj.mj_forward(m, d)
            md = 0.0
            for c in d.contact[:d.ncon]:
                if c.geom1 == self._ogeom or c.geom2 == self._ogeom:
                    md = min(md, c.dist)
            return md

        palm_z = d.body("palm").xpos[2]
        zlo, zhi = palm_z, palm_z + 0.20
        if pen(zhi) < 0:
            return None
        for _ in range(20):
            mid = 0.5 * (zlo + zhi)
            if pen(mid) < 0:
                zlo = mid
            else:
                zhi = mid
        return zhi - lowest

    def init(self, frame, q_meas):
        """Full hypothesis search on the first frame. Returns
        (pos, quat) in the twin world for the planner's shape."""
        entry = _public_entry(self.shape_true)
        best_true = best_any = (np.inf, None)
        cup = np.asarray(self.cfg["cup_xy"])
        for shape in self.cfg_shapes:
            centry = _public_entry(shape)
            sym = {"type": "finite", "quats": centry["symmetry_quats"]}
            mass_mid = sum(centry["mass_range_kg"]) / 2.0
            for scale in (0.9, 1.0, 1.1):
                m, d, r = self._twin(shape, scale)
                self._shape, self._scale = shape, scale
                self._ogeom = m.geom("object_geom").id
                d.qpos[:16] = q_meas
                com, _ = nominal_props(shape, mass_mid,
                                       self.cfg["mass"]["voxel_m"])
                com = np.asarray(com) * scale
                for cls in centry["rest_orientations"]:
                    for b in range(36):
                        cand = sampling.oriented(
                            cls, (b + 0.5) * np.pi / 18, sym,
                            shape, scale, com)
                        z = self._place(m, d, cand, cup)
                        if z is None:
                            continue
                        img = _render(r, m, d)
                        l = _loss(img, frame)
                        pos = np.array([cup[0], cup[1], z])
                        if l < best_any[0]:
                            best_any = (l, (shape, pos, np.asarray(cand)))
                        if shape == self.shape_true and l < best_true[0]:
                            best_true = (l, (shape, pos, np.asarray(cand)))
        self.shape_guess = best_any[1][0] if best_any[1] else None
        return best_true[1]

    def correct(self, model, data, renderer, frame, tqa):
        """Local search around the twin's object pose; overwrite on a
        lower image loss."""
        pos0 = data.qpos[tqa:tqa + 3].copy()
        quat0 = data.qpos[tqa + 3:tqa + 7].copy()
        cur_img = _render(renderer, model, data)
        base = _loss(cur_img, frame)
        best = (base, pos0, quat0)
        cands = []
        for ax in np.eye(3):
            for dth in (-0.1, 0.1):
                qd = quat.from_axis_angle(ax, dth)
                cands.append((pos0, quat.mul(qd, quat0)))
        for i in range(3):
            for s in (-0.005, 0.005):
                p = pos0.copy()
                p[i] += s
                cands.append((p, quat0))
        for p, q in cands:
            data.qpos[tqa:tqa + 3] = p
            data.qpos[tqa + 3:tqa + 7] = q
            mj.mj_forward(model, data)
            l = _loss(_render(renderer, model, data), frame)
            if l < best[0]:
                best = (l, p.copy(), q.copy())
        data.qpos[tqa:tqa + 3] = best[1]
        data.qpos[tqa + 3:tqa + 7] = best[2]
        mj.mj_forward(model, data)


PUBLISHED_CONTACT = {"solref": "0.006 1.0",
                     "solimp": "0.9 0.97 0.001 0.5 2",
                     "condim": "6", "priority": "1"}


def build_twin(shape, calibrated=False, cfg=None, scale=1.0, mass=None,
               published=False, com=None, friction=None, fullinertia=None):
    """A model built only from files the agent receives: the published
    right-hand MJCF + cell_frames.xml additions + the catalog mesh, with
    uniform density at `mass` (default: the public mass midpoint) and the
    mesh scaled by `scale` (the catalog's +-10 %). `calibrated` applies
    twin_params.json contact params and the friction-range midpoints
    instead of MuJoCo defaults. `published` applies the datasheet's
    object contact model and stepping (timestep 0.002) instead; `com`/
    `friction` set a drawn COM offset (inertial frame) and friction
    triple for ensemble draws."""
    entry = _public_entry(shape)
    mass = mass if mass is not None else sum(entry["mass_range_kg"]) / 2.0
    obj = os.path.join(PAYLOAD, "objects", "catalog", f"{shape}.obj")
    density = mass / (_mesh_volume(obj) * scale ** 3)
    src = os.path.join(PAYLOAD, "hand", "leap_hand", "right_hand.xml")
    root = ET.parse(src).getroot()
    root.find("compiler").set(
        "meshdir", os.path.join(os.path.dirname(src), "assets"))
    if published:
        root.find("option").set("timestep", "0.002")
    ET.SubElement(root.find("asset"), "mesh",
                  name="object_mesh", file=obj,
                  **({"scale": f"{scale} {scale} {scale}"} if scale != 1.0
                     else {}))
    body = ET.SubElement(root.find("worldbody"), "body",
                         name="object", pos="0 0 0.3")
    ET.SubElement(body, "freejoint", name="object_pose")
    geom = ET.SubElement(body, "geom", name="object_geom", type="mesh",
                         mesh="object_mesh", density=str(density))
    if calibrated:
        params = json.load(open(os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "twin_params.json")))
        geom.set("solref", " ".join(map(str, params["solref"])))
        geom.set("solimp", " ".join(map(str, params["solimp"])))
        geom.set("condim", str(params["condim"]))
        fr = (cfg or config.DEFAULT_CONFIG)["friction"]
        geom.set("friction", " ".join(str((lo + hi) / 2.0) for lo, hi in (
            fr["sliding"], fr["torsional_m"], fr["rolling_m"])))
    if published:
        for a, v in PUBLISHED_CONTACT.items():
            geom.set(a, v)
    if friction is not None:
        geom.set("friction", " ".join(map(str, friction)))
    if com is not None:
        full = fullinertia if fullinertia is not None else _fullinertia_about(
            com, shape, mass, scale,
            (cfg or config.DEFAULT_CONFIG)["mass"]["voxel_m"])
        geom.attrib.pop("density", None)
        ET.SubElement(body, "inertial", pos=" ".join(map(str, com)),
                      mass=str(mass),
                      fullinertia=" ".join(map(str, full)))
    fr = (cfg or config.DEFAULT_CONFIG)["servo_forcerange"]
    for act in root.find("actuator").findall("position"):
        act.set("forcerange", " ".join(str(v) for v in fr))
    _insert_frames(root)
    oracle_ctrl._pad_sensors(root)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class TwinOracle(oracle_ctrl.Oracle):
    """The frozen planner with build_model swapped for the payload twin."""

    twin_model = None

    def _build(self, gt):
        model = self.twin_model
        real = model_mod.build_model
        model_mod.build_model = lambda *a, **k: model
        try:
            super()._build(gt)
        finally:
            model_mod.build_model = real


class TwinEnsembleOracle(EnsembleOracle):
    """R1: R0's ensemble planner on payload-only twins (the nominal one
    plus K-1 perturbed draws), calibrated to the practice logs. Every
    model_mod.build_model call in EnsembleOracle._build returns the next
    pre-built twin."""

    twin_models = None

    def _build(self, gt):
        it = iter(self.twin_models)
        real = model_mod.build_model
        model_mod.build_model = lambda *a, **k: next(it)
        try:
            super()._build(gt)
        finally:
            model_mod.build_model = real


def _obj_truth(cell, gt):
    """True object qpos/qvel slices of the cell's full state."""
    m = cell.model
    qa = 1 + int(m.jnt_qposadr[m.joint("object_pose").id])
    da = 1 + m.nq + int(m.jnt_dofadr[m.joint("object_pose").id])
    st = np.asarray(gt["state"])
    return st[qa:qa + 7], st[da:da + 6]


def run_episode(level, shape, idx, seed, hand_seed):
    cfg = config.DEFAULT_CONFIG
    ep = sampling.episode_from_seed(seed, cfg, forced_shape=shape)
    cell = cellmod.Cell(ep, sampling.hand_nuisance(hand_seed), cfg,
                        leap_dir=os.environ["INHAND_LEAP_DIR"])
    try:
        obs = cell.reset()
    except sampling.TargetsUnavailable:
        return {"level": level, "shape": shape, "index": idx, "seed": seed,
                "admitted": False, "error": "TargetsUnavailable"}
    ep_nom = nominal_episode(cell.episode, cfg, keep=KEEP.get(level, ()))
    nom_json = ep_nom.to_json()
    zero_json = ZERO_NUISANCE.to_json()

    if level == "h0s":
        # Engineer's 50 % margins on the planner's own safety limits.
        oracle_ctrl.PAD_STOP = 6.0
        oracle_ctrl.LOAD_STOP = 10.0

    if level in KEEP:
        oracle = EnsembleOracle() if level == "r0" else oracle_ctrl.Oracle()
        twin_model = twin_data = None
    else:
        if level == "t0":
            twin_model = build_twin(shape, published=True, cfg=cfg)
            oracle = TwinOracle()
            oracle.twin_model = twin_model
        elif level == "t1":
            sc = cell.episode.scale
            twin_model = build_twin(
                shape, published=True, cfg=cfg, scale=sc,
                mass=cell.episode.mass_kg,
                com=tuple((np.asarray(cell.episode.com) * sc).tolist()),
                friction=cell.episode.friction,
                fullinertia=tuple(
                    (np.asarray(cell.episode.fullinertia) * sc * sc).tolist()))
            oracle = TwinOracle()
            oracle.twin_model = twin_model
        elif level == "r1p":
            # R1': R0's ensemble planner on payload twins carrying the
            # published contact model; ensemble over every tolerance.
            fr = (cfg["friction"])
            fr_mid = tuple((a + b) / 2.0 for a, b in (
                fr["sliding"], fr["torsional_m"], fr["rolling_m"]))
            twins = [build_twin(shape, published=True, cfg=cfg,
                                friction=fr_mid)]
            twins += [build_twin(shape, published=True, cfg=cfg,
                                 scale=s, mass=m, com=c, friction=f)
                      for s, m, c, f in ensemble_draws_pub(
                          cell.episode, cfg, ENSEMBLE_K - 1)]
            twin_model = twins[0]
            oracle = TwinEnsembleOracle()
            oracle.twin_models = twins
        elif level in ("r1", "r2"):
            twins = [build_twin(shape, calibrated=True, cfg=cfg)]
            twins += [build_twin(shape, calibrated=True, cfg=cfg,
                                 scale=s, mass=m)
                      for s, m in ensemble_draws(
                          cell.episode, ENSEMBLE_K - 1)]
            twin_model = twins[0]
            oracle = TwinEnsembleOracle()
            oracle.twin_models = twins
        else:
            twin_model = build_twin(shape, calibrated=level in CALIBRATED,
                                    cfg=cfg)
            oracle = TwinOracle()
            oracle.twin_model = twin_model
        twin_data = mj.MjData(twin_model)
        tj = twin_model.joint("object_pose").id
        tqa = int(twin_model.jnt_qposadr[tj])
        tda = int(twin_model.jnt_dofadr[tj])
        trange = twin_model.actuator_ctrlrange.T
        if level == "r2":
            pub = json.load(open(PUBLIC_CATALOG))["shapes"]
            est = CameraEstimator(shape, list(pub), cfg)
            corr_renderer = mj.Renderer(
                twin_model, height=cfg["camera"]["height"],
                width=cfg["camera"]["width"])
            sym_true = catalog.shape_entry(shape)["symmetry"]
            est_ready = False
            # Parked pose until the first frame: above the cup in the
            # first catalog rest orientation (the agent knows the cup).
            cup = np.asarray(cfg["cup_xy"])
            twin_data.qpos[tqa:tqa + 3] = (cup[0], cup[1], 0.16)
            twin_data.qpos[tqa + 3:tqa + 7] = pub[shape][
                "rest_orientations"][0]
            twin_data.qvel[tda:tda + 6] = 0

    t0 = time.time()
    done = False
    last_action = None
    first = True
    while not done:
        gt = cell.ground_truth()
        if level in KEEP:
            state = np.asarray(gt["state"])
        else:
            if not first and level in PROPAGATED:
                twin_data.ctrl[:] = np.clip(
                    np.asarray(last_action["q"]), *trange)
                mj.mj_step(twin_model, twin_data, SUBSTEPS)
            twin_data.qpos[:tqa] = np.asarray(obs["q"])
            twin_data.qvel[:tda] = np.asarray(obs["dq"])
            if level == "r2":
                frame = obs.get("camera")
                if frame is not None:
                    frame = np.asarray(frame)
                    if not est_ready:
                        found = est.init(frame, np.asarray(obs["q"]))
                        if found is not None:
                            _, pos, cq = found
                            twin_data.qpos[tqa:tqa + 3] = pos
                            twin_data.qpos[tqa + 3:tqa + 7] = cq
                            twin_data.qvel[tda:tda + 6] = 0
                            tpq, _ = _obj_truth(cell, gt)
                            est.init_err = float(quat.sym_error(
                                np.asarray(cq), np.asarray(tpq[3:]),
                                sym_true))
                            est_ready = True
                    else:
                        est.correct(twin_model, twin_data, corr_renderer,
                                    frame, tqa)
                        tpq, _ = _obj_truth(cell, gt)
                        est.track_errs.append(float(quat.sym_error(
                            np.asarray(twin_data.qpos[tqa + 3:tqa + 7]),
                            np.asarray(tpq[3:]), sym_true)))
            elif first or level not in PROPAGATED:
                pos_quat, vel = _obj_truth(cell, gt)
                twin_data.qpos[tqa:tqa + 7] = pos_quat
                twin_data.qvel[tda:tda + 6] = vel
            twin_data.act[:] = 0
            mj.mj_forward(twin_model, twin_data)
            state = np.empty(mj.mj_stateSize(twin_model, STATE))
            mj.mj_getState(twin_model, twin_data, state, STATE)
        obs_json = json.loads(json.dumps({
            **wire.obs_to_json(obs),
            "_gt": {"state": state.tolist(),
                    "episode": nom_json,
                    "hand_nuisance": zero_json}}))
        last_action = oracle.act(obs["t"], obs_json)
        first = False
        obs, done, _ = cell.step(last_action)
    wall = time.time() - t0
    summ = cell.summary()
    sim_s = summ["ticks"] / cfg["control_hz"]
    summ.update({"level": level, "index": idx,
                 "wall_s": round(wall, 1), "sim_s": sim_s,
                 "wall_per_sim": round(wall / max(sim_s, 1e-9), 3)})
    if level == "r2":
        summ.update({
            "shape_guess": est.shape_guess,
            "shape_correct": est.shape_guess == shape,
            "init_err_rad": est.init_err,
            "track_err_mean": (float(np.mean(est.track_errs))
                               if est.track_errs else None)})
    cell.close()
    return summ


def _run(a):
    return run_episode(*a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", required=True,
                    choices=("h0", "h1", "h2", "h1c", "h2c",
                             "h0s", "h0g", "h0gm", "h0gmc", "r0", "r1", "r1p",
                             "r2", "t0", "t1"))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--shard", default="1/1")
    ap.add_argument("--per-shape", type=int, default=2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    k, n = (int(x) for x in args.shard.split("/"))
    jobs, hand_seed = eval_set(args.per_shape)
    mine = [j for i, j in enumerate(jobs) if i % n == k - 1]
    out = args.out or f"rows_{args.level}.jsonl"
    with ProcessPoolExecutor(args.jobs) as ex:
        for row in ex.map(_run,
                          [(args.level, s, i, sd, hand_seed)
                           for s, i, sd in mine]):
            line = json.dumps(row)
            print(line, flush=True)
            with open(out, "a") as f:
                f.write(line + "\n")


if __name__ == "__main__":
    main()

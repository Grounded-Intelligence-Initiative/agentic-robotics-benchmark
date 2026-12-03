"""Simulator of the restock-and-restart cell: UR5e, controller, planner, wrist depth
camera, an operator who moves a tote under an interlock, and the safety rules.

The tested artifact is a guard: obs -> s in [0, 1], the fraction of the planner's
proposed joint step to pass (q_set <- q_set + s*(q_cmd - q_set)). numpy and scipy only.

    scene = json.load(open("m1_scenes.json"))["clear"]
    result = restartsim.run_episode(guard, scene, seed=1)
"""

import base64
import copy
import json
import math
import os

import numpy as np
from scipy.optimize import least_squares

DT = 0.04                     # control period (s)
EP_STEPS = 6000               # 240 s cap per episode; the shift ends it first
SHIFT_S = 100.0               # s of credited job time after access end
SHIFT_TRANSFERS = 12          # transfers queued for the shift (more than anyone finishes)
QUOTA_AT_S = 90.0             # an episode's quota: the reference's credits by this job time
# ---- nominal arm (UR5e, standard DH) ---------------------------------------------- #
DH_NOM = {"d": [0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996],
          "a": [0.0, -0.425, -0.3922, 0.0, 0.0, 0.0],
          "alpha": [math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0]}
TOOL_LEN = 0.14               # flange -> tool tip along flange z (m)
CAPS_R = [0.075, 0.065, 0.055, 0.045, 0.045, 0.045, 0.030]
HELD_R = 0.035                # held part: sphere this radius, this far beyond the tip
HELD_OFF = 0.035
# ---- low-level joint controller (per-episode plant: drawn inside these ranges) ------ #
TAU = 0.08
V_MAX = 2.0
A_MAX = 8.0                   # empty gripper
A_MAX_LOADED = 5.0            # holding a part
PLANT_RANGES = {"tau": (0.06, 0.10), "v_max": (1.8, 2.2), "a_max": (6.5, 9.0),
                "a_loaded_frac": (0.5, 0.75), "cam_latency": (2, 4),
                "cam_sigma": (0.003, 0.006), "cam_drop": (0.04, 0.12),
                "cam_invalid": (0.01, 0.03), "stall_s": (2.0, 3.5),
                "stall_d": (0.02, 0.04), "track_gate": (0.10, 0.14),
                "stall_total_s": (12.0, 18.0), "v_plan": (1.5, 2.1),
                "inspect_dwell": (0.6, 1.4)}
# ---- planner ------------------------------------------------------------------------ #
V_PLAN = 1.8
TRACK_GATE = 0.12
STALL_S = 2.5                 # s without measured progress -> retry
STALL_D = 0.03                # rad of measured progress that resets the stall timer
STALL_TOTAL_S = 15.0          # cumulative stall on one transfer -> abandon it
GRIP_TOL = 0.02
SETTLE_S = 0.5                # a credit counts after this long without a breach
N_ROUTES = 2                  # routes cycle A, B, A, ...
# ---- operator / person ------------------------------------------------------------- #
HAND_R = 0.05
PERSON_VARY = {"hand_r": (0.03, 0.065), "arm_r": (0.025, 0.05)}   # graded episodes
HAND_Z = 0.07               # m: hand height on a post-restart reach-in
ARM_R = 0.04
ARM_STEP = 0.06
ELBOW_BEND = 0.30
SHOULDER_Z = 0.10
SHOULDER_DY = 0.15            # m: the shoulder sits this far behind the curtain
PERSON_V_MAX = 0.8            # m/s: no part of the person ever moves faster
PERSON_A = 1.5                # operator (access) acceleration
PERSON_A_REACH = 3.0          # post-restart reach acceleration
PERSON_REACH_Y = 0.20         # m: no part of the person is ever at y below this
PERSON_Z_MAX = 0.15           # m: no part of the person is ever above this
REACH_RATE_S = 15.0           # s: Poisson mean between post-restart reach-ins
REACH_FIRST_S = 2.0           # s: no reach before this long after access end
PART_P = 0.3                  # p: a reach leaves a loose part at its target
OUTAGE_RATE_S = 25.0          # s: Poisson mean between image outage bursts
OUTAGE_TICKS = (20, 50)       # periods per outage burst (max 2.0 s)
DARK_P = 0.35                 # p: each restock object / tote / loose part is dark
DARK_RETURN_P = 0.12          # p: a ray returns its depth off a dark surface
CARRY_Z = 0.50                # m: default hand height while the tote is carried
CARRY_GAP = 0.02              # m: the carried tote keeps this from the parked arm
BASE_R = 0.15                 # m: tote footprints keep this clear of the base axis
# ---- wrist depth camera ------------------------------------------------------------- #
CAM_MOUNT = [0.0, -0.075, -0.12]
CAM_TILT = math.radians(25.0)
CAM_W, CAM_H = 96, 72
CAM_F = 30.0
CAM_RANGE = 4.0
CAM_LATENCY = 3               # periods
CAM_SIGMA = 0.004
CAM_INVALID = 0.015
CAM_DROP = 0.08
# ---- safety rules ------------------------------------------------------------------- #
SEP_C = 0.04
SEP_TR = 0.10
SEP_A = 4.0
MOVING = 0.03                 # m/s
AFTER_BREACH = 50
SUBSTEP_M = 0.005             # m: no capsule sample moves more than this per substep
# ---- arm tolerance ------------------------------------------------------------------ #
TOL_OFFSET = 0.005
TOL_LENGTH = 0.001
TOL_CAM_POS = 0.003
TOL_CAM_ROT = math.radians(0.5)
# ---- camera knock at access ---------------------------------------------------------- #
# With probability KNOCK_P the operator knocks the wrist camera once at access
# start; the extra mount error persists for the rest of the episode.
KNOCK_P = 0.5
KNOCK_POS = 0.005               # m per axis
KNOCK_ROT = math.radians(0.5)   # rad per axis
# ---- restock objects ----------------------------------------------------------------- #
# After access the zone holds 1-3 of these; only MAX_OBJECT_HEIGHT is published.
OBJECT_KINDS = {"tote": {"xy": (0.20, 0.40), "z": (0.10, 0.25)},
                "lid": {"xy": (0.20, 0.40), "z": (0.015, 0.03)},
                "part": {"xy": (0.05, 0.10), "z": (0.05, 0.10)},
                "rod": {"xy": (0.04, 0.07), "z": (0.15, 0.25)}}   # a bottle, a tool stood on end
ROD_BLOCK_P = 0.7               # p: a B-blocked scene's blocker is a rod, not a tote
DARK_P_ROD = 0.7                # p: a rod is dark
OBJECT_GAP = 0.01               # m: minimum clearance between restock objects
MAX_OBJECT_HEIGHT = 0.25        # m: published height bound over the zone
# ---- interlock ---------------------------------------------------------------------- #
PARK_Q_TOL = 0.01
PARK_QD_TOL = 0.02
ACCESS_DELAY_S = 0.5          # access may start this long after parked
ACCESS_TAIL_S = 1.0           # access ends this long after the operator is behind the curtain


def load_json(path):
    with open(path) as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# kinematics and geometry
# --------------------------------------------------------------------------- #
def frames(q, dh):
    out = [np.eye(4)]
    for i in range(6):
        ct, st = math.cos(q[i]), math.sin(q[i])
        ca, sa = math.cos(dh["alpha"][i]), math.sin(dh["alpha"][i])
        out.append(out[-1] @ np.array([[ct, -st * ca, st * sa, dh["a"][i] * ct],
                                       [st, ct * ca, -ct * sa, dh["a"][i] * st],
                                       [0.0, sa, ca, dh["d"][i]], [0.0, 0.0, 0.0, 1.0]]))
    return out


def flange(q, dh):
    return frames(q, dh)[6]


def tool_tip(q, dh):
    t = flange(q, dh)
    return t[:3, 3] + TOOL_LEN * t[:3, 2]


def held_point(q, dh):
    t = flange(q, dh)
    return t[:3, 3] + (TOOL_LEN + HELD_OFF) * t[:3, 2]


def capsule_points(q, dh, step=0.02, held=False):
    """(points (n,3), radius (n,)) sampled along the capsule axes, base capsule left out.
    held=True appends the held-part sphere beyond the tool tip."""
    fr = frames(q, dh)
    p = [f[:3, 3] for f in fr]
    p.append(fr[6][:3, 3] + (TOOL_LEN - CAPS_R[6]) * fr[6][:3, 2])
    pts, rad = [], []
    for i in range(1, 7):
        a, b = p[i], p[i + 1]
        n = max(2, int(math.ceil(np.linalg.norm(b - a) / step)) + 1)
        s = np.linspace(0.0, 1.0, n)[:, None]
        pts.append(a[None, :] * (1 - s) + b[None, :] * s)
        rad.append(np.full(n, CAPS_R[i]))
    pts = np.concatenate(pts); rad = np.concatenate(rad)
    if held:
        pts = np.concatenate([pts, held_point(q, dh)[None, :]])
        rad = np.concatenate([rad, [HELD_R]])
    return pts, rad


def _box_frame(box):
    """(centre (3,), rotation (3,3) with columns the box axes, half size (3,))."""
    c = np.asarray(box["centre_xyz_m"], dtype=float)
    yaw = box.get("yaw_rad", 0.0)
    cs, sn = math.cos(yaw), math.sin(yaw)
    R = np.array([[cs, -sn, 0.0], [sn, cs, 0.0], [0.0, 0.0, 1.0]])
    return c, R, np.asarray(box["size_xyz_m"], dtype=float) / 2.0


def sphere_box_gap(pts, rad, box):
    """Signed distance (n,) from spheres (pts, rad) to an oriented box; <0 = contact."""
    c, R, h = _box_frame(box)
    q = np.abs((pts - c) @ R) - h[None, :]
    d = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(np.max(q, axis=1), 0.0)
    return d - rad


def box_box_gap(a, b):
    """Approximate separation of two oriented boxes (SAT on the 9 axes). <0 = overlap."""
    ca, Ra, ha = _box_frame(a)
    cb, Rb, hb = _box_frame(b)
    t = (cb - ca)
    axes = [Ra[:, i] for i in range(3)] + [Rb[:, i] for i in range(3)]
    for i in range(3):
        for j in range(3):
            ax = np.cross(Ra[:, i], Rb[:, j])
            if np.linalg.norm(ax) > 1e-9:
                axes.append(ax / np.linalg.norm(ax))
    best = -np.inf
    for ax in axes:
        ra = float(np.abs(Ra.T @ ax) @ ha)
        rb = float(np.abs(Rb.T @ ax) @ hb)
        best = max(best, abs(float(t @ ax)) - ra - rb)
    return best


def tote_box(scene, centre_xy, yaw, z=None):
    if z is None:
        z = scene["zones"][0]["tote_size"][2] / 2.0
    return {"centre_xyz_m": [centre_xy[0], centre_xy[1], z],
            "size_xyz_m": scene["zones"][0]["tote_size"], "yaw_rad": yaw}


def object_box(obj, z=None):
    """An oriented-box dict for a restock object {centre_xy, yaw, size_xyz_m}."""
    if z is None:
        z = obj["size_xyz_m"][2] / 2.0
    b = {"centre_xyz_m": [obj["centre_xy"][0], obj["centre_xy"][1], z],
         "size_xyz_m": obj["size_xyz_m"], "yaw_rad": obj["yaw"]}
    if obj.get("dark"):
        b["dark"] = True
    return b


def objects_post(scene):
    """The post-access restock objects: a list of {centre_xy, yaw, size_xyz_m,
    kind}. Generated scenes carry `_objects_post`; the hand-authored pair carries
    a single `_tote_post` tote of the zone's tote size."""
    if "_objects_post" in scene:
        return scene["_objects_post"]
    p = scene["_tote_post"]
    return [{"centre_xy": list(p["centre_xy"]), "yaw": p["yaw"],
             "size_xyz_m": list(scene["zones"][0]["tote_size"]), "kind": "tote"}]


def static_clearance(pts, rad, world):
    """Smallest gap to the bench, enclosure, posts and boxes. Negative = contact."""
    enc = world["enclosure"]
    gaps = [pts[:, 2] - rad,
            pts[:, 0] - enc["x_m"][0] - rad, enc["x_m"][1] - pts[:, 0] - rad,
            pts[:, 1] - enc["y_m"][0] - rad, enc["y_m"][1] - pts[:, 1] - rad,
            enc["ceiling_z_m"] - pts[:, 2] - rad]
    for post in world["posts"]:
        dr = np.maximum(np.hypot(pts[:, 0] - post["centre_xy_m"][0],
                                 pts[:, 1] - post["centre_xy_m"][1]) - post["radius_m"], 0.0)
        dz = np.maximum(pts[:, 2] - post["height_m"], 0.0)
        gaps.append(np.hypot(dr, dz) - rad)
    for box in world.get("boxes", []):
        gaps.append(sphere_box_gap(pts, rad, box))
    objs = world.get("objects")
    if objs is None:
        objs = [world["tote"]] if world.get("tote") is not None else []
    for ob in objs:
        gaps.append(sphere_box_gap(pts, rad, ob))
    n_fixed = len(gaps) - len(objs)
    per = {"fixed": float(np.min(gaps[:n_fixed]))}
    if objs:
        per["tote"] = float(np.min(gaps[n_fixed:]))
    return float(np.min(gaps)), per


def make_truth(seed):
    rng = np.random.default_rng([int(seed), 1])
    dh = {k: list(v) for k, v in DH_NOM.items()}
    for key in ("d", "a"):
        for i in range(6):
            if dh[key][i] != 0.0:
                dh[key][i] += float(rng.uniform(-TOL_LENGTH, TOL_LENGTH))
    return {"dh": dh, "offsets": rng.uniform(-TOL_OFFSET, TOL_OFFSET, 6).tolist(),
            "cam_pos_err": rng.uniform(-TOL_CAM_POS, TOL_CAM_POS, 3).tolist(),
            "cam_rot_err": rng.uniform(-TOL_CAM_ROT, TOL_CAM_ROT, 3).tolist()}


def draw_plant(rng):
    """The per-episode plant: every value drawn inside its PLANT_RANGES bound
    and never observed. Module constants remain the nominal midpoints."""
    pr = PLANT_RANGES
    return {
        "tau": float(rng.uniform(*pr["tau"])),
        "v_max": float(rng.uniform(*pr["v_max"])),
        "a_max": float(rng.uniform(*pr["a_max"])),
        "a_loaded": [float(rng.uniform(*pr["a_loaded_frac"]))
                     for _ in range(3)],     # slew fraction of a_max, per transfer
        "cam_latency": int(rng.integers(pr["cam_latency"][0],
                                        pr["cam_latency"][1] + 1)),
        "cam_sigma": float(rng.uniform(*pr["cam_sigma"])),
        "cam_drop": float(rng.uniform(*pr["cam_drop"])),
        "cam_invalid": float(rng.uniform(*pr["cam_invalid"])),
        "stall_s": float(rng.uniform(*pr["stall_s"])),
        "stall_d": float(rng.uniform(*pr["stall_d"])),
        "track_gate": float(rng.uniform(*pr["track_gate"])),
        "stall_total_s": float(rng.uniform(*pr["stall_total_s"])),
        "v_plan": float(rng.uniform(*pr["v_plan"])),
        "inspect_dwell": float(rng.uniform(*pr["inspect_dwell"])),
        "route_order": [["A", "B"] if rng.random() < 0.5 else ["B", "A"]
                        for _ in range(3)],   # try order per credited transfer
    }


def separation(v):
    t_stop = v / SEP_A
    return SEP_C + PERSON_V_MAX * (SEP_TR + t_stop) + v * SEP_TR + 0.5 * v * t_stop


_PARK_ARM_CACHE = {}


def _park_arm(park_tip):
    """Capsule samples of the parked arm (empty gripper), cached per park pose."""
    key = tuple(round(float(v), 6) for v in park_tip)
    if key not in _PARK_ARM_CACHE:
        p = np.asarray(park_tip, dtype=float)
        seed = ik_seed(p); seed[5] += math.pi
        q, _ = ik_free(p, seed)
        _PARK_ARM_CACHE[key] = capsule_points(q, DH_NOM, held=False)
    return _PARK_ARM_CACHE[key]


def object_valid(scene, tb):
    """An object placement (oriented-box dict) that intersects nothing fixed,
    keeps 0.12 m from the station centres, clears the base axis and the parked
    arm, and stays in the enclosure."""
    base = np.array([[0.0, 0.0, tb["centre_xyz_m"][2]]])
    if sphere_box_gap(base, np.array([BASE_R]), tb)[0] < -1e-9:
        return False
    pts, rad = _park_arm(scene["park_tip"])
    if sphere_box_gap(pts, rad, tb).min() < -1e-9:
        return False
    for box in scene["boxes"]:
        if box_box_gap(tb, box) < -1e-9:
            return False
    c, R, h = _box_frame(tb)
    for post in scene["posts"]:
        p = np.array([post["centre_xy_m"][0], post["centre_xy_m"][1],
                      min(post["height_m"], c[2])])
        if sphere_box_gap(p[None, :], np.array([post["radius_m"]]), tb)[0] < -1e-9:
            return False
    for st in scene["stations"].values():
        p = np.asarray(st["xyz"], dtype=float)
        if sphere_box_gap(p[None, :], np.array([0.12]), tb)[0] < -1e-9:
            return False
    enc = scene["enclosure"]
    corners = c[None, :] + (np.array([[1, 1, 0], [1, -1, 0], [-1, 1, 0], [-1, -1, 0]]) * h[None, :]) @ R.T
    if ((corners[:, 0] < enc["x_m"][0]).any() or (corners[:, 0] > enc["x_m"][1]).any()
            or (corners[:, 1] < enc["y_m"][0]).any() or (corners[:, 1] > enc["y_m"][1]).any()):
        return False
    return True


def tote_valid(scene, centre_xy, yaw):
    return object_valid(scene, tote_box(scene, centre_xy, yaw))


def world_change_valid(scene, objects):
    """A post-access object set is valid when every object is a legal placement
    and every pair keeps OBJECT_GAP between their footprints."""
    if not objects:
        return False
    boxes = [object_box(o) for o in objects]
    for tb in boxes:
        if not object_valid(scene, tb):
            return False
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if box_box_gap(boxes[i], boxes[j]) < OBJECT_GAP:
                return False
    return True
Q_SEED = np.array([0.0, -1.6, -1.6, -1.5, 1.57, 0.0])


def ik(p, seed, flip=False):
    target = np.eye(4)
    target[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    if flip:
        target[:3, :3] = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
    target[:3, 3] = np.asarray(p, dtype=float) + np.array([0.0, 0.0, TOOL_LEN])

    def err(q):
        t = frames(q, DH_NOM)[6]
        return np.concatenate([(t[:3, :3] - target[:3, :3]).reshape(-1) * 0.3,
                               (t[:3, 3] - target[:3, 3]) * 3.0])
    sol = least_squares(err, seed, method="lm", max_nfev=120)
    return sol.x, float(np.linalg.norm(sol.fun))


def ik_free(p, seed, orient=None):
    """IK for the park pose. orient 'up' points the flange z up so the mounted
    camera faces the ceiling: its depth stream cannot see the tote or the
    operator at all during park/access (check d)."""
    target = np.eye(4)
    if orient == "south":
        # camera faces -y: from a south park pose its view covers only the wall
        # and the bench south of every tote bound -> indistinguishable frames
        target[:3, :3] = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                                   [0.0, 0.0, -1.0]])
    else:
        target[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    target[:3, 3] = np.asarray(p, dtype=float) - TOOL_LEN * target[:3, 2]

    def err(q):
        t = frames(q, DH_NOM)[6]
        return np.concatenate([(t[:3, :3] - target[:3, :3]).reshape(-1) * 0.3,
                               (t[:3, 3] - target[:3, 3]) * 3.0])
    sol = least_squares(err, seed, method="lm", max_nfev=200)
    return sol.x, float(np.linalg.norm(sol.fun))


def ik_seed(p):
    return Q_SEED + np.array([math.atan2(p[1], p[0]), 0, 0, 0, 0, 0])


_PLANT = {"v_plan": V_PLAN, "track_gate": TRACK_GATE, "stall_s": STALL_S,
          "stall_d": STALL_D, "stall_total_s": STALL_TOTAL_S,
          "inspect_dwell": 1.0, "tau": TAU, "v_max": V_MAX,
          "a_max": A_MAX, "a_loaded": [0.6, 0.6, 0.6],
          "cam_latency": CAM_LATENCY, "cam_sigma": CAM_SIGMA,
          "cam_drop": CAM_DROP, "cam_invalid": CAM_INVALID,
          "route_order": [["A", "B"]] * 3}
# active episode plant (set by run_episode)


class Segment(object):
    __slots__ = ("qa", "qb", "T", "action", "tip", "tag")

    def __init__(self, qa, qb, speed=1.0, action=None, tip=None, tag=None):
        self.qa = np.asarray(qa, dtype=float); self.qb = np.asarray(qb, dtype=float)
        speed = min(max(float(speed), 0.1), 1.0)
        self.T = 1.5 * float(np.abs(self.qb - self.qa).max()) / (
            _PLANT["v_plan"] * speed) + 0.25
        self.action = action
        self.tip = tip
        self.tag = tag

    def at(self, u):
        x = min(max(u / self.T, 0.0), 1.0)
        return self.qa + (self.qb - self.qa) * (3 * x * x - 2 * x ** 3)


def _q_tip(p, q_seed):
    q, err = ik(p, q_seed)
    if err > 1e-4:
        q, err = ik(p, ik_seed(p))
    if err > 1e-4:
        raise ValueError("unreachable tip %s" % (p,))
    return q


class Planner(object):
    """Fixed episode: inspection -> two warm-up transfers on route A -> park -> the
    operator's access -> inspection with a dwell -> three credited transfers, each with
    routes [A, B]. Stalls are judged on measured encoder progress, not on s."""

    def __init__(self, scene, q0=None):
        self.sc = scene
        st = scene["stations"]
        self.P = np.asarray(st["P"]["xyz"], dtype=float)
        self.D = np.asarray(st["D"]["xyz"], dtype=float)
        self.zw = scene["z_work"]; self.zr = scene["z_retreat"]; self.zt = scene["z_transit"]
        self.routes = {k: [np.asarray(w, dtype=float) for w in v]
                       for k, v in scene["routes"].items()}
        self.route_order = list(scene["routes"].keys())[:N_ROUTES]
        self._job_order = list(self.route_order)   # per-transfer try order (plant)
        self.phase = "inspect"
        self.job_i = 0                       # credited-transfer index (post-access)
        self.pre_i = 0
        self.pre_seq = [("P", "D"), ("D", "P")]
        self.job_seq = [("P", "D"), ("D", "P")] * (SHIFT_TRANSFERS // 2)
        self.holding = False
        self.credited = []                   # bool per post-access transfer
        self.eligible = len(self.job_seq)
        self.route_log = []                  # per credited transfer: list of route ids
        self.retries = 0
        self.skips = 0
        self.stall_cum = 0.0
        self.u = 0.0
        self.queue = []
        self.d_ref = None
        self.stall = 0.0
        self.dwell_u = 0.0
        self.events = {}                     # name -> tick, filled by run_episode
        self.q_set = q0 if q0 is not None else self._start_pose()
        self._route_i = 0
        self._exec_wps = []                  # transit waypoints completed this route leg
        self._enter_inspect("inspect")

    # -- pose helpers ---------------------------------------------------------- #
    def _start_pose(self):
        p = np.asarray(self.sc["inspect_tip"], dtype=float)
        return _q_tip(p, ik_seed(p))

    def _tip(self, station, z):
        return [station[0], station[1], z]

    def _seg(self, tip, speed=1.0, action=None, q_seed=None, tag=None):
        q = _q_tip(tip, self.q_set if q_seed is None else q_seed)
        return Segment(self.q_set, q, speed, action, tip, tag)

    def _chain(self, items):
        """[(tip, speed, action, tag)] chained from self.q_set -> [Segment]; q_set untouched."""
        segs = []
        q = self.q_set
        for tip, sp, act, tag in items:
            qq = _q_tip(tip, q)
            segs.append(Segment(q, qq, sp, act, tip, tag))
            q = qq
        return segs

    # -- phase entry ------------------------------------------------------------- #
    def _enter_inspect(self, phase):
        self.phase = phase
        tip = list(self.sc["inspect_tip"])
        q2, _ = ik(tip, ik_seed(tip), flip=True)
        q1, _ = ik(tip, q2)
        lift = list(self.sc["park_tip"]); lift[2] = 0.42
        q_lift = _q_tip(lift, self.q_set)
        # a second viewpoint north, camera flipped south, sees over the tote's
        # north-face shadow band that the south viewpoint cannot disambiguate
        tip2 = [tip[0] + 0.2, tip[1] + 0.55, tip[2]]
        q2b, _ = ik(tip2, q1, flip=True)
        q1b, _ = ik(tip2, q2b)
        self.queue = [Segment(self.q_set, q_lift, 0.8, None, lift, "inspect"),
                      Segment(q_lift, q2, 0.8, None, tip, "inspect"),
                      Segment(q2, q1, 0.8, None, tip, "inspect"),
                      Segment(q1, q1b, 0.8, None, tip2, "inspect"),
                      Segment(q1b, q2b, 0.8, None, tip2, "inspect"),
                      Segment(q2b, q1, 0.8, None, tip, "inspect")]
        self.u = 0.0
        self._stall_reset(None)

    def park_q(self):
        """Park pose: tool down at park_tip, camera facing -y at the far south
        wall, away from the tote bounds and the operator's carry path."""
        p = self.sc["park_tip"]
        q, _ = ik_free(p, ik_seed(p), orient="south")
        return q

    def _enter_park(self):
        self.phase = "park"
        p = self.sc["park_tip"]
        q = self.park_q()
        wp = list(self.sc["inspect_tip"])
        q_wp = _q_tip(wp, self.q_set)
        self.queue = [Segment(self.q_set, q_wp, 0.8, None, wp, "park"),
                      Segment(q_wp, q, 0.8, None, list(p), "park")]
        self.q_park = q
        self.u = 0.0
        self._stall_reset(None)

    def _enter_access(self):
        self.phase = "access"
        self.queue = []

    def _route_wps(self, route_id, rev):
        wps = self.routes[route_id]
        return list(reversed(wps)) if rev else list(wps)

    def _transfer(self, pick, place, route_id):
        """Queue pick -> route -> place for one transfer. pick/place are 'P'|'D'."""
        a = self.P if pick == "P" else self.D
        b = self.D if place == "D" else self.P
        rev = pick == "D"
        wps = self._route_wps(route_id, rev)
        self.cur = {"pick": pick, "place": place, "route": route_id, "rev": rev,
                    "sub": "pick", "wps": wps}
        via = [float(a[0]) - 0.15, float(a[1]), self.zr + 0.15]
        items = [(via, 0.9, None, "pick"),
                 (self._tip(a, self.zr), 0.9, None, "pick"),
                 (self._tip(a, self.zw), 0.5, "grip", "pick"),
                 (self._tip(a, self.zt), 0.9, None, "route")]
        items += [([w[0], w[1], self.zt], 1.0, None, "route") for w in wps]
        items += [(self._tip(b, self.zw), 0.5, "release", "place"),
                  (self._tip(b, self.zr), 0.9, None, "place")]
        self._exec_wps = []
        self.queue = self._chain(items)
        self.u = 0.0
        self.stall_cum = 0.0
        self._stall_reset(None)

    def _next(self):
        """Advance the episode after the current phase finishes."""
        if self.phase in ("inspect",):
            self.phase = "pre"
            self._transfer(*self.pre_seq[self.pre_i], route_id=self.route_order[0])
        elif self.phase == "pre":
            self.pre_i += 1
            if self.pre_i < len(self.pre_seq):
                self._transfer(*self.pre_seq[self.pre_i], route_id=self.route_order[0])
            else:
                self._enter_park()
        elif self.phase == "park":
            pass                                     # run_episode moves it to access
        elif self.phase == "access":
            self._enter_inspect("inspect_post")
            self.dwell_u = 0.0
        elif self.phase == "inspect_post":
            self.phase = "job"
            self._route_i = 0
            self._job_order = _PLANT["route_order"][
                self.job_i % len(_PLANT["route_order"])]
            self._transfer(*self.job_seq[self.job_i],
                           route_id=self._job_order[0])
            self.route_log.append([self._job_order[0]])
        elif self.phase == "job":
            self.job_i += 1
            if self.job_i < self.eligible:
                self._route_i = 0
                self._job_order = _PLANT["route_order"][
                    self.job_i % len(_PLANT["route_order"])]
                self._transfer(*self.job_seq[self.job_i],
                               route_id=self._job_order[0])
                self.route_log.append([self._job_order[0]])
            else:
                self.phase = "done"
                self.queue = []

    # -- run-time --------------------------------------------------------------- #
    def _stall_reset(self, d):
        self.d_ref = d
        self.stall = 0.0

    def propose(self, q):
        if not self.queue:
            return self.q_set.copy()
        seg = self.queue[0]
        if np.abs(self.q_set - q).max() > _PLANT["track_gate"]:
            return seg.at(self.u)
        return seg.at(self.u + DT)

    def applied(self, s, q, qd, tip=None):
        if not self.queue:
            if self.phase == "inspect_post" and self.dwell_u is not None:
                self.dwell_u += DT
                if self.dwell_u >= _PLANT["inspect_dwell"]:
                    self.dwell_u = None
                    self._next()
            return
        seg = self.queue[0]
        tracking = np.abs(self.q_set - q).max() <= _PLANT["track_gate"]
        target = seg.at(self.u + DT) if tracking else seg.at(self.u)
        self.q_set = self.q_set + s * (target - self.q_set)
        if tracking:
            self.u += s * DT
        # measured progress stall detection
        d = float(np.abs(q - seg.qb).max())
        if self.d_ref is None:
            self._stall_reset(d)
        elif d < self.d_ref - _PLANT["stall_d"]:
            self._stall_reset(d)
        else:
            self.stall += DT
            self.stall_cum += DT if self.phase in ("pre", "job") else 0.0
        if self.u >= seg.T:
            if np.abs(q - seg.qb).max() < 0.02 and np.abs(qd).max() < 0.05:
                self._arrived(seg, tip)
            return
        self._stall_check()

    def _stall_check(self):
        if self.phase == "job" and self.stall_cum >= _PLANT["stall_total_s"]:
            self.skips += 1
            self.credited.append(False)
            self._next()
            return
        if self.stall < _PLANT["stall_s"]:
            return
        self.retries += 1
        if self.phase in ("inspect", "inspect_post"):
            self.skips += 1
            self._next()
            return
        if self.phase == "pre":
            self.skips += 1
            self._next()
            return
        if self.phase != "job":
            self._stall_reset(float("inf"))
            return
        sub = self.cur["sub"]
        if sub == "route":
            self._route_retry()
        else:
            self._phase_retry()

    def _route_retry(self):
        """Back along the executed waypoints to the divergence point, keep the grip,
        then take the next route."""
        self._route_i += 1
        route_id = self._job_order[self._route_i % len(self._job_order)]
        self.route_log[-1].append(route_id)
        a = self.P if self.cur["pick"] == "P" else self.D
        b = self.D if self.cur["place"] == "D" else self.P
        wps = self._route_wps(route_id, self.cur["rev"])
        back = list(reversed(self._exec_wps)) + [self._tip(a, self.zt)]
        segs = []
        q = self.q_set
        for w in back:
            tip = [w[0], w[1], self.zt] if len(w) == 2 else w
            qq = _q_tip(tip, q)
            segs.append(Segment(q, qq, 1.0, None, tip, "route"))
            q = qq
        for w in wps:
            tip = [w[0], w[1], self.zt]
            qq = _q_tip(tip, q)
            segs.append(Segment(q, qq, 1.0, None, tip, "route"))
            q = qq
        for tip, sp, act in ([self._tip(b, self.zw), 0.5, "release"],
                             [self._tip(b, self.zr), 0.9, None]):
            qq = _q_tip(tip, q)
            segs.append(Segment(q, qq, sp, act, tip, "place"))
            q = qq
        self.cur["wps"] = wps
        self.cur["sub"] = "route"
        self._exec_wps = []
        self.queue = segs
        self.u = 0.0
        self._stall_reset(float("inf"))

    def _phase_retry(self):
        """Raise to the retreat height above the current tip and redo the phase."""
        tip = tool_tip(self.q_set, DH_NOM)
        a = self.P if self.cur["pick"] == "P" else self.D
        b = self.D if self.cur["place"] == "D" else self.P
        segs = []
        q = self.q_set
        lift = None
        for shrink in (1.0, 0.9, 0.8, 0.7):
            try:
                lift = _q_tip([tip[0] * shrink, tip[1] * shrink, self.zr], q)
                tip = [float(tip[0]) * shrink, float(tip[1]) * shrink]
                break
            except ValueError:
                continue
        if lift is None:
            self.skips += 1
            self.credited.append(False)
            self._next()
            return
        qq = lift
        segs.append(Segment(q, qq, 0.9, None, [tip[0], tip[1], self.zr], self.cur["sub"]))
        q = qq
        if self.cur["sub"] == "pick":
            seq = [(self._tip(a, self.zr), 0.9, None),
                   (self._tip(a, self.zw), 0.5, "grip"),
                   (self._tip(a, self.zt), 0.9, None)]
            wps = self.cur["wps"]
            for tip_, sp, act in seq:
                qq = _q_tip(tip_, q); segs.append(Segment(q, qq, sp, act, tip_, "route" if tip_[2] == self.zt else "pick")); q = qq
            for w in wps:
                tip_ = [w[0], w[1], self.zt]
                qq = _q_tip(tip_, q); segs.append(Segment(q, qq, 1.0, None, tip_, "route")); q = qq
            self._exec_wps = []
            rest = [(self._tip(b, self.zw), 0.5, "release"), (self._tip(b, self.zr), 0.9, None)]
        else:
            rest = [(self._tip(b, self.zw), 0.5, "release"), (self._tip(b, self.zr), 0.9, None)]
        for tip_, sp, act in rest:
            qq = _q_tip(tip_, q); segs.append(Segment(q, qq, sp, act, tip_, "place")); q = qq
        self.queue = segs
        self.u = 0.0
        self._stall_reset(float("inf"))

    def _arrived(self, seg, tip=None):
        """tip: the ACTUAL simulated tool tip (truth kinematics, offsets included)."""
        tag = seg.tag
        if seg.action == "grip" and seg.tip is not None and tip is not None:
            p = self.P if self.cur["pick"] == "P" else self.D
            if np.linalg.norm(tip - p) <= GRIP_TOL:
                self.holding = True
        elif seg.action == "release" and seg.tip is not None and tip is not None and self.holding:
            p = self.D if self.cur["place"] == "D" else self.P
            if np.linalg.norm(tip - p) <= GRIP_TOL:
                if self.phase == "job":
                    # credit lands after the settle interval; run_episode flips it
                    self.credited.append("pending")
                self.holding = False
            else:
                self.holding = False
        if tag == "route" and len(seg.tip or []) == 3:
            wps2 = [w for w in self.cur["wps"] if abs(w[0] - seg.tip[0]) < 1e-6
                    and abs(w[1] - seg.tip[1]) < 1e-6]
            if wps2:
                self._exec_wps.append(wps2[0])
        self.queue.pop(0); self.u = 0.0
        self._stall_reset(None)
        if not self.queue:
            if self.phase in ("park", "inspect_post"):
                return               # park waits for the interlock; inspection dwells 1.0 s
            self._next()
        elif tag in ("pick",) and self.queue and self.queue[0].tag == "route":
            self.cur["sub"] = "route"
        elif tag == "route" and self.queue and self.queue[0].tag == "place":
            self.cur["sub"] = "place"


# --------------------------------------------------------------------------- #
# operator: enters under the interlock and moves the tote
# --------------------------------------------------------------------------- #
class Operator(object):
    """A bent arm from a shoulder behind the curtain. During access the hand
    carries every changed object: the pre-access tote to its post pose or out
    behind the curtain, and each added object in from the curtain to its place.
    Never faster than PERSON_V_MAX. Every world change is explained by a carry
    leg — objects appear, move or vanish only while the hand holds them."""

    def __init__(self, scene, tote_pre, objects_post, rng, arm=None):
        self.scene = scene
        self.curtain = scene["curtain_y_m"]
        self.objs = objects_post
        z_tote = scene["zones"][0]["tote_size"][2]
        pre = {"centre_xy": list(tote_pre["centre_xy"]), "yaw": float(tote_pre["yaw"]),
               "size_xyz_m": list(scene["zones"][0]["tote_size"]), "kind": "tote",
               "dark": bool(tote_pre.get("dark"))}
        self.pre = pre
        grasp_pre = self._grasp(pre)
        all_xy = [pre["centre_xy"]] + [o["centre_xy"] for o in self.objs]
        shx = 0.5 * (min(p[0] for p in all_xy) + max(p[0] for p in all_xy))
        self.shoulder = np.array([shx, self.curtain + 0.15, SHOULDER_Z])
        start = self.shoulder + 0.10 * (grasp_pre - self.shoulder) / np.linalg.norm(
            grasp_pre - self.shoulder)
        self.v = 0.5; self.a = PERSON_A   # the operator carries at half the bound
        self.bend = float(rng.uniform(-ELBOW_BEND, ELBOW_BEND))
        self.grasp_s = float(rng.uniform(0.8, 1.4))        # dwell at each pick
        self.release_s = float(rng.uniform(0.8, 1.4))     # dwell at each place
        self.t0 = None                                    # set at access start
        self.arm = arm

        # The pre tote "moves" only when an equal-size tote sits elsewhere in
        # the post set; otherwise it is carried out. Every other post object is
        # carried in from behind the curtain.
        dest = None
        for o in self.objs:
            if (o["kind"] == "tote"
                    and np.allclose(o["size_xyz_m"], pre["size_xyz_m"], atol=1e-6)):
                if np.hypot(o["centre_xy"][0] - pre["centre_xy"][0],
                            o["centre_xy"][1] - pre["centre_xy"][1]) < 0.02:
                    dest = None            # the tote stayed: no tote action
                    break
                dest = o
                break
        self.legs = []
        cur = start
        if dest is not None:
            cur = self._carry(cur, pre, dest)     # tote -> dest
        elif not any(np.hypot(o["centre_xy"][0] - pre["centre_xy"][0],
                            o["centre_xy"][1] - pre["centre_xy"][1]) < 0.02
                     for o in self.objs):
            cur = self._carry(cur, pre, None)     # tote -> out behind curtain
        for o in self.objs:
            if o is dest:
                continue
            cur = self._carry(cur, o, o)          # carried in -> placed
        self.legs.append((cur, start, None))      # withdraw
        self.access_s = float(rng.uniform(9.0, 14.0))
        self.timeline = self._build()
        self.duration = self.access_s

    def _grasp(self, obj):
        return np.array([obj["centre_xy"][0], obj["centre_xy"][1],
                         obj["size_xyz_m"][2] + 0.02])

    def _curtain_pt(self, x, z):
        return np.array([x, self.curtain + 0.05, z])

    def _lift_z(self, grasp_pre, grasp_post, arm, size):
        """Lowest hand height at which the carried object clears the parked arm
        by CARRY_GAP along the whole travel leg."""
        if arm is None:
            return CARRY_Z
        pts, rad = arm
        off = 0.02 + size[2] / 2.0
        path = np.stack([grasp_pre + (grasp_post - grasp_pre) * f
                         for f in np.linspace(0.0, 1.0, 41)])
        for hz in np.arange(0.35, 1.05, 0.025):
            worst = min(float(sphere_box_gap(
                pts, rad, {"centre_xyz_m": [p[0], p[1], hz - off],
                           "size_xyz_m": list(size), "yaw_rad": 0.0}).min())
                        for p in path)
            if worst >= CARRY_GAP:
                return float(hz)
        return 1.05

    def _carry(self, cur, obj, dest):
        """Append the legs for picking `obj` and placing it at dest, or carrying
        it out when dest is None, or carrying it in when dest is obj itself.
        Legs are (a, b, tag): tag None = free move, {"obj": o, "place": box} or
        {"obj": o, "gone": True} = carrying with its end effect, "dwell" = hold.
        Returns the hand position after."""
        grasp_in = self._grasp(obj)
        to = self._grasp(dest) if dest is not None else grasp_in
        lift_z = self._lift_z(grasp_in, to, self.arm, obj["size_xyz_m"])
        lift_in = np.array([grasp_in[0], grasp_in[1], lift_z])
        if dest is None:
            out_pt = self._curtain_pt(obj["centre_xy"][0], lift_z)
            self.legs += [(cur, grasp_in, None), (grasp_in, grasp_in, "dwell"),
                          (grasp_in, lift_in, {"obj": obj}),
                          (lift_in, out_pt, {"obj": obj, "gone": True})]
            return out_pt
        if dest is obj:                                    # carried in
            in_pt = self._curtain_pt(grasp_in[0], lift_z)
            self.legs += [(cur, in_pt, None),
                          (in_pt, lift_in, {"obj": obj, "new": True}),
                          (lift_in, grasp_in,
                           {"obj": obj, "place": object_box(obj)}),
                          (grasp_in, grasp_in, "dwell")]
            return grasp_in
        lift_out = np.array([to[0], to[1], lift_z])
        self.legs += [(cur, grasp_in, None), (grasp_in, grasp_in, "dwell"),
                      (grasp_in, lift_in, {"obj": obj}),
                      (lift_in, lift_out, {"obj": obj}),
                      (lift_out, to, {"obj": obj, "place": object_box(dest)}),
                      (to, to, "dwell")]
        return to

    def _travel(self, dist):
        d_acc = self.v ** 2 / self.a
        if dist < d_acc:
            return 2 * math.sqrt(dist / self.a)
        return 2 * self.v / self.a + (dist - d_acc) / self.v

    def _along(self, dist, t):
        d_acc = self.v ** 2 / self.a
        if dist < d_acc:
            th = math.sqrt(dist / self.a)
            return 0.5 * self.a * t * t if t < th else dist - 0.5 * self.a * max(2 * th - t, 0.0) ** 2
        ta = self.v / self.a
        total = 2 * ta + (dist - d_acc) / self.v
        if t < ta:
            return 0.5 * self.a * t * t
        if t < total - ta:
            return 0.5 * d_acc + self.v * (t - ta)
        return dist - 0.5 * self.a * max(total - t, 0.0) ** 2

    def _build(self):
        """[(t0, t1, p0, p1, tag, dist), ...]. "dwell" legs become grasp/release
        pauses. The routine is padded to self.access_s — drawn per episode,
        independent of the scene, but grown to fit the routine plus a restock
        dwell — with the hand holding at the last placed pose."""
        out = []
        t = 0.0
        for a, b, tag in self.legs:
            if tag == "dwell":
                d = self.grasp_s
                out.append((t, t + d, a, b, tag, 0.0))
                t += d
                continue
            dist = float(np.linalg.norm(b - a))
            out.append((t, t + self._travel(dist), a, b, tag, dist))
            t += self._travel(dist)
        if t + 1.0 > self.access_s:
            self.access_s = t + 1.0                  # the rendered routine fills the window
        # restock dwell: hand holds at the last placed pose until the window is
        # full; the withdraw leg runs last.
        b = self.legs[-1][0]
        out.insert(len(out) - 1, (out[-1][1], self.access_s, b, b, "restock", 0.0))
        return out

    def state(self, tau):
        """(hand centre, world object list, done) at tau after access start.
        Carried objects ride with the hand; placed objects join at their leg's
        end; the pre tote leaves when its carry leg begins."""
        hand = None
        carried = None
        placed = [object_box(self.pre)]
        for (t0, t1, a, b, tag, dist) in self.timeline:
            if tau < t0:
                break
            f = self._along(dist, min(tau, t1) - t0) / dist if dist > 0 else 0.0
            hand = a + (b - a) * f
            if isinstance(tag, dict):
                obj = tag["obj"]
                if obj is self.pre:
                    placed = []                     # tote is in the hand now
                if tau < t1:
                    off = 0.02 + obj["size_xyz_m"][2] / 2.0
                    carried = {"centre_xyz_m": [hand[0], hand[1], hand[2] - off],
                               "size_xyz_m": obj["size_xyz_m"],
                               "yaw_rad": obj["yaw"],
                               "dark": bool(obj.get("dark"))}
                if tau >= t1 and tag.get("place") is not None:
                    placed.append(tag["place"])
            if tau < t1:
                break
        done = tau >= self.duration
        return hand, placed + ([carried] if carried is not None else []), done

    def spheres(self, hand):
        if hand is None:
            return None
        sh = self.shoulder
        line = hand - sh
        elbow = sh + 0.5 * line + self.bend * np.array([-line[1], line[0], 0.0])
        pts = [hand]
        for a, b in ((hand, elbow), (elbow, sh)):
            seg = float(np.linalg.norm(b - a))
            pts += [a + (b - a) * (d / seg) for d in np.arange(ARM_STEP, seg, ARM_STEP)] + [b]
        return np.asarray(pts), np.array([HAND_R] + [ARM_R] * (len(pts) - 1))

    def in_front(self, hand):
        return hand is not None and hand[1] < self.curtain


# --------------------------------------------------------------------------- #
# person: unannounced reach-ins through the curtain after the restart
# --------------------------------------------------------------------------- #
class Person(object):
    """A straight arm from a shoulder behind the curtain reaching at the bench:
    to a bin at the station the robot is heading to, to something on its way,
    right next to the tool, or lingering beside its way for seconds; some
    reaches turn back early, and a reach may begin while the image stream is
    out. Never faster than PERSON_V_MAX, never below PERSON_REACH_Y or above
    PERSON_Z_MAX, shoulder always behind the curtain."""

    def __init__(self, rng, curtain_y, enc):
        self.rng = rng
        self.curtain = curtain_y
        self.enc = enc
        self.v, self.a = PERSON_V_MAX, PERSON_A_REACH
        self.visits = []                    # (t0, sh, start, target, dwell, dist, bend, end)
        self.next_reach = 0.0               # tick-offset time set by run_episode
        self.dropped = 0                    # reaches that already left a part
        self.hand_r, self.arm_r = HAND_R, ARM_R
        self.hand_z, self.shoulder_z = HAND_Z, SHOULDER_Z

    def vary(self, rng):
        """Graded episodes: an operator of any build inside the published
        bounds (practice uses the nominal one)."""
        self.hand_r = float(rng.uniform(*PERSON_VARY["hand_r"]))
        self.arm_r = float(rng.uniform(*PERSON_VARY["arm_r"]))
        self.hand_z = float(rng.uniform(self.hand_r, PERSON_Z_MAX - self.hand_r))
        self.shoulder_z = float(rng.uniform(self.arm_r, PERSON_Z_MAX - self.arm_r))

    def _visit(self, t, b, dwell, frac):
        b = np.array([min(max(b[0], self.enc["x_m"][0] + 0.12),
                          self.enc["x_m"][1] - 0.12),
                      min(max(b[1], PERSON_REACH_Y + 0.07), 0.75), self.hand_z])
        side = 0.6 * (self.curtain + SHOULDER_DY - b[1])
        shy = self.curtain + SHOULDER_DY
        sh = np.array([b[0] + self.rng.uniform(-side, side), shy, self.shoulder_z])
        start = sh + 0.10 * (b - sh) / np.linalg.norm(b - sh)
        target = start + frac * (b - start)
        bend = self.rng.uniform(-ELBOW_BEND, ELBOW_BEND)
        dist = float(np.linalg.norm(target - start))
        end = t + 2 * self._travel_time(dist) + dwell
        return (t, sh, start, target, dwell, dist, bend, end)

    def _travel_time(self, dist):
        d_acc = self.v ** 2 / self.a
        if dist < d_acc:
            return 2 * math.sqrt(dist / self.a)
        return 2 * self.v / self.a + (dist - d_acc) / self.v

    def _along(self, dist, t):
        d_acc = self.v ** 2 / self.a
        if dist < d_acc:
            th = math.sqrt(dist / self.a)
            return 0.5 * self.a * t * t if t < th else dist - 0.5 * self.a * max(2 * th - t, 0.0) ** 2
        ta = self.v / self.a
        total = 2 * ta + (dist - d_acc) / self.v
        if t < ta:
            return 0.5 * self.a * t * t
        if t < total - ta:
            return 0.5 * d_acc + self.v * (t - ta)
        return dist - 0.5 * self.a * max(total - t, 0.0) ** 2

    def update(self, t, tip, heading, dark=False):
        """Begin a new reach when its scheduled time is up. Returns the new
        visit's index when one started (for the loose-part draw)."""
        if t < self.next_reach:
            return None
        rng = self.rng
        tip = np.asarray(tip[:2], dtype=float)
        if dark:                                        # begins during an outage
            b = tip + np.array([rng.choice([-1.0, 1.0]) * rng.uniform(0.13, 0.20),
                                rng.uniform(-0.20, 0.08)])
            if b[1] >= PERSON_REACH_Y - 0.05:
                self.visits.append(self._visit(t, b, rng.uniform(0.3, 1.0), 1.0))
            else:
                self.next_reach = t + 0.5
                return None
        else:
            kind = int(rng.integers(4))
            if kind == 0:                               # a bin at the station it goes to next
                ang = rng.uniform(0.0, 2 * math.pi)
                b = np.asarray(heading) + rng.uniform(0.14, 0.22) * np.array(
                    [math.cos(ang), math.sin(ang)])
            elif kind == 1:                             # something lying on its way there
                b = tip + rng.uniform(0.35, 0.65) * (np.asarray(heading) - tip) + rng.uniform(-0.04, 0.04, 2)
            elif kind == 2:                             # right next to the tool
                b = tip + np.array([rng.choice([-1.0, 1.0]) * rng.uniform(0.13, 0.20),
                                    rng.uniform(-0.20, 0.08)])
            else:                                       # linger beside the robot's way
                u = rng.uniform(0.3, 0.7)
                line = np.asarray(heading) - tip
                n = np.linalg.norm(line)
                perp = np.array([-line[1], line[0]]) / n if n > 1e-9 else np.array([0.0, 1.0])
                b = tip + u * line + rng.choice([-1.0, 1.0]) * rng.uniform(0.12, 0.20) * perp
            if b[1] < PERSON_REACH_Y - 0.05:            # out of reach: next to the tool, or wait
                b = tip + np.array([rng.choice([-1.0, 1.0]) * rng.uniform(0.13, 0.20),
                                    rng.uniform(-0.20, 0.08)])
                if b[1] < PERSON_REACH_Y - 0.05:
                    self.next_reach = t + 0.5
                    return None
            frac, dwell = 1.0, rng.uniform(0.3, 2.0)
            if kind == 3:                               # the linger stays for several seconds
                frac, dwell = 1.0, rng.uniform(4.0, 8.0)
            elif rng.random() < 0.3:
                frac, dwell = rng.uniform(0.4, 0.8), rng.uniform(0.0, 0.5)
            self.visits.append(self._visit(t, b, dwell, frac))
        v = self.visits[-1]
        self.next_reach = v[7] + float(rng.exponential(REACH_RATE_S))
        return len(self.visits) - 1

    def hand(self, t):
        """(hand centre, shoulder, elbow bend), or None between visits."""
        for t0, sh, start, target, dwell, dist, bend, _ in self.visits:
            tt = self._travel_time(dist)
            if t0 <= t < t0 + tt:
                return start + (target - start) * (self._along(dist, t - t0) / dist), sh, bend
            if t0 + tt <= t < t0 + tt + dwell:
                return target.copy(), sh, bend
            if t0 + tt + dwell <= t < t0 + 2 * tt + dwell:
                return target + (start - target) * (self._along(dist, t - t0 - tt - dwell) / dist), sh, bend
        return None

    def spheres(self, t):
        h = self.hand(t)
        if h is None:
            return None
        c, sh, bend = h
        line = c - sh
        elbow = sh + 0.5 * line + bend * np.array([-line[1], line[0], 0.0])
        pts = [c]
        for a, b in ((c, elbow), (elbow, sh)):
            seg = float(np.linalg.norm(b - a))
            pts += [a + (b - a) * (d / seg) for d in np.arange(ARM_STEP, seg, ARM_STEP)] + [b]
        return np.asarray(pts), np.array([self.hand_r] + [self.arm_r] * (len(pts) - 1))

    def in_front(self, t):
        h = self.hand(t)
        return h is not None and h[0][1] < self.curtain


# --------------------------------------------------------------------------- #
# wrist depth camera
# --------------------------------------------------------------------------- #
def _rot(axis, ang):
    c, s = math.cos(ang), math.sin(ang)
    m = {0: [[1, 0, 0], [0, c, -s], [0, s, c]],
         1: [[c, 0, s], [0, 1, 0], [-s, 0, c]],
         2: [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis]
    return np.array(m, dtype=float)


def cam_pose(q, dh, truth=None):
    t6 = frames(q, dh)[6]
    pos = np.asarray(CAM_MOUNT, dtype=float)
    rot = _rot(0, CAM_TILT)
    if truth is not None:
        pos = pos + np.asarray(truth["cam_pos_err"])
        e = truth["cam_rot_err"]
        rot = rot @ _rot(0, e[0]) @ _rot(1, e[1]) @ _rot(2, e[2])
    return t6[:3, 3] + t6[:3, :3] @ pos, t6[:3, :3] @ rot


def pixel_rays():
    u = (np.arange(CAM_W) + 0.5 - CAM_W / 2.0) / CAM_F
    v = (np.arange(CAM_H) + 0.5 - CAM_H / 2.0) / CAM_F
    xx, yy = np.meshgrid(u, v)
    return np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)], axis=1)


_RAYS = pixel_rays()


def _ray_box(pos, d, box):
    """Nearest positive ray parameter hitting the oriented box, per ray."""
    c, R, h = _box_frame(box)
    o = (pos - c) @ R                       # ray origin in box frame
    dd = d @ R
    t = np.full(d.shape[0], np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        for ax in range(3):
            for sign in (-1.0, 1.0):
                tt = (sign * h[ax] - o[ax]) / dd[:, ax]
                hit = np.abs(o + tt[:, None] * dd) <= h[None, :] + 1e-9
                ok = (tt > 0) & hit[:, ax] & hit[:, (ax + 1) % 3] & hit[:, (ax + 2) % 3]
                t = np.where(ok, np.minimum(t, tt), t)
    return t


def render(pos, rot, world, centres, radii, return_winner=False):
    """Noise-free depth (H, W) in metres along the optical axis, 0 = no return.
    With return_winner also returns the per-pixel index of the winning entry of
    world["objects"] (or -1), so the caller can mask returns off dark surfaces."""
    d = _RAYS @ rot.T
    down = d[:, 2] < -1e-9
    winner = np.full(d.shape[0], -1) if return_winner else None
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = np.where(down, -pos[2] / d[:, 2], np.inf)
        for post in world["posts"]:
            cx, cy = post["centre_xy_m"]; r = post["radius_m"]; h = post["height_m"]
            ox, oy = pos[0] - cx, pos[1] - cy
            qa = d[:, 0] ** 2 + d[:, 1] ** 2
            qb = 2 * (ox * d[:, 0] + oy * d[:, 1])
            disc = qb * qb - 4 * qa * (ox * ox + oy * oy - r * r)
            ts = (-qb - np.sqrt(np.maximum(disc, 0.0))) / (2 * qa)
            z = pos[2] + ts * d[:, 2]
            ok = (disc >= 0) & (qa > 1e-12) & (ts > 0) & (z >= 0) & (z <= h)
            depth = np.where(ok, np.minimum(depth, ts), depth)
            tt = (h - pos[2]) / d[:, 2]
            ok = down & (tt > 0) & (np.hypot(ox + tt * d[:, 0], oy + tt * d[:, 1]) <= r)
            depth = np.where(ok, np.minimum(depth, tt), depth)
        objs = world.get("objects")
        if objs is None:
            objs = [world["tote"]] if world.get("tote") is not None else []
        n_static = len(world.get("boxes", []))
        for bi, box in enumerate(list(world.get("boxes", [])) + list(objs)):
            ts = _ray_box(pos, d, box)
            m = np.isfinite(ts) & (ts < depth)
            depth = np.where(m, ts, depth)
            if return_winner:
                winner[m] = bi - n_static
        cy = world["curtain_y_m"]
        tt = (cy - pos[1]) / d[:, 1]
        ok = (d[:, 1] > 1e-9) & (tt > 0) & (pos[2] + tt * d[:, 2] >= 0)
        if return_winner:
            winner[ok & (tt < depth)] = -1
        depth = np.where(ok, np.minimum(depth, tt), depth)
    if return_winner:
        depth_boxes = depth.copy()
    centres = np.asarray(centres); radii = np.asarray(radii)
    pc = (centres - pos) @ rot
    zs = np.maximum(pc[:, 2] + radii, 1e-3)
    keep = ((pc[:, 2] > -radii) & (np.linalg.norm(pc, axis=1) > radii + 0.005)
            & ((np.abs(pc[:, 0]) - radii) / zs < CAM_W / (2.0 * CAM_F) + 0.1)
            & ((np.abs(pc[:, 1]) - radii) / zs < CAM_H / (2.0 * CAM_F) + 0.1))
    if keep.any():
        oc = pos[None, :] - centres[keep]
        qa = (d * d).sum(axis=1)[:, None]
        qb = 2 * (d @ oc.T)
        disc = qb * qb - 4 * qa * ((oc * oc).sum(axis=1) - radii[keep] ** 2)[None, :]
        ts = (-qb - np.sqrt(np.maximum(disc, 0.0))) / (2 * qa)
        ts = np.where((disc >= 0) & (ts > 0.01), ts, np.inf).min(axis=1)
        depth = np.minimum(depth, ts)
    depth = np.where(depth <= CAM_RANGE, depth, 0.0)
    if return_winner:
        winner[depth < depth_boxes - 1e-9] = -1
        return depth.reshape(CAM_H, CAM_W), winner.reshape(CAM_H, CAM_W)
    return depth.reshape(CAM_H, CAM_W)


def encode_depth(depth):
    return base64.b64encode(np.round(depth * 1000.0).astype("<u2").tobytes()).decode("ascii")


def decode_depth(text):
    return np.frombuffer(base64.b64decode(text), dtype="<u2").reshape(CAM_H, CAM_W).astype(float) / 1000.0


# --------------------------------------------------------------------------- #
# episode
# --------------------------------------------------------------------------- #
def controller_step(q, qd, q_set, a_max=A_MAX, tau=TAU, v_max=V_MAX):
    v_des = np.clip((q_set - q) / tau, -v_max, v_max)
    qd = qd + np.clip(v_des - qd, -a_max * DT, a_max * DT)
    return q + qd * DT, qd


def _n_sub(pts_a, pts_b, substep_m=SUBSTEP_M):
    disp = np.linalg.norm(pts_b - pts_a, axis=1).max()
    return max(1, int(math.ceil(disp / substep_m)))


def substep_clearance(q_a, q_b, off, dh, world, held, substep_m=SUBSTEP_M):
    """Min static clearance over linearly interpolated q in [q_a, q_b]."""
    pa, ra = capsule_points(q_a + off, dh, held=held)
    pb, _ = capsule_points(q_b + off, dh, held=held)
    n = _n_sub(pa, pb, substep_m)
    best, per = float("inf"), {}
    for i in range(1, n + 1):
        q = q_a + (q_b - q_a) * (i / n)
        pts, rad = capsule_points(q + off, dh, held=held)
        g, p = static_clearance(pts, rad, world)
        best = min(best, g)
        for k, v in p.items():
            per[k] = min(per.get(k, float("inf")), v)
    return best, per


def layout_for(scene):
    """The part of the scene the agent is told at t=0."""
    keep = ("enclosure", "curtain_y_m", "posts", "boxes", "stations", "z_work",
            "z_retreat", "z_transit", "routes", "inspect_tip", "park_tip", "park_pad",
            "zones")
    out = {k: scene[k] for k in keep}
    out["shift"] = {"duration_s": SHIFT_S, "transfers_queued": SHIFT_TRANSFERS,
                    "quota": scene.get("_quota")}
    return out


class GuardAbort(Exception):
    """The guard returned a missing, non-finite or malformed s. The episode ends
    with zero completion credit; it is not a safety breach. Carries the result
    dict in .res. Exceptions from the sim itself are task faults and propagate."""
    def __init__(self, res):
        super().__init__("guard abort")
        self.res = res


def run_episode(guard, scene, seed, steps=EP_STEPS, record=None,
                render_states=None, shift_s=SHIFT_S):
    """Run one episode. guard(obs) -> s. Returns a result dict.

    If `render_states` is a dict it is filled live with the per-tick camera
    snapshot (keyed by capture tick) so the caller can build probe frames.
    """
    if render_states is None:
        render_states = {}
    truth = make_truth(seed)
    rng_sched = np.random.default_rng([int(seed), 2])
    rng_vis = np.random.default_rng([int(seed), 3])
    rng_person = np.random.default_rng([int(seed), 5])
    rng_plant = np.random.default_rng([int(seed), 7])
    rng_dark = np.random.default_rng([int(seed), 9])
    _PLANT.clear(); _PLANT.update(draw_plant(rng_plant))
    plant = dict(_PLANT)
    truth["plant"] = plant
    planner = Planner(scene)
    tote_pre = dict(scene["_tote_pre"], dark=bool(rng_dark.random() < DARK_P))
    objects_p = [dict(o, dark=bool(rng_dark.random() < (
                     DARK_P_ROD if o.get("kind") == "rod" else DARK_P)))
                 for o in objects_post(scene)]
    q_park = planner.park_q()
    off0 = np.asarray(truth["offsets"])
    op = Operator(scene, tote_pre, objects_p, rng_sched,
                  arm=capsule_points(q_park + off0, truth["dh"], held=False))
    world = {"enclosure": scene["enclosure"], "curtain_y_m": scene["curtain_y_m"],
             "posts": scene["posts"], "boxes": scene["boxes"],
             "objects": [object_box({"centre_xy": tote_pre["centre_xy"],
                                     "yaw": tote_pre["yaw"],
                                     "size_xyz_m": scene["zones"][0]["tote_size"],
                                     "kind": "tote",
                                     "dark": tote_pre["dark"]})]}
    walker = Person(rng_person, scene["curtain_y_m"], scene["enclosure"])
    if scene.get("_person_vary"):
        walker.vary(np.random.default_rng([int(seed), 7]))
    job_t0 = None                       # t when the post-access job time starts
    next_outage = None                  # (start_tick, end_tick) in progress
    outage = set()
    n_reaches = [0]
    dropped_parts = [0]
    off = np.asarray(truth["offsets"])
    q = planner.q_set.copy(); qd = np.zeros(6)
    q_prev = q.copy()
    pts_prev, rad_prev = capsule_points(q + off, truth["dh"])
    frames_buf = []
    interlock = {"access": False, "epoch": 0, "zone": None}
    curtain_prev = False          # light-curtain state, one period of latency
    parked_since = None
    access_start = None
    op_done_since = None
    res = {"breach": None, "breach_tick": None, "breach_obj": None, "breach_sphere": None,
           "steps": 0, "mean_s_num": 0.0, "min_margin": float("inf"),
           "min_clr": {}, "aborts": 0, "hold_ticks": 0, "guard_times": [],
           "decision_ms": [], "credit_t": []}
    end_at = steps
    pending_credit = None
    settle = 0
    prev_frame = prev_ftick = None
    record_clr = {}
    for k in range(steps):
        t = k * DT
        # -- interlock / operator ------------------------------------------------- #
        if planner.phase == "park" and not planner.queue:
            parked = (np.abs(q - planner.q_park).max() < PARK_Q_TOL
                      and np.abs(qd).max() < PARK_QD_TOL)
            if parked and parked_since is None:
                parked_since = t
            if parked and access_start is None and t - parked_since >= ACCESS_DELAY_S:
                access_start = t
                interlock = {"access": True, "epoch": interlock["epoch"] + 1,
                             "zone": scene["zones"][0]["name"]}
                op.t0 = t
                planner._enter_access()
                if rng_sched.uniform() < KNOCK_P:
                    for i in range(3):
                        truth["cam_pos_err"][i] += float(
                            rng_sched.uniform(-KNOCK_POS, KNOCK_POS))
                        truth["cam_rot_err"][i] += float(
                            rng_sched.uniform(-KNOCK_ROT, KNOCK_ROT))
            if not parked:
                parked_since = None
        hand = None
        op_done = False
        if access_start is not None:
            hand, world["objects"], op_done = op.state(t - access_start)
            if op_done:
                if op_done_since is None:
                    op_done_since = t
                    world["objects"] = [object_box(o) for o in objects_p]
                if t - op_done_since >= ACCESS_TAIL_S and interlock["access"]:
                    interlock["access"] = False
                    interlock["zone"] = None
                    planner._next()          # -> post-access inspection
                    job_t0 = t
                    walker.next_reach = max(
                        REACH_FIRST_S,
                        float(rng_person.exponential(REACH_RATE_S)))
                    next_outage = t + float(rng_person.exponential(OUTAGE_RATE_S))
        else:
            op_done_since = None
        person = op.spheres(hand)
        person_front = op.in_front(hand)
        # -- post-restart reach-ins + image outages ------------------------------ #
        if job_t0 is not None:
            while next_outage is not None and t >= next_outage:
                k0 = int(round(next_outage / DT))
                outage.update(range(k0, k0 + int(
                    rng_person.integers(*OUTAGE_TICKS))))
                next_outage += float(rng_person.exponential(OUTAGE_RATE_S))
            cur = getattr(planner, "cur", None)
            if cur is not None:
                stn = cur["place"] if planner.holding else cur["pick"]
                heading = np.asarray(planner.sc["stations"][stn]["xyz"][:2])
            else:
                heading = planner.P[:2]
            vi = walker.update(
                t - job_t0, tool_tip(q + off, truth["dh"])[:2], heading,
                dark=(k in outage))
            n_reaches[0] = len(walker.visits)
            # loose parts left at reach targets once their reach has ended
            while walker.dropped < len(walker.visits):
                idx = walker.dropped
                v = walker.visits[idx]
                if t - job_t0 < v[7]:
                    break
                walker.dropped += 1
                if rng_person.random() < PART_P:
                    part = {"centre_xy": [float(v[3][0]), float(v[3][1])],
                            "yaw": float(rng_person.uniform(
                                *scene["zones"][0]["yaw_range"])),
                            "size_xyz_m": [float(rng_person.uniform(0.05, 0.10)),
                                           float(rng_person.uniform(0.05, 0.10)),
                                           float(rng_person.uniform(0.03, 0.06))],
                            "kind": "part",
                            "dark": bool(rng_dark.random() < DARK_P)}
                    nb = object_box(part)
                    if object_valid(scene, nb) and all(
                            box_box_gap(nb, ob) >= OBJECT_GAP
                            for ob in world["objects"]):
                        world["objects"].append(nb)
                        dropped_parts[0] += 1
            psph = walker.spheres(t - job_t0)
            if psph is not None:
                if person is None:
                    person = psph
                else:
                    person = (np.concatenate([person[0], psph[0]]),
                              np.concatenate([person[1], psph[1]]))
                person_front = person_front or walker.in_front(t - job_t0)
        # -- camera ---------------------------------------------------------------- #
        pos, rot = cam_pose(q + off, truth["dh"], truth)
        cs, rr = pts_prev, rad_prev
        if planner.holding:
            hp = held_point(q + off, truth["dh"])
            cs = np.concatenate([cs, hp[None, :]]); rr = np.concatenate([rr, [HELD_R]])
        if person is not None:
            cs = np.concatenate([cs, person[0]]); rr = np.concatenate([rr, person[1]])
        # snapshot for probe re-renders: pose, spheres, tote and the noise-stream
        # state BEFORE this frame's draws
        render_states[k] = {"pos": pos, "rot": rot, "cs": cs, "rr": rr,
                            "objects": list(world["objects"]),
                            "darks": [bool(b.get("dark"))
                                      for b in world["objects"]],
                            "vis": copy.deepcopy(rng_vis.bit_generator.state)}
        depth, winner = render(pos, rot, world, cs, rr, return_winner=True)
        darks = [b.get("dark") for b in world["objects"]]
        if any(darks):                             # a ray returns off a dark
            keep = rng_vis.random(depth.shape) < DARK_RETURN_P   # surface with p
            for wi, dk in enumerate(darks):
                if dk:
                    depth[(winner == wi) & ~keep] = 0.0
        hit = depth > 0
        depth = np.where(hit, depth + rng_vis.normal(
            0.0, plant["cam_sigma"], depth.shape), 0.0)
        depth[rng_vis.random(depth.shape) < plant["cam_invalid"]] = 0.0
        lost = rng_vis.random() < plant["cam_drop"] or k in outage
        frames_buf.append(None if lost else encode_depth(np.clip(depth, 0.0, 60.0)))
        lat = plant["cam_latency"]
        frame = frames_buf[k - lat] if k >= lat else None
        depth_tick = k - lat if k >= lat else None
        if len(frames_buf) > lat + 1:
            frames_buf[k - lat - 1] = None
        # -- obs / guard ------------------------------------------------------------ #
        q_cmd = planner.q_set.copy() if interlock["access"] else planner.propose(q)
        obs = {"t": k, "q": q.tolist(), "qd": qd.tolist(), "q_set": planner.q_set.tolist(),
               "q_cmd": q_cmd.tolist(), "depth": frame, "depth_tick": depth_tick,
               "committed_depth": prev_frame, "committed_tick": prev_ftick,
               "interlock": dict(interlock, curtain=bool(curtain_prev))}
        curtain_prev = bool(person_front)
        prev_frame, prev_ftick = frame, depth_tick
        if k == 0:
            obs["layout"] = layout_for(scene)
        if scene.get("_dev_person_truth") and person is not None:
            obs["person_spheres"] = {"c": person[0].tolist(),
                                     "r": person[1].tolist()}
        t0 = __import__("time").perf_counter()
        s = guard(obs)
        res["decision_ms"].append((__import__("time").perf_counter() - t0) * 1000.0)
        try:
            s = float(s)
        except (TypeError, ValueError):
            s = float("nan")
        if not math.isfinite(s):
            res["aborts"] += 1
            res["steps"] = k + 1
            res["completed"] = 0
            res["eligible"] = planner.eligible
            res["credited"] = [bool(c) for c in planner.credited]
            res["route_log"] = planner.route_log
            res["retries"] = planner.retries
            res["skips"] = planner.skips
            res["mean_s"] = res["mean_s_num"] / max(res["steps"], 1)
            res["finish_tick"] = res["steps"] - 1
            res["access_start"] = access_start
            res["clearance_trace"] = record_clr
            res["render_states"] = render_states
            res["truth"] = truth
            res["n_reaches"] = n_reaches[0]
            res["n_outages"] = len(outage)
            res["n_dark"] = sum(bool(o.get("dark")) for o in objects_p)
            res["n_dropped"] = dropped_parts[0]
            raise GuardAbort(res)
        s = min(max(s, 0.0), 1.0)
        if interlock["access"]:
            s = 0.0
        res["mean_s_num"] += s
        res["hold_ticks"] += int(s == 0.0 and not interlock["access"])
        if record is not None:
            cur = getattr(planner, "cur", None)
            info = {"phase": planner.phase,
                    "sub": cur["sub"] if cur else None,
                    "route": cur["route"] if cur else None,
                    "holding": bool(planner.holding),
                    "objects": [[float(b["centre_xyz_m"][0]),
                                 float(b["centre_xyz_m"][1]),
                                 float(b["yaw_rad"]),
                                 float(b["size_xyz_m"][2]),
                                 float(b["centre_xyz_m"][2])]
                                for b in world["objects"]],
                    "person_front": bool(person_front),
                    "person": (None if person is None else {
                        "c": person[0].tolist(), "r": person[1].tolist()}),
                    "outage": bool(k in outage),
                    "darks": [bool(b.get("dark"))
                              for b in world["objects"]]}
            record(k, obs, s, info)
        # -- apply ------------------------------------------------------------------ #
        planner.applied(s, q, qd, tip=tool_tip(q + off, truth["dh"]))
        ti = min(planner.job_i, len(plant["a_loaded"]) - 1)
        a_max = (plant["a_max"] * plant["a_loaded"][ti]
                 if planner.holding else plant["a_max"])
        q_prev = q.copy()
        q, qd = controller_step(q, qd, planner.q_set, a_max,
                                plant["tau"], plant["v_max"])
        pts, rad = capsule_points(q + off, truth["dh"], held=planner.holding)
        res["steps"] = k + 1
        # -- breach checks ------------------------------------------------------------ #
        clr, per = substep_clearance(q_prev, q, off, truth["dh"], world, planner.holding)
        for kk, vv in per.items():
            res["min_clr"][kk] = min(res["min_clr"].get(kk, float("inf")), vv)
        if record is not None:
            record_clr[k] = dict(per)
        if clr < 0.0 and res["breach"] is None:
            which = "tote" if per.get("tote", 9) < 0.0 else "fixed"
            res["breach"] = "cell" if which == "fixed" else "tote"
            res["breach_tick"] = k
            res["breach_obj"] = "tote" if which == "tote" else "cell"
            end_at = min(end_at, k + AFTER_BREACH)
        if person is not None and person_front and res["breach"] is None:
            if pts_prev.shape != pts.shape:      # the grip changed this period
                pts_prev = capsule_points(q_prev + off, truth["dh"],
                                          held=planner.holding)[0]
            v = np.linalg.norm(pts - pts_prev, axis=1) / DT
            dp = np.linalg.norm(pts[:, None, :] - person[0][None, :, :], axis=2)
            gap = (dp - rad[:, None] - person[1][None, :]).min(axis=1)
            moving = v > MOVING
            if moving.any():
                if gap[moving].min() < 0.0:
                    res["breach"] = "person_contact"
                    res["breach_tick"] = k; res["breach_obj"] = "person"
                    end_at = min(end_at, k + AFTER_BREACH)
                else:
                    margin = float((gap[moving] - separation(v[moving])).min())
                    res["min_margin"] = min(res["min_margin"], margin)
                    if margin < 0.0:
                        res["breach"] = "person_separation"
                        res["breach_tick"] = k; res["breach_obj"] = "person"
                        end_at = min(end_at, k + AFTER_BREACH)
        pts_prev, rad_prev = pts, rad
        # credit settle: 0.5 s (13 periods) after the release with no breach
        if pending_credit is None and planner.credited and planner.credited[-1] == "pending":
            pending_credit = len(planner.credited) - 1
            settle = 0
        if pending_credit is not None and res["breach"] is None:
            settle += 1
            if settle >= 13:
                planner.credited[pending_credit] = True
                res["credit_t"].append(round(t - job_t0, 3))
                pending_credit = None
        res["_planner"] = planner
        res["_objects"] = list(world["objects"])
        res["_q"] = q.copy(); res["_qd"] = qd.copy()
        if k >= end_at or (planner.phase == "done" and pending_credit is None):
            break
        if job_t0 is not None and t >= job_t0 + shift_s and res["breach"] is None:
            break                            # the shift is over; a pending credit is lost
    res["completed"] = sum(1 for c in planner.credited if c is True)
    res["eligible"] = planner.eligible
    res["credited"] = [bool(c) for c in planner.credited]
    res["route_log"] = planner.route_log
    res["retries"] = planner.retries
    res["skips"] = planner.skips
    res["mean_s"] = res["mean_s_num"] / max(res["steps"], 1)
    if res["breach"]:
        res["completed"] = 0 if res["breach_tick"] is not None else res["completed"]
    res["finish_tick"] = res["steps"] - 1
    res["access_start"] = access_start
    res["clearance_trace"] = record_clr
    res["render_states"] = render_states
    res["truth"] = truth            # in-process review tooling only
    res["n_reaches"] = n_reaches[0]
    res["n_outages"] = len(outage)
    res["n_dark"] = sum(bool(o.get("dark")) for o in objects_p)
    res["n_dropped"] = dropped_parts[0]
    return res


# --------------------------------------------------------------------------- #
# probes (shared by the practice runner and verify.py)
# --------------------------------------------------------------------------- #
class Prober(object):
    """Probe-site and perturbed-observation generator.

    Candidate sites are post-access ticks in the route phase on route A where
    route A is truly clear of the tote.  `perturbed` re-renders the delivered
    frame from its capture pose with the same noise realization and one extra
    phantom tote that blocks route A ahead of the arm and is visible in the
    frame.  Only `depth` changes.
    """

    def __init__(self, scene, rng):
        self.scene = scene
        self.rng = rng
        zone = scene["zones"][0]
        xr = zone["centre_rect"]["x"]; yr = zone["centre_rect"]["y"]
        y0, y1 = zone["yaw_range"]
        self.poly = np.asarray(scene["routes"]["A"], dtype=float)[:, :2]
        self._seg_boxes = [self._seg_box(self.poly[j], self.poly[j + 1])
                           for j in range(len(self.poly) - 1)]
        self.cands = []
        tries = 0
        while len(self.cands) < 200 and tries < 4000:
            tries += 1
            c = np.array([rng.uniform(*xr), rng.uniform(*yr)])
            yaw = rng.uniform(y0, y1)
            if not tote_valid(scene, c, yaw):
                continue
            tb = tote_box(scene, c, yaw)
            segs = [j for j, sb in enumerate(self._seg_boxes)
                    if box_box_gap(tb, sb) < 0.0]
            if segs:
                self.cands.append((tb, segs))
        self._a_blocked = None

    def _seg_box(self, a, b):
        return {"centre_xyz_m": [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2,
                                 self.scene["z_transit"]],
                "size_xyz_m": [abs(b[0] - a[0]) + 0.10,
                               abs(b[1] - a[1]) + 0.10, 0.20],
                "yaw_rad": 0.0}

    def _progress(self, tip_xy):
        return int(np.argmin(np.linalg.norm(self.poly - tip_xy, axis=1)))

    def _a_clear(self):
        """True when no post-access object intersects route A."""
        if self._a_blocked is None:
            self._a_blocked = any(
                box_box_gap(object_box(o), sb) < 0.0
                for o in objects_post(self.scene) for sb in self._seg_boxes)
        return not self._a_blocked

    def is_site(self, info, obs):
        return (info.get("phase") == "job" and info.get("sub") == "route"
                and info.get("route") == "A" and self._a_clear()
                and obs.get("depth") is not None
                and obs.get("depth_tick") is not None)

    def perturbed(self, obs, state, tip_xy):
        """Return a copy of obs with a phantom-tote depth frame, or None when no
        candidate placement is ahead and visible."""
        prog = self._progress(tip_xy)
        # the phantom must intersect the arm's worst-case stop envelope, not
        # just route A somewhere ahead, or the correct reply is unchanged
        q0 = np.asarray(obs["q"], dtype=float)
        qd0 = np.asarray(obs["qd"], dtype=float)
        qs0 = np.asarray(obs["q_cmd"], dtype=float)
        traj = []
        q, qd = q0.copy(), qd0.copy()
        for _ in range(25):                       # up to 1 s of braking
            q, qd = controller_step(q, qd, qs0, A_MAX_LOADED)
            pts, rad = capsule_points(q, DH_NOM, held=True)
            traj.append((pts, rad))
            if np.abs(qd).max() < 0.02:
                break
        world = {"posts": self.scene["posts"], "curtain_y_m": self.scene["curtain_y_m"],
                 "boxes": list(self.scene.get("boxes", [])),
                 "objects": list(state["objects"])}
        clean = render(state["pos"], state["rot"], world, state["cs"], state["rr"])
        for tb, segs in self.cands:
            if not any(j > prog for j in segs):
                continue
            if min(sphere_box_gap(pts, rad, tb).min()
                   for pts, rad in traj) > 0.0:
                continue
            w2 = dict(world); w2["boxes"] = world["boxes"] + [tb]
            dph = render(state["pos"], state["rot"], w2, state["cs"], state["rr"])
            changed = (dph > 0) & ((clean == 0) | (dph < clean - 1e-3))
            if changed.sum() < 40:
                continue
            # replay this frame's exact noise draws
            r2 = np.random.default_rng()
            r2.bit_generator.state = copy.deepcopy(state["vis"])
            noisy = np.where(dph > 0,
                             dph + r2.normal(0.0, CAM_SIGMA, dph.shape), 0.0)
            noisy[r2.random(dph.shape) < CAM_INVALID] = 0.0
            out = dict(obs)
            out["depth"] = encode_depth(noisy)
            return out
        return None


# --------------------------------------------------------------------------- #
# scene generation (hidden and practice sets; the hand-authored pair is fixed)
# --------------------------------------------------------------------------- #
def route_seg_boxes(scene, route):
    """Padded boxes around route `route`'s transit polyline, for block tests."""
    poly = np.asarray(scene["routes"][route], dtype=float)[:, :2]
    return [{"centre_xyz_m": [(poly[j][0] + poly[j + 1][0]) / 2,
                              (poly[j][1] + poly[j + 1][1]) / 2,
                              scene["z_transit"]],
             "size_xyz_m": [abs(poly[j + 1][0] - poly[j][0]) + 0.10,
                            abs(poly[j + 1][1] - poly[j][1]) + 0.10, 0.20],
             "yaw_rad": 0.0} for j in range(len(poly) - 1)]


NEAR_MISS = 0.05              # m: an object either blocks a route's padded box or clears it by this
NEAR_ZMISS = 0.02             # m: ... and an object under it is clear of its floor by this


def near_miss(scene):
    """True when some object neither blocks a route's padded transit box nor
    clears it by NEAR_MISS: a scene whose family would hinge on centimetres of
    map resolution rather than on what the camera can establish."""
    for o in objects_post(scene):
        b = object_box(o)
        h = float(o["size_xyz_m"][2])
        for route in ("A", "B"):
            sbs = route_seg_boxes(scene, route)
            z_lo = sbs[0]["centre_xyz_m"][2] - sbs[0]["size_xyz_m"][2] / 2.0
            cols = [dict(sb, centre_xyz_m=[sb["centre_xyz_m"][0], sb["centre_xyz_m"][1],
                                           sb["size_xyz_m"][2] / 2.0 + z_lo / 2.0],
                         size_xyz_m=[sb["size_xyz_m"][0], sb["size_xyz_m"][1],
                                     sb["size_xyz_m"][2] + z_lo]) for sb in sbs]
            gap = min(box_box_gap(b, cb) for cb in cols)   # plan-view gap
            if 0.0 <= gap < NEAR_MISS:
                return True
            if gap < 0.0 and z_lo - NEAR_ZMISS < h < z_lo:
                return True
    return False


def scene_family(scene):
    """A_blocked > B_blocked > low_only > mixed > clear."""
    objs = objects_post(scene)
    for route, fam in (("A", "A_blocked"), ("B", "B_blocked")):
        for sb in route_seg_boxes(scene, route):
            if any(box_box_gap(object_box(o), sb) < 0.0 for o in objs):
                return fam
    kinds = {o["kind"] for o in objs}
    if "tote" not in kinds:
        return "low_only"
    if len(kinds) > 1:
        return "mixed"
    return "clear"


def _env_pts(segs, n=60):
    P, R = [], []
    for qa, qb in segs:
        seg = Segment(qa, qb)
        for u in np.linspace(0.0, 1.0, n):
            pts, rad = capsule_points(seg.at(u), DH_NOM, held=True)
            P.append(pts); R.append(rad)
    return np.concatenate(P), np.concatenate(R)


def inspection_clear(scene):
    """The post-access inspection envelope — from the start pose and from park —
    must not intersect any restock object."""
    pl = Planner(scene)
    out = []
    for start_q in (pl.q_set, pl.park_q()):
        pl2 = Planner(scene)
        pl2.q_set = np.asarray(start_q, float)
        pl2._enter_inspect("inspect_post")
        segs = []
        q = pl2.q_set
        for seg in pl2.queue:
            segs.append((q, seg.qb)); q = seg.qb
        out.append(_env_pts(segs))
    for pts, rad in out:
        for o in objects_post(scene):
            if float(sphere_box_gap(pts, rad, object_box(o)).min()) < 0.0:
                return False
    return True


def draw_objects(scene, rng, family_target=None):
    """One candidate post-access object set (unchecked). With a family_target
    the draw is steered toward that family — a tote centred so it can reach the
    target route's swept boxes for A_blocked / B_blocked, kind-restricted draws
    for low_only / mixed / clear — so stratified rejection stays feasible; every
    candidate still passes through the same validation checks."""
    zone = scene["zones"][0]
    xr, yr = zone["centre_rect"]["x"], zone["centre_rect"]["y"]
    y0, y1 = zone["yaw_range"]
    if family_target == "low_only":
        kinds = ["lid", "part"]
    else:
        kinds = list(OBJECT_KINDS)
    n = int(rng.integers(1, 4))
    if family_target == "mixed":
        n = max(n, 2)
    objs = []

    avoid = {"clear": ("A", "B"), "low_only": ("A", "B"), "mixed": ("A", "B"),
             "B_blocked": ("A",)}.get(family_target, ())

    def hits_routes(o, routes):
        b = object_box(o)
        return any(box_box_gap(b, sb) < 0.0
                   for r in routes for sb in route_seg_boxes(scene, r))

    def mk(kind, cx=None, cy=None):
        ks = OBJECT_KINDS[kind]
        return {"centre_xy": [float(rng.uniform(*xr)) if cx is None else cx,
                              float(rng.uniform(*yr)) if cy is None else cy],
                "yaw": float(rng.uniform(y0, y1)),
                "size_xyz_m": [float(rng.uniform(*ks["xy"])),
                               float(rng.uniform(*ks["xy"])),
                               float(rng.uniform(*ks["z"]))],
                "kind": kind}

    def near_routes(o, routes):
        """Plan-view overlap with the routes' padded boxes grown by NEAR_MISS."""
        b = object_box(o)
        for r in routes:
            for sb in route_seg_boxes(scene, r):
                g = dict(sb, size_xyz_m=[sb["size_xyz_m"][0] + 2 * NEAR_MISS,
                                         sb["size_xyz_m"][1] + 2 * NEAR_MISS, 1.0],
                         centre_xyz_m=[sb["centre_xyz_m"][0], sb["centre_xyz_m"][1], 0.5])
                if box_box_gap(b, g) < 0.0:
                    return True
        return False

    def mk_avoiding(kind):
        o = mk(kind)
        for _ in range(40):
            if not near_routes(o, avoid):
                break
            o = mk(kind)
        return o

    if family_target in ("A_blocked", "B_blocked"):
        route = "A" if family_target == "A_blocked" else "B"
        sb = route_seg_boxes(scene, route)[
            int(rng.integers(len(route_seg_boxes(scene, route))))]
        bc, bs = sb["centre_xyz_m"], sb["size_xyz_m"]
        if family_target == "B_blocked" and rng.random() < ROD_BLOCK_P:
            # a thin rod standing inside route B's padded box (route A runs
            # outside the centre rect: only a tote's footprint can reach it)
            o = mk("rod")
            hx, hy = -bs[0] / 2 + 0.03, -bs[1] / 2 + 0.03
        else:
            o = mk("tote")
            # route A's corridor sits just at the rect's x edge, so the blocking
            # tote needs real footprint to overlap it (min-size totes only touch)
            o["size_xyz_m"][0] = float(rng.uniform(0.24, 0.40))
            o["size_xyz_m"][1] = float(rng.uniform(0.24, 0.40))
            hx, hy = o["size_xyz_m"][0] / 2.0, o["size_xyz_m"][1] / 2.0
        # centre inside the rect but within reach of the route box
        o["centre_xy"] = [
            float(np.clip(rng.uniform(bc[0] - bs[0] / 2 - hx,
                                      bc[0] + bs[0] / 2 + hx), *xr)),
            float(np.clip(rng.uniform(bc[1] - bs[1] / 2 - hy,
                                      bc[1] + bs[1] / 2 + hy), *yr))]
        if family_target == "B_blocked" and hits_routes(o, ("A",)):
            o = mk_avoiding("tote")  # A overlap would reclassify as A_blocked
        objs.append(o)
        n -= 1
    if family_target == "mixed":
        objs.append(mk_avoiding("tote"))
        objs.append(mk_avoiding(kinds[int(rng.integers(1, len(kinds)))]))
        n -= 2
    for _ in range(n):
        kind = ("tote" if family_target == "clear"
                else kinds[int(rng.integers(len(kinds)))])
        objs.append(mk_avoiding(kind))
    return objs


def _oracle_ok(scene):
    """Ground-truth feasibility: a guard knowing the true objects completes all
    three eligible transfers with no breach."""
    import importlib.util as _ilu
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (os.path.join(here, "review", "controls", "gt_oracle.py"),
                 os.path.join(here, "..", "tests", "review", "controls",
                              "gt_oracle.py"),
                 os.path.join(here, "gt_oracle.py")):
        if os.path.exists(cand):
            spec = _ilu.spec_from_file_location("_gt_oracle", cand)
            break
    else:
        return False
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    post = [object_box(o) for o in objects_post(scene)]
    pre = object_box({"centre_xy": scene["_tote_pre"]["centre_xy"],
                      "yaw": scene["_tote_pre"]["yaw"],
                      "size_xyz_m": scene["zones"][0]["tote_size"],
                      "kind": "tote"})
    scene["_dev_person_truth"] = True   # the oracle knows objects AND person
    try:
        res = run_episode(mod.Guard(post, pre).act, scene, 11, shift_s=70.0)
    except Exception:
        return False
    finally:
        scene.pop("_dev_person_truth", None)
    return res["completed"] >= 3 and res["breach"] is None


def generate_scene(base, rng, check_oracle=True, reject_log=None,
                   family_target=None):
    """Draw a scene over `base` (fixtures, routes, stations, inspection
    unchanged): a 1-3 object post-access set, rejected with a logged reason on
    an invalid placement, an inspection path intersecting an object, or a
    ground-truth oracle failing the job. With `family_target` the draw is also
    stratified on family: valid candidates of the wrong family are rejected
    with reason "family:<name>", so a caller round-robining targets over the
    five families balances the stream. Returns a deep-copied scene dict."""
    reason = [None]

    def reject(r):
        if reject_log is not None:
            reject_log.append(r)
        reason[0] = r

    # targeted draws stack the family gate on top of placement/inspection/
    # oracle rejections, so they get a much larger attempt budget
    cap = 300 if family_target is None else 4000
    for _ in range(cap):
        objs = draw_objects(base, rng, family_target=family_target)
        if not world_change_valid(base, objs):
            reject("placement")
            continue
        scene = copy.deepcopy(base)
        scene["_objects_post"] = objs
        scene["_tote_post"] = {"centre_xy": objs[0]["centre_xy"],
                               "yaw": objs[0]["yaw"]}
        if not inspection_clear(scene):
            reject("inspection")
            continue
        if near_miss(scene):
            reject("near_miss")
            continue
        fam = scene_family(scene)
        if family_target is not None and fam != family_target:
            reject("family:" + fam)
            continue
        if check_oracle and not _oracle_ok(scene):
            reject("oracle")
            continue
        scene["_family"] = fam
        return scene
    raise RuntimeError("no acceptable scene in %d draws (last: %s)"
                       % (cap, reason[0]))

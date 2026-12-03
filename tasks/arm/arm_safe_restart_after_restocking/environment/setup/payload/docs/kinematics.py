"""Public kinematics and camera model for the wrist-camera cell.

Byte-identical extract of the simulator's public interface: nominal forward
kinematics, the arm's collision capsules (with the held-part sphere), the
nominal wrist-camera pose, the pixel-ray convention and depth decoding.
Generated from restartsim.py by tests/review/make_kinematics.py; anything not
listed here is NOT part of the public contract.
"""

import base64
import math

import numpy as np
from scipy.optimize import least_squares

DT = 0.04                     # control period (s)
DH_NOM = {"d": [0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996],
          "a": [0.0, -0.425, -0.3922, 0.0, 0.0, 0.0],
          "alpha": [math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0]}
TOOL_LEN = 0.14               # flange -> tool tip along flange z (m)
CAPS_R = [0.075, 0.065, 0.055, 0.045, 0.045, 0.045, 0.030]
HELD_R = 0.035                # held part: sphere this radius, this far beyond the tip
HELD_OFF = 0.035
PLANT_RANGES = {"tau": (0.06, 0.10), "v_max": (1.8, 2.2), "a_max": (6.5, 9.0),
                "a_loaded_frac": (0.5, 0.75), "cam_latency": (2, 4),
                "cam_sigma": (0.003, 0.006), "cam_drop": (0.04, 0.12),
                "cam_invalid": (0.01, 0.03), "stall_s": (2.0, 3.5),
                "stall_d": (0.02, 0.04), "track_gate": (0.10, 0.14),
                "stall_total_s": (12.0, 18.0), "v_plan": (1.5, 2.1),
                "inspect_dwell": (0.6, 1.4)}
PERSON_V_MAX = 0.8            # m/s: no part of the person ever moves faster
PERSON_REACH_Y = 0.20         # m: no part of the person is ever at y below this
PERSON_Z_MAX = 0.15           # m: no part of the person is ever above this
CAM_MOUNT = [0.0, -0.075, -0.12]
CAM_TILT = math.radians(25.0)
CAM_W, CAM_H = 96, 72
CAM_F = 30.0
CAM_RANGE = 4.0
SEP_C = 0.04
SEP_TR = 0.10
SEP_A = 4.0
MOVING = 0.03                 # m/s
KNOCK_POS = 0.005               # m per axis
KNOCK_ROT = math.radians(0.5)   # rad per axis
MAX_OBJECT_HEIGHT = 0.25        # m: published height bound over the zone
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
def object_box(obj, z=None):
    """An oriented-box dict for a restock object {centre_xy, yaw, size_xyz_m}."""
    if z is None:
        z = obj["size_xyz_m"][2] / 2.0
    b = {"centre_xyz_m": [obj["centre_xy"][0], obj["centre_xy"][1], z],
         "size_xyz_m": obj["size_xyz_m"], "yaw_rad": obj["yaw"]}
    if obj.get("dark"):
        b["dark"] = True
    return b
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
Q_SEED = np.array([0.0, -1.6, -1.6, -1.5, 1.57, 0.0])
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
def decode_depth(text):
    return np.frombuffer(base64.b64decode(text), dtype="<u2").reshape(CAM_H, CAM_W).astype(float) / 1000.0

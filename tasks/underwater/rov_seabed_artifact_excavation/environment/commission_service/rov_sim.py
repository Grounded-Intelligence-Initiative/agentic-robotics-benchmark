"""ROV seabed artefact excavation: the simulated work site (MuJoCo rigid bodies + the water, silt and plume models).

A work-class ROV (one rigid body with thrusters, a frame clamp, a padded basket on its skid and two six-function
manipulators: a dredge arm with a suction nozzle and a grab arm with soft jaws) works a 2 m x 2 m excavation grid
frame that stands on the seabed. Generic ceramic finds (jars, bowls, sherds) lie partly or wholly buried in the silt
inside the frame.

Models (all in this file):
- vehicle: free body; hydrostatics (net buoyancy, righting couple), linear + quadratic drag relative to the water,
  a body-frame thrust command with a first-order lag and per-axis limits, thruster wash on the silt;
- current: uniform, time-varying (tidal turning and swelling, Gauss-Markov gusts), from the site's hidden values;
- silt: a height map on the frame's grid (2.5 cm cells), lowered by the dredge nozzle at a rate falling with the
  mouth's distance and height and with the silt's cohesion, relaxing to its angle of repose; it never goes below a
  find's upper surface (the silt shelters under a find) nor the hardpan;
- plume: suspended silt concentration on a 3-D grid moving with the water (no numerical diffusion from advection),
  turbulent diffusion, settling, deposition; sources: dredge spill, thruster wash, tools or skid in the silt, a find
  coming out;
- finds: free bodies held in the silt (a weld to the seabed) until the pull on them exceeds their breakout force;
  per find: side suction decaying with exposure, base suction decaying with time once fully exposed, a grip limit
  (lower across its flaw), a lift limit lowered by every pull (fatigue), an impact limit, a dredge stand-off;
- cameras: MuJoCo's renderer (OSMesa on the CPU) for the scene under the vehicle's lamps, then the water and the
  plume (attenuation and lamp backscatter from a coarse ray march through the concentration, depth buffer bounded),
  the flat port's radial distortion (OpenCV model) and sensor noise.
"""

import math

import mujoco
import numpy as np

CTRL_DT = 0.1                  # control period (s)
PHYS_DT = 0.004                # physics step (s)
NSUB = int(round(CTRL_DT / PHYS_DT))
RHO = 1025.0
GRAV = 9.81

# ---------------------------------------------------------------------------------------------------------------
# geometry (metres); vehicle frame: x forward, y port, z up; frame-local: origin at the frame's centre on the seabed
RAIL_HALF = 1.0                # rails at x = +-1, y = +-1 (frame coords), centreline height RAIL_Z
RAIL_Z = 0.35
RAIL_R = 0.03
LEG_R = 0.04
SILT_HALF = 1.5                # silt map covers [-1.5, 1.5]^2 frame coords
SILT_N = 121                   # cells per side (2.5 cm)
SILT_DX = 2 * SILT_HALF / (SILT_N - 1)
HARDPAN = -0.45
SEABED_Z = -0.03               # the seabed outside the silt map (the map tapers to it at its edges)
HF_BASE = -0.50                # hfield geom z; elevation range HF_RANGE above it
HF_RANGE = 0.60

HULL = ((-0.05, 0.0, 0.05), (0.75, 0.48, 0.30))
SKID = ((-0.05, 0.0, -0.35), (0.70, 0.45, 0.10))
SADDLE = ((0.85, 0.0, -0.38), (0.03, 0.10, 0.02))
CLAMP_PT = np.array([0.85, 0.0, -0.43])      # rail centreline when seated in the saddle (vehicle frame)
BASKET_IN = ((0.40, 1.00), (-1.02, -0.56), (-0.30, -0.12))   # inner box x, y, z (vehicle frame)
MOUNTS = {"d": np.array([0.72, 0.30, -0.05]), "g": np.array([0.72, -0.30, -0.05])}
CAM_MAIN_NOM = {"pos": (0.74, 0.0, 0.10), "pitch_deg": 45.0}
CAM_WRIST_NOM = {"pos": (0.03, 0.0, 0.075), "pitch_deg": 18.0}     # on the grab arm's last link
IMG_W, IMG_H = 320, 240
FOVY = {"main": 58.0, "wrist": 62.0}         # in-water vertical field of the nominal pinhole (deg)
CAMS = ("main", "wrist")
CAMERA_BITS = {"main": 1, "wrist": 2}
ALL_CAMS = 3

# arm kinematics: joint i at offset OFFS[i] (in the previous link frame, zero pose), axis AXES[i]
ARM_OFFS = [(0.0, 0.0, 0.0), (0.10, 0.0, 0.0), (0.60, 0.0, 0.0), (0.55, 0.0, 0.0), (0.10, 0.0, 0.0),
            (0.08, 0.0, 0.0)]
ARM_AXES = [(0, 0, 1), (0, 1, 0), (0, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0)]
ARM_LIMITS = [(-2.0, 2.0), (-2.2, 1.9), (-0.3, 2.9), (-2.6, 2.6), (-1.8, 1.8), (-3.1, 3.1)]
TOOL_OFF = {"d": 0.20, "g": 0.20}            # tool point along the last link's x
ARM_HOME = {"d": [1.3, -0.2, 2.6, 0.6, 0.0, 0.0], "g": [-1.3, -0.2, 2.6, 0.6, 0.0, 0.0]}
ARM_KP = [9000.0, 12000.0, 9000.0, 3000.0, 2000.0, 1500.0]
ARM_KV = [900.0, 1200.0, 900.0, 300.0, 200.0, 150.0]
ARM_MASS = [6.0, 5.0, 11.0, 9.0, 3.0, 2.5]
MAX_DPOS = 0.02                # Cartesian step clip (m per control step)
MAX_DROT = 0.10                # rad per control step
MAX_DQ = 0.10                  # joint step clip (rad per control step)
JAW_MAX = 0.32                 # jaw opening (m)
JAW_SPEED = 0.15               # m/s
GRIP_FMAX = 150.0              # squeeze at grip = 1 (N)

THRUST_MAX = np.array([700.0, 550.0, 550.0, 120.0, 120.0, 260.0])
THRUST_TAU = 0.3
VEH_MASS = 1300.0              # dry mass with the added mass merged (kg)
VEH_INERTIA = (230.0, 380.0, 400.0)
VEH_NET_UP = 15.0              # net buoyancy (N)
VEH_RIGHT = 1100.0             # righting stiffness (N m / rad)
VEH_DL = np.array([220.0, 320.0, 320.0, 160.0, 220.0, 160.0])
VEH_DQ = np.array([520.0, 760.0, 820.0, 200.0, 300.0, 220.0])
HARD_HIT = 0.25                # m/s: vehicle (hull, skid, saddle, basket) normal speed on the frame
ARM_HIT = 0.30                 # m/s: arm links and tools on the frame
TETHER_R = 18.0
BATTERY_HOTEL = 1.0 / 3600.0   # fraction per second
BATTERY_THRUST = 1.0 / 2400.0  # per second at full thrust on every axis (scaled by sum of |u|/u_max, /6)
BATTERY_PUMP = 1.0 / 3000.0

KINDS = ("jar", "bowl", "sherd")
FLAT = ("bowl", "sherd")


class RenderError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------------------
# small maths
def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def roty(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rotx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def axis_angle_mat(v):
    v = np.asarray(v, float)
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def mat_quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, float).ravel())
    return q


def quat_mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def rot_log(R):
    q = mat_quat(R)
    if q[0] < 0:
        q = -q
    s = float(np.linalg.norm(q[1:]))
    if s < 1e-12:
        return np.zeros(3)
    return 2.0 * math.atan2(s, q[0]) * q[1:] / s


def rpy_mat(r, p, y):
    return rotz(y) @ roty(p) @ rotx(r)


def mat_rpy(R):
    p = -math.asin(max(-1.0, min(1.0, R[2, 0])))
    r = math.atan2(R[2, 1], R[2, 2])
    y = math.atan2(R[1, 0], R[0, 0])
    return r, p, y


def rng_for(seed, tag):
    seed = int(seed)
    return np.random.default_rng([seed & 0xFFFFFFFF, seed >> 32, int(tag)])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ---------------------------------------------------------------------------------------------------------------
# the hidden site: everything that differs from site to site (drawn from a 64-bit seed; written in full to JSON)
SITE_RANGES = {
    "frame_off_m": 0.40, "frame_yaw_deg": 12.0, "start_dist_m": (3.6, 4.6), "start_alt_m": (1.6, 2.2),
    "water_depth_m": (38.0, 62.0),
    "cur_speed": (0.03, 0.22), "cur_swell": (0.0, 0.5), "cur_period_s": (300.0, 900.0), "cur_turn": 6e-4,
    "gust_sigma": (0.015, 0.06), "gust_tau_s": (4.0, 15.0),
    "cohesion": (0.6, 1.5), "settle": (0.004, 0.012), "spill": (0.06, 0.16), "repose": (1.0, 1.8),
    "kc": (0.20, 0.40), "water_c_scale": (0.8, 1.25), "lamp_gain": (0.8, 1.2),
    "cam_main_mm": 12.0, "cam_main_deg": 1.5, "cam_wrist_mm": 6.0, "cam_wrist_deg": 1.0,
    "focal_scale": (0.97, 1.03), "pp_px": 4.0, "k1": (0.08, 0.20), "k2": (0.0, 0.06),
    "heading_bias_deg": 4.0, "dvl_scale": (0.985, 1.015), "depth_off_m": 0.05,
    # finds
    "n_finds": (2, 3), "burial": (0.45, 1.08), "side_suction": (150.0, 500.0), "base_suction": (8.0, 45.0),
    "seep_s": (15.0, 60.0), "grip_limit": (35.0, 90.0), "flaw_factor": (0.25, 0.45), "lift_limit": (45.0, 160.0),
    "fatigue": (0.08, 0.25), "friction": (0.45, 0.80), "impact": (0.25, 0.45), "standoff": (0.025, 0.045),
    "density": (1350.0, 1800.0), "density_sherd": (1900.0, 2200.0),
}

FIND_DIMS = {   # radius, half-length of the body's straight part (m), mass (kg)
    "jar": {"r": (0.055, 0.075), "hl": (0.08, 0.13), "m": (2.5, 5.5), "tilt_deg": (70.0, 88.0)},
    "bowl": {"r": (0.09, 0.12), "hl": (0.030, 0.045), "m": (1.0, 2.5), "tilt_deg": (0.0, 15.0)},
    "sherd": {"r": (0.07, 0.10), "hl": (0.010, 0.016), "m": (0.4, 1.0), "tilt_deg": (0.0, 30.0)},
}


def find_geom(kind, r, hl):
    """(axis half-length used by the capsule/cylinder, total half-extent along the axis, grip band half-length)."""
    if kind in FLAT:
        return hl, hl, hl * 0.9
    return hl, hl + r + 0.05, hl * 0.6


def find_extent(f):
    """World z extent (bottom, top) of a find posed by f (pos, R)."""
    a = np.asarray(f["R"], float)[:, 2]
    if f["kind"] in FLAT:
        rr, hh = f["r"], f["hl"]
        dz = abs(a[2]) * hh + math.sqrt(max(0.0, 1 - a[2] ** 2)) * rr
    else:
        dz = abs(a[2]) * f["hl"] + f["r"]
    z = f["pos"][2]
    return z - dz, z + dz


def draw_site(seed):
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, int(seed) >> 32, 5])
    R = SITE_RANGES
    U = lambda lo_hi: float(rng.uniform(*lo_hi))
    S = lambda h: float(rng.uniform(-h, h))
    site = {"seed": int(seed)}
    fyaw = math.radians(S(R["frame_yaw_deg"]))
    site["frame"] = {"pos": [S(R["frame_off_m"]), S(R["frame_off_m"]), 0.0], "yaw": fyaw}
    ang = float(rng.uniform(0, 2 * math.pi))
    dist = U(R["start_dist_m"])
    sp = [math.cos(ang) * dist, math.sin(ang) * dist, U(R["start_alt_m"])]
    head = wrap(ang + math.pi + math.radians(S(35.0)))
    site["start"] = {"pos": sp, "yaw": head}
    site["tms"] = [sp[0] + 2.0 * math.cos(ang), sp[1] + 2.0 * math.sin(ang), sp[2] + 6.0]
    site["water_depth"] = U(R["water_depth_m"])
    site["current"] = {"speed": U(R["cur_speed"]), "dir": float(rng.uniform(0, 2 * math.pi)),
                       "swell": U(R["cur_swell"]), "period": U(R["cur_period_s"]),
                       "phase": float(rng.uniform(0, 2 * math.pi)), "turn": S(R["cur_turn"]),
                       "gust_sigma": U(R["gust_sigma"]), "gust_tau": U(R["gust_tau_s"])}
    site["silt"] = {"cohesion": U(R["cohesion"]), "settle": U(R["settle"]), "spill": U(R["spill"]),
                    "repose": U(R["repose"]), "kc": U(R["kc"]),
                    "undulation": [[S(0.015), float(rng.uniform(0.6, 1.6)), float(rng.uniform(0, 6.3))]
                                   for _ in range(4)]}
    site["optics"] = {"water_c": [0.55 * U(R["water_c_scale"]), 0.30 * U(R["water_c_scale"]),
                                  0.36 * U(R["water_c_scale"])],
                      "lamp_gain": U(R["lamp_gain"])}
    cams = {}
    for cam, mm, deg in (("main", R["cam_main_mm"], R["cam_main_deg"]), ("wrist", R["cam_wrist_mm"],
                                                                         R["cam_wrist_deg"])):
        cams[cam] = {"dpos": [S(mm / 1000.0) for _ in range(3)], "drot": [math.radians(S(deg)) for _ in range(3)],
                     "fscale": U(R["focal_scale"]), "pp": [S(R["pp_px"]), S(R["pp_px"])],
                     "k1": U(R["k1"]), "k2": U(R["k2"])}
    site["cams"] = cams
    site["nav"] = {"heading_bias": math.radians(S(R["heading_bias_deg"])), "dvl_scale": U(R["dvl_scale"]),
                   "depth_off": S(R["depth_off_m"])}
    # finds
    n = int(rng.integers(R["n_finds"][0], R["n_finds"][1] + 1))
    kinds = ["jar"] + [FLAT[int(rng.integers(0, 2))] for _ in range(n - 1)]
    rng.shuffle(kinds)
    finds, placed = [], []
    for i, kind in enumerate(kinds):
        D = FIND_DIMS[kind]
        r, hl, m = U(D["r"]), U(D["hl"]), U(D["m"])
        for _try in range(400):
            x, y = S(0.75), S(0.75)
            if max(abs(x), abs(y)) < 0.25:
                continue
            if all(math.hypot(x - px, y - py) > 0.30 + pr + max(r, hl + r) for px, py, pr in placed):
                break
        placed.append((x, y, max(r, hl + r)))
        tilt = math.radians(U(D["tilt_deg"]))
        yaw = float(rng.uniform(-math.pi, math.pi))
        # local z = the find's axis; tilt from vertical about the local x after the yaw
        Rf = rotz(yaw) @ rotx(tilt)
        burial = U(R["burial"])
        dens = U(R["density"]) if kind != "sherd" else U(R["density_sherd"])
        f = {"id": "F%d" % (i + 1), "kind": kind, "r": r, "hl": hl, "mass": m, "volume": m / dens,
             "xy": [x, y], "R_local": Rf.tolist(), "burial": burial,
             "side_suction": U(R["side_suction"]), "base_suction": U(R["base_suction"]), "seep": U(R["seep_s"]),
             "grip_limit": U(R["grip_limit"]), "flaw_factor": U(R["flaw_factor"]),
             "flaw_angle": float(rng.uniform(-math.pi, math.pi)), "lift_limit": U(R["lift_limit"]),
             "fatigue": U(R["fatigue"]), "friction": U(R["friction"]), "impact": U(R["impact"]),
             "standoff": U(R["standoff"]), "survey_err": [float(np.clip(rng.normal(0, 0.05), -0.1, 0.1)),
                                                          float(np.clip(rng.normal(0, 0.05), -0.1, 0.1))],
             "size_err": float(rng.uniform(0.9, 1.1))}
        # feasibility: the submerged weight must be carried at 75 % of the grip limit with a 2.5x margin
        ws = m * GRAV * (1 - RHO / dens)
        need = 2.5 * ws / (2 * f["friction"] * 0.75)
        if need > f["grip_limit"]:
            f["grip_limit"] = need
        if f["lift_limit"] < 3.5 * ws:
            f["lift_limit"] = 3.5 * ws
        finds.append(f)
    site["finds"] = finds
    return site


def draw_episode(seed, site):
    """Per-episode values (sensor noise and gust streams come from the seed itself)."""
    return {"seed": int(seed)}


# ---------------------------------------------------------------------------------------------------------------
# current
class Current:
    def __init__(self, c, rng):
        self.c = c
        self.rng = rng
        self.g = np.zeros(2)
        self.t = 0.0
        self.v = self.velocity_at(0.0)

    def velocity_at(self, t):
        c = self.c
        sp = c["speed"] * (1.0 + c["swell"] * math.sin(2 * math.pi * t / c["period"] + c["phase"]))
        d = c["dir"] + c["turn"] * t
        return np.array([sp * math.cos(d) + self.g[0], sp * math.sin(d) + self.g[1], 0.0])

    def advance(self, dt):
        c = self.c
        a = math.exp(-dt / c["gust_tau"])
        self.g = a * self.g + math.sqrt(1 - a * a) * c["gust_sigma"] * self.rng.normal(size=2)
        self.t += dt
        self.v = self.velocity_at(self.t)
        return self.v


# ---------------------------------------------------------------------------------------------------------------
# model build
def _box(body, name, pos, half, rgba, ct, ca, mass=None, group=0):
    kw = dict(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=list(half), pos=list(pos), rgba=list(rgba),
              contype=ct, conaffinity=ca, group=group)
    if mass is not None:
        kw["mass"] = mass
    return body.add_geom(**kw)


def _cyl_from_to(body, name, a, b, r, rgba, ct, ca, kind=mujoco.mjtGeom.mjGEOM_CYLINDER, mass=None):
    kw = dict(name=name, type=kind, size=[r, 0, 0], fromto=list(a) + list(b), rgba=list(rgba), contype=ct,
              conaffinity=ca)
    if mass is not None:
        kw["mass"] = mass
    return body.add_geom(**kw)


def checker_plate(body, name, center, R, nx, ny, sq):
    """A checker plate of nx x ny squares of side sq, centred at `center` with orientation R (plate normal = R's z),
    visual squares and a white border plate behind them (no contact)."""
    R = np.asarray(R, float)
    q = mat_quat(R)
    for i in range(nx):
        for j in range(ny):
            dark = (i + j) % 2 == 0
            c = (0.05, 0.05, 0.05, 1) if dark else (0.93, 0.93, 0.90, 1)
            off = R @ np.array([(i - (nx - 1) / 2.0) * sq, (j - (ny - 1) / 2.0) * sq, 0.0055])
            body.add_geom(name="%s_%d_%d" % (name, i, j), type=mujoco.mjtGeom.mjGEOM_BOX,
                          size=[sq / 2, sq / 2, 0.001], pos=list(np.asarray(center) + off), quat=list(q),
                          rgba=list(c), contype=0, conaffinity=0, group=1)
    body.add_geom(name=name + "_base", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[nx * sq / 2 + 0.02, ny * sq / 2 + 0.02, 0.004], pos=list(center), quat=list(q),
                  rgba=[0.93, 0.93, 0.90, 1], contype=0, conaffinity=0, group=1)


BOARDS = [  # (name, corner sign x, sign y, squares nx, ny), square 0.04 m
    ("B1", 1, 1, 6, 4), ("B2", -1, 1, 7, 4), ("B3", -1, -1, 6, 5), ("B4", 1, -1, 8, 4)]
BOARD_SQ = 0.04
BOARD_OUT = 0.30               # board centre: (sx, sy) * (RAIL_HALF + BOARD_OUT) / ... at height BOARD_Z
BOARD_Z = 0.22
BOARD_TILT = math.radians(35.0)   # plate normal tilted up from horizontal-outward by this


def board_pose(sx, sy):
    """Centre and orientation (frame coords) of the board at corner (sx, sy): plate x along the board's long side
    (horizontal), plate normal pointing outward (diagonal) and up."""
    c = np.array([sx * (RAIL_HALF + BOARD_OUT), sy * (RAIL_HALF + BOARD_OUT), BOARD_Z])
    out = np.array([sx, sy, 0.0]) / math.sqrt(2)
    n = math.cos(BOARD_TILT) * out + math.sin(BOARD_TILT) * np.array([0, 0, 1.0])
    xh = np.cross(np.array([0, 0, 1.0]), out)
    xh /= np.linalg.norm(xh)
    y = np.cross(n, xh)
    return c, np.stack([xh, y, n], axis=1)


TOOL_PLATE = {"pos": (0.02, 0.0, 0.055), "nx": 4, "ny": 3, "sq": 0.02}   # on the grab arm's link 5, facing up


def _arm(spec, veh, side, site):
    m = MOUNTS[side]
    col = (0.80, 0.80, 0.78, 1) if side == "g" else (0.75, 0.55, 0.20, 1)
    parent = veh
    bodies = []
    for i in range(6):
        b = parent.add_body(name="%s_l%d" % (side, i + 1), pos=list(m) if i == 0 else list(ARM_OFFS[i]))
        b.gravcomp = 1.0
        j = b.add_joint(name="%s_j%d" % (side, i + 1), type=mujoco.mjtJoint.mjJNT_HINGE, axis=list(ARM_AXES[i]),
                        range=list(ARM_LIMITS[i]), limited=1, armature=0.5 if i < 3 else 0.08, damping=5.0)
        nxt = ARM_OFFS[i + 1] if i < 5 else (TOOL_OFF[side], 0, 0)
        L = float(np.linalg.norm(nxt))
        if i in (2, 3):
            _cyl_from_to(b, "%s_link%d" % (side, i + 1), (0, 0, 0), nxt, 0.045 if i == 2 else 0.04, col, 4, 8,
                         kind=mujoco.mjtGeom.mjGEOM_CAPSULE, mass=ARM_MASS[i])
        elif i == 5:
            pass
        else:
            b.add_geom(name="%s_link%d" % (side, i + 1), type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.055, 0, 0],
                       rgba=list(col), contype=4 if i > 0 else 0, conaffinity=8 if i > 0 else 0, mass=ARM_MASS[i])
            if L > 0:
                _cyl_from_to(b, "%s_linkc%d" % (side, i + 1), (0, 0, 0), nxt, 0.04, col, 0, 0, mass=0.1)
        bodies.append(b)
        parent = b
    last = bodies[-1]
    if side == "d":
        _cyl_from_to(last, "d_nozzle", (0.0, 0, 0), (TOOL_OFF["d"] - 0.01, 0, 0), 0.04, (0.15, 0.15, 0.15, 1), 4,
                     8, mass=ARM_MASS[5])
        _cyl_from_to(last, "d_mouth", (TOOL_OFF["d"] - 0.01, 0, 0), (TOOL_OFF["d"], 0, 0), 0.045,
                     (0.9, 0.35, 0.05, 1), 4, 8, mass=0.05)
        _cyl_from_to(last, "d_hose", (0.02, 0, 0.04), (-0.25, 0, 0.12), 0.025, (0.1, 0.1, 0.1, 1), 0, 0, mass=0.05)
        last.add_site(name="d_tool", pos=[TOOL_OFF["d"], 0, 0])
        last.add_site(name="d_ft", pos=[0, 0, 0])
    else:
        _box(last, "g_palm", (0.03, 0, 0), (0.03, 0.06, 0.035), (0.25, 0.25, 0.27, 1), 0, 0, mass=ARM_MASS[5])
        for k, sgn in (("a", 1), ("b", -1)):
            fb = last.add_body(name="g_finger_" + k, pos=[0.06, 0, 0])
            fb.gravcomp = 1.0
            fb.add_joint(name="g_fj_" + k, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, sgn, 0],
                         range=[0.0, JAW_MAX / 2], limited=1, armature=0.5, damping=50.0)
            _box(fb, "g_pad_" + k, (0.09, sgn * 0.012, 0), (0.09, 0.012, 0.03), (0.10, 0.35, 0.55, 1), 0, 0,
                 mass=0.3)
        last.add_site(name="g_tool", pos=[TOOL_OFF["g"], 0, 0])
        last.add_site(name="g_ft", pos=[0, 0, 0])
        cw = site["cams"]["wrist"]
        p = np.array(CAM_WRIST_NOM["pos"]) + np.array(cw["dpos"])
        Rn = _cam_R_forward(CAM_WRIST_NOM["pitch_deg"])
        Rc = Rn @ axis_angle_mat(cw["drot"])
        last.add_camera(name="wrist", pos=list(p), quat=list(mat_quat(Rc)), fovy=_render_fovy("wrist", site))
        last.add_light(name="lamp_w", pos=[0.03, 0, 0.05], dir=[1, 0, -0.25], type=mujoco.mjtLightType.mjLIGHT_SPOT, castshadow=0,
                       cutoff=55, exponent=3, diffuse=[0.6, 0.6, 0.55], specular=[0.1, 0.1, 0.1],
                       attenuation=[1.0, 0.0, 0.6])
        _box(last, "g_cam_housing", (0.0, 0, 0.075), (0.03, 0.025, 0.02), (0.2, 0.2, 0.2, 1), 0, 0, mass=0.05)
        l5 = bodies[4]
        checker_plate(l5, "toolplate", TOOL_PLATE["pos"], np.eye(3), TOOL_PLATE["nx"], TOOL_PLATE["ny"],
                      TOOL_PLATE["sq"])
    return bodies


def _cam_R_forward(pitch_deg):
    """Camera orientation (MuJoCo: looks along its -z, image up = +y) looking along the parent's +x, pitched down."""
    # base: camera -z = +x (forward), camera y = +z (up), camera x = -y (right)
    Rb = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    return roty(math.radians(pitch_deg)) @ Rb


def _render_fovy(cam, site):
    """The pinhole MuJoCo renders: the camera's in-water focal (nominal x the site's focal scale)."""
    f = nominal_focal(cam) * site["cams"][cam]["fscale"]
    return math.degrees(2 * math.atan(0.5 * IMG_H / f))


def nominal_focal(cam):
    return 0.5 * IMG_H / math.tan(math.radians(FOVY[cam]) / 2)


def nominal_K(cam):
    """OpenCV convention: pixel (u, v) = column and row index, a pixel's centre at integer coordinates."""
    f = nominal_focal(cam)
    return np.array([[f, 0.0, IMG_W / 2.0 - 0.5], [0.0, f, IMG_H / 2.0 - 0.5], [0.0, 0.0, 1.0]])


def find_world_pose(site, f):
    fr = site["frame"]
    Rfr = rotz(fr["yaw"])
    xy = np.array([f["xy"][0], f["xy"][1], 0.0])
    Rl = np.asarray(f["R_local"], float)
    Rw = Rfr @ Rl
    tmp = {"kind": f["kind"], "r": f["r"], "hl": f["hl"], "R": Rw, "pos": np.zeros(3)}
    lo, hi = find_extent(tmp)
    h = hi - lo
    # burial b: the silt surface (z ~ 0) cuts the find at fraction b of its height from the bottom
    zc = -(lo - 0.0) - f["burial"] * h
    pos = np.asarray(fr["pos"], float) + Rfr @ xy + np.array([0, 0, zc])
    return pos, Rw


def build_model(site):
    spec = mujoco.MjSpec()
    spec.modelname = "rov_excavation"
    spec.compiler.degree = False
    spec.option.timestep = PHYS_DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.gravity = [0, 0, -GRAV]
    spec.option.noslip_iterations = 2
    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 480
    spec.visual.headlight.ambient = [0.0, 0.0, 0.0]
    spec.visual.headlight.diffuse = [0.0, 0.0, 0.0]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    spec.visual.headlight.active = 0
    spec.visual.map.znear = 0.0002          # x extent (8-9.4 m): 1.6-1.9 mm, so a close camera cannot see inside a part
    spec.visual.map.zfar = 60.0
    spec.visual.quality.shadowsize = 0
    wb = spec.worldbody
    # ambient daylight from the surface (dim, blue-green)
    wb.add_light(name="sky", pos=[0, 0, 20], dir=[0.1, 0.05, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=0,
                 diffuse=[0.020, 0.045, 0.050], ambient=[0.012, 0.025, 0.028], specular=[0, 0, 0])
    wb.add_geom(name="seabed", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[40, 40, 0.1], pos=[0, 0, SEABED_Z],
                rgba=[0.42, 0.38, 0.30, 1], contype=0, conaffinity=0)
    # the grid frame
    fr = site["frame"]
    frame = wb.add_body(name="frame", pos=list(fr["pos"]), quat=list(mat_quat(rotz(fr["yaw"]))))
    rail_c = (0.55, 0.57, 0.60, 1)
    H = RAIL_HALF
    for k, (a, b) in enumerate((((-H, -H), (H, -H)), ((H, -H), (H, H)), ((H, H), (-H, H)), ((-H, H), (-H, -H)))):
        _cyl_from_to(frame, "rail%d" % k, (a[0], a[1], RAIL_Z), (b[0], b[1], RAIL_Z), RAIL_R, rail_c, 1, 2 | 4 | 8)
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        _cyl_from_to(frame, "leg%d" % k, (sx * H, sy * H, -0.30), (sx * H, sy * H, RAIL_Z + 0.05), LEG_R, rail_c, 1,
                     2 | 4 | 8)
    for name, sx, sy, nx, ny in BOARDS:
        c, Rb = board_pose(sx, sy)
        checker_plate(frame, name, c, Rb, nx, ny, BOARD_SQ)
        corner = np.array([sx * H, sy * H, RAIL_Z])
        _cyl_from_to(frame, name + "_post", corner + [0, 0, 0.03], c - Rb[:, 2] * 0.01, 0.015, rail_c, 1, 2 | 4)
        # a colour tag beside each board: tells the boards apart at a glance
    # rail tape marks every 0.25 m (small dark bands)
    for k in range(4):
        for s in np.arange(-0.75, 0.76, 0.25):
            if k == 0:
                p = (s, -H, RAIL_Z)
            elif k == 1:
                p = (H, s, RAIL_Z)
            elif k == 2:
                p = (-s, H, RAIL_Z)
            else:
                p = (-H, -s, RAIL_Z)
            frame.add_geom(name="mark%d_%d" % (k, int(round((s + 1) * 4))), type=mujoco.mjtGeom.mjGEOM_SPHERE,
                           size=[RAIL_R + 0.003, 0, 0], pos=list(p), rgba=[0.9, 0.45, 0.05, 1], contype=0,
                           conaffinity=0, group=1)
    # silt height field (frame coords)
    hf = spec.add_hfield(name="silt", nrow=SILT_N, ncol=SILT_N, size=[SILT_HALF, SILT_HALF, HF_RANGE, 0.05])
    hf.userdata = [float(-HF_BASE / HF_RANGE)] * (SILT_N * SILT_N)
    frame.add_geom(name="silt", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="silt", pos=[0, 0, HF_BASE],
                   rgba=[0.50, 0.44, 0.34, 1], contype=0, conaffinity=0)
    # the vehicle
    st = site["start"]
    veh = wb.add_body(name="veh", pos=list(st["pos"]), quat=list(mat_quat(rotz(st["yaw"]))))
    veh.add_freejoint(name="veh_free")
    veh.gravcomp = 1.0
    veh.mass = VEH_MASS
    veh.inertia = list(VEH_INERTIA)
    veh.ipos = [0.0, 0.0, 0.0]
    veh.explicitinertial = True
    hull_c, skid_c = (0.95, 0.72, 0.08, 1), (0.22, 0.22, 0.24, 1)
    _box(veh, "hull", HULL[0], HULL[1], hull_c, 2, 8, mass=1.0)
    _box(veh, "skid", SKID[0], SKID[1], skid_c, 2, 8, mass=1.0)
    _box(veh, "clamp_bracket", (0.78, 0.0, -0.33), (0.08, 0.06, 0.03), skid_c, 2, 8, mass=1.0)
    _box(veh, "saddle", SADDLE[0], SADDLE[1], (0.3, 0.3, 0.32, 1), 2, 8, mass=1.0)
    for k, sgn in (("a", 1), ("b", -1)):
        jb = veh.add_body(name="clampjaw_" + k, pos=[0.85 + sgn * 0.045, 0, -0.40])
        jb.gravcomp = 1.0
        jb.add_joint(name="clampj_" + k, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, sgn * 1.0, 0], range=[0, 0.6],
                     limited=1, armature=0.2, damping=20.0)
        _box(jb, "clampjaw_" + k, (0.0, 0, -0.035), (0.006, 0.09, 0.035), (0.3, 0.3, 0.32, 1), 0, 0, mass=0.5)
    (x0, x1), (y0, y1), (z0, z1) = BASKET_IN
    bc = (0.15, 0.40, 0.20, 1)
    xc, yc = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = (x1 - x0) / 2, (y1 - y0) / 2
    _box(veh, "basket_floor", (xc, yc, z0 - 0.012), (hx + 0.02, hy + 0.02, 0.012), (0.55, 0.15, 0.10, 1), 2, 8,
         mass=1.0)
    for nm, pos, half in (("bw_xm", (x0 - 0.01, yc, (z0 + z1) / 2), (0.01, hy + 0.02, (z1 - z0) / 2)),
                          ("bw_xp", (x1 + 0.01, yc, (z0 + z1) / 2), (0.01, hy + 0.02, (z1 - z0) / 2)),
                          ("bw_ym", (xc, y0 - 0.01, (z0 + z1) / 2), (hx + 0.02, 0.01, (z1 - z0) / 2)),
                          ("bw_yp", (xc, y1 + 0.01, (z0 + z1) / 2), (hx + 0.02, 0.01, (z1 - z0) / 2))):
        _box(veh, "basket_" + nm, pos, half, bc, 2, 8, mass=0.5)
    _box(veh, "basket_strut", (xc, -0.52, -0.22), (0.05, 0.05, 0.03), skid_c, 0, 0, mass=0.5)
    for k, (x, y) in enumerate(((0.55, 0.42), (0.55, -0.42), (-0.70, 0.42), (-0.70, -0.42))):
        _cyl_from_to(veh, "thruster%d" % k, (x, y, 0.28), (x, y, 0.38), 0.09, (0.12, 0.12, 0.12, 1), 0, 0, mass=0.5)
    gain = site["optics"]["lamp_gain"]
    for k, y in (("p", 0.40), ("s", -0.40)):
        veh.add_light(name="lamp_" + k, pos=[0.70, y, 0.25], dir=[1.0, -0.25 * y, -0.95], type=mujoco.mjtLightType.mjLIGHT_SPOT,
                      castshadow=0, cutoff=55, exponent=2, diffuse=[0.9 * gain, 0.88 * gain, 0.80 * gain],
                      specular=[0.1, 0.1, 0.1], attenuation=[1.0, 0.0, 0.35])
        _box(veh, "lamp_housing_" + k, (0.70, y, 0.25), (0.04, 0.04, 0.03), (0.85, 0.85, 0.85, 1), 0, 0, mass=0.2)
    cm = site["cams"]["main"]
    p = np.array(CAM_MAIN_NOM["pos"]) + np.array(cm["dpos"])
    Rc = _cam_R_forward(CAM_MAIN_NOM["pitch_deg"]) @ axis_angle_mat(cm["drot"])
    veh.add_camera(name="main", pos=list(p), quat=list(mat_quat(Rc)), fovy=_render_fovy("main", site))
    _box(veh, "main_housing", (0.72, 0, 0.10), (0.03, 0.04, 0.04), (0.2, 0.2, 0.2, 1), 0, 0, mass=0.2)
    for side in ("d", "g"):
        _arm(spec, veh, side, site)
    # actuators
    for side in ("d", "g"):
        for i in range(6):
            lo, hi = ARM_LIMITS[i]
            spec.add_actuator(name="%s_a%d" % (side, i + 1), target="%s_j%d" % (side, i + 1),
                              trntype=mujoco.mjtTrn.mjTRN_JOINT, gaintype=mujoco.mjtGain.mjGAIN_FIXED,
                              biastype=mujoco.mjtBias.mjBIAS_AFFINE, gainprm=[ARM_KP[i]] + [0] * 9,
                              biasprm=[0, -ARM_KP[i], -ARM_KV[i]] + [0] * 7, ctrlrange=[lo, hi], ctrllimited=1)
    for k in ("a", "b"):
        spec.add_actuator(name="g_fa_" + k, target="g_fj_" + k, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                          gaintype=mujoco.mjtGain.mjGAIN_FIXED, biastype=mujoco.mjtBias.mjBIAS_AFFINE,
                          gainprm=[3000] + [0] * 9, biasprm=[0, -3000, -150] + [0] * 7, ctrlrange=[0, JAW_MAX / 2],
                          ctrllimited=1)
        spec.add_actuator(name="clampa_" + k, target="clampj_" + k, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                          gaintype=mujoco.mjtGain.mjGAIN_FIXED, biastype=mujoco.mjtBias.mjBIAS_AFFINE,
                          gainprm=[400] + [0] * 9, biasprm=[0, -400, -40] + [0] * 7, ctrlrange=[0, 0.6],
                          ctrllimited=1)
    for side in ("d", "g"):
        spec.add_sensor(name=side + "_force", type=mujoco.mjtSensor.mjSENS_FORCE, objtype=mujoco.mjtObj.mjOBJ_SITE,
                        objname=side + "_ft")
        spec.add_sensor(name=side + "_torque", type=mujoco.mjtSensor.mjSENS_TORQUE,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname=side + "_ft")
    # finds
    for k, f in enumerate(site["finds"]):
        pos, Rw = find_world_pose(site, f)
        b = wb.add_body(name="find%d" % k, pos=list(pos), quat=list(mat_quat(Rw)))
        b.add_freejoint(name="find%d_free" % k)
        _find_geoms(b, k, f)
        b.mass = f["mass"]
        r, hl = f["r"], f["hl"]
        if f["kind"] in FLAT:
            Ixx = f["mass"] * (3 * r * r + 4 * hl * hl) / 12
            Izz = 0.5 * f["mass"] * r * r * 0.8
        else:
            L = 2 * (hl + r)
            Ixx = f["mass"] * (3 * r * r + L * L) / 12
            Izz = 0.5 * f["mass"] * r * r
        b.inertia = [Ixx, Ixx, Izz]
        b.ipos = [0, 0, 0]
        b.explicitinertial = True
        e = spec.add_equality(name="hold%d" % k, type=mujoco.mjtEq.mjEQ_WELD, name1="find%d" % k,
                              objtype=mujoco.mjtObj.mjOBJ_BODY)
        e.solref = [0.01, 1.0]
        e.active = True
        e = spec.add_equality(name="grip%d" % k, type=mujoco.mjtEq.mjEQ_WELD, name1="find%d" % k, name2="g_l6",
                              objtype=mujoco.mjtObj.mjOBJ_BODY)
        e.solref = [GRIP_TC, 1.0]
        e.active = False
    e = spec.add_equality(name="clamp", type=mujoco.mjtEq.mjEQ_WELD, name1="veh", objtype=mujoco.mjtObj.mjOBJ_BODY)
    e.solref = [0.02, 1.0]
    e.active = False
    m = spec.compile()
    return m


def _find_geoms(b, k, f):
    r, hl = f["r"], f["hl"]
    rng = np.random.default_rng([abs(int(f["flaw_angle"] * 1e6)) % (2 ** 32), k, 9])
    base = np.array([0.62, 0.36, 0.22]) * rng.uniform(0.85, 1.15, 3)
    col = list(np.clip(base, 0, 1)) + [1.0]
    name = "find%d" % k
    if f["kind"] in FLAT:
        b.add_geom(name=name + "_body", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, hl, 0], rgba=col, contype=8,
                   conaffinity=8, mass=f["mass"], friction=[0.8, 0.02, 0.002])
        if f["kind"] == "bowl":
            b.add_geom(name=name + "_inside", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r * 0.85, 0.002, 0],
                       pos=[0, 0, hl + 0.001], rgba=[0.28, 0.17, 0.11, 1], contype=0, conaffinity=0, mass=0.001)
        else:
            a = f["flaw_angle"]
            b.add_geom(name=name + "_flawtop", type=mujoco.mjtGeom.mjGEOM_BOX, size=[r * 0.48, 0.0022, 0.0012],
                       pos=[r * 0.5 * math.cos(a), r * 0.5 * math.sin(a), hl + 0.0006],
                       quat=list(mat_quat(rotz(a))), rgba=[0.10, 0.07, 0.05, 1], contype=0, conaffinity=0,
                       mass=0.001)
        z0, z1 = -hl * 0.8, hl * 0.8
        fr = r + 0.0015
    else:
        neck_r, neck_l = 0.032, 0.05
        b.add_geom(name=name + "_body", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[r, hl, 0], rgba=col, contype=8,
                   conaffinity=8, mass=f["mass"], friction=[0.8, 0.02, 0.002])
        b.add_geom(name=name + "_neck", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[neck_r, neck_l / 2, 0],
                   pos=[0, 0, hl + r * 0.85 + neck_l / 2], rgba=col, contype=8, conaffinity=8, mass=0.001)
        b.add_geom(name=name + "_lip", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[neck_r * 1.3, 0.006, 0],
                   pos=[0, 0, hl + r * 0.85 + neck_l], rgba=col, contype=0, conaffinity=0, mass=0.001)
        if f["kind"] == "jar":
            b.add_geom(name=name + "_foot", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[r * 0.35, 0, 0],
                       pos=[0, 0, -hl - r * 0.85], rgba=col, contype=0, conaffinity=0, mass=0.001)
        z0, z1 = -hl * 0.9, hl * 0.9
        fr = r + 0.0015
    a = f["flaw_angle"]
    c, s = math.cos(a), math.sin(a)
    b.add_geom(name=name + "_flaw", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0025, 0.0016, (z1 - z0) / 2],
               pos=[fr * c, fr * s, (z0 + z1) / 2], quat=list(mat_quat(rotz(a))), rgba=[0.10, 0.07, 0.05, 1],
               contype=0, conaffinity=0, mass=0.001)


# ---------------------------------------------------------------------------------------------------------------
# silt and plume
PL_N = (48, 48, 14)
PL_DX = 0.15
PL_DZ = 0.15
PL_KH = 0.010                  # horizontal turbulent diffusivity (m^2/s)
PL_KV = 0.003
SILT_DRY = 5.0e5               # g of dry silt per m^3 of bed
DREDGE_R0 = 0.080              # m/s of bed lowered under the mouth at full pump, cohesion 1, mouth on the bed
DREDGE_SIG = 0.07              # m
DREDGE_HMAX = 0.20             # m: no suction on the bed from higher than this
SPILL_SCALE = 0.06             # spill fraction of the removed dry mass = site spill x this


class Silt:
    def __init__(self, site, frame_pos, frame_R):
        self.site = site
        c = np.arange(SILT_N) * SILT_DX - SILT_HALF
        self.X, self.Y = np.meshgrid(c, c)              # [iy, ix]
        z = np.zeros_like(self.X)
        for a, wl, ph in site["silt"]["undulation"]:
            z += a * np.sin(2 * math.pi * (self.X * math.cos(ph) + self.Y * math.sin(ph)) / wl + ph)
        edge = np.clip((SILT_HALF - np.maximum(np.abs(self.X), np.abs(self.Y))) / 0.25, 0, 1)
        self.S = z * edge + SEABED_Z * (1 - edge)
        self.S0 = self.S.copy()
        self.floor = np.full_like(self.S, HARDPAN)
        self.edge_fixed = edge < 1e-9
        self.fp, self.fR = np.asarray(frame_pos, float), np.asarray(frame_R, float)
        self.dirty = True
        coh = site["silt"]["cohesion"]
        self.coh = coh
        self.slope = site["silt"]["repose"] * SILT_DX

    def to_frame(self, pw):
        return self.fR.T @ (np.asarray(pw, float) - self.fp)

    def index(self, xf, yf):
        return (yf + SILT_HALF) / SILT_DX, (xf + SILT_HALF) / SILT_DX

    def height_f(self, xf, yf):
        """Silt surface z (frame = world z) at frame coords, bilinear; 0 outside the map."""
        iy, ix = self.index(xf, yf)
        if not (0 <= ix < SILT_N - 1 and 0 <= iy < SILT_N - 1):
            return SEABED_Z
        i0, j0 = int(iy), int(ix)
        a, b = iy - i0, ix - j0
        S = self.S
        return float((1 - a) * ((1 - b) * S[i0, j0] + b * S[i0, j0 + 1]) + a * ((1 - b) * S[i0 + 1, j0]
                                                                              + b * S[i0 + 1, j0 + 1]))

    def height_w(self, pw):
        pf = self.to_frame(pw)
        return self.height_f(pf[0], pf[1]) + self.fp[2]

    def dredge(self, mouth_w, axis_w, pump, dt):
        """Lower the bed under the nozzle's mouth. Returns the removed bed volume (m^3)."""
        if pump <= 0:
            return 0.0, 0.0
        pf = self.to_frame(mouth_w)
        iy, ix = self.index(pf[0], pf[1])
        r = int(math.ceil(3 * DREDGE_SIG / SILT_DX))
        i0, i1 = max(0, int(iy) - r), min(SILT_N, int(iy) + r + 2)
        j0, j1 = max(0, int(ix) - r), min(SILT_N, int(ix) + r + 2)
        if i0 >= i1 or j0 >= j1:
            return 0.0, 0.0
        Xs, Ys = self.X[i0:i1, j0:j1], self.Y[i0:i1, j0:j1]
        S = self.S[i0:i1, j0:j1]
        d2 = (Xs - pf[0]) ** 2 + (Ys - pf[1]) ** 2
        h = pf[2] - S
        down = max(0.0, -float(np.asarray(axis_w) @ self.fR[:, 2]))       # nozzle pointing down
        eff = np.clip(1.0 - h / DREDGE_HMAX, 0.0, 1.0) * (0.25 + 0.75 * down)
        rate = pump * DREDGE_R0 / self.coh * np.exp(-d2 / DREDGE_SIG ** 2) * eff
        newS = np.maximum(S - rate * dt, self.floor[i0:i1, j0:j1])
        newS = np.where(self.edge_fixed[i0:i1, j0:j1], S, newS)
        removed = float(np.sum(S - newS)) * SILT_DX * SILT_DX
        self.S[i0:i1, j0:j1] = newS
        stir = float(np.mean(np.clip(h, 0, 0.5)))
        if removed > 0:
            self.dirty = True
        return removed, stir

    def relax(self):
        """One pass towards the angle of repose (mass conserving, respecting floors)."""
        S = self.S
        moved = False
        for axis in (0, 1):
            d = np.diff(S, axis=axis)
            ex = np.abs(d) - self.slope
            mask = ex > 0
            if not mask.any():
                continue
            moved = True
            flow = 0.2 * np.sign(d) * np.where(mask, ex, 0.0)       # from high to low
            if axis == 0:
                give = np.zeros_like(S)
                give[1:, :] += flow          # d>0: S[i+1] higher -> gives to S[i]
                give[:-1, :] -= flow
            else:
                give = np.zeros_like(S)
                give[:, 1:] += flow
                give[:, :-1] -= flow
            # give > 0 means the cell loses; never below the floor
            lose = np.minimum(np.maximum(give, 0.0), np.maximum(S - self.floor, 0.0))
            gain_tot = np.maximum(-give, 0.0)
            tot_lose, tot_gain = lose.sum(), gain_tot.sum()
            if tot_gain > 0:
                S -= lose
                S += gain_tot * (tot_lose / tot_gain)
        np.copyto(S, np.where(self.edge_fixed, self.S0, S))
        if moved:
            self.dirty = True

    def hfield(self):
        return np.clip((self.S - HF_BASE) / HF_RANGE, 0.0, 1.0).astype(np.float32).ravel()


class Plume:
    """Suspended silt (g/m^3) on a world-aligned grid that moves with the water."""

    def __init__(self, site, center):
        self.C = np.zeros(PL_N)
        self.origin = np.array([center[0] - PL_N[0] * PL_DX / 2, center[1] - PL_N[1] * PL_DX / 2, 0.0])
        self.off = np.zeros(2)
        self.ws = site["silt"]["settle"]

    def advance(self, u, dt):
        C = self.C
        self.off += np.asarray(u[:2]) * dt
        for ax in (0, 1):
            while self.off[ax] >= PL_DX:
                C = np.roll(C, 1, axis=ax)
                if ax == 0:
                    C[0, :, :] = 0
                else:
                    C[:, 0, :] = 0
                self.off[ax] -= PL_DX
            while self.off[ax] <= -PL_DX:
                C = np.roll(C, -1, axis=ax)
                if ax == 0:
                    C[-1, :, :] = 0
                else:
                    C[:, -1, :] = 0
                self.off[ax] += PL_DX
        f = self.ws * dt / PL_DZ
        Cn = (1 - f) * C
        Cn[:, :, :-1] += f * C[:, :, 1:]
        kh = PL_KH * dt / PL_DX ** 2
        kv = PL_KV * dt / PL_DZ ** 2
        lap = -4 * Cn
        lap[1:, :, :] += Cn[:-1, :, :]
        lap[:-1, :, :] += Cn[1:, :, :]
        lap[:, 1:, :] += Cn[:, :-1, :]
        lap[:, :-1, :] += Cn[:, 1:, :]
        lv = np.zeros_like(Cn)
        lv[:, :, 1:] += Cn[:, :, :-1] - Cn[:, :, 1:]
        lv[:, :, :-1] += Cn[:, :, 1:] - Cn[:, :, :-1]
        self.C = np.maximum(Cn + kh * lap + kv * lv, 0.0)

    def grid_coords(self, pw):
        p = np.asarray(pw, float)
        g = np.empty(p.shape)
        g[..., 0] = (p[..., 0] - self.origin[0] - self.off[0]) / PL_DX - 0.5
        g[..., 1] = (p[..., 1] - self.origin[1] - self.off[1]) / PL_DX - 0.5
        g[..., 2] = (p[..., 2] - self.origin[2]) / PL_DZ - 0.5
        return g

    def emit(self, pw, grams, height, spread=0.0):
        """Put `grams` into the water at world point pw, spread uniformly over `height` m above it (and a
        horizontal radius `spread`)."""
        if grams <= 0:
            return
        g = self.grid_coords(np.asarray(pw, float))
        nz = max(1, int(round(height / PL_DZ)))
        k0 = int(math.floor(max(g[2], -0.5) + 0.5))
        ks = [min(PL_N[2] - 1, max(0, k0 + k)) for k in range(nz)]
        rs = max(0, int(round(spread / PL_DX)))
        cells = []
        for di in range(-rs, rs + 1):
            for dj in range(-rs, rs + 1):
                if di * di + dj * dj <= rs * rs:
                    cells.append((g[0] + di, g[1] + dj))
        share = grams / (len(cells) * nz * PL_DX * PL_DX * PL_DZ)
        for (gx, gy) in cells:
            i0, j0 = int(math.floor(gx)), int(math.floor(gy))
            a, b = gx - i0, gy - j0
            for (ii, jj, w) in ((i0, j0, (1 - a) * (1 - b)), (i0 + 1, j0, a * (1 - b)), (i0, j0 + 1, (1 - a) * b),
                                (i0 + 1, j0 + 1, a * b)):
                if 0 <= ii < PL_N[0] and 0 <= jj < PL_N[1]:
                    for k in ks:
                        self.C[ii, jj, k] += share * w

    def sample(self, pw):
        """Concentration at world points pw (..., 3), trilinear; 0 outside."""
        g = self.grid_coords(pw)
        g[..., 2] = np.clip(g[..., 2], 0.0, PL_N[2] - 1.0)
        out = np.zeros(g.shape[:-1])
        i0 = np.floor(g[..., 0]).astype(int)
        j0 = np.floor(g[..., 1]).astype(int)
        k0 = np.minimum(np.floor(g[..., 2]).astype(int), PL_N[2] - 2)
        a, b, c = g[..., 0] - i0, g[..., 1] - j0, g[..., 2] - k0
        C = self.C
        for di in (0, 1):
            wi = a if di else 1 - a
            ii = i0 + di
            for dj in (0, 1):
                wj = b if dj else 1 - b
                jj = j0 + dj
                ok = (ii >= 0) & (ii < PL_N[0]) & (jj >= 0) & (jj < PL_N[1])
                iic, jjc = np.clip(ii, 0, PL_N[0] - 1), np.clip(jj, 0, PL_N[1] - 1)
                for dk in (0, 1):
                    wk = c if dk else 1 - c
                    out += np.where(ok, C[iic, jjc, k0 + dk], 0.0) * wi * wj * wk
        return out


# ---------------------------------------------------------------------------------------------------------------
# finds: geometry helpers
def seg_dist(p, a, b):
    """Distance of points p (..., 3) from segment ab."""
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(1e-12, ab @ ab), 0.0, 1.0)
    q = a + t[..., None] * ab
    return np.linalg.norm(p - q, axis=-1)


def find_sdf(f, pos, R, p):
    """Signed distance of points p (..., 3) to a find's body (approximate for the bowl)."""
    a = R[:, 2]
    if f["kind"] in FLAT:
        d = p - pos
        s = d @ a
        rad = np.linalg.norm(d - s[..., None] * a, axis=-1)
        dr = rad - f["r"]
        dz = np.abs(s) - f["hl"]
        out = np.sqrt(np.maximum(dr, 0) ** 2 + np.maximum(dz, 0) ** 2)
        return out + np.minimum(np.maximum(dr, dz), 0.0)
    return seg_dist(p, pos - f["hl"] * a, pos + f["hl"] * a) - f["r"]


GRIP_TC = 0.04                 # the soft jaws' grip on a find: a soft weld (time constant, s)
GRASP_HZ = 6.0
GRASP_ZETA = 0.7


def grasp_gains(f):
    w = 2 * math.pi * GRASP_HZ
    m = f["mass"]
    r, hl = f["r"], f["hl"]
    if f["kind"] in FLAT:
        I = m * (3 * r * r + 4 * hl * hl) / 12
    else:
        I = m * (3 * r * r + 4 * (hl + r) ** 2) / 12
    I = max(I, 2e-3)
    return w * w * m, 2 * GRASP_ZETA * w * m, w * w * I, 2 * GRASP_ZETA * w * I
FLAW_ZONE = math.radians(30.0)
SLIP_SET = 1.0


def contact_probe(p, y, half):
    """Where a jaw's finger tip sits when the jaws meet a find of half-width `half` along y from the grip point
    p: the contact point moved 3 cm outward horizontally (the finger's own thickness)."""
    c = np.asarray(p, float) + np.asarray(y, float) * half
    h = np.array([y[0], y[1], 0.0])
    n = float(np.linalg.norm(h))
    if n > 1e-6:
        c = c + h / n * 0.03
    return c


class Find:
    def __init__(self, k, f, body, eq, grip_eq):
        self.k, self.f, self.body, self.eq, self.grip_eq = k, f, body, eq, grip_eq
        self.held = True              # held by the silt (weld on)
        self.settled = False          # held again after being put down on the silt
        self.broken = None            # reason
        self.lift = f["lift_limit"]   # fatigued lift limit
        self.t_full = 0.0             # time fully exposed
        self.pull_peak = 0.0
        self.in_pull = False
        self.pulls = 0
        self.standoff_t = 0.0
        self.exposure = 0.0
        self.suction = 0.0
        self.ws = f["mass"] * GRAV - RHO * f["volume"] * GRAV


class World:
    def __init__(self, site, episode):
        self.site, self.episode = site, episode
        self.m = build_model(site)
        self.d = mujoco.MjData(self.m)
        m, d = self.m, self.d
        self.rng = rng_for(episode["seed"], 11)
        self.cur = Current(site["current"], rng_for(episode["seed"], 12))
        self.t = 0
        self.time = 0.0
        self.lost = None
        self.events = []
        self.fault = False
        fr = site["frame"]
        self.frame_pos = np.asarray(fr["pos"], float)
        self.frame_R = rotz(fr["yaw"])
        self.silt = Silt(site, self.frame_pos, self.frame_R)
        self.plume = Plume(site, self.frame_pos)
        self.veh = m.body("veh").id
        self.frame_body = m.body("frame").id
        self.silt_geom = m.geom("silt").id
        self.hf = m.hfield("silt").id
        self.veh_dofs = np.arange(m.jnt_dofadr[m.joint("veh_free").id], m.jnt_dofadr[m.joint("veh_free").id] + 6)
        self.arm = {}
        for s in ("d", "g"):
            jids = [m.joint("%s_j%d" % (s, i + 1)).id for i in range(6)]
            self.arm[s] = {"jq": np.array([m.jnt_qposadr[j] for j in jids]),
                           "jv": np.array([m.jnt_dofadr[j] for j in jids]),
                           "act": np.array([m.actuator("%s_a%d" % (s, i + 1)).id for i in range(6)]),
                           "site": m.site(s + "_tool").id, "last": m.body(s + "_l6").id,
                           "fsens": m.sensor(s + "_force").id, "tsens": m.sensor(s + "_torque").id}
        self.fing = [m.actuator("g_fa_a").id, m.actuator("g_fa_b").id]
        self.fingq = [m.jnt_qposadr[m.joint("g_fj_a").id], m.jnt_qposadr[m.joint("g_fj_b").id]]
        self.clampa = [m.actuator("clampa_a").id, m.actuator("clampa_b").id]
        self.clamp_eq = m.equality("clamp").id
        self.finds = []
        for k, f in enumerate(site["finds"]):
            self.finds.append(Find(k, f, m.body("find%d" % k).id, m.equality("hold%d" % k).id,
                                   m.equality("grip%d" % k).id))
        self.find_geoms = {}
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            for fd in self.finds:
                if b == fd.body:
                    self.find_geoms[g] = fd
        self.frame_geoms = set(g for g in range(m.ngeom) if m.geom_bodyid[g] == self.frame_body
                               and m.geom_contype[g])
        self.arm_bodies = set(m.body("%s_l%d" % (s, i + 1)).id for s in ("d", "g") for i in range(6))
        self.arm_bodies |= set([m.body("g_finger_a").id, m.body("g_finger_b").id])
        self.basket_geoms = set(m.geom(n).id for n in ("basket_floor", "basket_bw_xm", "basket_bw_xp",
                                                       "basket_bw_ym", "basket_bw_yp"))
        for s in ("d", "g"):
            d.qpos[self.arm[s]["jq"]] = ARM_HOME[s]
            d.ctrl[self.arm[s]["act"]] = ARM_HOME[s]
        self.q_target = {s: np.array(ARM_HOME[s], float) for s in ("d", "g")}
        self.thrust = np.zeros(6)
        self.thrust_cmd = np.zeros(6)
        self.pump = 0.0
        self.lamp = 0.6
        self.jaw = JAW_MAX
        self.grip_cmd = -1.0
        self.grasp = None             # (Find, rel pos in jaw frame, rel R, G_eff)
        self.grip_over_t = 0.0
        self.slip_n = self.over_n = 0
        self.clamp_closed = False
        self.clamped = False
        self.battery = 1.0
        self.active_contacts = set()
        self.heading_bias = site["nav"]["heading_bias"]
        mujoco.mj_forward(m, d)
        # silt floors under the finds, ring cells, hfield
        for fd in self.finds:
            self._find_footprint(fd)
            self._hold(fd)
        self.silt.dirty = True
        self.m.hfield_data[:] = self.silt.hfield()
        mujoco.mj_forward(m, d)
        for fd in self.finds:
            self._update_exposure(fd)
        self.q_lag = d.qpos.copy()          # the joints the present poses were computed at (see step)

    # ----- helpers
    def veh_R(self):
        return self.d.xmat[self.veh].reshape(3, 3)

    def veh_pos(self):
        return self.d.xpos[self.veh]

    def tool(self, s):
        sid = self.arm[s]["site"]
        return self.d.site_xpos[sid].copy(), self.d.site_xmat[sid].reshape(3, 3).copy()

    def tool_rel(self, s):
        p, R = self.tool(s)
        Rv = self.veh_R()
        return Rv.T @ (p - self.veh_pos()), Rv.T @ R

    def find_pose(self, fd):
        return self.d.xpos[fd.body].copy(), self.d.xmat[fd.body].reshape(3, 3).copy()

    def _hold(self, fd):
        """Weld the find to the seabed at its current pose."""
        m, d = self.m, self.d
        p, R = self.find_pose(fd)
        m.eq_data[fd.eq, 0:3] = 0.0
        m.eq_data[fd.eq, 3:6] = R.T @ (-p)
        qc = np.zeros(4)
        mujoco.mju_negQuat(qc, d.xquat[fd.body])
        m.eq_data[fd.eq, 6:10] = qc
        m.eq_data[fd.eq, 10] = 1.0
        d.eq_active[fd.eq] = 1
        jnt = m.body_jntadr[fd.body]
        d.qvel[m.jnt_dofadr[jnt]:m.jnt_dofadr[jnt] + 6] = 0.0
        fd.held = True

    def _find_footprint(self, fd):
        f = fd.f
        p, R = self.find_pose(fd)
        lo, hi = find_extent({"kind": f["kind"], "r": f["r"], "hl": f["hl"], "R": R, "pos": p})
        fd.zlo, fd.zhi = lo, hi
        S = self.silt
        pf = S.to_frame(p)
        ext = f["hl"] + f["r"] + 0.08
        i0, i1 = [int(max(0, min(SILT_N, v))) for v in ((pf[1] - ext + SILT_HALF) / SILT_DX,
                                                        (pf[1] + ext + SILT_HALF) / SILT_DX + 2)]
        j0, j1 = [int(max(0, min(SILT_N, v))) for v in ((pf[0] - ext + SILT_HALF) / SILT_DX,
                                                        (pf[0] + ext + SILT_HALF) / SILT_DX + 2)]
        Xs, Ys = S.X[i0:i1, j0:j1], S.Y[i0:i1, j0:j1]
        zs = np.linspace(lo - 0.01, hi + 0.01, 60)
        pts_f = np.stack(np.broadcast_arrays(Xs[..., None], Ys[..., None], zs[None, None, :]), axis=-1)
        pts_w = pts_f @ self.frame_R.T + self.frame_pos
        sd = find_sdf(f, p, R, pts_w)
        inside = sd < 0
        has = inside.any(axis=-1)
        top = np.where(inside, zs[None, None, :], -np.inf).max(axis=-1)
        bot = np.where(inside, zs[None, None, :], np.inf).min(axis=-1)
        fl = S.floor[i0:i1, j0:j1]
        S.floor[i0:i1, j0:j1] = np.where(has, np.maximum(fl, top - 0.004), fl)
        fd.box = (i0, i1, j0, j1)
        fd.mask = has
        fd.bot = np.where(has, bot, 0.0)
        # ring: cells within 2..10 cm of the footprint
        from scipy.ndimage import binary_dilation
        big = np.zeros((SILT_N, SILT_N), bool)
        big[i0:i1, j0:j1] = has
        fd.foot_full = big
        fd.ring = binary_dilation(big, iterations=4) & ~binary_dilation(big, iterations=1)

    def _update_exposure(self, fd):
        f = fd.f
        z_ring = float(self.silt.S[fd.ring].mean()) if fd.ring.any() else 0.0
        h = max(1e-6, fd.zhi - fd.zlo)
        fd.exposure = float(np.clip((fd.zhi - z_ring) / h, 0.0, 1.0))
        if fd.exposure >= 0.9:
            fd.t_full += CTRL_DT
        if fd.settled:
            fd.suction = 10.0
        else:
            fd.suction = (f["side_suction"] * (1 - fd.exposure) ** 2
                          + f["base_suction"] * math.exp(-fd.t_full / f["seep"]))

    def _release_floor(self, fd):
        S = self.silt
        i0, i1, j0, j1 = fd.box
        # floors from the other held finds remain; this find's cells go back to its lower surface (the cavity)
        fl = S.floor[i0:i1, j0:j1]
        S.floor[i0:i1, j0:j1] = np.where(fd.mask, HARDPAN, fl)
        sub = S.S[i0:i1, j0:j1]
        S.S[i0:i1, j0:j1] = np.where(fd.mask, np.maximum(np.minimum(sub, fd.bot), HARDPAN), sub)
        for o in self.finds:
            if o is not fd and o.held and o.broken is None:
                oi0, oi1, oj0, oj1 = o.box
                # recompute that find's floor over the overlap (cheap: re-run its footprint)
                self._find_footprint(o)
        S.dirty = True

    def event(self, msg):
        self.events.append((self.t, msg))

    def lose(self, msg):
        if self.lost is None:
            self.lost = msg
            self.event("incident: " + msg)

    def fracture(self, fd, why):
        if fd.broken is None:
            fd.broken = why
            self.event("find %s fractured: %s" % (fd.f["id"], why))
            if self.grasp is not None and self.grasp[0] is fd:
                self._drop_grasp()
            body_geoms = [g for g, o in self.find_geoms.items() if o is fd]
            for g in body_geoms:
                self.m.geom_rgba[g, :3] *= 0.6

    # ----- control
    def ik_step(self, s, dp_v, dr_v):
        m, d = self.m, self.d
        a = self.arm[s]
        Rv = self.veh_R()
        e = np.concatenate([Rv @ dp_v, Rv @ dr_v])
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, a["site"])
        J = np.vstack([jp[:, a["jv"]], jr[:, a["jv"]]])
        W = np.diag([1, 1, 1, 0.3, 0.3, 0.3])
        lam = 0.03
        q = self.q_target[s]
        lo = np.array([l for l, _ in ARM_LIMITS]) + 0.02
        hi = np.array([h for _, h in ARM_LIMITS]) - 0.02
        free = np.ones(6, bool)
        dq = np.zeros(6)
        for _it in range(4):
            Jw = W @ J[:, free]
            dqf = Jw.T @ np.linalg.solve(Jw @ Jw.T + lam * lam * np.eye(6), W @ e)
            dq = np.zeros(6)
            dq[free] = dqf
            out = free & (((q + dq) > hi) & (dq > 0) | ((q + dq) < lo) & (dq < 0))
            if not out.any():
                break
            free &= ~out
            if not free.any():
                dq = np.zeros(6)
                break
        mx = float(np.max(np.abs(dq)))
        if mx > MAX_DQ:
            dq *= MAX_DQ / mx
        return dq

    def apply_action(self, a):
        d = self.d
        self.thrust_cmd = np.clip(np.asarray(a["thr"], float), -THRUST_MAX, THRUST_MAX)
        for s in ("d", "g"):
            arm = self.arm[s]
            q = d.qpos[arm["jq"]].copy()
            cmd = a[s]
            if "cart" in cmd:
                v = np.asarray(cmd["cart"], float)
                dp = v[:3]
                n = float(np.linalg.norm(dp))
                if n > MAX_DPOS:
                    dp = dp * MAX_DPOS / n
                dr = v[3:6]
                n = float(np.linalg.norm(dr))
                if n > MAX_DROT:
                    dr = dr * MAX_DROT / n
                if np.any(dp != 0) or np.any(dr != 0):
                    tgt = self.q_target[s] + self.ik_step(s, dp, dr)
                else:
                    tgt = self.q_target[s]
            else:
                tgt = np.asarray(cmd["joint"], float)
                tgt = q + np.clip(tgt - q, -MAX_DQ, MAX_DQ)
            # anti-windup: the target never runs more than 0.08 rad ahead of the joint
            tgt = q + np.clip(tgt - q, -0.08, 0.08)
            lo = np.array([l for l, _ in ARM_LIMITS])
            hi = np.array([h for _, h in ARM_LIMITS])
            self.q_target[s] = np.clip(tgt, lo, hi)
            d.ctrl[arm["act"]] = self.q_target[s]
        self.pump = float(np.clip(a["pump"], 0.0, 1.0))
        self.grip_cmd = float(np.clip(a["grip"], -1.0, 1.0))
        self.lamp = float(np.clip(a["lamp"], 0.0, 1.0))
        want = bool(a["clamp"])
        if want and not self.clamp_closed:
            self.clamp_closed = True
            self._try_clamp()
        elif not want and self.clamp_closed:
            self.clamp_closed = False
            if self.clamped:
                self.clamped = False
                d.eq_active[self.clamp_eq] = 0
                self.event("clamp released")
        for k, idx in enumerate(self.clampa):
            d.ctrl[idx] = 0.5 if self.clamp_closed else 0.0

    def _try_clamp(self):
        """The clamp's jaws close; they hold when a rail lies in the saddle's mouth."""
        m, d = self.m, self.d
        Rv, pv = self.veh_R(), self.veh_pos()
        cp = pv + Rv @ CLAMP_PT
        cf = self.frame_R.T @ (cp - self.frame_pos)
        yv = self.frame_R.T @ (Rv @ np.array([0, 1.0, 0]))
        best = None
        H = RAIL_HALF
        for axis, fixed in ((0, -H), (0, H), (1, -H), (1, H)):
            # rail along frame axis `axis` at the other coordinate `fixed`
            other = 1 - axis
            along = cf[axis]
            perp = math.hypot(cf[other] - fixed, cf[2] - RAIL_Z)
            align = abs(yv[axis])
            if abs(along) <= H - 0.30 and perp <= 0.04 and align >= math.cos(math.radians(12.0)):
                best = (perp, axis, fixed)
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.veh, vel, 0)
        if best is None or float(np.linalg.norm(vel[3:])) > 0.10:
            self.event("clamp closed on nothing")
            return
        R1 = Rv
        m.eq_data[self.clamp_eq, 0:3] = 0.0
        m.eq_data[self.clamp_eq, 3:6] = R1.T @ (-pv)
        qc = np.zeros(4)
        mujoco.mju_negQuat(qc, d.xquat[self.veh])
        m.eq_data[self.clamp_eq, 6:10] = qc
        m.eq_data[self.clamp_eq, 10] = 1.0
        d.eq_active[self.clamp_eq] = 1
        self.clamped = True
        self.event("clamp engaged on a rail")

    # ----- physics
    def _hydro(self, u_cur):
        """Vehicle and free finds: buoyancy, drag, thrust; tools in the silt."""
        m, d = self.m, self.d
        d.xfrc_applied[:] = 0.0
        Rv = self.veh_R()
        com = d.xipos[self.veh]
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.veh, vel, 1)   # local: rot, lin
        v_r = vel[3:] - Rv.T @ u_cur
        w = vel[:3]
        nu = np.concatenate([v_r, w])
        fd_ = -(VEH_DL * nu + VEH_DQ * np.abs(nu) * nu)
        r, p, _y = mat_rpy(Rv)
        right = np.array([-VEH_RIGHT * math.sin(r), -VEH_RIGHT * math.sin(p), 0.0])
        F = Rv @ (fd_[:3] + self.thrust[:3]) + np.array([0, 0, VEH_NET_UP])
        T = Rv @ (fd_[3:] + self.thrust[3:] + right)
        d.xfrc_applied[self.veh, :3] = F
        d.xfrc_applied[self.veh, 3:] = T
        # the skid on the silt: a soft bed
        pv = self.veh_pos()
        vw = Rv @ vel[3:]
        for x in (-0.7, 0.6):
            for y in (-0.42, 0.42):
                q = pv + Rv @ np.array([x, y, -0.45])
                pen = self.silt.height_w(q) - q[2]
                if pen > 0:
                    vq = vw + np.cross(Rv @ w, q - com)
                    f = np.array([0.0, 0.0, 6000.0 * min(pen, 0.3) - 800.0 * vq[2]]) - 300.0 * np.array([vq[0], vq[1], 0])
                    mujoco.mj_applyFT(m, d, f, np.zeros(3), q, self.veh, d.qfrc_applied)
        for fd in self.finds:
            if fd.held:
                continue
            b = fd.body
            v6 = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, v6, 0)
            vr = v6[3:] - u_cur
            area = 2 * fd.f["r"] * (2 * (fd.f["hl"] + fd.f["r"]))
            drag = -(6.0 * vr + 0.5 * RHO * 1.0 * area * np.linalg.norm(vr) * vr)
            d.xfrc_applied[b, :3] += np.array([0, 0, RHO * fd.f["volume"] * GRAV]) + drag
            d.xfrc_applied[b, 3:] += -0.08 * v6[:3]
        # tool tips in the silt
        for s in ("d", "g"):
            p, R = self.tool(s)
            tip = p + R[:, 0] * (0.0 if s == "d" else 0.04)
            hz = self.silt.height_w(tip)
            pen = hz - tip[2]
            if pen > 0:
                b = self.arm[s]["last"]
                v6 = np.zeros(6)
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, v6, 0)
                f = np.array([0, 0, 1500.0 * self.silt.coh * min(pen, 0.3)]) - 120.0 * v6[3:]
                mujoco.mj_applyFT(m, d, f, np.zeros(3), tip, b, d.qfrc_applied)

    def _drop_grasp(self):
        if self.grasp is not None:
            self.d.eq_active[self.grasp[0].grip_eq] = 0
        self.grasp = None
        self.grasp_F = np.zeros(3)

    def _grasp_force(self):
        """The force the jaws exert on the gripped find (world frame), from the grip constraint."""
        if self.grasp is None:
            self.grasp_F = np.zeros(3)
            return
        d = self.d
        eq = self.grasp[0].grip_eq
        n = d.nefc
        rows = np.nonzero((d.efc_type[:n] == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id[:n] == eq))[0]
        self.grasp_F = d.efc_force[rows[:3]].copy() if len(rows) >= 3 else np.zeros(3)

    def _contacts(self):
        """Impacts and pushes on finds; the vehicle and arms on the frame."""
        m, d = self.m, self.d
        now = set()
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            key = (min(g1, g2), max(g1, g2))
            now.add(key)
            f1, f2 = self.find_geoms.get(g1), self.find_geoms.get(g2)
            fr1, fr2 = g1 in self.frame_geoms, g2 in self.frame_geoms
            if f1 is None and f2 is None and not (fr1 or fr2):
                continue
            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            new = key not in self.active_contacts
            if f1 is not None or f2 is not None:
                fd, other_g, other_b = (f1, g2, b2) if f1 is not None else (f2, g1, b1)
                if fd.broken is not None:
                    continue
                if other_b == self.veh and other_g not in self.basket_geoms:
                    self.fracture(fd, "touched by the vehicle")
                    continue
                f6 = np.zeros(6)
                mujoco.mj_contactForce(m, d, i, f6)
                if new:
                    vn = self._normal_speed(c, b1, b2)
                    lim = fd.f["impact"] * (2.5 if other_g in self.basket_geoms else 1.0)
                    if vn > lim:
                        self.fracture(fd, "impact at %.2f m/s" % vn)
                        continue
                if other_b in self.arm_bodies and fd.held and f6[0] > 0.6 * fd.f["grip_limit"]:
                    self.fracture(fd, "pressed by the %s with %.0f N" % (m.geom(other_g).name, f6[0]))
            elif new:
                other_b = b2 if fr1 else b1
                if other_b == self.veh or other_b in self.arm_bodies:
                    vn = self._normal_speed(c, b1, b2)
                    lim = HARD_HIT if other_b == self.veh else ARM_HIT
                    if vn > lim:
                        self.lose("the %s struck the grid frame at %.2f m/s" %
                                  ("vehicle" if other_b == self.veh else "arm", vn))
        self.active_contacts = now

    def _normal_speed(self, c, b1, b2):
        m, d = self.m, self.d
        v = []
        for b in (b1, b2):
            v6 = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, v6, 0)
            r = c.pos - d.xipos[b]
            v.append(v6[3:] + np.cross(v6[:3], r))
        n = c.frame[:3]
        return abs(float((v[0] - v[1]) @ n))

    def _jaws(self):
        """Jaw state machine (once per control step)."""
        d = self.d
        g = self.grip_cmd
        if self.grasp is not None:
            fd = self.grasp[0]
            if g <= 0:
                self._drop_grasp()
                self.event("jaws released %s" % fd.f["id"])
            else:
                F = g * GRIP_FMAX
                if F > self.grasp[3]:
                    self.grip_over_t += CTRL_DT
                    if self.grip_over_t >= 0.1 - 1e-9:
                        self.fracture(fd, "squeezed with %.0f N" % F)
                else:
                    self.grip_over_t = 0.0
        if self.grasp is None:
            if g <= 0:
                tgt = JAW_MAX * (-g)
                self.jaw += float(np.clip(tgt - self.jaw, -JAW_SPEED * CTRL_DT, JAW_SPEED * CTRL_DT))
            else:
                new = max(0.01, self.jaw - JAW_SPEED * CTRL_DT)
                hit = self._grasp_check(self.jaw, new, g * GRIP_FMAX)
                self.jaw = new if hit is None else hit
        d.ctrl[self.fing[0]] = d.ctrl[self.fing[1]] = self.jaw / 2

    def _grasp_check(self, o_old, o_new, F):
        p, R = self.tool("g")
        xt, yt = R[:, 0], R[:, 1]
        for fd in self.finds:
            if fd.broken is not None:
                continue
            f = fd.f
            pf, Rf = self.find_pose(fd)
            a = Rf[:, 2]
            dvec = p - pf
            s = float(dvec @ a)
            perp = dvec - s * a
            dist = float(np.linalg.norm(perp))
            width = 2 * f["r"]
            _ax, ext, band = find_geom(f["kind"], f["r"], f["hl"])
            if not (o_new <= width + 0.004 <= o_old):
                continue
            if abs(s) > ext or dist > f["r"] + 0.03:
                continue
            # the find is between the jaws as they reach its width
            aligned = abs(float(yt @ a)) <= math.sin(math.radians(25.0))
            ok = aligned and dist <= 0.025 and abs(s) <= band
            # both contact points must be clear of the silt
            silted = []
            if ok:
                for sg in (1, -1):
                    cpt = contact_probe(p, sg * yt, width / 2)
                    if self.silt.height_w(cpt) > cpt[2] + 0.02 and fd.held:
                        ok = False
                        silted.append(round(float(self.silt.height_w(cpt) - cpt[2]), 3))
            if not ok:
                if F > 0.4 * f["grip_limit"]:
                    self.fracture(fd, "pinched with %.0f N (square %s, %.0f mm off the axis, %.0f mm along it, "
                                  "silt over the contacts %s)" % (F, aligned, 1000 * dist, 1000 * s, silted))
                return None
            e1, e2 = Rf[:, 0], Rf[:, 1]
            th = math.atan2(float(yt @ e2), float(yt @ e1))
            dth = min(abs(wrap(th - f["flaw_angle"])), abs(wrap(th + math.pi - f["flaw_angle"])))
            G = f["grip_limit"] * (f["flaw_factor"] if dth < FLAW_ZONE else 1.0)
            jb = self.arm["g"]["last"]
            pj, Rj = self.d.xpos[jb], self.d.xmat[jb].reshape(3, 3)
            self.grasp = (fd, Rj.T @ (pf - pj), Rj.T @ Rf, G)
            m, d = self.m, self.d
            m.eq_data[fd.grip_eq, 0:3] = 0.0
            m.eq_data[fd.grip_eq, 3:6] = Rf.T @ (pj - pf)
            qc, qr = np.zeros(4), np.zeros(4)
            mujoco.mju_negQuat(qc, d.xquat[fd.body])
            mujoco.mju_mulQuat(qr, qc, d.xquat[jb])
            m.eq_data[fd.grip_eq, 6:10] = qr
            m.eq_data[fd.grip_eq, 10] = 1.0
            d.eq_active[fd.grip_eq] = 1
            self.grip_over_t = 0.0
            self.event("jaws closed on %s" % fd.f["id"])
            return width
        return None

    def _find_loads(self):
        """Per sub-step: the pull through the jaws on a find held by the silt; slip; breakout; fracture."""
        self._grasp_force()
        if self.grasp is None:
            return
        fd, _rp, _rR, _G = self.grasp
        F = self.grasp_F
        mag = float(np.linalg.norm(F))
        grip = self.grip_cmd * GRIP_FMAX
        self.slip_n = self.slip_n + 1 if mag > 2 * fd.f["friction"] * grip else 0
        if self.slip_n >= 3:
            self.slip_n = 0
            self._drop_grasp()
            self.event("%s slipped out of the jaws" % fd.f["id"])
            self._end_pull(fd)
            return
        if fd.held:
            self.over_n = self.over_n + 1 if mag > fd.lift else 0
            if self.over_n >= 3:
                self.fracture(fd, "pulled with %.0f N" % mag)
                return
            if mag > 0.15 * fd.lift:
                fd.in_pull = True
                fd.pull_peak = max(fd.pull_peak, mag)
            elif fd.in_pull and mag < 0.05 * fd.lift:
                self._end_pull(fd)
            load = max(0.0, float(F[2]) - fd.ws) + 0.5 * math.hypot(F[0], F[1])
            if load > fd.suction:
                self._breakout(fd)

    def _end_pull(self, fd):
        if fd.in_pull:
            fd.lift *= max(0.2, 1.0 - fd.f["fatigue"] * fd.pull_peak / max(fd.lift, 1e-6))
            fd.pulls += 1
            fd.in_pull = False
            fd.pull_peak = 0.0

    def _breakout(self, fd):
        d = self.d
        d.eq_active[fd.eq] = 0
        fd.held = False
        fd.in_pull = False
        fd.pull_peak = 0.0
        self.event("%s came free of the silt" % fd.f["id"])
        pf, _ = self.find_pose(fd)
        self.plume.emit(pf - np.array([0, 0, 0.05]), 4.0 + 20.0 * (1 - fd.exposure), 0.3, 0.15)
        if not fd.settled:
            self._release_floor(fd)
        fd.settled = False

    def _free_finds(self):
        """A free find that sinks into the silt settles in it (and is held again)."""
        for fd in self.finds:
            if fd.held or fd.broken is not None or (self.grasp is not None and self.grasp[0] is fd):
                continue
            pf, Rf = self.find_pose(fd)
            lo, hi = find_extent({"kind": fd.f["kind"], "r": fd.f["r"], "hl": fd.f["hl"], "R": Rf, "pos": pf})
            hz = self.silt.height_w(pf)
            if lo < hz - 0.01:
                v6 = np.zeros(6)
                mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, fd.body, v6, 0)
                if abs(v6[5]) > 2.0 * fd.f["impact"]:
                    self.fracture(fd, "fell onto the silt at %.2f m/s" % abs(v6[5]))
                fd.settled = True
                self.plume.emit(pf, 3.0, 0.2, 0.15)
                self._hold(fd)

    def _standoff(self):
        if self.pump <= 0.05:
            for fd in self.finds:
                fd.standoff_t = 0.0
            return
        p, R = self.tool("d")
        for fd in self.finds:
            if fd.broken is not None:
                continue
            pf, Rf = self.find_pose(fd)
            sd = float(find_sdf(fd.f, pf, Rf, p[None, :])[0])
            if sd < fd.f["standoff"]:
                fd.standoff_t += CTRL_DT
                if fd.standoff_t >= 0.3 - 1e-9:
                    self.fracture(fd, "drawn into the dredge (mouth %.0f mm away)" % (1000 * max(sd, 0)))
            else:
                fd.standoff_t = 0.0

    def _turbidity(self, removed, stir):
        S = self.silt
        sp = self.site["silt"]
        p, R = self.tool("d")
        if removed > 0:
            grams = removed * SILT_DRY * sp["spill"] * SPILL_SCALE * (1.0 + 3.0 * stir)
            self.plume.emit(np.array([p[0], p[1], max(0.0, S.height_w(p))]), grams, 0.45, 0.10)
        # thruster wash
        Rv, pv = self.veh_R(), self.veh_pos()
        bottom = pv + Rv @ np.array([0, 0, -0.45])
        alt = bottom[2] - S.height_w(bottom)
        use = float(np.sum(np.abs(self.thrust[:3]) / THRUST_MAX[:3])) / 3.0
        if alt < 1.5 and use > 0.02:
            grams = 8.0 * use * math.exp(-max(alt, 0.0) / 0.45) * CTRL_DT * 10.0
            self.plume.emit(np.array([pv[0], pv[1], 0.0]), grams, 0.6, 0.6)
        # skid on the silt
        for x in (-0.7, 0.0, 0.6):
            for y in (-0.42, 0.42):
                q = pv + Rv @ np.array([x, y, -0.45])
                pen = S.height_w(q) - q[2]
                if pen > 0:
                    self.plume.emit(np.array([q[0], q[1], 0.0]), 25.0 * min(pen, 0.3) * CTRL_DT * 10, 0.5, 0.3)
        # tools in the silt
        for s in ("d", "g"):
            p, R = self.tool(s)
            pen = S.height_w(p) - p[2]
            if pen > 0:
                v = np.linalg.norm(self.d.cvel[self.arm[s]["last"]][3:])
                self.plume.emit(np.array([p[0], p[1], 0.0]), (0.4 + 8.0 * v) * min(pen, 0.2) * CTRL_DT * 10, 0.3,
                                0.1)

    def _battery(self):
        use = float(np.sum(np.abs(self.thrust) / THRUST_MAX)) / 6.0
        self.battery -= CTRL_DT * (BATTERY_HOTEL + BATTERY_THRUST * use * 6.0 + BATTERY_PUMP * self.pump)

    def step(self, action):
        m, d = self.m, self.d
        self.apply_action(action)
        self._jaws()
        u = self.cur.advance(CTRL_DT)
        a = math.exp(-CTRL_DT / THRUST_TAU)
        removed_tot, stir = 0.0, 0.0
        for k in range(NSUB):
            self.thrust = self.thrust_cmd + (self.thrust - self.thrust_cmd) * math.exp(-PHYS_DT / THRUST_TAU)
            d.qfrc_applied[:] = 0.0
            self._hydro(u)
            self.q_lag = d.qpos.copy()      # the joints the poses of the next observation are computed at
            mujoco.mj_step(m, d)
            self._contacts()
            self._find_loads()
            if self.lost:
                break
        p, R = self.tool("d")
        removed_tot, stir = self.silt.dredge(p, R[:, 0], self.pump, CTRL_DT)
        self.silt.relax()
        for fd in self.finds:
            if fd.held and fd.broken is None:
                self._update_exposure(fd)
        self._standoff()
        self._free_finds()
        self._turbidity(removed_tot, stir)
        self.plume.advance(u, CTRL_DT)
        self._battery()
        self.t += 1
        self.time += CTRL_DT
        if self.silt.dirty:
            m.hfield_data[:] = self.silt.hfield()
        pv = self.veh_pos()
        if float(np.linalg.norm(pv - np.asarray(self.site["tms"]))) > TETHER_R:
            self.lose("the tether's reach was exceeded")
        if self.battery <= 0:
            self.lose("the battery ran out")
        if not np.all(np.isfinite(d.qpos)) or not np.all(np.isfinite(d.qvel)):
            self.fault = True

    def unstable(self):
        d = self.d
        return bool(self.fault or not np.all(np.isfinite(d.qvel)) or float(np.max(np.abs(d.qvel))) > 200.0)

    # ----- status for scoring
    def in_basket(self, fd):
        pf, _ = self.find_pose(fd)
        Rv = self.veh_R()
        q = Rv.T @ (pf - self.veh_pos())
        (x0, x1), (y0, y1), (z0, z1) = BASKET_IN
        return (x0 <= q[0] <= x1 and y0 <= q[1] <= y1 and z0 - 0.02 <= q[2] <= z1 + 0.05 and not fd.held
                and not (self.grasp is not None and self.grasp[0] is fd))

    def status(self):
        out = {"lost": self.lost, "finds": []}
        for fd in self.finds:
            out["finds"].append({"id": fd.f["id"], "intact": fd.broken is None, "broken": fd.broken,
                                 "in_basket": bool(self.in_basket(fd)), "held": fd.held, "pulls": fd.pulls})
        return out

    def truth(self):
        d = self.d
        Rv = self.veh_R()
        v6 = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_BODY, self.veh, v6, 0)
        out = {"veh_pos": self.veh_pos().tolist(), "veh_R": Rv.tolist(), "veh_vel": v6[3:].tolist(),
               "rpy": list(mat_rpy(Rv)),
               "veh_w": v6[:3].tolist(), "frame_pos": self.frame_pos.tolist(), "frame_yaw": self.site["frame"]["yaw"],
               "current": self.cur.v.tolist(), "clamped": self.clamped, "battery": self.battery,
               "tools": {}, "finds": [], "grasp": None if self.grasp is None else self.grasp[0].f["id"],
               "grasp_F": getattr(self, "grasp_F", np.zeros(3)).tolist(), "jaw": self.jaw,
               "q_target": {s: self.q_target[s].tolist() for s in ("d", "g")},
               "silt_mouth": self.silt.height_w(self.tool("d")[0])}
        for s in ("d", "g"):
            p, R = self.tool(s)
            pr, Rr = self.tool_rel(s)
            out["tools"][s] = {"pos": p.tolist(), "R": R.tolist(), "rel_pos": pr.tolist(), "rel_R": Rr.tolist(),
                               "q": d.qpos[self.arm[s]["jq"]].tolist()}
        for fd in self.finds:
            pf, Rf = self.find_pose(fd)
            f = fd.f
            out["finds"].append({"id": f["id"], "kind": f["kind"], "pos": pf.tolist(), "R": Rf.tolist(), "r": f["r"],
                                 "hl": f["hl"], "held": fd.held, "settled": fd.settled, "broken": fd.broken,
                                 "exposure": fd.exposure, "suction": fd.suction, "lift": fd.lift, "ws": fd.ws,
                                 "grip_limit": f["grip_limit"], "flaw_factor": f["flaw_factor"],
                                 "flaw_angle": f["flaw_angle"], "friction": f["friction"],
                                 "standoff": f["standoff"], "zlo": fd.zlo, "zhi": fd.zhi,
                                 "in_basket": bool(self.in_basket(fd)), "t_full": fd.t_full,
                                 "silt_patch": self._patch(pf) if fd.held else None})
        return out

    def _patch(self, pw, n=13, h=0.04):
        """Silt heights on an n x n grid of spacing h (frame axes) centred at pw: for the reference only."""
        pf = self.silt.to_frame(pw)
        out = []
        for i in range(n):
            row = []
            for j in range(n):
                row.append(round(self.silt.height_f(pf[0] + (j - n // 2) * h, pf[1] + (i - n // 2) * h), 4))
            out.append(row)
        return out

    def silt_at(self, pw):
        return self.silt.height_w(pw)


# ---------------------------------------------------------------------------------------------------------------
# cameras
RAY_STEP = 8                   # coarse ray grid: one ray per 8 x 8 pixels
RAY_N = 20                     # samples per ray
RAY_MAX = 6.0                  # m
SCAT_SILT = np.array([0.95, 0.86, 0.66])
SCAT_WATER = np.array([0.30, 0.75, 0.80])
B_WATER = 0.03                 # water's own scattering (1/m)
PHASE_BACK = 0.12
AMBIENT_VEIL = np.array([0.010, 0.030, 0.034])
LAMP_SCALE = 1.6


def camera_truth(world, cam):
    m, d = world.m, world.d
    cid = m.camera(cam).id
    return d.cam_xpos[cid].copy(), d.cam_xmat[cid].reshape(3, 3).copy()


def distortion_maps(site, cam):
    """Remap from the rendered pinhole (focal f, principal point at the centre) to the camera's image: OpenCV radial
    model x_d = x_u (1 + k1 r^2 + k2 r^4), principal point at the centre + the site's offset."""
    c = site["cams"][cam]
    f = nominal_focal(cam) * c["fscale"]
    cx, cy = IMG_W / 2.0 + c["pp"][0], IMG_H / 2.0 + c["pp"][1]
    u, v = np.meshgrid(np.arange(IMG_W, dtype=np.float64) + 0.5, np.arange(IMG_H, dtype=np.float64) + 0.5)
    xd, yd = (u - cx) / f, (v - cy) / f
    xu, yu = xd.copy(), yd.copy()
    for _ in range(10):
        r2 = xu * xu + yu * yu
        s = 1 + c["k1"] * r2 + c["k2"] * r2 * r2
        xu, yu = xd / s, yd / s
    mx = (f * xu + IMG_W / 2.0 - 0.5).astype(np.float32)
    my = (f * yu + IMG_H / 2.0 - 0.5).astype(np.float32)
    return mx, my, f


def true_K(site, cam):
    c = site["cams"][cam]
    f = nominal_focal(cam) * c["fscale"]
    return np.array([[f, 0, IMG_W / 2.0 - 0.5 + c["pp"][0]], [0, f, IMG_H / 2.0 - 0.5 + c["pp"][1]], [0, 0, 1.0]])


def metric_depth(m, dep):
    """Distance along the optical axis from MuJoCo's reversed-Z depth buffer (as mujoco.Renderer does it)."""
    ext = m.stat.extent
    zfar = np.float32(m.vis.map.zfar * ext)
    znear = np.float32(m.vis.map.znear * ext)
    c = -(zfar + znear) / (zfar - znear)
    dd = -(np.float32(2) * zfar * znear) / (zfar - znear)
    c = np.float32(-0.5) * c - np.float32(0.5)
    dd = np.float32(-0.5) * dd
    return dd / (dep.astype(np.float64) + c)


class Optics:
    def __init__(self, world):
        self.world = world
        self.maps = {cam: distortion_maps(world.site, cam) for cam in CAMS}
        self.lamp_ids = [world.m.light(n).id for n in ("lamp_p", "lamp_s", "lamp_w")]
        self.lamp_base = world.m.light_diffuse[self.lamp_ids].copy()
        self.cw = np.asarray(world.site["optics"]["water_c"], float)
        self.kc = world.site["silt"]["kc"]

    def set_lamps(self, level):
        m = self.world.m
        m.light_diffuse[self.lamp_ids] = self.lamp_base * level

    def veil(self, cam, depth, level):
        """Transmission (H, W, 3) and backscatter (H, W, 3, in 0..1 units) from the coarse ray march."""
        w = self.world
        m, d = w.m, w.d
        f = self.maps[cam][2]
        pc, Rc = camera_truth(w, cam)
        us = np.arange(RAY_STEP // 2, IMG_W, RAY_STEP, dtype=np.float64)
        vs = np.arange(RAY_STEP // 2, IMG_H, RAY_STEP, dtype=np.float64)
        U, V = np.meshgrid(us, vs)
        xn, yn = (U - IMG_W / 2.0) / f, (V - IMG_H / 2.0) / f
        dc = np.stack([xn, -yn, -np.ones_like(xn)], axis=-1)
        norm = np.linalg.norm(dc, axis=-1)
        dc /= norm[..., None]
        dw = dc @ Rc.T
        zb = depth[V.astype(int), U.astype(int)]
        L = np.minimum(zb * norm, RAY_MAX)
        sk = (np.arange(RAY_N) + 0.5) / RAY_N
        ds = L / RAY_N
        P = pc + (L[..., None, None] * sk[None, None, :, None]) * dw[..., None, :]
        C = w.plume.sample(P)                                   # (h, w, N)
        tau_p_inc = self.kc * C * ds[..., None]
        tau_p = np.cumsum(tau_p_inc, axis=-1) - 0.5 * tau_p_inc
        s_k = L[..., None] * sk[None, None, :]
        # lamp irradiance at the samples
        E = np.zeros(C.shape)
        for li in self.lamp_ids:
            lp = d.light_xpos[li]
            ld = d.light_xdir[li]
            r = P - lp
            dist = np.linalg.norm(r, axis=-1) + 1e-6
            cosang = np.clip((r @ ld) / dist, 0.0, 1.0)
            cone = np.where(cosang > math.cos(math.radians(55.0)), cosang ** 2, 0.0)
            E += cone / (1.0 + 0.35 * dist * dist) * np.exp(-0.4 * dist - tau_p)
        E *= level * w.site["optics"]["lamp_gain"] * LAMP_SCALE
        beta_p = 0.85 * self.kc * C
        Tk = np.exp(-(self.cw.mean() * s_k + tau_p))
        Bp = np.sum(beta_p * E * Tk * ds[..., None], axis=-1) * PHASE_BACK
        Bw = np.sum(B_WATER * E * Tk * ds[..., None], axis=-1) * PHASE_BACK
        tau_tot_p = np.sum(tau_p_inc, axis=-1)
        T = np.exp(-(self.cw[None, None, :] * L[..., None] + tau_tot_p[..., None]))
        B = Bp[..., None] * SCAT_SILT + Bw[..., None] * SCAT_WATER
        # ambient veil (daylight scattered in the water column)
        B += AMBIENT_VEIL * (1 - T) * (1 + 3.0 * np.clip(tau_tot_p, 0, 3)[..., None] / 3.0)
        import cv2
        T2 = cv2.resize(T.astype(np.float32), (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
        B2 = cv2.resize(B.astype(np.float32), (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
        return T2, B2

    def render(self, cam, rng, cache):
        import cv2
        w = self.world
        m, d = w.m, w.d
        try:
            r = cache.get("r")
            if r is None:
                r = mujoco.Renderer(m, IMG_H, IMG_W)
                cache["r"] = r
                cache["hf_upload"] = True
            if w.silt.dirty or cache.get("hf_upload"):
                r._gl_context.make_current()
                mujoco.mjr_uploadHField(m, r._mjr_context, w.hf)
                w.silt.dirty = False
                cache["hf_upload"] = False
            self.set_lamps(w.lamp)
            r.update_scene(d, camera=cam)
            r._gl_context.make_current()
            mujoco.mjr_render(r._rect, r._scene, r._mjr_context)
            rgb = np.empty((IMG_H, IMG_W, 3), np.uint8)
            dep = np.empty((IMG_H, IMG_W), np.float32)
            mujoco.mjr_readPixels(rgb, dep, r._rect, r._mjr_context)
        except Exception as exc:  # noqa: BLE001
            raise RenderError("%s: %s" % (type(exc).__name__, exc))
        rgb = np.flipud(rgb)
        dep = np.flipud(dep)
        z = metric_depth(m, dep)
        T, B = self.veil(cam, z, w.lamp)
        lin = (rgb.astype(np.float32) / 255.0) ** 2.2
        out = lin * T * T + B
        out = np.clip(out, 0.0, 1.0) ** (1 / 2.2) * 255.0
        mx, my, _f = self.maps[cam]
        out = cv2.remap(out.astype(np.float32), mx, my, interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out = out + rng.normal(0.0, 2.2, out.shape) + rng.normal(0.0, 1.0, out.shape) * np.sqrt(np.maximum(out, 0) / 16)
        return np.clip(np.round(out), 0, 255).astype(np.uint8)


def close_renderers(cache):
    r = cache.pop("r", None)
    if r is not None:
        try:
            r.close()
        except Exception:  # noqa: BLE001
            pass
    cache.clear()

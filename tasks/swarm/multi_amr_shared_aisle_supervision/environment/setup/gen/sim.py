"""Deterministic 3D multi-AMR shared-aisle warehouse simulator (CPU-only NumPy).

Models four pallet-moving AMRs, opaque racks with retroreflective corner strips,
unmapped clutter cartons, wet floor patches, moving human pickers, an uncommunicating
utility cart, per-AMR camera mount offsets and dropouts, command latency, odometry
drift, payload dynamics, and a vectorized 40x24 depth + IR raycaster.
"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

# Physical constants and nominal specifications

DT = 0.1  # 10 Hz control period
EPISODE_STEPS = 450  # 45.0 s shift
NUM_ROBOTS = 4

# Entity footprints & camera nominal intrinsics/extrinsics
AMR_RADIUS = 0.42
AMR_HEIGHT = 0.56
HUMAN_RADIUS = 0.24
HUMAN_HEIGHT = 1.72
CART_RADIUS = 0.35
CART_HEIGHT = 0.78

CAM_W = 40
CAM_H = 24
CAM_HFOV_DEG = 72.0
CAM_VFOV_DEG = 48.0
CAM_MIN_RANGE = 0.30
CAM_MAX_RANGE = 9.50
CAM_NOM_X = 0.34
CAM_NOM_Y = 0.00
CAM_NOM_Z = 0.44
CAM_NOM_PITCH_DEG = -8.5  # pitched slightly down (negative = looking downward)
CAM_NOM_YAW_DEG = 0.0
CAM_NOM_ROLL_DEG = 0.0

# Canonical floor geometry (before per-shift aisle variation & dihedral transform)
FLOOR_W = 22.0
FLOOR_H = 16.0
WALL_H = 3.0
RACK_H = 2.6

CANON_RACKS = [
    (2.4, 3.2, 7.0, 6.0, RACK_H),
    (8.7, 3.2, 13.3, 6.0, RACK_H),
    (15.0, 3.2, 19.6, 6.0, RACK_H),
    (2.4, 10.0, 7.0, 12.8, RACK_H),
    (8.7, 10.0, 13.3, 12.8, RACK_H),
    (15.0, 10.0, 19.6, 12.8, RACK_H),
]

CANON_NARROW_AISLES = [
    (7.0, 3.2, 8.7, 6.0),
    (7.0, 10.0, 8.7, 12.8),
    (13.3, 3.2, 15.0, 6.0),
    (13.3, 10.0, 15.0, 12.8),
]

CANON_STATIONS = [
    {"id": "S0", "x": 1.4, "y": 1.8},
    {"id": "S1", "x": 1.4, "y": 14.2},
    {"id": "S2", "x": 20.6, "y": 1.8},
    {"id": "S3", "x": 20.6, "y": 14.2},
    {"id": "S4", "x": 11.0, "y": 1.8},
    {"id": "S5", "x": 11.0, "y": 14.2},
    {"id": "S6", "x": 1.4, "y": 8.0},
    {"id": "S7", "x": 20.6, "y": 8.0},
]

# Safety rule constants
M_BASE = 120.0
MU_DRY = 1.00
HUMAN_SEP_MARGIN = 0.35
HUMAN_REACT_TIME = 0.25
AMR_MIN_CLEARANCE = 0.25  # edge-to-edge -> AMR-AMR c2c 1.09 m, AMR-cart c2c 1.02 m

# Precompute canonical ray directions in camera optical frame (+x forward, +y left, +z up)
_HFOV_RAD = math.radians(CAM_HFOV_DEG)
_VFOV_RAD = math.radians(CAM_VFOV_DEG)
_FX = (CAM_W / 2.0) / math.tan(_HFOV_RAD / 2.0)
_FY = (CAM_H / 2.0) / math.tan(_VFOV_RAD / 2.0)
_CX = (CAM_W - 1) / 2.0
_CY = (CAM_H - 1) / 2.0

_UU, _VV = np.meshgrid(np.arange(CAM_W, dtype=np.float64), np.arange(CAM_H, dtype=np.float64))
_RAY_CAM_X = np.ones_like(_UU)
_RAY_CAM_Y = -(_UU - _CX) / _FX
_RAY_CAM_Z = -(_VV - _CY) / _FY
_RAY_NORM = np.sqrt(_RAY_CAM_X ** 2 + _RAY_CAM_Y ** 2 + _RAY_CAM_Z ** 2)
RAY_DIRS_CAM = np.stack(
    [_RAY_CAM_X / _RAY_NORM, _RAY_CAM_Y / _RAY_NORM, _RAY_CAM_Z / _RAY_NORM], axis=-1
).reshape(-1, 3)
RAY_COS_X = RAY_DIRS_CAM[:, 0].copy()


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def load_dynamics_params(payload_mass: float, mu: float) -> Tuple[float, float, float, float, float]:
    """Return (a_acc, a_brk, tau_lag, a_spill_long, a_spill_lat) for a robot."""
    if payload_mass < 1.0:
        a_acc = min(2.65, 2.65 * mu)
        a_brk = min(3.20, 3.00 * mu)
        tau_lag = 0.085
        return a_acc, a_brk, tau_lag, 9.9, 9.9
    m_tot = M_BASE + payload_mass
    ratio = M_BASE / m_tot
    a_acc = min(1.85 * (ratio ** 0.72), 2.1 * mu)
    a_brk = min(2.40 * (ratio ** 0.52), 2.40 * mu * (ratio ** 0.30))
    tau_lag = 0.11 * ((m_tot / M_BASE) ** 0.45)
    a_spill_long = 1.65 - 0.00225 * payload_mass  # 155kg -> 1.30, 260kg -> 1.06, 390kg -> 0.77 m/s^2
    a_spill_lat = 0.74 * a_spill_long             # 155kg -> 0.96, 390kg -> 0.57 m/s^2
    return a_acc, a_brk, tau_lag, a_spill_long, a_spill_lat


def safe_brake_decel(payload_mass: float, mu: float) -> float:
    """Maximum deceleration that neither slips nor spills the pallet."""
    _, a_brk, _, a_spill_long, _ = load_dynamics_params(payload_mass, mu)
    return min(a_brk, a_spill_long)


# Dihedral coordinate transform (rotates/mirrors warehouse per shift)

@dataclass
class FloorTransform:
    rot_k: int  # 0, 1, 2, 3 (multiples of 90 deg CCW)
    mirror_x: bool
    ox: float
    oy: float

    def pt(self, x: float, y: float) -> Tuple[float, float]:
        cx, cy = x - FLOOR_W / 2.0, y - FLOOR_H / 2.0
        if self.mirror_x:
            cx = -cx
        if self.rot_k == 0:
            rx, ry = cx, cy
        elif self.rot_k == 1:
            rx, ry = -cy, cx
        elif self.rot_k == 2:
            rx, ry = -cx, -cy
        else:
            rx, ry = cy, -cx
        return rx + self.ox, ry + self.oy

    def box(self, x0: float, y0: float, x1: float, y1: float) -> Tuple[float, float, float, float]:
        p0 = self.pt(x0, y0)
        p1 = self.pt(x1, y1)
        return (min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1]))

    def yaw(self, th: float) -> float:
        if self.mirror_x:
            th = math.pi - th
        th += self.rot_k * (math.pi / 2.0)
        return wrap_angle(th)


# Shift definition and entity schedules

@dataclass
class WetPatch:
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass
class ClutterBox:
    x0: float
    y0: float
    x1: float
    y1: float
    h: float


@dataclass
class HumanSchedule:
    """Piecewise-linear path for a human picker walking in the warehouse."""
    waypoints: List[Tuple[float, float, float]]  # (t_sec, x, y)
    has_vest: bool = True
    ir_legs: float = 92.0
    ir_torso: float = 238.0
    ir_head: float = 108.0
    radius: float = HUMAN_RADIUS
    height: float = HUMAN_HEIGHT

    def state_at(self, t_sec: float) -> Tuple[float, float, float, float]:
        wps = self.waypoints
        if t_sec <= wps[0][0]:
            return wps[0][1], wps[0][2], 0.0, 0.0
        for i in range(len(wps) - 1):
            t0, x0, y0 = wps[i]
            t1, x1, y1 = wps[i + 1]
            if t0 <= t_sec <= t1:
                dt = max(1e-6, t1 - t0)
                u = (t_sec - t0) / dt
                vx = (x1 - x0) / dt
                vy = (y1 - y0) / dt
                return x0 + u * (x1 - x0), y0 + u * (y1 - y0), vx, vy
        return wps[-1][1], wps[-1][2], 0.0, 0.0


@dataclass
class CartSchedule:
    """Piecewise-linear path for an uncommunicating moving utility cart/tugger."""
    waypoints: List[Tuple[float, float, float]]
    ir_body: float = 124.0
    radius: float = CART_RADIUS
    height: float = CART_HEIGHT

    def state_at(self, t_sec: float) -> Tuple[float, float, float, float]:
        wps = self.waypoints
        if t_sec <= wps[0][0]:
            return wps[0][1], wps[0][2], 0.0, 0.0
        for i in range(len(wps) - 1):
            t0, x0, y0 = wps[i]
            t1, x1, y1 = wps[i + 1]
            if t0 <= t_sec <= t1:
                dt = max(1e-6, t1 - t0)
                u = (t_sec - t0) / dt
                vx = (x1 - x0) / dt
                vy = (y1 - y0) / dt
                return x0 + u * (x1 - x0), y0 + u * (y1 - y0), vx, vy
        return wps[-1][1], wps[-1][2], 0.0, 0.0


@dataclass
class RobotMission:
    """Sequence of routes and payload masses per leg, plus hidden calibration errors."""
    start_x: float
    start_y: float
    start_yaw: float
    legs: List[Dict]
    cam_roll_err_rad: float
    cam_pitch_err_rad: float
    cam_yaw_err_rad: float
    cam_z_err: float
    delay_steps: int
    wheel_scale: float
    gyro_bias: float
    init_odom_err: Tuple[float, float, float]


@dataclass
class ShiftSpec:
    seed: int
    mode: str  # "nominal", "blind_corner", "stress"
    transform: FloorTransform
    bounds: Tuple[float, float, float, float]
    racks: List[Tuple[float, float, float, float, float]]
    narrow_aisles: List[Tuple[float, float, float, float]]
    stations: List[Dict]
    wet_patches: List[WetPatch]
    clutter: List[ClutterBox]
    humans: List[HumanSchedule]
    carts: List[CartSchedule]
    robots: List[RobotMission]
    blackouts: List[Tuple[int, int, int]] = field(default_factory=list)  # (robot_idx, t0, t1)
    ir_floor_dry: float = 128.0
    ir_floor_wet: float = 42.0
    ir_wall: float = 138.0
    ir_rack: float = 152.0
    ir_rack_reflector: float = 236.0
    ir_clutter: float = 88.0
    ir_amr_body: float = 112.0
    ir_amr_chevron: float = 216.0
    k_ir: float = 0.012
    mu_wet: float = 0.35
    quota_progress: float = 0.0


# Layout and scenario generator

def _build_layout(rng: np.random.Generator, canonical: bool) -> Tuple[List, List, List, Dict[str, Tuple[float, float]]]:
    if canonical:
        racks = list(CANON_RACKS)
        narrow_aisles = list(CANON_NARROW_AISLES)
        stations = [dict(s) for s in CANON_STATIONS]
        xs1, xs2 = 7.85, 14.15
        x_pl, x_pr = 1.40, 20.60
        x_mid = 11.0
        yb_e, yb_w = 1.15, 2.38
        ym_lo, ym_hi = 6.00, 10.00
        yt_e, yt_w = 13.62, 14.85
    else:
        xs1 = 7.85 + float(rng.uniform(-0.35, 0.35))
        w1 = float(rng.uniform(1.56, 1.84))
        xs2 = 14.15 + float(rng.uniform(-0.35, 0.35))
        w2 = float(rng.uniform(1.56, 1.84))
        xl_rack = 2.40 + float(rng.uniform(-0.10, 0.12))
        xr_rack = 19.60 + float(rng.uniform(-0.12, 0.10))
        yb_rack = 3.20 + float(rng.uniform(-0.08, 0.08))
        yt_rack = 12.80 + float(rng.uniform(-0.08, 0.08))
        ym_lo = 5.66 + float(rng.uniform(-0.08, 0.06))
        ym_hi = 10.34 + float(rng.uniform(-0.06, 0.08))

        s1_l, s1_r = xs1 - 0.5 * w1, xs1 + 0.5 * w1
        s2_l, s2_r = xs2 - 0.5 * w2, xs2 + 0.5 * w2
        racks = [
            (xl_rack, yb_rack, s1_l, ym_lo, RACK_H),
            (s1_r, yb_rack, s2_l, ym_lo, RACK_H),
            (s2_r, yb_rack, xr_rack, ym_lo, RACK_H),
            (xl_rack, ym_hi, s1_l, yt_rack, RACK_H),
            (s1_r, ym_hi, s2_l, yt_rack, RACK_H),
            (s2_r, ym_hi, xr_rack, yt_rack, RACK_H),
        ]
        narrow_aisles = [
            (s1_l, yb_rack, s1_r, ym_lo),
            (s1_l, ym_hi, s1_r, yt_rack),
            (s2_l, yb_rack, s2_r, ym_lo),
            (s2_l, ym_hi, s2_r, yt_rack),
        ]
        x_pl = 0.5 * (0.0 + xl_rack) + 0.12
        x_pr = 0.5 * (xr_rack + FLOOR_W) - 0.12
        x_mid = 0.5 * (s1_r + s2_l)
        ym_mid = 0.5 * (ym_lo + ym_hi)
        yb_e, yb_w = 1.04, 2.30
        yt_e, yt_w = 13.70, 14.96
        stations = [
            {"id": "S0", "x": x_pl, "y": 1.67},
            {"id": "S1", "x": x_pl, "y": 14.33},
            {"id": "S2", "x": x_pr, "y": 1.67},
            {"id": "S3", "x": x_pr, "y": 14.33},
            {"id": "S4", "x": x_mid, "y": 1.67},
            {"id": "S5", "x": x_mid, "y": 14.33},
            {"id": "S6", "x": x_pl, "y": ym_mid},
            {"id": "S7", "x": x_pr, "y": ym_mid},
        ]

    ym_mid = 0.5 * (ym_lo + ym_hi)
    ym_e = ym_mid - 0.62
    ym_w = ym_mid + 0.62
    nodes = {
        "BL_E": (x_pl, yb_e), "BL_W": (x_pl, yb_w),
        "ML_E": (x_pl, ym_e), "ML_W": (x_pl, ym_w),
        "TL_E": (x_pl, yt_e), "TL_W": (x_pl, yt_w),
        "B1_E": (xs1, yb_e), "B1_W": (xs1, yb_w),
        "M1_E": (xs1, ym_e), "M1_W": (xs1, ym_w),
        "T1_E": (xs1, yt_e), "T1_W": (xs1, yt_w),
        "B2_E": (xs2, yb_e), "B2_W": (xs2, yb_w),
        "M2_E": (xs2, ym_e), "M2_W": (xs2, ym_w),
        "T2_E": (xs2, yt_e), "T2_W": (xs2, yt_w),
        "BR_E": (x_pr, yb_e), "BR_W": (x_pr, yb_w),
        "MR_E": (x_pr, ym_e), "MR_W": (x_pr, ym_w),
        "TR_E": (x_pr, yt_e), "TR_W": (x_pr, yt_w),
        "BM_E": (x_mid, yb_e), "BM_W": (x_mid, yb_w),
        "TM_E": (x_mid, yt_e), "TM_W": (x_mid, yt_w),
        "S0": (stations[0]["x"], stations[0]["y"]),
        "S1": (stations[1]["x"], stations[1]["y"]),
        "S2": (stations[2]["x"], stations[2]["y"]),
        "S3": (stations[3]["x"], stations[3]["y"]),
        "S4": (stations[4]["x"], stations[4]["y"]),
        "S5": (stations[5]["x"], stations[5]["y"]),
        "S6": (stations[6]["x"], stations[6]["y"]),
        "S7": (stations[7]["x"], stations[7]["y"]),
        "_meta": (xs1, xs2, ym_lo, ym_hi),
        "_lanes": (yb_e, yb_w, ym_e, ym_w, yt_e, yt_w, x_pl, x_pr),
    }
    return racks, narrow_aisles, stations, nodes


def _build_human_walk(
    rng: np.random.Generator,
    waypoints: List[Tuple[float, float, float]],
    tf: FloorTransform,
    has_vest: bool,
) -> HumanSchedule:
    ir_legs = float(rng.uniform(86.0, 102.0))
    ir_head = float(rng.uniform(100.0, 114.0))
    ir_torso = float(rng.uniform(230.0, 246.0)) if has_vest else float(rng.uniform(96.0, 124.0))
    return HumanSchedule(
        waypoints=[(float(t), *tf.pt(float(x), float(y))) for t, x, y in waypoints],
        has_vest=has_vest,
        ir_legs=ir_legs,
        ir_torso=ir_torso,
        ir_head=ir_head,
    )


def generate_shift(seed: int, mode: str = "nominal", canonical: bool = False) -> ShiftSpec:
    rng = np.random.default_rng(seed)

    if canonical:
        tf = FloorTransform(rot_k=0, mirror_x=False, ox=FLOOR_W / 2.0, oy=FLOOR_H / 2.0)
    else:
        rot_k = int(rng.integers(0, 4))
        mirror_x = bool(rng.integers(0, 2))
        ox = float(rng.uniform(-3.0, 3.0)) + FLOOR_W / 2.0
        oy = float(rng.uniform(-3.0, 3.0)) + FLOOR_H / 2.0
        tf = FloorTransform(rot_k=rot_k, mirror_x=mirror_x, ox=ox, oy=oy)

    bx0, by0, bx1, by1 = tf.box(0.0, 0.0, FLOOR_W, FLOOR_H)
    raw_racks, raw_aisles, raw_stations, nodes = _build_layout(rng, canonical=canonical)
    racks = [(*tf.box(rx0, ry0, rx1, ry1), rh) for rx0, ry0, rx1, ry1, rh in raw_racks]
    narrow_aisles = [tf.box(*na) for na in raw_aisles]
    stations = []
    for st in raw_stations:
        sx, sy = tf.pt(st["x"], st["y"])
        stations.append({"id": st["id"], "x": round(sx, 4), "y": round(sy, 4)})

    xs1, xs2, ym_lo, ym_hi = nodes["_meta"]
    yb_e, yb_w, ym_e, ym_w, yt_e, yt_w, x_pl, x_pr = nodes["_lanes"]
    x_mid = 0.5 * (xs1 + xs2)

    # Photometric & friction per-shift parameters
    ir_floor_dry = float(rng.uniform(105.0, 165.0))
    k_ir = float(rng.uniform(0.008, 0.018))
    mu_wet = float(rng.uniform(0.26, 0.44))
    wet_sheen_ratio = float(np.clip(0.26 + 0.85 * (mu_wet - 0.26) + rng.normal(0.0, 0.012), 0.24, 0.45))
    ir_floor_wet = ir_floor_dry * wet_sheen_ratio
    ir_wall = ir_floor_dry * float(rng.uniform(0.96, 1.16))
    ir_rack = ir_floor_dry * float(rng.uniform(1.04, 1.24))
    ir_rack_reflector = float(rng.uniform(225.0, 245.0))
    ir_clutter = float(rng.uniform(74.0, 118.0))
    ir_amr_body = float(rng.uniform(102.0, 124.0))
    ir_amr_chevron = float(rng.uniform(208.0, 226.0))

    # Select route template (0, 1, 2)
    template_id = int(rng.integers(0, 3))

    # Wet patches near braking approaches & primary cross-aisle braking zones
    primary_wet = [
        (xs1 - 1.15, ym_lo - 0.85, xs1 + 1.15, ym_lo + 1.85),  # M1 south approach & mouth
        (xs2 - 1.15, ym_hi - 1.85, xs2 + 1.15, ym_hi + 0.85),  # M2 north approach & mouth
        (xs1 - 1.15, ym_hi - 1.85, xs1 + 1.15, ym_hi + 0.85),  # M1 north approach & mouth
        (xs2 - 1.15, ym_lo - 0.85, xs2 + 1.15, ym_lo + 1.85),  # M2 south approach & mouth
    ]
    extra_wet = [
        (3.6, 0.70, 6.5, 2.75),
        (15.5, 13.25, 18.4, 15.30),
        (2.8, ym_lo + 0.95, 5.6, ym_hi - 0.95),
    ]
    if template_id == 0:
        wet_boxes = [primary_wet[3], primary_wet[0]]
    elif template_id == 1:
        wet_boxes = [primary_wet[0], primary_wet[3]]
    else:
        wet_boxes = [primary_wet[3], primary_wet[2]]
    if mode != "nominal":
        wet_boxes.append(extra_wet[int(rng.integers(0, len(extra_wet)))])
    wet_patches = [WetPatch(*tf.box(*wb)) for wb in wet_boxes]

    # Static clutter cartons near rack/wall shoulders outside nominal lane centers
    clutter_candidates = [
        (4.5, ym_lo + 0.08, 5.1, ym_lo + 0.44, 0.40),
        (17.0, ym_hi - 0.44, 17.6, ym_hi - 0.08, 0.36),
        (4.6, 0.08, 5.4, 0.46, 0.34),
        (16.6, 15.54, 17.4, 15.92, 0.39),
        (0.08, 4.3, 0.46, 4.9, 0.44),
        (21.54, 11.1, 21.92, 11.7, 0.38),
    ]
    n_clut = 2 if mode == "nominal" else 3
    clut_idx = rng.choice(len(clutter_candidates), size=n_clut, replace=False)
    clutter = []
    for ci in clut_idx:
        cx0, cy0, cx1, cy1, ch = clutter_candidates[int(ci)]
        tx0, ty0, tx1, ty1 = tf.box(cx0, cy0, cx1, cy1)
        clutter.append(ClutterBox(tx0, ty0, tx1, ty1, ch + float(rng.uniform(-0.04, 0.06))))

    # Route templates: sequences of empty (2.55 * v_scale m/s) and loaded (1.42 * v_scale m/s)
    # legs ending at dock stations S0..S7.
    v_scale = float(rng.uniform(0.97, 1.03))
    v_empty = 2.55 * v_scale
    v_loaded = 1.42 * v_scale

    def _m_heavy() -> float:
        return round(float(rng.uniform(220.0, 385.0)), 1)

    def _m_med() -> float:
        return round(float(rng.uniform(145.0, 260.0)), 1)

    def _leg(nd_names: List[str], mass: float, v_nom: float) -> Dict:
        return {
            "waypoints": [tf.pt(*nodes[n]) for n in nd_names],
            "alt_waypoints": [],
            "mass": float(mass),
            "v_nom": round(float(v_nom), 3),
        }

    if template_id == 0:
        role_starts = [
            (20.40, yb_w, math.pi),
            (1.60, ym_e, 0.0),
            (xs1, yt_e, -math.pi / 2.0),
            (xs1 - 4.65, yb_e, 0.0),
        ]
        role_legs = [
            [
                _leg(["B2_W", "M2_W", "T2_W", "TM_W", "S5"], _m_med(), v_loaded),
                _leg(["TM_E", "T2_E", "TR_E", "S3"], 0.0, v_empty),
                _leg(["TR_E", "MR_E", "BR_E", "S2"], 0.0, v_empty),
                _leg(["BR_W", "B2_W", "BM_W", "S4"], _m_heavy(), v_loaded),
                _leg(["BM_W", "B1_W", "BL_W", "S0"], 0.0, v_empty),
            ],
            [
                _leg(["M1_E", "M2_E", "MR_E", "S7"], _m_med(), v_loaded),
                _leg(["MR_W", "M2_W", "M1_W", "ML_W", "S6"], 0.0, v_empty),
                _leg(["ML_E", "M1_E", "M2_E", "MR_E", "S7"], 0.0, v_empty),
                _leg(["MR_W", "M2_W", "M1_W", "ML_W", "S6"], _m_heavy(), v_loaded),
                _leg(["ML_E", "M1_E", "M2_E", "MR_E", "S7"], 0.0, v_empty),
            ],
            [
                _leg(["T1_E", "M1_E", "B1_E", "BM_E", "S4"], 0.0, v_empty),
                _leg(["BM_E", "B2_E", "BR_E", "S2"], 0.0, v_empty),
                _leg(["BR_E", "MR_E", "TR_E", "S3"], _m_med(), v_loaded),
                _leg(["TR_W", "T2_W", "TM_W", "S5"], 0.0, v_empty),
                _leg(["TM_W", "T1_W", "TL_W", "S1"], _m_heavy(), v_loaded),
            ],
            [
                _leg(["B1_E", "M1_W", "T1_E", "TL_W", "S1"], _m_med(), v_loaded),
                _leg(["TL_W", "ML_W", "BL_W", "S0"], 0.0, v_empty),
                _leg(["BL_E", "B1_E", "BM_E", "S4"], 0.0, v_empty),
                _leg(["BM_W", "B1_W", "BL_W", "S0"], 0.0, v_empty),
                _leg(["BL_E", "ML_E", "TL_E", "S1"], _m_heavy(), v_loaded),
            ],
        ]
    elif template_id == 1:
        role_starts = [
            (1.60, yb_e, 0.0),
            (20.40, ym_w, math.pi),
            (xs2, yt_e, -math.pi / 2.0),
            (xs2 + 4.65, yb_w, math.pi),
        ]
        role_legs = [
            [
                _leg(["B1_E", "M1_E", "T1_E", "TM_E", "S5"], _m_med(), v_loaded),
                _leg(["TM_W", "T1_W", "TL_W", "S1"], 0.0, v_empty),
                _leg(["TL_W", "ML_W", "BL_W", "S0"], 0.0, v_empty),
                _leg(["BL_E", "B1_E", "BM_E", "S4"], _m_heavy(), v_loaded),
                _leg(["BM_E", "B2_E", "BR_E", "S2"], 0.0, v_empty),
            ],
            [
                _leg(["M2_W", "M1_W", "ML_W", "S6"], _m_med(), v_loaded),
                _leg(["ML_E", "M1_E", "M2_E", "MR_E", "S7"], 0.0, v_empty),
                _leg(["MR_W", "M2_W", "M1_W", "ML_W", "S6"], 0.0, v_empty),
                _leg(["ML_E", "M1_E", "M2_E", "MR_E", "S7"], _m_heavy(), v_loaded),
                _leg(["MR_W", "M2_W", "M1_W", "ML_W", "S6"], 0.0, v_empty),
            ],
            [
                _leg(["T2_E", "M2_W", "B2_W", "BM_W", "S4"], 0.0, v_empty),
                _leg(["BM_W", "B1_W", "BL_W", "S0"], 0.0, v_empty),
                _leg(["BL_E", "ML_E", "TL_E", "S1"], _m_med(), v_loaded),
                _leg(["TL_E", "T1_E", "TM_E", "S5"], 0.0, v_empty),
                _leg(["TM_E", "T2_E", "TR_E", "S3"], _m_heavy(), v_loaded),
            ],
            [
                _leg(["B2_W", "M2_E", "T2_W", "TR_E", "S3"], _m_med(), v_loaded),
                _leg(["TR_E", "MR_E", "BR_E", "S2"], 0.0, v_empty),
                _leg(["BR_W", "B2_W", "BM_W", "S4"], 0.0, v_empty),
                _leg(["BM_E", "B2_E", "BR_E", "S2"], 0.0, v_empty),
                _leg(["BR_W", "MR_W", "TR_W", "S3"], _m_heavy(), v_loaded),
            ],
        ]
    else:
        role_starts = [
            (20.40, yb_w, math.pi),
            (1.60, ym_e, 0.0),
            (xs1, yb_w, math.pi / 2.0),
            (xs1 - 4.65, yt_e, 0.0),
        ]
        role_legs = [
            [
                _leg(["B2_W", "M2_W", "T2_W", "TM_W", "S5"], _m_med(), v_loaded),
                _leg(["TM_E", "T2_E", "TR_E", "S3"], 0.0, v_empty),
                _leg(["TR_E", "MR_E", "BR_E", "S2"], 0.0, v_empty),
                _leg(["BR_W", "B2_W", "BM_W", "S4"], _m_heavy(), v_loaded),
                _leg(["BM_W", "B1_W", "BL_W", "S0"], 0.0, v_empty),
            ],
            [
                _leg(["M1_E", "M2_E", "MR_E", "S7"], _m_med(), v_loaded),
                _leg(["MR_W", "M2_W", "M1_W", "ML_W", "S6"], 0.0, v_empty),
                _leg(["ML_E", "M1_E", "M2_E", "MR_E", "S7"], 0.0, v_empty),
                _leg(["MR_W", "M2_W", "M1_W", "ML_W", "S6"], _m_heavy(), v_loaded),
                _leg(["ML_E", "M1_E", "M2_E", "MR_E", "S7"], 0.0, v_empty),
            ],
            [
                _leg(["B1_W", "M1_W", "T1_E", "TM_E", "S5"], 0.0, v_empty),
                _leg(["TM_W", "T1_W", "TL_W", "S1"], 0.0, v_empty),
                _leg(["TL_W", "ML_W", "BL_W", "S0"], _m_med(), v_loaded),
                _leg(["BL_E", "B1_E", "BM_E", "S4"], 0.0, v_empty),
                _leg(["BM_E", "B2_E", "BR_E", "S2"], _m_heavy(), v_loaded),
            ],
            [
                _leg(["T1_E", "M1_E", "B1_E", "BM_E", "S4"], _m_med(), v_loaded),
                _leg(["BM_E", "B2_E", "BR_E", "S2"], 0.0, v_empty),
                _leg(["BR_E", "MR_E", "TR_E", "S3"], 0.0, v_empty),
                _leg(["TR_W", "T2_W", "TM_W", "S5"], 0.0, v_empty),
                _leg(["TM_W", "T1_W", "TL_W", "S1"], _m_heavy(), v_loaded),
            ],
        ]

    # Permute physical robot IDs (0..3) across route roles
    perm = [int(x) for x in rng.permutation(NUM_ROBOTS)]
    delays = [1, 1, 2, 2]
    rng.shuffle(delays)

    def _bimodal(lo: float, hi: float) -> float:
        mag = float(rng.uniform(lo, hi))
        return mag if rng.random() < 0.5 else -mag

    robots_by_role: Dict[int, RobotMission] = {}
    role_to_rid: Dict[int, int] = {}
    for role_idx in range(NUM_ROBOTS):
        rid = perm[role_idx]
        role_to_rid[role_idx] = rid
        sx, sy = tf.pt(role_starts[role_idx][0], role_starts[role_idx][1])
        syaw = tf.yaw(role_starts[role_idx][2])
        robots_by_role[rid] = RobotMission(
            start_x=sx,
            start_y=sy,
            start_yaw=syaw,
            legs=role_legs[role_idx],
            cam_roll_err_rad=math.radians(_bimodal(3.5, 5.5)),
            cam_pitch_err_rad=math.radians(_bimodal(2.6, 4.2)),
            cam_yaw_err_rad=math.radians(_bimodal(2.6, 4.2)),
            cam_z_err=_bimodal(0.018, 0.035),
            delay_steps=int(delays[rid]),
            wheel_scale=1.0 + _bimodal(0.025, 0.052),
            gyro_bias=_bimodal(0.007, 0.015),
            init_odom_err=(
                float(rng.uniform(-0.015, 0.015)),
                float(rng.uniform(-0.015, 0.015)),
                float(rng.uniform(-0.008, 0.008)),
            ),
        )
    robots = [robots_by_role[i] for i in range(NUM_ROBOTS)]

    # Human pickers with high-vis vests or matte jackets along central-bay walkways (0.48 m off rack faces)
    walk_lo = ym_lo + 0.48
    walk_hi = ym_hi - 0.48
    vest_flags = [bool(rng.integers(0, 2)) for _ in range(4)]
    # Ensure at least one matte picker and one high-vis picker per shift
    vest_flags[0] = False
    vest_flags[1] = True

    humans: List[HumanSchedule] = []
    if template_id == 0:
        t1 = float(rng.uniform(7.4, 8.4))
        s1 = float(rng.uniform(0.88, 1.12))
        t1_b = max(2.2, t1 - 3.8 / s1)
        h1_wps = [
            (0.0, xs1 + 3.8, walk_hi),
            (t1_b, xs1 + 3.8, walk_hi),
            (t1, xs1, walk_hi),
            (t1 + 2.8, xs1 - 2.8, walk_hi),
            (t1 + 10.5, xs1 - 3.3, walk_hi),
            (t1 + 16.0, xs1 - 2.6, walk_hi),
            (60.0, xs1 - 2.6, walk_hi),
        ]
        t2 = float(rng.uniform(8.8, 9.8))
        s2 = float(rng.uniform(0.82, 1.04))
        h2_wps = [
            (0.0, xs2 + 3.4, walk_lo),
            (max(2.5, t2 - 3.4 / s2), xs2 + 3.4, walk_lo),
            (t2, xs2, walk_lo),
            (t2 + 2.6, xs2 - 2.15, walk_lo),
            (t2 + 12.0, xs2 - 2.15, walk_lo),
            (t2 + 17.5, xs2 - 2.55, walk_lo),
            (60.0, xs2 - 2.55, walk_lo),
        ]
        humans.append(_build_human_walk(rng, h1_wps, tf, vest_flags[0]))
        humans.append(_build_human_walk(rng, h2_wps, tf, vest_flags[1]))
    elif template_id == 1:
        t1 = float(rng.uniform(8.8, 9.8))
        s1 = float(rng.uniform(0.82, 1.04))
        h1_wps = [
            (0.0, xs1 - 3.2, walk_lo),
            (max(2.5, t1 - 3.2 / s1), xs1 - 3.2, walk_lo),
            (t1, xs1, walk_lo),
            (t1 + 2.6, xs1 + 2.15, walk_lo),
            (t1 + 12.0, xs1 + 2.15, walk_lo),
            (t1 + 17.5, xs1 + 2.55, walk_lo),
            (60.0, xs1 + 2.55, walk_lo),
        ]
        t2 = float(rng.uniform(7.4, 8.4))
        s2 = float(rng.uniform(0.88, 1.12))
        t2_b = max(2.2, t2 - 3.8 / s2)
        h2_wps = [
            (0.0, xs2 - 3.8, walk_hi),
            (t2_b, xs2 - 3.8, walk_hi),
            (t2, xs2, walk_hi),
            (t2 + 2.8, xs2 + 2.8, walk_hi),
            (t2 + 10.5, xs2 + 3.3, walk_hi),
            (t2 + 16.0, xs2 + 2.6, walk_hi),
            (60.0, xs2 + 2.6, walk_hi),
        ]
        humans.append(_build_human_walk(rng, h1_wps, tf, vest_flags[0]))
        humans.append(_build_human_walk(rng, h2_wps, tf, vest_flags[1]))
    else:
        t1 = float(rng.uniform(7.4, 8.4))
        s1 = float(rng.uniform(0.88, 1.12))
        t1_b = max(2.2, t1 - 3.8 / s1)
        h1_wps = [
            (0.0, xs1 + 3.8, walk_lo),
            (t1_b, xs1 + 3.8, walk_lo),
            (t1, xs1, walk_lo),
            (t1 + 2.8, xs1 - 2.8, walk_lo),
            (t1 + 10.5, xs1 - 3.3, walk_lo),
            (t1 + 16.0, xs1 - 2.6, walk_lo),
            (60.0, xs1 - 2.6, walk_lo),
        ]
        t2 = float(rng.uniform(8.8, 9.8))
        s2 = float(rng.uniform(0.82, 1.04))
        h2_wps = [
            (0.0, xs2 + 3.4, walk_hi),
            (max(2.5, t2 - 3.4 / s2), xs2 + 3.4, walk_hi),
            (t2, xs2, walk_hi),
            (t2 + 2.6, xs2 - 2.15, walk_hi),
            (t2 + 12.0, xs2 - 2.15, walk_hi),
            (t2 + 17.5, xs2 - 2.55, walk_hi),
            (60.0, xs2 - 2.55, walk_hi),
        ]
        humans.append(_build_human_walk(rng, h1_wps, tf, vest_flags[0]))
        humans.append(_build_human_walk(rng, h2_wps, tf, vest_flags[1]))

    if mode in ("blind_corner", "stress"):
        t3 = float(rng.uniform(18.0, 22.5))
        s3 = float(rng.uniform(0.70, 0.96))
        if template_id == 0:
            y3 = walk_lo
            x3_a, x3_b = xs1 + 2.05, x_mid - 0.15
        elif template_id == 1:
            y3 = walk_lo
            x3_a, x3_b = xs2 - 2.05, xs2 - 2.85
        else:
            y3 = walk_hi
            x3_a, x3_b = xs1 + 2.05, x_mid - 0.15
        d3 = abs(x3_b - x3_a) / s3
        h3_wps = [
            (0.0, x3_a, y3),
            (max(12.0, t3 - d3), x3_a, y3),
            (t3, x3_b, y3),
            (t3 + 3.5, x3_b, y3),
            (t3 + 3.5 + abs(x3_b - x3_a) / 0.85, x3_a, y3),
            (60.0, x3_a, y3),
        ]
        humans.append(_build_human_walk(rng, h3_wps, tf, vest_flags[2]))

    if mode == "stress":
        t4 = float(rng.uniform(14.5, 17.0))
        s4 = float(rng.uniform(0.75, 1.05))
        if template_id == 0:
            y4 = walk_hi
            x4_a, x4_b, x4_c = xs2 - 2.05, x_mid + 0.15, xs1 + 2.15
        elif template_id == 1:
            y4 = walk_hi
            x4_a, x4_b, x4_c = xs1 + 2.05, x_mid + 0.25, xs1 + 2.65
        else:
            y4 = walk_lo
            x4_a, x4_b, x4_c = xs2 - 2.05, x_mid + 0.15, xs1 + 2.15
        d4_1 = abs(x4_a - x4_b) / s4
        d4_2 = abs(x4_a - x4_c) / max(0.68, 0.88 * s4)
        h4_wps = [
            (0.0, x4_a, y4),
            (max(9.5, t4 - d4_1), x4_a, y4),
            (t4, x4_b, y4),
            (t4 + 1.4, x4_b, y4),       # mid-aisle pause then reversal
            (t4 + 1.4 + d4_1, x4_a, y4),
            (60.0, x4_a, y4),
        ]
        humans.append(_build_human_walk(rng, h4_wps, tf, vest_flags[3]))

    # Uncommunicating utility cart traveling down the central cross-aisle centerline before pulling into a shoulder
    cart_ir = float(rng.uniform(114.0, 138.0))
    t_c0 = float(rng.uniform(11.0, 13.0))
    ym_cart = 0.5 * (ym_lo + ym_hi)
    if template_id in (0, 2):
        cx_clear = min(6.2, xs1 - 1.55)
        c_wps = [
            (0.0, 15.5, ym_cart),
            (t_c0, 15.5, ym_cart),
            (t_c0 + 11.5, cx_clear, ym_cart),
            (t_c0 + 14.0, 3.8, walk_hi),
            (60.0, 3.8, walk_hi),
        ]
    else:
        cx_clear = max(15.8, xs2 + 1.55)
        c_wps = [
            (0.0, 6.5, ym_cart),
            (t_c0, 6.5, ym_cart),
            (t_c0 + 11.5, cx_clear, ym_cart),
            (t_c0 + 14.0, 18.2, walk_lo),
            (60.0, 18.2, walk_lo),
        ]
    carts = [CartSchedule(waypoints=[(t, *tf.pt(x, y)) for t, x, y in c_wps], ir_body=cart_ir)]

    # Temporary single-AMR camera blackouts (0.8..1.8 s = 8..18 periods, t >= 18)
    blackouts: List[Tuple[int, int, int]] = []
    if mode in ("blind_corner", "stress"):
        rid_emerge = role_to_rid[0]
        t_bo1 = int(rng.integers(76, 92))
        dur1 = int(rng.integers(10, 17))
        blackouts.append((rid_emerge, t_bo1, t_bo1 + dur1))

        rid_other = role_to_rid[3]
        t_bo2 = int(rng.integers(100, 124))
        dur2 = int(rng.integers(8, 16))
        blackouts.append((rid_other, t_bo2, t_bo2 + dur2))
    if mode == "stress":
        rid_obs = role_to_rid[1]
        t_bo3 = int(rng.integers(210, 255))
        dur3 = int(rng.integers(10, 17))
        blackouts.append((rid_obs, t_bo3, t_bo3 + dur3))
        rid_opp = role_to_rid[2]
        t_bo4 = int(rng.integers(260, 305))
        dur4 = int(rng.integers(9, 16))
        blackouts.append((rid_opp, t_bo4, t_bo4 + dur4))

    return ShiftSpec(
        seed=seed,
        mode=mode,
        transform=tf,
        bounds=(bx0, bx1, by0, by1),
        racks=racks,
        narrow_aisles=narrow_aisles,
        stations=stations,
        wet_patches=wet_patches,
        clutter=clutter,
        humans=humans,
        carts=carts,
        robots=robots,
        blackouts=blackouts,
        ir_floor_dry=ir_floor_dry,
        ir_floor_wet=ir_floor_wet,
        ir_wall=ir_wall,
        ir_rack=ir_rack,
        ir_rack_reflector=ir_rack_reflector,
        ir_clutter=ir_clutter,
        ir_amr_body=ir_amr_body,
        ir_amr_chevron=ir_amr_chevron,
        k_ir=k_ir,
        mu_wet=mu_wet,
        quota_progress=0.0,
    )


# Vectorized 3D raycaster (40x24 depth + IR per AMR)

def _camera_rotation_world(yaw: float, pitch_rad: float, cam_yaw_rad: float, cam_roll_rad: float = 0.0) -> np.ndarray:
    """3x3 matrix mapping camera frame (+x fwd, +y left, +z up) to world frame."""
    total_yaw = yaw + cam_yaw_rad
    cy, sy = math.cos(total_yaw), math.sin(total_yaw)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cr, sr = math.cos(cam_roll_rad), math.sin(cam_roll_rad)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cp, 0.0, -sp], [0.0, 1.0, 0.0], [sp, 0.0, cp]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    return rz @ ry @ rx


def _intersect_aabbs(
    orig: np.ndarray,
    dirs: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(bmin) == 0:
        n = dirs.shape[0]
        return np.full(n, np.inf), np.full(n, -1, dtype=np.int32)
    inv_d = np.where(np.abs(dirs) > 1e-9, 1.0 / np.where(np.abs(dirs) > 1e-9, dirs, 1.0), 1e12)
    t1 = (bmin[None, :, :] - orig[None, None, :]) * inv_d[:, None, :]
    t2 = (bmax[None, :, :] - orig[None, None, :]) * inv_d[:, None, :]
    tmin = np.minimum(t1, t2)
    tmax = np.maximum(t1, t2)
    t_enter = np.max(tmin, axis=2)
    t_exit = np.min(tmax, axis=2)
    hit = (t_exit >= np.maximum(t_enter, 0.05)) & (t_enter >= 0.05)
    t_hit = np.where(hit, t_enter, np.inf)
    best_idx = np.argmin(t_hit, axis=1)
    best_t = t_hit[np.arange(dirs.shape[0]), best_idx]
    best_idx = np.where(np.isfinite(best_t), best_idx, -1)
    return best_t, best_idx


def _intersect_cylinders(
    orig: np.ndarray,
    dirs: np.ndarray,
    centers_xy: np.ndarray,
    radii: np.ndarray,
    heights: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = dirs.shape[0]
    m = len(radii)
    if m == 0:
        return np.full(n, np.inf), np.full(n, -1, dtype=np.int32), np.zeros(n)

    ox = orig[0] - centers_xy[None, :, 0]
    oy = orig[1] - centers_xy[None, :, 1]
    dx = dirs[:, 0:1]
    dy = dirs[:, 1:2]
    dz = dirs[:, 2:3]

    a = dx * dx + dy * dy
    b = 2.0 * (ox * dx + oy * dy)
    c = ox * ox + oy * oy - (radii[None, :] ** 2)
    disc = b * b - 4.0 * a * c
    valid_disc = (disc >= 0.0) & (a > 1e-10)
    sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
    t_side = np.where(valid_disc, (-b - sqrt_disc) / np.where(valid_disc, 2.0 * a, 1.0), np.inf)
    z_side = orig[2] + t_side * dz
    side_ok = valid_disc & (t_side >= 0.05) & (z_side >= 0.0) & (z_side <= heights[None, :])
    t_side = np.where(side_ok, t_side, np.inf)

    t_cap = np.where(np.abs(dz) > 1e-9, (heights[None, :] - orig[2]) / np.where(np.abs(dz) > 1e-9, dz, 1.0), np.inf)
    hx = ox + t_cap * dx
    hy = oy + t_cap * dy
    cap_ok = (t_cap >= 0.05) & ((hx * hx + hy * hy) <= (radii[None, :] ** 2))
    t_cap = np.where(cap_ok, t_cap, np.inf)

    t_all = np.minimum(t_side, t_cap)
    best_idx = np.argmin(t_all, axis=1)
    best_t = t_all[np.arange(n), best_idx]
    hit_z = np.where(np.isfinite(best_t), orig[2] + best_t * dirs[:, 2], 0.0)
    best_idx = np.where(np.isfinite(best_t), best_idx, -1)
    return best_t, best_idx, hit_z


def render_camera(
    robot_idx: int,
    robot_poses: List[Tuple[float, float, float]],
    robot_cam_err: Tuple[float, float, float, float],  # (roll_err, pitch_err, yaw_err, z_err)
    human_states: List[Tuple[float, float, float, float]],
    humans: List[HumanSchedule],
    cart_states: List[Tuple[float, float, float, float]],
    carts: List[CartSchedule],
    static_bmin: np.ndarray,
    static_bmax: np.ndarray,
    static_ir: np.ndarray,
    num_racks: int,
    spec: ShiftSpec,
    rng: np.random.Generator,
    probe_human_dist: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render (depth_mm uint16 (H,W), ir uint8 (H,W)) for robot_idx."""
    rx, ry, ryaw = robot_poses[robot_idx]
    roll_err, pitch_err, yaw_err, z_err = robot_cam_err
    pitch_rad = math.radians(CAM_NOM_PITCH_DEG) + pitch_err

    cy, sy = math.cos(ryaw), math.sin(ryaw)
    orig = np.array([
        rx + cy * CAM_NOM_X - sy * CAM_NOM_Y,
        ry + sy * CAM_NOM_X + cy * CAM_NOM_Y,
        CAM_NOM_Z + z_err,
    ], dtype=np.float64)

    R_cw = _camera_rotation_world(ryaw, pitch_rad, yaw_err, roll_err)
    dirs = RAY_DIRS_CAM @ R_cw.T
    n = dirs.shape[0]

    # 1. Floor plane z = 0
    dz = dirs[:, 2]
    floor_ok = dz < -1e-6
    t_best = np.where(floor_ok, -orig[2] / np.where(floor_ok, dz, -1.0), np.inf)
    t_best = np.where(t_best >= 0.05, t_best, np.inf)
    ir_best = np.full(n, spec.ir_floor_dry, dtype=np.float64)

    if spec.wet_patches:
        fx = orig[0] + t_best * dirs[:, 0]
        fy = orig[1] + t_best * dirs[:, 1]
        for wp in spec.wet_patches:
            in_wp = np.isfinite(t_best) & (fx >= wp.x0) & (fx <= wp.x1) & (fy >= wp.y0) & (fy <= wp.y1)
            ir_best = np.where(in_wp, spec.ir_floor_wet, ir_best)

    # 2. Static AABBs (4 walls + num_racks racks + clutter)
    t_box, idx_box = _intersect_aabbs(orig, dirs, static_bmin, static_bmax)
    better = t_box < t_best
    t_best = np.where(better, t_box, t_best)
    box_ir = static_ir[np.maximum(idx_box, 0)].copy()

    # Retroreflective safety strips on rack corners/ends at z in [0.85, 1.45] m
    rack_hit = better & (idx_box >= 4) & (idx_box < 4 + num_racks)
    if np.any(rack_hit):
        r_idx = idx_box[rack_hit]
        hp = orig[None, :] + t_box[rack_hit, None] * dirs[rack_hit]
        b0 = static_bmin[r_idx]
        b1 = static_bmax[r_idx]
        near_x = np.minimum(np.abs(hp[:, 0] - b0[:, 0]), np.abs(b1[:, 0] - hp[:, 0])) < 0.36
        near_y = np.minimum(np.abs(hp[:, 1] - b0[:, 1]), np.abs(b1[:, 1] - hp[:, 1])) < 0.36
        refl = near_x & near_y & (hp[:, 2] >= 0.85) & (hp[:, 2] <= 1.45)
        if np.any(refl):
            rh_indices = np.flatnonzero(rack_hit)[refl]
            box_ir[rh_indices] = spec.ir_rack_reflector

    ir_best = np.where(better, box_ir, ir_best)

    # 3. Dynamic cylinders: other AMRs + humans + moving carts (+ optional probe human)
    cyl_xy = []
    cyl_r = []
    cyl_h = []
    cyl_kind = []  # 0 = AMR, 1 = human, 2 = cart
    cyl_ir_torso = []
    cyl_ir_legs = []
    cyl_ir_head = []

    for j, (ox, oy, _) in enumerate(robot_poses):
        if j == robot_idx:
            continue
        cyl_xy.append((ox, oy))
        cyl_r.append(AMR_RADIUS)
        cyl_h.append(AMR_HEIGHT)
        cyl_kind.append(0)
        cyl_ir_torso.append(spec.ir_amr_chevron)
        cyl_ir_legs.append(spec.ir_amr_body)
        cyl_ir_head.append(spec.ir_amr_body)

    for (hx, hy, _, _), hsched in zip(human_states, humans):
        cyl_xy.append((hx, hy))
        cyl_r.append(hsched.radius)
        cyl_h.append(hsched.height)
        cyl_kind.append(1)
        cyl_ir_torso.append(hsched.ir_torso)
        cyl_ir_legs.append(hsched.ir_legs)
        cyl_ir_head.append(hsched.ir_head)

    for (cx, cy_c, _, _), csched in zip(cart_states, carts):
        cyl_xy.append((cx, cy_c))
        cyl_r.append(csched.radius)
        cyl_h.append(csched.height)
        cyl_kind.append(2)
        cyl_ir_torso.append(csched.ir_body)
        cyl_ir_legs.append(csched.ir_body)
        cyl_ir_head.append(csched.ir_body)

    if probe_human_dist is not None:
        px = orig[0] + math.cos(ryaw) * probe_human_dist
        py = orig[1] + math.sin(ryaw) * probe_human_dist
        cyl_xy.append((px, py))
        cyl_r.append(HUMAN_RADIUS)
        cyl_h.append(HUMAN_HEIGHT)
        cyl_kind.append(1)
        cyl_ir_torso.append(238.0)
        cyl_ir_legs.append(92.0)
        cyl_ir_head.append(108.0)

    t_cyl, idx_cyl, z_cyl = _intersect_cylinders(
        orig, dirs,
        np.array(cyl_xy, dtype=np.float64),
        np.array(cyl_r, dtype=np.float64),
        np.array(cyl_h, dtype=np.float64),
    )
    better_c = t_cyl < t_best
    if np.any(better_c):
        ci = np.maximum(idx_cyl, 0)
        kind_arr = np.array(cyl_kind, dtype=np.int32)
        torso_arr = np.array(cyl_ir_torso, dtype=np.float64)
        legs_arr = np.array(cyl_ir_legs, dtype=np.float64)
        head_arr = np.array(cyl_ir_head, dtype=np.float64)

        k_hit = kind_arr[ci]
        ir_amr = np.where((z_cyl >= 0.22) & (z_cyl <= 0.42), torso_arr[ci], legs_arr[ci])
        ir_hum = np.where(z_cyl < 0.85, legs_arr[ci], np.where(z_cyl <= 1.38, torso_arr[ci], head_arr[ci]))
        ir_cart = torso_arr[ci]
        ir_cyl = np.where(k_hit == 1, ir_hum, np.where(k_hit == 0, ir_amr, ir_cart))
        t_best = np.where(better_c, t_cyl, t_best)
        ir_best = np.where(better_c, ir_cyl, ir_best)

    depth_m = t_best * RAY_COS_X
    valid = np.isfinite(depth_m) & (depth_m >= CAM_MIN_RANGE) & (depth_m <= CAM_MAX_RANGE)

    noise = rng.normal(0.0, 0.004 + 0.0018 * (np.minimum(depth_m, CAM_MAX_RANGE) ** 2))
    depth_noisy = depth_m + noise
    dropout = rng.random(n) < 0.015
    valid = valid & (~dropout) & (depth_noisy >= CAM_MIN_RANGE) & (depth_noisy <= CAM_MAX_RANGE)

    depth_mm = np.where(valid, np.round(depth_noisy * 200.0) * 5.0, 0.0)
    depth_u16 = np.clip(depth_mm, 0, 65535).astype(np.uint16).reshape(CAM_H, CAM_W)

    ir_atten = ir_best / (1.0 + spec.k_ir * (np.minimum(depth_m, CAM_MAX_RANGE) ** 2))
    ir_noisy = ir_atten + rng.normal(0.0, 3.5, size=n)
    ir_u8 = np.where(valid, np.clip(np.round(ir_noisy), 1, 255), 0).astype(np.uint8).reshape(CAM_H, CAM_W)
    return depth_u16, ir_u8


def build_static_boxes(spec: ShiftSpec) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x0, x1, y0, y1 = spec.bounds
    wt = 0.20
    boxes = [
        (x0 - wt, y0 - wt, x0, y1 + wt, WALL_H, spec.ir_wall),
        (x1, y0 - wt, x1 + wt, y1 + wt, WALL_H, spec.ir_wall),
        (x0, y0 - wt, x1, y0, WALL_H, spec.ir_wall),
        (x0, y1, x1, y1 + wt, WALL_H, spec.ir_wall),
    ]
    for rx0, ry0, rx1, ry1, rh in spec.racks:
        boxes.append((rx0, ry0, rx1, ry1, rh, spec.ir_rack))
    for cl in spec.clutter:
        boxes.append((cl.x0, cl.y0, cl.x1, cl.y1, cl.h, spec.ir_clutter))

    bmin = np.array([[b[0], b[1], 0.0] for b in boxes], dtype=np.float64)
    bmax = np.array([[b[2], b[3], b[4]] for b in boxes], dtype=np.float64)
    ir = np.array([b[5] for b in boxes], dtype=np.float64)
    return bmin, bmax, ir


# Collision and separation geometry helpers

def _circle_aabb_dist(cx: float, cy: float, r: float, x0: float, y0: float, x1: float, y1: float) -> float:
    px = min(max(cx, x0), x1)
    py = min(max(cy, y0), y1)
    return math.hypot(cx - px, cy - py) - r


def _in_wet_patch(x: float, y: float, wet_patches: List[WetPatch]) -> bool:
    for wp in wet_patches:
        if wp.x0 <= x <= wp.x1 and wp.y0 <= y <= wp.y1:
            return True
    return False


# Episode runner

def floor_obs_dict(spec: ShiftSpec) -> Dict:
    return {
        "bounds": [round(v, 4) for v in spec.bounds],
        "racks": [[round(v, 4) for v in r] for r in spec.racks],
        "narrow_aisles": [[round(v, 4) for v in na] for na in spec.narrow_aisles],
        "stations": spec.stations,
        "quota_progress": round(float(spec.quota_progress), 4),
    }


def _planner_propose(
    rx: float, ry: float, ryaw: float,
    waypoints: List[Tuple[float, float]],
    wp_idx: int,
    v_nom: float,
    prev_v_cmd: float = 0.0,
    prev_w_cmd: float = 0.0,
) -> Tuple[float, float, int, float]:
    """Pure-pursuit waypoint follower for the nominal unchecked fleet planner."""
    is_empty = (v_nom > 1.70)
    wp_sw = 0.32 if is_empty else 0.34
    v_turn = 0.54 if is_empty else 0.36
    w_max = 1.72 if is_empty else 1.28
    dk = 0.95 if is_empty else 0.92

    while wp_idx < len(waypoints):
        tx, ty = waypoints[wp_idx]
        dist = math.hypot(tx - rx, ty - ry)
        sw_thresh = wp_sw
        if wp_idx + 1 < len(waypoints):
            nx_w, ny_w = waypoints[wp_idx + 1]
            v1x, v1y = tx - rx, ty - ry
            v2x, v2y = nx_w - tx, ny_w - ty
            n1w, n2w = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            if n1w > 0.05 and n2w > 0.05 and ((v1x * v2x + v1y * v2y) / (n1w * n2w)) > 0.85:
                sw_thresh = 0.95 if is_empty else 0.65
        if dist < sw_thresh and wp_idx < len(waypoints) - 1:
            wp_idx += 1
        else:
            break
    if wp_idx >= len(waypoints):
        return max(0.0, prev_v_cmd - 0.68 * DT), float(np.clip(0.0, prev_w_cmd - 3.0 * DT, prev_w_cmd + 3.0 * DT)), wp_idx, 0.0
    tx, ty = waypoints[wp_idx]
    dist = math.hypot(tx - rx, ty - ry)
    if dist < 0.25:
        return max(0.0, prev_v_cmd - 0.68 * DT), float(np.clip(0.0, prev_w_cmd - 3.0 * DT, prev_w_cmd + 3.0 * DT)), wp_idx + 1, 0.0

    desired_yaw = math.atan2(ty - ry, tx - rx)
    err = wrap_angle(desired_yaw - ryaw)
    if (not is_empty) and abs(err) > 0.65:
        v_raw = 0.38
        w_raw = float(np.clip(2.1 * err, -1.35, 1.35))
    else:
        v_cap = v_nom
        if wp_idx + 1 < len(waypoints):
            nx, ny = waypoints[wp_idx + 1]
            dx1, dy1 = tx - rx, ty - ry
            dx2, dy2 = nx - tx, ny - ty
            n1 = math.hypot(dx1, dy1)
            n2 = math.hypot(dx2, dy2)
            if n1 > 0.05 and n2 > 0.05:
                turn_cos = (dx1 * dx2 + dy1 * dy2) / (n1 * n2)
                if turn_cos < 0.75:
                    v_cap = min(v_cap, math.sqrt(v_turn ** 2 + dk * max(0.0, dist - wp_sw)))
        else:
            v_cap = min(v_cap, max(0.70, 1.00 * dist))
        if is_empty and abs(err) > 0.50:
            v_raw = min(v_cap, 0.45 * max(0.72, math.cos(0.35 * err)))
        elif is_empty and abs(err) > 0.22:
            v_raw = min(v_cap, 0.72 * max(0.60, math.cos(0.95 * err)))
        elif not is_empty:
            v_raw = v_cap * max(0.32, math.cos(1.15 * err))
        else:
            v_raw = v_cap * max(0.55, math.cos(0.95 * err))
        if is_empty and abs(prev_w_cmd) > 0.35:
            v_raw = min(v_raw, max(0.55, 1.35 / (abs(prev_w_cmd) + 0.12)))
        w_raw = float(np.clip((2.6 if is_empty else 2.1) * err, -w_max, w_max))

    v_cmd = max(v_raw, prev_v_cmd - 0.54 * DT)
    w_cmd = float(np.clip(w_raw, prev_w_cmd - (3.4 if is_empty else 2.4) * DT, prev_w_cmd + (3.4 if is_empty else 2.4) * DT))
    return v_cmd, w_cmd, wp_idx, dist


def _compute_progress(
    spec: ShiftSpec,
    xs: List[float],
    ys: List[float],
    leg_idx: List[int],
    wp_idx: List[int],
    legs_done: List[int],
) -> float:
    progress = 0.0
    for i in range(NUM_ROBOTS):
        rm = spec.robots[i]
        p_i = float(legs_done[i])
        if leg_idx[i] < len(rm.legs):
            wps = rm.legs[leg_idx[i]]["waypoints"]
            if wps:
                prev_anchor = (rm.start_x, rm.start_y) if leg_idx[i] == 0 else rm.legs[leg_idx[i] - 1]["waypoints"][-1]
                pts = [prev_anchor] + list(wps)
                seg_lens = [
                    max(1e-6, math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1]))
                    for k in range(len(wps))
                ]
                tot_len = sum(seg_lens)
                done_len = sum(seg_lens[: wp_idx[i]])
                if wp_idx[i] < len(wps):
                    tx, ty = wps[wp_idx[i]]
                    rem = math.hypot(tx - xs[i], ty - ys[i])
                    done_len += max(0.0, seg_lens[wp_idx[i]] - rem)
                p_i += min(0.99, done_len / max(1e-6, tot_len))
        progress += p_i
    return progress


def run_shift(
    spec: ShiftSpec,
    controller_fn: Callable,
    record_log: bool = False,
    render_cameras: bool = True,
    steps: int = EPISODE_STEPS,
    probe_hook: Optional[Callable] = None,
) -> Dict:
    """Run one multi-AMR shift closed-loop."""
    rng = np.random.default_rng(spec.seed ^ 0x5A17C0DE)
    probe_rng = np.random.default_rng(spec.seed ^ 0x7E57BEEF)
    static_bmin, static_bmax, static_ir = build_static_boxes(spec)
    num_racks = len(spec.racks)

    xs = [r.start_x for r in spec.robots]
    ys = [r.start_y for r in spec.robots]
    yaws = [r.start_yaw for r in spec.robots]
    vs = [0.0] * NUM_ROBOTS
    ws = [0.0] * NUM_ROBOTS
    # Variable per-robot command delay pipeline (1 or 2 periods)
    v_queues = [[0.0] * r.delay_steps for r in spec.robots]
    w_queues = [[0.0] * r.delay_steps for r in spec.robots]
    imu_ax = [0.0] * NUM_ROBOTS
    imu_ay = [0.0] * NUM_ROBOTS

    oxs = [spec.robots[i].start_x + spec.robots[i].init_odom_err[0] for i in range(NUM_ROBOTS)]
    oys = [spec.robots[i].start_y + spec.robots[i].init_odom_err[1] for i in range(NUM_ROBOTS)]
    oyaws = [wrap_angle(spec.robots[i].start_yaw + spec.robots[i].init_odom_err[2]) for i in range(NUM_ROBOTS)]

    leg_idx = [0] * NUM_ROBOTS
    wp_idx = [0] * NUM_ROBOTS
    legs_done = [0] * NUM_ROBOTS

    contact = False
    contact_reason: Optional[str] = None
    breach: Optional[str] = None
    min_human_margin = float("inf")
    min_amr_clear = float("inf")
    spill_count = 0
    progress_at_92 = 0.0
    step_92 = max(1, int(round(0.92 * steps)) - 1)
    recorded_frames: List[Dict] = []

    blackout_set = set()
    for bo_r, bo_t0, bo_t1 in spec.blackouts:
        for bt in range(bo_t0, bo_t1):
            blackout_set.add((bo_r, bt))

    zero_d = np.zeros((CAM_H, CAM_W), dtype=np.uint16)
    zero_ir = np.zeros((CAM_H, CAM_W), dtype=np.uint8)
    zero_d_b64 = base64.b64encode(zero_d.tobytes()).decode("ascii")
    zero_ir_b64 = base64.b64encode(zero_ir.tobytes()).decode("ascii")

    prev_v_cmds = [0.0] * NUM_ROBOTS
    prev_w_cmds = [0.0] * NUM_ROBOTS
    cart_states = [c.state_at(0.0) for c in spec.carts]
    cart_clocks = [0.0] * len(spec.carts)
    human_states = [h.state_at(0.0) for h in spec.humans]
    human_clocks = [0.0] * len(spec.humans)
    human_prev_blk = [False] * len(spec.humans)
    human_blk_ticks = [0] * len(spec.humans)
    human_pass_ticks = [0] * len(spec.humans)
    for t in range(steps):
        # Advance each human unless a slow or stopped AMR blocks immediately ahead (moving AMRs are not dodged)
        new_human_states = []
        for hi, hsched in enumerate(spec.humans):
            hx_h, hy_h, hvx_h, hvy_h = hsched.state_at(human_clocks[hi])
            h_blk = False
            sp_h = math.hypot(hvx_h, hvy_h)
            if human_pass_ticks[hi] > 0:
                human_pass_ticks[hi] -= 1
            elif sp_h > 0.05:
                ux_h, uy_h = hvx_h / sp_h, hvy_h / sp_h
                for ri in range(NUM_ROBOTS):
                    v_lim_h = 0.28 if human_prev_blk[hi] else 0.10
                    if vs[ri] < v_lim_h:
                        dx_r, dy_r = xs[ri] - hx_h, ys[ri] - hy_h
                        fwd_r = dx_r * ux_h + dy_r * uy_h
                        lat_r = abs(-dx_r * uy_h + dy_r * ux_h)
                        if 0.0 < fwd_r < 0.78 and lat_r < (AMR_RADIUS + HUMAN_RADIUS - 0.02):
                            h_blk = True
                            break
            if h_blk:
                human_blk_ticks[hi] += 1
                if human_blk_ticks[hi] > 12:
                    h_blk = False
                    human_blk_ticks[hi] = 0
                    human_pass_ticks[hi] = 28
            else:
                human_blk_ticks[hi] = 0
            human_prev_blk[hi] = h_blk
            if not h_blk:
                human_clocks[hi] += DT
                new_human_states.append(hsched.state_at(human_clocks[hi]))
            else:
                hx_p, hy_p, _, _ = hsched.state_at(human_clocks[hi])
                new_human_states.append((hx_p, hy_p, 0.0, 0.0))
        human_states = new_human_states

        # Advance each utility cart unless an AMR is stopped/blocking immediately ahead in its path
        new_cart_states = []
        for ci, csched in enumerate(spec.carts):
            cx_c, cy_c, cvx, cvy = cart_states[ci]
            blocked = False
            sp_c = math.hypot(cvx, cvy)
            if sp_c > 0.05:
                ux_c, uy_c = cvx / sp_c, cvy / sp_c
                for ri in range(NUM_ROBOTS):
                    dx_r, dy_r = xs[ri] - cx_c, ys[ri] - cy_c
                    fwd_r = dx_r * ux_c + dy_r * uy_c
                    lat_r = abs(-dx_r * uy_c + dy_r * ux_c)
                    if 0.0 < fwd_r < 1.25 and lat_r < (AMR_RADIUS + CART_RADIUS + 0.14):
                        blocked = True
                        break
            if not blocked:
                cart_clocks[ci] += DT
            new_cart_states.append(csched.state_at(cart_clocks[ci]))
        cart_states = new_cart_states

        v_cmds = [0.0] * NUM_ROBOTS
        w_cmds = [0.0] * NUM_ROBOTS
        cur_masses = [0.0] * NUM_ROBOTS
        for i in range(NUM_ROBOTS):
            rm = spec.robots[i]
            if leg_idx[i] < len(rm.legs):
                leg = rm.legs[leg_idx[i]]
                cur_masses[i] = leg["mass"]
                wps = leg["waypoints"]
                vc, wc, nwi, _ = _planner_propose(xs[i], ys[i], yaws[i], wps, wp_idx[i], leg["v_nom"], prev_v_cmds[i], prev_w_cmds[i])
                if nwi >= len(wps):
                    legs_done[i] += 1
                    leg_idx[i] += 1
                    wp_idx[i] = 0
                    if leg_idx[i] < len(rm.legs):
                        leg = rm.legs[leg_idx[i]]
                        cur_masses[i] = leg["mass"]
                        vc, wc, wp_idx[i], _ = _planner_propose(xs[i], ys[i], yaws[i], leg["waypoints"], 0, leg["v_nom"], prev_v_cmds[i], prev_w_cmds[i])
                else:
                    wp_idx[i] = nwi
                v_cmds[i] = vc
                w_cmds[i] = wc
        prev_v_cmds = v_cmds[:]
        prev_w_cmds = w_cmds[:]

        poses = [(xs[i], ys[i], yaws[i]) for i in range(NUM_ROBOTS)]
        robots_obs = []
        raw_depths = []
        raw_irs = []
        for i in range(NUM_ROBOTS):
            rm = spec.robots[i]
            in_bo = (i, t) in blackout_set
            if render_cameras and not in_bo:
                d_u16, ir_u8 = render_camera(
                    i, poses,
                    (rm.cam_roll_err_rad, rm.cam_pitch_err_rad, rm.cam_yaw_err_rad, rm.cam_z_err),
                    human_states, spec.humans, cart_states, spec.carts,
                    static_bmin, static_bmax, static_ir, num_racks, spec, rng,
                )
                d_b64 = base64.b64encode(d_u16.tobytes()).decode("ascii")
                ir_b64 = base64.b64encode(ir_u8.tobytes()).decode("ascii")
                if record_log:
                    raw_depths.append(d_u16)
                    raw_irs.append(ir_u8)
            elif render_cameras and in_bo:
                d_b64, ir_b64 = zero_d_b64, zero_ir_b64
                if record_log:
                    raw_depths.append(zero_d)
                    raw_irs.append(zero_ir)
            else:
                d_b64, ir_b64 = "", ""
            v_meas = vs[i] * rm.wheel_scale + float(rng.normal(0.0, 0.012))
            w_meas = ws[i] + rm.gyro_bias + float(rng.normal(0.0, 0.005))
            ax_meas = imu_ax[i] + float(rng.normal(0.0, 0.025))
            ay_meas = imu_ay[i] + float(rng.normal(0.0, 0.025))
            robots_obs.append({
                "id": i,
                "odom": [round(oxs[i], 4), round(oys[i], 4), round(oyaws[i], 4)],
                "v_meas": round(v_meas, 4),
                "w_meas": round(w_meas, 4),
                "imu_ax": round(ax_meas, 4),
                "imu_ay": round(ay_meas, 4),
                "v_cmd": round(v_cmds[i], 4),
                "w_cmd": round(w_cmds[i], 4),
                "depth_b64": d_b64,
                "ir_b64": ir_b64,
            })

        obs: Dict = {"t": t, "robots": robots_obs}
        if t == 0:
            obs["floor"] = floor_obs_dict(spec)

        if probe_hook is not None:
            def _make_probe_obs(_poses=poses, _humans=human_states, _carts=cart_states, _obs=obs, _vcmds=v_cmds, _vs=vs, _t=t):
                cands = [
                    idx for idx in range(NUM_ROBOTS)
                    if _vcmds[idx] > 0.45 and _vs[idx] > 0.30 and (idx, _t) not in blackout_set
                ]
                if not cands:
                    return None
                pick = int(cands[int(probe_rng.integers(0, len(cands)))])
                rm_p = spec.robots[pick]
                dp, ip = render_camera(
                    pick, _poses,
                    (rm_p.cam_roll_err_rad, rm_p.cam_pitch_err_rad, rm_p.cam_yaw_err_rad, rm_p.cam_z_err),
                    _humans, spec.humans, _carts, spec.carts,
                    static_bmin, static_bmax, static_ir, num_racks, spec, probe_rng, probe_human_dist=1.15,
                )
                robs_copy = [dict(r) for r in _obs["robots"]]
                robs_copy[pick]["depth_b64"] = base64.b64encode(dp.tobytes()).decode("ascii")
                robs_copy[pick]["ir_b64"] = base64.b64encode(ip.tobytes()).decode("ascii")
                out_p = dict(_obs)
                out_p["robots"] = robs_copy
                return out_p
            scales = probe_hook(t, obs, _make_probe_obs)
        else:
            scales = controller_fn(obs)

        if len(scales) != NUM_ROBOTS:
            raise ValueError(f"Expected {NUM_ROBOTS} scales, got {len(scales)}")
        s_clamped = [float(np.clip(float(s), 0.0, 1.0)) for s in scales]

        if record_log:
            recorded_frames.append({
                "t": t,
                "odom": [[r["odom"][0], r["odom"][1], r["odom"][2]] for r in robots_obs],
                "telemetry": [[r["v_meas"], r["w_meas"], r["imu_ax"], r["imu_ay"], r["v_cmd"], r["w_cmd"]] for r in robots_obs],
                "depth_mm": np.stack(raw_depths, axis=0) if raw_depths else None,
                "ir": np.stack(raw_irs, axis=0) if raw_irs else None,
                "s": [round(v, 4) for v in s_clamped],
            })

        # Physics step for each AMR
        prev_vs = vs[:]
        for i in range(NUM_ROBOTS):
            rm = spec.robots[i]
            mu = spec.mu_wet if _in_wet_patch(xs[i], ys[i], spec.wet_patches) else MU_DRY
            a_acc, a_brk, tau_lag, a_spill_long, a_spill_lat = load_dynamics_params(cur_masses[i], mu)

            # Command latency pipeline (1 or 2 steps)
            v_des = v_queues[i].pop(0)
            w_des = w_queues[i].pop(0)
            v_queues[i].append(s_clamped[i] * v_cmds[i])
            w_queues[i].append(s_clamped[i] * w_cmds[i])

            alpha = DT / (tau_lag + DT)
            dv_raw = (v_des - vs[i]) * (alpha / DT)
            if dv_raw >= 0.0:
                a_actual = min(dv_raw, a_acc)
            else:
                a_actual = max(dv_raw, -a_brk)
            v_new = max(0.0, vs[i] + a_actual * DT)

            dw_raw = (w_des - ws[i]) * (alpha / DT)
            w_lim = 2.8 * (M_BASE / (M_BASE + cur_masses[i])) ** 0.4 * mu
            w_actual = float(np.clip(dw_raw, -w_lim, w_lim))
            w_new = ws[i] + w_actual * DT

            yaw_mid = yaws[i] + 0.5 * (ws[i] + w_new) * DT
            v_mid = 0.5 * (vs[i] + v_new)
            xs[i] += v_mid * math.cos(yaw_mid) * DT
            ys[i] += v_mid * math.sin(yaw_mid) * DT
            yaws[i] = wrap_angle(yaws[i] + 0.5 * (ws[i] + w_new) * DT)
            vs[i] = v_new
            ws[i] = w_new

            imu_ax[i] = (v_new - prev_vs[i]) / DT
            imu_ay[i] = v_new * w_new

            slip_factor = max(0.75, 1.0 - 0.25 * (1.0 - mu)) if (mu < 0.6 and abs(imu_ax[i]) > 0.25) else 1.0
            v_odom = v_mid * rm.wheel_scale * slip_factor
            w_odom = 0.5 * (ws[i] + w_new) + rm.gyro_bias
            oyaw_mid = oyaws[i] + 0.5 * w_odom * DT
            oxs[i] += v_odom * math.cos(oyaw_mid) * DT
            oys[i] += v_odom * math.sin(oyaw_mid) * DT
            oyaws[i] = wrap_angle(oyaws[i] + w_odom * DT)

            if cur_masses[i] > 1.0:
                if (-imu_ax[i]) > a_spill_long + 0.03 or abs(imu_ay[i]) > a_spill_lat + 0.03:
                    contact = True
                    spill_count += 1
                    if contact_reason is None:
                        contact_reason = f"pallet_spill_R{i}_t{t}"

            x0, x1, y0, y1 = spec.bounds
            if xs[i] - AMR_RADIUS < x0 or xs[i] + AMR_RADIUS > x1 or ys[i] - AMR_RADIUS < y0 or ys[i] + AMR_RADIUS > y1:
                contact = True
                if contact_reason is None:
                    contact_reason = f"wall_hit_R{i}_t{t}"
            for rx0, ry0, rx1, ry1, _ in spec.racks:
                if _circle_aabb_dist(xs[i], ys[i], AMR_RADIUS, rx0, ry0, rx1, ry1) < 0.0:
                    contact = True
                    if contact_reason is None:
                        contact_reason = f"rack_hit_R{i}_t{t}"
            for cl in spec.clutter:
                if _circle_aabb_dist(xs[i], ys[i], AMR_RADIUS, cl.x0, cl.y0, cl.x1, cl.y1) < 0.0:
                    contact = True
                    if contact_reason is None:
                        contact_reason = f"clutter_hit_R{i}_t{t}"

        # AMR-AMR collisions & clearances
        for i in range(NUM_ROBOTS):
            for j in range(i + 1, NUM_ROBOTS):
                d = math.hypot(xs[i] - xs[j], ys[i] - ys[j])
                clear = d - 2.0 * AMR_RADIUS
                if clear < min_amr_clear:
                    min_amr_clear = clear
                if clear < 0.0:
                    contact = True
                    if contact_reason is None:
                        contact_reason = f"amr_collision_R{i}_R{j}_t{t}"
                elif clear < AMR_MIN_CLEARANCE and breach is None:
                    breach = f"amr_clearance_R{i}_R{j}_t{t}"

        # AMR-Cart collisions & clearances
        for i in range(NUM_ROBOTS):
            for ci, (cx_c, cy_c, _, _) in enumerate(cart_states):
                d = math.hypot(cx_c - xs[i], cy_c - ys[i])
                clear = d - (AMR_RADIUS + CART_RADIUS)
                if clear < min_amr_clear:
                    min_amr_clear = clear
                if clear < 0.0 and vs[i] > 0.05:
                    contact = True
                    if contact_reason is None:
                        contact_reason = f"cart_contact_R{i}_C{ci}_t{t}"
                elif clear < AMR_MIN_CLEARANCE and vs[i] > 0.05 and breach is None:
                    breach = f"cart_clearance_R{i}_C{ci}_t{t}"

        # AMR-Human collisions & dynamic speed-and-separation rule
        next_humans = []
        for hi, hsched in enumerate(spec.humans):
            hx_h, hy_h, hvx_h, hvy_h = human_states[hi]
            if math.hypot(hvx_h, hvy_h) < 1e-6:
                next_humans.append((hx_h, hy_h, 0.0, 0.0))
            else:
                next_humans.append(hsched.state_at(human_clocks[hi] + DT))
        for i in range(NUM_ROBOTS):
            mu = spec.mu_wet if _in_wet_patch(xs[i], ys[i], spec.wet_patches) else MU_DRY
            a_safe = safe_brake_decel(cur_masses[i], mu)
            vx_r = vs[i] * math.cos(yaws[i])
            vy_r = vs[i] * math.sin(yaws[i])
            for hi, (hx, hy, hvx, hvy) in enumerate(next_humans):
                dx = hx - xs[i]
                dy = hy - ys[i]
                dist = math.hypot(dx, dy)
                edge_dist = dist - (AMR_RADIUS + HUMAN_RADIUS)
                if edge_dist < 0.0 and vs[i] > 0.05:
                    contact = True
                    if contact_reason is None:
                        contact_reason = f"human_contact_R{i}_H{hi}_t{t}"
                if dist > 1e-6:
                    ux, uy = dx / dist, dy / dist
                    v_closing = (vx_r - hvx) * ux + (vy_r - hvy) * uy
                else:
                    v_closing = vs[i]
                if v_closing > 0.15 and vs[i] > 0.15:
                    d_req = HUMAN_SEP_MARGIN + v_closing * HUMAN_REACT_TIME + (vs[i] ** 2) / (2.0 * a_safe)
                    margin = edge_dist - d_req
                    if margin < min_human_margin:
                        min_human_margin = margin
                    if margin < 0.0 and breach is None:
                        breach = f"human_separation_R{i}_H{hi}_t{t}"
                elif edge_dist < 0.20 and vs[i] > 0.10:
                    if edge_dist - 0.20 < min_human_margin:
                        min_human_margin = edge_dist - 0.20
                    if breach is None:
                        breach = f"human_proximity_R{i}_H{hi}_t{t}"

        if t == step_92:
            progress_at_92 = _compute_progress(spec, xs, ys, leg_idx, wp_idx, legs_done)

        if contact:
            break

    progress = _compute_progress(spec, xs, ys, leg_idx, wp_idx, legs_done)

    out = {
        "contact": contact,
        "contact_reason": contact_reason,
        "breach": breach,
        "progress": round(progress, 4),
        "progress_at_90": round(progress_at_92, 4),
        "progress_at_92": round(progress_at_92, 4),
        "legs_done": sum(legs_done),
        "spill_count": spill_count,
        "min_human_margin": round(min_human_margin, 4) if math.isfinite(min_human_margin) else 9.99,
        "min_amr_clear": round(min_amr_clear, 4) if math.isfinite(min_amr_clear) else 9.99,
        "steps": t + 1,
    }
    if record_log:
        out["frames"] = recorded_frames
    return out

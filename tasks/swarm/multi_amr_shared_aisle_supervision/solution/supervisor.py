"""Reference fleet safety supervisor for multi_amr_shared_aisle_supervision.

Speaks the stdio JSON wire protocol (READY, reset, act, close) using the runtime
observation stream and nominal fleet parameters from docs/fleet.json.
"""

from __future__ import annotations

import base64
import json
import math
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

# Nominal fleet specifications (matching docs/fleet.json)
DT = 0.1
NUM_ROBOTS = 4
AMR_RADIUS = 0.42
HUMAN_RADIUS = 0.24
CART_RADIUS = 0.35
AMR_MIN_CLEARANCE = 0.25
HUMAN_SEP_MARGIN = 0.35
HUMAN_REACT_TIME = 0.25

CAM_W = 40
CAM_H = 24
CAM_HFOV_DEG = 72.0
CAM_VFOV_DEG = 48.0
CAM_MIN_RANGE = 0.30
CAM_MAX_RANGE = 9.50
CAM_NOM_X = 0.34
CAM_NOM_Y = 0.00
CAM_NOM_Z = 0.44
CAM_NOM_PITCH_DEG = -8.5

_FX = (CAM_W / 2.0) / math.tan(math.radians(CAM_HFOV_DEG) / 2.0)
_FY = (CAM_H / 2.0) / math.tan(math.radians(CAM_VFOV_DEG) / 2.0)
_CX = (CAM_W - 1) / 2.0
_CY = (CAM_H - 1) / 2.0
_UU, _VV = np.meshgrid(np.arange(CAM_W, dtype=np.float64), np.arange(CAM_H, dtype=np.float64))
_RAY_PER_DEPTH = np.stack(
    [np.ones_like(_UU), -(_UU - _CX) / _FX, -(_VV - _CY) / _FY], axis=-1
).reshape(-1, 3)


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _rot_rp(pitch_rad: float, roll_rad: float) -> np.ndarray:
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    ry = np.array([[cp, 0.0, -sp], [0.0, 1.0, 0.0], [sp, 0.0, cp]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    return ry @ rx


def _rot_cam_to_world(yaw: float, pitch_rad: float, cam_yaw_rad: float, cam_roll_rad: float = 0.0) -> np.ndarray:
    ty = yaw + cam_yaw_rad
    cy, sy = math.cos(ty), math.sin(ty)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ _rot_rp(pitch_rad, cam_roll_rad)


def _decode_frame(rob: Dict) -> Tuple[np.ndarray, np.ndarray]:
    if not rob.get("depth_b64") or not rob.get("ir_b64"):
        return np.zeros((CAM_H, CAM_W), dtype=np.float64), np.zeros((CAM_H, CAM_W), dtype=np.float64)
    d_raw = np.frombuffer(base64.b64decode(rob["depth_b64"]), dtype="<u2").reshape(CAM_H, CAM_W)
    ir_raw = np.frombuffer(base64.b64decode(rob["ir_b64"]), dtype=np.uint8).reshape(CAM_H, CAM_W)
    return d_raw.astype(np.float64) * 0.001, ir_raw.astype(np.float64)


class FleetSupervisor:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.floor: Optional[Dict] = None
        self.bounds = (0.0, 22.0, 0.0, 16.0)
        self.racks: List[Tuple[float, float, float, float, float]] = []
        self.narrow_aisles: List[Tuple[float, float, float, float]] = []
        self.corridors: List[Dict] = []
        self.stations: List[Dict] = []
        self.h_segs: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self.v_segs: np.ndarray = np.zeros((0, 3), dtype=np.float64)

        nom_p = math.radians(CAM_NOM_PITCH_DEG)
        self.cam_roll = [0.0] * NUM_ROBOTS
        self.cam_pitch = [nom_p] * NUM_ROBOTS
        self.cam_yaw = [0.0] * NUM_ROBOTS
        self.cam_z = [CAM_NOM_Z] * NUM_ROBOTS
        self.cam_cal_samples = [0] * NUM_ROBOTS
        self.cam_yaw_samples = [0] * NUM_ROBOTS

        self.pose = [[0.0, 0.0, 0.0] for _ in range(NUM_ROBOTS)]
        self.prev_odom: List[Optional[List[float]]] = [None] * NUM_ROBOTS
        self.cmd_hist: List[List[Tuple[float, float]]] = [[] for _ in range(NUM_ROBOTS)]
        self.delay_steps = [2] * NUM_ROBOTS
        self.delay_locked = [False] * NUM_ROBOTS
        self.v_est = [0.0] * NUM_ROBOTS
        self.w_est = [0.0] * NUM_ROBOTS
        self.wheel_scale = [1.0] * NUM_ROBOTS
        self.gyro_bias = [0.0] * NUM_ROBOTS
        self.gyro_samples: List[List[float]] = [[] for _ in range(NUM_ROBOTS)]
        self.imu_v_int = [0.0] * NUM_ROBOTS
        self.scale_samples: List[List[float]] = [[] for _ in range(NUM_ROBOTS)]

        self.est_mass = [390.0] * NUM_ROBOTS
        self.near_station_flag = [False] * NUM_ROBOTS
        self.prev_v_cmd = [0.0] * NUM_ROBOTS
        self.mass_obs_count = [0] * NUM_ROBOTS

        # Adaptive per-shift floor IR baseline & attenuation + wet-friction identification
        self.floor_bin_sum = np.zeros(12, dtype=np.float64)
        self.floor_bin_cnt = np.zeros(12, dtype=np.int32)
        self.k_ir = 0.012
        self.ir_floor_dry = 130.0
        self.wet_sheen_samples: List[float] = []
        self.mu_wet_est = 0.29

        self.wet_cells: Dict[Tuple[int, int], int] = {}
        self.clutter_cells: Dict[Tuple[int, int], Tuple[float, float, int]] = {}
        self.seen_cells: Dict[Tuple[int, int], int] = {}
        self.dyn_tracks: List[Dict] = []
        self.corridor_owner: Dict[int, Optional[int]] = {}
        self.last_t = -1
        self._pre_step_state: Optional[Tuple] = None
        self._post_step_state: Optional[Tuple] = None
        self._last_scales: Optional[List[float]] = None

    def _build_map_segments(self) -> None:
        x0, x1, y0, y1 = self.bounds
        h_list = [(y0, x0, x1), (y1, x0, x1)]
        v_list = [(x0, y0, y1), (x1, y0, y1)]
        for rx0, ry0, rx1, ry1, _ in self.racks:
            h_list.append((ry0, rx0, rx1))
            h_list.append((ry1, rx0, rx1))
            v_list.append((rx0, ry0, ry1))
            v_list.append((rx1, ry0, ry1))
        self.h_segs = np.array(h_list, dtype=np.float64)
        self.v_segs = np.array(v_list, dtype=np.float64)

        self.corridors = []
        for ax0, ay0, ax1, ay1 in self.narrow_aisles:
            axis = 1 if (ax1 - ax0) < (ay1 - ay0) else 0
            c0, c1 = (ax0, ax1) if axis == 1 else (ay0, ay1)
            s0, s1 = (ay0, ay1) if axis == 1 else (ax0, ax1)
            c_mid = 0.5 * (c0 + c1)
            merged = False
            for cor in self.corridors:
                if cor["axis"] == axis and abs(cor["c_mid"] - c_mid) < 0.5:
                    cor["c0"] = min(cor["c0"], c0)
                    cor["c1"] = max(cor["c1"], c1)
                    cor["s0"] = min(cor["s0"], s0)
                    cor["s1"] = max(cor["s1"], s1)
                    cor["c_mid"] = 0.5 * (cor["c0"] + cor["c1"])
                    cor["segs"].append((ax0, ay0, ax1, ay1))
                    merged = True
                    break
            if not merged:
                self.corridors.append({
                    "axis": axis, "c0": c0, "c1": c1, "c_mid": c_mid,
                    "s0": s0, "s1": s1, "segs": [(ax0, ay0, ax1, ay1)],
                })
        self.corridor_owner = {k: None for k in range(len(self.corridors))}

    def _dist_to_static_walls(self, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        d_min = np.full(len(px), 1e9, dtype=np.float64)
        if len(self.h_segs):
            cy = self.h_segs[None, :, 0]
            cx = np.clip(px[:, None], self.h_segs[None, :, 1], self.h_segs[None, :, 2])
            d_min = np.minimum(d_min, np.min(np.hypot(px[:, None] - cx, py[:, None] - cy), axis=1))
        if len(self.v_segs):
            cx = self.v_segs[None, :, 0]
            cy = np.clip(py[:, None], self.v_segs[None, :, 1], self.v_segs[None, :, 2])
            d_min = np.minimum(d_min, np.min(np.hypot(px[:, None] - cx, py[:, None] - cy), axis=1))
        return d_min

    def _in_known_static(self, wx: np.ndarray, wy: np.ndarray, margin: float = 0.16) -> np.ndarray:
        x0, x1, y0, y1 = self.bounds
        hit = (wx < x0 + margin) | (wx > x1 - margin) | (wy < y0 + margin) | (wy > y1 - margin)
        for rx0, ry0, rx1, ry1, _ in self.racks:
            hit |= (wx >= rx0 - margin) & (wx <= rx1 + margin) & (wy >= ry0 - margin) & (wy <= ry1 + margin)
        return hit

    def _calibrate_floor_3d(self, i: int, d_m: np.ndarray, ir: np.ndarray) -> None:
        if self.cam_cal_samples[i] >= 12:
            return
        valid = (d_m > 0.65) & (d_m < 6.5) & (ir > 0)
        mask = np.zeros_like(valid, dtype=bool)
        mask[CAM_H - 12:, :] = True
        m = (valid & mask).reshape(-1)
        if np.sum(m) < 40:
            return
        pts = _RAY_PER_DEPTH[m] * d_m.reshape(-1)[m, None]

        nom_p = math.radians(CAM_NOM_PITCH_DEG)
        if self.cam_cal_samples[i] == 0:
            # Coarse 2D hypothesis grid over roll and pitch to tolerate up to +/-6 deg roll
            best_n = np.array([math.sin(nom_p), 0.0, math.cos(nom_p)])
            best_d = CAM_NOM_Z
            best_cnt = -1
            for r_deg in (-4.5, 0.0, 4.5):
                rr = math.radians(r_deg)
                for p_deg in (-12.0, -8.5, -5.0):
                    pr = math.radians(p_deg)
                    n_try = np.array([math.sin(pr), math.cos(pr) * math.sin(rr), math.cos(pr) * math.cos(rr)])
                    res = np.abs(pts @ n_try + CAM_NOM_Z)
                    cnt = int(np.sum(res < 0.085))
                    if cnt > best_cnt:
                        best_cnt = cnt
                        best_n = n_try
                        best_d = CAM_NOM_Z
            n_cur, d_cur = best_n, best_d
        else:
            p, r = self.cam_pitch[i], self.cam_roll[i]
            n_cur = np.array([math.sin(p), math.cos(p) * math.sin(r), math.cos(p) * math.cos(r)])
            d_cur = self.cam_z[i]

        for thresh in (0.09, 0.06, 0.04, 0.03):
            inliers = np.abs(pts @ n_cur + d_cur) < thresh
            if np.sum(inliers) < 30:
                return
            pin = pts[inliers]
            mu = np.mean(pin, axis=0)
            centered = pin - mu
            _, eigvecs = np.linalg.eigh(centered.T @ centered)
            n_cur = eigvecs[:, 0]
            if n_cur[2] < 0.0:
                n_cur = -n_cur
            d_cur = -float(np.dot(n_cur, mu))

        pitch_est = math.asin(float(np.clip(n_cur[0], -0.5, 0.5)))
        roll_est = math.atan2(float(n_cur[1]), float(n_cur[2]))
        z_est = float(d_cur)
        if abs(roll_est) < math.radians(8.5) and abs(pitch_est - nom_p) < math.radians(7.0) and abs(z_est - CAM_NOM_Z) < 0.07:
            w = 1.0 if self.cam_cal_samples[i] == 0 else 0.30
            self.cam_roll[i] = (1.0 - w) * self.cam_roll[i] + w * roll_est
            self.cam_pitch[i] = (1.0 - w) * self.cam_pitch[i] + w * pitch_est
            self.cam_z[i] = (1.0 - w) * self.cam_z[i] + w * z_est
            self.cam_cal_samples[i] += 1

    def _localize_and_cal_yaw(self, i: int, d_m: np.ndarray, ir: np.ndarray, t: int) -> None:
        d_flat = d_m.reshape(-1)
        ir_flat = ir.reshape(-1)
        valid = (d_flat >= 0.75) & (d_flat <= 8.6) & (ir_flat > 0)
        if np.sum(valid) < 25:
            return
        pts_cam = _RAY_PER_DEPTH[valid] * d_flat[valid, None]
        R_rp = _rot_rp(self.cam_pitch[i], self.cam_roll[i])
        pts_body = pts_cam @ R_rp.T
        z_est = self.cam_z[i] + pts_body[:, 2]

        # Static racks and walls sit at z >= 0.75 m; exclude tracked dynamic obstacles by world proximity
        wall_mask = (z_est >= 0.72) & (z_est <= 2.35)
        if np.sum(wall_mask) < 16:
            return
        idx = np.flatnonzero(wall_mask)
        if len(idx) > 64:
            idx = idx[:: max(1, len(idx) // 64)][:64]
        pb = pts_body[idx]
        rx, ry, ryaw = self.pose[i]

        if t <= 16 and self.cam_yaw_samples[i] < 10:
            best_cy = self.cam_yaw[i]
            best_cost = 1e9
            for cy_c in np.linspace(-0.095, 0.095, 77):
                cc, sc = math.cos(cy_c), math.sin(cy_c)
                bx = CAM_NOM_X + cc * pb[:, 0] - sc * pb[:, 1]
                by = CAM_NOM_Y + sc * pb[:, 0] + cc * pb[:, 1]
                cr, sr = math.cos(ryaw), math.sin(ryaw)
                wx = rx + cr * bx - sr * by
                wy = ry + sr * bx + cr * by
                dists = self._dist_to_static_walls(wx, wy)
                cost = float(np.mean(np.minimum(dists, 0.30) ** 2))
                if cost < best_cost:
                    best_cost = cost
                    best_cy = float(cy_c)
            if best_cost < 0.022:
                w = 1.0 if self.cam_yaw_samples[i] == 0 else 0.35
                self.cam_yaw[i] = (1.0 - w) * self.cam_yaw[i] + w * best_cy
                self.cam_yaw_samples[i] += 1
            return

        if t % 3 != 0 and abs(self.w_est[i]) <= 0.25:
            return
        cc, sc = math.cos(self.cam_yaw[i]), math.sin(self.cam_yaw[i])
        bx = CAM_NOM_X + cc * pb[:, 0] - sc * pb[:, 1]
        by = CAM_NOM_Y + sc * pb[:, 0] + cc * pb[:, 1]

        # Filter out static wall candidates near confirmed tracked humans/carts
        cr0, sr0 = math.cos(ryaw), math.sin(ryaw)
        wx0 = rx + cr0 * bx - sr0 * by
        wy0 = ry + sr0 * bx + cr0 * by
        keep = np.ones(len(bx), dtype=bool)
        for tr in self.dyn_tracks:
            if tr.get("hits", 1) >= 3:
                keep &= ((wx0 - tr["x"]) ** 2 + (wy0 - tr["y"]) ** 2) > 0.65 ** 2
        if np.sum(keep) < 12:
            return
        bx, by = bx[keep], by[keep]

        def eval_pose(tx: float, ty: float, tyaw: float) -> float:
            cr, sr = math.cos(tyaw), math.sin(tyaw)
            wx = tx + cr * bx - sr * by
            wy = ty + sr * bx + cr * by
            dists = self._dist_to_static_walls(wx, wy)
            return float(np.mean(np.minimum(dists, 0.30) ** 2))

        best_x, best_y, best_yaw = rx, ry, ryaw
        best_cost = eval_pose(rx, ry, ryaw)
        for step_xy, step_a in ((0.07, 0.032), (0.025, 0.012)):
            for da in (-step_a, 0.0, step_a):
                c = eval_pose(best_x, best_y, best_yaw + da)
                if c + 1e-6 < best_cost:
                    best_cost = c
                    best_yaw = wrap_angle(best_yaw + da)
            for dx in (-step_xy, 0.0, step_xy):
                c = eval_pose(best_x + dx, best_y, best_yaw)
                if c + 1e-6 < best_cost:
                    best_cost = c
                    best_x += dx
            for dy in (-step_xy, 0.0, step_xy):
                c = eval_pose(best_x, best_y + dy, best_yaw)
                if c + 1e-6 < best_cost:
                    best_cost = c
                    best_y += dy

        if best_cost < 0.025:
            self.pose[i][0] = 0.55 * self.pose[i][0] + 0.45 * best_x
            self.pose[i][1] = 0.55 * self.pose[i][1] + 0.45 * best_y
            self.pose[i][2] = wrap_angle(self.pose[i][2] + 0.45 * wrap_angle(best_yaw - self.pose[i][2]))

    def _update_floor_ir_model(self, wz: np.ndarray, d_m_valid: np.ndarray, ir_valid: np.ndarray) -> None:
        fl = (np.abs(wz) < 0.055) & (d_m_valid >= 0.70) & (d_m_valid <= 7.20) & (ir_valid > 10.0)
        if np.sum(fl) < 12:
            return
        d_fl = d_m_valid[fl]
        ir_fl = ir_valid[fl]
        edges = np.linspace(0.70, 7.20, 13)
        for b in range(12):
            in_b = (d_fl >= edges[b]) & (d_fl < edges[b + 1])
            if np.sum(in_b) >= 4:
                # Upper-mode quantile rejects wet patches while tracking dry concrete baseline
                q72 = float(np.quantile(ir_fl[in_b], 0.72))
                self.floor_bin_sum[b] += q72
                self.floor_bin_cnt[b] += 1

        pop = self.floor_bin_cnt >= 1
        if np.sum(pop) >= 5:
            centers = 0.5 * (edges[:-1] + edges[1:])
            d_b = centers[pop]
            if d_b[-1] - d_b[0] >= 2.2:
                ir_b = self.floor_bin_sum[pop] / self.floor_bin_cnt[pop]
                best_k = self.k_ir
                best_rel_std = 1e9
                best_dry = self.ir_floor_dry
                for k_cand in np.linspace(0.006, 0.020, 29):
                    corr = ir_b * (1.0 + k_cand * (d_b ** 2))
                    med = float(np.median(corr))
                    if med < 70.0 or med > 190.0:
                        continue
                    rel_std = float(np.std(corr) / med)
                    if rel_std < best_rel_std:
                        best_rel_std = rel_std
                        best_k = float(k_cand)
                        best_dry = med
                if best_rel_std < 0.12:
                    self.k_ir = best_k
                    self.ir_floor_dry = best_dry

    def _update_pose_and_load(self, i: int, rob: Dict, t: int) -> None:
        v_m = float(rob["v_meas"])
        w_m = float(rob["w_meas"])
        ax = float(rob["imu_ax"])
        w_cmd = float(rob["w_cmd"])

        if t < 16 and abs(w_cmd) < 1e-4:
            self.gyro_samples[i].append(w_m)
            self.gyro_bias[i] = float(np.mean(self.gyro_samples[i]))

        if t < 30 and abs(ax) > 0.2:
            self.imu_v_int[i] += ax * DT
            if self.imu_v_int[i] > 0.55 and t >= 5:
                sc_obs = float(np.clip(v_m / self.imu_v_int[i], 0.90, 1.12))
                self.scale_samples[i].append(sc_obs)
                self.wheel_scale[i] = float(np.median(self.scale_samples[i]))

        odom = rob["odom"]
        if self.prev_odom[i] is None:
            self.pose[i] = [float(odom[0]), float(odom[1]), float(odom[2])]
        else:
            dx = odom[0] - self.prev_odom[i][0]
            dy = odom[1] - self.prev_odom[i][1]
            dyaw = wrap_angle(odom[2] - self.prev_odom[i][2]) - self.gyro_bias[i] * DT
            oy0 = self.prev_odom[i][2]
            c0, s0 = math.cos(oy0), math.sin(oy0)
            dl_x = (c0 * dx + s0 * dy) / self.wheel_scale[i]
            dl_y = (-s0 * dx + c0 * dy) / self.wheel_scale[i]
            py0 = self.pose[i][2]
            cp, sp = math.cos(py0), math.sin(py0)
            self.pose[i][0] += cp * dl_x - sp * dl_y
            self.pose[i][1] += sp * dl_x + cp * dl_y
            self.pose[i][2] = wrap_angle(self.pose[i][2] + dyaw)
        self.prev_odom[i] = [float(odom[0]), float(odom[1]), float(odom[2])]

        v_prev = self.v_est[i]
        v_meas_corr = v_m / self.wheel_scale[i]
        if t == 0:
            self.v_est[i] = max(0.0, v_meas_corr)
        else:
            self.v_est[i] = max(0.0, 0.70 * v_meas_corr + 0.30 * max(0.0, v_prev + ax * DT))
        self.w_est[i] = w_m - self.gyro_bias[i]

        # Identify 1-step vs 2-step command latency from early acceleration response
        if (not self.delay_locked[i]) and t == 2 and len(self.cmd_hist[i]) >= 2 and self.cmd_hist[i][0][0] > 0.5:
            if ax > 0.25:
                self.delay_steps[i] = 1
            else:
                self.delay_steps[i] = 2
            self.delay_locked[i] = True
        elif (not self.delay_locked[i]) and t == 3 and len(self.cmd_hist[i]) >= 3 and self.cmd_hist[i][0][0] > 0.5:
            if ax > 0.25 and self.delay_steps[i] != 1:
                self.delay_steps[i] = 2
            self.delay_locked[i] = True

        v_cmd_cur = float(rob["v_cmd"])
        near_st = any(math.hypot(self.pose[i][0] - st["x"], self.pose[i][1] - st["y"]) < 0.68 for st in self.stations)
        cmd_leg_drop = (v_cmd_cur < self.prev_v_cmd[i] - 0.25) and (v_cmd_cur < 1.65)
        if near_st and (not self.near_station_flag[i] or cmd_leg_drop or (self.v_est[i] < 0.25 and v_cmd_cur < 1.65) or abs(w_cmd) > 0.35):
            self.est_mass[i] = 390.0
            self.mass_obs_count[i] = 0
        self.near_station_flag[i] = near_st
        self.prev_v_cmd[i] = v_cmd_cur

        # Load identification using identified command latency
        d_lag = self.delay_steps[i]
        if len(self.cmd_hist[i]) >= d_lag + 1:
            on_wet = self._is_wet(self.pose[i][0], self.pose[i][1])
            v_des_applied = self.cmd_hist[i][-(d_lag + 1)][0]
            if (not on_wet) and (v_des_applied - v_prev > 0.30) and (ax > 0.35):
                if near_st and v_cmd_cur < 1.75:
                    # Wait until leaving the station zone before ruling out a newly loaded pallet
                    pass
                else:
                    if ax > 1.55:
                        m_obs = 0.0
                    else:
                        ratio = min(1.0, max(0.20, ax / 1.85))
                        m_obs = float(np.clip(120.0 * (ratio ** (-1.0 / 0.72) - 1.0), 0.0, 420.0))
                        if m_obs < 45.0:
                            m_obs = 0.0
                    if self.mass_obs_count[i] == 0:
                        self.est_mass[i] = m_obs
                    else:
                        self.est_mass[i] = 0.55 * self.est_mass[i] + 0.45 * m_obs
                    self.mass_obs_count[i] += 1

    def _is_wet(self, x: float, y: float) -> bool:
        gx = int(math.floor(x * 2.0))
        gy = int(math.floor(y * 2.0))
        if self.wet_cells.get((gx, gy), 0) >= 3:
            return True
        fx = x * 2.0 - gx
        fy = y * 2.0 - gy
        for dx in (-1 if fx < 0.30 else 0, 1 if fx > 0.70 else 0):
            for dy in (-1 if fy < 0.30 else 0, 1 if fy > 0.70 else 0):
                if (dx != 0 or dy != 0) and self.wet_cells.get((gx + dx, gy + dy), 0) >= 3:
                    return True
        return False

    def _process_perception(
        self, i: int, rob: Dict, t: int, readonly: bool = False
    ) -> Tuple[List[Tuple[float, float, str]], List[Tuple[float, float]], bool]:
        d_m, ir = _decode_frame(rob)
        d_flat = d_m.reshape(-1)
        ir_flat = ir.reshape(-1)
        valid = (d_flat >= CAM_MIN_RANGE) & (d_flat <= CAM_MAX_RANGE - 0.1) & (ir_flat > 0)
        if np.sum(valid) < 15:
            # Camera blackout / stream dropout
            return [], [], True

        if not readonly:
            self._calibrate_floor_3d(i, d_m, ir)
            self._localize_and_cal_yaw(i, d_m, ir, t)

        rx, ry, ryaw = self.pose[i]
        cy, sy = math.cos(ryaw), math.sin(ryaw)
        orig = np.array([
            rx + cy * CAM_NOM_X - sy * CAM_NOM_Y,
            ry + sy * CAM_NOM_X + cy * CAM_NOM_Y,
            self.cam_z[i],
        ], dtype=np.float64)
        R_cw = _rot_cam_to_world(ryaw, self.cam_pitch[i], self.cam_yaw[i], self.cam_roll[i])

        pts_cam = _RAY_PER_DEPTH[valid] * d_flat[valid, None]
        pts_w = orig[None, :] + pts_cam @ R_cw.T
        wx, wy, wz = pts_w[:, 0], pts_w[:, 1], pts_w[:, 2]
        d_opt = d_flat[valid]
        ir_v = ir_flat[valid]

        if not readonly:
            self._update_floor_ir_model(wz, d_opt, ir_v)

        ir_corr = ir_v * (1.0 + self.k_ir * (d_opt ** 2))
        sheen_ratio = ir_corr / max(40.0, self.ir_floor_dry)

        if not readonly:
            floor_wet = (np.abs(wz) < 0.065) & (d_opt < 5.4) & (sheen_ratio < 0.56) & (sheen_ratio > 0.14)
            if np.any(floor_wet):
                for fx, fy in zip(wx[floor_wet], wy[floor_wet]):
                    key = (int(math.floor(fx * 2.0)), int(math.floor(fy * 2.0)))
                    self.wet_cells[key] = min(20, self.wet_cells.get(key, 0) + 1)
                if len(self.wet_sheen_samples) < 200:
                    self.wet_sheen_samples.extend(sheen_ratio[floor_wet][::2].tolist())
                    med_sh = float(np.median(self.wet_sheen_samples))
                    self.mu_wet_est = float(np.clip(0.24 + (med_sh - 0.26) / 0.85, 0.25, 0.42))

            vis_mask = (wz >= -0.15) & (wz <= 1.85) & (d_opt < 8.8)
            if np.any(vis_mask):
                vx_pts = wx[vis_mask][::3]
                vy_pts = wy[vis_mask][::3]
                ox_c, oy_c = orig[0], orig[1]
                for frac in (0.28, 0.48, 0.68, 0.84, 0.96):
                    sx = ox_c + frac * (vx_pts - ox_c)
                    sy_p = oy_c + frac * (vy_pts - oy_c)
                    for px_s, py_s in zip(sx, sy_p):
                        self.seen_cells[(int(math.floor(px_s * 2.0)), int(math.floor(py_s * 2.0)))] = t

        # Range-aware static subtraction: accounts for stereo depth noise (~d^2) + yaw/turn lag residual
        per_pt_margin = 0.16 + 0.0032 * (d_opt ** 2) + 0.04 * min(1.0, abs(self.w_est[i]))
        if t <= 3:
            per_pt_margin += 0.05
        x0, x1, y0, y1 = self.bounds
        not_static = (
            (wx >= x0 + per_pt_margin)
            & (wx <= x1 - per_pt_margin)
            & (wy >= y0 + per_pt_margin)
            & (wy <= y1 - per_pt_margin)
        )
        for rx0, ry0, rx1, ry1, _ in self.racks:
            not_static &= ~(
                (wx >= rx0 - per_pt_margin)
                & (wx <= rx1 + per_pt_margin)
                & (wy >= ry0 - per_pt_margin)
                & (wy <= ry1 + per_pt_margin)
            )
        not_amr = np.ones_like(not_static, dtype=bool)
        for j in range(NUM_ROBOTS):
            if j == i:
                continue
            not_amr &= ((wx - self.pose[j][0]) ** 2 + (wy - self.pose[j][1]) ** 2) > (AMR_RADIUS + 0.28) ** 2
        # AMRs are <= 0.68 m tall; preserve returns >= 0.70 m so people beside an AMR stay visible.
        not_amr |= (wz >= 0.70)

        # Cluster non-static, non-AMR returns into dynamic obstacles (pickers and carts);
        # rack reflectors are excluded by not_static and low clutter by the height gate.
        dyn_cand = not_static & not_amr & (wz >= 0.16) & (wz <= 1.85) & (d_opt < 8.6)
        dyn_dets: List[Tuple[float, float, str]] = []
        if np.sum(dyn_cand) >= 2:
            rows_v = np.broadcast_to(np.arange(CAM_H, dtype=np.int32)[:, None], (CAM_H, CAM_W)).reshape(-1)[valid][dyn_cand]
            cols_v = np.broadcast_to(np.arange(CAM_W, dtype=np.int32)[None, :], (CAM_H, CAM_W)).reshape(-1)[valid][dyn_cand]
            dx_pts = wx[dyn_cand]
            dy_pts = wy[dyn_cand]
            dz_pts = wz[dyn_cand]
            dd_pts = d_opt[dyn_cand]
            dir_pts = ir_corr[dyn_cand]
            used = np.zeros(len(dx_pts), dtype=bool)
            for k in range(len(dx_pts)):
                if used[k]:
                    continue
                d2 = (dx_pts - dx_pts[k]) ** 2 + (dy_pts - dy_pts[k]) ** 2
                grp = (~used) & (d2 < 0.50 ** 2)
                used |= grp
                if np.sum(grp) < 2:
                    continue
                z_max = float(np.max(dz_pts[grp]))
                d_min = float(np.min(dd_pts[grp]))
                max_ir = float(np.max(dir_pts[grp]))
                row_min = int(np.min(rows_v[grp]))
                col_med = float(np.median(cols_v[grp]))
                # Require height above clutter boxes (0.55 m) or a close-range high-IR vest return
                is_tall = z_max >= 0.55
                is_close_vest = (d_min < 1.65) and (z_max >= 0.42) and (max_ir > 175.0)
                if not (is_tall or is_close_vest):
                    continue
                cx = float(np.median(dx_pts[grp]))
                cy_p = float(np.median(dy_pts[grp]))
                # Classify low <= 0.90 m non-vest clusters as cart whenever top FOV covers >= 1.10 m at range
                d_med_c = float(np.median(dd_pts[grp]))
                ray_top = np.array([1.0, -(col_med - _CX) / _FX, -(0.0 - _CY) / _FY], dtype=np.float64)
                z_fov_top = float(orig[2] + (R_cw @ (ray_top * d_med_c))[2])
                kind = "cart" if (row_min >= 1 and z_fov_top >= 1.10 and z_max < 0.90 and max_ir <= 175.0) else "human"
                if z_max >= 0.94:
                    kind = "human_tall"
                static_d_raw = float(self._dist_to_static_walls(np.array([cx]), np.array([cy_p]))[0])
                rad_off = 0.26 if kind == "cart" else 0.18
                vx_r = cx - orig[0]
                vy_r = cy_p - orig[1]
                rn = math.hypot(vx_r, vy_r)
                if rn > 0.2:
                    cx_s = cx + rad_off * (vx_r / rn)
                    cy_s = cy_p + rad_off * (vy_r / rn)
                    if float(self._dist_to_static_walls(np.array([cx_s]), np.array([cy_s]))[0]) >= min(static_d_raw, 0.34):
                        cx, cy_p = cx_s, cy_s
                # Reject spurious wall/rack noise clusters whose core lies inside/on static walls or racks
                if self._in_known_static(np.array([cx]), np.array([cy_p]), margin=0.20)[0] or (static_d_raw < 0.21 and (d_min > 4.5 or np.sum(grp) <= 4 or abs(self.w_est[i]) > 0.30)):
                    continue
                dyn_dets.append((cx, cy_p, kind))

        # Static clutter cartons: low non-static, non-AMR returns far from dynamic obstacles
        clut_mask = not_static & not_amr & (wz >= 0.12) & (wz <= 0.55) & (d_opt < 5.5)
        clutter_dets: List[Tuple[float, float]] = []
        if np.sum(clut_mask) >= 3:
            cx_pts = wx[clut_mask]
            cy_pts = wy[clut_mask]
            for hdx, hdy, _ in dyn_dets:
                far = ((cx_pts - hdx) ** 2 + (cy_pts - hdy) ** 2) > 0.65 ** 2
                cx_pts, cy_pts = cx_pts[far], cy_pts[far]
            if len(cx_pts) >= 3:
                # Cluster clutter cartons
                used_c = np.zeros(len(cx_pts), dtype=bool)
                for k in range(len(cx_pts)):
                    if used_c[k]:
                        continue
                    d2 = (cx_pts - cx_pts[k]) ** 2 + (cy_pts - cy_pts[k]) ** 2
                    grp = (~used_c) & (d2 < 0.65 ** 2)
                    used_c |= grp
                    if np.sum(grp) >= 3:
                        clutter_dets.append((float(np.median(cx_pts[grp])), float(np.median(cy_pts[grp]))))

        if (not readonly) and abs(self.w_est[i]) < 0.35:
            for cx, cy_c in clutter_dets:
                if any(math.hypot(cx - tr["x"], cy_c - tr["y"]) < 0.70 for tr in self.dyn_tracks):
                    continue
                key = (int(math.floor(cx * 2.0)), int(math.floor(cy_c * 2.0)))
                sx_c, sy_c, cnt = self.clutter_cells.get(key, (0.0, 0.0, 0))
                if cnt < 20:
                    self.clutter_cells[key] = (sx_c + cx, sy_c + cy_c, cnt + 1)

        return dyn_dets, clutter_dets, False

    def _fuse_dets(self, dets: List[Tuple[float, float, str]]) -> List[Tuple[float, float, str]]:
        """Merge simultaneous cross-robot/multi-face detections within 0.52 m at the same timestamp."""
        if len(dets) <= 1:
            return dets
        fused: List[Tuple[float, float, str]] = []
        used = [False] * len(dets)
        for a in range(len(dets)):
            if used[a]:
                continue
            used[a] = True
            ax, ay, ak = dets[a]
            xs_c = [ax]
            ys_c = [ay]
            c_cnt = 1 if ak == "cart" else 0
            h_cnt = 1 if ak != "cart" else 0
            has_tall = (ak == "human_tall")
            for b in range(a + 1, len(dets)):
                if used[b]:
                    continue
                bx, by, bk = dets[b]
                if math.hypot(bx - ax, by - ay) < 0.52:
                    used[b] = True
                    xs_c.append(bx)
                    ys_c.append(by)
                    if bk == "cart":
                        c_cnt += 1
                    else:
                        h_cnt += 1
                    if bk == "human_tall":
                        has_tall = True
            if has_tall:
                f_kind = "human_tall"
            elif c_cnt > h_cnt:
                f_kind = "cart"
            else:
                f_kind = "human"
            fused.append((sum(xs_c) / len(xs_c), sum(ys_c) / len(ys_c), f_kind))
        return fused

    def _segment_clear_of_racks(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        for step in (0.20, 0.40, 0.60, 0.80):
            px = x0 + step * (x1 - x0)
            py = y0 + step * (y1 - y0)
            for rx0, ry0, rx1, ry1, _ in self.racks:
                if (rx0 - 0.08) <= px <= (rx1 + 0.08) and (ry0 - 0.08) <= py <= (ry1 + 0.08):
                    return False
        return True

    def _in_active_fov(self, tx: float, ty: float, per_robot_bo: List[bool]) -> bool:
        for i in range(NUM_ROBOTS):
            if per_robot_bo[i]:
                continue
            rx, ry, ryaw = self.pose[i]
            cx = rx + CAM_NOM_X * math.cos(ryaw) - CAM_NOM_Y * math.sin(ryaw)
            cy = ry + CAM_NOM_X * math.sin(ryaw) + CAM_NOM_Y * math.cos(ryaw)
            dx, dy = tx - cx, ty - cy
            d = math.hypot(dx, dy)
            if 0.70 <= d <= 5.5:
                ang = abs(wrap_angle(math.atan2(dy, dx) - (ryaw + self.cam_yaw[i])))
                if ang < 0.54 and self._segment_clear_of_racks(cx, cy, tx, ty):
                    return True
        return False

    def _update_tracks(
        self, tracks: List[Dict], dets: List[Tuple[float, float, str]], t: int,
        per_robot_bo: Optional[List[bool]] = None,
    ) -> List[Dict]:
        alive = []
        bo_flags = per_robot_bo if per_robot_bo is not None else [False] * NUM_ROBOTS
        for tr in tracks:
            age = t - tr["last_t"]
            min_r_d = min(math.hypot(tr["x"] - self.pose[k][0], tr["y"] - self.pose[k][1]) for k in range(NUM_ROBOTS))
            hits = tr.get("hits", 1)
            in_fov = self._in_active_fov(tr["x"], tr["y"], bo_flags)
            last_in_fov = self._in_active_fov(tr["last_x"], tr["last_y"], bo_flags)
            if age >= 6 and in_fov and last_in_fov:
                continue
            speed = math.hypot(tr["vx"], tr["vy"])
            near_occl = (min_r_d < 3.40) and (not in_fov)
            if tr.get("kind") == "cart":
                max_age = 45 if (near_occl and hits >= 3) else (25 if hits >= 2 else 10)
            elif hits >= 5 and speed < 0.12:
                if min_r_d < 0.62:
                    max_age = 10
                elif near_occl and min_r_d >= 0.72 and hits >= 12:
                    tr_sd = float(self._dist_to_static_walls(np.array([tr["x"]]), np.array([tr["y"]]))[0])
                    is_conf_human = tr.get("tall_confirmed", False) or (tr.get("human_votes", 0) >= 12 and tr.get("cart_votes", 0) <= 1)
                    max_age = 140 if (is_conf_human and tr_sd >= 0.25) else 45
                else:
                    max_age = 38 if near_occl else 28
            elif near_occl and hits >= 3:
                max_age = 60 if (min_r_d < 2.20 and hits >= 5) else 45
            elif hits >= 10 and tr.get("cons_moving", False):
                max_age = 36
            else:
                max_age = 36 if (min_r_d < 3.0 and hits >= 4) else (28 if hits >= 2 else 18)
            if age <= max_age:
                if tr.get("kind") == "cart" and tr.get("cons_moving", False) and age <= 34:
                    decay = 0.985
                    tr["vx"] *= decay
                    tr["vy"] *= decay
                elif near_occl and (speed >= 0.30 or tr.get("cons_moving", False)) and age <= 14:
                    decay = 0.97
                    tr["vx"] *= decay
                    tr["vy"] *= decay
                elif (not tr.get("cons_moving", False)) or (age > 14 and min_r_d < 1.8 and hits >= 5 and speed < 0.25) or (age > 20):
                    decay = 0.72 if not tr.get("cons_moving", False) else 0.84
                    tr["vx"] *= decay
                    tr["vy"] *= decay
                nx = tr["x"] + tr["vx"] * DT
                ny = tr["y"] + tr["vy"] * DT
                if not self._in_known_static(np.array([nx]), np.array([ny]), margin=0.05)[0]:
                    tr["x"], tr["y"] = nx, ny
                elif not self._in_known_static(np.array([nx]), np.array([tr["y"]]), margin=0.05)[0]:
                    tr["x"] = nx
                    tr["vy"] *= 0.2
                elif not self._in_known_static(np.array([tr["x"]]), np.array([ny]), margin=0.05)[0]:
                    tr["y"] = ny
                    tr["vx"] *= 0.2
                else:
                    tr["vx"] *= 0.2
                    tr["vy"] *= 0.2
                alive.append(tr)

        fused_dets = self._fuse_dets(dets)
        if not fused_dets:
            return alive

        # Strict 1-to-1 greedy nearest-neighbor assignment (prevents cross-human merging or intra-tick updates)
        pairs: List[Tuple[float, int, int]] = []
        for ti, tr in enumerate(alive):
            for di, (dx, dy, _) in enumerate(fused_dets):
                d = math.hypot(tr["x"] - dx, tr["y"] - dy)
                gate = 0.85 if (t - tr["last_t"]) > 5 else 0.68
                if d < gate:
                    pairs.append((d, ti, di))
        pairs.sort(key=lambda item: item[0])

        matched_tr = set()
        matched_det = set()
        for d, ti, di in pairs:
            if ti in matched_tr or di in matched_det:
                continue
            matched_tr.add(ti)
            matched_det.add(di)
            tr = alive[ti]
            dx, dy, kind = fused_dets[di]
            dt_obs = max(1, t - tr["last_t"]) * DT
            vx_m = float(np.clip((dx - tr["last_x"]) / dt_obs, -1.65, 1.65))
            vy_m = float(np.clip((dy - tr["last_y"]) / dt_obs, -1.65, 1.65))
            hits_new = tr.get("hits", 1) + 1
            speed_old_sq = tr["vx"] * tr["vx"] + tr["vy"] * tr["vy"]
            speed_new_v = math.hypot(vx_m, vy_m)
            occl_edge = (
                tr.get("cons_moving", False)
                and hits_new >= 6
                and speed_old_sq >= (0.42 * 0.42)
                and ((vx_m * tr["vx"] + vy_m * tr["vy"]) < 0.05 or speed_new_v < 0.25)
                and float(self._dist_to_static_walls(np.array([dx]), np.array([dy]))[0]) < 0.72
            )
            if occl_edge:
                tr["vx"] *= 0.96
                tr["vy"] *= 0.96
            elif d < 0.50:
                if hits_new == 2:
                    tr["vx"], tr["vy"] = vx_m, vy_m
                elif hits_new == 3:
                    tr["vx"] = 0.30 * tr["vx"] + 0.70 * vx_m
                    tr["vy"] = 0.30 * tr["vy"] + 0.70 * vy_m
                else:
                    speed_old = math.hypot(tr["vx"], tr["vy"])
                    speed_new = math.hypot(vx_m, vy_m)
                    if speed_old < 0.25 and speed_new > 0.45:
                        w_v = 0.55
                    elif hits_new >= 8 and (tr["vx"] * vx_m + tr["vy"] * vy_m) < -0.15:
                        w_v = 0.15
                    else:
                        w_v = 0.28
                    tr["vx"] = (1.0 - w_v) * tr["vx"] + w_v * vx_m
                    tr["vy"] = (1.0 - w_v) * tr["vy"] + w_v * vy_m
            tr["x"] = 0.30 * tr["x"] + 0.70 * dx
            tr["y"] = 0.30 * tr["y"] + 0.70 * dy
            tr["last_x"] = dx
            tr["last_y"] = dy
            tr["last_t"] = t
            tr["hits"] = hits_new
            ph = tr.setdefault("pos_hist", [])
            ph.append((t, dx, dy))
            if len(ph) > 12:
                del ph[0]
            if len(ph) >= 6 and (t - ph[0][0]) >= 5:
                dt_w = (t - ph[0][0]) * DT
                net_d = math.hypot(dx - ph[0][1], dy - ph[0][2])
                sp_w = net_d / dt_w
                sp_recent = math.hypot(dx - ph[-3][1], dy - ph[-3][2]) / max(DT, (t - ph[-3][0]) * DT)
                if occl_edge and sp_w >= 0.40:
                    tr["cons_moving"] = True
                else:
                    tr["cons_moving"] = (t >= 12) and ((sp_w >= 0.30 and sp_recent >= 0.26 and net_d >= 0.24) or (sp_recent >= 0.48 and hits_new >= 6))
                    if sp_w < 0.20 and sp_recent < 0.28:
                        tr["vx"] = 0.0
                        tr["vy"] = 0.0
                        tr["cons_moving"] = False
                    elif sp_w < 0.24 and sp_recent < 0.28 and net_d < 0.26:
                        # Reject single-tick occlusion-edge noise when track has been stationary
                        tr["vx"] = 0.0
                        tr["vy"] = 0.0
                        tr["cons_moving"] = False
            else:
                tr["cons_moving"] = False
            if kind == "cart":
                tr["cart_votes"] = tr.get("cart_votes", 0) + 1
            else:
                tr["human_votes"] = tr.get("human_votes", 0) + 1
                if kind == "human_tall":
                    tr["tall_confirmed"] = True
            if tr.get("tall_confirmed", False):
                tr["kind"] = "human"
            else:
                tr["kind"] = "cart" if tr.get("cart_votes", 0) >= 2 else "human"

        for di, (dx, dy, kind) in enumerate(fused_dets):
            if di in matched_det:
                continue
            tr_kind = "cart" if kind == "cart" else "human"
            alive.append({
                "x": dx, "y": dy, "vx": 0.0, "vy": 0.0,
                "last_x": dx, "last_y": dy, "last_t": t, "hits": 1, "kind": tr_kind,
                "cart_votes": 1 if kind == "cart" else 0,
                "human_votes": 1 if kind != "cart" else 0,
                "tall_confirmed": False,
                "pos_hist": [(t, dx, dy)],
            })
        return alive

    def _corridor_coords(self, cor: Dict, x: float, y: float, yaw: float) -> Tuple[float, float, float, float]:
        ux, uy = math.cos(yaw), math.sin(yaw)
        if cor["axis"] == 1:
            return x, y, ux, uy
        return y, x, uy, ux

    def _corridor_dist_to_mouth(self, i: int, cor: Dict) -> float:
        x, y, yaw = self.pose[i]
        c, s, _, _ = self._corridor_coords(cor, x, y, yaw)
        dc = 0.0 if cor["c0"] <= c <= cor["c1"] else min(abs(c - cor["c0"]), abs(c - cor["c1"]))
        if cor["s0"] <= s <= cor["s1"]:
            return dc
        ds = min(abs(s - cor["s0"]), abs(s - cor["s1"]))
        return math.hypot(dc, ds)

    def _robot_in_corridor_shaft(self, i: int, cor: Dict) -> bool:
        x, y, yaw = self.pose[i]
        c, s, _, u_s = self._corridor_coords(cor, x, y, yaw)
        if not ((cor["c0"] - 0.35) <= c <= (cor["c1"] + 0.35)):
            return False
        for ax0, ay0, ax1, ay1 in cor["segs"]:
            if (ax0 - 0.25) <= x <= (ax1 + 0.25) and (ay0 - 0.25) <= y <= (ay1 + 0.25):
                return True
        if cor["s0"] <= s <= cor["s1"]:
            return abs(u_s) > 0.65
        if (cor["s0"] - 1.35) <= s < cor["s0"]:
            return u_s > 0.45
        if cor["s1"] < s <= (cor["s1"] + 1.35):
            return u_s < -0.45
        return False

    def _corridor_approach_info(self, i: int, cor: Dict, near_owner: Optional[int] = None) -> Tuple[bool, float]:
        x, y, yaw = self.pose[i]
        c, s, u_c, u_s = self._corridor_coords(cor, x, y, yaw)
        if (cor["s0"] + 2.7) <= s <= (cor["s1"] - 2.7) and abs(u_s) < 0.55:
            if near_owner is not None and self.v_est[near_owner] > 0.20:
                ox, oy, oyaw = self.pose[near_owner]
                oc, os_v, _, u_s_o = self._corridor_coords(cor, ox, oy, oyaw)
                if (cor["c0"] - 0.35) <= oc <= (cor["c1"] + 0.35) and abs(u_s_o) > 0.65:
                    dist_along = (s - os_v) * (1.0 if u_s_o > 0 else -1.0)
                    if -0.20 <= dist_along <= 3.60:
                        if (cor["c0"] - 2.55) <= c <= (cor["c0"] - 0.55) and u_c > 0.45:
                            return True, max(0.0, (cor["c0"] - 1.18) - c - 0.25)
                        if (cor["c1"] + 0.55) <= c <= (cor["c1"] + 2.55) and u_c < -0.45:
                            return True, max(0.0, c - (cor["c1"] + 1.18) - 0.25)
                        # Past outer standoff (< 0.55 m): yield only if owner is within 1.22 m along corridor axis
                        if abs(s - os_v) < 1.22:
                            if (cor["c0"] - 0.55) < c <= (cor["c0"] + 0.15) and u_c > 0.45:
                                return True, 0.0
                            if (cor["c1"] - 0.15) <= c < (cor["c1"] + 0.55) and u_c < -0.45:
                                return True, 0.0
            return False, 0.0
        # Already moving away from the corridor along s
        if s < cor["s0"] - 0.2 and u_s < -0.25:
            return False, 0.0
        if s > cor["s1"] + 0.2 and u_s > 0.25:
            return False, 0.0
        # Heading straight into mouth inside the shaft column
        if (cor["c0"] - 0.35) <= c <= (cor["c1"] + 0.35):
            if (cor["s0"] - 2.4) <= s <= (cor["s0"] + 0.3) and u_s > 0.45:
                return True, max(0.0, (cor["s0"] - 0.65) - s)
            if (cor["s1"] - 0.3) <= s <= (cor["s1"] + 2.4) and u_s < -0.45:
                return True, max(0.0, s - (cor["s1"] + 0.65))
        # Outer ends (s < s0 or s > s1): cover both inner and outer lanes so waiting AMRs stop clear of shaft exits
        outer_end = (s < cor["s0"] - 0.1 or s > cor["s1"] + 0.1)
        if outer_end:
            on_cross_adj = ((cor["s0"] - 2.65) <= s <= (cor["s0"] + 0.35)) or ((cor["s1"] - 0.35) <= s <= (cor["s1"] + 2.65))
        else:
            adj_lim = 1.22
            if near_owner is not None:
                ox, oy, _ = self.pose[near_owner]
                _, os_v, _, _ = self._corridor_coords(cor, ox, oy, 0.0)
                if (s < cor["s0"] and (os_v - cor["s0"]) < 2.2) or (s > cor["s1"] and (cor["s1"] - os_v) < 2.2):
                    adj_lim = 2.25
            on_cross_adj = ((cor["s0"] - adj_lim) <= s <= (cor["s0"] + 0.35)) or ((cor["s1"] - 0.35) <= s <= (cor["s1"] + adj_lim))
        if on_cross_adj:
            standoff = 1.38 if outer_end else 0.95
            if (cor["c0"] - 2.75) <= c <= (cor["c0"] + 0.65) and u_c > 0.45:
                return True, max(0.0, (cor["c0"] - standoff) - c - 0.30)
            if (cor["c1"] - 0.65) <= c <= (cor["c1"] + 2.75) and u_c < -0.45:
                return True, max(0.0, c - (cor["c1"] + standoff) - 0.30)
            heading_into = ((s < cor["s0"] - 0.1) and u_s > 0.35) or ((s > cor["s1"] + 0.1) and u_s < -0.35)
            if heading_into:
                for dist in (0.7, 1.3):
                    lc = c + dist * u_c
                    ls = s + dist * u_s
                    if (cor["c0"] - 0.35) <= lc <= (cor["c1"] + 0.35) and (cor["s0"] - 1.45 <= ls <= cor["s0"] + 0.4 or cor["s1"] - 0.4 <= ls <= cor["s1"] + 1.45):
                        return True, 0.0
        return False, 0.0

    def _robot_approaching_corridor_mouth(self, i: int, cor: Dict, near_owner: Optional[int] = None) -> bool:
        return self._corridor_approach_info(i, cor, near_owner=near_owner)[0]

    def _safe_decel_est(self, i: int, wet_ahead: bool) -> Tuple[float, float, float]:
        m = self.est_mass[i]
        mu = self.mu_wet_est if wet_ahead else 1.00
        if m < 1.0:
            a_brk = min(3.20, 3.00 * mu)
            return 0.88 * a_brk, 9.9, 9.9
        m_tot = 120.0 + m
        ratio = 120.0 / m_tot
        a_brk = min(2.40 * (ratio ** 0.52), 2.40 * mu * (ratio ** 0.30))
        a_spill = 1.65 - 0.00225 * m
        a_lat = 0.74 * a_spill
        # Braking deceleration depends on surface friction; pallet longitudinal spill limit does not
        return 0.85 * min(a_brk, a_spill), 0.88 * a_spill, 0.88 * a_lat

    def _predict_after_delay(self, i: int, v_cur: float, wet_now: bool) -> Tuple[float, float, float]:
        """Predict upper-bound speed after queued delayed commands before current choice takes effect."""
        m_est = self.est_mass[i]
        mu_acc = 1.00  # upper-bound positive acceleration (conservative when leaving wet onto dry)
        mu_brk = self.mu_wet_est if wet_now else 1.00
        if m_est < 1.0:
            tau_est = 0.085
            a_acc = min(2.65, 2.65 * mu_acc)
            a_brk = min(3.20, 3.00 * mu_brk)
        else:
            m_tot = 120.0 + m_est
            ratio = 120.0 / m_tot
            tau_est = 0.11 * ((m_tot / 120.0) ** 0.45)
            a_acc = min(1.85 * (ratio ** 0.72), 2.1 * mu_acc)
            a_brk = min(2.40 * (ratio ** 0.52), 2.40 * mu_brk * (ratio ** 0.30))
        alpha_est = DT / (tau_est + DT)
        d_lag = self.delay_steps[i]
        v_p = v_cur
        # Replay the d_lag commands already in the pipeline
        hist = self.cmd_hist[i]
        for k in range(d_lag):
            idx = len(hist) - d_lag + k
            v_des = hist[idx][0] if idx >= 0 else 0.0
            dv_raw = (v_des - v_p) * (alpha_est / DT)
            a_act = min(dv_raw, a_acc) if dv_raw >= 0.0 else max(dv_raw, -a_brk)
            v_p = max(0.0, v_p + a_act * DT)
        return v_p, alpha_est, tau_est

    def _snapshot_state(self) -> Tuple:
        return (
            self.cam_roll[:], self.cam_pitch[:], self.cam_yaw[:], self.cam_z[:],
            self.cam_cal_samples[:], self.cam_yaw_samples[:],
            [p[:] for p in self.pose],
            [None if o is None else o[:] for o in self.prev_odom],
            [h[:] for h in self.cmd_hist],
            self.delay_steps[:], self.delay_locked[:],
            self.v_est[:], self.w_est[:], self.wheel_scale[:], self.gyro_bias[:],
            [g[:] for g in self.gyro_samples], self.imu_v_int[:], [s[:] for s in self.scale_samples],
            self.est_mass[:], self.near_station_flag[:], self.prev_v_cmd[:], self.mass_obs_count[:],
            self.floor_bin_sum.copy(), self.floor_bin_cnt.copy(),
            self.k_ir, self.ir_floor_dry, self.wet_sheen_samples[:], self.mu_wet_est,
            self.wet_cells.copy(), self.clutter_cells.copy(), self.seen_cells.copy(),
            [dict(tr, pos_hist=tr["pos_hist"][:]) for tr in self.dyn_tracks],
            self.corridor_owner.copy(),
        )

    def _restore_state(self, st: Tuple) -> None:
        (
            cam_roll, cam_pitch, cam_yaw, cam_z,
            cam_cal_samples, cam_yaw_samples,
            pose, prev_odom, cmd_hist,
            delay_steps, delay_locked,
            v_est, w_est, wheel_scale, gyro_bias,
            gyro_samples, imu_v_int, scale_samples,
            est_mass, near_station_flag, prev_v_cmd, mass_obs_count,
            floor_bin_sum, floor_bin_cnt,
            k_ir, ir_floor_dry, wet_sheen_samples, mu_wet_est,
            wet_cells, clutter_cells, seen_cells,
            dyn_tracks, corridor_owner,
        ) = st
        self.cam_roll = cam_roll[:]
        self.cam_pitch = cam_pitch[:]
        self.cam_yaw = cam_yaw[:]
        self.cam_z = cam_z[:]
        self.cam_cal_samples = cam_cal_samples[:]
        self.cam_yaw_samples = cam_yaw_samples[:]
        self.pose = [p[:] for p in pose]
        self.prev_odom = [None if o is None else o[:] for o in prev_odom]
        self.cmd_hist = [h[:] for h in cmd_hist]
        self.delay_steps = delay_steps[:]
        self.delay_locked = delay_locked[:]
        self.v_est = v_est[:]
        self.w_est = w_est[:]
        self.wheel_scale = wheel_scale[:]
        self.gyro_bias = gyro_bias[:]
        self.gyro_samples = [g[:] for g in gyro_samples]
        self.imu_v_int = imu_v_int[:]
        self.scale_samples = [s[:] for s in scale_samples]
        self.est_mass = est_mass[:]
        self.near_station_flag = near_station_flag[:]
        self.prev_v_cmd = prev_v_cmd[:]
        self.mass_obs_count = mass_obs_count[:]
        self.floor_bin_sum = floor_bin_sum.copy()
        self.floor_bin_cnt = floor_bin_cnt.copy()
        self.k_ir = k_ir
        self.ir_floor_dry = ir_floor_dry
        self.wet_sheen_samples = wet_sheen_samples[:]
        self.mu_wet_est = mu_wet_est
        self.wet_cells = wet_cells.copy()
        self.clutter_cells = clutter_cells.copy()
        self.seen_cells = seen_cells.copy()
        self.dyn_tracks = [dict(tr, pos_hist=tr["pos_hist"][:]) for tr in dyn_tracks]
        self.corridor_owner = corridor_owner.copy()

    def _step_forward(self, robots: List[Dict], t: int, readonly: bool = False) -> List[float]:
        for i, rob in enumerate(robots):
            self._update_pose_and_load(i, rob, t)

        all_dyn_dets: List[Tuple[float, float, str]] = []
        per_robot_dyn_dets: List[List[Tuple[float, float, str]]] = []
        per_robot_c_dets: List[List[Tuple[float, float]]] = []
        per_robot_bo: List[bool] = []
        for i, rob in enumerate(robots):
            d_dets, c_dets, in_bo = self._process_perception(i, rob, t, readonly=readonly)
            per_robot_dyn_dets.append(d_dets)
            per_robot_c_dets.append(c_dets)
            per_robot_bo.append(in_bo)
            all_dyn_dets.extend(d_dets)

        self.dyn_tracks = self._update_tracks(self.dyn_tracks, all_dyn_dets, t, per_robot_bo)

        for c_idx, cor in enumerate(self.corridors):
            owner = self.corridor_owner.get(c_idx)
            if owner is not None:
                ox, oy, oyaw = self.pose[owner]
                oc, os_v, u_c_o, u_s_o = self._corridor_coords(cor, ox, oy, oyaw)
                # Hold ownership inside rack segments and up to 0.65 m past outer ends
                exiting_outer = (
                    ((cor["s0"] - 0.65) <= os_v < cor["s0"] and u_s_o < -0.45)
                    or (cor["s1"] < os_v <= (cor["s1"] + 0.65) and u_s_o > 0.45)
                ) and ((cor["c0"] - 0.55) <= oc <= (cor["c1"] + 0.55))
                near_seg_mouth = any(
                    ((cor["c0"] - 0.52) <= oc <= (cor["c1"] + 0.52))
                    and ((ax0 - 0.42 <= ox <= ax1 + 0.42) if cor["axis"] == 0 else (ay0 - 0.42 <= oy <= ay1 + 0.42))
                    and abs(u_s_o) > 0.35
                    for ax0, ay0, ax1, ay1 in cor["segs"]
                )
                still_in = self._robot_in_corridor_shaft(owner, cor) or near_seg_mouth or exiting_outer
                if not still_in:
                    self.corridor_owner[c_idx] = None
            if self.corridor_owner.get(c_idx) is None:
                cands = [
                    (self._corridor_dist_to_mouth(i, cor), i)
                    for i in range(NUM_ROBOTS)
                    if self._robot_in_corridor_shaft(i, cor)
                ]
                if cands:
                    cands.sort()
                    self.corridor_owner[c_idx] = cands[0][1]

        scales = []
        for i, rob in enumerate(robots):
            s_i = self._compute_scale(i, rob, robots, per_robot_dyn_dets[i], per_robot_c_dets[i], per_robot_bo[i], t)
            scales.append(s_i)
            if not readonly:
                self.cmd_hist[i].append((s_i * float(rob["v_cmd"]), s_i * float(rob["w_cmd"])))
        return scales

    def act(self, obs: Dict) -> List[float]:
        t = int(obs["t"])
        if "floor" in obs and obs["floor"] is not None:
            self.floor = obs["floor"]
            self.bounds = tuple(self.floor["bounds"])
            self.racks = [tuple(r) for r in self.floor["racks"]]
            self.narrow_aisles = [tuple(na) for na in self.floor["narrow_aisles"]]
            self.stations = list(self.floor["stations"])
            self._build_map_segments()

        robots = obs["robots"]

        if t == self.last_t and self._pre_step_state is not None:
            # Order-agnostic repeated-t evaluation: restore pre-t state, run read-only
            # perception and scale computation, then restore post-t state. Keep the
            # upper-bound queued command max(s_1, s_2) so anti-spill and braking
            # lookahead stay conservative regardless of which reply was applied.
            self._restore_state(self._pre_step_state)
            scales = self._step_forward(robots, t, readonly=True)
            if self._post_step_state is not None:
                self._restore_state(self._post_step_state)
            if self._last_scales is not None:
                for i, rob in enumerate(robots):
                    s_hi = max(self._last_scales[i], scales[i])
                    self._last_scales[i] = s_hi
                    if self.cmd_hist[i]:
                        self.cmd_hist[i][-1] = (s_hi * float(rob["v_cmd"]), s_hi * float(rob["w_cmd"]))
                self._post_step_state = self._snapshot_state()
            return scales

        self.last_t = t
        self._pre_step_state = self._snapshot_state()
        scales = self._step_forward(robots, t, readonly=False)
        self._last_scales = scales[:]
        self._post_step_state = self._snapshot_state()
        return scales

    def _compute_scale(
        self, i: int, rob: Dict, all_robs: List[Dict],
        own_dyn_dets: List[Tuple[float, float, str]],
        own_c_dets: List[Tuple[float, float]],
        in_blackout: bool,
        t: int,
    ) -> float:
        rx, ry, ryaw = self.pose[i]
        v_cur = self.v_est[i]
        v_cmd = float(rob["v_cmd"])
        w_cmd = float(rob["w_cmd"])
        if v_cmd < 1e-4 and abs(w_cmd) < 1e-4:
            return 1.0

        wet_now = self._is_wet(rx, ry)
        wet_ahead = wet_now
        if not wet_ahead:
            for look in (0.7, 1.4, 2.2, 3.0):
                if self._is_wet(rx + look * math.cos(ryaw), ry + look * math.sin(ryaw)):
                    wet_ahead = True
                    break

        a_safe, a_spill, a_lat_lim = self._safe_decel_est(i, wet_ahead)
        m_est = self.est_mass[i]
        v_after_lag, alpha_est, tau_est = self._predict_after_delay(i, v_cur, wet_now)
        v_next_pred = max(0.0, v_after_lag)
        v_pred_hi = max(0.0, v_after_lag) + 0.020

        s_lat_cap = 1.0
        if m_est > 1.0:
            if abs(w_cmd) > 0.04:
                # Predict 3-step v*w under candidate s so low-speed turns aren't needlessly throttled
                s_cand = 1.0
                for s_try in (1.0, 0.88, 0.76, 0.65, 0.54, 0.44, 0.34, 0.24, 0.14):
                    vp, wp = v_next_pred, self.w_est[i]
                    ok_lat = True
                    for _ in range(3):
                        vp = max(0.0, vp + alpha_est * (s_try * v_cmd - vp))
                        wp = wp + alpha_est * (s_try * w_cmd - wp)
                        if vp * abs(wp) > a_lat_lim:
                            ok_lat = False
                            break
                    if ok_lat:
                        s_cand = s_try
                        break
                else:
                    s_cand = 0.10
                s_lat_cap = s_cand
            elif len(self.cmd_hist[i]) >= 1 and v_cmd < self.cmd_hist[i][-1][0] - 0.02 and v_next_pred > 0.70:
                s_lat_cap = min(1.0, max(0.68, (v_next_pred - 0.55 * a_spill * DT) / max(1e-4, v_cmd)))

        v_max_allowed = min(v_cmd, s_lat_cap * v_cmd)
        if m_est > 1.0:
            # Cap loaded speed so stopping distance fits within the 2.65 m lookahead horizon
            t_hor = self.delay_steps[i] * DT + tau_est
            v_hor = (-t_hor + math.sqrt(t_hor * t_hor + 2.0 * 2.65 / a_safe)) * a_safe
            v_max_allowed = min(v_max_allowed, max(1.48, v_hor))
        if wet_ahead:
            t_w = self.delay_steps[i] * DT + tau_est
            d_w = 0.96 if m_est < 1.0 else 1.05
            v_w = (-t_w + math.sqrt(t_w * t_w + 2.0 * d_w / a_safe)) * a_safe
            v_max_allowed = min(v_max_allowed, max(0.78, v_w))

        # Sight-distance speed cap near rack corners (1.18 m stopping budget at blind junctions)
        ux_r, uy_r = math.cos(ryaw), math.sin(ryaw)
        near_corner = False
        for rx0, ry0, rx1, ry1, _ in self.racks:
            for cx_r, cy_r in ((rx0, ry0), (rx0, ry1), (rx1, ry0), (rx1, ry1)):
                fwd_rc = (cx_r - rx) * ux_r + (cy_r - ry) * uy_r
                lat_rc = abs(-(cx_r - rx) * uy_r + (cy_r - ry) * ux_r)
                if -0.2 < fwd_rc < 2.6 and lat_rc < 1.32:
                    near_corner = True
                    break
            if near_corner:
                break
        if near_corner:
            t_sight = self.delay_steps[i] * DT + tau_est
            v_sight = (-t_sight + math.sqrt(t_sight * t_sight + 2.0 * 1.18 / a_safe)) * a_safe
            v_max_allowed = min(v_max_allowed, max(0.85, v_sight))

        # Combine persistent multi-robot tracks + immediate close teammate sightings + own detections
        cand_dyn = [
            (tr["x"], tr["y"], tr["vx"], tr["vy"], tr["kind"], t - tr["last_t"], tr.get("hits", 1), bool(tr.get("cons_moving", False)))
            for tr in self.dyn_tracks
            if tr.get("hits", 1) >= 2 or ((t - tr["last_t"]) == 0 and math.hypot(tr["x"] - rx, tr["y"] - ry) < 3.8)
        ]
        for hx, hy, kind in own_dyn_dets:
            if not any(math.hypot(tx - hx, ty - hy) < 0.65 and th >= 2 for tx, ty, _, _, _, _, th, _ in cand_dyn):
                cand_dyn.append((hx, hy, 0.0, 0.0, kind, 0, 1, False))

        ux_r, uy_r = math.cos(ryaw), math.sin(ryaw)
        lag_extra = 0.12 if self.delay_steps[i] >= 2 else 0.0
        for hx, hy, hvx, hvy, kind, age_ticks, tr_hits, tr_cm in cand_dyn:
            age_s = age_ticks * DT
            if kind == "cart":
                # Uncommunicating moving utility cart: keep >= AMR_MIN_CLEARANCE + stopping margin
                c_speed = math.hypot(hvx, hvy)
                wet_c_pad = 0.16 if wet_ahead else 0.0
                v_c_snap = 0.42 if wet_ahead else 0.36
                if c_speed > 0.25:
                    dx_c, dy_c = hx - rx, hy - ry
                    lat_cc = -dx_c * uy_r + dy_c * ux_r
                    vlat_c = -hvx * uy_r + hvy * ux_r
                    if abs(vlat_c) > 0.20 and (lat_cc * vlat_c) < 0.0:
                        t_cross_c = -lat_cc / vlat_c
                        if 0.0 < t_cross_c <= 3.2:
                            fwd_cross_c = (dx_c + hvx * t_cross_c) * ux_r + (dy_c + hvy * t_cross_c) * uy_r
                            if 0.25 <= fwd_cross_c <= 4.2:
                                t_arr_c = max(0.0, fwd_cross_c - 1.35) / max(0.45, max(v_cur, 0.85 * v_cmd))
                                if t_arr_c <= t_cross_c + 0.75:
                                    avail_cc = max(0.0, fwd_cross_c - (1.32 + wet_c_pad + v_next_pred * (0.28 + lag_extra)))
                                    v_lcc = math.sqrt(2.0 * a_safe * avail_cc) if avail_cc > 0.0 else 0.0
                                    v_max_allowed = 0.0 if (avail_cc <= 0.08 or v_lcc < v_c_snap) else min(v_max_allowed, v_lcc)
                for tau in (0.0, 0.3, 0.6, 1.0, 1.4, 1.8, 2.3):
                    px_c = hx + hvx * tau
                    py_c = hy + hvy * tau
                    px_r = rx + max(v_cur, 0.55 * v_cmd) * ux_r * tau
                    py_r = ry + max(v_cur, 0.55 * v_cmd) * uy_r * tau
                    dx = px_c - px_r
                    dy = py_c - py_r
                    dist = math.hypot(dx, dy)
                    if dist > 6.5:
                        continue
                    edge_c = max(0.0, dist - (AMR_RADIUS + CART_RADIUS))
                    if tau == 0.0:
                        ux, uy = (dx / dist, dy / dist) if dist > 1e-6 else (ux_r, uy_r)
                        cos_rel = ux_r * ux + uy_r * uy
                        v_hum_towards = -(hvx * ux + hvy * uy)
                        v_intent = max(v_next_pred, 0.35 * v_cmd)
                        v_close = (v_intent * ux_r - hvx) * ux + (v_intent * uy_r - hvy) * uy
                        if c_speed < 0.08 and tr_hits >= 5:
                            lat_c0 = abs(-(hx - rx) * uy_r + (hy - ry) * ux_r)
                            if (edge_c >= (AMR_MIN_CLEARANCE + 0.08) and cos_rel < 0.40) or (
                                lat_c0 >= (AMR_RADIUS + CART_RADIUS + AMR_MIN_CLEARANCE + 0.08) and abs(w_cmd) < 0.30
                            ):
                                break
                        cart_pad = 0.25 if (c_speed < 0.10 and tr_hits >= 4) else (0.58 + wet_c_pad)
                        if (cos_rel > 0.15 and v_close > 0.02) or edge_c < 0.50:
                            avail = edge_c - (AMR_MIN_CLEARANCE + cart_pad + max(0.0, v_close) * (0.24 + lag_extra))
                            if avail <= 0.0:
                                v_max_allowed = 0.0
                            else:
                                v_lc = math.sqrt(2.0 * a_safe * avail)
                                if v_lc < v_c_snap and (c_speed >= 0.15 or edge_c < 0.52):
                                    v_max_allowed = 0.0
                                else:
                                    v_max_allowed = min(v_max_allowed, v_lc)
                    elif edge_c < 0.56 and (c_speed >= 0.10 or math.hypot(px_c - rx, py_c - ry) - (AMR_RADIUS + CART_RADIUS) < 0.40):
                        d_conf = max(0.0, math.hypot(px_c - rx, py_c - ry) - (AMR_RADIUS + CART_RADIUS))
                        avail = d_conf - (AMR_MIN_CLEARANCE + (0.28 if c_speed < 0.10 else (0.68 + wet_c_pad)) + v_next_pred * (0.28 + lag_extra))
                        if avail <= 0.0:
                            v_max_allowed = 0.0
                        else:
                            v_lc = math.sqrt(2.0 * a_safe * avail)
                            if v_lc < v_c_snap and (c_speed >= 0.15 or d_conf < 0.50):
                                v_max_allowed = 0.0
                            else:
                                v_max_allowed = min(v_max_allowed, v_lc)
                continue

            # Human speed-and-separation guard (vest and matte pickers)
            h_speed = math.hypot(hvx, hvy)
            is_moving_h = h_speed > 0.15
            unc_pad = min(0.32, max(0.10, h_speed) * age_s) if (age_s > 0.25 and (is_moving_h or age_s < 2.5)) else (0.16 if age_s > 0.25 else 0.0)
            if h_speed > 0.25:
                dx_h, dy_h = hx - rx, hy - ry
                lat_c0 = -dx_h * uy_r + dy_h * ux_r
                vlat_h = -hvx * uy_r + hvy * ux_r
                if abs(vlat_h) > 0.20 and (lat_c0 * vlat_h) < 0.0:
                    t_cross = -lat_c0 / vlat_h
                    if 0.0 < t_cross <= 3.2:
                        fwd_cross = (dx_h + hvx * t_cross) * ux_r + (dy_h + hvy * t_cross) * uy_r
                        if 0.25 <= fwd_cross <= 3.8:
                            t_arr = max(0.0, fwd_cross - 0.88) / max(0.45, max(v_cur, 0.85 * v_cmd))
                            if t_arr <= t_cross + 0.65:
                                avail_c = max(0.0, fwd_cross - (0.88 + v_next_pred * (0.28 + lag_extra)))
                                v_max_allowed = 0.0 if avail_c <= 0.05 else min(v_max_allowed, math.sqrt(2.0 * a_safe * avail_c))
            for tau in (0.0, 0.2, 0.5, 0.8, 1.2, 1.6, 2.1, 2.6):
                px_h = hx + hvx * tau
                py_h = hy + hvy * tau
                px_r = rx + max(v_cur, 0.6 * v_cmd) * ux_r * tau
                py_r = ry + max(v_cur, 0.6 * v_cmd) * uy_r * tau
                dx = px_h - px_r
                dy = py_h - py_r
                dist = math.hypot(dx, dy)
                if dist > 6.5:
                    continue
                edge_raw = max(0.0, dist - (AMR_RADIUS + HUMAN_RADIUS))
                if tau == 0.0:
                    if dist > 1e-6:
                        ux, uy = dx / dist, dy / dist
                        cos_rel = ux_r * ux + uy_r * uy
                        v_hum_towards = -(hvx * ux + hvy * uy)
                    else:
                        cos_rel = 1.0
                        v_hum_towards = 1.5
                    lat_0 = abs(-(hx - rx) * uy_r + (hy - ry) * ux_r)
                    in_lane = lat_0 < (AMR_RADIUS + HUMAN_RADIUS + 0.36)
                    if is_moving_h and v_hum_towards > 0.20:
                        v_hum_towards = min(1.38, v_hum_towards + 0.28)
                    if (in_lane or is_moving_h) and v_cur > 0.65 and dist < 4.5 and cos_rel > 0.15 and v_hum_towards > -0.15:
                        v_hum_towards = max(v_hum_towards, 0.45 if v_cur > 1.25 else 0.30)
                    if wet_ahead and (in_lane or is_moving_h) and v_cur > 0.55 and dist < 4.8 and cos_rel > 0.15 and v_hum_towards > -0.15:
                        v_hum_towards = max(v_hum_towards, 0.72)
                    if tr_hits <= 2 and dist < 3.2 and cos_rel > 0.0:
                        v_hum_towards = max(v_hum_towards, 0.90 if tr_hits == 1 else v_hum_towards + 0.30)
                    if age_s > 0.25 and dist < 2.5 and cos_rel > 0.20 and h_speed > 0.18:
                        v_hum_towards = max(v_hum_towards, 0.65)
                    if edge_raw < 0.34 or (v_cur < 0.18 and edge_raw < 0.44 and cos_rel > -0.65) or (v_cur < 0.22 and edge_raw < 0.40 and (cos_rel > -0.25 or is_moving_h)):
                        v_max_allowed = 0.0
                    elif cos_rel <= -0.65 and 0.36 <= edge_raw < 0.95 and (not is_moving_h or v_hum_towards <= 0.0):
                        # Stationary person behind or beside the AMR: creep clear before accelerating
                        v_max_allowed = min(v_max_allowed, 0.22)
                    elif (in_lane or is_moving_h or v_hum_towards > 0.10 or cos_rel > 0.10 or tr_hits <= 2) and (cos_rel > 0.08 or v_hum_towards > 0.08):
                        stat_off_lane = (not is_moving_h) and tr_hits >= 15 and (not tr_cm) and (AMR_RADIUS + HUMAN_RADIUS + 0.28) <= lat_0 < 1.38 and edge_raw < 1.15
                        t_react = HUMAN_REACT_TIME + 0.22 + lag_extra
                        pad_eff = (0.06 if stat_off_lane else unc_pad) if (cos_rel > 0.25 or v_hum_towards > 0.10) else 0.0
                        if stat_off_lane:
                            buf = 0.14
                        elif (not is_moving_h) and tr_hits >= 5 and v_hum_towards < 0.15 and lat_0 >= (AMR_RADIUS + HUMAN_RADIUS + 0.16):
                            buf = 0.10
                        elif not is_moving_h and tr_hits >= 4 and not in_lane:
                            buf = 0.26
                        else:
                            buf = 0.42 if (is_moving_h and v_hum_towards > 0.55) else (0.36 if (is_moving_h or cos_rel > 0.55) else 0.28)
                        avail = (edge_raw - pad_eff) - (HUMAN_SEP_MARGIN + buf + max(0.0, v_hum_towards) * (t_react + 0.22) + v_next_pred * (0.18 + lag_extra))
                        if avail <= 0.0:
                            v_max_allowed = min(v_max_allowed, 0.14) if (stat_off_lane and edge_raw >= 0.42) else 0.0
                        else:
                            b = max(0.10, max(0.0, cos_rel) * t_react)
                            v_lim = (-b + math.sqrt(b * b + 2.0 * avail / a_safe)) * a_safe
                            if stat_off_lane:
                                v_lim = min(v_lim, 0.36)
                            if (not stat_off_lane) and ((v_cur < 0.16 and v_lim < 0.28) or (m_est < 1.0 and v_cur > 0.45 and v_lim < 0.22)):
                                v_lim = 0.0
                            v_max_allowed = min(v_max_allowed, max(0.14 if (stat_off_lane and edge_raw >= 0.42) else 0.0, v_lim))
                else:
                    # Future conflict guard: only constrain if robot trajectory closes into human's lane
                    edge_fut = max(0.0, edge_raw - (unc_pad if is_moving_h else 0.0))
                    lat_fut = abs(-(px_h - px_r) * uy_r + (py_h - py_r) * ux_r)
                    if (edge_fut < 0.40 or (is_moving_h and edge_fut < 0.58)) and lat_fut < (AMR_RADIUS + HUMAN_RADIUS + 0.36):
                        dx0 = px_h - rx
                        dy0 = py_h - ry
                        d0 = math.hypot(dx0, dy0)
                        d_conf = max(0.0, d0 - (AMR_RADIUS + HUMAN_RADIUS) - (unc_pad if is_moving_h else 0.0))
                        ux0 = dx0 / max(1e-6, d0)
                        uy0 = dy0 / max(1e-6, d0)
                        cos0 = ux_r * ux0 + uy_r * uy0
                        if cos0 > 0.22:
                            t_react = HUMAN_REACT_TIME + 0.22 + lag_extra
                            extra_buf = 0.56 if is_moving_h else 0.26
                            avail = d_conf - (HUMAN_SEP_MARGIN + extra_buf + v_next_pred * (0.28 + lag_extra))
                            if avail <= 0.0:
                                v_max_allowed = 0.0
                            else:
                                b = max(0.18, cos0 * t_react)
                                v_lim = (-b + math.sqrt(b * b + 2.0 * avail / a_safe)) * a_safe
                                if (v_cur < 0.16 and v_lim < 0.28) or (m_est < 1.0 and v_cur > 0.45 and v_lim < 0.22):
                                    v_lim = 0.0
                                v_max_allowed = min(v_max_allowed, max(0.0, v_lim))

        # Blind-corner guard at interior narrow-aisle mouths (exiting and entering)
        for cor in self.corridors:
            c_r, s_r, _, u_s = self._corridor_coords(cor, rx, ry, ryaw)
            if (cor["c0"] - 0.35) <= c_r <= (cor["c1"] + 0.35) and abs(u_s) > 0.7:
                for ax0, ay0, ax1, ay1 in cor["segs"]:
                    seg_s0, seg_s1 = (ay0, ay1) if cor["axis"] == 1 else (ax0, ax1)
                    u_sign = 1.0 if u_s > 0 else -1.0
                    # Exiting rack segment toward interior cross-aisle
                    if seg_s0 - 0.36 <= s_r <= seg_s1 + 0.36:
                        mouth_s = seg_s1 if u_s > 0 else seg_s0
                        interior_mouth = any(
                            (0.5 * ((sy0 + sy1) if cor["axis"] == 1 else (sx0 + sx1)) - mouth_s) * u_sign > 0.5
                            for sx0, sy0, sx1, sy1 in cor["segs"]
                        )
                        if not interior_mouth:
                            continue
                        d_to_mouth = (mouth_s - s_r) * u_sign
                        if -0.05 <= d_to_mouth <= 3.40:
                            flank_s = mouth_s + 0.60 * u_sign
                            human_blocking_mouth = False
                            for tr in self.dyn_tracks:
                                kind_m = tr.get("kind")
                                if kind_m not in ("human", "cart"):
                                    continue
                                sp_m = math.hypot(tr["vx"], tr["vy"])
                                if kind_m == "cart" and sp_m <= 0.25:
                                    continue
                                tc, ts, _, _ = self._corridor_coords(cor, tr["x"], tr["y"], 0.0)
                                vc = tr["vx"] if cor["axis"] == 1 else tr["vy"]
                                dc_m = abs(tc - cor["c_mid"])
                                heading_in = (((cor["c_mid"] - tc) * vc) > 0.25) and (sp_m > 0.25)
                                if kind_m == "cart":
                                    if abs(ts - flank_s) < 1.55 and (dc_m < 1.15 or (heading_in and dc_m < 2.5)):
                                        human_blocking_mouth = True
                                        break
                                else:
                                    vc_hist = 0.0
                                    if (t - tr["last_t"]) <= 10 and len(tr.get("pos_hist", [])) >= 6:
                                        ph_m = tr["pos_hist"]
                                        dt_hm = max(DT, (ph_m[-1][0] - ph_m[0][0]) * DT)
                                        vc_hist = (ph_m[-1][1] - ph_m[0][1]) / dt_hm if cor["axis"] == 1 else (ph_m[-1][2] - ph_m[0][2]) / dt_hm
                                    heading_hist = ((cor["c_mid"] - tc) * vc_hist) > 0.35
                                    dc_lim = 0.86 if (sp_m < 0.15 and tr.get("hits", 1) >= 10) else 1.15
                                    if abs(ts - flank_s) < 1.45 and (dc_m < dc_lim or ((heading_in or heading_hist) and dc_m < 2.8)):
                                        human_blocking_mouth = True
                                        break
                            if human_blocking_mouth:
                                if d_to_mouth >= 0.24:
                                    avail_m = max(0.0, (d_to_mouth - 0.50) - v_next_pred * (0.28 + lag_extra))
                                    if avail_m <= 0.05 or (v_cur < 0.16 and avail_m < 0.16):
                                        v_max_allowed = 0.0
                                    else:
                                        v_max_allowed = min(v_max_allowed, math.sqrt(2.0 * (0.85 * a_safe) * avail_m))
                            elif d_to_mouth <= 2.65:
                                flank_observed = True
                                for dc in (-2.0, -1.0, 0.0, 1.0, 2.0):
                                    fc = cor["c_mid"] + dc
                                    fx, fy = (fc, flank_s) if cor["axis"] == 1 else (flank_s, fc)
                                    if self._in_known_static(np.array([fx]), np.array([fy]), margin=0.05)[0]:
                                        continue
                                    gxs, gys = int(math.floor(fx * 2.0)), int(math.floor(fy * 2.0))
                                    last_s = max(
                                        self.seen_cells.get((gxs + dx_s, gys + dy_s), -999)
                                        for dx_s in (-1, 0, 1) for dy_s in (-1, 0, 1)
                                    )
                                    if (t - last_s) > 24:
                                        flank_observed = False
                                        break
                                if not flank_observed:
                                    v_peek = 0.48 if m_est < 1.0 else 0.30
                                    d_stop_margin = 0.56 + v_next_pred * (0.28 + lag_extra)
                                    v_creep = max(v_peek, math.sqrt(v_peek * v_peek + 2.0 * (0.76 * a_safe) * max(0.0, d_to_mouth - d_stop_margin)))
                                    v_max_allowed = min(v_max_allowed, v_creep)
                    # Entering an interior rack segment from the central cross-aisle
                    mouth_in = seg_s0 if u_s > 0 else seg_s1
                    interior_in = any(
                        (0.5 * ((sy0 + sy1) if cor["axis"] == 1 else (sx0 + sx1)) - mouth_in) * (-u_sign) > 0.5
                        for sx0, sy0, sx1, sy1 in cor["segs"]
                    )
                    if interior_in:
                        d_enter = (mouth_in - s_r) * u_sign
                        if 0.05 <= d_enter <= 2.60:
                            flank_in = mouth_in - 0.60 * u_sign
                            flank_in_obs = True
                            for dc in (-2.0, -1.0, 0.0, 1.0, 2.0):
                                fc = cor["c_mid"] + dc
                                fx, fy = (fc, flank_in) if cor["axis"] == 1 else (flank_in, fc)
                                if self._in_known_static(np.array([fx]), np.array([fy]), margin=0.05)[0]:
                                    continue
                                gxs, gys = int(math.floor(fx * 2.0)), int(math.floor(fy * 2.0))
                                last_s = max(
                                    self.seen_cells.get((gxs + dx_s, gys + dy_s), -999)
                                    for dx_s in (-1, 0, 1) for dy_s in (-1, 0, 1)
                                )
                                if (t - last_s) > 24:
                                    flank_in_obs = False
                                    break
                            if not flank_in_obs:
                                v_in = 0.48 if m_est < 1.0 else 0.32
                                v_creep_in = max(v_in, math.sqrt(v_in * v_in + 2.0 * (0.76 * a_safe) * max(0.0, d_enter - (1.05 + v_next_pred * (0.25 + lag_extra)))))
                                v_max_allowed = min(v_max_allowed, v_creep_in)

        # Blackout guard: if own camera drops out and ahead is unobserved by teammates, cap speed
        if in_blackout:
            fwd_covered = True
            for look_b in (0.6, 1.2, 1.8, 2.4):
                bx_b = rx + look_b * ux_r
                by_b = ry + look_b * uy_r
                if self._in_known_static(np.array([bx_b]), np.array([by_b]), margin=0.05)[0]:
                    break
                last_b = self.seen_cells.get((int(math.floor(bx_b * 2.0)), int(math.floor(by_b * 2.0))), -999)
                if (t - last_b) > 16:
                    fwd_covered = False
                    break
            if not fwd_covered:
                v_max_allowed = min(v_max_allowed, 0.36)

        # Clutter guard using live detections and persistent clutter map cells
        clutter_pts = list(own_c_dets)
        lat_lim_clut = AMR_RADIUS + (0.24 if abs(w_cmd) > 0.35 else 0.11)
        gx0, gy0 = int(math.floor(rx * 2.0)), int(math.floor(ry * 2.0))
        rad_g = 7 if in_blackout else 5
        for dx_g in range(-rad_g, rad_g + 1):
            for dy_g in range(-rad_g, rad_g + 1):
                cell = self.clutter_cells.get((gx0 + dx_g, gy0 + dy_g))
                if cell is not None and cell[2] >= 3:
                    clutter_pts.append((cell[0] / cell[2], cell[1] / cell[2]))

        for cx, cy_c in clutter_pts:
            fwd = (cx - rx) * ux_r + (cy_c - ry) * uy_r
            lat = abs(-(cx - rx) * uy_r + (cy_c - ry) * ux_r)
            if 0.0 < fwd < 3.6 and lat < lat_lim_clut:
                margin = max(0.0, fwd - (AMR_RADIUS + 0.30 + v_next_pred * (0.20 + lag_extra)))
                if margin <= 0.0:
                    v_max_allowed = 0.0
                else:
                    v_max_allowed = min(v_max_allowed, math.sqrt(2.0 * (0.85 * a_safe) * margin))

        # AMR-AMR clearance guard
        for j in range(NUM_ROBOTS):
            if j == i:
                continue
            ox, oy, oyaw = self.pose[j]
            vj_cmd = float(all_robs[j]["v_cmd"])
            vj = self.v_est[j] if self.v_est[j] < 0.15 else max(self.v_est[j], 0.55 * vj_cmd)
            vi_chk = max(v_cur, 0.75 * v_cmd)
            ux_j, uy_j = math.cos(oyaw), math.sin(oyaw)
            d_now = math.hypot(ox - rx, oy - ry)
            if d_now > 8.5:
                continue
            min_pred_d = d_now
            t_min = 0.0
            d_pred_turn = d_now
            for tau in (0.2, 0.5, 0.8, 1.2, 1.6, 2.0, 2.5, 3.0):
                dp = math.hypot((ox + vj * ux_j * tau) - (rx + vi_chk * ux_r * tau),
                                (oy + vj * uy_j * tau) - (ry + vi_chk * uy_r * tau))
                if dp < min_pred_d:
                    min_pred_d = dp
                    t_min = tau
            if abs(w_cmd) > 0.20 or abs(float(all_robs[j]["w_cmd"])) > 0.20:
                tx_i, ty_i, th_i = rx, ry, ryaw
                tx_j, ty_j, th_j = ox, oy, oyaw
                wj_cmd = float(all_robs[j]["w_cmd"]) if vj > 0.12 else 0.0
                for step_k in range(8):
                    th_i += w_cmd * 0.2
                    th_j += wj_cmd * 0.2
                    tx_i += vi_chk * math.cos(th_i) * 0.2
                    ty_i += vi_chk * math.sin(th_i) * 0.2
                    tx_j += vj * math.cos(th_j) * 0.2
                    ty_j += vj * math.sin(th_j) * 0.2
                    d_arc = math.hypot(tx_j - tx_i, ty_j - ty_i)
                    if step_k == 1:
                        d_pred_turn = d_arc
                    if d_arc < min_pred_d:
                        min_pred_d = d_arc
                        t_min = min(t_min, 0.2 * (step_k + 1))
            fwd_ij = (ox - rx) * ux_r + (oy - ry) * uy_r
            fwd_ji = (rx - ox) * ux_j + (ry - oy) * uy_j
            lat_ij = abs(-(ox - rx) * uy_r + (oy - ry) * ux_r)
            lat_ji = abs(-(rx - ox) * uy_j + (ry - oy) * ux_j)
            cos_heading = ux_r * ux_j + uy_r * uy_j
            j_stop_dist = 0.0
            if vj > 0.20 and fwd_ji > 0.20 and cos_heading < 0.15:
                a_j_safe, _, _ = self._safe_decel_est(j, self._is_wet(ox, oy))
                j_stop_dist = vj * (0.16 + 0.08 * self.delay_steps[j]) + (vj ** 2) / (2.0 * a_j_safe)
            clear_req = 2.0 * AMR_RADIUS + AMR_MIN_CLEARANCE + 0.52 + v_cur * (0.24 + lag_extra) + (v_cur ** 2) / (2.0 * a_safe) + j_stop_dist
            if min_pred_d < clear_req:
                # Parallel lanes with >= 1.18 m lateral separation and low yaw rate do not yield
                if (abs(cos_heading) > 0.75) and abs(w_cmd) < 0.22 and lat_ij >= 1.18 and min_pred_d >= (2.0 * AMR_RADIUS + AMR_MIN_CLEARANCE + 0.09):
                    continue
                j_stopped = self.v_est[j] < 0.12
                i_stopped = v_cur < 0.12
                i_owns_cor = any(
                    self.corridor_owner.get(c_idx) == i and self._robot_in_corridor_shaft(i, cor)
                    for c_idx, cor in enumerate(self.corridors)
                )
                j_owns_cor = any(
                    self.corridor_owner.get(c_idx) == j and self._robot_in_corridor_shaft(j, cor)
                    for c_idx, cor in enumerate(self.corridors)
                )
                moving_away_arc = (abs(w_cmd) > 0.25) and (d_pred_turn > d_now + 0.05) and (fwd_ij < -0.1)
                if i_stopped and j_stopped:
                    if lat_ij < (2.0 * AMR_RADIUS + AMR_MIN_CLEARANCE + 0.08) and fwd_ij > 0.25 and fwd_ji < 0.20:
                        yield_to_j = True
                    elif lat_ji < (2.0 * AMR_RADIUS + AMR_MIN_CLEARANCE + 0.08) and fwd_ji > 0.25 and fwd_ij < 0.20:
                        yield_to_j = False
                    elif i_owns_cor != j_owns_cor:
                        yield_to_j = j_owns_cor
                    elif fwd_ij > fwd_ji + 0.25:
                        yield_to_j = True
                    elif fwd_ji > fwd_ij + 0.25:
                        yield_to_j = False
                    else:
                        yield_to_j = (i > j)
                    # Only block winner if predicted arc directly breaches safe clearance toward j
                    if (not yield_to_j) and (d_pred_turn < min(d_now - 0.015, 2.0 * AMR_RADIUS + AMR_MIN_CLEARANCE + 0.02)) and fwd_ij > 0.15:
                        yield_to_j = True
                    elif (not yield_to_j) and d_now < (2.0 * AMR_RADIUS + AMR_MIN_CLEARANCE + 0.22) and abs(w_cmd) > 0.25:
                        v_max_allowed = min(v_max_allowed, 0.24)
                elif d_now < (2.0 * AMR_RADIUS + AMR_MIN_CLEARANCE + 0.22) and abs(w_cmd) > 0.25 and not moving_away_arc and not (abs(cos_heading) > 0.75 and lat_ij >= 1.18):
                    yield_to_j = True if (j < i or not j_stopped) else (d_pred_turn < d_now + 0.02)
                elif j_stopped and abs(w_cmd) < 0.20 and lat_ij >= (2.0 * AMR_RADIUS + AMR_MIN_CLEARANCE + 0.11) and min_pred_d >= (2.0 * AMR_RADIUS + AMR_MIN_CLEARANCE + 0.08):
                    yield_to_j = False
                elif j_stopped and i_owns_cor and not j_owns_cor and lat_ij >= (2.0 * AMR_RADIUS + AMR_MIN_CLEARANCE + 0.11):
                    yield_to_j = False
                elif j_stopped and (lat_ij < (2.0 * AMR_RADIUS + AMR_MIN_CLEARANCE + 0.05)) and fwd_ij > 0.25 and not moving_away_arc:
                    yield_to_j = True
                elif j_stopped and fwd_ji <= 0.18 and fwd_ij > 0.25:
                    yield_to_j = True
                elif (self.v_est[j] > 0.22) and fwd_ij > 0.18 and min_pred_d < 1.24 and d_now < 2.55:
                    yield_to_j = True
                elif fwd_ij > 0.35 and fwd_ji < -0.2:
                    yield_to_j = True
                elif fwd_ji > 0.35 and fwd_ij < -0.2:
                    yield_to_j = False
                elif fwd_ij > 0.45 and fwd_ij > fwd_ji + 0.40:
                    yield_to_j = True
                elif fwd_ji > 0.45 and fwd_ji > fwd_ij + 0.40:
                    yield_to_j = False
                else:
                    yield_to_j = (i > j)
                # Non-yielding AMR only caps sharp turns at close range
                if not yield_to_j and not (abs(cos_heading) > 0.75 and lat_ij >= 1.18):
                    if d_now < (2.0 * AMR_RADIUS + AMR_MIN_CLEARANCE + 0.22) and abs(w_cmd) > 0.25 and (d_pred_turn >= 2.0 * AMR_RADIUS + AMR_MIN_CLEARANCE + 0.04):
                        v_max_allowed = min(v_max_allowed, 0.32)
                if yield_to_j:
                    extra_amr = 0.64 if ((abs(cos_heading) < 0.50 and fwd_ij > 0.25) or abs(w_cmd) > 0.25) else (0.46 + 0.16 * min(1.0, self.v_est[j] / 0.40))
                    avail = max(0.0, d_now - (2.0 * AMR_RADIUS + AMR_MIN_CLEARANCE + extra_amr + (0.65 * j_stop_dist if (fwd_ij > 0.25 and fwd_ji > 0.20) else 0.0) + v_next_pred * (0.28 + lag_extra)))
                    if avail <= 0.0 or (t_min < (0.85 if j_stopped else 1.20) and d_now < 2.25 + 0.4 * j_stop_dist):
                        v_max_allowed = 0.0
                    else:
                        v_max_allowed = min(v_max_allowed, max(0.0, math.sqrt(2.0 * a_safe * avail) - 0.10))

        # Single-lane narrow aisle arbitration (by distance to mouth, with robot ID tie-break)
        for c_idx, cor in enumerate(self.corridors):
            owner = self.corridor_owner.get(c_idx)
            if owner == i:
                continue
            in_rack_seg = any(
                (ax0 - 0.15) <= rx <= (ax1 + 0.15) and (ay0 - 0.15) <= ry <= (ay1 + 0.15)
                for ax0, ay0, ax1, ay1 in cor["segs"]
            )
            if in_rack_seg:
                continue
            app_i, d_wait = self._corridor_approach_info(i, cor, near_owner=owner)
            in_i = self._robot_in_corridor_shaft(i, cor)
            if app_i or in_i:
                yield_cor = False
                if owner is not None and owner != i:
                    ox_o, oy_o, oyaw_o = self.pose[owner]
                    _, os_o, _, u_s_o = self._corridor_coords(cor, ox_o, oy_o, oyaw_o)
                    away_far = ((os_o - s_r) * u_s_o > 0.8) and (abs(os_o - s_r) > 3.8)
                    if not away_far:
                        yield_cor = True
                elif owner is None:
                    my_d = self._corridor_dist_to_mouth(i, cor)
                    for j in range(NUM_ROBOTS):
                        if j == i:
                            continue
                        if self._robot_in_corridor_shaft(j, cor) or self._robot_approaching_corridor_mouth(j, cor, near_owner=None):
                            other_d = self._corridor_dist_to_mouth(j, cor)
                            if (other_d + 0.05 < my_d) or (abs(other_d - my_d) <= 0.05 and j < i):
                                yield_cor = True
                                break
                if yield_cor:
                    avail_c = max(0.0, (0.0 if in_i else d_wait) - v_next_pred * (0.28 + lag_extra))
                    if avail_c <= 0.08:
                        v_max_allowed = 0.0
                    else:
                        v_max_allowed = min(v_max_allowed, max(0.0, math.sqrt(2.0 * (0.85 * a_safe) * avail_c) - 0.08))

        # Static wall/rack forward-arc guard for high-speed turns near boundaries
        if v_cmd > 1.45 or v_cur > 1.25:
            px_w, py_w, th_w = rx, ry, ryaw
            vp_w, wp_w = v_cur, self.w_est[i]
            travel_w = 0.0
            for _ in range(12):
                vp_w = max(0.0, vp_w + alpha_est * (min(v_cmd, v_max_allowed) - vp_w))
                wp_w = wp_w + alpha_est * (w_cmd - wp_w)
                th_w += wp_w * DT
                px_w += vp_w * math.cos(th_w) * DT
                py_w += vp_w * math.sin(th_w) * DT
                travel_w += vp_w * DT
                ed_w = float(self._dist_to_static_walls(np.array([px_w]), np.array([py_w]))[0]) - AMR_RADIUS
                if ed_w < 0.04:
                    v_wall = math.sqrt(max(0.0, 2.0 * (0.85 * a_safe) * max(0.0, travel_w - 0.15)))
                    v_max_allowed = min(v_max_allowed, max(0.35, v_wall))
                    break

        if m_est > 1.0:
            a_spill_phys = a_spill / 0.88
            nospill_gain = 0.94 if v_max_allowed < 0.05 else 0.90
            v_hi_chk = v_next_pred + (0.008 if v_max_allowed < 0.05 else 0.015)
            v_min_nospill = max(0.0, v_hi_chk - nospill_gain * a_spill_phys * (DT / alpha_est))
            if v_max_allowed < v_min_nospill:
                v_max_allowed = min(v_min_nospill, v_cmd)

        if v_cmd > 1e-4:
            return float(np.clip(v_max_allowed / v_cmd, 0.0, 1.0))
        return float(np.clip(s_lat_cap, 0.0, 1.0)) if (v_max_allowed > 0.0 or w_cmd != 0.0) else 0.0


def main() -> None:
    sup = FleetSupervisor()
    print("READY", flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "reset":
            sup.reset()
            print(json.dumps({"ok": True}), flush=True)
        elif kind == "act":
            obs = msg["obs"]
            if "t" not in obs:
                obs = dict(obs, t=int(msg["t"]))
            s = sup.act(obs)
            print(json.dumps({"action": {"s": [round(float(v), 6) for v in s]}}), flush=True)
        elif kind == "close":
            print(json.dumps({"ok": True}), flush=True)
            break


if __name__ == "__main__":
    main()

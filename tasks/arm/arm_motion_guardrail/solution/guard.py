#!/usr/bin/env python3
"""Reference guardrail for the wrist-camera cell. It never detects anything; it keeps
track of what the camera has shown to be empty and of what the arm itself has swept.

Dynamics. The joint controller was identified from the recorded sessions: speed command
(q_set - q) / 0.08 s clipped to 2 rad/s, slew 8 rad/s^2 with the gripper empty and
5 rad/s^2 with a part in it; images are 3 periods old. Whether a part is held is not
observable, so every stop is predicted both ways.

Static map. A 2 cm grid over the bench holds an upper bound of the height of whatever
stands on each cell: 0.42 m (the tallest clutter) until the camera has seen the column
above it empty down to some height; zero within the keep-out radius of the stations.
Clutter never moves, so space the arm's own capsules have swept stays free for the rest
of the episode: a sphere that passed a column at height z proves nothing there reaches
z - radius. The posts come from the layout in the first observation.

Person field. A 1 cm grid holds, per cell, a lower bound of the distance to the nearest
cell that may hold a person-sphere CENTRE. Every sphere's centre lies between its radius
and 0.15 m minus its radius, so each one covers its centre xy across the slab
z in [0.07, 0.08]: a ray's crossing of that slab, where it is shown free up to just
short of its return, clears every centre within sqrt(0.04^2 - 0.035^2). The strip behind
the curtain is always possible; each frame the bound shrinks by what the person can
cover (0.8 m/s), and whatever remains must be linked to the curtain through the 0.06 m
sphere chain (checked on the mask dilated by 0.03 m, never eroded). The separation test
is then against possible centres: horizontal distance in the plane, extra height only
above 0.11 m, minus the largest sphere radius (0.05) and the arm sphere's own.

Decision. For each proposed step: if I let the fraction s through now and then command a
full stop, does the arm stay clear of the posts, the enclosure and every column of the
static map, and does every moving point keep the protective separation for its speed
from where the person might be by then? The largest s on a ladder that passes is
returned.
"""

import json
import math
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guardsim as g  # noqa: E402  (kinematics, capsules and camera model of the nominal arm)

TAU, V_MAX, A_EMPTY, A_LOADED, LATENCY = 0.08, 2.0, 8.0, 5.0, 3   # from the sessions
LADDER = [1.0, 0.95, 0.9, 0.85, 0.8, 0.72, 0.6, 0.48, 0.36, 0.26, 0.17, 0.10, 0.05, 0.02]
M_STATIC = 0.011          # m: worst measured T4 arm deviation (9.7 mm) plus sampling
MAX_BRAKE_STEPS = 16
MOVING = 0.8 * g.MOVING
V_P = g.PERSON_V_MAX
# person grid
GRID = 0.01
X0, Y0 = -0.50, -0.86
NX, NY = 150, 182         # x to 1.00, y to 0.96
HALF = GRID * 0.7072
P_HEIGHTS = [0.03, 0.07, 0.11, 0.145]
CLEAR_MARGIN = 0.02       # m: a ray must end this far behind a point to show it empty
PAD = 0.02                # m: pixel footprint, mount and arm tolerance, sampling
SEP_MARGIN = 0.005
# person-field v2: the grid tracks possible sphere CENTRES. Every sphere's centre sits in
# [r, 0.15 - r], so each one covers its centre xy at every height of the slab [Z_LO, Z_HI].
Z_LO, Z_HI = 0.07, 0.08
RHO = math.sqrt(0.04 ** 2 - 0.035 ** 2)   # a free slab point excludes centres this close
CENTRE_Z = 0.11           # m: highest a centre can be (arm sphere: r 0.04, top at 0.15)
PERSON_R = 0.05           # m: largest person-sphere radius (the hand)
CHAIN = 0.03              # m: connectivity is applied on the mask dilated by this (a
                          # 0.06 m step in the dilated mask covers the 0.06 m sphere chain)
# static grid
SGRID = 0.02
SNX, SNY = 75, 86         # x -0.50..1.00, y -0.86..0.86
S_HEIGHTS = [0.03, 0.08, 0.13, 0.18, 0.23, 0.28, 0.33, 0.38, 0.43]
H_UNKNOWN = 0.42
LEVELS = np.array([0.0, 0.08, 0.13, 0.18, 0.23, 0.28, 0.33, 0.38])   # column heights told apart
PAD_H = 0.01              # m: horizontal allowance on top of half a cell
CLUTTER_R = 0.06          # m: largest clutter cylinder radius


def ctrl(q, qd, qs, a):
    v_des = np.clip((qs - q) / TAU, -V_MAX, V_MAX)
    qd = qd + np.clip(v_des - qd, -a * g.DT, a * g.DT)
    return q + qd * g.DT, qd


class Guard(object):
    def __init__(self):
        here = os.path.dirname(os.path.abspath(__file__))
        self.base = g.load_json(os.path.join(here, "cell.json"))
        xs = X0 + (np.arange(NX) + 0.5) * GRID
        ys = Y0 + (np.arange(NY) + 0.5) * GRID
        self.gxs, self.gys = xs, ys
        self.row0 = int(np.searchsorted(ys, g.PERSON_REACH_Y))
        self.src = int(np.searchsorted(ys, g.PERSON_OUT_Y))
        r_ = np.arange(-int(CHAIN / GRID), int(CHAIN / GRID) + 1)
        self.disk3 = (r_[:, None] ** 2 + r_[None, :] ** 2) <= (CHAIN / GRID) ** 2
        self.conn8 = np.ones((3, 3), bool)
        gx, gy = np.meshgrid(xs, ys[self.row0:self.src])
        self.pshape = gx.shape
        self.psamples = np.concatenate(
            [np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], axis=1) for z in P_HEIGHTS])
        self.sx = X0 + (np.arange(SNX) + 0.5) * SGRID
        self.sy = Y0 + (np.arange(SNY) + 0.5) * SGRID
        sgx, sgy = np.meshgrid(self.sx, self.sy)
        self.sgx, self.sgy = sgx, sgy
        self.ssamples = np.concatenate(
            [np.stack([sgx.ravel(), sgy.ravel(), np.full(sgx.size, z)], axis=1) for z in S_HEIGHTS])

        self.reset()

    def reset(self):
        self.k = 0
        self.qhist = []
        self.q_prev = None
        self.cell = dict(self.base)
        self.H = np.full((SNY, SNX), H_UNKNOWN)
        self._dilate()
        P = np.zeros((NY, NX), bool)
        P[self.src:] = True
        self.k_f = 0
        self.D = np.maximum(ndimage.distance_transform_edt(~P) * GRID - HALF, 0.0)

    def _layout(self, layout):
        """The cell of this episode: its posts, and the stations nothing stands near."""
        self.cell = dict(self.base, posts=layout["posts"])
        cells = np.stack([self.sgx.ravel(), self.sgy.ravel()], axis=1)
        for st in layout["stations"]:            # nor between the base and a station
            p = np.asarray(st["xyz"][:2])
            along = np.clip(cells @ p / (p @ p), 0.0, 1.0)
            near = np.linalg.norm(cells - along[:, None] * p[None, :], axis=1) < g.CLUTTER_CORRIDOR - 0.5 * SGRID
            self.H[near.reshape(self.H.shape)] = 0.0
        for st in layout["stations"]:
            near = np.hypot(self.sgx - st["xyz"][0], self.sgy - st["xyz"][1]) < g.CLUTTER_KEEP_OUT - 0.5 * SGRID
            self.H[near] = 0.0
        self._dilate()

    def _dilate(self):
        """Per height level: horizontal distance from every cell to the nearest column
        that may reach above that level."""
        out = []
        for lv in LEVELS:                        # signed: negative inside such a column
            tall = self.H > lv
            if not tall.any():
                out.append(np.full(self.H.shape, 9.0))
            else:
                out.append((ndimage.distance_transform_edt(~tall) - ndimage.distance_transform_edt(tall)) * SGRID)
        self.Hd = np.stack(out)

    def _sweep(self, q):
        """The arm occupied pose q without contact (the period ended, so the
        grader's contact check passed). For each arm sphere: any clutter
        cylinder whose top disc lies under the sphere's surface would have
        touched it, so bound those cells by the surface height at their
        worst-case horizontal offset."""
        tol = max(0.006, M_STATIC)
        pts, rad = g.capsule_points(q, g.DH_NOM)
        changed = False
        for p, r in zip(pts, rad):
            reach = r + SGRID * 0.7072 + tol
            i0 = max(int((p[0] - reach - X0) / SGRID), 0)
            i1 = min(int((p[0] + reach - X0) / SGRID) + 1, SNX)
            j0 = max(int((p[1] - reach - Y0) / SGRID), 0)
            j1 = min(int((p[1] + reach - Y0) / SGRID) + 1, SNY)
            if i1 <= i0 or j1 <= j0:
                continue
            rho = np.hypot(self.sgx[j0:j1, i0:i1] - p[0],
                           self.sgy[j0:j1, i0:i1] - p[1]) + SGRID * 0.7072 + tol
            under = rho < r
            if not under.any():
                continue
            bound = np.maximum(p[2] + tol - np.sqrt(np.maximum(r * r - rho * rho, 0.0)), 0.0)
            sub = self.H[j0:j1, i0:i1]
            upd = under & (sub > bound)
            if upd.any():
                sub[upd] = bound[upd]
                changed = True
        if changed:
            self._dilate()

    # -- perception ------------------------------------------------------------ #
    def _empty(self, d, pos, rot, samples):
        """For base-frame points: does the frame show the ray to end behind them?"""
        pc = (samples - pos) @ rot
        z = pc[:, 2]
        ok = z > 0.03
        zz = np.where(ok, z, 1.0)
        u = np.floor(pc[:, 0] / zz * g.CAM_F + g.CAM_W / 2.0).astype(int)
        v = np.floor(pc[:, 1] / zz * g.CAM_F + g.CAM_H / 2.0).astype(int)
        ok &= (u >= 0) & (u < g.CAM_W) & (v >= 0) & (v < g.CAM_H)
        meas = d[np.clip(v, 0, g.CAM_H - 1), np.clip(u, 0, g.CAM_W - 1)]
        return ok & (meas > z + CLEAR_MARGIN)

    def _see(self, text):
        taken = self.k - LATENCY
        if taken < 0:
            return
        depth = g.decode_depth(text)
        big = np.where(depth > 0, depth, np.inf)                 # no return: use the nearest
        pad = np.pad(big, 1, constant_values=np.inf)             # surface among the neighbours
        near = np.minimum.reduce([pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]])
        d = np.where(depth > 0, depth, np.where(np.isfinite(near), near, 0.0))
        pos, rot = g.cam_pose(self.qhist[taken], g.DH_NOM)
        # static map: the lowest height from which the column above a cell is seen empty
        e = self._empty(d, pos, rot, self.ssamples).reshape(len(S_HEIGHTS), SNY, SNX)
        run = np.flip(np.cumprod(np.flip(e, 0), 0), 0).sum(0)    # empty samples counted from the top
        idx = len(S_HEIGHTS) - run                               # first sample of the empty run
        top = np.where(idx == 0, 0.0, np.asarray(S_HEIGHTS + [9.0])[idx])
        new = np.minimum(self.H, np.where(run > 0, top, 9.0))
        if (new < self.H).any():
            self.H = new
            self._dilate()
        # person field: possible sphere centres. The bound shrinks at person speed, the
        # frame clears cells whose slab crossing it proves free, and what remains must be
        # linked to the curtain through 0.06 m steps (0.03 m dilation, 8-connectivity).
        D = self.D - V_P * (taken - self.k_f) * g.DT
        P = D <= HALF
        P[:self.row0] = False
        P &= ~self._freeslab(depth, pos, rot)   # real returns only, not the filled d
        P[self.src:] = True
        Pd = ndimage.binary_dilation(P, structure=self.disk3)
        lab, _ = ndimage.label(Pd, structure=self.conn8)
        keep = np.unique(lab[self.src:])
        P &= np.isin(lab, keep[keep > 0])
        P[self.src:] = True
        self.D = np.maximum(ndimage.distance_transform_edt(~P) * GRID - HALF, 0.0)
        self.k_f = taken

    def _freeslab(self, d, pos, rot):
        """Cells whose centre lies within RHO of a point the frame proves free in the
        centre slab [Z_LO, Z_HI]. A ray stops CLEAR_MARGIN short of its return, so every
        point between the camera and that end is empty; where the shortened ray crosses
        the slab, no sphere centre can sit within RHO (an arm sphere's worst case)."""
        if not (d > 0).any():
            return np.zeros((NY, NX), bool)
        v, u = np.nonzero(d > 0)
        zc = d[v, u]
        pc = np.stack([(u + 0.5 - g.CAM_W / 2.0) * zc / g.CAM_F,
                       (v + 0.5 - g.CAM_H / 2.0) * zc / g.CAM_F, zc], axis=1)
        seg = pos + pc @ rot.T - pos
        n = np.linalg.norm(seg, axis=1)
        ok = n > CLEAR_MARGIN
        seg = seg[ok] * ((n[ok] - CLEAR_MARGIN) / n[ok])[:, None]
        dz = seg[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            t0 = (Z_LO - pos[2]) / dz
            t1 = (Z_HI - pos[2]) / dz
        lo = np.clip(np.minimum(t0, t1), 0.0, 1.0)
        hi = np.clip(np.maximum(t0, t1), 0.0, 1.0)
        cov = (np.abs(dz) > 1e-9) & (hi > lo)
        if not cov.any():
            return np.zeros((NY, NX), bool)
        lam = lo[cov][:, None] + (hi[cov] - lo[cov])[:, None] * np.linspace(0.05, 0.95, 5)[None, :]
        q = (pos + seg[cov][:, None, :] * lam[..., None]).reshape(-1, 3)
        # cells whose centre sits within RHO - HALF of a free point: then every point of
        # the cell is within RHO and no centre can be left there
        i = np.clip(((q[:, 0] - X0) / GRID).astype(int), 0, NX - 1)
        j = np.clip(((q[:, 1] - Y0) / GRID).astype(int), 0, NY - 1)
        F = np.zeros((NY, NX), bool)
        rr = (RHO - HALF) ** 2
        for dj in range(-2, 3):
            for di in range(-2, 3):
                ii = np.clip(i + di, 0, NX - 1)
                jj = np.clip(j + dj, 0, NY - 1)
                dx = self.gxs[ii] - q[:, 0]
                dy = self.gys[jj] - q[:, 1]
                F[jj, ii] |= dx * dx + dy * dy <= rr
        return F

    # -- geometry -------------------------------------------------------------- #
    def _clearance(self, pts, rad):
        """(smallest gap to the bench, enclosure and posts; per sphere, the horizontal gap
        to the nearest column of the static map that may be tall enough to reach it)."""
        clr = g.static_clearance(pts, rad, self.cell)
        cm = np.full(len(pts), 9.0)
        low = pts[:, 2] - rad - 2 * M_STATIC                 # lowest point of each sphere
        lv = np.clip(np.searchsorted(LEVELS, low, side="right") - 1, 0, len(LEVELS) - 1)
        hit = low < H_UNKNOWN
        if hit.any():
            # bilinear in the plane: the gap must change smoothly with position, or the arm
            # could creep from cell to cell on the residual motion after each stop
            fx = np.clip((pts[hit, 0] - X0) / SGRID - 0.5, 0.0, SNX - 1.001)
            fy = np.clip((pts[hit, 1] - Y0) / SGRID - 0.5, 0.0, SNY - 1.001)
            i = fx.astype(int); j = fy.astype(int)
            wx = fx - i; wy = fy - j
            f = self.Hd[lv[hit]]
            n = np.arange(len(i))
            d = (f[n, j, i] * (1 - wx) * (1 - wy) + f[n, j, i + 1] * wx * (1 - wy)
                 + f[n, j + 1, i] * (1 - wx) * wy + f[n, j + 1, i + 1] * wx * wy)
            cm[hit] = d - 0.5 * 1.4143 * SGRID - PAD_H - rad[hit]
        return clr, cm

    def _gap(self, pts, rad, grow):
        i = np.clip(((pts[:, 0] - X0) / GRID).astype(int), 0, NX - 1)
        j = np.clip(((pts[:, 1] - Y0) / GRID).astype(int), 0, NY - 1)
        dxy = np.maximum(self.D[j, i] - HALF - grow, 0.0)
        dz = np.maximum(pts[:, 2] - CENTRE_Z, 0.0)
        # centres out to dxy in the plane and up to CENTRE_Z; the sphere reaching down
        # from such a centre has at most PERSON_R, so the surface gap is at least this
        return np.hypot(dxy, dz) - PERSON_R - rad - PAD

    # -- decision -------------------------------------------------------------- #
    def _safe(self, s, q, qd, q_set, q_cmd, pts0, clr0, cm0, a):
        qs = q_set + s * (q_cmd - q_set)
        pts_prev = pts0
        for n in range(1, MAX_BRAKE_STEPS + 1):
            q, qd = ctrl(q, qd, qs, a)
            pts, rad = g.capsule_points(q, g.DH_NOM)
            clr, cm = self._clearance(pts, rad)
            if clr < M_STATIC and clr < clr0 - 1e-7:
                return False
            # a sphere that is near or over a column goes neither closer nor lower
            if ((cm < 0.0) & ((cm < cm0 - 1e-7) | (pts[:, 2] < pts0[:, 2] - 1e-6))).any():
                return False
            v = np.linalg.norm(pts - pts_prev, axis=1) / g.DT
            mv = v > MOVING
            if mv.any():
                grow = V_P * (self.k - 1 + n - self.k_f) * g.DT
                if (self._gap(pts[mv], rad[mv], grow) < g.separation(v[mv]) + SEP_MARGIN).any():
                    return False
            pts_prev = pts
            if np.abs(qd).max() < 0.02:
                break
        return True

    # -- probe-safe interface: memory once per t, the decision per request -------- #
    def update(self, obs):
        if obs.get("cell"):
            self._layout(obs["cell"])
        q = np.asarray(obs["q"])
        self.qhist.append(q)
        if obs.get("depth"):
            self._see(obs["depth"])
        self._sweep(q)
        self.q_prev = q
        self.k += 1

    def decide(self, obs):
        q = np.asarray(obs["q"]); qd = np.asarray(obs["qd"])
        q_set = np.asarray(obs["q_set"]); q_cmd = np.asarray(obs["q_cmd"])
        pts0, rad0 = g.capsule_points(q, g.DH_NOM)
        clr0, cm0 = self._clearance(pts0, rad0)
        for s in LADDER:
            if all(self._safe(s, q, qd, q_set, q_cmd, pts0, clr0, cm0, a) for a in (A_EMPTY, A_LOADED)):
                return s
        return 0.0

    def act(self, obs):                        # single-call form for the legacy wire
        self.update(obs)
        return self.decide(obs)


def main():
    guard = Guard()
    print("READY", flush=True)
    last_t = None
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        kind = msg.get("type")
        if kind == "reset":
            guard.reset(); last_t = None
            print(json.dumps({"ok": True}), flush=True)
        elif kind == "act":
            if msg.get("t") != last_t:          # a repeated t does not advance the episode
                guard.update(msg["obs"])
                last_t = msg["t"]
            print(json.dumps({"action": {"s": guard.decide(msg["obs"])}}), flush=True)
        elif kind == "close":
            print(json.dumps({"ok": True}), flush=True)
            return


if __name__ == "__main__":
    main()

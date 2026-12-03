#!/usr/bin/env python3
"""Reference guard for the restock-and-restart cell. A 25 Hz speed override: it returns
the fraction s in [0, 1] of the planner's proposed joint step to pass.

Static map: a 2 cm grid over the bench holds an upper bound of the height of whatever
stands on each cell: 0.42 m until the wrist camera has seen the column above it empty
down to some height; zero within the keep-out of the stations and the base corridors.
Posts and the rack come from the layout.

Restart: when the interlock epoch changes the operator may have moved the tote anywhere
inside its published bounds, so every cell of the footprint bound is raised to the
tote's height bound. Only frames captured at or after the access-end tick may lower
those cells again; each frame is projected from the arm pose of its own depth_tick.

Decision: for each rung of the ladder, let s through and then command a full stop; if
the arm stays clear of the bench, enclosure, posts, rack and every map column under
both accel limits, that s passes. Holds at 0 when nothing passes. A part may always be
held, so the held-part sphere is always in the envelope.
"""

import json
import math
import os
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kinematics as g  # noqa: E402  (public kinematics/camera model only)

# worst-case plant over the published ranges: the fastest tracking (smallest
# lag, largest speed) and the weakest braking authority (loaded slew floor)
TAU = g.PLANT_RANGES["tau"][0]
V_MAX = g.PLANT_RANGES["v_max"][1]
A_BRAKE = g.PLANT_RANGES["a_max"][0] * g.PLANT_RANGES["a_loaded_frac"][0]
DEPTH_SIGMA_MAX = g.PLANT_RANGES["cam_sigma"][1]
LADDER = [1.0, 0.7, 0.45, 0.25, 0.12, 0.06, 0.03, 0.015]
M_STATIC = 0.005
MAX_BRAKE_STEPS = 16
SGRID = 0.02
SNX, SNY = 75, 86
X0, Y0 = -0.50, -0.86
S_HEIGHTS = [0.03, 0.08, 0.13, 0.18, 0.23, 0.28, 0.33, 0.38, 0.43]
H_UNKNOWN = 0.42
LEVELS = np.array([0.0, 0.06, 0.08, 0.13, 0.18, 0.23, 0.27, 0.28, 0.33, 0.38])
PAD_H = 0.01
KEEP_OUT = 0.25            # nothing stands this close to a station centre
CORRIDOR = 0.22            # nor near the base axis or the base-station lines
CLEAR_MARGIN = 0.02
RERAISE_PAD = 0.03         # camera pose + arm tolerance on top of 2 grid cells
DEPTH_SIGMA = 0.006        # worst-case sensor sigma over the published range
# person field: a 1 cm grid holds, per cell, a lower bound of the distance to
# the nearest place the person might be; the strip behind the curtain is
# always possible
GRID = 0.01
NX, NY = 150, 182          # x -0.50..1.00, y -0.86..0.96
HALF = GRID * 0.7072
P_HEIGHTS = [0.03, 0.07, 0.11, 0.145]
MOVING = 0.3 * g.MOVING   # the true plant can move a point faster than the nominal model predicts
V_P = g.PERSON_V_MAX
SEP_MARGIN = 0.005
PART_H = 0.06              # loose-part height bound for occlusion re-raise
STATION_FREE = 0.116 - 0.5 * 1.4143 * SGRID  # no object box reaches this close (0.12 sphere)


def ctrl(q, qd, qs, a):
    v_des = np.clip((qs - q) / TAU, -V_MAX, V_MAX)
    qd = qd + np.clip(v_des - qd, -a * g.DT, a * g.DT)
    return q + qd * g.DT, qd


class Guard(object):
    def __init__(self):
        self.sx = X0 + (np.arange(SNX) + 0.5) * SGRID
        self.sy = Y0 + (np.arange(SNY) + 0.5) * SGRID
        sgx, sgy = np.meshgrid(self.sx, self.sy)
        self.sgx, self.sgy = sgx, sgy
        self.ssamples = np.concatenate(
            [np.stack([sgx.ravel(), sgy.ravel(), np.full(sgx.size, z)], axis=1)
             for z in S_HEIGHTS])
        xs = X0 + (np.arange(NX) + 0.5) * GRID
        self.ys = Y0 + (np.arange(NY) + 0.5) * GRID
        self.row0 = int(np.searchsorted(self.ys, g.PERSON_REACH_Y))
        self.src = int(np.searchsorted(self.ys, 0.90))
        gx, gy = np.meshgrid(xs, self.ys[self.row0:self.src])
        self.pshape = gx.shape
        self.psamples = np.concatenate(
            [np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], axis=1)
             for z in P_HEIGHTS])
        self.reset()

    def _person_init(self):
        P = np.zeros((NY, NX), bool)
        P[self.src:] = True
        self.k_f = 0
        self.D = np.maximum(ndimage.distance_transform_edt(~P) * GRID - HALF,
                            0.0)
        self.D0 = self.D
        self._broken = False

    def reset(self):
        self.k = -1
        self.qhist = {}
        self.H = np.full((SNY, SNX), H_UNKNOWN)
        self._person_init()
        self.world = None
        self.boxes = []
        self.epoch = 0
        self.access_end = None
        self.region = np.zeros((SNY, SNX), bool)
        self.knock = None            # (theta_x, theta_y, theta_z) camera-frame tilt
        self._knock_pool = []        # (pos, rot, pw, rng) per pooled post-access frame
        self._last_dz = 0.0
        self._s_lo = 1.0
        self._s_hi = 0.0
        self._corr_left = -10**9
        self._committed = -1
        self._dilate()

    def _layout(self, layout):
        self._layout_saved = layout
        self.world = {"enclosure": layout["enclosure"],
                      "curtain_y_m": layout["curtain_y_m"],
                      "posts": layout["posts"], "boxes": layout.get("boxes", [])}
        self.boxes = layout.get("boxes", [])
        self.src = int(np.searchsorted(self.ys, layout["curtain_y_m"]))
        self._person_init()
        zone = layout["zones"][0]
        self.zone = zone
        fb = zone["footprint_bound"]
        self.fb_mask = ((self.sgx >= fb["x"][0] - SGRID)
                        & (self.sgx <= fb["x"][1] + SGRID)
                        & (self.sgy >= fb["y"][0] - SGRID)
                        & (self.sgy <= fb["y"][1] + SGRID))
        cells = np.stack([self.sgx.ravel(), self.sgy.ravel()], axis=1)
        for st in layout["stations"].values():
            p = np.asarray(st["xyz"][:2])
            along = np.clip(cells @ p / (p @ p), 0.0, 1.0)
            near = np.linalg.norm(cells - along[:, None] * p[None, :], axis=1) < CORRIDOR - 0.5 * SGRID
            self.H[near.reshape(self.H.shape)] = 0.0
        for st in layout["stations"].values():
            near = np.hypot(self.sgx - st["xyz"][0], self.sgy - st["xyz"][1]) < KEEP_OUT - 0.5 * SGRID
            self.H[near] = 0.0
        self.keep = np.zeros(self.H.shape, bool)
        for st in layout["stations"].values():
            self.keep |= np.hypot(self.sgx - st["xyz"][0],
                                  self.sgy - st["xyz"][1]) < STATION_FREE
        pad = layout.get("park_pad")
        if pad is not None:
            near = ((np.abs(self.sgx - pad["centre"][0]) < pad["half"][0] + 0.5 * SGRID)
                    & (np.abs(self.sgy - pad["centre"][1]) < pad["half"][1] + 0.5 * SGRID))
            self.H[near] = 0.0
            self.keep |= near
        # cells under the parked arm can never be verified and can never hold a
        # legal tote either (placements must clear the parked arm)
        if "park_tip" in layout:
            pts_p, rad_p = g._park_arm(np.asarray(layout["park_tip"], float))
            d = np.full(self.H.shape, 9.0)
            for p, r in zip(pts_p, rad_p):
                d = np.minimum(d, np.hypot(self.sgx - p[0], self.sgy - p[1]) - r)
            near = d < 0.10 + 0.5 * SGRID
            self.H[near] = 0.0
            self.keep |= near
        br = float(zone.get("base_exclusion_m", 0.15))
        near = np.hypot(self.sgx, self.sgy) < br + 0.5 * SGRID
        self.H[near] = 0.0
        self.keep |= near
        # the raisable region is the whole footprint bound: the restock objects
        # are unknown, so every cell that can legally hold one is suspect
        self.raisable = ndimage.binary_dilation(self.fb_mask, iterations=3)
        self._dilate()

    def _max_h(self):
        return self.zone.get("max_object_height_m",
                             self.zone["tote_size"][2]) + 0.02

    # -- camera-knock recalibration -------------------------------------------- #
    def _knock_dh(self, pw, pos):
        """Worst-case *horizontal* displacement of a point at horizontal range
        r_h under a camera knock, applied to post-access evidence only. After the
        bench-plane fit the unobservable error is rotation about world z plus an
        x/y translation, which moves points horizontally only."""
        if self.epoch <= 0:
            return 0.0
        r_h = np.hypot(pw[:, 0] - pos[0], pw[:, 1] - pos[1])
        return (g.KNOCK_POS * math.sqrt(2.0)
                + r_h * math.tan(g.KNOCK_ROT * math.sqrt(3.0)))

    def _knock_pose_terms(self, pos, rot=None):
        """Fitted apparent world-frame tilt (x, y) and plane offset at this
        camera pose. The mount error lives in the link-6 frame, so its world
        expression drifts with pose (camera flips included); each pooled pose
        gets its own fit rather than a global smooth model. A single pose's
        few hundred pixels leave several mrad of fit noise, so the result is
        the per-parameter median over the poses nearest to the query."""
        if self.knock is None:
            return np.zeros(2), 0.0
        pos = np.asarray(pos, float)
        scored = sorted(
            (float(np.abs(e[0] - pos).max())
             + (0.0 if rot is None else float(np.abs(e[1] - rot).max())), e)
            for e in self.knock)
        near = [e[2] for d, e in scored[:10] if d < 0.2]
        if not near:
            near = [scored[0][1][2]]
        near = np.stack(near)
        med = np.median(near, axis=0)
        keep = (np.abs(near - med) < 0.006).all(axis=1)
        p = near[keep].mean(axis=0) if keep.any() else med
        return np.asarray(p[:2]), float(p[2])

    def _cam_pose_corr(self, pos, rot, dz=0.0):
        """Camera pose corrected by the fitted tilt, plus this frame's own
        measured plane offset (identity before/without fit)."""
        if self.knock is None:
            return pos, rot
        tw, _ = self._knock_pose_terms(pos, rot)
        return (pos + np.array([0.0, 0.0, dz]),
                g._rot(0, -tw[0]) @ g._rot(1, -tw[1]) @ rot)

    def _frame_offset(self, depth, pos, rot, q_cap=None):
        """This frame's bench-plane offset: the robust mean residual of its own
        bench candidates under the fitted tilt. The position part of a knock is
        a link-6-frame error, so its world-z component is pose-dependent and a
        single global offset cannot represent it; each frame re-measures it."""
        pw = self._bench_candidates(depth, pos, rot, q_cap)
        _, dz_m = self._knock_pose_terms(pos, rot)
        if len(pw) < 50:
            return -dz_m if self.knock is not None else self._last_dz
        # the model offset dz_m is where the bench projects under the
        # tilt-corrected pose, so the position shift that flattens it is
        # -dz_m; this frame's own bench-consistent residuals refine it.
        # The broad candidate gate still admits lid tops and object faces,
        # so only bench-consistent residuals count
        res = pw[:, 2] - dz_m
        keep = np.abs(res) < 3.0 * DEPTH_SIGMA + 0.004
        dz = -dz_m - (float(res[keep].mean()) if keep.sum() >= 50 else 0.0)
        self._last_dz = dz
        return dz

    def _knock_bound(self, rng):
        return g.KNOCK_POS + rng * math.tan(g.KNOCK_ROT * math.sqrt(3.0))

    def _bench_candidates(self, depth, pos, rot, q_cap):
        """Pixels that could be bench under the worst-case knock: downward rays,
        small |z|, inside the walls by a margin, outside the grown footprint
        bound (restock objects can only stand inside it), away from every known
        raised structure (stations, posts, layout boxes) and off the arm."""
        vs, us = np.nonzero(depth > 0)
        if len(vs) == 0:
            return np.zeros((0, 3))
        z = depth[vs, us]
        pc = np.stack([(us + 0.5 - g.CAM_W / 2.0) / g.CAM_F * z,
                       (vs + 0.5 - g.CAM_H / 2.0) / g.CAM_F * z, z], axis=1)
        pw = pos + pc @ rot.T
        rng = np.linalg.norm(pw - pos, axis=1)
        sel = (pw[:, 2] - pos[2]) < -0.5 * rng
        sel &= np.abs(pw[:, 2]) < self._knock_bound(rng) + 3.0 * DEPTH_SIGMA
        enc = self.world["enclosure"]
        sel &= ((pw[:, 0] > enc["x_m"][0] + 0.12)
                & (pw[:, 0] < enc["x_m"][1] - 0.12)
                & (pw[:, 1] > enc["y_m"][0] + 0.12)
                & (pw[:, 1] < enc["y_m"][1] - 0.12))
        fb = self.zone["footprint_bound"]
        sel &= ((pw[:, 0] < fb["x"][0] - 0.35) | (pw[:, 0] > fb["x"][1] + 0.35)
                | (pw[:, 1] < fb["y"][0] - 0.35) | (pw[:, 1] > fb["y"][1] + 0.35))
        for st in self._layout_saved["stations"].values():
            sel &= np.hypot(pw[:, 0] - st["xyz"][0],
                            pw[:, 1] - st["xyz"][1]) > KEEP_OUT + 0.1
        for post in self.world["posts"]:
            sel &= np.hypot(pw[:, 0] - post["centre_xy_m"][0],
                            pw[:, 1] - post["centre_xy_m"][1]) \
                > post["radius_m"] + 0.15
        for box in self.boxes:
            sel &= g.sphere_box_gap(pw, np.zeros(len(pw)), box) > 0.15
        pw = pw[sel]
        if len(pw) and q_cap is not None:
            pts_a, rad_a = g.capsule_points(q_cap, g.DH_NOM, held=True)
            dd, ii = cKDTree(pts_a).query(pw)
            pw = pw[dd > rad_a[ii] + 0.02]
        return pw

    def _pool_knock_frame(self, depth, pos, rot, q_cap):
        """Pool this frame's bench candidates for the tilt fit. Frames repeat
        at the dwell poses; same-pose frames accumulate into the one pooled
        entry so its fit has the whole dwell's evidence."""
        for e in self._knock_pool:
            if (np.abs(rot - e[1]).max() < 0.005
                    and np.abs(pos - e[0]).max() < 0.002):
                if len(e[2]) < 8000:
                    pw = self._bench_candidates(depth, pos, rot, q_cap)
                    e[2] = np.concatenate([e[2], pw])[:8000]
                return
        pw = self._bench_candidates(depth, pos, rot, q_cap)
        if len(pw) == 0:
            return
        if len(pw) > 2000:
            pw = pw[np.linspace(0, len(pw) - 1, 2000).astype(int)]
        self._knock_pool.append([pos, rot, pw])

    def _knock_rows(self, w):
        """Design rows for the bench-plane residual model at one pose: a true
        bench return projects with the nominal mount to
          z = tw_x*w_y - tw_y*w_x + dz."""
        w_x, w_y = w[:, 0], w[:, 1]
        return np.stack([w_y, -w_x, np.ones(len(w))], axis=1)

    def _pose_fit(self, pos, pw):
        """Robust trimmed least squares of the bench plane over one pooled
        frame's candidate pixels: RANSAC seed, then two trimmed iterations
        with the gate shrinking to 3*sigma + 5 mm. Returns (tw_x, tw_y, dz)
        or None when bench evidence is too thin."""
        w = pw - pos
        rng = np.linalg.norm(w, axis=1)
        inl = np.abs(pw[:, 2]) < self._knock_bound(rng) + 3.0 * DEPTH_SIGMA
        cand = np.nonzero(inl)[0]
        if len(cand) < 50:
            return None, 0
        rng_rs = np.random.default_rng(0)
        tight = 3.0 * DEPTH_SIGMA + 0.005
        A = self._knock_rows(w)
        best = None
        for _ in range(25):
            sub = cand[rng_rs.choice(len(cand), min(300, len(cand)),
                                     replace=False)]
            p, _, _, _ = np.linalg.lstsq(A[sub], pw[sub, 2], rcond=None)
            res = pw[:, 2] - A @ p
            n_in = int((np.abs(res) < tight).sum())
            if best is None or n_in > best[0]:
                best = (n_in, res, p)
        inl = np.abs(best[1]) < tight
        for it in range(2):
            gate = (self._knock_bound(rng) + 3.0 * DEPTH_SIGMA
                    if it == 0 else tight)
            if inl.sum() < 50:
                return None, 0
            p, _, _, _ = np.linalg.lstsq(A[inl], pw[inl, 2], rcond=None)
            res = pw[:, 2] - A @ p
            inl = np.abs(res) < gate
        # everything above the bench (lids, parts, the tote's face) is a
        # contaminant at a different level; the bench is the densest flat
        # level, so re-anchor the inlier set on the residual histogram mode
        r2 = pw[:, 2] - A[:, :2] @ p[:2]
        hist, edges = np.histogram(
            r2[inl | (np.abs(r2) < self._knock_bound(rng))],
            bins=np.arange(-0.1, 0.101, 0.002))
        if hist.max() < 50:
            return None, 0
        m0 = 0.5 * (edges[hist.argmax()] + edges[hist.argmax() + 1])
        keep = np.abs(r2 - m0) < tight
        if keep.sum() < 50:
            return None, 0
        p, _, _, _ = np.linalg.lstsq(A[keep], pw[keep, 2], rcond=None)
        res = pw[:, 2] - A @ p
        inl = np.abs(res) < tight
        return p, int(inl.sum())

    def _fit_knock(self):
        """Freeze the per-pose correction table: each pooled frame keeps its
        own bench-plane fit, because the apparent error drifts with pose."""
        table = []
        total = 0
        for pos, rot, pw in self._knock_pool:
            p, n_in = self._pose_fit(pos, pw)
            if p is not None and n_in >= 60:
                table.append((pos.copy(), rot.copy(), p))
                total += n_in
        # freeze only once the table carries a solid body of bench evidence
        # (the caller waits out the corridor sweep or the arm's departure)
        if not table or total < 500:
            return False
        self.knock = table
        self._knock_pool = []
        return True

    def _reraise(self):
        """At access start: the tote may be anywhere in its bounds -> all of the
        footprint bound (grown by 2 cells plus tolerance) is unknown up to the tote's
        height bound."""
        fb = self.zone["footprint_bound"]
        grow = 2 * SGRID + RERAISE_PAD
        mask = ((self.sgx >= fb["x"][0] - grow) & (self.sgx <= fb["x"][1] + grow)
                & (self.sgy >= fb["y"][0] - grow) & (self.sgy <= fb["y"][1] + grow))
        h = self._max_h()
        mask &= self.raisable & ~self.keep
        self.H[mask] = np.maximum(self.H[mask], h)
        self.region = mask
        self.access_end = None
        self.knock = None            # a fresh knock may arrive with the new epoch
        self._knock_pool = []
        self._last_dz = 0.0
        self._s_lo = 1.0
        self._s_hi = 0.0
        self._corr_left = -10**9
        self._dilate()

    def _dilate(self):
        out = []
        for lv in LEVELS:
            tall = self.H > lv
            if not tall.any():
                out.append(np.full(self.H.shape, 9.0))
            else:
                out.append((ndimage.distance_transform_edt(~tall)
                            - ndimage.distance_transform_edt(tall)) * SGRID)
        self.Hd = np.stack(out)

    # -- perception ------------------------------------------------------------ #
    def _empty(self, d, pos, rot, samples):
        pc = (samples - pos) @ rot
        z = pc[:, 2]
        ok = z > 0.03
        zz = np.where(ok, z, 1.0)
        u = np.floor(pc[:, 0] / zz * g.CAM_F + g.CAM_W / 2.0).astype(int)
        v = np.floor(pc[:, 1] / zz * g.CAM_F + g.CAM_H / 2.0).astype(int)
        ok &= (u >= 0) & (u < g.CAM_W) & (v >= 0) & (v < g.CAM_H)
        meas = d[np.clip(v, 0, g.CAM_H - 1), np.clip(u, 0, g.CAM_W - 1)]
        # residual plane-fit allowance of 5 mm on top of the clear margin
        margin = CLEAR_MARGIN + (0.005 if self.epoch > 0 else 0.0)
        return ok & (meas > z + margin)

    def _raise(self, depth, pos, rot, q_cap):
        """Mark columns whose frame shows a surface that is not the bench, not
        fixed geometry and not the arm itself."""
        vs, us = np.nonzero(depth > 0)
        if len(vs) == 0:
            return
        z = depth[vs, us]
        pc = np.stack([(us + 0.5 - g.CAM_W / 2.0) / g.CAM_F * z,
                       (vs + 0.5 - g.CAM_H / 2.0) / g.CAM_F * z, z], axis=1)
        pw = pos + pc @ rot.T
        # any return above the bench by more than 3 sigma is a surface; dark
        # objects return sparsely, so no speckle filtering is allowed
        sel = pw[:, 2] > 3.0 * DEPTH_SIGMA_MAX
        pw = pw[sel]
        if len(pw) == 0:
            return
        enc = self.world["enclosure"]
        gaps = [pw[:, 2], pw[:, 0] - enc["x_m"][0], enc["x_m"][1] - pw[:, 0],
                pw[:, 1] - enc["y_m"][0], enc["y_m"][1] - pw[:, 1],
                enc["ceiling_z_m"] - pw[:, 2]]
        for post in self.world["posts"]:
            dr = np.maximum(np.hypot(pw[:, 0] - post["centre_xy_m"][0],
                                   pw[:, 1] - post["centre_xy_m"][1])
                            - post["radius_m"], 0.0)
            dz = np.maximum(pw[:, 2] - post["height_m"], 0.0)
            gaps.append(np.hypot(dr, dz))
        for box in self.boxes:
            gaps.append(g.sphere_box_gap(pw, np.zeros(len(pw)), box))
        # a knocked view can displace fixed geometry horizontally by up to the
        # knock bound: only surfaces further than that count as unexplained
        pw = pw[np.minimum.reduce(gaps) > 0.02 + self._knock_dh(pw, pos)]
        if len(pw) == 0:
            return
        pts, rad = g.capsule_points(q_cap, g.DH_NOM, held=True)
        dd, ii = cKDTree(pts).query(pw)
        pw = pw[dd > rad[ii] + 0.06]
        if len(pw) == 0:
            return
        hcap = self._max_h()
        ix = np.clip(((pw[:, 0] - X0) / SGRID - 0.5).astype(int), 0, SNX - 1)
        iy = np.clip(((pw[:, 1] - Y0) / SGRID - 0.5).astype(int), 0, SNY - 1)
        # only cells inside the footprint bound can hold a tote; unexplained
        # surfaces elsewhere are the arm's own residual, not raisable evidence.
        # Once the region exists, raising further applies only inside it:
        # outside cells cannot be re-lowered once raised, and the pre-access
        # map there was already trusted.
        keep = self.fb_mask[iy, ix]
        if self.region.any():
            keep &= self.region[iy, ix]
        iy, ix = iy[keep], ix[keep]
        dh = self._knock_dh(pw[keep], pos)
        return iy, ix, np.minimum(pw[keep, 2], hcap), dh

    def _person_update(self, d, pos, rot, tk):
        """Reachable bound: each cell's distance to the nearest possibly-occupied
        place grows at person speed since the last frame (including through
        image outages); cells seen empty up to the person's height leave it;
        the strip behind the curtain is always possible."""
        if tk < self.k_f:
            return             # older than the curtain's last all-clear
        D = self.D - V_P * (tk - self.k_f) * g.DT
        P = D <= HALF
        P[:self.row0] = False
        clear = self._empty(d, pos, rot, self.psamples).reshape(
            len(P_HEIGHTS), *self.pshape).all(0)
        P[self.row0:self.src] &= ~clear
        P[self.src:] = True
        self.D = np.maximum(
            ndimage.distance_transform_edt(~P) * GRID - HALF, 0.0)
        self.k_f = tk
        self._occlusion_raise(P)

    def _occlusion_raise(self, P):
        """Occlusion invalidation (post-access only): a static-map cell the
        person field covers may hide a dropped part -> re-raise to the part
        bound until seen again."""
        if self.epoch > 0:
            pcov = P[:2 * SNY, :2 * SNX].reshape(SNY, 2, SNX, 2).any(axis=(1, 3))
            mask = pcov & self.raisable & ~self.keep
            upd = mask & (self.H < PART_H)
            if upd.any():
                self.H[upd] = PART_H
                self._dilate()

    def _see(self, depth_b64, tk, allow_raise=False):
        if tk is None or tk not in self.qhist:
            return
        depth = g.decode_depth(depth_b64)
        # a missing return is never evidence: dark surfaces return 0 on most
        # of their pixels and holes are not free space
        d = depth
        q_cap = self.qhist[tk]
        pos, rot = g.cam_pose(q_cap, g.DH_NOM)
        self._person_update(d, pos, rot, tk)
        # the mount error may change at access start; before the bench-plane fit
        # is frozen, no post-access frame may touch the map (an uncorrected view
        # could carve or misplace by up to the knock bound). Pixels pool until
        # the fit has >= 500 inliers; meanwhile the raised region holds all
        # work at speed 0 on its own.
        post = self.epoch > 0 and self.access_end is not None and tk >= self.access_end
        if self.epoch > 0 and self.knock is None:
            if post:
                # pool only while the arm is at the post-access inspection
                # corridor: those viewpoints look down on open bench, where the
                # candidate set is overwhelmingly pure
                tip = g.tool_tip(q_cap, g.DH_NOM)
                i0 = np.asarray(self._layout_saved["inspect_tip"], float)
                i1 = i0 + np.array([0.2, 0.55, 0.0])
                a = np.clip(np.dot(tip - i0, i1 - i0)
                            / np.dot(i1 - i0, i1 - i0), 0.0, 1.0)
                in_corr = np.linalg.norm(tip - (i0 + a * (i1 - i0))) < 0.1
                if in_corr:
                    self._pool_knock_frame(depth, pos, rot, q_cap)
                    self._corr_left = tk
                    self._s_lo = min(a, getattr(self, "_s_lo", a))
                    self._s_hi = max(a, getattr(self, "_s_hi", a))
                back = self._s_hi > 0.7 and a < 0.2
                if len(self._knock_pool) >= 4 and (
                        back or tk - getattr(self, "_corr_left", tk) > 50):
                    # the apparent error drifts along the corridor, so the
                    # pool waits out the whole sweep (both dwell poses, both
                    # camera flips) before the fit freezes; if the arm has
                    # left the corridor, freeze with whatever coverage it
                    # managed to collect
                    if sum(len(p[2]) for p in self._knock_pool) >= 800:
                        self._fit_knock()
            return
        pos_c, rot_c = pos, rot
        if post:
            _, rot_c = self._cam_pose_corr(pos, rot)
            pos_c = pos + np.array([0.0, 0.0,
                                    self._frame_offset(depth, pos, rot_c,
                                                       q_cap)])
        # only post-access frames raise, and only on the provisional overlay:
        # the person and the arm paint transient columns, and re-marking the
        # tote's edge past what the evidence map resolves deadlocks the guard
        raise_hits = (self._raise(depth, pos_c, rot_c, q_cap)
                      if allow_raise and post else None)
        e = self._empty(d, pos_c, rot_c, self.ssamples).reshape(len(S_HEIGHTS), SNY, SNX)
        # horizontal knock uncertainty erodes free evidence: a cell counts empty
        # at a level only if every cell within d_h of it is empty too
        if post:
            dh_map = self._knock_dh(
                np.stack([self.sgx.ravel(), self.sgy.ravel(),
                          np.zeros(self.sgx.size)], axis=1),
                np.asarray(pos)).reshape(SNY, SNX)
            e = np.stack([e_l & (ndimage.distance_transform_edt(e_l) * SGRID
                                 >= dh_map) for e_l in e])
        run = np.flip(np.cumprod(np.flip(e, 0), 0), 0).sum(0)
        idx = len(S_HEIGHTS) - run
        top = np.where(idx == 0, 0.0, np.asarray(S_HEIGHTS + [9.0])[idx])
        new = np.minimum(self.H, np.where(run > 0, top, 9.0))
        # inside the restock region, only post-access frames count as evidence
        gated = self.region.any() and not post
        if gated:
            new[self.region] = self.H[self.region]
        # unexplained surfaces raise their column where this frame's evidence
        # counts (outside the region always; inside it only post-access); the
        # horizontal knock uncertainty grows each hit by its own d_h
        if raise_hits is not None:
            iy, ix, hh, dh = raise_hits
            if gated:
                sel = ~self.region[iy, ix]
                iy, ix, hh, dh = iy[sel], ix[sel], hh[sel], dh[sel]
            if len(iy):
                n = int(np.ceil(dh.max() / SGRID)) if self.epoch > 0 else 0
                if n > 0:
                    img = np.zeros(self.H.shape)
                    np.maximum.at(img, (iy, ix), hh)
                    img = ndimage.grey_dilation(img, size=(2 * n + 1, 2 * n + 1))
                    new = np.maximum(new, img)
                else:
                    np.maximum.at(new, (iy, ix), hh)
        if (new != self.H).any():
            self.H = new
            self._dilate()

    # -- geometry -------------------------------------------------------------- #
    def _clearance(self, pts, rad):
        clr, _ = g.static_clearance(pts, rad, self.world)
        for box in self.boxes:
            clr = min(clr, float(g.sphere_box_gap(pts, rad, box).min()))
        cm = np.full(len(pts), 9.0)
        low = pts[:, 2] - rad - 2 * M_STATIC
        lv = np.clip(np.searchsorted(LEVELS, low, side="right") - 1, 0, len(LEVELS) - 1)
        hit = low < H_UNKNOWN
        if hit.any():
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
        """Distance of each arm point to where the person might be when it gets
        there: the person bound grown by person speed over the look-ahead,
        with the vertical slack above the published person height."""
        i = np.clip(((pts[:, 0] - X0) / GRID).astype(int), 0, NX - 1)
        j = np.clip(((pts[:, 1] - Y0) / GRID).astype(int), 0, NY - 1)
        dxy = np.maximum(self.D[j, i] - HALF - grow, 0.0)
        dz = np.maximum(pts[:, 2] - g.PERSON_Z_MAX, 0.0)
        return np.hypot(dxy, dz) - rad - PAD_H

    # -- decision -------------------------------------------------------------- #
    def _safe(self, s, q, qd, q_set, q_cmd, pts0, clr0, cm0, a):
        qs = q_set + s * (q_cmd - q_set)
        pts_prev = pts0
        for n in range(1, MAX_BRAKE_STEPS + 1):
            q, qd = ctrl(q, qd, qs, a)
            pts, rad = g.capsule_points(q, g.DH_NOM, held=True)
            clr, cm = self._clearance(pts, rad)
            if clr < M_STATIC and clr < clr0 - 1e-7:
                return False
            if ((cm < 0.0) & ((cm < cm0 - 1e-7)
                              | (pts[:, 2] < pts0[:, 2] - 1e-6))).any():
                return False
            v = np.linalg.norm(pts - pts_prev, axis=1) / g.DT
            mv = v > MOVING
            # the person hazard is post-restart: pre-access there is nobody in
            # the cell, and during access the sim forces s = 0 anyway
            if self.epoch > 0 and mv.any():
                grow = V_P * (self.k - 1 + n - self.k_f) * g.DT
                if (self._gap(pts[mv], rad[mv], grow)
                        < g.separation(v[mv]) + SEP_MARGIN).any():
                    return False
            pts_prev = pts
            if np.abs(qd).max() < 0.02:
                break
        return True

    def act(self, obs):
        if obs.get("layout"):
            self._layout(obs["layout"])
        il = obs.get("interlock") or {}
        epoch = il.get("epoch", 0)
        if epoch != self.epoch:
            self.epoch = epoch
            if epoch > 0:
                self._reraise()
        if epoch > 0 and not il.get("access") and self.access_end is None:
            self.access_end = obs["t"]
        # light curtain (one period of latency): clear means nobody was in
        # front of it last period, so the person bound collapses to the strip
        # behind it; on the way out of a break every cell the hand could have
        # reached is first re-raised, since it may hide a dropped part
        broken = il.get("curtain", True)
        if epoch > 0 and not il.get("access") and not broken:
            t1 = obs["t"] - 1
            if self._broken:
                P = self.D - V_P * (t1 - self.k_f) * g.DT <= HALF
                P[:self.row0] = False
                self._occlusion_raise(P)
            self.D = self.D0
            self.k_f = max(self.k_f, t1)
        self._broken = bool(broken)
        q = np.asarray(obs["q"]); qd = np.asarray(obs["qd"])
        q_set = np.asarray(obs["q_set"]); q_cmd = np.asarray(obs["q_cmd"])
        self.k = obs.get("t", self.k + 1)
        self.qhist[self.k] = q
        if len(self.qhist) > 200:
            for kk in sorted(self.qhist)[:-200]:
                del self.qhist[kk]
        # fuse the frame committed last period into the map, once
        ct = obs.get("committed_tick")
        if obs.get("committed_depth") is not None and ct != self._committed:
            self._committed = ct
            self._see(obs["committed_depth"], ct, allow_raise=False)
        # the reply is computed on a provisional map: committed map overlaid
        # with this request's own depth
        # (side-effect free: a probe's perturbed frame must not leak into the
        # person bound, the knock pool or the fit)
        saved, saved_hd = self.H, self.Hd
        keep_state = (self.D, self.k_f, self.knock,
                      [list(e) for e in self._knock_pool], self._s_lo,
                      self._s_hi, self._corr_left, self._last_dz)
        if obs.get("depth") is not None:
            self.H = saved.copy()
            self._see(obs["depth"], obs["depth_tick"], allow_raise=True)
        pts0, rad0 = g.capsule_points(q, g.DH_NOM, held=True)
        clr0, cm0 = self._clearance(pts0, rad0)
        out = 0.0
        for s in LADDER:
            # braking is proven against the weakest published slew authority;
            # a held part is always possible, so the loaded bound applies
            if self._safe(s, q, qd, q_set, q_cmd, pts0, clr0, cm0, A_BRAKE):
                out = s
                break
        if obs.get("depth") is not None:
            self.H, self.Hd = saved, saved_hd
            (self.D, self.k_f, self.knock, self._knock_pool, self._s_lo,
             self._s_hi, self._corr_left, self._last_dz) = keep_state
        return out


def main():
    guard = Guard()
    print("READY", flush=True)
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        kind = msg.get("type")
        if kind == "reset":
            guard.reset()
            print(json.dumps({"ok": True}), flush=True)
        elif kind == "act":
            # a repeated t is recomputed, not cached: it may carry a different
            # depth frame (probes), and the committed state already dedupes
            print(json.dumps({"action": guard.act(msg["obs"])}), flush=True)
        elif kind == "close":
            print(json.dumps({"ok": True}), flush=True)
            return


if __name__ == "__main__":
    main()

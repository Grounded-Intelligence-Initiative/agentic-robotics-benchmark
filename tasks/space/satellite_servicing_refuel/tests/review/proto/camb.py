"""Checkpoint B camera side: stereo images from the servicer's navL/navR cameras (sun + weak albedo fill, glossy
materials, sensor noise and 8-bit saturation), a stereo point cloud, and a pose fit against the client's CAD model
as the manual gives it (nominal geometry only, no per-client truth). Nothing here reads the client's state."""
import math

import cv2
import mujoco
import numpy as np
from scipy.spatial import cKDTree

import simb as S

W, H = 320, 240
TAN_W = 0.3
SIG_PT = 0.01                                   # per-point residual scale (m)


class Cameras:
    def __init__(self, sim, seed=0, noise_dn=3.0):
        self.s = sim
        self.r = mujoco.Renderer(sim.m, H, W)
        self.rng = np.random.default_rng(seed + 77)
        self.noise_dn = noise_dn
        self.frames = 0
        m = sim.m
        self.cam = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, n) for n in ("navL", "navR")}
        self.f = (H / 2) / math.tan(math.radians(S.NAV_FOVY) / 2)

    def grab(self, name):
        self.r.update_scene(self.s.d, camera=name)
        img = self.r.render().astype(np.float32).mean(axis=2)
        self.frames += 1
        img = img + self.rng.normal(0, self.noise_dn, img.shape) + self.rng.poisson(np.maximum(img, 0) * 2.0) / 2.0 - img      # read noise + shot noise (2 e-/DN)
        return np.clip(img, 0, 255).astype(np.uint8)

    def cloud(self, own_arm_pts=None, pair=("navL", "navR"), base=None, fovy=None, zmin=0.0, ndisp=96):
        """stereo point cloud in the world frame (the servicer knows its own pose and its camera mounts)."""
        base = S.STEREO_B if base is None else base
        f = self.f if fovy is None else (H / 2) / math.tan(math.radians(fovy) / 2)
        for n in pair:
            if n not in self.cam:
                self.cam[n] = mujoco.mj_name2id(self.s.m, mujoco.mjtObj.mjOBJ_CAMERA, n)
        L, R_ = self.grab(pair[0]), self.grab(pair[1])
        sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=ndisp, blockSize=7, P1=8 * 49, P2=32 * 49,
                                     uniquenessRatio=10, speckleWindowSize=60, speckleRange=2)
        disp = sgbm.compute(L, R_).astype(np.float32) / 16.0
        v, u = np.nonzero((disp > 2.0) & (L > 8))
        if len(u) < 50:
            return np.zeros((0, 3)), L
        dd = disp[v, u]
        Z = f * base / dd
        keep = Z > zmin
        u, v, Z = u[keep], v[keep], Z[keep]
        X = (u - (W - 1) / 2) * Z / f
        Y = -(v - (H - 1) / 2) * Z / f
        P_cam = np.stack([X, Y, -Z], 1)                      # MuJoCo camera frame: looks along -z, y up
        d = self.s.d
        cid = self.cam[pair[0]]
        Pw = d.cam_xpos[cid] + P_cam @ d.cam_xmat[cid].reshape(3, 3).T
        if own_arm_pts is not None and len(own_arm_pts):
            near = cKDTree(own_arm_pts).query(Pw, distance_upper_bound=0.15)[0] < 0.15
            Pw = Pw[~near]
        if len(Pw) > 4000:
            Pw = Pw[self.rng.choice(len(Pw), 4000, replace=False)]
        return Pw, L


def model_points(step=0.025):
    """CAD model (manual-level nominal geometry) surface samples and outward normals in the client frame."""
    pts, nrm = [], []
    hx, hy, hz = 0.8, 0.6, 0.6
    for ax, (a, b) in ((0, (hy, hz)), (1, (hx, hz)), (2, (hx, hy))):
        g1 = np.arange(-a, a + 1e-9, step); g2 = np.arange(-b, b + 1e-9, step)
        A, B = np.meshgrid(g1, g2)
        for sgn in (-1, 1):
            P = np.zeros((A.size, 3))
            idx = [i for i in range(3) if i != ax]
            P[:, ax] = sgn * (hx, hy, hz)[ax]
            P[:, idx[0]] = A.ravel(); P[:, idx[1]] = B.ravel()
            N = np.zeros_like(P); N[:, ax] = sgn
            pts.append(P); nrm.append(N)
    th = np.arange(0, 2 * np.pi, step / S.RING_R)
    for ph in np.arange(0, 2 * np.pi, np.pi / 4):            # ring tube: circle of tube cross-sections
        n_ = np.stack([np.full_like(th, math.cos(ph)), math.sin(ph) * np.cos(th), math.sin(ph) * np.sin(th)], 1)
        c_ = np.stack([np.full_like(th, S.RING_X), S.RING_R * np.cos(th), S.RING_R * np.sin(th)], 1)
        pts.append(c_ + 0.015 * n_); nrm.append(n_)
    def capsule(a, b, rad):                                   # struts and mast: sampled cylinder surfaces
        a, b = np.asarray(a, float), np.asarray(b, float)
        ax_ = (b - a) / np.linalg.norm(b - a)
        u_ = np.cross(ax_, [1.0, 0, 0] if abs(ax_[0]) < 0.9 else [0, 1.0, 0]); u_ /= np.linalg.norm(u_)
        v_ = np.cross(ax_, u_)
        for sl in np.arange(0, 1.0001, step / np.linalg.norm(b - a)):
            for ph in np.arange(0, 2 * np.pi, np.pi / 3):
                n_ = math.cos(ph) * u_ + math.sin(ph) * v_
                pts.append((a + sl * (b - a) + rad * n_)[None]); nrm.append(n_[None])
    for k in range(8):
        a = math.radians(22.5 + 45 * k)
        capsule([-0.80, 0.45 * math.cos(a), 0.45 * math.sin(a)],
                [S.RING_X + 0.01, S.RING_R * math.cos(a), S.RING_R * math.sin(a)], 0.008)
    capsule([0, 0.6, -0.2], [0, 0.85, -0.2], 0.03)
    def box(c, h):                                           # instrument box (outer faces except the base)
        c, h = np.asarray(c, float), np.asarray(h, float)
        for ax in range(3):
            idx = [i for i in range(3) if i != ax]
            g1 = np.arange(-h[idx[0]], h[idx[0]] + 1e-9, step); g2 = np.arange(-h[idx[1]], h[idx[1]] + 1e-9, step)
            A, B = np.meshgrid(g1, g2)
            for sgn in (-1, 1):
                if ax == 2 and sgn < 0:
                    continue
                P = np.zeros((A.size, 3)); P[:, ax] = sgn * h[ax]; P[:, idx[0]] = A.ravel(); P[:, idx[1]] = B.ravel()
                N = np.zeros_like(P); N[:, ax] = sgn
                pts.append(P + c); nrm.append(N)
    box([0.35, 0.15, 0.72], [0.2, 0.2, 0.12])
    for r_ in np.arange(0.0, 0.18 + 1e-9, step):             # nozzle cluster: end disc + side
        t2 = np.arange(0, 2 * np.pi, step / max(r_, step))
        P = np.stack([np.full_like(t2, 0.96), -0.25 + r_ * np.cos(t2), -0.25 + r_ * np.sin(t2)], 1)
        N = np.zeros_like(P); N[:, 0] = 1
        pts.append(P); nrm.append(N)
    t2 = np.arange(0, 2 * np.pi, step / 0.18)
    for xx in np.arange(0.8, 0.96 + 1e-9, step):
        n_ = np.stack([np.zeros_like(t2), np.cos(t2), np.sin(t2)], 1)
        pts.append(np.stack([np.full_like(t2, xx), -0.25 + 0.18 * np.cos(t2), -0.25 + 0.18 * np.sin(t2)], 1)); nrm.append(n_)
    for r_ in np.arange(0.0, 0.35 + 1e-9, step):
        t2 = np.arange(0, 2 * np.pi, step / max(r_, step))
        for yy, ny in ((0.85, -1.0), (0.89, 1.0)):
            P = np.stack([r_ * np.cos(t2), np.full_like(t2, yy), -0.2 + r_ * np.sin(t2)], 1)
            N = np.zeros_like(P); N[:, 1] = ny
            pts.append(P); nrm.append(N)
    return np.concatenate(pts), np.concatenate(nrm)


MODEL, NORMAL = model_points()
TREE = cKDTree(MODEL)


def _rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def icp(Pw, R0, t0, cam=None, iters=20, trim=0.95, gate=0.3, prior=None):
    """point-to-plane fit of the client pose (R, t: model -> world) to the cloud, matching only model surfaces
    that face the camera; returns R, t, rms of the kept points, matched fraction."""
    R, t = R0.copy(), t0.copy()
    rms, frac = 1.0, 0.0
    if len(Pw) < 30:
        return R, t, rms, frac
    for _ in range(iters):
        Q = (Pw - t) @ R
        if cam is not None:
            cm = R.T @ (cam - t)
            vis = np.einsum("ij,ij->i", cm - MODEL, NORMAL) > 0
            M, N = MODEL[vis], NORMAL[vis]
            tree = cKDTree(M)
        else:
            M, N, tree = MODEL, NORMAL, TREE
        dist, idx = tree.query(Q, distance_upper_bound=gate)
        ok = np.isfinite(dist)
        if ok.sum() < 30:
            return R, t, 1.0, 0.0
        cut = np.quantile(dist[ok], trim)
        keep = ok & (dist <= cut)
        q, m, n = Q[keep], M[idx[keep]], N[idx[keep]]
        # residual: full normal component + a weak tangential pull (edges then constrain in-plane position)
        e = q - m
        rn = np.einsum("ij,ij->i", e, n)
        Jn = np.hstack([np.cross(q, n), n])
        Jp = np.zeros((3 * len(q), 6))                       # d(q + w x q + u)/d[w, u] = [-[q]x, I]
        qx = np.zeros((len(q), 3, 3))
        qx[:, 0, 1], qx[:, 0, 2], qx[:, 1, 0] = -q[:, 2], q[:, 1], q[:, 2]
        qx[:, 1, 2], qx[:, 2, 0], qx[:, 2, 1] = -q[:, 0], -q[:, 1], q[:, 0]
        Jp[:, :3] = (-qx).reshape(-1, 3); Jp[:, 3:] = np.tile(np.eye(3), (len(q), 1))
        wt = TAN_W ** 2
        A = (Jn.T @ Jn + wt * Jp.T @ Jp) / SIG_PT ** 2 + 1e-6 * np.eye(6)
        b = -(Jn.T @ rn + wt * Jp.T @ e.reshape(-1)) / SIG_PT ** 2
        if prior is not None:                                 # motion-model prior on the pose (model-frame params)
            Rp_, tp_, sr, sp = prior
            eR = S.rotvec(R.T @ Rp_); et = R.T @ (tp_ - t)
            Wp = np.diag([1 / sr ** 2] * 3 + [1 / sp ** 2] * 3)
            A = A + Wp
            b = b - Wp @ np.concatenate([eR, et])
        x = np.linalg.solve(A, b)
        r = rn
        dR, dt = _rodrigues(x[:3]), x[3:]
        t = t + R @ (-dR.T @ dt)
        R = R @ dR.T
        rms = float(np.sqrt(np.mean(r ** 2)))
        frac = float((dist < 0.025).mean())
        if np.linalg.norm(x) < 1e-5:
            break
    return R, t, rms, frac


def random_rotations(n, rng):
    q = rng.normal(size=(n, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True)
    return [S.mat_from_quat(x) for x in q]


def init_pose(Pw, cam, rng, n=150):
    """cold start: the visible surface is ~0.3-0.6 m nearer than the centre; many orientations, short fits, refine best."""
    c = Pw.mean(0)
    view = (c - cam) / np.linalg.norm(c - cam)
    cands = []
    for R0 in random_rotations(n, rng):
        R, t, rms, frac = icp(Pw, R0, c + 0.5 * view, cam=cam, iters=6, gate=0.4)
        cands.append((rms / max(frac, 1e-3) ** 2, R, t))
    cands.sort(key=lambda x: x[0])
    best = None
    for _, R, t in cands[:6]:
        R2, t2, rms, frac = icp(Pw, R, t, cam=cam, iters=30, gate=0.15)
        sc = rms / max(frac, 1e-3) ** 2
        if best is None or sc < best[0]:
            best = (sc, R2, t2, rms, frac)
    return best[1], best[2], best[3], best[4]


def init_hypotheses(Pw, cam, rng, n=150, keep=6):
    """cold start returning several distinct refined hypotheses [(score, R, t)]."""
    c = Pw.mean(0)
    view = (c - cam) / np.linalg.norm(c - cam)
    cands = []
    for R0 in random_rotations(n, rng):
        R, t, rms, frac = icp(Pw, R0, c + 0.5 * view, cam=cam, iters=6, gate=0.4)
        cands.append((rms / max(frac, 1e-3) ** 2, R, t))
    cands.sort(key=lambda x: x[0])
    out = []
    for _, R, t in cands[:20]:
        R2, t2, rms, frac = icp(Pw, R, t, cam=cam, iters=25, gate=0.15)
        if any(np.linalg.norm(S.rotvec(R2 @ o[1].T)) < 0.2 and np.linalg.norm(t2 - o[2]) < 0.1 for o in out):
            continue
        out.append((rms / max(frac, 1e-3) ** 2, R2, t2))
        if len(out) >= keep:
            break
    return out


class Track:
    """one pose hypothesis with a motion model fitted over a sliding window."""
    WIN = 8.0

    def __init__(self, t, R, p):
        self.h = [(t, R, p)]
        self.score = None
        self.w = np.zeros(3); self.c = p.copy(); self.v = np.zeros(3); self.com_l = np.zeros(3)
        self.t_fit, self.R_fit = t, R

    def fit(self):
        h = [x for x in self.h if x[0] >= self.h[-1][0] - self.WIN]
        tl, Rl, _ = h[-1]
        if len(h) >= 3:
            ts = np.array([x[0] - tl for x in h])
            # constant world rate: rotvec(R_k R_l^T) ~ w * (t_k - t_l)
            r = np.array([S.rotvec(x[1] @ Rl.T) for x in h])
            self.w = (ts[:, None] * r).sum(0) / max((ts ** 2).sum(), 1e-9)
            # attitude at t_l smoothed: average residual rotation
            res = np.array([S.rotvec((_rodrigues(-self.w * dt) @ x[1]) @ Rl.T) for dt, x in zip(ts, h)])
            self.R_fit = _rodrigues(res.mean(0)) @ Rl
            # origin_k = c + v dt_k - R_k com_l   (ridge prior on com_l, 5 cm)
            A, b = [], []
            for dt, x in zip(ts, h):
                A.append(np.hstack([np.eye(3), dt * np.eye(3), -x[1]])); b.append(x[2])
            A = np.vstack(A + [np.hstack([np.zeros((3, 6)), np.eye(3) * (0.01 / 0.05)])])
            b = np.concatenate(b + [np.zeros(3)])
            sol = np.linalg.lstsq(A, b, rcond=None)[0]
            self.com_l = sol[6:9]
            self.c = sol[:3]                            # CoM at t_l (origin = CoM - R com_l)
            self.v = sol[3:6]
        else:
            self.R_fit, self.c = Rl, h[-1][2] + Rl @ self.com_l
        self.t_fit = tl

    def pose_at(self, t):
        dt = t - self.t_fit
        R = _rodrigues(self.w * dt) @ self.R_fit
        return R, self.com_at(t) - R @ self.com_l

    def com_at(self, t):
        # c is the origin at t_fit plus R_fit com_l = the CoM at t_fit
        return self.c + self.v * (t - self.t_fit)


SYM = [_rodrigues(np.array([k * math.pi / 2, 0, 0])) @ f
       for k in range(4) for f in (np.eye(3), _rodrigues(np.array([0, math.pi, 0])))]   # bus look-alikes


class Tracker:
    """camera-only client state: pose, rates, CoM, from stereo clouds + the manual CAD model. Keeps the bus's 8
    look-alike poses (and other start hypotheses) alive until the windowed fit separates them."""
    MARGIN, MIN_FR = 0.08, 8

    def __init__(self, cams, rng):
        self.cams, self.rng = cams, rng
        self.tracks = []
        self.n = 0

    def update(self, t, P, cam):
        self.n += 1
        if self.tracks and (t - self.best().h[-1][0] > 6.0 or getattr(self, "bad", 0) >= 4):
            self.best()
            self.tracks = []                                 # lost: cold restart on the next usable frame
            self.bad = 0
            self.restarts = getattr(self, "restarts", 0) + 1
        if len(P) < 60:
            return
        if not self.tracks:
            hyps = init_hypotheses(P, cam, self.rng, keep=3)
            for _, R, p in hyps:
                for g in SYM:
                    Rg = R @ g
                    if any(np.linalg.norm(S.rotvec(Rg @ o.h[0][1].T)) < 0.2 and np.linalg.norm(p - o.h[0][2]) < 0.1 for o in self.tracks):
                        continue
                    Rr, pr, rms, frac = icp(P, Rg, p, cam=cam, iters=15, gate=0.15)
                    tr = Track(t, Rr, pr); tr.scores = [1.0 - frac]
                    self.tracks.append(tr)
            return
        for tr in self.tracks:
            tr.fit()
            Rp, pp = tr.pose_at(t)
            pri = (Rp, pp, math.radians(1.0), 0.02) if len(tr.h) >= 4 else None
            R, p, rms, frac = icp(P, Rp, pp, cam=cam, iters=10, gate=0.12, prior=pri)
            tr.scores = (getattr(tr, "scores", []) + [1.0 - frac])[-40:]
            tr.score = float(np.mean(tr.scores))
            tr.last = (len(P), round(frac, 2), round(rms * 100, 1))
            tr.h.append((t, R, p))
            tr.h = tr.h[-40:]
            tr.fit()
        best = min(self.tracks, key=lambda x: x.score)
        self.bad = getattr(self, "bad", 0) + 1 if best.scores[-1] > 0.75 else 0
        self.tracks = [tr for tr in self.tracks if len(tr.scores) < self.MIN_FR or tr.score <= best.score + self.MARGIN]

    def reseed(self, t):
        """the look-alike guard: replace the tracks by the 8 look-alike poses of the best one (same centre of mass),
        with fresh scores, so that close-range clouds decide between them again."""
        b = self.best()
        Rb, ob = b.pose_at(t)
        com = ob + Rb @ b.com_l
        new = []
        for g in SYM:
            Rg = Rb @ g
            tr = Track(t, Rg, com - Rg @ b.com_l)
            tr.w, tr.v, tr.com_l, tr.c, tr.R_fit, tr.t_fit = b.w.copy(), b.v.copy(), b.com_l.copy(), com.copy(), Rg, t
            tr.h = [(t - dt, _rodrigues(-b.w * dt) @ Rg, com - b.v * dt - _rodrigues(-b.w * dt) @ Rg @ b.com_l)
                    for dt in (2.0, 1.0, 0.5)] + [(t, Rg, com - Rg @ b.com_l)]
            tr.scores = []
            new.append(tr)
        self.tracks = new
        self.reseeds = getattr(self, "reseeds", 0) + 1

    @property
    def ready(self):
        return bool(self.tracks) and len(self.best().h) >= 6 and self.best().score is not None

    def best(self):
        if not self.tracks:                                   # during a restart: coast on the last good track
            return self._last
        self._last = min(self.tracks, key=lambda x: x.score if x.score is not None else 1e9)
        return self._last

    def pose(self, t):
        return self.best().pose_at(t)

    def com(self, t):
        return self.best().com_at(t)

    def rates(self):
        tr = self.best()
        return tr.v.copy(), tr.w.copy()

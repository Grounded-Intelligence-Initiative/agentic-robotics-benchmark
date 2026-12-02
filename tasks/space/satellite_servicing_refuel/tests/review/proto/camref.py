"""Checkpoint B1: the reference with camera-only relative navigation for approach, window timing and grapple.
The client's pose, rates and CoM come from camb.Tracker (servicer stereo) and, for the last seconds, a wrist-stereo
fit; attitude prediction uses the manual's NOMINAL inertia. Everything after the grapple is the privileged reference.
Usage: camref.py N [first]  (needs MUJOCO_GL=egl on the host)"""
import json, math, sys, time
from multiprocessing import Pool
import mujoco
import numpy as np
import simb as S, refb as R, camb as C

I_NOM = np.diag([192.0, 267.0, 267.0]) * 900.0 / 800.0      # manual: nominal client inertia (mass 900 kg)


class CamRef(R.Ref):
    def __init__(self, sim, seed, cfg=None):
        super().__init__(sim, cfg=cfg)
        self.cams = C.Cameras(sim, seed)
        self.trk = C.Tracker(self.cams, np.random.default_rng(seed))
        self.t_nav = -1e9; self.t_wr = -1e9; self.t_plan = 0.0
        self.fine = None            # (t, R, origin) from the wrist pair
        self.err = []               # (t, pos err, att err, rate err) for the report: truth used ONLY to score

    # ---- sensing
    def cam_pos(self, n):
        return self.s.d.cam_xpos[self.cams.cam[n]].copy()

    def arm_points(self):
        """own arm surface hint from the servicer's own joint angles (forward kinematics): points along each link."""
        s = self.s
        m, d = s.m, s.d
        if not hasattr(self, "_arm_geoms"):
            arm_bodies = {s.bid["a1"]} | {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in
                                          ("a2", "a3", "a4", "a5", "a6", "a7", "hand")}
            self._arm_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in arm_bodies]
        pts = []
        for g in self._arm_geoms:
            c = d.geom_xpos[g]; Rg = d.geom_xmat[g].reshape(3, 3)
            half = m.geom_size[g][1] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0
            for a in np.linspace(-half, half, max(2, int(2 * half / 0.08) + 1)):
                pts.append(c + Rg[:, 2] * a)
        return np.array(pts)

    def nav_frame(self):
        P, _ = self.cams.cloud(own_arm_pts=self.arm_points())
        self.trk.update(self.s.t, P, self.cam_pos("navL"))

    def wrist_frame(self):
        s = self.s
        P, _ = self.cams.cloud(pair=("wL", "wR"), base=S.WRIST_B, fovy=S.WRIST_FOVY, zmin=0.12, ndisp=112)
        if len(P) < 60:
            return
        if self.fine is not None and s.t - self.fine[0] < 1.0:
            tf, Rf, of = self.fine
            v, w = self.trk.rates()
            dt = s.t - tf
            Rp = C._rodrigues(w * dt) @ Rf
            com_l = self.trk.best().com_l
            op = (of + Rf @ com_l) + v * dt - Rp @ com_l
        else:
            Rp, op = self.trk.pose(s.t)
        Rr, orr, rms, frac = C.icp(P, Rp, op, cam=self.cam_pos("wL"), iters=12, gate=0.06)
        if frac > 0.4:
            self.fine = (s.t, Rr, orr)

    def on_tick(self):
        s = self.s
        t_star = self.W["t_star"]
        com = self.trk.com(s.t)
        far = np.linalg.norm(com - s.pose("serv")[0]) > 4.5
        hz = 1.0 if (far and s.t < t_star - 20) else 2.0
        if s.t - self.t_nav >= 1.0 / hz - 1e-9:
            self.t_nav = s.t
            self.nav_frame()
            self.score()
        if s.t >= t_star - 6.0 and s.t - self.t_wr >= 0.2 - 1e-9:
            self.t_wr = s.t
            self.wrist_frame()
        if self.cfg.get("reseed") and not getattr(self, "reseeded", False) and self.phase == "approach" \
                and np.linalg.norm(com - s.pose("serv")[0]) < 3.2:
            self.reseeded = True                                   # look-alike guard at close range
            self.trk.reseed(s.t)
            self.log.append(("reseed", round(s.t, 1)))
        if self.phase == "approach" and s.t < t_star - 30.0 and s.t - self.t_plan >= 10.0:
            self.t_plan = s.t
            old = dict(self.W)
            if not self.plan_window(near=t_star):
                self.W = old

    def observe(self):
        """hold position and watch until the tracker has a single, settled hypothesis."""
        s = self.s
        self.phase = "observe"
        while s.t < 120.0:
            if s.t - self.t_nav >= 1.0 - 1e-9:
                self.t_nav = s.t
                self.nav_frame()
            if self.trk.ready and s.t >= 20.0:
                break
            f, tq = self.thrust_damp(1.0)
            vs, _ = s.body_vel("serv")
            yield dict(thrust_f=-650.0 * 0.5 * vs, thrust_t=tq, **self.hold_arm())
        self.log.append(("observed", round(s.t, 1)))

    # ---- state providers
    def est_pose(self):
        Rc, o = self.trk.pose(self.s.t)
        return o, Rc

    def est_pose_fine(self):
        s = self.s
        if self.fine is not None and s.t - self.fine[0] < 0.6:
            tf, Rf, of = self.fine
            v, w = self.trk.rates()
            dt = s.t - tf
            com_l = self.trk.best().com_l
            Rp = C._rodrigues(w * dt) @ Rf
            return (of + Rf @ com_l) + v * dt - Rp @ com_l, Rp
        return self.est_pose()

    def est_com(self):
        v, w = self.trk.rates()
        return self.trk.com(self.s.t), v, w

    def est_com_l(self):
        return self.trk.best().com_l.copy()

    def est_lip_vel(self, lip_l):
        o, Rc = self.est_pose_fine()
        com, v, w = self.est_com()
        com_f = o + Rc @ self.trk.best().com_l
        return v + np.cross(w, o + Rc @ lip_l - com_f), w

    def predict_attitude(self, horizon, dt=0.1):
        Rc, _ = self.trk.pose(self.s.t)
        _, w_world = self.trk.rates()
        I = I_NOM; Iinv = np.linalg.inv(I)
        w = Rc.T @ w_world
        out = []
        for k in range(int(horizon / dt)):
            out.append(Rc.copy())
            f = lambda wb: Iinv @ (-np.cross(wb, I @ wb))
            k1 = f(w); k2 = f(w + 0.5 * dt * k1); k3 = f(w + 0.5 * dt * k2); k4 = f(w + dt * k3)
            w_mid = w + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            wa = 0.5 * (w + w_mid)
            Rc = Rc @ R.rot_axis(wa, np.linalg.norm(wa) * dt) if np.linalg.norm(wa) > 1e-12 else Rc
            w = w_mid
        return out

    def score(self):
        s = self.s
        if not self.trk.ready:
            return
        cp, cR = s.pose("client")
        o, Rc = self.est_pose()
        _, w = self.trk.rates(); _, wt = s.body_vel("client")
        self.err.append((round(s.t, 1), float(np.linalg.norm(o - cp)), math.degrees(np.linalg.norm(S.rotvec(Rc @ cR.T))),
                         math.degrees(np.linalg.norm(w - wt))))


CFG = {}


def one(seed):
    p = S.draw_client(np.random.default_rng(1000 + seed))
    s = S.Sim(p, seed)
    r = CamRef(s, seed, cfg=dict(CFG))
    t0 = time.time()
    ok, why = r.run(t_max=3000.0)
    tries = [e for e in s.events if e[0] == "grapple_try"]
    e = np.array([x[1:] for x in r.err]) if r.err else np.zeros((1, 3))
    return dict(seed=seed, ok=ok, why=why, phase=r.phase, w=round(p["omega_deg"], 1), t_sim=round(s.t),
                wall=round(time.time() - t0, 1), frames=r.cams.frames, log=[str(x) for x in r.log[:8]], reseeds=getattr(r.trk, 'reseeds', 0),
                grapple_try=[str(x) for x in tries[-2:]], t_grapple=[e[1] for e in s.events if e[0] == "grappled"], t_star=round(r.W["t_star"], 1) if hasattr(r, "W") else None, restarts=getattr(r.trk, "restarts", 0),
                nav_pos_med_cm=round(float(np.median(e[:, 0])) * 100, 1), nav_att_med=round(float(np.median(e[:, 1])), 2),
                nav_rate_med=round(float(np.median(e[:, 2])), 2),
                nav_pos_last_cm=round(float(e[-1, 0]) * 100, 1), nav_att_last=round(float(e[-1, 1]), 2))


if __name__ == "__main__":
    n = int(sys.argv[1]); first = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    if len(sys.argv) > 3:
        CFG.update(json.loads(sys.argv[3]))
    with Pool(min(int(CFG.get("workers", 4)), n)) as pool:
        res = pool.map(one, range(first, first + n))
    for r in res: print(json.dumps(r))
    print(f"SUMMARY camref: {sum(r['ok'] for r in res)}/{len(res)} done; frames/episode {np.mean([r['frames'] for r in res]):.0f}; wall {np.mean([r['wall'] for r in res]):.0f}s")

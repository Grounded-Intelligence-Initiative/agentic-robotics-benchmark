"""Privileged reference for the feasibility prototype: reads the sim's true state and hidden parameters.

A generator of commands (one per 0.1 s control step). Phases: plan the grapple window from the true tumble,
fly to the station, track and grapple the ring, detumble (damped arm + thrusters), berth, peel the flap, driver:
outer cap, inner cap (rocking when the breakaway is above the stem's yield), nozzle: fill, driver: re-cap both.
"""
import math

import mujoco
import numpy as np

import sat_sim as S

STATION = np.array([2.4, 0.0, 0.1])
RADIAL_K = 0.00005
Q_REST = np.array([0.0, 0.2, 0.0, 2.0, 0.0, 0.9, 0.0])        # client origin in the servicer frame at the window


def unit(v):
    return v / np.linalg.norm(v)


def rot_axis(axis, ang):
    axis = unit(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


class Ref:
    def __init__(self, sim, naive=False, cfg=None):
        self.s = sim
        self.naive = naive
        self.ablate = set((cfg or {}).get("ablate", ()))
        self.cfg = cfg or {}
        self.log = []
        self.phase = "plan"
        self.q_ref = None

    def ab(self, step):
        return self.naive or step in self.ablate

    # ------------------------------------------------------------------ prediction
    def predict_attitude(self, horizon, dt=0.1):
        s = self.s
        b = s.bid["client"]
        Rc = s.d.xmat[b].reshape(3, 3).copy()
        Ri = S.mat_from_quat(s.m.body_iquat[b])
        I = Ri @ np.diag(s.m.body_inertia[b]) @ Ri.T
        Iinv = np.linalg.inv(I)
        w = s.d.qvel[s.cv + 3:s.cv + 6].copy()          # body frame
        out = []
        n = int(horizon / dt)
        for k in range(n):
            out.append(Rc.copy())
            def f(wb):
                return Iinv @ (-np.cross(wb, I @ wb))
            k1 = f(w); k2 = f(w + 0.5 * dt * k1); k3 = f(w + 0.5 * dt * k2); k4 = f(w + dt * k3)
            w_mid = w + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            wa = 0.5 * (w + w_mid)
            Rc = Rc @ rot_axis(wa, np.linalg.norm(wa) * dt) if np.linalg.norm(wa) > 1e-12 else Rc
            w = w_mid
        return out

    def client_com(self):
        s = self.s
        b = s.bid["client"]
        com = s.d.xipos[b].copy()
        v = np.zeros(6)
        mujoco.mj_objectVelocity(s.m, s.d, mujoco.mjtObj.mjOBJ_BODY, b, v, 0)
        w, lin = v[:3], v[3:]
        vcom = lin + np.cross(w, com - s.d.xpos[b])
        return com, vcom, w

    # ------------------------------------------------------------------ low level
    def thrust_hold(self, p_tgt, R_tgt, v_ff=np.zeros(3), vmax=0.15):
        s = self.s
        sp, sR = s.pose("serv")
        vs, ws = s.body_vel("serv")
        m_s, I_s = 650.0, 300.0
        e = p_tgt - sp
        v_des = v_ff + np.clip(0.08 * e, -vmax, vmax) if np.linalg.norm(e) > 0.02 else v_ff
        f = m_s * 0.5 * (v_des - vs)
        er = S.rotvec(R_tgt @ sR.T)
        tq = I_s * (0.09 * er - 0.6 * ws)
        return f, tq

    def thrust_damp(self, k=1.0):
        s = self.s
        vs, ws = s.body_vel("serv")
        return np.zeros(3), -300.0 * k * ws

    def arm_cmd(self, p_t, R_t, v_ff=np.zeros(3), w_ff=np.zeros(3), free_roll=False, kp=1.0, qd_max=0.6,
                gains="track", vmax=0.08, wmax=0.12):
        s = self.s
        tp, tR = s.tcp_pose()
        e = p_t - tp
        if free_roll:
            er = np.cross(tR[:, 2], R_t[:, 2])
        else:
            er = S.rotvec(R_t @ tR.T)
        jp = np.zeros((3, s.m.nv)); jr = np.zeros((3, s.m.nv))
        mujoco.mj_jacSite(s.m, s.d, jp, jr, s.tcp)
        cols = s.arm_v[:6] if free_roll else s.arm_v
        J = np.vstack([jp[:, cols], jr[:, cols]])
        ve = kp * e
        if np.linalg.norm(ve) > vmax:
            ve = ve / np.linalg.norm(ve) * vmax
        we = kp * er
        if np.linalg.norm(we) > wmax:
            we = we / np.linalg.norm(we) * wmax
        x = np.concatenate([v_ff + ve, w_ff + we])
        lam = 0.003
        Jp = J.T @ np.linalg.inv(J @ J.T + lam * np.eye(6))
        qd = Jp @ x
        q_now = s.d.qpos[s.arm_q][:len(cols)]
        qd += (np.eye(len(cols)) - Jp @ J) @ (0.05 * (Q_REST[:len(cols)] - q_now))
        qd = np.clip(qd, -qd_max, qd_max)
        q = s.d.qpos[s.arm_q].copy()
        if self.q_ref is None or np.abs(self.q_ref - q).max() > 0.08:
            self.q_ref = q.copy()
        qdd = np.zeros(7)
        if free_roll:
            self.q_ref[:6] += qd * S.DTC; qdd[:6] = qd; self.q_ref[6] = q[6]
        else:
            self.q_ref += qd * S.DTC; qdd = qd
        qdes = self.q_ref.copy()
        self.diag = (round(float(np.linalg.norm(e)), 3), round(math.degrees(np.linalg.norm(er)), 1), np.round(qd, 2))
        return {"q_des": qdes, "qd_des": qdd, "gains": gains}, np.linalg.norm(e), np.linalg.norm(er)

    def hold_arm(self, gains="track"):
        s = self.s
        self.q_ref = None
        return {"q_des": s.d.qpos[s.arm_q].copy(), "qd_des": np.zeros(7), "gains": gains}

    # ------------------------------------------------------------------ the episode
    def run(self, t_max=1500.0):
        gen = self.plan()
        s = self.s
        while s.t < t_max and not s.fail:
            try:
                cmd = next(gen)
            except StopIteration:
                break
            s.step(cmd)
        return s.outcome()

    def plan(self):
        s = self.s
        # ---- window: pick t* so the aft face points at the servicer's approach direction soon enough
        preds = self.predict_attitude(500.0, dt=0.5)
        sp0, _ = s.pose("serv")
        com0, vcom0, _ = self.client_com()
        dir0 = unit(sp0 - com0)
        t_star = None
        for k, Rc in enumerate(preds):
            t = k * 0.5
            n = -Rc[:, 0]
            ang = math.acos(np.clip(n @ dir0, -1, 1))
            if t >= 110.0 + ang * 5.0 / 0.12:
                t_star, R_star = t, Rc
                break
        if t_star is None:
            self.log.append("no window")
            return
        if self.naive:
            t_star_track = None
        R_s = R_star.copy()                                         # servicer attitude at the window
        com_l = s.m.body_ipos[s.bid["client"]]
        off_origin = -R_star @ com_l                                # client origin - com at t*
        self.log.append(("t_star", t_star))

        def station(t):
            com, vcom, _ = self.client_com()
            return com + off_origin - R_s @ STATION, vcom

        # ---- fly-around then approach
        self.phase = "approach"
        t_go = t_star
        if self.ab("window"):
            t_star = min(t_star, s.t + 75.0)       # go as soon as on station, whatever the tumble phase
        while s.t < t_star - 50.0:
            com, vcom, _ = self.client_com()
            sp, _ = s.pose("serv")
            cur = unit(sp - com)
            want = unit(-R_s @ STATION + off_origin) if False else unit(sp - com)
            st, _ = station(s.t)
            dst = unit(st - com)
            ang = math.acos(np.clip(cur @ dst, -1, 1))
            if ang > math.radians(12):
                axis = unit(np.cross(cur, dst)) if np.linalg.norm(np.cross(cur, dst)) > 1e-6 else unit(np.cross(cur, [0, 0, 1]))
                tgt = com + 5.0 * (rot_axis(axis, math.radians(20)) @ cur)
                f, tq = self.thrust_hold(tgt, R_s, vcom)
            else:
                f, tq = self.thrust_hold(st, R_s, vcom)
            yield dict(thrust_f=f, thrust_t=tq, **self.hold_arm())
        # ---- track and grapple
        self.phase = "grapple"
        lip_l = np.array([S.RING_X, 0.0, S.RING_R])
        u_l = np.array([0.0, 0.0, 1.0])
        sign = None
        closed = False
        while not s.d.eq_active[s.eid["grip"]]:
            if s.t > t_star + 25.0:
                self.log.append("window missed")
                return
            st, vcom = station(s.t)
            f, tq = self.thrust_hold(st, R_s, vcom)
            cp, cR = s.pose("client")
            g = cp + cR @ lip_l
            u = cR @ u_l
            ax = cR[:, 0]
            if sign is None:
                _, tR = s.tcp_pose()
                sign = 1.0 if tR[:, 1] @ ax > 0 else -1.0
            z = -u; y = sign * ax; x = np.cross(y, z)
            R_t = np.column_stack([x, y, z])
            vg, wc = s.body_vel("client", lip_l)
            if self.ab("grapple"):
                vg, wc = np.zeros(3), np.zeros(3)
            lead = float(np.clip((t_star - 4.0 - s.t) / 15.0, 0, 1))
            p_t = g + (0.03 + 0.25 * lead) * u
            if s.t > t_star - 4.0:
                p_t = g
            cmd, ep, er = self.arm_cmd(p_t, R_t, vg, wc, kp=3.0, qd_max=0.5)
            if s.t >= t_star - 4.0 and ep < 0.012 and er < math.radians(5) and not closed:
                if self.naive or True:
                    cmd["grip"] = "close"
                    closed = True
            elif closed and not s.d.eq_active[s.eid["grip"]]:
                cmd["grip"] = "open"; closed = False
            yield dict(thrust_f=f, thrust_t=tq, **cmd)
        # ---- detumble: joints as dampers, thrusters null the servicer's rate
        self.phase = "detumble"
        t0 = s.t
        q_rigid = s.d.qpos[s.arm_q].copy()
        while True:
            vs, ws = s.body_vel("serv")
            vc, wc = s.body_vel("client")
            if s.t - t0 > 15 and np.linalg.norm(ws) < math.radians(0.05) and np.linalg.norm(wc) < math.radians(0.05) \
                    and np.linalg.norm(vc - vs) < 0.003:
                break
            if s.t - t0 > 240:
                self.log.append("detumble timeout")
                return
            tq = np.clip(-3000.0 * 0.2 * ws, -S.THR_T, S.THR_T)
            f = -1400.0 * 0.2 * vs
            if self.ab("capture"):
                cmd = {"q_des": q_rigid, "qd_des": np.zeros(7), "gains": "stiff"}
            elif s.t - t0 < self.cfg.get("soft_s", 8.0):
                cmd = self.hold_arm("soft")
                q_rigid = None
            else:
                if q_rigid is None:
                    q_rigid = s.d.qpos[s.arm_q].copy()
                cmd = {"q_des": q_rigid, "qd_des": np.zeros(7), "gains": "track"}
            yield dict(thrust_f=f, thrust_t=tq, **cmd)
        self.log.append(("detumbled", round(s.t - t0, 1)))
        # ---- berth: drive the client's pose (through the held ring) to the berth pose
        self.phase = "berth"
        hp, hR = s.tcp_pose(); cp, cR = s.pose("client")
        T_c_tcp_p = cR.T @ (hp - cp); T_c_tcp_R = cR.T @ hR
        t0 = s.t
        while not s.berthed:
            sp, sR = s.pose("serv")
            cp, cR = s.pose("client")
            R_ct = sR                                                   # client axes = servicer axes
            p_ct = sp + sR @ (S.BERTH + np.array([-S.RING_X, 0, 0]))
            # move the client target smoothly: limit step from the current client pose
            dp = p_ct - cp
            if np.linalg.norm(dp) > 0.25:
                p_ct = cp + dp / np.linalg.norm(dp) * 0.25
            er = S.rotvec(R_ct @ cR.T)
            if np.linalg.norm(er) > 0.1:
                R_ct = rot_axis(er, 0.1) @ cR
            p_t = p_ct + R_ct @ T_c_tcp_p
            R_t = R_ct @ T_c_tcp_R
            cmd, ep, err = self.arm_cmd(p_t, R_t, kp=0.15, qd_max=0.1, gains="track")
            f, tq = self.thrust_damp(1.0)
            vs, ws = s.body_vel("serv")
            f = -650.0 * 0.2 * vs
            ring_c = cp + cR @ np.array([S.RING_X, 0, 0])
            if np.linalg.norm(ring_c - (sp + sR @ S.BERTH)) < 0.015:
                cmd["berth"] = True
            if s.t - t0 > 200:
                self.log.append("berth timeout")
                return
            yield dict(thrust_f=f, thrust_t=tq, **cmd)
        self.log.append(("berthed", round(s.t, 1)))
        # ---- release the ring, back off
        yield dict(grip="open", **self.hold_arm())
        yield from self.move_rel_client(lambda cR, cp, hp: hp + 0.25 * cR[:, 2], keep_R=True, tol=0.02)
        # ---- flap
        self.phase = "flap"
        yield from self.go_site("tab", above=0.10, tol=0.008)
        yield dict(grip="close", **self.hold_arm())
        if not s.d.eq_active[s.eid["tab"]]:
            self.log.append("tab miss"); return
        yield from self.peel()
        if s.fail:
            return
        yield dict(grip="open", **self.hold_arm())
        yield from self.move_rel_client(lambda cR, cp, hp: hp + 0.12 * cR[:, 2], keep_R=True, tol=0.02)
        # ---- driver: outer then inner cap
        yield from self.tool_change("driver")
        for c in ("co", "ci"):
            self.phase = f"remove_{c}"
            ok = yield from self.engage(c)
            if not ok:
                self.log.append(f"{c} engage fail"); return
            yield from self.loosen(c)
            if s.fail or s.cap[c]["state"] != "free":
                self.log.append(f"{c} loosen fail"); return
            yield dict(release=c, **self.hold_arm())
            yield from self.move_rel_client(lambda cR, cp, hp: hp + 0.10 * cR[:, 2], keep_R=True, tol=0.02)
        # ---- nozzle: fill
        yield from self.tool_change("nozzle")
        self.phase = "fill"
        ok = yield from self.engage("port")
        if not ok:
            self.log.append("port engage fail"); return
        yield from self.fill()
        yield dict(release="port", **self.hold_arm())
        yield from self.move_rel_client(lambda cR, cp, hp: hp + 0.10 * cR[:, 2], keep_R=True, tol=0.02)
        # ---- driver: re-cap inner then outer
        yield from self.tool_change("driver")
        for c in ("ci", "co"):
            self.phase = f"recap_{c}"
            ok = yield from self.engage(c)
            if not ok:
                self.log.append(f"{c} re-engage fail"); return
            yield from self.tighten(c)
            if s.fail:
                return
            yield dict(release=c, **self.hold_arm())
            yield from self.move_rel_client(lambda cR, cp, hp: hp + 0.10 * cR[:, 2], keep_R=True, tol=0.02)
        self.phase = "done"

    # ------------------------------------------------------------------ servicing helpers (berthed stack)
    def move_to(self, p_fn, R_fn, tol=0.005, rtol=math.radians(2), timeout=60.0, qd_max=0.4, kp=1.0, settle=0.5,
                free_roll=False):
        s = self.s
        t0 = s.t
        good = 0.0
        while s.t - t0 < timeout:
            cmd, ep, er = self.arm_cmd(p_fn(), R_fn(), kp=kp, qd_max=qd_max, free_roll=free_roll)
            if ep < tol and er < rtol:
                good += S.DTC
                if good >= settle:
                    return True
            else:
                good = 0.0
            f, tq = self.thrust_damp(1.0)
            yield dict(thrust_f=f, thrust_t=tq, **cmd)
        return False

    def move_rel_client(self, fn, keep_R=True, tol=0.01, free_roll=False):
        s = self.s
        cp, cR = s.pose("client")
        hp, hR = s.tcp_pose()
        tgt_l = cR.T @ (fn(cR, cp, hp) - cp)
        R_l = cR.T @ hR
        yield from self.move_to(lambda: s.pose("client")[0] + s.pose("client")[1] @ tgt_l,
                                lambda: s.pose("client")[1] @ R_l, tol=tol, rtol=math.radians(5), timeout=30,
                                free_roll=free_roll)

    def down_R(self):
        cp, cR = self.s.pose("client")
        z = -cR[:, 2]; x = cR[:, 0]; y = np.cross(z, x)
        return np.column_stack([x, y, z])

    def go_site(self, site, above=0.1, tol=0.004):
        s = self.s
        sid = s.site[site]
        cR = lambda: s.pose("client")[1]
        ok = yield from self.move_to(lambda: s.d.site_xpos[sid] + above * cR()[:, 2], self.down_R, tol=0.01, timeout=40)
        ok = yield from self.move_to(lambda: s.d.site_xpos[sid].copy(), self.down_R, tol=tol, rtol=math.radians(1.5),
                                     timeout=30, qd_max=0.1, kp=1.5)
        return ok

    def tool_change(self, tool):
        s = self.s
        self.phase = f"tool_{tool}"
        cp, cR = s.pose("client")
        yield from self.move_rel_client(lambda cR, cp, hp: hp + 0.25 * cR[:, 2], tol=0.03, free_roll=True)
        sR = lambda: s.pose("serv")[1]
        SAFE = np.array([0.6, 0.5, 1.3])
        yield from self.move_to(lambda: s.pose("serv")[0] + sR() @ SAFE, self.down_R, tol=0.05, rtol=math.radians(30),
                                timeout=40, qd_max=0.5, free_roll=True, settle=0.1)
        ok = yield from self.move_to(lambda: s.pose("serv")[0] + sR() @ S.CADDY, self.down_R, tol=0.01,
                                     rtol=math.radians(20), timeout=60, qd_max=0.5, free_roll=True)
        yield dict(tool_change=tool, **self.hold_arm())
        yield dict(**self.hold_arm())
        yield from self.move_to(lambda: s.pose("serv")[0] + sR() @ SAFE, self.down_R, tol=0.05, rtol=math.radians(30),
                                timeout=40, qd_max=0.5, free_roll=True, settle=0.1)
        if s.tool != tool:
            self.log.append(f"tool change {tool} failed")

    def engage(self, which):
        s = self.s
        if which == "port":
            sid = s.site["ci_s"]
            pt = lambda: s.pose("client")[0] + s.pose("client")[1] @ S.VALVE
        else:
            sid = s.site[which + "_s"]
            pt = lambda: s.d.site_xpos[sid].copy()
        cR = lambda: s.pose("client")[1]
        yield from self.move_to(lambda: pt() + 0.08 * cR()[:, 2], self.down_R, tol=0.005, timeout=40, free_roll=True)
        for _ in range(3):
            yield from self.move_to(pt, self.down_R, tol=0.0015, rtol=math.radians(1.0), timeout=30, qd_max=0.05, kp=2.0,
                                    settle=1.0, free_roll=True)
            yield dict(engage=which, **self.hold_arm())
            e = s.eid[which]
            if s.d.eq_active[e]:
                return True
        return False

    def loosen(self, c):
        """privileged: knows tau_b, the yield and the micro-slip onset."""
        s = self.s
        cp = s.p[c]
        st = s.cap[c]
        j7 = s.arm_v[6]
        hold = self.hold_arm()
        hold_q = hold["q_des"]
        def tyield():
            return cp["tau_y"] * (1.0 - 0.5 * min(1.0, st["dmg"] / cp["d_max"]))
        tau = 0.0
        t0 = s.t
        # rock while the breakaway is above a safe fraction of the yield
        if self.ab("cap"):
            limit = self.cfg.get("naive_torque", 12.0)
            while st["stick"] and s.t - t0 < 60:
                tau = min(limit, tau + 1.0 * S.DTC)
                yield self.j7_cmd(hold_q, -tau)
                if s.fail: return
        else:
            cycles = 0
            while st["tau_b"] > 0.85 * tyield() and cycles < 40:
                hi = min(0.8 * tyield(), 0.95 * st["tau_b"])
                yield from self.ramp(hold_q, 0.0, -hi, 3.0)
                yield from self.ramp(hold_q, -hi, 0.38 * st["tau_b"], 3.0)
                yield from self.ramp(hold_q, 0.38 * st["tau_b"], 0.0, 3.0)
                cycles += 1
                if s.fail: return
            self.log.append((f"{c}_rock_cycles", cycles))
            target = min(1.1 * st["tau_b"], 0.9 * tyield())
            while st["stick"] and s.t - t0 < 200:
                tau = min(target, tau + 2.0 * S.DTC)
                yield self.j7_cmd(hold_q, -tau)
                if s.fail: return
        # running: velocity loop on j7 with a torque cap
        while st["state"] == "seated" and s.t - t0 < 300:
            w = -s.d.qvel[j7]
            c0 = cp["tau_run"] + (0.55 * st["tau_b"] if s.d.qpos[s.jq[c + "_t"]] < 0.3 else 0.0)
            cap_t = 0.8 * tyield() if not self.ab("cap") else self.cfg.get("naive_torque", 12.0)
            tl = float(np.clip(c0 + 3.0 * (2.0 - w), 0, cap_t))
            yield self.j7_cmd(hold_q, -tl)
            if s.fail: return
        for _ in range(5):
            yield self.j7_cmd(hold_q, 0.0)

    def ramp(self, hold_q, a, b, T):
        n = max(1, int(T / S.DTC))
        for k in range(n):
            yield self.j7_cmd(hold_q, a + (b - a) * (k + 1) / n)

    def j7_cmd(self, hold_q, tau):
        s = self.s
        # hold j1..j6 at the engaged pose; free the roll joint to torque
        return {"q_des": hold_q, "qd_des": np.zeros(7), "gains": "track", "j7_torque": tau}

    def fill(self):
        """soft arm, axial preload by joint torque feed-forward J^T F."""
        s = self.s
        t0 = s.t
        while s.fill_done < S.TRANSFER_S + 1.0 and s.t - t0 < 120 and not s.fail:
            cR = s.pose("client")[1]
            F = -50.0 * cR[:, 2]
            jp = np.zeros((3, s.m.nv)); jr = np.zeros((3, s.m.nv))
            mujoco.mj_jacSite(s.m, s.d, jp, jr, s.tcp)
            cmd = self.hold_arm("soft")
            cmd["tau_ff"] = jp[:, s.arm_v].T @ F
            yield cmd
        self.log.append(("fill_s", round(s.t - t0, 1)))

    def tighten(self, c):
        s = self.s
        cp = s.p[c]
        st = s.cap[c]
        j7 = s.arm_v[6]
        hold_q = s.d.qpos[s.arm_q].copy()
        qt = s.jq[c + "_t"]
        tyield = cp["tau_y"] * (1.0 - 0.5 * min(1.0, st["dmg"] / cp["d_max"]))
        t0 = s.t
        while s.d.qpos[qt] > 0.02 and s.t - t0 < 120:
            w = s.d.qvel[j7]
            tl = float(np.clip(cp["tau_run"] + 3.0 * (2.0 - w), 0, 0.6 * tyield))
            yield self.j7_cmd(hold_q, tl)
        if self.ab("cap"):
            goal = self.cfg.get("naive_seat", S.T_SPEC[c] * 1.2)
        else:
            seat = 1.15 * S.T_SPEC[c]
            goal = min(seat, 0.5 * (S.T_SPEC[c] + tyield)) + cp["tau_run"]
        yield from self.ramp(hold_q, cp["tau_run"], goal, 3.0)
        for _ in range(10):
            yield self.j7_cmd(hold_q, goal)
        self.log.append((f"{c}_seat", round(s._seat_torque(c), 2)))

    def peel(self):
        """force-controlled peel: soft arm, joint torque feed-forward J^T F along the flap's opening normal."""
        s = self.s
        p = s.p
        F_tear = p["tear_ratio"] * p["peel_M"] / S.FLAP_L
        if self.ab("peel"):
            F_star = self.cfg.get("naive_peel_F", 60.0)
        else:
            F_star = min(0.8 * F_tear, 1.6 * p["peel_M"] / S.FLAP_L)
        t0 = s.t
        while s.d.qpos[s.jq["flap"]] < 2.4 and not s.fail and s.t - t0 < 240:
            th = s.d.qpos[s.jq["flap"]]
            cp, cR = s.pose("client")
            Rf = cR @ rot_axis(np.array([0, -1.0, 0]), th)
            n = Rf[:, 2]                                  # opening direction at the tab
            F = (F_star if not s.flap["open"] else 15.0) * n
            jp = np.zeros((3, s.m.nv)); jr = np.zeros((3, s.m.nv))
            mujoco.mj_jacSite(s.m, s.d, jp, jr, s.tcp)
            tau = jp[:, s.arm_v].T @ F
            cmd = self.hold_arm("soft")
            cmd["tau_ff"] = tau
            yield cmd
        self.log.append(("peel_s", round(s.t - t0, 1), round(F_star, 1), round(F_tear, 1)))
        for _ in range(10):
            yield self.hold_arm()

"""The privileged reference controller (token truth): plans every move from `truth` and drives the vehicle and both
arms with the same low-level actions an agent sends. Per find: the vehicle seats its clamp on the rail nearest the find
(the find centred between the arms), the dredge arm digs concentric loops around the find's outline (mouth at least
7 cm from the find, 2.5 cm above the bed) until it is exposed, waits for the base suction to seep off, the grab arm
takes it across its body away from the flaw with 70 % of its grip limit, pulls in 2 mm steps until it comes free, lifts
it and puts it down in its slot in the skid basket. Then the next find; the vehicle unclamps and moves when the next
find is nearer another rail."""

import math

import numpy as np

H = 1.0
RAIL_Z = 0.35
CLAMP_PT = np.array([0.85, 0.0, -0.43])
BASKET_FLOOR = -0.30
SLOTS = {"jar": [(0.70, -0.935, 0.0)], "other": [(0.555, -0.695, 0.0), (0.855, -0.695, 0.0)]}
MAX_DPOS = 0.02
THR_MAX = np.array([700.0, 550.0, 550.0, 120.0, 120.0, 260.0])
VEH_DL = np.array([220.0, 320.0, 320.0])
VEH_DQ = np.array([520.0, 760.0, 820.0])


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def rot_log(R):
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    if th > math.pi - 1e-6:
        # axis from the diagonal
        k = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))
        k = k / max(np.linalg.norm(k), 1e-12)
        return th * k
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return th * v


def yaw_of(R):
    return math.atan2(R[1][0], R[0][0])


def find_extent(kind, r, hl, R, pos):
    a = np.asarray(R)[:, 2]
    if kind in ("bowl", "sherd"):
        dz = abs(a[2]) * hl + math.sqrt(max(0.0, 1 - a[2] ** 2)) * r
    else:
        dz = abs(a[2]) * hl + r
    return pos[2] - dz, pos[2] + dz


ARM_OFFS = [(0.0, 0.0, 0.0), (0.10, 0.0, 0.0), (0.60, 0.0, 0.0), (0.55, 0.0, 0.0), (0.10, 0.0, 0.0),
            (0.08, 0.0, 0.0)]
ARM_AXES = [(0, 0, 1), (0, 1, 0), (0, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0)]
ARM_LIMITS = [(-2.0, 2.0), (-2.2, 1.9), (-0.3, 2.9), (-2.6, 2.6), (-1.8, 1.8), (-3.1, 3.1)]
MOUNTS = {"d": np.array([0.72, 0.30, -0.05]), "g": np.array([0.72, -0.30, -0.05])}
TOOL_OFF = {"d": 0.20, "g": 0.20}


def axis_rot(ax, q):
    c, s = math.cos(q), math.sin(q)
    if ax == (0, 0, 1):
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    if ax == (0, 1, 0):
        return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def fk(s, q):
    """Tool pose in the vehicle frame, and the joint origins and axes (for the Jacobian)."""
    R = np.eye(3)
    p = MOUNTS[s].copy()
    org, axs = [], []
    for i in range(6):
        if i > 0:
            p = p + R @ np.array(ARM_OFFS[i])
        org.append(p.copy())
        axs.append(R @ np.array(ARM_AXES[i], float))
        R = R @ axis_rot(ARM_AXES[i], q[i])
    tp = p + R @ np.array([TOOL_OFF[s], 0, 0])
    return tp, R, org, axs


def ik(s, p_t, R_t, q0, iters=150, wrot=0.4):
    lo = np.array([l for l, _ in ARM_LIMITS]) + 0.01
    hi = np.array([h for _, h in ARM_LIMITS]) - 0.01
    q = np.clip(np.array(q0, float), lo, hi)
    for _ in range(iters):
        tp, R, org, axs = fk(s, q)
        ep = np.asarray(p_t) - tp
        er = rot_log(np.asarray(R_t) @ R.T) if R_t is not None else np.zeros(3)
        if np.linalg.norm(ep) < 0.002 and np.linalg.norm(er) < 0.01:
            return q, True
        J = np.zeros((6, 6))
        for i in range(6):
            J[:3, i] = np.cross(axs[i], tp - org[i])
            J[3:, i] = axs[i]
        W = np.diag([1, 1, 1, wrot, wrot, wrot]) if R_t is not None else np.diag([1, 1, 1, 0, 0, 0])
        e = W @ np.concatenate([ep, er])
        Jw = W @ J
        dq = Jw.T @ np.linalg.solve(Jw @ Jw.T + 0.02 ** 2 * np.eye(6), e)
        n = np.max(np.abs(dq))
        if n > 0.3:
            dq *= 0.3 / n
        q = np.clip(q + dq, lo, hi)
    tp, R, _o, _a = fk(s, q)
    ok = np.linalg.norm(np.asarray(p_t) - tp) < 0.006 and (R_t is None or np.linalg.norm(rot_log(np.asarray(R_t) @ R.T)) < 0.03)
    return q, ok


class Oracle(object):
    def __init__(self):
        self.gen = None
        self.T = None
        self.log = []

    # ---------------- basic actions
    def base(self):
        return {"thr": [0.0] * 6, "d": {"cart": [0.0] * 6}, "g": {"cart": [0.0] * 6}, "pump": 0.0,
                "grip": self.grip, "clamp": self.clamp, "lamp": 0.6, "cams": 0}

    def veh(self):
        T = self.T
        return np.array(T["veh_pos"]), np.array(T["veh_R"]), np.array(T["veh_vel"]), np.array(T["veh_w"])

    def vehicle_thrust(self, p_ref, yaw_ref, v_ref=np.zeros(3)):
        p, R, v, w = self.veh()
        u = np.array(self.T["current"])
        ub = R.T @ u
        comp = VEH_DL * ub + VEH_DQ * np.abs(ub) * ub          # what the current pushes (body), to cancel
        e = p_ref - p
        F = 650.0 * e + 1500.0 * (v_ref - v) + np.array([0, 0, -15.0])
        Fb = R.T @ F - comp
        yaw = yaw_of(R)
        r = math.atan2(R[2][1], R[2][2])
        pt = -math.asin(max(-1, min(1, R[2][0])))
        wb = R.T @ w
        M = np.array([-300.0 * r - 200.0 * wb[0], -300.0 * pt - 200.0 * wb[1],
                      450.0 * wrap(yaw_ref - yaw) - 500.0 * wb[2]])
        out = np.clip(np.concatenate([Fb, M]), -THR_MAX, THR_MAX)
        return out.tolist()

    def arm_step(self, s, tgt_p, tgt_R=None, speed=MAX_DPOS):
        """Cartesian step (vehicle frame) toward a tool target (vehicle frame)."""
        tl = self.T["tools"][s]
        p = np.array(tl["rel_pos"])
        R = np.array(tl["rel_R"])
        dp = np.asarray(tgt_p) - p
        n = float(np.linalg.norm(dp))
        if n > speed:
            dp *= speed / n
        dr = np.zeros(3)
        if tgt_R is not None:
            dr = rot_log(np.asarray(tgt_R) @ R.T)
            m = float(np.linalg.norm(dr))
            if m > 0.08:
                dr *= 0.08 / m
        return list(dp) + list(dr), n, float(np.linalg.norm(rot_log(np.asarray(tgt_R) @ R.T))) if tgt_R is not None else 0.0

    def to_rel(self, pw):
        p, R, _v, _w = self.veh()
        return R.T @ (np.asarray(pw) - p)

    def R_rel(self, Rw):
        _p, R, _v, _w = self.veh()
        return R.T @ np.asarray(Rw)

    def find(self, fid):
        for f in self.T["finds"]:
            if f["id"] == fid:
                return f
        return None

    # ---------------- the plan
    def act(self, obs):
        self.T = obs["truth"]
        if self.gen is None:
            self.grip, self.clamp = -1.0, 0
            self.gen = self.plan()
        try:
            a = next(self.gen)
        except StopIteration:
            a = self.base()
            a["done"] = True
        return a

    def hold_vehicle(self, a):
        if not self.T["clamped"]:
            a["thr"] = self.vehicle_thrust(self.hold_p, self.hold_yaw)
        return a

    def plan(self):
        T = self.T
        fp = np.array(T["frame_pos"])
        fy = T["frame_yaw"]
        Rf = rotz(fy)
        self.Rf, self.fp = Rf, fp
        p0, R0, _v, _w = self.veh()
        self.hold_p, self.hold_yaw = p0.copy(), yaw_of(R0)
        slots = {"jar": list(SLOTS["jar"]), "other": list(SLOTS["other"])}
        todo = [f["id"] for f in T["finds"]]
        cur_clamp = None
        while todo:
            # choose the next find: nearest to the current clamp position (or the vehicle)
            best = None
            for fid in todo:
                f = self.find(fid)
                c = self.clamp_for(f)
                cost = 0.0 if cur_clamp is not None and c[:2] == cur_clamp[:2] and abs(c[2] - cur_clamp[2]) < 0.2 \
                    else np.linalg.norm(self.clamp_world(c)[0] - self.veh()[0])
                if best is None or cost < best[0]:
                    best = (cost, fid, c)
            _cost, fid, c = best
            if cur_clamp is None or not (c[:2] == cur_clamp[:2] and abs(c[2] - cur_clamp[2]) < 0.2):
                if self.T["clamped"]:
                    yield from self.unclamp()
                yield from self.fly_and_clamp(c)
                cur_clamp = c
            f = self.find(fid)
            slot_kind = "jar" if f["kind"] == "jar" else "other"
            slot = slots[slot_kind].pop(0) if slots[slot_kind] else slots["other" if slot_kind == "jar" else "jar"].pop(0)
            yield from self.recover(fid, slot)
            todo.remove(fid)
        yield from self.stow(40)

    # ---------------- vehicle
    def clamp_for(self, f):
        """(rail axis, rail side, along-rail s): the rail nearest the find, the find centred between the arms."""
        pf = self.Rf.T @ (np.array(f["pos"]) - self.fp)
        cands = []
        for axis, side in ((0, -1), (0, 1), (1, -1), (1, 1)):
            other = 1 - axis
            dist = H - side * pf[other]
            s = float(np.clip(pf[axis], -0.65, 0.65))
            cands.append((dist + 0.5 * abs(s - pf[axis]), axis, side, s))
        cands.sort()
        _d, axis, side, s = cands[0]
        return (axis, side, s)

    def clamp_world(self, c):
        """World position of the vehicle when its clamp point sits on the rail at c, and its yaw (facing inward)."""
        axis, side, s = c
        rp = np.zeros(3)
        rp[axis] = s
        rp[1 - axis] = side * H
        rp[2] = RAIL_Z
        inward = np.zeros(3)
        inward[1 - axis] = -side
        rw = self.fp + self.Rf @ rp
        iw = self.Rf @ inward
        yaw = math.atan2(iw[1], iw[0])
        R = rotz(yaw)
        pv = rw - R @ CLAMP_PT
        return pv, yaw

    def fly_and_clamp(self, c):
        pv, yaw = self.clamp_world(c)
        _p, R, _v, _w = self.veh()
        inward = R[:, 0]
        back = pv - rotz(yaw) @ np.array([0.9, 0, 0]) + np.array([0, 0, 0.55])
        above = pv + np.array([0, 0, 0.18])
        self.clamp = 0
        yield from self.stow(5)
        # rise first if low
        for leg, tol, vmax in ((back, 0.06, 0.25), (pv + np.array([0, 0, 0.30]), 0.03, 0.12), (above, 0.02, 0.06)):
            start = self.veh()[0].copy()
            dist = float(np.linalg.norm(leg - start))
            n = int(dist / (vmax * 0.1)) + 1
            for i in range(n + 1):
                ref = start + (leg - start) * min(1.0, i / n)
                self.hold_p, self.hold_yaw = ref, yaw
                a = self.stow_action()
                a["thr"] = self.vehicle_thrust(ref, yaw, (leg - start) / max(n * 0.1, 1e-6) if i < n else np.zeros(3))
                yield a
            for _ in range(300):
                p, Rr, v, _w = self.veh()
                if np.linalg.norm(p - leg) < tol and np.linalg.norm(v) < 0.03 and abs(wrap(yaw_of(Rr) - yaw)) < 0.03:
                    break
                a = self.stow_action()
                a["thr"] = self.vehicle_thrust(leg, yaw)
                yield a
        # final descent onto the rail
        for _ in range(400):
            p, Rr, v, _w = self.veh()
            dz = p[2] - pv[2]
            if dz < 0.012 and np.linalg.norm(v) < 0.04:
                break
            ref = np.array([pv[0], pv[1], max(pv[2] - 0.02, p[2] - 0.03)])
            a = self.stow_action()
            a["thr"] = self.vehicle_thrust(ref, yaw, np.array([0, 0, -0.03]))
            yield a
        self.clamp = 1
        for _ in range(5):
            a = self.stow_action()
            a["thr"] = self.vehicle_thrust(pv - np.array([0, 0, 0.02]), yaw)
            yield a
        self.hold_p, self.hold_yaw = self.veh()[0].copy(), yaw
        if not self.T["clamped"]:
            self.log.append("clamp failed")
            self.clamp = 0
            yield from self.fly_and_clamp(c)

    def unclamp(self):
        self.clamp = 0
        p, R, _v, _w = self.veh()
        yaw = yaw_of(R)
        tgt = p + np.array([0, 0, 0.5]) - R[:, 0] * 0.4
        start = p.copy()
        for i in range(60):
            ref = start + (tgt - start) * min(1.0, i / 50)
            a = self.stow_action()
            a["thr"] = self.vehicle_thrust(ref, yaw)
            yield a
        self.hold_p, self.hold_yaw = tgt, yaw

    # ---------------- arms
    STOW = {"d": np.array([1.15, 0.55, -0.20]), "g": np.array([1.15, -0.55, -0.20])}
    DOWN = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])   # tool x = -z (vehicle frame)

    def stow_action(self):
        a = self.base()
        for s in ("d", "g"):
            st, _n, _r = self.arm_step(s, self.STOW[s], self.DOWN)
            a[s] = {"cart": st}
        return a

    def stow(self, n):
        for _ in range(n):
            yield self.hold_vehicle(self.stow_action())

    def move_arm(self, s, tgt_p, tgt_R, tol=0.006, rtol=0.03, maxn=400, other=None, speed=MAX_DPOS, extra=None):
        best, stall = 1e9, 0
        for _ in range(maxn):
            cur = float(np.linalg.norm(np.asarray(tgt_p) - np.array(self.T["tools"][s]["rel_pos"])))
            if cur < best - 0.002:
                best, stall = cur, 0
            else:
                stall += 1
                if stall > 25:
                    self.log.append("arm %s stalled %.3f from its target" % (s, cur))
                    return
            a = self.base()
            st, n, rn = self.arm_step(s, tgt_p, tgt_R, speed)
            a[s] = {"cart": st}
            o = "g" if s == "d" else "d"
            if other is not None:
                a[o] = {"cart": self.arm_step(o, other[0], other[1])[0]}
            if extra:
                a.update(extra)
            yield self.hold_vehicle(a)
            if n < tol and rn < rtol:
                return

    def jmove(self, s, tgt_p, tgt_R, step=0.04):
        """Joint-space move to an IK solution (seeded from the current joints)."""
        q0 = np.array(self.T["tools"][s]["q"])
        q, ok = ik(s, tgt_p, tgt_R, q0)
        if not ok:
            rng = np.random.default_rng(len(self.log) + 17)
            seeds = [[q0[0], 0.0, 1.5, 0.0, 0.0, 0.0], [q0[0], -0.8, 2.2, 0.2, 0.0, 0.0], [q0[0], -1.5, 2.4, 1.0, 0.0, 0.0]]
            seeds += [[rng.uniform(l, h) for l, h in ARM_LIMITS] for _ in range(16)]
            best = None
            for seed in seeds:
                qq, okk = ik(s, tgt_p, tgt_R, seed)
                if okk:
                    d = float(np.max(np.abs(qq - q0)))
                    if best is None or d < best[0]:
                        best = (d, qq)
            if best is not None:
                q, ok = best[1], True
        if not ok:
            self.log.append("ik failed for %s at %s" % (s, np.round(tgt_p, 3)))
            yield from self.move_arm(s, tgt_p, tgt_R, tol=0.01, rtol=0.05)
            return
        n = int(math.ceil(float(np.max(np.abs(q - q0))) * math.pi / (2 * step))) + 1
        for k in range(1, n + 1):
            a = self.base()
            a[s] = {"joint": list(q0 + (q - q0) * (0.5 - 0.5 * math.cos(math.pi * k / n)))}
            yield self.hold_vehicle(a)
        for _ in range(8):
            a = self.base()
            a[s] = {"joint": list(q)}
            yield self.hold_vehicle(a)

    def goto_arm(self, s, tgt_p, tgt_R, tol=0.008, rtol=0.04, speed=MAX_DPOS, z_safe=-0.12):
        """Move a tool over the rail: up to z_safe, across, then down (vehicle frame), in joint space."""
        p = np.array(self.T["tools"][s]["rel_pos"])
        tgt_p = np.asarray(tgt_p, float)
        step = 0.04 * speed / MAX_DPOS
        if abs(p[0] - tgt_p[0]) + abs(p[1] - tgt_p[1]) > 0.10 and min(p[2], tgt_p[2]) < z_safe:
            zs = max(z_safe, p[2])
            Rn = np.array(self.T["tools"][s]["rel_R"])
            yield from self.jmove(s, np.array([p[0], p[1], zs]), Rn, step)
            yield from self.jmove(s, np.array([tgt_p[0], tgt_p[1], max(zs, tgt_p[2])]), tgt_R, step)
        yield from self.jmove(s, tgt_p, tgt_R, step)
        yield from self.move_arm(s, tgt_p, tgt_R, tol=tol, rtol=rtol, speed=min(speed, 0.01), maxn=60)

    # ---------------- one find
    def outline(self, f, off):
        """Closed horizontal path at `off` from the find's outline (world xy), 3 cm spacing."""
        pos = np.array(f["pos"])
        a = np.array(f["R"])[:, 2]
        ext = f["hl"] + (0.85 * f["r"] + 0.056 - f["r"] if f["kind"] == "jar" else 0.0)
        ext = max(ext, f["hl"])
        p1 = pos[:2] - a[:2] * f["hl"]
        p2 = pos[:2] + a[:2] * ext
        r = f["r"] + off
        d = p2 - p1
        L = float(np.linalg.norm(d))
        if L < 1e-6:
            u = np.array([1.0, 0.0])
        else:
            u = d / L
        nrm = np.array([-u[1], u[0]])
        pts = []
        per = 2 * L + 2 * math.pi * r
        n = max(16, int(per / 0.03))
        for i in range(n):
            s = per * i / n
            if s < L:
                q = p1 + u * s + nrm * r
            elif s < L + math.pi * r:
                ang = (s - L) / r
                q = p2 + r * (math.cos(ang) * nrm + math.sin(ang) * u)
            elif s < 2 * L + math.pi * r:
                q = p2 - u * (s - L - math.pi * r) - nrm * r
            else:
                ang = (s - 2 * L - math.pi * r) / r
                q = p1 + r * (-math.cos(ang) * nrm - math.sin(ang) * u)
            pts.append(q)
        return pts

    def recover(self, fid, slot):
        f = self.find(fid)
        if f["broken"]:
            return
        yield from self.excavate(fid)
        yield from self.wait_suction(fid)
        for _ in range(4):
            self.grasp_frame(self.find(fid))
            if self.grasp_ok:
                break
            self.log.append("contacts in the silt at %s: dig deeper" % fid)
            yield from self.excavate(fid, deeper=0.06)
        ok = yield from self.grab(fid)
        if not ok:
            return
        yield from self.basket(fid, slot)

    def excavate(self, fid, target=0.985, deeper=0.0):
        f = self.find(fid)
        DOWN = self.DOWN
        first = True
        extra = 0
        for loop in range(40):
            f = self.find(fid)
            if not f["held"]:
                break
            if f["exposure"] >= target and self.suction_ok(f) and (deeper == 0 or loop >= 2):
                extra += 1
                if extra > 2:
                    break
            off = (0.085 if deeper == 0 else 0.062) if loop % 3 != 2 else 0.14
            if extra == 1:
                off = 0.14
            pts = self.outline(f, off)
            # start at the path point nearest the mouth
            pm = np.array(self.T["tools"]["d"]["pos"])
            k0 = int(np.argmin([np.hypot(q[0] - pm[0], q[1] - pm[1]) for q in pts]))
            pts = pts[k0:] + pts[:k0]
            zlo = f["zlo"]
            for q in pts:
                f = self.find(fid)
                if f["exposure"] >= target and self.suction_ok(f) and extra == 0:
                    break
                silt = self.T["silt_mouth"]
                tw = np.array([q[0], q[1], max(silt + 0.025, zlo - 0.04 - deeper)])
                if first:
                    hov = tw + np.array([0, 0, 0.15])
                    yield from self.goto_arm("d", self.to_rel(hov), DOWN, tol=0.01)
                    first = False
                for _ in range(15 if deeper == 0 else 30):
                    silt = self.T["silt_mouth"]
                    tw[2] = max(silt + 0.025, zlo - 0.04 - deeper)
                    a = self.base()
                    st, n, _rn = self.arm_step("d", self.to_rel(tw), DOWN, speed=0.012 if deeper == 0 else 0.006)
                    st = self.guard_step(f, st, 0.058 if deeper else 0.07)
                    a["d"] = {"cart": st}
                    a["g"] = {"cart": self.arm_step("g", self.STOW["g"], DOWN)[0]}
                    a["pump"] = 1.0
                    yield self.hold_vehicle(a)
                    if n < 0.006:
                        break
                if n > 0.02:
                    self.lag = getattr(self, "lag", 0) + 1
                    if self.lag % 20 == 1:
                        self.log.append("dredge lag %.3f at %s (rel %s)" % (n, np.round(tw, 3), np.round(self.to_rel(tw), 3)))
        p = np.array(self.T["tools"]["d"]["rel_pos"])
        f = self.find(fid)
        top = self.to_rel(np.array([f["pos"][0], f["pos"][1], f["zhi"]]))[2]
        yield from self.move_arm("d", np.array([p[0], p[1], max(p[2] + 0.12, top + 0.22)]), DOWN, tol=0.01)
        pfw = np.array(self.find(fid)["pos"])
        _p, Rv, _v, _w = self.veh()
        side = Rv[:, 1]
        cand = pfw + side * 0.40
        cf = self.Rf.T @ (cand - self.fp)
        cf[:2] = np.clip(cf[:2], -0.70, 0.70)
        cand = self.fp + self.Rf @ cf
        park = self.to_rel(cand)
        park[0] = max(park[0], 1.12)
        park[2] = max(self.to_rel(pfw)[2] + 0.35, -0.25)
        yield from self.move_arm("d", park, DOWN, tol=0.02)

    def stadium(self, f):
        pos = np.array(f["pos"])
        a = np.array(f["R"])[:, 2]
        ext = f["hl"] + (0.85 * f["r"] + 0.056 - f["r"] if f["kind"] == "jar" else 0.0)
        ext = max(ext, f["hl"])
        return pos[:2] - a[:2] * f["hl"], pos[:2] + a[:2] * ext, f["r"]

    def hdist(self, f, q):
        p1, p2, r = self.stadium(f)
        d = p2 - p1
        L2 = float(d @ d)
        t = 0.0 if L2 < 1e-12 else min(1.0, max(0.0, float((q[:2] - p1) @ d) / L2))
        c = p1 + t * d
        v = q[:2] - c
        return float(np.linalg.norm(v)) - r, v / max(np.linalg.norm(v), 1e-9)

    def guard_step(self, f, st, dmin):
        """Keep the dredge mouth at least dmin (horizontally) from the find's outline: replace a step that would
        go closer by a step straight outward."""
        p = np.array(self.T["tools"]["d"]["pos"])
        _p, Rv, _v, _w = self.veh()
        nxt = p + Rv @ np.array(st[:3])
        dn, _u = self.hdist(f, nxt)
        if dn >= dmin:
            return st
        dc, u = self.hdist(f, p)
        out = np.array([u[0], u[1], 0.0]) * 0.006
        rel = Rv.T @ out
        return list(rel) + list(st[3:])

    def suction_ok(self, f):
        slip = 2 * f["friction"] * 0.7 * f["grip_limit"]
        load = f["suction"] + max(f["ws"], 0)
        return load < 0.5 * slip and load < 0.5 * f["lift"]

    def wait_suction(self, fid):
        for _ in range(1200):
            f = self.find(fid)
            if self.suction_ok(f):
                return
            if f["exposure"] < 0.95:
                yield from self.excavate(fid)
                continue
            a = self.stow_action()
            yield self.hold_vehicle(a)

    def patch_silt(self, f, pw):
        """Silt height at world point pw from the find's silt patch (bilinear)."""
        P = np.array(f["silt_patch"])
        n = P.shape[0]
        d = self.Rf.T @ (np.asarray(pw) - np.array(f["pos"]))
        gx, gy = d[0] / 0.04 + n // 2, d[1] / 0.04 + n // 2
        gx, gy = min(max(gx, 0.0), n - 1.001), min(max(gy, 0.0), n - 1.001)
        j0, i0 = int(gx), int(gy)
        a, b = gy - i0, gx - j0
        return float((1 - a) * ((1 - b) * P[i0, j0] + b * P[i0, j0 + 1]) + a * ((1 - b) * P[i0 + 1, j0] + b * P[i0 + 1, j0 + 1]))

    def grasp_clear(self, f, y):
        """The lower margin (m) of silt below the two contact points for closing direction y."""
        pw = np.array(f["pos"])
        m = 1.0
        for sg in (1, -1):
            c = pw + sg * y * f["r"]
            h = np.array([sg * y[0], sg * y[1], 0.0])
            if np.linalg.norm(h) > 1e-6:
                c = c + h / np.linalg.norm(h) * 0.03
            m = min(m, c[2] + 0.02 - (self.patch_silt(f, c) + self.fp[2]))
        return m

    def grasp_frame(self, f):
        """Tool target (world): position on the axis at the centre, closing direction away from the flaw and with
        both contact points clear of the silt."""
        R = np.array(f["R"])
        a, e1, e2 = R[:, 2], R[:, 0], R[:, 1]
        z = np.array([0, 0, 1.0])
        best = None
        for k in range(72):
            th = 2 * math.pi * k / 72
            dfl = min(abs(wrap(th - f["flaw_angle"])), abs(wrap(th + math.pi - f["flaw_angle"])))
            if dfl < math.radians(32):
                continue
            y = math.cos(th) * e1 + math.sin(th) * e2
            x = -z - (-z @ y) * y
            nx = np.linalg.norm(x)
            if nx < 1e-6:
                continue
            x /= nx
            score = -x[2]
            clear = self.grasp_clear(f, y)
            score = score + (0.0 if clear > 0.015 else -5.0 + clear)
            if best is None or score > best[0]:
                best = (score, x, y)
        _s, x, y = best
        self.grasp_ok = _s > -2.0
        zt = np.cross(x, y)
        Rt = np.stack([x, y, zt], axis=1)
        return np.array(f["pos"]), Rt

    def grab(self, fid):
        f = self.find(fid)
        pw, Rw = self.grasp_frame(f)
        Rr = self.R_rel(Rw)
        x = Rw[:, 0]
        self.grip = -1.0
        pre = pw - x * 0.18
        yield from self.goto_arm("g", self.to_rel(pre + np.array([0, 0, 0.12])), Rr, tol=0.01, rtol=0.05)
        yield from self.move_arm("g", self.to_rel(pre), Rr, tol=0.006, rtol=0.03, other=(self.STOW["d"], self.DOWN))
        yield from self.move_arm("g", self.to_rel(pw), Rr, tol=0.003, rtol=0.02, speed=0.006,
                                 other=(self.STOW["d"], self.DOWN))
        gF = min(0.7 * f["grip_limit"], 150.0) / 150.0
        self.grip = gF
        for _ in range(40):
            a = self.base()
            a["g"] = {"cart": self.arm_step("g", self.to_rel(pw), Rr, speed=0.003)[0]}
            yield self.hold_vehicle(a)
            if self.T["grasp"] == fid:
                break
        if self.T["grasp"] != fid:
            self.log.append("grasp failed on %s" % fid)
            self.grip = -1.0
            yield from self.move_arm("g", self.to_rel(pre), Rr, tol=0.01)
            return False
        # pull up in small steps until it comes free
        for _ in range(30):
            a = self.base()
            yield self.hold_vehicle(a)
        tgt = np.array(self.T["tools"]["g"]["rel_pos"])
        _p, Rv, _v, _w = self.veh()
        up = Rv.T @ np.array([0, 0, 1.0])
        for _ in range(600):
            f = self.find(fid)
            if not f["held"]:
                break
            if self.T["grasp"] != fid:
                self.log.append("lost the grasp while pulling %s" % fid)
                return False
            F = float(np.linalg.norm(self.T["grasp_F"]))
            if F < 0.4 * f["lift"]:
                tgt = tgt + up * 0.002
            a = self.base()
            a["g"] = {"cart": self.arm_step("g", tgt, Rr, speed=0.004)[0]}
            yield self.hold_vehicle(a)
        return self.T["grasp"] == fid

    def basket(self, fid, slot):
        f = self.find(fid)
        # lift
        p = np.array(self.T["tools"]["g"]["rel_pos"])
        R = np.array(self.T["tools"]["g"]["rel_R"])
        yield from self.move_arm("g", p + np.array([0, 0, 0.30]), R, tol=0.01, speed=0.008)
        # orientation over the basket: keep the find's attitude, turn about the vehicle z so a jar lies along x
        f = self.find(fid)
        Rf_rel = self.R_rel(np.array(f["R"]))
        R = np.array(self.T["tools"]["g"]["rel_R"])
        rot = np.eye(3)
        if f["kind"] == "jar":
            ax = Rf_rel[:, 2]
            ang = math.atan2(ax[1], ax[0])
            want = 0.0 if abs(wrap(ang)) < math.pi / 2 else math.pi
            rot = rotz(want - ang)
        Rt = rot @ R
        # where the tool must be for the find's centre to sit over the slot
        pt = np.array(self.T["tools"]["g"]["rel_pos"])
        pf = self.to_rel(np.array(f["pos"]))
        off = rot @ (pf - pt)
        lo, hi = find_extent(f["kind"], f["r"], f["hl"], rot @ Rf_rel, np.zeros(3))
        cz = BASKET_FLOOR - lo + 0.012
        above = np.array([slot[0], slot[1], cz + 0.22]) - off
        # the carried find's bottom must clear the rail and the basket's rim
        pt = np.array(self.T["tools"]["g"]["rel_pos"])
        lo_now, _hi = find_extent(f["kind"], f["r"], f["hl"], Rf_rel, self.to_rel(np.array(f["pos"])))
        zs = -0.07 + (pt[2] - lo_now)
        self.log.append("carry: tool z %.3f find bottom %.3f z_safe %.3f above %s" % (pt[2], lo_now, zs, np.round(above, 3)))
        yield from self.goto_arm("g", above, Rt, tol=0.01, rtol=0.03, speed=0.007, z_safe=zs)
        down = np.array([slot[0], slot[1], cz]) - off
        for _ in range(200):
            a = self.base()
            st, n, _rn = self.arm_step("g", down, Rt, speed=0.004)
            a["g"] = {"cart": st}
            yield self.hold_vehicle(a)
            f = self.find(fid)
            if n < 0.004 or self.T["grasp_F"][2] < 0.3 * max(f["ws"], 1.0):
                break
        for _ in range(10):
            a = self.base()
            yield self.hold_vehicle(a)
        self.grip = -1.0
        for _ in range(20):
            a = self.base()
            yield self.hold_vehicle(a)
        p = np.array(self.T["tools"]["g"]["rel_pos"])
        R = np.array(self.T["tools"]["g"]["rel_R"])
        yield from self.move_arm("g", p - R[:, 0] * 0.12, R, tol=0.01, speed=0.006)
        yield from self.move_arm("g", p + np.array([0, 0, 0.25]) - R[:, 0] * 0.12, R, tol=0.01)
        yield from self.goto_arm("g", self.STOW["g"], self.DOWN, tol=0.02)

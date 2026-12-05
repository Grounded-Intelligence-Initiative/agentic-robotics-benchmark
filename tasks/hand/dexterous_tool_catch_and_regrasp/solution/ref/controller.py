"""Reference controller for the tool-catching cell TC-1 (a Wonik Allegro hand on a Franka Emika Panda arm).

Catch: the hand waits in a ready posture (palm towards the thrower, tilted 0.45 rad up, fingers down). Each camera's
handle-coloured components are paired across the two calibrated views (the pair that triangulates best); a ballistic
fit of the handle centre over the latest frames predicts where it crosses the catch plane x = 0.12 m and when. The hand
is sent there every step (the arm's limits shape the motion), the aim shifted from the handle centre towards the
centre of mass along the tool's axis (which end is the working end comes from the head camera: the rest of the tool
lies beyond that end of the handle against the empty-cell view), turned up to 0.3 rad about the palm normal towards
the tool's axis, and the fingers close 40 ms before the predicted arrival (the 80 ms latency included).
After the catch (derived from the controller Claude Opus 5.5 wrote in benchmark run c5d336ba): the grip is located
from the wrist force/torque sensor (the hand's own documented mass and centre of mass subtracted), the tool is slid
through a loosened grip towards the announced zone with the axis tilted up (slide odometry from the F/T sensor,
re-measured after each slide), and finally presented working end up, held still.
"""
import sys, json, base64, os, math
import numpy as np
import vision


def _env(name, default=None):
    return os.environ.get("DEXC_" + name, default)


G = 9.81
GVEC = np.array([0, 0, -G])

# tool data: handle range, com, handle colour-region centre (x along tool), zones
CELL_ZONE_FRAC = float(_env("CELL_ZONE_FRAC", "0.30"))   # grip-zone width as a fraction of the handle (tools.md)
LAT_S = 0.02 * int(_env("CELL_LATENCY", "4"))         # sensing/actuation latency (interface.md)
TOOLS = {
    "hammer": dict(handle=(0.030, 0.200), com=0.245, hc=0.130, end=(0.030, 0.107), choke=(0.124, 0.200), m=0.57,
                   r=0.016, head=0.295),
    "screwdriver": dict(handle=(0.030, 0.110), com=0.114, hc=0.070, end=(0.030, 0.066), choke=(0.074, 0.110), m=0.22,
                        r=0.018, head=0.20),
    "wrench": dict(handle=(0.010, 0.130), com=0.186, hc=0.065, end=(0.010, 0.064), choke=(0.076, 0.130), m=0.35,
                   r=0.008, head=0.268),
    "spatula": dict(handle=(0.030, 0.170), com=0.175, hc=0.100, end=(0.030, 0.093), choke=(0.107, 0.170), m=0.23,
                    r=0.014, head=0.29),
}
for _t in TOOLS.values():
    _h0, _h1 = _t["handle"]
    _w = CELL_ZONE_FRAC * (_h1 - _h0)
    _t["end"], _t["choke"] = (_h0, _h0 + _w), (_h1 - _w, _h1)

P = dict(
    T_LEAD=float(_env("T_LEAD", "0.04")),   # close command this long before predicted arrival
    CATCH_X=float(_env("CATCH_X", "0.12")),
)

OPEN = np.array([0, 0.15, 0.15, 0.15, 0, 0.15, 0.15, 0.15, 0, 0.15, 0.15, 0.15, 0.3, 0.0, 0.0, 0.0])   # thumb retracted
CLOSE = np.array([0, 1.61, 1.709, 1.618, 0, 1.61, 1.709, 1.618, 0, 1.61, 1.709, 1.618, 1.396, 1.0, 1.4, 1.5])


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_rotvec(R):
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    th = math.acos(c)
    if th < 1e-6:
        return np.zeros(3)
    if th > math.pi - 1e-4:
        # 180 deg: axis from R + I
        M = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(M)))
        a = M[:, i] / math.sqrt(max(M[i, i], 1e-12))
        return a * th
    a = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return a * th


def rotvec_to_R(rv):
    th = np.linalg.norm(rv)
    if th < 1e-12:
        return np.eye(3)
    k = rv / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def frame_from_XY(X, Y):
    X = X / np.linalg.norm(X)
    Y = Y - X * np.dot(X, Y)
    Y = Y / np.linalg.norm(Y)
    Z = np.cross(X, Y)
    return np.column_stack([X, Y, Z])


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def dec(d):
    return np.frombuffer(base64.b64decode(d["b64"]), np.uint8).reshape(d["shape"])


# v5 (the hand on a Panda arm): the home pose has the palm towards the thrower and the fingers down; the arm reaches
# hand poses with the fingers pointing down or towards -y far more easily than up, forward or towards +y.
R_HOME = np.column_stack([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
# ready (catching) posture: palm turned READY_TILT up from +x towards the thrower, fingers down
READY_TILT = float(os.environ.get("DEXC_READY_TILT", "0.45"))
_Xr = np.array([math.cos(READY_TILT), 0.0, math.sin(READY_TILT)])
R_READY = np.column_stack([_Xr, [0, -1.0, 0], np.cross(_Xr, [0, -1.0, 0])])
# ready: the grasp point at the middle of where handles cross the catch plane
READY_GP = np.array([float(x) for x in os.environ.get("DEXC_READY_GP", "0.12,0,1.05").split(",")])
READY_P = READY_GP - R_READY @ np.array([float(os.environ.get("DEXC_AIM_X0", "0.03")), 0.0, float(os.environ.get("DEXC_AIM_Z0", "-0.01"))])
# the empty hand with a closed fist (interface.md): mass and centre of mass in the hand frame
HAND_M = 0.645
MEAS_P = np.array([0.0, 0.0, 1.12])
HOLD_BLEND = float(os.environ.get("DEXC_HOLD_BLEND", "0.5"))
SLIDE_TILT = float(os.environ.get("DEXC_SLIDE_TILT", "1.0"))   # tool-axis elevation while sliding (0: vertical)
AXIS_X = float(os.environ.get("DEXC_AXIS_X", "0.03"))
MEAS_TILT = float(os.environ.get("DEXC_MEAS_TILT", "0.45"))
_Xm = np.array([math.cos(MEAS_TILT), 0.0, math.sin(MEAS_TILT)])
R_MEAS = np.column_stack([_Xm, [0, -1.0, 0], np.cross(_Xm, [0, -1.0, 0])])
SLIDE_ROT = math.asin(min(1.0, math.sin(SLIDE_TILT) / max(math.cos(MEAS_TILT), 1e-3))) if SLIDE_TILT > 0 else 0.0
HAND_C = np.array([0.008, -0.002, -0.030])
MAX_TURN = float(os.environ.get("DEXC_MAX_TURN", "0.3"))   # rad: largest hand turn planned for a catch
HOME = np.array([0, 0, 1.0])
BOX_LO = np.array([-0.45, -0.45, 0.70])
BOX_HI = np.array([0.45, 0.45, 1.45])


class Ctl(object):
    def __init__(self):
        self.cams = vision.load_cams()
        # load everything the first steps need now (before READY), not inside a timed reply
        vision.background("head")
        _z = np.zeros((144, 192, 3), np.uint8)
        vision.locate(self.cams, _z, _z, "hammer")
        self.kt = {}
        self.reset_throw(-1)

    def reset_throw(self, k):
        self.p_hold = MEAS_P.copy()
        self.throw = k
        self.obs_track = []   # (t, h, axis(unsigned) or None, weight)
        self.rest = []
        self.p_init = None
        self.flying = False
        self.t_launch = None
        self.phase = "wait"
        self.target_p = HOME.copy()
        self.target_R = R_HOME.copy()
        self.fingers = OPEN.copy()
        self.pred = None
        self.t_close = None
        self.t_catch = None
        self.ax_signed = []
        self.rest_t = []
        self.ax_sign = 0
        self.ft_base = []
        self.base_F = None
        self.base_T = None
        self.meas = []
        self.est = None
        self.zone = None
        self.plan = None
        self.slide_steps = 0
        self.t_phase = 0.0
        self.last_axis = None
        self.go = None
        self.R_frozen = None
        self.we_H = 0.0
        self.cmd_p = HOME.copy()
        self.cmd_R = R_HOME.copy()
        self.base_p = HOME.copy()
        self.base_R = R_HOME.copy()
        self.last_t = None
        self.n_slides = 0
        self.q_hold = None
        self.meas_R = None
        self.vert_R = None
        self.aH = None
        self.sgn0 = None
        self.slide_k = SLIDE_K
        self.n_retry = 0
        self.beyond = False
        self.est_stale = False

    # ---------------- perception ----------------
    # ---------------- main ----------------
    def act(self, o):
        if o["throw"] != self.throw:
            self.reset_throw(o["throw"])
        t = o["t"]
        tool = o["tool"]
        TD = TOOLS[tool]
        if o.get("zone"):
            self.zone = o["zone"]
        wp = np.array(o["wrist_pos"]); Rw = quat_to_R(o["wrist_quat"])
        self.wp = wp
        self.Rw = Rw
        self.wv = np.array(o.get("wrist_linvel", [0, 0, 0])); self.ww = np.array(o.get("wrist_angvel", [0, 0, 0]))
        key = (o.get("throw"), o.get("step"))
        self.repeat = key == self.last_t
        if key != self.last_t:
            self.last_t = key
            self.base_p = self.cmd_p.copy(); self.base_R = self.cmd_R.copy()
        else:
            # repeated query of the same step: restart the rate limiter from the same base
            self.cmd_p = self.base_p.copy(); self.cmd_R = self.base_R.copy()
        touch = np.array(o["touch"])

        if self.phase in ("wait", "track"):
            self.catch_step(o, t, tool, touch)
        elif self.phase == "caught":
            self.fingers = CLOSE.copy()
            if t - self.t_phase > float(_env("T_CAUGHT","0.3")):
                self.phase = "measure"; self.t_phase = t
                self.cmd_p = wp.copy(); self.cmd_R = Rw.copy()
                self.p_hold = wp + HOLD_BLEND * (MEAS_P - wp)     # work near the catch point (no long moves)
        else:
            self.manipulate(o, t, tool, wp, Rw, touch)
        if self.phase != getattr(self, "_lastph", None):
            sys.stderr.write("  [%d %.2f] %s\n" % (o["throw"], t, self.phase))
            self._lastph = self.phase
        self.target_p = np.clip(self.target_p, BOX_LO, BOX_HI)
        if self.phase in ("wait", "track", "caught"):
            self.cmd_p = self.target_p.copy(); self.cmd_R = self.target_R.copy()
        else:
            dp = self.target_p - self.cmd_p
            n = np.linalg.norm(dp)
            vmax = VMAX * 0.02
            self.cmd_p = self.cmd_p + (dp if n < vmax else dp * vmax / n)
            rv = R_to_rotvec(self.target_R @ self.cmd_R.T)
            n = np.linalg.norm(rv)
            wmax = WMAX * 0.02
            if n > wmax:
                rv = rv * wmax / n
                self.cmd_R = rotvec_to_R(rv) @ self.cmd_R
            else:
                self.cmd_R = self.target_R.copy()
        if not (np.all(np.isfinite(self.cmd_p)) and np.all(np.isfinite(self.cmd_R))):
            self.cmd_p = self.base_p.copy(); self.cmd_R = self.base_R.copy()
            self.target_p = self.cmd_p.copy(); self.target_R = self.cmd_R.copy()
        return {"wrist_pos": [float(x) for x in self.cmd_p],
                "wrist_rotvec": [float(x) for x in R_to_rotvec(self.cmd_R)],
                "fingers": [float(x) for x in self.fingers]}

    # ---------------- the catch ----------------
    def see2(self, o, tool):
        """handle-blob position (triangulated) and the in-plane axis from the head camera (None when unsure)"""
        ims = dec(o["img_side"]); imh = dec(o["img_head"])
        b = vision.locate(self.cams, ims, imh, tool)
        if b is None:
            return None, None
        p, res, bs, bh = b
        if not np.all(np.isfinite(p)):
            return None, None
        axh = None
        if bh["len"] > AX_MINLEN * max(bh["wid"], 0.8):
            cam = self.cams["head"]
            u, v = bh["c"]; du, dv = bh["dir"]
            o1, r1 = cam.ray(u - 3 * du, v - 3 * dv); _, r2 = cam.ray(u + 3 * du, v + 3 * dv)
            dist = np.linalg.norm(p - o1)
            axh = unit((r2 - r1) * dist)
            # which end is the working end: the tool's other parts lie beyond that end of the handle in the image
            TD = TOOLS[tool]
            reach = bh["len"] * (TD["head"] + 0.02 - TD["handle"][1]) / max(TD["handle"][1] - TD["handle"][0], 1e-3)
            sg, _ = vision.head_side(imh, "head", bh, reach)
            self.ax_sign = sg
        return p, axh

    def fit_flight(self):
        """ballistic fit of the handle centre over the latest flight frames (outliers dropped)"""
        tr = self.obs_track[-FIT_WIN:]
        if len(tr) < MIN_TRACK:
            return None
        T = np.array([a[0] for a in tr]); H = np.array([a[1] for a in tr])
        Y = H - 0.5 * GVEC * (T ** 2)[:, None]
        A = np.column_stack([np.ones_like(T), T])
        w = np.ones(len(T), bool)
        for _ in range(3):
            c, *_ = np.linalg.lstsq(A[w], Y[w], rcond=None)
            res = np.linalg.norm(A @ c - Y, axis=1)
            thr = max(0.015, 3.0 * float(np.median(res[w])))
            w2 = res < thr
            if w2.sum() < MIN_TRACK or np.array_equal(w2, w):
                break
            w = w2
        return c

    def catch_step(self, o, t, tool, touch):
        try:
            p, axh = self.see2(o, tool)
        except Exception:
            p, axh = None, None
        if self.repeat:
            # the same step asked again: this observation replaces the one recorded for it
            if self.obs_track and abs(self.obs_track[-1][0] - t) < 1e-6:
                self.obs_track.pop()
            if self.ax_signed and abs(self.ax_signed[-1][0] - t) < 1e-6:
                self.ax_signed.pop()
            if self.rest and self.rest_t and abs(self.rest_t[-1] - t) < 1e-6:
                self.rest.pop(); self.rest_t.pop()
        if p is not None:
            if not self.flying:
                self.rest.append(p); self.rest_t.append(t)
                if len(self.rest_t) > 12:
                    self.rest_t.pop(0)
                if len(self.rest) > 12:
                    self.rest.pop(0)
                p0 = np.median(np.array(self.rest), axis=0)
                if len(self.rest) >= 3 and np.linalg.norm(p - p0) > LAUNCH_D:
                    self.flying = True
                    self.t_launch = t
                    self.phase = "track"
                    self.p_init = p0
            if self.flying:
                self.obs_track.append((t, p, axh))
                if axh is not None:
                    sg = getattr(self, "ax_sign", 0)
                    if sg != 0:
                        self.ax_signed.append((t, sg * axh))
                    elif self.ax_signed and axh @ self.ax_signed[-1][1] != 0:
                        self.ax_signed.append((t, axh if axh @ self.ax_signed[-1][1] > 0 else -axh))
        # the ready posture from the start of the throw
        if self.plan is None:
            self.target_p = READY_P.copy(); self.target_R = R_READY.copy()
        self.fingers = OPEN.copy()
        if self.phase == "track" and (self.t_close is None or t + LAT_S < self.t_catch - 0.02):
            c = self.fit_flight()
            if c is not None:
                self.plan_catch2(lambda tt: c[0] + c[1] * tt + 0.5 * GVEC * tt * tt, t, tool)
        if self.phase == "track" and self.t_close is not None and t >= self.t_close:
            self.phase = "caught"; self.t_phase = t
        if t > 0.3 and touch.sum() > 1.0 and self.phase == "track":
            self.phase = "caught"; self.t_phase = t
        if self.phase == "caught":
            self.fingers = CLOSE.copy()

    def plan_catch2(self, hc_at, t, tool, axis_at=None):
        # catch time: the handle centre crosses the catch plane x = CATCH_X
        tc = None
        for tt in np.arange(t, t + 1.2, 0.005):
            h = hc_at(tt)
            if h[2] < 0.75:
                break
            if h[0] <= P["CATCH_X"]:
                tc = tt
                break
        if tc is None:
            return
        h = np.clip(hc_at(tc), CATCH_LO, CATCH_HI)
        # in-plane turn towards the latest head-camera axis (bounded; the arm turns slowly)
        Rn = R_READY.copy()
        axs = [a[2] for a in self.obs_track[-3:] if a[2] is not None]
        if axis_at is not None:
            axs = [axis_at(tc)]
        if MAX_TURN > 0 and axs and tc - t < TURN_T:
            a = axs[-1]
            X = R_READY[:, 0]
            ap = a - X * (a @ X)
            if np.linalg.norm(ap) > 0.3:
                ap = unit(ap)
                if ap @ R_READY[:, 1] < 0:
                    ap = -ap
                ang = math.atan2(ap @ R_READY[:, 2], ap @ R_READY[:, 1])
                ang = max(-MAX_TURN, min(MAX_TURN, ang))
                Rn = rotvec_to_R(X * ang) @ R_READY
        self.target_R = Rn
        # shift the aim from the handle centre towards the centre of mass (the working-end direction from the head
        # camera, in its image plane): a catch near the centre of mass holds better
        self.we_H = 0.0
        if self.ax_signed and t - self.ax_signed[-1][0] < 0.1:
            aw = self.ax_signed[-1][1]
            TD = TOOLS[tool]
            h = h + AIMF.get(tool, AIMF0) * (TD["com"] - TD["hc"]) * aw
            self.we_H = float(np.sign(Rn[:, 1] @ aw))
        aim = np.array([AIM_X0, 0.0, AIM_Z0])
        self.target_p = h - Rn @ aim
        self.plan = dict(tc=tc, h=h)
        self.t_catch = tc
        self.h_catch = h
        self.t_close = tc - P["T_LEAD"] - LAT_S

    # ---------------- after the catch ----------------
    def manipulate(self, o, t, tool, wp, Rw, touch):
        TD = TOOLS[tool]
        if t > T_FORCE and self.phase != "present":
            if self.phase == "slide":
                self.fingers = CLOSE.copy()
            self.phase = "present"; self.vert_R = None
            if self.est is None and self.meas:
                self.estimate(tool)
            if self.est is None:
                self.aH = None
        F = np.array(o["ft_force"]); T = np.array(o["ft_torque"])
        holding = (touch > 0.2).sum() >= 2
        if self.phase == "measure":
            # palm up, keep yaw, hold still, measure F/T
            if self.meas_R is None:
                Y = self.cmd_R[:, 1].copy(); Y[2] = 0
                if np.linalg.norm(Y) < 0.2:
                    Y = self.cmd_R[:, 2].copy(); Y[2] = 0
                if np.linalg.norm(Y) < 0.2:
                    Y = np.array([1.0, 0, 0])
                self.meas_R = R_MEAS.copy() if MEAS_TILT < 1.5 else frame_from_XY(np.array([0, 0, 1.0]), np.array([-1.0, 0, 0]))
            self.target_R = self.meas_R
            self.target_p = self.p_hold.copy()
            self.fingers = CLOSE.copy()
            arrived = (np.linalg.norm(self.cmd_p - self.target_p) < 1e-6 and np.allclose(self.cmd_R, self.target_R)
                       and self.hand_settled())
            if not arrived:
                self.t_phase = t
            dt = t - self.t_phase
            if dt > M_SETTLE:
                self.meas.append((F, T, self.Rw.copy()))
            if dt > M_SETTLE + 0.12:
                ok = self.estimate(tool)
                if not ok and self.n_retry < 2 and t < T_LAST:
                    self.n_retry += 1
                    self.meas = []
                    self.t_phase = t
                else:
                    self.est_stale = not ok
                    self.phase = "plan"; self.t_phase = t
                    self.meas_R = None
        elif self.phase == "plan":
            self.fingers = CLOSE.copy()
            if self.zone is None:
                return
            e = self.est
            if e is None or self.est_stale:
                self.phase = "present"; self.t_phase = t
                self.plan = None
                return
            lo, hi = TD[self.zone]
            x_t = lo + ZONE_FRAC * (hi - lo)
            delta = x_t - e["xg"]
            # learn slide gain from the previous slide
            if self.plan is not None and "xg0" in self.plan and self.plan.get("steps"):
                moved = (e["xg"] - self.plan["xg0"]) * np.sign(self.plan["delta"])
                if moved < -0.012 and not self.beyond and TD["com"] - TD["handle"][1] < 0.03:
                    # slid the wrong way: the grip must be beyond the centre of mass
                    self.beyond = True
                    sys.stderr.write("flip beyond\n")
                    self.estimate(tool)
                    e = self.est
                    self.plan = None
                    x_t = lo + ZONE_FRAC * (hi - lo)
                    delta = x_t - e["xg"]
            if self.plan is not None and "xg0" in self.plan and self.plan.get("steps"):
                pred = 0.011 * self.slide_k * (self.plan["steps"] - 0.8)
                if pred > 0.003:
                    r = moved / pred
                    self.slide_k = float(np.clip(self.slide_k * np.clip(r, 0.4, 2.5), 0.3, 3.0))
                    # remember the gain per tool and direction for later throws (learned in practice)
                    self.kt[(tool, float(np.sign(self.plan["delta"])))] = self.slide_k
            inside = (lo + ZONE_MARGIN) <= e["xg"] <= (hi - 2 * ZONE_MARGIN)
            if inside or abs(delta) < 0.008 or t > T_LAST or self.n_slides >= 4:
                self.phase = "present"; self.t_phase = t
                return
            self.plan = dict(delta=delta, xg0=e["xg"])
            self.slide_k = self.kt.get((tool, float(np.sign(delta))), SLIDE_K)
            self.phase = "slide_orient"; self.t_phase = t
        elif self.phase == "slide_orient":
            self.fingers = CLOSE.copy()
            e = self.est
            # working end direction in H: +Y if e['sgn']>0
            we_up = self.plan["delta"] > 0  # slide toward working end -> working end up
            if self.vert_R is None:
                self.vert_R = self.R_vertical(self.cmd_R, 1.0 if we_up else -1.0) if SLIDE_TILT <= 0 else self.R_slide(we_up)
            self.target_R = self.vert_R
            self.target_p = self.p_hold.copy()
            arrived = (np.linalg.norm(self.cmd_p - self.target_p) < 1e-6 and np.allclose(self.cmd_R, self.target_R, atol=1e-3)
                       and self.hand_settled())
            if not arrived:
                self.t_phase = t
            if t - self.t_phase > O_SETTLE:
                self.phase = "slide"; self.t_phase = t
                self.slide_R = self.vert_R
                self.sx = 0.0; self.sv = 0.0; self.s_done = False
                self.vert_R = None
                d = abs(self.plan["delta"])
                kk = self.slide_k * (BUTT_SAFE if self.plan["delta"] < 0 else 1.0)   # sliding towards the butt: undershoot
                self.slide_steps = int(min(MAXSTEP, max(1, round(d / (0.011 * kk) + 0.8))))
                self.plan["steps"] = self.slide_steps
                if SLIDE_FB:
                    self.slide_steps = 10 ** 6
                self.q_hold = np.array(o["finger_q"])
        elif self.phase == "slide":
            k = int(round((t - self.t_phase) / 0.02))
            rel = CLOSE * RELAXS.get(tool, RELAX)
            rel[12] = self.q_hold[12]
            if SLIDE_FB:
                # slide odometry from the wrist F/T: the tool's acceleration along gravity is g - support / m;
                # re-close when the predicted travel (including the latency) reaches the planned distance
                m_t = max(self.est["m"] if self.est else TD["m"], 0.3 * TD["m"])
                dF = F - self.Rw.T @ np.array([0.0, 0.0, HAND_M * G])
                sup = float((self.Rw @ dF)[2])
                a = max(G - sup / m_t, -2.0 * G)
                se = abs(float((self.Rw @ self.aH)[2])) if self.aH is not None else 1.0
                a = a / max(se, 0.4)                 # vertical acceleration -> acceleration along the tilted axis
                self.sv = max(self.sv + a * 0.02, 0.0); self.sx += self.sv * 0.02
                tl = SLIDE_LAT
                pred = self.sx + self.sv * tl + 0.5 * max(a, 0.0) * tl * tl
                if not self.s_done and (pred >= abs(self.plan["delta"]) * SLIDE_FRAC or k >= SLIDE_KMAX):
                    self.s_done = True
                    self.slide_steps = k
                self.fingers = CLOSE.copy() if self.s_done else rel
            else:
                self.fingers = rel if k < self.slide_steps else CLOSE.copy()
            if k > self.slide_steps + SLIDE_WAIT:
                self.phase = "measure" if t < T_LAST - 0.1 else "present"; self.t_phase = t
                self.meas = []
                if SLIDE_TILT > 0:
                    self.meas_R = self.slide_R     # measure again in the slide pose (no reorientation)
                self.n_slides += 1
        elif self.phase == "present":
            self.fingers = CLOSE.copy()
            e = self.est
            if e is None:
                self.aH = np.array([0.0, self.we_H if self.we_H != 0 else 1.0, 0.0])
            if self.vert_R is None:
                self.vert_R = self.R_vertical(self.cmd_R, 1.0)
            self.target_R = self.vert_R
            self.target_p = self.p_hold.copy()

    def R_slide(self, we_up):
        """the measurement pose turned about the palm normal so the tool axis rises SLIDE_TILT (working end up if we_up)"""
        aH = self.aH if getattr(self, "aH", None) is not None else np.array([0.0, 1.0, 0.0])
        best = None
        for sg in (1.0, -1.0):
            th = sg * SLIDE_ROT
            Rx = np.array([[1, 0, 0], [0, math.cos(th), -math.sin(th)], [0, math.sin(th), math.cos(th)]])
            R = R_MEAS @ Rx
            z = float((R @ aH)[2]) * (1.0 if we_up else -1.0)
            if best is None or z > best[0]:
                best = (z, R)
        return best[1]

    def R_vertical(self, Rw, sgn):
        # tool axis (toward working end, aH in H) -> sgn*up; X_H horizontal (keep current X heading)
        aH = getattr(self, "aH", None)
        if aH is None:
            aH = np.array([0.0, 1.0, 0.0])
        X = np.array([1.0, 0, 0])      # v5: palm towards +x (both tool directions are reachable for the arm there)
        h = unit(X)
        up = np.array([0, 0, 1.0])
        Bw = np.column_stack([h, sgn * up, np.cross(h, sgn * up)])
        ex = np.array([1.0, 0, 0])
        Bh = np.column_stack([ex, aH, np.cross(ex, aH)])
        return Bw @ Bh.T

    def hand_settled(self):
        """v5: the arm lags the command; wait until the measured hand is at the target and still"""
        rot = np.linalg.norm(R_to_rotvec(self.target_R @ self.Rw.T))
        return (np.linalg.norm(self.wp - self.target_p) < 0.015 and rot < 0.06
                and np.linalg.norm(self.wv) < 0.03 and np.linalg.norm(self.ww) < SETTLE_W)

    def estimate(self, tool):
        TD = TOOLS[tool]
        if not self.meas:
            return False
        F = np.mean([m[0] for m in self.meas], 0); T = np.mean([m[1] for m in self.meas], 0)
        # v5: the empty closed hand's own load, from its documented mass and centre of mass, at the measured orientation
        Rm = self.meas[-1][2]
        bF = Rm.T @ np.array([0.0, 0.0, HAND_M * G])
        bT = np.cross(HAND_C, bF)
        dF = F - bF; dT = T - bT
        # v5: measured in the baseline's own orientation (the home posture); the component of the offset along gravity
        # is unobservable there
        m = float(np.linalg.norm(dF)) / G
        W = -dF
        if W.dot(W) < 1e-6:
            return False
        if not (0.5 * TD["m"] < m < 1.8 * TD["m"]):
            sys.stderr.write("est %s bad mass %.3f\n" % (tool, m))
            self.bad_meas = getattr(self, "bad_meas", 0) + 1
            return False
        r = np.cross(W, dT) / W.dot(W) * SGN_FT
        # r is the foot of the gravity line through the COM. The tool axis lies in the plane x_H = AXIS_X, which fixes
        # the unobservable position along gravity (well conditioned while gravity has a large x_H component).
        g = np.array([AXIS_X, 0.0, -0.01])
        wh = W / np.linalg.norm(W)
        d0 = r - g
        if abs(wh[0]) > 0.3:
            rv = d0 - wh * (d0[0] / wh[0])
        else:
            rv = d0 - wh * float(d0 @ wh)
        rv[0] = 0.0
        L = float(np.linalg.norm(rv))
        y = float(rv[1])
        # mass-corrected com
        mt = TD["m"]
        com = TD["com"]
        if m > 0.3 * mt:
            dm = max(-0.3 * mt, min(0.5 * mt, m - mt))
            com = (mt * TD["com"] + dm * TD["head"]) / max(mt + dm, 1e-3)
        sgn = 1.0 if y > 0 else -1.0
        # sign bookkeeping: a weak estimate never overrides an earlier decision
        if self.sgn0 is None:
            if L >= 0.03 or self.we_H == 0:
                self.sgn0 = (sgn, L)
            else:
                self.sgn0 = (self.we_H, 0.0)
        elif L >= 0.04 and L > self.sgn0[1]:
            self.sgn0 = (sgn, L)
        sgn = self.sgn0[0]
        if L > 0.05:
            aH = rv / L
        else:
            aH = np.array([0.0, sgn, 0.0])
        if np.dot(aH, [0, sgn, 0]) < 0:
            aH = -aH
        # clamp tilt to 40 deg
        if abs(aH[2]) > 0.64:
            aH = np.array([0.0, sgn * 0.77, np.sign(aH[2]) * 0.64])
        if self.beyond:
            sgn = -sgn
            aH = -aH
            xg = com + L
        else:
            xg = com - L
        self.aH = aH
        self.est = dict(m=m, y=y, sgn=sgn, xg=xg, com=com, ay=aH[1], az=aH[2])
        sys.stderr.write("est %s %s\n" % (tool, json.dumps({k: round(float(v), 4) for k, v in self.est.items()})))
        return True


SLIDE_K = float(_env("SLIDE_K", "1.0"))
RELAX = float(_env("RELAX", "0.6"))
RELAXS = {}
if _env("RELAX_W"):
    RELAXS["wrench"] = float(_env("RELAX_W"))
VMAX = float(_env("VMAX", "1.0"))
WMAX = float(_env("WMAX", "5.0"))
M_SETTLE = float(_env("M_SETTLE", "0.2"))
SETTLE_W = float(_env("SETTLE_W", "0.3"))
O_SETTLE = float(_env("O_SETTLE", "0.15"))
T_LAST = float(_env("T_LAST", "5.0"))
T_FORCE = float(_env("T_FORCE", "5.6"))
MAXSTEP = int(_env("MAXSTEP", "9"))
BUTT_SAFE = float(_env("BUTT_SAFE", "1.3"))
SLIDE_FB = int(_env("SLIDE_FB", "1"))
SLIDE_LAT = float(_env("SLIDE_LAT", "0.12"))
SLIDE_FRAC = float(_env("SLIDE_FRAC", "1.0"))
SLIDE_KMAX = int(_env("SLIDE_KMAX", "25"))
MIN_TRACK = int(_env("MIN_TRACK", "4"))
FIT_WIN = int(_env("FIT_WIN", "25"))
AIMF0 = float(_env("AIMF", "0.4"))
AIMF = {}
if _env("AIMFS"):
    AIMF = dict(zip(["hammer", "screwdriver", "spatula", "wrench"], [float(x) for x in _env("AIMFS").split(",")]))
AX_MINLEN = float(_env("AX_MINLEN", "2.0"))
TURN_T = float(_env("TURN_T", "0.5"))
AIM_X0 = float(_env("AIM_X0", "0.03"))
AIM_Z0 = float(_env("AIM_Z0", "-0.01"))
CATCH_LO = np.array([-0.3, -0.30, 0.85])
CATCH_HI = np.array([0.30, 0.30, 1.30])
LAUNCH_D = float(_env("LAUNCH_D", "0.07"))
ZONE_FRAC = float(_env("ZONE_FRAC", "0.4"))
ZONE_MARGIN = float(_env("ZONE_MARGIN", "0.006"))
SLIDE_WAIT = int(_env("SLIDE_WAIT", "20"))
SGN_FT = float(_env("SGN_FT", "-1.0"))


def main():
    ctl = Ctl()
    out = sys.stdout
    last = None
    out.write("READY\n"); out.flush()
    for line in sys.stdin:
        if not line.strip():
            continue
        m = json.loads(line)
        ty = m.get("type")
        if ty == "reset":
            ctl.reset_throw(-1)
            out.write('{"ok": true}\n')
        elif ty == "act":
            try:
                a = ctl.act(m["obs"])
                for k, n in (("wrist_pos", 3), ("wrist_rotvec", 3), ("fingers", 16)):
                    if len(a[k]) != n or not all(math.isfinite(x) for x in a[k]):
                        raise ValueError("bad action")
                last = a
            except Exception as e:
                import traceback
                traceback.print_exc(file=sys.stderr)
                a = last if last is not None else {"wrist_pos": [0, 0, 1.0], "wrist_rotvec": [float(x) for x in R_to_rotvec(R_HOME)],
                     "fingers": [float(x) for x in OPEN]}
            rep = {"action": a}
            out.write(json.dumps(rep) + "\n")
        elif ty == "close":
            out.write('{"ok": true}\n'); out.flush()
            break
        out.flush()


if __name__ == "__main__":
    main()

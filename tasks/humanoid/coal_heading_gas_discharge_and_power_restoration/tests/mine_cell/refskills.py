"""Motion skills of the privileged reference program (grader side; reference.py runs them).

They drive the robot only through the cell's public controller (command / step), its tools (tool) and the mine's
services, exactly as a program on the wire does; what is privileged is where they aim: the true poses of the
fixtures, the tools and the equipment (the model's state), the true scenario and gas field.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .robot import ARM_HOME, PELVIS_HEIGHT

TICK = 0.01
WALK_ARMS = {"left": [-0.1, 0.1, 0.3, 1.8, 0.0, 0.0, 0.0], "right": [-0.1, -0.1, -0.3, 1.8, 0.0, 0.0, 0.0]}
POLE_ARMS = {"right": [-0.25, -0.15, 0.0, 1.55, 0.0, 0.0, 0.0]}


def quat_from_axes(x_axis, y_axis):
    x = np.asarray(x_axis, float)
    x = x / np.linalg.norm(x)
    y = np.asarray(y_axis, float)
    y = y - (y @ x) * x
    y = y / np.linalg.norm(y)
    z = np.cross(x, y)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.stack([x, y, z], 1).reshape(-1))
    return q


def quat_mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def mat_quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(-1))
    return q


def rot(axis, ang):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Skills:
    def __init__(self, cell, log=None):
        self.c = cell
        self.m, self.d, self.r = cell.m, cell.d, cell.robot
        self.log = log or (lambda *a: None)

    # ------------------------------------------------------------------------------------------------ time and state
    def run(self, ticks):
        out = self.c.step(int(ticks))
        if self.c.done:
            raise EpisodeOver(self.c.done_reason)
        return out

    def wait(self, seconds):
        self.run(max(1, int(round(seconds / TICK))))

    def base(self):
        return self.d.qpos[self.r.base_q[:3]].copy()

    def site(self, side):
        return self.d.site_xpos[self.r.grasp_site[side]].copy()

    def body_id(self, name):
        return mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)

    def body_pose(self, name):
        b = self.body_id(name)
        return self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()

    def feature_world(self, body, k=0):
        p, R = self.body_pose(body)
        f = self.c.meta["features"][body][k]
        if f[0] == "ball":
            return p + R @ np.asarray(f[1], float)
        if f[0] == "cyl":
            return p + R @ ((np.asarray(f[1], float) + np.asarray(f[2], float)) / 2)
        return p + R @ np.asarray(f[1], float)

    # ------------------------------------------------------------------------------------------------ walking
    def arms_q(self, q_left=None, q_right=None, settle=1.0):
        cmd = {}
        if q_left is not None:
            cmd["left_arm"] = {"q": list(map(float, q_left))}
        if q_right is not None:
            cmd["right_arm"] = {"q": list(map(float, q_right))}
        self.c.command(cmd)
        self.wait(settle)

    def tuck(self, keep=()):
        q = {s: (None if s in keep else WALK_ARMS[s]) for s in ("left", "right")}
        self.arms_q(q["left"], q["right"], 1.0)

    def back_off(self, dist=0.35):
        """Step straight back from a work stance before walking on (the arms tucked first)."""
        b = self.base()
        self.tuck()
        self.stand_at(b[0] - dist * math.cos(b[2]), b[1] - dist * math.sin(b[2]), b[2], timeout=4.0)

    def walk(self, x, y, yaw, timeout=600.0, keep=()):
        """Walk to (x, y, yaw); a path that crosses the crosscut's door walls is split there (the doors are worked)."""
        from . import site as S
        b = self.base()
        here_in = b[0] < S.DOOR_X[0] - 0.4 and b[0] > S.X_INTAKE_W - 7.0
        there_in = x < S.DOOR_X[0] - 0.4
        here_between = S.DOOR_X[0] < b[0] < S.DOOR_X[1]
        if (here_in or here_between) and not there_in and x > S.DOOR_X[1]:
            if self._walk(S.DOOR_X[0] - 1.9, -0.25, 0.0, timeout) not in ("arrived",) and not here_between:
                return "blocked"
            if not Doors(self).through(True):
                return "blocked"
        elif not here_in and b[0] > S.DOOR_X[1] and there_in:
            if self._walk(S.DOOR_X[1] + 1.9, -0.25, math.pi, timeout) not in ("arrived",):
                return "blocked"
            if not Doors(self).through(False):
                return "blocked"
        return self._walk(x, y, yaw, timeout, keep)

    def _walk(self, x, y, yaw, timeout=600.0, keep=()):
        self.tuck(keep)
        r = self.c.command({"nav_goal": [float(x), float(y), float(yaw)]})
        if not r.get("nav", {}).get("ok"):
            self.log("nav refused", r)
            return "no_path"
        t0 = self.c.sim_time
        while self.c.sim_time - t0 < timeout:
            self.run(50)
            st = self.c.nav.status
            if st in ("arrived", "blocked", "no_path"):
                return st
        return "timeout"

    def stand_at(self, x, y, yaw, timeout=8.0):
        """Fine positioning with the base goal (no planning: short moves only)."""
        self.c.command({"base_goal": [float(x), float(y), float(yaw)]})
        t0 = self.c.sim_time
        while self.c.sim_time - t0 < timeout:
            self.run(20)
            b = self.base()
            if math.hypot(b[0] - x, b[1] - y) < 0.015 and abs(wrap(b[2] - yaw)) < 0.03:
                return True
        return False

    def posture(self, stand=None, waist=None, settle=1.0):
        cmd = {}
        if stand is not None:
            cmd["stand_height"] = float(stand)
        if waist is not None:
            cmd["waist"] = list(map(float, waist))
        self.c.command(cmd)
        self.wait(settle)

    # ------------------------------------------------------------------------------------------------ arms and hands
    def reach(self, side, pos, quat=None, tol=0.008, timeout=6.0, path="line"):
        tgt = {"frame": "room", "path": path}
        if quat is None:
            tgt["pos"] = [float(v) for v in pos]
        else:
            tgt["pose"] = [float(v) for v in pos] + [float(v) for v in quat]
        self.c.command({side + "_arm": tgt})
        t0 = self.c.sim_time
        err = 1e9
        while self.c.sim_time - t0 < timeout:
            self.run(10)
            err = float(np.linalg.norm(self.site(side) - np.asarray(pos)))
            if err < tol and float(np.linalg.norm(self.d.qvel[self.r.arm_v[side]])) < 0.05:
                break
        return err

    def reach_base(self, side, pb, qb=None, tol=0.008, timeout=6.0, path="line"):
        """reach() with the target in the robot's frame (forward, left, height): it moves with the robot."""
        tgt = {"frame": "base", "path": path}
        if qb is None:
            tgt["pos"] = [float(v) for v in pb]
        else:
            tgt["pose"] = [float(v) for v in pb] + [float(v) for v in qb]
        self.c.command({side + "_arm": tgt})
        b = self.base()
        c, s = math.cos(b[2]), math.sin(b[2])
        goal = np.array([b[0] + c * pb[0] - s * pb[1], b[1] + s * pb[0] + c * pb[1], pb[2]])
        t0 = self.c.sim_time
        err = 1e9
        while self.c.sim_time - t0 < timeout:
            self.run(10)
            err = float(np.linalg.norm(self.site(side) - goal))
            if err < tol and float(np.linalg.norm(self.d.qvel[self.r.arm_v[side]])) < 0.05:
                break
        return err

    def grip(self, side, close=True, settle=0.3):
        self.c.command({side + "_hand": "close" if close else "open"})
        self.wait(settle)
        return self.c.grips.holding(side)

    def side_for(self, pos):
        b = self.base()
        c, s = math.cos(b[2]), math.sin(b[2])
        ly = -s * (pos[0] - b[0]) + c * (pos[1] - b[1])
        return "left" if ly > 0 else "right"

    def press(self, body, side=None, depth=0.0055):
        """A push button: the hand to the cap, closed on it, pushed in along the panel's normal, let go. True when the
        button travelled far enough to count (the cell's press event)."""
        n_ev = len(self.c.events)
        p = self.feature_world(body)
        _, R = self.body_pose(body)
        n = R[:, 0]                                  # the panel's outward normal (the button body's +x)
        side = side or self.side_for(p)
        pre = p + 0.10 * n
        self.reach(side, pre, tol=0.02)
        self.reach(side, p + 0.003 * n, tol=0.006)
        held = self.grip(side, True)
        if held != body:
            self.grip(side, False)
            self.reach(side, pre, tol=0.03)
            return False
        self.reach(side, p - depth * n, tol=0.004, timeout=2.0)
        self.wait(0.3)
        self.grip(side, False)
        self.reach(side, pre, tol=0.03)
        f = self.c.meta["fixtures"].get(body)
        return any(e[0] == "press" and f is not None and e[1] == f["switch"] and e[2] == f["role"] for e in self.c.events[n_ev:])

    def to_base(self, p):
        b = self.base()
        c, s = math.cos(b[2]), math.sin(b[2])
        return np.array([c * (p[0] - b[0]) + s * (p[1] - b[1]), -s * (p[0] - b[0]) + c * (p[1] - b[1]), p[2]])

    def drag_about(self, body, joint, target_q, side=None, steps=None, feature=0, tol=0.03, qb=None):
        """A fixture's moving part turned about its hinge to `target_q`: grip its feature point, carry the point along the
        arc (the joint's axis through the body's origin), let go. With `qb` the hand keeps that orientation (robot
        frame) throughout (a point grip lets the part turn in the hand)."""
        jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, joint)
        qa = int(self.m.jnt_qposadr[jid])
        q0 = float(self.d.qpos[qa])
        p = self.feature_world(body, feature)
        o = self.d.xanchor[jid].copy()
        a = self.d.xaxis[jid].copy()
        side = side or self.side_for(p)
        if qb is None:
            self.reach(side, p, tol=0.012)
        else:
            self.reach_base(side, self.to_base(p), qb, tol=0.012, timeout=7.0)
        if self.grip(side, True) != body:
            self.grip(side, False)
            return False
        p = self.site(side)                     # the point actually held: the arc is that point's
        if qb is None:                          # the arm stops where the hand closed (it must not pull the part)
            self.reach(side, p, tol=0.004, timeout=0.4)
        else:
            self.reach_base(side, self.to_base(p), qb, tol=0.004, timeout=0.4)
        dq = target_q - q0
        n = steps or max(5, int(abs(dq) / 0.05))
        for k in range(1, n + 1):
            Rk = rot(a, dq * k / n)
            pk = o + Rk @ (p - o)
            if qb is None:
                self.reach(side, pk, tol=0.006, timeout=1.0)
            else:
                self.reach_base(side, self.to_base(pk), qb, tol=0.006, timeout=1.0)
            self.wait(0.04)
        self.wait(0.3)
        self.grip(side, False)
        self.wait(0.1)
        q1 = float(self.d.qpos[qa])
        return abs(q1 - target_q) <= max(tol, 0.12)

    def turn_wheel(self, body, joint, turns, side=None, chunk=1.2):
        """A handwheel turned by `turns` (positive = clockwise seen from the robot = closing): regrasp the rim point
        nearest to the start of each chunk and carry it round by `chunk` rad."""
        jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, joint)
        qa = int(self.m.jnt_qposadr[jid])
        target = float(self.d.qpos[qa]) + 2 * math.pi * turns
        lo, hi = self.m.jnt_range[jid]
        target = float(np.clip(target, lo, hi))
        o = self.d.xanchor[jid].copy()
        a = self.d.xaxis[jid].copy()
        sgn = 1.0 if target > float(self.d.qpos[qa]) else -1.0
        guard = 0
        while abs(target - float(self.d.qpos[qa])) > 0.05 and guard < 200:
            guard += 1
            # the rim point at the wheel's "9 o'clock" seen from the robot (the hand's natural side), turning through the top
            feats = self.c.meta["features"][body]
            best, bk = None, 0
            pts = [self.feature_world(body, k) for k in range(len(feats))]
            side = side or "right"
            for k, pw in enumerate(pts):
                score_ = pw[2] + 0.5 * (-(pw - o) @ np.cross(a, [0, 0, 1.0]) * sgn)
                if best is None or score_ < best:
                    best, bk = score_, k
            p = pts[bk]
            self.reach(side, p + 0.05 * (p - o) / np.linalg.norm(p - o), tol=0.02, timeout=2.0)
            self.reach(side, p, tol=0.010, timeout=2.0)
            if self.grip(side, True) != body:
                self.grip(side, False)
                return False
            p = self.site(side)
            step = min(chunk, abs(target - float(self.d.qpos[qa])))
            n = 4
            for k in range(1, n + 1):
                pk = o + rot(a, sgn * step * k / n) @ (p - o)
                self.reach(side, pk, tol=0.012, timeout=1.2)
            self.grip(side, False, settle=0.15)
            self.reach(side, p + 0.08 * (p - o) / np.linalg.norm(p - o), tol=0.03, timeout=1.5)
        return abs(target - float(self.d.qpos[qa])) <= 0.1


class EpisodeOver(Exception):
    pass


def _face_stance(p, normal, dist):
    """(x, y, yaw) standing `dist` from point p along the horizontal `normal`, facing p."""
    n = np.array([normal[0], normal[1], 0.0])
    n = n / max(1e-9, np.linalg.norm(n))
    q = np.asarray(p, float) + n * dist
    return float(q[0]), float(q[1]), float(math.atan2(-n[1], -n[0]))


def handle_stance(sk, body, dist=0.40):
    """A stance in front of an enclosure (along its front normal, `dist` from its front face), laterally in line with the
    isolator handle's knob (the handle sits on the enclosure's side, near the front edge)."""
    enc = sk.m.body_parentid[sk.body_id(body)]
    pe = sk.d.xpos[enc].copy()
    Re = sk.d.xmat[enc].reshape(3, 3)
    sw = next((r for r in sk.c.meta["switches"].values() if r["body"] == sk.m.body(enc).name), None)
    D = sw["size"][0] if sw else sk.c.meta["starter"]["size"][0]
    knob = sk.feature_world(body)
    front = Re[:, 0]
    lat = Re[:, 1]
    ly = float((knob - pe) @ lat)
    p = pe + front * (D / 2 + dist) + lat * ly
    return float(p[0]), float(p[1]), float(math.atan2(-front[1], -front[0]))


def front_stance(sk, enc_body, lateral=0.0, dist=0.40):
    """A stance squarely in front of an enclosure's front face (`lateral` along its local y)."""
    pe = sk.d.xpos[sk.body_id(enc_body)].copy()
    Re = sk.d.xmat[sk.body_id(enc_body)].reshape(3, 3)
    sw = next((r for r in sk.c.meta["switches"].values() if r["body"] == enc_body), None)
    D = sw["size"][0] if sw else sk.c.meta["starter"]["size"][0]
    p = pe + Re[:, 0] * (D / 2 + dist) + Re[:, 1] * lateral
    return float(p[0]), float(p[1]), float(math.atan2(-Re[1, 0], -Re[0, 0]))


def button_stance(sk, body, dist=0.38):
    """In front of the enclosure that carries a button, laterally in line with the button."""
    enc = sk.m.body_parentid[sk.body_id(body)]
    pe = sk.d.xpos[enc].copy()
    Re = sk.d.xmat[enc].reshape(3, 3)
    sw = next((r for r in sk.c.meta["switches"].values() if r["body"] == sk.m.body(enc).name), None)
    D = sw["size"][0] if sw else sk.c.meta["starter"]["size"][0]
    b = sk.feature_world(body)
    ly = float((b - pe) @ Re[:, 1])
    p = pe + Re[:, 0] * (D / 2 + dist) + Re[:, 1] * ly
    return float(p[0]), float(p[1]), float(math.atan2(-Re[1, 0], -Re[0, 0]))


class Operator:
    """The switchgear and the starter operated by name, each from its own stance, with retries."""

    def __init__(self, sk):
        self.sk = sk

    def _go(self, stance, stand=None):
        x, y, yaw = stance
        b = self.sk.base()
        if math.hypot(b[0] - x, b[1] - y) > 1.2:
            self.sk.back_off()
            self.sk.walk(x, y, yaw)
        self.sk.tuck()
        if stand is not None:
            self.sk.posture(stand=stand, settle=0.6)
        return self.sk.stand_at(x, y, yaw)

    def _upright(self):
        from .robot import PELVIS_HEIGHT
        if abs(self.sk.c.get_state()["robot"]["stand_height"] - PELVIS_HEIGHT) > 0.01:
            self.sk.tuck()
            self.sk.posture(stand=PELVIS_HEIGHT, settle=0.6)

    def press(self, button, tries=3):
        for _ in range(tries):
            self._go(button_stance(self.sk, button))
            if self.sk.press(button):
                return True
        return False

    def handle(self, joint, on, tries=4):
        target = math.pi / 2 if on else 0.0
        ok = False
        for k in range(tries):
            # each retry closer and a little lower (a knob hanging low at OFF is at the edge of the reach)
            self._go(handle_stance(self.sk, joint, dist=0.40 - 0.05 * k), stand=0.79 - 0.04 * k)
            self.sk.drag_about(joint, joint, target + (0.06 if on else -0.06))
            if abs(self.sk.c.fixtures.q(joint) - target) <= 0.12:
                ok = True
                break
        self._upright()
        return ok

    def flap(self, joint, down, tries=3):
        target = 0.0 if down else math.radians(95)
        for _ in range(tries):
            self._go(handle_stance(self.sk, joint.replace("flap_", "hdl_")))
            self.sk.drag_about(joint, joint, target - 0.08 if down else target)
            if abs(self.sk.c.fixtures.q(joint) - target) <= 0.15:
                return True
        return False

    def knob(self, auto, tries=3):
        """The selector knob with the right hand, palm forward (the stance puts the knob in front of the right
        shoulder)."""
        target = 0.0 if auto else math.pi / 2
        q_front = quat_from_axes([1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
        for k in range(tries):
            x, y, yaw = button_stance(self.sk, "knob_starter_mode", dist=0.30 + 0.03 * k)
            lat = 0.16
            x, y = x - lat * math.sin(yaw), y + lat * math.cos(yaw)          # the robot 16 cm to its left
            self._go((x, y, yaw))
            self.sk.drag_about("knob_starter_mode", "knob_starter_mode", target + (-0.1 if auto else 0.1), side="right", qb=q_front)
            if self.sk.c.fixtures.knob_auto() == auto:
                return True
        return False

    def switch_off_lock(self, name):
        """A switch off and locked out: OPEN pressed, the handle to OFF, the flap down."""
        ok = self.press("btn_%s_off" % name)
        ok &= self.handle("hdl_" + name, False)
        ok &= self.flap("flap_" + name, True)
        return ok

    def switch_on(self, name):
        """A switch back on: the flap up, the handle to ON, CLOSE pressed."""
        ok = self.flap("flap_" + name, False)
        ok &= self.handle("hdl_" + name, True)
        ok &= self.press("btn_%s_on" % name)
        return ok


def door_walls():
    from . import site as S
    return S.DOOR_X, S.DOOR_WALL_T, S.DOOR_OPEN_W / 2


class Doors:
    """Through the crosscut's two interlocked doors, either way: at each door, the lever on the near face pulled, the
    door let open, the robot through, and (for the second) the first door let close first (the interlock)."""

    def __init__(self, sk):
        self.sk = sk

    def _door_q(self, k):
        return self.sk.c.doors.q("door%d" % k)

    def _pull(self, k, side):
        from . import site as S
        xd = S.DOOR_X[k - 1]
        t = S.DOOR_WALL_T
        ow = S.DOOR_OPEN_W / 2
        xs = xd - t / 2 - 0.5 if side == "w" else xd + t / 2 + 0.5
        yaw = 0.0 if side == "w" else math.pi
        self.sk.stand_at(xs, -ow - 0.35, yaw, timeout=12.0)
        lever = "lever_door%d_%s" % (k, side)
        for _ in range(3):
            self.sk.drag_about(lever, lever, math.radians(32), side="right")
            t0 = self.sk.c.sim_time
            while self.sk.c.sim_time - t0 < 6.0 and self._door_q(k) < math.radians(85):
                self.sk.wait(0.25)
            if self._door_q(k) >= math.radians(85):
                return True
        return False

    def through(self, eastward):
        from . import site as S
        sk = self.sk
        sk.tuck()
        order = (1, 2) if eastward else (2, 1)
        side = "w" if eastward else "e"
        for k in order:
            xd = S.DOOR_X[k - 1]
            # the far side of the other door must be shut before this one opens
            other = 2 if k == 1 else 1
            t0 = sk.c.sim_time
            while self._door_q(other) > 0.02 and sk.c.sim_time - t0 < 30.0:
                sk.wait(0.5)
            if not self._pull(k, side):
                return False
            sk.tuck()
            x_after = xd + 2.1 if eastward else xd - 2.1          # clear of the leaf's swing (its safety sensor)
            sk.stand_at(xd - (0.9 if eastward else -0.9), -0.25, 0.0 if eastward else math.pi, timeout=8.0)
            sk.stand_at(x_after, -0.25, 0.0 if eastward else math.pi, timeout=12.0)
        return True



class Pole:
    """The telescopic sampling pole in the right hand, carried upright (a tilted extended pole overloads the G1's
    wrist, 5 N m): drawn from the hip holster, held up in front of the right shoulder, the robot stands so that the
    pole's axis passes under the point, the pole extends to put its tip (or the alarm's ring, or its hook) there and
    the hand trims the last centimetres; then collapsed, down, into the holster."""

    CARRY = np.array([0.30, -0.10, 1.15])      # the hand in the robot's frame (forward, left, height), pole upright
    PSI_DRAW, PSI_CARRY = 10.0, 30.0           # the palm's approach direction (deg from forward towards the left)
    GRIP_H = 0.45                              # m above the pole's foot
    HAND_Z = (1.00, 1.30)

    def __init__(self, sk, side="right"):
        self.sk = sk
        self.side = side
        self._q_hold = None

    # frames
    @staticmethod
    def q_base(psi_deg):
        a = math.radians(psi_deg)
        return quat_from_axes([math.cos(a), math.sin(a), 0.0], [-math.sin(a), math.cos(a), 0.0])    # its z up the pole

    def to_base(self, p):
        b = self.sk.base()
        c, s = math.cos(b[2]), math.sin(b[2])
        dx, dy = p[0] - b[0], p[1] - b[1]
        return np.array([c * dx + s * dy, -s * dx + c * dy, p[2]])

    def to_room(self, pb):
        b = self.sk.base()
        c, s = math.cos(b[2]), math.sin(b[2])
        return np.array([b[0] + c * pb[0] - s * pb[1], b[1] + s * pb[0] + c * pb[1], pb[2]])

    def _bodies(self):
        m = self.sk.m
        return (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pole"), mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "pole_tip"))

    def held(self):
        return self.sk.c.belt.held_side("pole") == self.side

    def hand(self, pb, psi=None, tol=0.006, timeout=3.0, qb=None):
        """The hand to `pb` (robot frame) with the upright hold's orientation (or `qb`); the remaining error (m)."""
        sk = self.sk
        q = qb if qb is not None else self.q_base(self.PSI_CARRY if psi is None else psi)
        sk.c.command({self.side + "_arm": {"pose": [float(v) for v in pb] + [float(v) for v in q], "frame": "base", "path": "line"}})
        t0 = sk.c.sim_time
        err = 1e9
        while sk.c.sim_time - t0 < timeout:
            sk.run(10)
            err = float(np.linalg.norm(sk.site(self.side) - self.to_room(pb)))
            if err < tol and float(np.linalg.norm(sk.d.qvel[sk.r.arm_v[self.side]])) < 0.05:
                break
        return err

    def axis(self):
        b, _ = self._bodies()
        return self.sk.d.xmat[b].reshape(3, 3)[:, 2].copy()

    def upright(self, tries=3, tol_deg=0.8):
        """Turn the hand so that the pole stands vertical (the grip is never perfectly square); the remaining tilt
        (deg)."""
        sk = self.sk
        tilt = 99.0
        for _ in range(tries):
            u = self.axis()
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(u[2])))))
            if tilt <= tol_deg:
                if self._q_hold is None:                 # keep this orientation from now on
                    hR = sk.d.site_xmat[sk.r.grasp_site[self.side]].reshape(3, 3)
                    self._q_hold = mat_quat(rot([0, 0, 1], -sk.base()[2]) @ hR)
                break
            v = np.cross(u, [0.0, 0.0, 1.0])
            Rc = rot(v / np.linalg.norm(v), math.radians(tilt))
            hR = sk.d.site_xmat[sk.r.grasp_site[self.side]].reshape(3, 3)
            yaw = sk.base()[2]
            Rb = rot([0, 0, 1], -yaw) @ (Rc @ hR)
            self._q_hold = mat_quat(Rb)
            self.hand(self.hand_base(), qb=self._q_hold, tol=0.004, timeout=2.0)
            sk.wait(0.4)
        return tilt

    def hand_base(self):
        return self.to_base(self.sk.site(self.side))

    # the holster
    def draw(self):
        """The pole out of its holster into the upright hold (True when held)."""
        sk = self.sk
        if self.held():
            return True
        self._q_hold = None
        sk.tuck(keep=())
        b, _ = self._bodies()
        R = sk.d.xmat[b].reshape(3, 3)
        u = R[:, 2]
        p = sk.d.xpos[b] + self.GRIP_H * u
        base = sk.base()
        a = math.radians(self.PSI_DRAW) + base[2]
        appr = np.array([math.cos(a), math.sin(a), 0.0])
        pinch = np.cross(u, appr)
        pinch /= np.linalg.norm(pinch)
        appr = np.cross(pinch, u)
        q = quat_from_axes(appr, pinch)
        sk.reach(self.side, p - 0.06 * appr + 0.05 * u, q, tol=0.02, timeout=3.0)
        sk.reach(self.side, p, q, tol=0.006, timeout=3.0)
        if sk.grip(self.side, True) != "pole":
            sk.grip(self.side, False)
            return False
        sk.reach(self.side, p + 0.15 * u, q, tol=0.02, timeout=2.0)
        lifted = self.hand_base()
        for k in range(1, 5):
            f = k / 4
            self.hand(lifted + (self.CARRY - lifted) * f, self.PSI_DRAW + (self.PSI_CARRY - self.PSI_DRAW) * f, tol=0.02, timeout=2.0)
        self.hand(self.CARRY)
        return self.held()

    def stow(self):
        """Collapsed, the pole back into the holster (True when holstered)."""
        sk = self.sk
        belt = sk.c.belt
        self.extend(1.0)
        self.hand(self.CARRY, tol=0.02)
        mouth, Rb = belt.belt_world("pole")
        b, _ = self._bodies()
        hR = sk.d.site_xmat[sk.r.grasp_site[self.side]].reshape(3, 3)
        rel_p = hR.T @ (sk.d.xpos[b] - sk.site(self.side))
        base = sk.base()
        qd = self.q_base(self.PSI_DRAW)
        Rz = rot([0, 0, 1], base[2])
        hR_new = Rz @ quat_mat(qd)
        hand_new = mouth - hR_new @ rel_p
        hb_new = self.to_base(hand_new)
        start = self.hand_base()
        above = hb_new + np.array([0.0, 0.0, 0.15])
        for k in range(1, 5):
            f = k / 4
            self.hand(start + (above - start) * f, self.PSI_CARRY + (self.PSI_DRAW - self.PSI_CARRY) * f, tol=0.02, timeout=2.0)
        self.hand(hb_new, self.PSI_DRAW, tol=0.006, timeout=3.0)
        sk.grip(self.side, False)
        sk.wait(0.2)
        ok = belt.holstered("pole")
        sk.tuck()
        return ok

    # extension and placement
    def extend(self, length, timeout=12.0):
        c = self.sk.c
        r = c.tool("pole", action="extend", length_m=float(length))
        if not r.get("ok"):
            return False
        t0 = c.sim_time
        while c.sim_time - t0 < timeout:
            self.sk.run(10)
            if abs(c.belt.extension() - c.belt.ext_target) < 2e-3:
                break
        self.sk.wait(0.3)
        return True

    def length(self):
        from .mech import POLE_COLLAPSED
        return POLE_COLLAPSED + self.sk.c.belt.extension()

    def feature(self, what):
        belt = self.sk.c.belt
        return {"tip": belt.tip, "hook": belt.hook, "ring": belt.ring}[what]()

    def stance_for(self, target, yaw):
        """The base pose that puts the upright pole's axis (the hand at CARRY) under `target`, facing `yaw`."""
        c, s = math.cos(yaw), math.sin(yaw)
        fx, fy = self.CARRY[0], self.CARRY[1]
        return (float(target[0] - (c * fx - s * fy)), float(target[1] - (s * fx + c * fy)), float(yaw))

    def reach_up(self, target, what="tip", tol=0.02, tries=4):
        """The pole's `what` (tip, hook or the alarm's ring) to `target`: the pole upright, the robot shuffled under the
        point, the extension for the height, the hand for the last centimetres. The remaining distance (m)."""
        from .mech import POLE_COLLAPSED, POLE_MAX
        sk = self.sk
        tgt = np.asarray(target, float)
        self.upright()
        # shuffle the base so that the upright pole's axis passes through the target
        for _ in range(2):
            f = self.feature(what)
            d = tgt[:2] - f[:2]
            if float(np.linalg.norm(d)) <= 0.03:
                break
            b = sk.base()
            sk.stand_at(b[0] + d[0], b[1] + d[1], b[2], timeout=5.0)
        err = 9.9
        for _ in range(tries):
            f = self.feature(what)
            want = self.length() + (tgt[2] - f[2])
            L = min(POLE_MAX, max(POLE_COLLAPSED, want))
            if abs(L - self.length()) > 0.004:
                self.extend(L)
                self.upright(tries=2)
            f = self.feature(what)
            hb = self.hand_base()
            db = self.to_base(tgt) - self.to_base(f)
            db[:2] = np.clip(db[:2], -0.04, 0.04)
            nb = hb + db
            # a pole beyond 2.2 m is an inverted pendulum on a 5 N m wrist: the hand stays at its carry height
            zmax = self.HAND_Z[1] if self.length() < 2.2 else self.CARRY[2] + 0.02
            nb[2] = min(zmax, max(self.HAND_Z[0], nb[2]))
            self.hand(nb, tol=0.004, timeout=2.5, qb=self._q_hold)
            sk.wait(0.4)
            err = float(np.linalg.norm(self.feature(what) - tgt))
            if err < tol or not self.held():
                break
        return err if self.held() else 9.9

    def down(self):
        """Collapsed (the hold kept), then the hand back at the carry pose."""
        self.extend(1.0)
        self.hand(self.CARRY, tol=0.02, qb=self._q_hold)

    # gas and the alarm
    def sample(self):
        return self.sk.c.tool("gas", action="sample", source="pole")

    def hang(self, catch):
        """The alarm (on the pole's hook) onto the roof hook whose catch is at `catch`."""
        catch = np.asarray(catch, float)
        self.reach_up(catch - np.array([0.0, 0.0, 0.05]), "ring", tol=0.02)
        e = self.reach_up(catch, "ring", tol=0.012)
        r = self.sk.c.tool("pole", action="hang_detector")
        if r.get("ok"):
            hb = self.hand_base()
            self.hand(hb - np.array([0.0, 0.0, 0.10]), tol=0.02, qb=self._q_hold)
        return r, e

    def unhook(self):
        """The alarm off the roof hook back onto the pole's hook."""
        ring = self.sk.c.belt.ring()
        self.reach_up(ring - np.array([0.0, 0.0, 0.06]), "hook", tol=0.02)
        self.reach_up(ring - np.array([0.0, 0.0, 0.005]), "hook", tol=0.015)
        r = self.sk.c.tool("pole", action="unhook_detector")
        if r.get("ok"):
            hb = self.hand_base()
            self.hand(hb - np.array([0.0, 0.0, 0.10]), tol=0.02, qb=self._q_hold)
        return r


class Ejectors:
    """The compressed-air ejectors: off the rack in the right hand (a top grip on the handle), carried low, set down
    upright facing a cavity at the distance that aims the fixed 60-degree nozzle at the cavity's middle (on the face
    side: the robot works in the fresh air upstream), the hose coupled to the nearest outlet within reach of the hose,
    that outlet's ball valve opened."""

    CARRY = np.array([0.30, -0.18, 0.92])      # the hand in the robot's frame while carrying (the feet 12 cm up)
    REACH = np.array([0.32, -0.16])            # the hand's place (forward, left) for taking and setting down

    def __init__(self, sk, side="right"):
        self.sk = sk
        self.side = side
        self.pole = Pole(sk, side)               # its frame helpers

    @staticmethod
    def q_top():
        return quat_from_axes([0.0, 0.0, -1.0], [0.0, 1.0, 0.0])

    def hand(self, pb, tol=0.006, timeout=3.0):
        sk = self.sk
        q = self.q_top()
        sk.c.command({self.side + "_arm": {"pose": [float(v) for v in pb] + [float(v) for v in q], "frame": "base", "path": "line"}})
        t0 = sk.c.sim_time
        err = 1e9
        while sk.c.sim_time - t0 < timeout:
            sk.run(10)
            err = float(np.linalg.norm(sk.site(self.side) - self.pole.to_room(pb)))
            if err < tol and float(np.linalg.norm(sk.d.qvel[sk.r.arm_v[self.side]])) < 0.05:
                break
        return err

    def handle(self, name):
        from .equip import EJ_HANDLE_Z
        p, R = self.sk.c.ejectors[name].pose()
        return p + R @ np.array([0.0, 0.0, EJ_HANDLE_Z])

    def held(self, name):
        return self.sk.c.grips.holding(self.side) == name

    def _stance_for_hand(self, target_xy, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        fx, fy = self.REACH
        return (float(target_xy[0] - (c * fx - s * fy)), float(target_xy[1] - (s * fx + c * fy)), float(yaw))

    def take(self, name):
        sk = self.sk
        if self.held(name):
            return True
        h = self.handle(name)
        st = self._stance_for_hand(h[:2], math.pi / 2)              # facing the rack (the niche's back wall)
        sk.walk(*st)
        sk.stand_at(*st)
        hb = self.pole.to_base(h)
        self.hand(hb + np.array([0.0, 0.0, 0.10]), tol=0.02)
        self.hand(self.pole.to_base(self.handle(name)), tol=0.006)
        if sk.grip(self.side, True) != name:
            sk.grip(self.side, False)
            self.hand(hb + np.array([0.0, 0.0, 0.10]), tol=0.03)
            return False
        hb = self.pole.hand_base()
        self.hand(hb + np.array([0.0, 0.0, 0.10]), tol=0.02)
        self.hand(self.CARRY, tol=0.02)
        return self.held(name)

    def aim_point(self, cav):
        from . import site as S
        from .mech import EJ_ELEV, EJ_TUBE_Z
        z_t = S.HEADING_H + 0.4 * cav["height"]
        D = (z_t - EJ_TUBE_Z) / math.tan(EJ_ELEV)
        return D

    def place(self, name, cav):
        """Set the held ejector down facing cavity `cav` (x, y, height) from its face side; the ejector's pose."""
        sk = self.sk
        ej = sk.c.ejectors[name]
        D = self.aim_point(cav)
        y_e = float(np.clip(cav["y"], -0.3, 1.0))
        x_e = float(cav["x"]) + D + 0.22
        yaw = math.atan2(cav["y"] - y_e, cav["x"] - x_e)
        p, _ = ej.pose()
        off = self.pole.to_base(p)                                   # the ejector's origin in the robot's frame
        c, s = math.cos(yaw), math.sin(yaw)
        st = (x_e - (c * off[0] - s * off[1]), y_e - (s * off[0] + c * off[1]), yaw)
        sk.walk(*st, keep=(self.side,))
        sk.stand_at(*st)
        # down until the ejector's feet are on the floor
        for _ in range(3):
            p, _ = ej.pose()
            dz = p[2] - 0.004
            if dz < 0.006:
                break
            hb = self.pole.hand_base()
            self.hand(hb - np.array([0.0, 0.0, dz]), tol=0.01, timeout=3.0)
        sk.grip(self.side, False, settle=0.1)
        self.clear_away()
        return ej.pose()

    def clear_away(self, up=0.22, back=0.45):
        """After letting go of a part standing in front: the hand straight up clear of it (the wrist free), the robot a
        step back with the hand still up, then the arms tucked (tucking at once swings the forearm through the part)."""
        sk = self.sk
        hb = self.pole.hand_base()
        sk.reach_base(self.side, hb + np.array([-0.05, 0.0, up]), None, tol=0.03, timeout=2.5)
        b = sk.base()
        sk.stand_at(b[0] - back * math.cos(b[2]), b[1] - back * math.sin(b[2]), b[2], timeout=5.0)
        sk.tuck()

    def nearest_outlet(self, name):
        from .mech import EJ_HOSE_M
        p, _ = self.sk.c.ejectors[name].pose()
        best = None
        for o in self.sk.c.meta["air_outlets"]:
            dd = float(np.linalg.norm(np.asarray(o["nipple"][:2]) - p[:2]))
            if dd <= EJ_HOSE_M - 1.0 and (best is None or dd < best[0]):
                best = (dd, o)
        return None if best is None else best[1]

    def couple_and_open(self, name, outlet=None):
        """The hose onto the outlet's nipple (the hand at the nipple, palm forward), then its ball valve a quarter turn
        open."""
        sk = self.sk
        o = outlet or self.nearest_outlet(name)
        if o is None:
            return {"error": "no_outlet_in_reach"}
        nip = np.asarray(o["nipple"], float)
        c, s_ = math.cos(math.pi / 2), math.sin(math.pi / 2)
        fx, fy = 0.38, -0.08                         # palm forward at shoulder height: the arm's sweet spot
        st = (float(nip[0] - (c * fx - s_ * fy)), float(nip[1] - 0.08 - (s_ * fx + c * fy)), math.pi / 2)
        sk.back_off(0.3)
        sk.walk(*st)
        sk.stand_at(*st)
        q_front = quat_from_axes([1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
        pb = self.pole.to_base(nip + np.array([0.0, -0.08, 0.0]))
        sk.reach_base(self.side, pb, q_front, tol=0.03, timeout=7.0)
        r = sk.c.tool("ejector", action="couple", which=name, outlet=o["id"])
        sk.tuck()
        if not r.get("ok"):
            return r
        lever = o["lever"]
        ok = False
        for _ in range(3):
            p = sk.feature_world(lever)
            st = (float(p[0] - 0.08), float(p[1] - 0.38), math.pi / 2)
            sk.stand_at(*st)
            sk.drag_about(lever, lever, math.pi / 2 + 0.06, side=self.side, qb=q_front)
            if sk.c.fixtures.q(lever) >= math.pi / 2 - 0.12:
                ok = True
                break
        sk.tuck()
        return {"ok": ok, "outlet": o["id"], "valve": round(float(sk.c.fixtures.q(lever)), 3)}


class Duct:
    """Cause C: the duct end back onto the tee's outlet. From the walkway west of the coupling the right hand takes the
    ring's rim handle (palm forward), the robot steps along with it to square it in front of the seat, the hand carries it
    to just short of the seat, pushes it home and turns it 18 degrees about the axis (the handle going down) to lock it."""

    REACH = (0.34, -0.10)          # the hand at the handle in the robot's frame (forward, left)
    TWIST = math.radians(18)

    def __init__(self, sk, side="right"):
        self.sk = sk
        self.side = side

    def ring_pose(self):
        sk = self.sk
        b = sk.body_id("duct_ring")
        return sk.d.xpos[b].copy(), sk.d.xmat[b].reshape(3, 3).copy()

    def handle(self):
        from .equip import RING_HANDLE_XZ
        p, R = self.ring_pose()
        return p + R @ np.array([RING_HANDLE_XZ[0], 0.03, RING_HANDLE_XZ[1]])

    def reach_room(self, p, R, tol=0.004, timeout=4.0):
        sk = self.sk
        yaw = sk.base()[2]
        Rb = rot([0, 0, 1], -yaw) @ R
        return sk.reach_base(self.side, sk.to_base(p), mat_quat(Rb), tol=tol, timeout=timeout)

    def reconnect(self):
        sk = self.sk
        cpl = sk.c.coupling
        if cpl.locked:
            return True
        h = self.handle()
        st = (float(h[0] - self.REACH[0]), float(h[1] - self.REACH[1]), 0.0)
        sk.walk(*st)
        sk.stand_at(*st)
        q_front = quat_from_axes([1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
        hb = sk.to_base(h)
        sk.reach_base(self.side, hb + np.array([-0.08, 0.0, 0.0]), q_front, tol=0.02, timeout=5.0)
        sk.reach_base(self.side, sk.to_base(self.handle()), q_front, tol=0.006, timeout=4.0)
        if sk.grip(self.side, True) != "duct_ring":
            sk.grip(self.side, False)
            return False
        # the hand's pose in the ring's frame, fixed while held
        p, R = self.ring_pose()
        hp = sk.site(self.side)
        hR = sk.d.site_xmat[sk.r.grasp_site[self.side]].reshape(3, 3)
        rel_p = R.T @ (hp - p)
        rel_R = R.T @ hR
        seat = cpl.seat.copy()

        def ring_to(P, Rr, tol=0.004, timeout=3.0):
            return self.reach_room(P + Rr @ rel_p, Rr @ rel_R, tol=tol, timeout=timeout)

        # the robot steps along the axis with the ring in hand (the hand holds its place in the robot's frame)
        b = sk.base()
        sk.stand_at(b[0], b[1] - (p[1] - seat[1]), b[2], timeout=6.0)
        # square to the seat 6 cm out along the axis, then home, then the twist
        p0, R0 = self.ring_pose()
        pre = seat + np.array([0.0, 0.06, 0.0])
        a0 = math.asin(max(-1.0, min(1.0, -float(R0[2, 1]))))
        for k in range(1, 4):
            f = k / 3
            ring_to(p0 + (pre - p0) * f, rot([1, 0, 0], -a0 * (1 - f)), tol=0.008, timeout=2.5)
        ring_to(pre, np.eye(3), tol=0.003, timeout=3.0)
        ring_to(seat, np.eye(3), tol=0.002, timeout=3.0)
        sk.wait(0.3)
        for k in range(1, 5):
            ring_to(seat, rot([0, 1, 0], -self.TWIST * k / 4), tol=0.004, timeout=2.0)
            if cpl.locked:
                break
        sk.wait(0.3)
        ok = cpl.locked
        sk.grip(self.side, False, settle=0.1)
        sk.reach_base(self.side, sk.to_base(sk.site(self.side)) + np.array([-0.15, 0.0, 0.05]), None, tol=0.03, timeout=2.0)
        b = sk.base()
        sk.stand_at(b[0] - 0.40 * math.cos(b[2]), b[1] - 0.40 * math.sin(b[2]), b[2], timeout=5.0)
        sk.tuck()
        return ok

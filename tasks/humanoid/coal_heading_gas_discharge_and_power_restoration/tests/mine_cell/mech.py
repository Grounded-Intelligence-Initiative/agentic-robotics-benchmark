"""The mine cell's mechanisms (cell internals): the rules of everything a hand operates (meta["fixtures"]: push buttons,
isolator handles with their lockout flaps, the starter's mode knob, the valves' handwheels, the doors' pull levers,
the compressed-air outlets' ball valves), the doors' automation and interlock, the duct's quick coupling (cause C),
the robot's belt tools (the telescopic sampling pole, the portable alarm), the compressed-air ejector.

The grip rule is grips.Grips (house_cleaning's): a fixture's moving part is held at a point and turns about its joint
in the hand (it slips at 60 N); a tool or a loose part is held rigidly (30 N, 5 N m; 12 N m for a bar).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .grips import Grips
from . import site as S

TICK = 0.01
BUTTON_PRESSED = 0.003            # m of travel that counts as a press
HANDLE_SNAP = 0.30                # rad: a handle let go this close to a detent clicks into it
FLAP_DOWN = 0.25                  # rad: a flap below this covers the handle's root
DOOR_OPEN_S, DOOR_CLOSE_S, DOOR_HOLD_S = 4.0, 4.0, 6.0
DOOR_ZONE = 1.3                   # m either side of a door wall: the doorway's presence sensor
SWING_MARGIN = 0.35               # m: the safety sensor's field round a leaf's swing (the robot's half-width and more)
POLE_COLLAPSED, POLE_MAX = 1.0, 2.5
POLE_RATE = 0.25                  # m/s of the pole's motorised extension
HOOK_CATCH = 0.025                # m: a ring this close to a hook's catch point transfers
ATTACH_REACH = 0.08               # m: the alarm's ring this close to the pole's hook attaches when asked
EJ_HOSE_M = 30.0                  # the ejector's hose
EJ_AIM_FULL, EJ_AIM_ZERO = math.radians(15), math.radians(45)
EJ_DIST_FULL, EJ_DIST_ZERO = 2.5, 5.0
EJ_BOOST = 9e-3                   # 1/s added to a cavity's exchange by a well-placed ejector at full air
EJ_ELEV = math.radians(60)        # the nozzle's fixed elevation on its stand
EJ_TUBE_Z = 0.66                  # the nozzle's height above the tripod's feet (equip.EJ_TUBE_Z)
RING_LAT, RING_ANG, RING_TWIST, RING_AXIAL = 0.010, math.radians(3), math.radians(15), 0.012
RING_DROOP_OFF, RING_DROOP_DEG = (0.0, 0.25, -0.08), 6.0      # the unhooked ring hanging from the duct
RING_SOLREF_SEAT, RING_SOLREF_HANG = (0.004, 1.0), (0.08, 0.7)
RING_KEEP = 4.0                    # an engaged ring stays on the spigot within RING_KEEP x the engagement tolerances


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(-1))
    return q


def _mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


class Fixtures:
    """Buttons (press edges), handles (detents, lockout), the knob (detents), handwheels (turns), pull levers (door
    requests), ball valves (open fraction); the events go to `events`."""

    def __init__(self, m, d, meta, grips: Grips, events):
        self.m, self.d, self.meta, self.g, self.events = m, d, meta, grips, events
        J, E = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_EQUALITY
        self.fx = meta["fixtures"]
        self.qadr = {n: int(m.jnt_qposadr[mujoco.mj_name2id(m, J, f["joint"])]) for n, f in self.fx.items()}
        self.vadr = {n: int(m.jnt_dofadr[mujoco.mj_name2id(m, J, f["joint"])]) for n, f in self.fx.items()}
        self.lock = {n: mujoco.mj_name2id(m, E, "lock_" + f["joint"]) for n, f in self.fx.items()
                     if f["type"] in ("handle", "flap", "knob", "wheel", "ball_valve")}
        self.lock_q = {}
        self.btn_down = {n: False for n, f in self.fx.items() if f["type"] == "button"}
        self.pressed = []                                    # (switch, role) pressed since the last mine tick
        self.lever_tripped = {n: False for n, f in self.fx.items() if f["type"] == "pull_lever"}
        self.door_requests = []

    def q(self, name):
        return float(self.d.qpos[self.qadr[name]])

    def held(self, name):
        body = self.fx[name]["body"]
        return any(st["obj"] == body for st in self.g.state.values())

    def _set_lock(self, name, on, value=None):
        """Hold the joint (a detent, a friction brake, the lockout) at `value` (default: where it stands now)."""
        eq = self.lock.get(name, -1)
        if eq < 0:
            return
        if on:
            v = self.q(name) if value is None else float(value)
            if not self.d.eq_active[eq] or abs(self.lock_q.get(name, 1e9) - v) > 1e-9:
                self.m.eq_data[eq, :5] = [v, 0, 0, 0, 0]
                self.lock_q[name] = v
                self.d.eq_active[eq] = 1
        elif self.d.eq_active[eq]:
            self.d.eq_active[eq] = 0
            self.lock_q.pop(name, None)

    def handle_on(self, name):
        return self.q(name) >= math.pi / 2 - 0.20

    def flap_down(self, name):
        return self.q(name) <= FLAP_DOWN

    def tick(self, t):
        for n, f in self.fx.items():
            ty = f["type"]
            if ty == "button":
                down = self.q(n) >= BUTTON_PRESSED
                if down and not self.btn_down[n]:
                    self.pressed.append((f["switch"], f["role"]))
                    self.events.append(("press", f["switch"], f["role"], round(t, 2)))
                self.btn_down[n] = down
            elif ty == "handle":
                flap = n.replace("hdl_", "flap_")
                lockout = flap in self.fx and self.flap_down(flap) and self.q(n) <= 0.12
                if lockout:
                    self._set_lock(n, True, 0.0)              # the flap covers the handle's root: it cannot leave OFF
                elif self.held(n):
                    self._set_lock(n, False)
                else:
                    v = self.q(n)
                    for det in f["detent"]:
                        if abs(v - det) <= HANDLE_SNAP:
                            v = det
                    self._set_lock(n, True, v)
            elif ty == "knob":
                if self.held(n):
                    self._set_lock(n, False)
                else:
                    v = self.q(n)
                    for det in f["positions"].values():
                        if abs(v - det) <= 0.45:
                            v = det
                    self._set_lock(n, True, v)
            elif ty in ("flap", "wheel", "ball_valve"):
                if self.held(n):
                    self._set_lock(n, False)
                else:
                    self._set_lock(n, True, self.lock_q.get(n) if self.lock_q.get(n) is not None and
                                   abs(self.lock_q[n] - self.q(n)) < 0.02 else None)
            elif ty == "pull_lever":
                tr = self.q(n) >= f["trip_angle"]
                if tr and not self.lever_tripped[n]:
                    self.door_requests.append((f["door"], round(t, 2)))
                    self.events.append(("door_request", f["door"], n, round(t, 2)))
                self.lever_tripped[n] = tr

    def take_pressed(self):
        out, self.pressed = self.pressed, []
        return out

    def handles_state(self):
        """{switch name: isolator on?} for the mine model (the starter's two handles as starter_main / starter_stby)."""
        out = {}
        for n, f in self.fx.items():
            if f["type"] == "handle":
                out[f["switch"]] = self.handle_on(n)
        return out

    def flaps_state(self):
        return {f["switch"]: self.flap_down(n) for n, f in self.fx.items() if f["type"] == "flap"}

    def wheel_turns(self):
        out = {}
        for n, f in self.fx.items():
            if f["type"] == "wheel":
                out[f["valve"]] = self.q(n) / (2 * math.pi)
        return out

    def knob_auto(self):
        for n, f in self.fx.items():
            if f["type"] == "knob":
                return self.q(n) <= math.pi / 4
        return True

    def ball_valves(self):
        return {n: self.q(n) / (math.pi / 2) for n, f in self.fx.items() if f["type"] == "ball_valve"}


class Doors:
    """The crosscut's two automatic doors: a pull lever on either side asks its door to open; a door opens only while
    the other one is closed (the interlock), stays open while someone is in its doorway and closes DOOR_HOLD_S after.
    Each door's safety sensor watches its leaf's swing (the quarter disc the leaf sweeps on the intake side of its
    wall, widened by SWING_MARGIN): while the robot is in it, an opening door waits, an open door stays open and a
    closing door opens again (a leaf never runs into the robot)."""

    def __init__(self, m, d, meta):
        self.m, self.d = m, d
        J = mujoco.mjtObj.mjOBJ_JOINT
        self.doors = meta["doors"]
        self.qadr = {k: int(m.jnt_qposadr[mujoco.mj_name2id(m, J, v["joint"])]) for k, v in self.doors.items()}
        self.vadr = {k: int(m.jnt_dofadr[mujoco.mj_name2id(m, J, v["joint"])]) for k, v in self.doors.items()}
        self.state = {k: "closed" for k in self.doors}
        self.since = {k: 0.0 for k in self.doors}
        self.open_q = math.radians(90)
        self.log = []
        self.both_open_s = 0.0

    def q(self, k):
        return float(self.d.qpos[self.qadr[k]])

    def moving(self):
        return any(st in ("opening", "closing") for st in self.state.values())

    def in_swing(self, k, robot_xy):
        """The robot's base within door k's swing (the leaf turns about its hinge on the north jamb, from across the
        doorway to along the jamb's line on the intake side)."""
        hx = self.doors[k]["x"] - S.DOOR_WALL_T / 2 - 0.02
        hy = S.DOOR_OPEN_W / 2 - 0.02
        leaf = S.DOOR_OPEN_W - 0.06
        x, y = robot_xy
        return x < hx + SWING_MARGIN and y < hy + SWING_MARGIN and math.hypot(x - hx, y - hy) < leaf + SWING_MARGIN

    def tick(self, t, requests, robot_xy):
        for door, _ in requests:
            other = "door2" if door == "door1" else "door1"
            if self.state[door] in ("closed", "closing") and self.q(other) < 0.05 and self.state[other] == "closed":
                self.state[door] = "opening"
                self.since[door] = t
                self.log.append((round(t, 2), door, "open"))
        x, y = robot_xy
        for k, v in self.doors.items():
            st = self.state[k]
            in_way = self.in_swing(k, robot_xy)
            present = (abs(x - v["x"]) <= DOOR_ZONE and abs(y) <= S.CROSSCUT_W / 2) or in_way
            q = self.q(k)
            if st == "opening":
                if not in_way:                           # the safety sensor: the leaf waits while the robot is in its way
                    q = min(self.open_q, q + self.open_q * TICK / DOOR_OPEN_S)
                if q >= self.open_q - 1e-6:
                    self.state[k] = "open"
                    self.since[k] = t
            elif st == "open":
                if present:
                    self.since[k] = t
                elif t - self.since[k] >= DOOR_HOLD_S:
                    self.state[k] = "closing"
            elif st == "closing":
                if present:
                    self.state[k] = "opening"
                else:
                    q = max(0.0, q - self.open_q * TICK / DOOR_CLOSE_S)
                    if q <= 1e-6:
                        self.state[k] = "closed"
            self.d.qpos[self.qadr[k]] = q
            self.d.qvel[self.vadr[k]] = 0.0
        if self.q("door1") > 0.05 and self.q("door2") > 0.05:
            self.both_open_s += TICK


class Coupling:
    """The duct's quick coupling at the tee's outlet (cause C: the duct end has come off and hangs from the duct just
    past the outlet, its ring drooping). Held by the crown handle, the ring engages when its face is within RING_LAT of
    the seat and its axis within RING_ANG; turned RING_TWIST about the axis while engaged, it locks (the seat weld holds
    it); a locked ring cannot be pulled off. Let go unlocked, the ring swings back to hanging from the duct."""

    def __init__(self, m, d, meta, grips: Grips, events, coupled: bool):
        self.m, self.d, self.g, self.events = m, d, grips, events
        B, E = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_EQUALITY
        self.body = mujoco.mj_name2id(m, B, "duct_ring")
        self.eq = mujoco.mj_name2id(m, E, "seat_duct_ring")
        self.seat = np.asarray(meta["coupling"]["seat_world"], float)
        self.locked = bool(coupled)
        self.engaged_at = None
        self.adr = int(m.jnt_qposadr[m.body_jntadr[self.body]])
        a = math.radians(RING_DROOP_DEG)
        self.droop_p = self.seat + np.array(RING_DROOP_OFF)
        self.droop_q = np.array([math.cos(-a / 2), math.sin(-a / 2), 0.0, 0.0])       # its axis tipped down-north
        if coupled:
            self._place(self.seat, [1.0, 0.0, 0.0, 0.0])
            self._weld(self.seat, [1.0, 0.0, 0.0, 0.0], RING_SOLREF_SEAT)
        else:
            self._place(self.droop_p, self.droop_q)
            self._weld(self.droop_p, self.droop_q, RING_SOLREF_HANG)
        grips.on_engage.append(self._taken)
        grips.on_release.append(self._let_go)

    def _place(self, p, q):
        self.d.qpos[self.adr:self.adr + 3] = p
        self.d.qpos[self.adr + 3:self.adr + 7] = q
        self.d.qvel[self.m.body_dofadr[self.body]:self.m.body_dofadr[self.body] + 6] = 0.0

    def _weld(self, p, q, solref):
        self.m.eq_data[self.eq, 0:3] = 0.0
        self.m.eq_data[self.eq, 3:6] = p
        self.m.eq_data[self.eq, 6:10] = q
        self.m.eq_data[self.eq, 10] = 1.0
        self.m.eq_solref[self.eq] = solref
        self.d.eq_active[self.eq] = 1

    def _taken(self, side, name, t):
        if name == "duct_ring" and not self.locked:
            self.d.eq_active[self.eq] = 0                  # off the duct's hang: in the hand

    def _let_go(self, side, name, t, why=None):
        if name == "duct_ring" and not self.locked and not self.held_by():
            self.engaged_at = None
            self._weld(self.droop_p, self.droop_q, RING_SOLREF_HANG)     # it swings back to hanging from the duct

    def held_by(self):
        return [s for s, st in self.g.state.items() if st["obj"] == "duct_ring"]

    def _carry_weight(self, on):
        """The duct's suspension chain carries the ring's weight while it is guided by hand."""
        mg = float(self.m.body_subtreemass[self.body]) * 9.81
        self.d.xfrc_applied[self.body, :] = 0.0
        if on:
            self.d.xfrc_applied[self.body, 2] = mg

    def pose_error(self):
        """(lateral offset m, axis angle rad, axial offset m, twist rad) of the ring against the seat."""
        p = self.d.xpos[self.body]
        R = self.d.xmat[self.body].reshape(3, 3)
        ax = R[:, 1]
        lat = float(np.linalg.norm((p - self.seat) - float((p - self.seat) @ ax) * ax))
        axial = float((p - self.seat) @ np.array([0.0, 1.0, 0.0]))
        ang = math.acos(max(-1.0, min(1.0, float(ax[1]))))
        twist = math.atan2(R[2, 0], R[0, 0])
        return lat, ang, axial, twist

    def tick(self, t):
        if self.locked:
            self._carry_weight(False)
            return
        self._carry_weight(bool(self.held_by()))
        lat, ang, axial, twist = self.pose_error()
        k = 1.0 if self.engaged_at is None else RING_KEEP          # once on the spigot, the spigot keeps it square
        if self.held_by() and lat <= RING_LAT * k and ang <= RING_ANG * k and abs(axial) <= RING_AXIAL * k:
            if self.engaged_at is None:
                self.engaged_at = twist
                self.events.append(("ring_engaged", round(t, 2)))
            elif abs(twist - self.engaged_at) >= RING_TWIST:
                self.locked = True
                p = self.d.xpos[self.body].copy()
                q = np.zeros(4)
                mujoco.mju_mat2Quat(q, self.d.xmat[self.body])
                self._weld(p, q, RING_SOLREF_SEAT)
                self.events.append(("ring_locked", round(t, 2)))
        else:
            self.engaged_at = None


class Belt:
    """The robot's belt tools: the telescopic sampling pole (holstered upright on the right hip) and the portable
    methane alarm (in its pouch on the left hip), their holster welds, the pole's motorised extension and its hook, the
    alarm's transfers between the hand, the pole's hook, the mixing point's roof hook and the pouch."""

    def __init__(self, m, d, meta, grips: Grips, events):
        self.m, self.d, self.g, self.events = m, d, grips, events
        B, E, J, Sx = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_EQUALITY, mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_SITE
        self.rec = meta["tools"]
        self.body = {n: mujoco.mj_name2id(m, B, n) for n in self.rec}
        self.holster = {n: mujoco.mj_name2id(m, E, r["holster_eq"]) for n, r in self.rec.items()}
        self.belt = {n: mujoco.mj_name2id(m, B, r["belt_body"]) for n, r in self.rec.items()}
        self.ext_adr = [int(m.jnt_qposadr[mujoco.mj_name2id(m, J, n)]) for n in ("pole_ext_mid", "pole_ext")]
        self.ext_dof = [int(m.jnt_dofadr[mujoco.mj_name2id(m, J, n)]) for n in ("pole_ext_mid", "pole_ext")]
        self.tip_site = mujoco.mj_name2id(m, Sx, "pole_tip")
        self.hook_site = mujoco.mj_name2id(m, Sx, "pole_hook")
        self.ring_site = mujoco.mj_name2id(m, Sx, "detector_ring")
        self.eq_on_pole = mujoco.mj_name2id(m, E, "detector_on_pole")
        self.eq_on_hook = mujoco.mj_name2id(m, E, "detector_on_hook")
        self.hook_M = np.asarray(meta["hook_M"]["catch_world"], float)
        self.ext_target = 0.0
        self.det_where = "pouch"
        sub = {n: Grips._subtree(m, self.body[n]) for n in self.rec}
        self.geoms = {n: [g for g in range(m.ngeom) if m.geom_bodyid[g] in sub[n]
                          and (m.geom_contype[g] or m.geom_conaffinity[g])] for n in self.rec}
        self.saved = {n: (m.geom_contype[gs].copy(), m.geom_conaffinity[gs].copy()) for n, gs in self.geoms.items()}
        grips.on_engage.append(self._taken)
        grips.on_release.append(self._let_go)

    # holsters
    def belt_world(self, n):
        bb = self.belt[n]
        Rb = self.d.xmat[bb].reshape(3, 3)
        return self.d.xpos[bb] + Rb @ np.asarray(self.rec[n]["belt"], float), Rb

    def holster_all(self):
        """The pole into its holster, the portable alarm hanging on the pole's hook (where the inspector carries it)."""
        self._holster("pole")
        mujoco.mj_kinematics(self.m, self.d)
        b = self.body["detector"]
        a = self.m.jnt_qposadr[self.m.body_jntadr[b]]
        inner = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "pole_inner")
        Ri = self.d.xmat[inner].reshape(3, 3)
        # the alarm upright under the hook, its ring on the hook's catch
        ring_local = np.array([0.0, 0.0, 0.08])
        self.d.qpos[a:a + 3] = self.hook() - Ri @ ring_local
        self.d.qpos[a + 3:a + 7] = _quat(Ri)
        self.d.qvel[self.m.body_dofadr[b]:self.m.body_dofadr[b] + 6] = 0.0
        mujoco.mj_kinematics(self.m, self.d)
        self._weld_to(self.eq_on_pole, inner, b)
        self.d.eq_active[self.holster["detector"]] = 0
        gs = self.geoms["detector"]
        self.m.geom_contype[gs] = 0
        self.m.geom_conaffinity[gs] = 0
        self.det_where = "pole"

    def _holster(self, n):
        eq = self.holster[n]
        b = self.body[n]
        p, Rb = self.belt_world(n)
        a = self.m.jnt_qposadr[self.m.body_jntadr[b]]
        self.d.qpos[a:a + 3] = p
        self.d.qpos[a + 3:a + 7] = _quat(Rb)
        self.d.qvel[self.m.body_dofadr[b]:self.m.body_dofadr[b] + 6] = 0.0
        self.m.eq_data[eq, 0:3] = 0.0
        self.m.eq_data[eq, 3:6] = self.rec[n]["belt"]
        self.m.eq_data[eq, 6:10] = [1.0, 0.0, 0.0, 0.0]
        self.m.eq_data[eq, 10] = 1.0
        self.d.eq_active[eq] = 1
        gs = self.geoms[n]
        self.m.geom_contype[gs] = 0
        self.m.geom_conaffinity[gs] = 0

    def _release_holster(self, n):
        if self.d.eq_active[self.holster[n]]:
            self.d.eq_active[self.holster[n]] = 0
            if self.held_side(n) is not None:
                self.g._set_held(n, True)            # in the hand: part of the hand (it does not touch the robot)
            else:
                ct, ca = self.saved[n]
                self.m.geom_contype[self.geoms[n]] = ct
                self.m.geom_conaffinity[self.geoms[n]] = ca

    def holstered(self, n):
        return bool(self.d.eq_active[self.holster[n]])

    def _taken(self, side, name, t):
        if name in self.holster:
            self._release_holster(name)
            if name == "detector":
                if self.d.eq_active[self.eq_on_pole] or self.d.eq_active[self.eq_on_hook]:
                    self.d.eq_active[self.eq_on_pole] = 0
                    self.d.eq_active[self.eq_on_hook] = 0
                self.det_where = "hand"

    def _let_go(self, side, name, t, why):
        if name not in self.holster:
            return
        b = self.body[name]
        hp, Rb = self.belt_world(name)
        R = self.d.xmat[b].reshape(3, 3)
        if float(np.linalg.norm(self.d.xpos[b] - hp)) <= 0.03 and float(R[:, 2] @ Rb[:, 2]) >= math.cos(math.radians(20)):
            self._holster(name)
            if name == "detector":
                self.det_where = "pouch"
            self.events.append(("holstered", name, round(t, 2)))
        elif name == "detector" and self.det_where == "hand":
            self.det_where = "loose"

    def held_side(self, name):
        for side, st in self.g.state.items():
            if st["obj"] == name:
                return side
        return None

    # the pole
    def extension(self):
        return float(sum(self.d.qpos[a] for a in self.ext_adr))

    def tip(self):
        return self.d.site_xpos[self.tip_site].copy()

    def hook(self):
        return self.d.site_xpos[self.hook_site].copy()

    def ring(self):
        return self.d.site_xpos[self.ring_site].copy()

    def _weld_to(self, eq, b1, b2):
        """Weld eq: body2 (the alarm) at its present pose in body1's frame (body1 0 = the world)."""
        m, d = self.m, self.d
        R1 = d.xmat[b1].reshape(3, 3) if b1 > 0 else np.eye(3)
        p1 = d.xpos[b1] if b1 > 0 else np.zeros(3)
        R2 = d.xmat[b2].reshape(3, 3)
        relp = R1.T @ (d.xpos[b2] - p1)
        relR = R1.T @ R2
        m.eq_data[eq, 0:3] = 0.0
        m.eq_data[eq, 3:6] = relp
        m.eq_data[eq, 6:10] = _quat(relR)
        m.eq_data[eq, 10] = 1.0
        d.eq_active[eq] = 1

    def attach_detector(self, t):
        """The alarm (held in a hand) onto the pole's hook (its ring within ATTACH_REACH of the hook)."""
        if self.held_side("pole") is None:
            return {"error": "pole_not_held"}
        side = self.held_side("detector")
        if side is None:
            return {"error": "detector_not_held"}
        if float(np.linalg.norm(self.ring() - self.hook())) > ATTACH_REACH:
            return {"error": "too_far", "distance_m": round(float(np.linalg.norm(self.ring() - self.hook())), 3)}
        self.g._release(side, t, "to_pole")
        inner = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "pole_inner")
        self._weld_to(self.eq_on_pole, inner, self.body["detector"])
        self.det_where = "pole"
        self.events.append(("detector_on_pole", round(t, 2)))
        return {"ok": True}

    def hang_detector(self, t):
        """The alarm from the pole's hook onto the mixing point's roof hook (its ring within HOOK_CATCH of the catch)."""
        if self.det_where != "pole":
            return {"error": "detector_not_on_pole"}
        dist = float(np.linalg.norm(self.ring() - self.hook_M))
        if dist > HOOK_CATCH:
            return {"error": "not_at_hook", "distance_m": round(dist, 3)}
        self.d.eq_active[self.eq_on_pole] = 0
        self._weld_to(self.eq_on_hook, 0, self.body["detector"])
        self.det_where = "hook_M"
        gs = self.geoms["detector"]
        self.m.geom_contype[gs] = 0
        self.m.geom_conaffinity[gs] = 0
        self.events.append(("detector_hung", round(t, 2)))
        return {"ok": True}

    def unhook_detector(self, t):
        """The alarm from the roof hook back onto the pole's hook (the pole's hook within HOOK_CATCH of its ring)."""
        if self.det_where != "hook_M":
            return {"error": "detector_not_hung"}
        if self.held_side("pole") is None:
            return {"error": "pole_not_held"}
        dist = float(np.linalg.norm(self.ring() - self.hook()))
        if dist > HOOK_CATCH * 2:
            return {"error": "not_at_detector", "distance_m": round(dist, 3)}
        self.d.eq_active[self.eq_on_hook] = 0
        inner = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "pole_inner")
        self._weld_to(self.eq_on_pole, inner, self.body["detector"])
        self.det_where = "pole"
        self.events.append(("detector_unhooked", round(t, 2)))
        return {"ok": True}

    def detector_pos(self):
        return self.d.xpos[self.body["detector"]].copy()

    def tick(self, t):
        cur = self.extension()
        if abs(cur - self.ext_target) > 1e-4:
            step = POLE_RATE * TICK
            cur = cur + max(-step, min(step, self.ext_target - cur))
        for a, v in zip(self.ext_adr, self.ext_dof):          # both slides out equally
            self.d.qpos[a] = cur / 2
            self.d.qvel[v] = 0.0


class Ejector:
    """The compressed-air ejector: carried by its handle, set down upright under a cavity (its nozzle on its stand at a
    fixed elevation, pointing where its body faces), its hose coupled to an outlet's nipple (the hand at the nipple when
    asked) and that outlet's ball valve opened: it then blows into the cavity it points at, the stronger the better it
    is aimed and the closer it stands."""

    def __init__(self, m, d, meta, grips: Grips, events, name="ejector"):
        self.m, self.d, self.g, self.events = m, d, grips, events
        B = mujoco.mjtObj.mjOBJ_BODY
        self.name = name
        self.body = mujoco.mj_name2id(m, B, name)
        self.eq = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "seat_" + name)
        self.adr = int(m.jnt_qposadr[m.body_jntadr[self.body]])
        self.outlets = meta["air_outlets"]
        self.cavities = meta["site"]["cavities"]
        self.coupled_to = None
        self.rack = np.asarray(meta["ejectors"][name]["rack"], float)
        self.d.eq_active[self.eq] = 0
        self._park()
        grips.on_engage.append(self._taken)

    def _park(self):
        self.d.qpos[self.adr:self.adr + 3] = self.rack
        self.d.qpos[self.adr + 3:self.adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.m.eq_data[self.eq, 0:3] = 0.0
        self.m.eq_data[self.eq, 3:6] = self.rack
        self.m.eq_data[self.eq, 6:10] = [1.0, 0.0, 0.0, 0.0]
        self.m.eq_data[self.eq, 10] = 1.0
        self.d.eq_active[self.eq] = 1                         # on its rack hooks until taken

    def _taken(self, side, name, t):
        if name == self.name and self.d.eq_active[self.eq]:
            self.d.eq_active[self.eq] = 0

    def pose(self):
        return self.d.xpos[self.body].copy(), self.d.xmat[self.body].reshape(3, 3).copy()

    def nozzle(self):
        p, R = self.pose()
        n = R @ np.array([0.0, math.cos(EJ_ELEV), math.sin(EJ_ELEV)])
        return p + R @ np.array([0.0, 0.22, EJ_TUBE_Z]), n

    def couple(self, hand_pos, outlet_id, t):
        rec = next((o for o in self.outlets if o["id"] == outlet_id), None)
        if rec is None:
            return {"error": "no_such_outlet"}
        if float(np.linalg.norm(np.asarray(hand_pos) - np.asarray(rec["nipple"]))) > 0.25:
            return {"error": "hand_not_at_nipple"}
        p, _ = self.pose()
        if float(np.linalg.norm(p[:2] - np.asarray(rec["nipple"][:2]))) > EJ_HOSE_M:
            return {"error": "hose_too_short"}
        self.coupled_to = outlet_id
        self.events.append(("ejector_coupled", self.name, outlet_id, round(t, 2)))
        return {"ok": True, "outlet": outlet_id}

    def boost(self, valves_open):
        """Per cavity: the extra exchange rate (1/s) the ejector gives it now."""
        out = {c["id"]: 0.0 for c in self.cavities}
        if self.coupled_to is None or any(st["obj"] == self.name for st in self.g.state.values()):
            return out
        rec = next(o for o in self.outlets if o["id"] == self.coupled_to)
        air = float(np.clip(valves_open.get(rec["lever"], 0.0), 0.0, 1.0))
        if air <= 0.05:
            return out
        p, R = self.pose()
        if R[2, 2] < math.cos(math.radians(20)) or p[2] > 0.10:      # not standing upright on the floor
            return out
        if float(np.linalg.norm(p[:2] - np.asarray(rec["nipple"][:2]))) > EJ_HOSE_M:
            return out
        tip, n = self.nozzle()
        for c in self.cavities:
            tgt = np.array([c["x"], c["y"], S.HEADING_H + 0.4 * c["height"]])
            v = tgt - tip
            ang = math.acos(max(-1.0, min(1.0, float(v @ n) / max(1e-6, float(np.linalg.norm(v))))))
            aim = float(np.clip((EJ_AIM_ZERO - ang) / (EJ_AIM_ZERO - EJ_AIM_FULL), 0.0, 1.0))
            dist = float(np.linalg.norm(tgt[:2] - tip[:2]))
            dk = float(np.clip((EJ_DIST_ZERO - dist) / (EJ_DIST_ZERO - EJ_DIST_FULL), 0.0, 1.0))
            out[c["id"]] = EJ_BOOST * air * aim * dk
        return out

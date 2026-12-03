"""The district's equipment (cell internals): the auxiliary fan station (two contra-rotating fans, the regulating tee
with its two handwheel valves, the duct's quick coupling, the dual-power dual-fan starter, the monitoring outstation),
the substation's high-voltage cabinets, the crosscut's two interlocked doors, the switchgear (one builder for every
switch: enclosure, nameplate, display, buttons, isolator handle, lockout flap), the belt, the bridge conveyor and the
roadheader at the face, the pumps, the methane sensors, the water barriers and curtains, the compressed-air outlets,
the boards. Every part a hand operates is its own body with a joint (meta["fixtures"]); mech.py gives them their
rules. Sizes follow the real equipment's (cell manual).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from . import meshes as M
from . import site as S
from . import textures as T

J = mujoco.mjtJoint


def _q(yaw):
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def _rz(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rot(axis, ang):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def _quat_of(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(-1))
    return [float(v) for v in q]


def _board(B, body, key, lines, w, h, pos, facing, **kw):
    """A board / sign texture on a thin plate."""
    img = T.board(lines, int(512 * w / max(w, h) * 1.6), int(512 * h / max(w, h) * 1.6), seed=len(key), **kw)
    mat = B.bank.image(key, img, 0.75)
    B.vis(body, "brd_" + key, M.panel(w, h, 0.012, facing), mat, pos=pos)


# ------------------------------------------------------------------------------------------------ fixtures' bookkeeping
def _fixture(meta, name, ftype, body, joint, **kw):
    rec = {"type": ftype, "body": body, "joint": joint}
    rec.update(kw)
    meta["fixtures"][name] = rec
    return rec


# ------------------------------------------------------------------------------------------------ the switch builder
SWITCH_SIZE = {"QBZ": (0.74, 0.56, 0.66), "KBZ": (0.84, 0.64, 0.74), "ZBZ": (0.60, 0.46, 0.56), "PJG": (0.92, 1.05, 1.80),
               "STARTER": (1.05, 0.66, 1.00)}
SKID_H = {"QBZ": 0.50, "KBZ": 0.46, "ZBZ": 0.62, "PJG": 0.0, "STARTER": 0.30}
DISPLAY_STATES = {
    "switch": {"off": ["OPEN", "Ready"], "on": ["CLOSED", "Running"], "lock_fan": ["FAN INTERLOCK", "No fan"],
               "lock_ch4": ["CH4 INTERLOCK", "Methane lock"], "no_supply": ["NO SUPPLY", ""], "dark": None},
    "pjg": {"off": ["HV OPEN", ""], "on": ["HV CLOSED", ""], "dark": None},
}


def display_materials(B, kind):
    """The display's state materials (backlit LCD images; "dark" = unpowered glass)."""
    out = {}
    for st, lines in DISPLAY_STATES[kind].items():
        img = T.lcd(lines or [""], 384, 160, on=lines is not None)
        out[st] = B.bank.image("lcd_%s_%s" % (kind, st), img, 0.2, emission=0.0 if lines is None else 0.55)
    return out


def add_switch(B, meta, name, kind, pos, yaw, title, model_line, initial="off"):
    """One switch: its flameproof enclosure on a skid (static, merged), its nameplate and title board, its display (a
    switchable geom), its two push buttons (CLOSE / OPEN: slide joints), its isolator handle on the right side (a hinge:
    0 = OFF, +pi/2 = ON) and its red lockout flap above the handle (a hinge: 0 = down, locking the handle at OFF;
    it swings up to 100 deg). Returns the switch's record (meta["switches"][name])."""
    s, bank, wb = B.s, B.bank, B.s.worldbody
    W, D, H = SWITCH_SIZE[kind]
    hs = SKID_H[kind]
    x, y = pos
    body = wb.add_body(name="sw_" + name, pos=[x, y, 0.0], quat=_q(yaw))
    B.static_frame(body, (x, y, 0.0), _q(yaw))
    grey = bank.textured("paint_grey")
    dark = bank.textured("rust_steel")
    galv = bank.textured("galv")
    # local frame: +x = the front (the operator's side), y = to the operator's left, z up; the front face at x = +D/2
    if hs > 0:
        for sy in (-1, 1):
            B.vis(body, "skid_%s_%d" % (kind, sy), M.box((D / 2 + 0.05, 0.05, hs / 2)), dark, pos=(0.0, sy * (W / 2 - 0.08), hs / 2))
    B.vis(body, "encl_" + kind, M.rounded_box((D / 2, W / 2, H / 2), 0.025, 4), grey, pos=(0.0, 0.0, hs + H / 2))
    # the front door ring of bolts and the quick-open handle bosses
    for k in range(10):
        a = 2 * math.pi * k / 10
        B.vis(body, "bolt_%s" % kind, M.box((0.012, 0.012, 0.012)), dark,
              pos=(D / 2 + 0.01, 0.38 * W * math.cos(a), hs + H / 2 + 0.38 * H * math.sin(a)))
    # cable glands on both sides
    for sy in (-1, 1):
        for k in range(2):
            gl = M.transform(M.lathe([(0.0, 0.0), (0.045, 0.0), (0.045, 0.08), (0.03, 0.12), (0.0, 0.12)], 12, cap_bottom=True, cap_top=True),
                             R=_rot((1, 0, 0), -sy * math.pi / 2))
            B.vis(body, "gland_%s" % kind, gl, grey, pos=(-D / 4 + k * 0.18 - 0.05, sy * W / 2, hs + 0.18))
    # nameplate + title board on the front, above the display
    npl = T.nameplate([model_line, "Ex d[ib] I Mb   MA", "MINE ELECTRIC CO. 2024"], 512, 200)
    B.vis(body, "npl_" + name, M.panel(0.26, 0.10, 0.004, "+x"), bank.image("npl_" + name, npl, 0.4, 0.3),
          pos=(D / 2 + 0.003, -W * 0.22, hs + H * 0.86))
    _board(B, body, "ttl_" + name, [(title, 1.0, None, True)], 0.36, 0.09, (D / 2 + 0.006, W * 0.12, hs + H + 0.08), "+x",
           border=(0.08, 0.25, 0.55), grime=0.15)
    # the display (a switchable geom)
    states = display_materials(B, "pjg" if kind == "PJG" else "switch")
    disp_z = min(hs + H - 0.14, 1.32)
    B.switch_geom(body, "disp_" + name, "disp_quad", M.quad(0.15, 0.065, "+x"), states, initial,
                  pos=(D / 2 + 0.004, 0.0, disp_z))
    meta["displays"][name] = {"geom": "sw_disp_" + name, "kind": "pjg" if kind == "PJG" else "switch"}
    # buttons: CLOSE (green) and OPEN (red), slide joints along the front normal (+x local), 4 mm travel
    z_btn = disp_z - 0.12
    btns = {}
    for k, (bn, rgb, lab) in enumerate((("on", (0.05, 0.45, 0.10), "CLOSE"), ("off", (0.65, 0.05, 0.04), "OPEN"))):
        by = (0.07 if k == 0 else -0.07)
        lb = bank.image("btnlab_" + lab, T.button_label(lab, 160, 56), 0.5)
        B.vis(body, "btnlab_%s_%s" % (name, bn), M.panel(0.07, 0.024, 0.002, "+x"), lb, pos=(D / 2 + 0.002, by, z_btn + 0.045))
        bb = body.add_body(name="btn_%s_%s" % (name, bn), pos=[D / 2, by, z_btn])
        jn = "btn_%s_%s" % (name, bn)
        bb.add_joint(name=jn, type=J.mjJNT_SLIDE, axis=[-1, 0, 0], range=[0.0, 0.004], limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                     stiffness=2500.0, damping=8.0)
        cap = M.transform(M.lathe([(0.0, 0.0), (0.019, 0.0), (0.019, 0.018), (0.0, 0.018)], 16, cap_bottom=True, cap_top=True),
                          R=_rot((0, 1, 0), math.pi / 2))
        B.vis(bb, "btncap", cap, bank.plain(rgb, 0.35), pos=(0.0, 0.0, 0.0))
        bb.add_geom(name="btnmass_%s_%s" % (name, bn), type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01], mass=0.05,
                    contype=0, conaffinity=0, group=3)
        btns[bn] = {"body": bb.name, "joint": jn, "press_dir_local": [-1.0, 0.0, 0.0]}
        _fixture(meta, jn, "button", bb.name, jn, switch=name, role=bn, travel=0.004)
    # the isolator handle on the right side (local -y face), hinge about local y (the side face's normal); at OFF the lever
    # hangs down, at ON it points forward (towards the operator)
    hz = hs + H * 0.75 if kind != "PJG" else 1.12
    hp = D / 2 - 0.07
    hb = body.add_body(name="hdl_" + name, pos=[hp, -W / 2 - 0.03, hz])
    hj = "hdl_" + name
    hb.add_joint(name=hj, type=J.mjJNT_HINGE, axis=[0, -1, 0], range=[0.0, math.pi / 2], limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                 damping=0.3, frictionloss=2.0)
    boss = M.transform(M.lathe([(0.0, 0.0), (0.05, 0.0), (0.05, 0.03), (0.0, 0.03)], 16, cap_bottom=True, cap_top=True),
                       R=_rot((1, 0, 0), math.pi / 2))
    B.vis(body, "hboss", boss, dark, pos=(hp, -W / 2, hz))
    lever = M.merge(M.transform(M.box((0.016, 0.016, 0.13)), t=(0.0, 0.0, -0.13)),
                    M.transform(M.box((0.014, 0.045, 0.014)), t=(0.0, -0.045, -0.255)),
                    M.transform(M.lathe([(0.0, 0.0), (0.022, 0.0), (0.022, 0.09), (0.0, 0.09)], 12, cap_bottom=True, cap_top=True),
                                R=_rot((1, 0, 0), math.pi / 2), t=(0.0, -0.08, -0.255)))
    B.vis(hb, "hlever", lever, bank.plain((0.05, 0.05, 0.05), 0.4))
    hb.add_geom(name="hmass_" + name, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01], mass=0.3, pos=[0, 0, -0.13],
                contype=0, conaffinity=0, group=3)
    for k, lab in ((0, "OFF"), (1, "ON")):
        a = k * math.pi / 2
        img = T.button_label(lab, 64, 64, bg=(0.92, 0.92, 0.88))
        B.vis(body, "hlab_%s_%d" % (name, k), M.panel(0.035, 0.035, 0.002, "-y"), bank.image("hlab_" + lab, img, 0.5),
              pos=(hp + 0.17 * math.sin(a), -W / 2 - 0.002, hz - 0.17 * math.cos(a)))
    # the grip point: the knob at the lever's end (handle frame)
    _fixture(meta, hj, "handle", hb.name, hj, switch=name, grip_local=[0.0, -0.125, -0.255], on_angle=math.pi / 2,
             detent=[0.0, math.pi / 2])
    # the red lockout flap above the handle's pivot (hinge about local y): down (0) covers the handle's root at OFF
    fb = body.add_body(name="flap_" + name, pos=[hp, -W / 2 - 0.035, hz + 0.075])
    fj = "flap_" + name
    fb.add_joint(name=fj, type=J.mjJNT_HINGE, axis=[0, -1, 0], range=[0.0, math.radians(100)], limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                 damping=1.0, frictionloss=0.6)
    tag = T.board([("MEN WORKING", 1.0, (1, 1, 1), True), ("DO NOT CLOSE", 1.0, (1, 1, 1), True)], 200, 200, bg=(0.70, 0.05, 0.04),
                  border=(0.95, 0.95, 0.95), grime=0.1)
    B.vis(fb, "flapplate", M.transform(M.panel(0.12, 0.12, 0.004, "-y"), t=(0.0, 0.0, -0.07)), bank.image("lockout_tag", tag, 0.5))
    fb.add_geom(name="fmass_" + name, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.008], mass=0.08, pos=[0, 0, -0.07],
                contype=0, conaffinity=0, group=3)
    _fixture(meta, fj, "flap", fb.name, fj, switch=name, grip_local=[0.0, -0.004, -0.12], open_angle=math.radians(90))
    B.col(body, (D / 2, W / 2, (H + hs) / 2), (0.0, 0.0, (H + hs) / 2), kind="equip")
    rec = {"kind": kind, "body": body.name, "pos": [x, y], "yaw": yaw, "buttons": btns, "handle": hj, "flap": fj,
           "display": "sw_disp_" + name, "front_local": [D / 2, 0.0, 0.0], "size": [D, W, H], "skid": hs}
    meta["switches"][name] = rec
    return rec


# ------------------------------------------------------------------------------------------------ the fan station
def add_fan_station(B, site, meta, states):
    s, bank, wb = B.s, B.bank, B.s.worldbody
    fs = S.fan_station(site)
    blue = bank.textured("paint_blue")
    grey = bank.textured("paint_grey")
    dark = bank.textured("rust_steel")
    galv = bank.textured("galv")
    yel = bank.textured("paint_yellow")
    for fan in ("fan_main", "fan_standby"):
        f = fs[fan]
        body = wb.add_body(name=fan, pos=[f["x"], f["y"], 0.0])
        B.static_frame(body, (f["x"], f["y"], 0.0), [1, 0, 0, 0])
        z = f["z"]
        # along +y: intake guard (south), silencer, stage I motor, stage II motor, silencer (north = outlet)
        prof = [(0.0, -1.75), (0.36, -1.75), (0.38, -1.70), (0.38, -1.05), (0.35, -1.0), (0.35, 0.65), (0.38, 0.70),
                (0.38, 1.55), (0.33, 1.60), (0.0, 1.60)]
        casing = M.transform(M.lathe(prof, 28, cap_bottom=False, cap_top=False), R=_rot((1, 0, 0), -math.pi / 2))
        B.vis(body, "fan_casing", casing, blue, pos=(0.0, 0.0, z))
        for yy in (-1.05, -0.2, 0.65):                       # flanges
            fl = M.transform(M.lathe([(0.34, -0.015), (0.41, -0.015), (0.41, 0.015), (0.34, 0.015)], 28), R=_rot((1, 0, 0), -math.pi / 2))
            B.vis(body, "fan_flange", fl, dark, pos=(0.0, yy, z))
        for k, yy in enumerate((-0.55, 0.25)):                # the two motors' junction boxes on top
            B.vis(body, "fan_jbox", M.rounded_box((0.11, 0.14, 0.07), 0.015, 3), blue, pos=(0.0, yy, z + 0.40))
            B.vis(body, "fan_jgland", M.transform(M.lathe([(0, 0), (0.03, 0), (0.03, 0.08), (0, 0.08)], 10, cap_top=True), R=_rot((0, 1, 0), math.pi / 2)),
                  dark, pos=(0.11, yy, z + 0.40))
        guard = M.transform(M.lathe([(0.0, 0.12), (0.18, 0.10), (0.33, 0.04), (0.37, 0.0)], 20), R=_rot((1, 0, 0), math.pi / 2))
        B.vis(body, "fan_guard", guard, bank.textured("galv", tint=(0.5, 0.5, 0.5)), pos=(0.0, -1.76, z))
        for sx in (-1, 1):                                    # the stand
            B.vis(body, "fan_skid", M.box((0.04, 1.6, 0.04)), yel, pos=(sx * 0.30, -0.05, 0.04))
            for yy in (-1.3, 0.0, 1.2):
                B.vis(body, "fan_leg", M.box((0.03, 0.03, (z - 0.38) / 2 + 0.02)), yel, pos=(sx * 0.26, yy, 0.08 + (z - 0.38) / 2))
        npl = T.nameplate(["FBD No.6.3/2x30", "Flameproof contra-rotating auxiliary fan", "Ex d I Mb  2900 r/min  518-318 m3/min"], 512, 200)
        B.vis(body, "fan_npl_" + fan, M.panel(0.30, 0.12, 0.004, "-x"), bank.image("fan_npl", npl, 0.4, 0.3), pos=(-0.39, 0.0, z + 0.05))
        tag = "No.1 MAIN" if fan == "fan_main" else "No.2 STANDBY"
        _board(B, body, "fan_id_" + fan, [(tag, 1.0, None, True)], 0.22, 0.10, (-0.385, -0.6, z + 0.12), "-x", border=(0.08, 0.25, 0.55))
        B.col(body, (0.4, 1.7, z / 2 + 0.2), (0.0, -0.08, z / 2 + 0.2), kind="equip")
    # the Y collector from both outlets into the tee, the tee, the two valves with their handwheels, the coupling
    tee = fs["tee"]
    tb = wb.add_body(name="tee", pos=[tee["x"], tee["y"], 0.0])
    B.static_frame(tb, (tee["x"], tee["y"], 0.0), [1, 0, 0, 0])
    z = tee["z"]
    for fan in ("fan_main", "fan_standby"):
        fx = fs[fan]["x"] - tee["x"]
        path = [(fx, fs[fan]["y"] + 1.60 - tee["y"], fs[fan]["z"]), (fx, -1.0, z), (fx * 0.3, -0.45, z), (0.0, -0.25, z)]
        B.vis(tb, "ycol_" + fan, M.tube(M.catmull_rom(path, 6), 0.30, 20, cap=False), galv)
        # the flap (non-return) box of each branch
        B.vis(tb, "flapbox_" + fan, M.rounded_box((0.33, 0.12, 0.33), 0.02, 3), grey, pos=(fx, fs[fan]["y"] + 1.75 - tee["y"], fs[fan]["z"]))
    B.vis(tb, "tee_main", M.tube([(0.0, -0.3, z), (0.0, 1.0, z)], 0.40, 24, cap=False), galv)
    bp = [(0.0, 0.30, z), (-0.45, 0.30, z), (-0.62, 0.32, z + 0.25), (-0.62, 0.55, z + 0.7)]
    B.vis(tb, "tee_bypass", M.tube(M.catmull_rom(bp, 6), 0.27, 20, cap=False), galv)
    meta["tee"] = {"body": tb.name, "pos": [tee["x"], tee["y"], z]}
    B.col(tb, (0.45, 1.05, 0.62), (0.0, 0.25, 0.62), kind="equip")             # the tee, its valves' bodies, the coupling
    valves = {"V_DUCT": (0.62, (0.0, 0.62, z), "x"), "V_BYPASS": (0.30, (-0.38, 0.30, z), "y")}
    for vn, (_, vp, ax) in valves.items():
        # the valve body: a short flanged section with the stem housing on its west side
        vb = M.tube([(-0.06, 0, 0), (0.06, 0, 0)] if ax == "x" else [(0, -0.06, 0), (0, 0.06, 0)], 0.43 if vn == "V_DUCT" else 0.30, 24, cap=False)
        B.vis(tb, "vbody_" + vn, vb, grey, pos=(vp[0], vp[1], vp[2]) if ax == "y" else (vp[0], vp[1], vp[2]),
              quat=_quat_of(_rz(math.pi / 2)) if ax == "x" else [1, 0, 0, 0])
        stem = (vp[0] - (0.46 if vn == "V_DUCT" else 0.10), vp[1], vp[2] + (0.30 if vn == "V_DUCT" else 0.36))
        B.vis(tb, "vstem_" + vn, M.box((0.06, 0.06, 0.06)), dark, pos=stem)
        # the handwheel (its own body, hinge about the world x axis; 10 turns open to closed)
        hw_pos = (tee["x"] + stem[0] - 0.13, tee["y"] + stem[1], stem[2])
        hb = wb.add_body(name="wheel_" + vn, pos=list(hw_pos))
        jn = "wheel_" + vn
        hb.add_joint(name=jn, type=J.mjJNT_HINGE, axis=[1, 0, 0], range=[0.0, 20 * math.pi], limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                     damping=1.5, frictionloss=2.5)
        rim = M.transform(M.lathe([(0.135, -0.012), (0.152, -0.012), (0.152, 0.012), (0.135, 0.012)], 32, cap_bottom=True, cap_top=True),
                          R=_rot((0, 1, 0), math.pi / 2))
        spokes = M.merge(*[M.transform(M.box((0.008, 0.008, 0.07)), R=_rot((1, 0, 0), a), t=(0.0, 0.07 * math.sin(-a), 0.07 * math.cos(a)))
                           for a in np.linspace(0, 2 * math.pi, 5)[:-1]])
        hub = M.transform(M.lathe([(0.0, -0.03), (0.03, -0.03), (0.03, 0.03), (0.0, 0.03)], 14, cap_bottom=True, cap_top=True), R=_rot((0, 1, 0), math.pi / 2))
        B.vis(hb, "wheel_rim", rim, bank.plain((0.55, 0.06, 0.04), 0.45))
        B.vis(hb, "wheel_sp", M.merge(spokes, hub), dark)
        knob = M.transform(M.lathe([(0.0, 0.0), (0.012, 0.0), (0.012, 0.06), (0.0, 0.06)], 10, cap_top=True), R=_rot((0, 1, 0), -math.pi / 2))
        B.vis(hb, "wheel_knob", knob, dark, pos=(0.0, 0.0, 0.143))
        hb.add_geom(name="wmass_" + vn, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.02], mass=1.2, contype=0, conaffinity=0, group=3)
        lab = "DUCT VALVE" if vn == "V_DUCT" else "BYPASS VALVE"
        _board(B, tb, "vlab_" + vn, [(lab, 1.0, None, True), ("OPEN <-  -> CLOSE", 0.8, None, False)], 0.20, 0.10,
               (stem[0] - 0.02, stem[1] + 0.25, stem[2] + 0.18), "-x", border=(0.08, 0.25, 0.55))
        _fixture(meta, jn, "wheel", hb.name, jn, valve=vn, rim_r=0.143, axis_world=[1.0, 0.0, 0.0], turns_full=10.0)
    # the quick coupling's fixed half on the tee's outlet; the duct end's ring is its own (free) body (cause C)
    cp = fs["coupling"]
    B.vis(tb, "coupling_fixed", M.tube([(0.0, 1.0, z), (0.0, cp["y"] - tee["y"] - 0.02, z)], 0.415, 24, cap=False), dark)
    ring = wb.add_body(name="duct_ring", pos=[cp["x"], cp["y"], cp["z"]])
    ring.add_freejoint(name="duct_ring_free")
    B.vis(ring, "ring_steel", M.tube([(0.0, -0.02, 0.0), (0.0, 0.08, 0.0)], 0.425, 24, cap=False), bank.textured("galv", tint=(0.8, 0.8, 0.8)))
    sleeve = M.tube([(0.0, 0.08, 0.0), (0.0, 0.62, 0.0)], 0.40, 20, cap=False)
    B.vis(ring, "ring_sleeve", sleeve, bank.textured("duct_yellow"))
    # the grab handle on the ring's rim facing the walkway (10 o'clock seen from the duct), a bar along the axis on two
    # posts; the ring's weight hangs from the duct's suspension chain
    hx, hz = RING_HANDLE_XZ
    px, pz = hx * 0.425 / 0.47, hz * 0.425 / 0.47
    hdl = M.merge(M.tube([(hx, -0.04, hz), (hx, 0.10, hz)], 0.014, 8),
                  M.tube([(hx, -0.04, hz), (px, -0.04, pz)], 0.008, 6), M.tube([(hx, 0.10, hz), (px, 0.10, pz)], 0.008, 6))
    B.vis(ring, "ring_handle", hdl, bank.plain((0.05, 0.05, 0.05), 0.4))
    ring.add_geom(name="ring_mass", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.43, 0.05], pos=[0.0, 0.03, 0.0], quat=[0.7071068, 0.7071068, 0.0, 0.0], mass=2.0, contype=4, conaffinity=1 | 8, group=3, friction=[0.9, 0.01, 0.001])
    meta["coupling"] = {"ring": ring.name, "seat_world": [cp["x"], cp["y"], cp["z"]], "axis": [0.0, 1.0, 0.0]}
    # the dual-power dual-fan starter (front faces west, the walkway)
    st = fs["starter"]
    rec = add_starter(B, meta, (st["x"], st["y"]), st["yaw"])
    # the monitoring outstation (KJ) on the rib, its power supply box and the fan management board
    ks = fs["ks"]
    kb = wb.add_body(name="kj_outstation", pos=[ks["x"], ks["y"], 0.0])
    B.static_frame(kb, (ks["x"], ks["y"], 0.0), [1, 0, 0, 0])
    B.vis(kb, "kj_box", M.rounded_box((0.12, 0.30, 0.22), 0.02, 3), grey, pos=(0.0, 0.0, ks["z"]))
    B.vis(kb, "kj_screen", M.quad(0.22, 0.08, "-x"), bank.image("kj_screen", T.lcd(["KJ OUTSTATION 05", "LINK OK"], 384, 140), 0.2, emission=0.5),
          pos=(-0.125, 0.0, ks["z"] + 0.06))
    B.vis(kb, "kj_psu", M.rounded_box((0.12, 0.22, 0.18), 0.02, 3), grey, pos=(0.0, 0.0, ks["z"] - 0.42))
    _board(B, kb, "fan_board", [("AUXILIARY FAN BOARD", 1.2, (0.05, 0.12, 0.40), True), ("3105 No.1 MAIN / No.2 STANDBY", 1.0, None, False),
                                ("FBD No.6.3/2x30", 1.0, None, False), ("SUPPLIES THE 3105 HEADING", 1.0, None, False),
                                ("INTERLOCKED  AUTO CHANGEOVER", 1.0, None, False), ("CHANGEOVER TEST DAILY", 1.0, (0.65, 0.08, 0.05), False)],
           0.62, 0.56, (-0.04, 1.2, 1.55), "-x", align="left", border=(0.08, 0.25, 0.55))
    return rec


STARTER_BUTTONS = (("main1", "MAIN STAGE 1", (0.05, 0.45, 0.10)), ("main2", "MAIN STAGE 2", (0.05, 0.45, 0.10)),
                   ("main_stop", "MAIN STOP", (0.65, 0.05, 0.04)), ("stby1", "STBY STAGE 1", (0.05, 0.45, 0.10)),
                   ("stby2", "STBY STAGE 2", (0.05, 0.45, 0.10)), ("stby_stop", "STBY STOP", (0.65, 0.05, 0.04)),
                   ("reset", "RESET", (0.85, 0.65, 0.05)), ("test", "CHANGEOVER TEST", (0.85, 0.65, 0.05)))
STARTER_DISPLAYS = {
    "main": {"stop": ["MAIN: STOPPED"], "run1": ["MAIN: STAGE 1"], "run2": ["MAIN: STAGE 2"], "trip": ["MAIN: OVERLOAD TRIP"],
             "nopower": ["MAIN: NO SUPPLY"], "isol": ["MAIN: ISOLATED"]},
    "stby": {"stop": ["STBY: STOPPED"], "run1": ["STBY: STAGE 1"], "run2": ["STBY: STAGE 2"], "trip": ["STBY: OVERLOAD TRIP"],
             "nopower": ["STBY: NO SUPPLY"], "isol": ["STBY: ISOLATED"]},
    "mode": {"auto": ["MODE: AUTO"], "manual": ["MODE: MANUAL"]},
}


def add_starter(B, meta, pos, yaw):
    """The dual-power dual-fan vacuum starter (QBZ2-2x120/1140(660)SF-type): one enclosure, three display lines
    (the main fan, the standby fan, the switchover mode), eight buttons, the AUTO / MANUAL selector knob, the main and the
    standby isolator handles (each with its lockout flap) on the two sides."""
    s, bank, wb = B.s, B.bank, B.s.worldbody
    W, D, H = SWITCH_SIZE["STARTER"]
    hs = SKID_H["STARTER"]
    x, y = pos
    body = wb.add_body(name="starter", pos=[x, y, 0.0], quat=_q(yaw))
    B.static_frame(body, (x, y, 0.0), _q(yaw))
    grey = bank.textured("paint_grey")
    dark = bank.textured("rust_steel")
    for sy in (-1, 1):
        B.vis(body, "st_skid", M.box((D / 2 + 0.05, 0.05, hs / 2)), dark, pos=(0.0, sy * (W / 2 - 0.1), hs / 2))
    B.vis(body, "st_encl", M.rounded_box((D / 2, W / 2, H / 2), 0.03, 4), grey, pos=(0.0, 0.0, hs + H / 2))
    npl = T.nameplate(["QBZ2-2x120/1140(660)SF", "Flameproof dual-supply dual-fan vacuum starter", "Ex d[ib] I Mb  MA"], 640, 220)
    B.vis(body, "st_npl", M.panel(0.34, 0.11, 0.004, "+x"), bank.image("st_npl", npl, 0.4, 0.3), pos=(D / 2 + 0.003, -0.28, hs + H - 0.09))
    _board(B, body, "st_title", [("3105 AUX FAN DUAL-SUPPLY STARTER", 1.0, None, True)], 0.46, 0.09, (D / 2 + 0.006, 0.20, hs + H + 0.08), "+x",
           border=(0.08, 0.25, 0.55), grime=0.15)
    meta["starter"] = {"body": body.name, "pos": [x, y], "yaw": yaw, "buttons": {}, "displays": {}, "front_local": [D / 2, 0, 0],
                       "size": [D, W, H], "skid": hs}
    zd = hs + H * 0.82
    for k, (dn, states) in enumerate(STARTER_DISPLAYS.items()):
        mats = {stn: bank.image("st_lcd_%s_%s" % (dn, stn), T.lcd(lines, 384, 96), 0.2, emission=0.55) for stn, lines in states.items()}
        mats["dark"] = bank.image("st_lcd_dark", T.lcd([""], 384, 96, on=False), 0.2)
        init = {"main": "stop", "stby": "stop", "mode": "auto"}[dn]
        B.switch_geom(body, "st_disp_" + dn, "st_disp_quad", M.quad(0.20, 0.05, "+x"), mats, init, pos=(D / 2 + 0.004, 0.10, zd - k * 0.065))
        meta["starter"]["displays"][dn] = "sw_st_disp_" + dn
    # eight buttons in two rows under the displays
    for k, (bn, lab, rgb) in enumerate(STARTER_BUTTONS):
        row, col = divmod(k, 4)
        by = 0.27 - col * 0.115
        bz = zd - 0.26 - row * 0.12
        lb = bank.image("st_btnlab_" + bn, T.button_label(lab, 220, 56), 0.5)
        B.vis(body, "st_btnlab_" + bn, M.panel(0.10, 0.026, 0.002, "+x"), lb, pos=(D / 2 + 0.002, by, bz + 0.045))
        bb = body.add_body(name="btn_starter_" + bn, pos=[D / 2, by, bz])
        jn = "btn_starter_" + bn
        bb.add_joint(name=jn, type=J.mjJNT_SLIDE, axis=[-1, 0, 0], range=[0.0, 0.004], limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                     stiffness=2500.0, damping=8.0)
        cap = M.transform(M.lathe([(0.0, 0.0), (0.019, 0.0), (0.019, 0.018), (0.0, 0.018)], 16, cap_bottom=True, cap_top=True),
                          R=_rot((0, 1, 0), math.pi / 2))
        B.vis(bb, "btncap", cap, bank.plain(rgb, 0.35))
        bb.add_geom(name="btnmass_st_" + bn, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01], mass=0.05, contype=0, conaffinity=0, group=3)
        meta["starter"]["buttons"][bn] = {"body": bb.name, "joint": jn}
        _fixture(meta, jn, "button", bb.name, jn, switch="starter", role=bn, travel=0.004)
    # the selector knob (AUTO / MANUAL): a hinge about the front normal, 0 = AUTO, +pi/2 = MANUAL
    kz = zd - 0.03
    kb = body.add_body(name="knob_starter_mode", pos=[D / 2 + 0.01, -0.30, kz])
    kj = "knob_starter_mode"
    kb.add_joint(name=kj, type=J.mjJNT_HINGE, axis=[1, 0, 0], range=[0.0, math.pi / 2], limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                 damping=0.3, frictionloss=0.25)
    knob = M.merge(M.transform(M.lathe([(0.0, 0.0), (0.03, 0.0), (0.03, 0.025), (0.0, 0.025)], 16, cap_bottom=True, cap_top=True),
                               R=_rot((0, 1, 0), math.pi / 2)),
                   M.transform(M.box((0.012, 0.010, 0.040)), t=(0.03, 0.0, 0.0)))
    B.vis(kb, "knob", knob, bank.plain((0.05, 0.05, 0.05), 0.4))
    kb.add_geom(name="kmass", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.008], mass=0.04, contype=0, conaffinity=0, group=3)
    img = T.board([("AUTO   MANUAL", 1.0, None, True)], 240, 80, border=None, grime=0.0)
    B.vis(body, "knoblab", M.panel(0.10, 0.033, 0.002, "+x"), bank.image("knoblab", img, 0.5), pos=(D / 2 + 0.002, -0.30, kz + 0.06))
    _fixture(meta, kj, "knob", kb.name, kj, switch="starter", grip_local=[0.04, 0.0, 0.03], positions={"auto": 0.0, "manual": math.pi / 2})
    meta["starter"]["knob"] = kj
    # the two isolator handles with their flaps: main on the right side (-y), standby on the left (+y)
    meta["starter"]["handles"] = {}
    for which, sy in (("main", -1), ("stby", 1)):
        hz = hs + H * 0.75
        hp = D / 2 - 0.07
        hb = body.add_body(name="hdl_starter_" + which, pos=[hp, sy * (W / 2 + 0.03), hz])
        hj = "hdl_starter_" + which
        hb.add_joint(name=hj, type=J.mjJNT_HINGE, axis=[0, -1.0, 0], range=[0.0, math.pi / 2],
                     limited=mujoco.mjtLimited.mjLIMITED_TRUE, damping=0.3, frictionloss=2.0)
        boss = M.transform(M.lathe([(0.0, 0.0), (0.05, 0.0), (0.05, 0.03), (0.0, 0.03)], 16, cap_bottom=True, cap_top=True),
                           R=_rot((1, 0, 0), sy * -math.pi / 2))
        B.vis(body, "st_hboss", boss, dark, pos=(hp, sy * W / 2, hz))
        lever = M.merge(M.transform(M.box((0.016, 0.016, 0.13)), t=(0.0, 0.0, -0.13)),
                        M.transform(M.box((0.014, 0.045, 0.014)), t=(0.0, sy * 0.045, -0.255)),
                    M.transform(M.box((0.014, 0.045, 0.014)), t=(0.0, -0.045, -0.255)),
                        M.transform(M.lathe([(0.0, 0.0), (0.022, 0.0), (0.022, 0.09), (0.0, 0.09)], 12, cap_bottom=True, cap_top=True),
                                    R=_rot((1, 0, 0), sy * -math.pi / 2), t=(0.0, sy * 0.08, -0.255)))
        B.vis(hb, "st_hlever", lever, bank.plain((0.05, 0.05, 0.05), 0.4))
        hb.add_geom(name="st_hmass_" + which, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01], mass=0.3, pos=[0, 0, -0.13],
                    contype=0, conaffinity=0, group=3)
        _fixture(meta, hj, "handle", hb.name, hj, switch="starter_" + which, grip_local=[0.0, sy * 0.125, -0.255],
                 on_angle=math.pi / 2, detent=[0.0, math.pi / 2])
        fb = body.add_body(name="flap_starter_" + which, pos=[hp, sy * (W / 2 + 0.035), hz + 0.075])
        fj = "flap_starter_" + which
        fb.add_joint(name=fj, type=J.mjJNT_HINGE, axis=[0, -1.0, 0], range=[0.0, math.radians(100)],
                     limited=mujoco.mjtLimited.mjLIMITED_TRUE, damping=1.0, frictionloss=0.6)
        tag = T.board([("MEN WORKING", 1.0, (1, 1, 1), True), ("DO NOT CLOSE", 1.0, (1, 1, 1), True)], 200, 200, bg=(0.70, 0.05, 0.04),
                      border=(0.95, 0.95, 0.95), grime=0.1)
        B.vis(fb, "st_flapplate", M.transform(M.panel(0.12, 0.12, 0.004, "-y" if sy < 0 else "+y"), t=(0.0, 0.0, -0.07)),
              bank.image("lockout_tag", tag, 0.5))
        fb.add_geom(name="st_fmass_" + which, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.008], mass=0.08, pos=[0, 0, -0.07],
                    contype=0, conaffinity=0, group=3)
        _fixture(meta, fj, "flap", fb.name, fj, switch="starter_" + which, grip_local=[0.0, sy * 0.004, -0.12], open_angle=math.radians(90))
        meta["starter"]["handles"][which] = {"handle": hj, "flap": fj}
    B.col(body, (D / 2, W / 2, (H + hs) / 2), (0.0, 0.0, (H + hs) / 2), kind="equip")
    return meta["starter"]


# ------------------------------------------------------------------------------------------------ the substation
def add_substation(B, site, meta):
    bank, wb = B.bank, B.s.worldbody
    sub = S.substation(site)
    ch = sub["chamber"]
    grey = bank.textured("paint_grey")
    for k, yc in enumerate(sub["cabinets"]):
        if k == 1:
            f0 = sub["F0"]
            add_switch(B, meta, "F0", "PJG", (f0["x"], f0["y"]), f0["yaw"], S.SWITCH_TITLES["F0"], "PJG-200/10 flameproof HV vacuum switchgear",
                       initial="on")
            continue
        body = wb.add_body(name="pjg_%d" % k, pos=[ch["x0"] + 0.65, yc, 0.0])
        B.static_frame(body, (ch["x0"] + 0.65, yc, 0.0), [1, 0, 0, 0])
        Wd, Dd, Hd = SWITCH_SIZE["PJG"]
        B.vis(body, "pjg_encl", M.rounded_box((Dd / 2, Wd / 2, Hd / 2), 0.03, 4), grey, pos=(0.0, 0.0, Hd / 2))
        B.vis(body, "pjg_scr", M.quad(0.15, 0.065, "+x"), bank.image("pjg_on", T.lcd(["HV CLOSED", ""], 384, 160), 0.2, emission=0.55),
              pos=(Dd / 2 + 0.004, 0.0, Hd * 0.62))
        _board(B, body, "pjg_t%d" % k, [("%s" % ("3105 SPARE" if k == 0 else "3107 HEADING HV FEEDER"), 1.0, None, True)], 0.36, 0.09,
               (Dd / 2 + 0.006, 0.0, Hd + 0.06), "+x", border=(0.08, 0.25, 0.55), grime=0.15)
        B.col(body, (Dd / 2, Wd / 2, Hd / 2), (0.0, 0.0, Hd / 2), kind="equip")
    # the transformer (dry type, on its skid) by the north wall, the boards at the doorway
    tb = wb.add_body(name="sub_transformer", pos=[ch["x0"] + 2.6, ch["y1"] - 0.75, 0.0])
    B.static_frame(tb, (ch["x0"] + 2.6, ch["y1"] - 0.75, 0.0), [1, 0, 0, 0])
    B.vis(tb, "tx_body", M.rounded_box((1.25, 0.5, 0.72), 0.04, 4), grey, pos=(0.0, 0.0, 0.84))
    for xx in np.linspace(-1.0, 1.0, 9):
        B.vis(tb, "tx_fin", M.box((0.01, 0.52, 0.55)), bank.textured("paint_grey", tint=(0.8, 0.8, 0.8)), pos=(float(xx), 0.0, 0.84))
    B.col(tb, (1.25, 0.5, 0.84), (0.0, 0.0, 0.84), kind="equip")
    wb_ = wb
    _board(B, wb_, "sub_sign", [("DISTRICT SUBSTATION", 1.0, (0.05, 0.12, 0.40), True)], 1.0, 0.25, (S.X_INTAKE_W + 0.01, ch["y1"] - 1.6, 2.85), "+x",
           border=(0.08, 0.25, 0.55))
    _board(B, wb_, "sub_hv", [("DANGER HIGH VOLTAGE", 1.0, (0.75, 0.05, 0.04), True), ("KEEP OUT", 0.8, None, False)], 0.40, 0.30,
           (S.X_INTAKE_W + 0.01, ch["y0"] + 1.4, 1.6), "+x", border=(0.75, 0.05, 0.04))


# ------------------------------------------------------------------------------------------------ the crosscut's doors
def add_doors(B, site, meta):
    """Two door walls across the crosscut with a steel door each (hinge on the north jamb; the doors open towards the
    intake, the high-pressure side), a pull-lever switch on both sides of each door, the rigid duct section in each wall
    and the boards. The automatic doors' drive is mech.Doors."""
    bank, wb = B.bank, B.s.worldbody
    wall = bank.textured("block_wall")
    steel = bank.textured("paint_grey", tint=(0.85, 0.85, 0.8))
    stripe = bank.image("hazard", T.hazard_stripes(256, 64), 0.5)
    galv = bank.textured("galv")
    hw = S.CROSSCUT_W / 2
    ow, oh = S.DOOR_OPEN_W / 2, S.DOOR_OPEN_H
    t = S.DOOR_WALL_T
    meta["doors"] = {}
    for k, xd in enumerate(S.DOOR_X):
        name = "door%d" % (k + 1)
        x0, x1 = xd - t / 2, xd + t / 2
        B.box_aabb(wb, name + "_ws", (x0, -hw, 0.0), (x1, -ow, S.CROSSCUT_H), wall)
        B.box_aabb(wb, name + "_wn", (x0, ow, 0.0), (x1, hw, S.CROSSCUT_H), wall)
        B.box_aabb(wb, name + "_wt", (x0, -ow, oh), (x1, ow, S.CROSSCUT_H), wall)
        for sy in (-1, 1):                                       # the frame with hazard stripes
            B.vis(wb, name + "_jamb%d" % sy, M.panel(0.08, oh, 0.62, "+z"), stripe, pos=(xd, sy * (ow + 0.04), oh / 2),
                  quat=_quat_of(_rot((1, 0, 0), math.pi / 2)))
        # the door leaf: hinge on the north jamb, opening to the west (towards the intake)
        db = wb.add_body(name=name, pos=[x0 - 0.02, ow - 0.02, 0.0])
        jn = name + "_hinge"
        db.add_joint(name=jn, type=J.mjJNT_HINGE, axis=[0, 0, -1], range=[0.0, math.radians(95)], limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                     damping=40.0)
        leaf = M.merge(M.transform(M.box((0.025, ow - 0.03, oh / 2 - 0.02)), t=(0.0, -(ow - 0.03), oh / 2)),
                       M.transform(M.box((0.030, 0.10, 0.08)), t=(-0.02, -(2 * ow - 0.25), 1.0)))
        B.vis(db, "leaf", leaf, steel)
        win = M.transform(M.quad(0.3, 0.2, "-x"), t=(-0.027, -(ow - 0.03), 1.55))
        B.vis(db, "leafwin", win, bank.plain((0.2, 0.22, 0.24), 0.1, alpha=0.6))
        db.add_geom(name=name + "_col", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, ow - 0.03, oh / 2 - 0.02], pos=[0.0, -(ow - 0.03), oh / 2],
                    contype=1, conaffinity=2, group=3, mass=60.0)
        _fixture(meta, jn, "door", db.name, jn, open_angle=math.radians(90))
        # pull-lever switches on both sides (west = intake side, east = return side), on the south wall part
        levers = {}
        for side, xs in (("w", x0 - 0.02), ("e", x1 + 0.02)):
            lp = (xs, -ow - 0.35, 1.25)
            lb = wb.add_body(name="lever_%s_%s" % (name, side), pos=list(lp))
            lj = "lever_%s_%s" % (name, side)
            sgn = -1.0 if side == "w" else 1.0
            lb.add_joint(name=lj, type=J.mjJNT_HINGE, axis=[0, 1.0 if side == "w" else -1.0, 0], range=[0.0, math.radians(40)],
                         limited=mujoco.mjtLimited.mjLIMITED_TRUE, stiffness=3.0, damping=0.4, springref=0.0)
            arm = M.merge(M.transform(M.box((0.01, 0.01, 0.09)), t=(sgn * 0.0, 0.0, -0.09)),
                          M.transform(M.lathe([(0, 0), (0.018, 0), (0.018, 0.07), (0, 0.07)], 10, cap_top=True, cap_bottom=True),
                                      R=_rot((0, 1, 0), sgn * math.pi / 2), t=(0.0, 0.0, -0.18)))
            B.vis(lb, "lever_arm", arm, bank.plain((0.85, 0.65, 0.05), 0.4))
            lb.add_geom(name=lj + "_m", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01], mass=0.1, pos=[0, 0, -0.1], contype=0, conaffinity=0, group=3)
            B.vis(wb, "lever_box_%s_%s" % (name, side), M.rounded_box((0.04, 0.07, 0.10), 0.01, 3), steel, pos=(xs + sgn * -0.01, -ow - 0.35, 1.30))
            _fixture(meta, lj, "pull_lever", lb.name, lj, door=name, grip_local=[0.0, 0.0, -0.18], trip_angle=math.radians(25))
            levers[side] = lj
        # the rigid duct section through the wall (north corner) and the boards on both faces
        y_cc, z_cc = S.CROSSCUT_W / 2 - 0.55, 2.50
        B.vis(wb, name + "_duct", M.tube([(x0 - 0.05, y_cc, z_cc), (x1 + 0.05, y_cc, z_cc)], S.DUCT_D / 2 + 0.01, 20, cap=False), galv)
        for face_x, facing in ((x0 - 0.008, "-x"), (x1 + 0.008, "+x")):
            _board(B, wb, "%s_brd%s" % (name, facing), [("VENTILATION DOOR %d" % (k + 1), 1.0, (0.05, 0.12, 0.40), True),
                                                        ("NEVER OPEN BOTH DOORS", 0.8, (0.75, 0.05, 0.04), True)],
                   0.46, 0.26, (face_x, -ow - 0.70, 1.85), facing, border=(0.75, 0.05, 0.04))
        meta["doors"][name] = {"joint": jn, "x": xd, "levers": levers}


# ------------------------------------------------------------------------------------------------ the return roadway
def add_return_fixtures(B, site, meta):
    bank, wb = B.bank, B.s.worldbody
    rs = S.return_switch_positions(site)
    add_switch(B, meta, "R1", "QBZ", (rs["R1"]["x"], rs["R1"]["y"]), rs["R1"]["yaw"], S.SWITCH_TITLES["R1"], "QBZ-80/1140(660) vacuum starter",
               initial="on")
    add_switch(B, meta, "R2", "ZBZ", (rs["R2"]["x"], rs["R2"]["y"]), rs["R2"]["yaw"], S.SWITCH_TITLES["R2"], "ZBZ-4.0/1140(660)M lighting & signal unit",
               initial="on")
    blue = bank.textured("paint_blue")
    # the return roadway's sump pump (beside R1)
    px, py = S.motor_positions(site)["return_pump"]
    pb = wb.add_body(name="return_pump", pos=[px, py, 0.0])
    B.static_frame(pb, (px, py, 0.0), [1, 0, 0, 0])
    B.vis(pb, "rp_motor", M.transform(M.lathe([(0, -0.25), (0.14, -0.25), (0.14, 0.25), (0, 0.25)], 16, cap_bottom=True, cap_top=True)),
          blue, pos=(0.0, 0.0, 0.40))
    B.vis(pb, "rp_pipe", M.tube([(0.0, 0.0, 0.65), (0.0, 0.0, 1.4), (0.5, 0.0, 1.9), (1.6, 0.0, 1.9)], 0.04, 10), bank.textured("rust_steel"))
    B.col(pb, (0.18, 0.18, 0.4), (0.0, 0.0, 0.4), kind="equip")
    # the mixing point: a J hook under a roof bolt plate (where the plan hangs the portable alarm), its board on the rib
    mp = site["mixing_point"]
    hook = wb.add_body(name="hook_M", pos=[mp["x"], mp["y"], S.RETURN_H])
    B.static_frame(hook, (mp["x"], mp["y"], S.RETURN_H), [1, 0, 0, 0])
    galv = bank.textured("galv")
    B.vis(hook, "hookplate", M.box((0.075, 0.075, 0.005)), galv, pos=(0.0, 0.0, -0.006))
    jpath = [(0.0, 0.0, -0.01), (0.0, 0.0, -0.20), (0.0, -0.035, -0.235), (0.0, -0.07, -0.20), (0.0, -0.07, -0.17)]
    B.vis(hook, "hookj", M.tube(M.catmull_rom(jpath, 5), 0.006, 6), galv)
    meta["hook_M"] = {"catch_world": [mp["x"], mp["y"] - 0.035, S.RETURN_H - 0.235]}
    _board(B, wb, "mix_board", [("GAS DISCHARGE MIXING POINT", 1.0, (0.65, 0.05, 0.04), True), ("PORTABLE ALARM HOOK", 0.8, None, False)], 0.50, 0.26,
           (S.X_RETURN_W + 0.008, mp["y"], 1.85), "+x", border=(0.75, 0.05, 0.04))
    # the junction: the gate road's name board over the mouth, the stop board and its barrier pole at the side
    _board(B, wb, "gate_name", [("3105 HEADING", 1.0, (0.05, 0.12, 0.40), True)], 1.10, 0.26, (S.X_RETURN_E - 0.01, 0.0, 2.75), "-x",
           border=(0.08, 0.25, 0.55))
    stop = wb.add_body(name="stop_board", pos=[0.6, S.HEADING_W / 2 - 0.35, 0.0])
    B.static_frame(stop, (0.6, S.HEADING_W / 2 - 0.35, 0.0), [1, 0, 0, 0])
    B.vis(stop, "stop_post", M.box((0.025, 0.025, 0.75)), bank.textured("timber"), pos=(0.0, 0.0, 0.75))
    _board(B, stop, "stop_brd", [("NO VENTILATION", 1.0, (0.75, 0.05, 0.04), True), ("NO ENTRY", 1.0, (0.75, 0.05, 0.04), True)], 0.42, 0.34,
           (-0.03, 0.0, 1.30), "-x", border=(0.75, 0.05, 0.04))
    # the return roadway's methane sensor (T_R) and the measuring station board
    add_sensor(B, meta, "T_R", ((S.X_RETURN_W + S.X_RETURN_E) / 2 + 1.2, site["y_t_return"], S.RETURN_H), "GJC4")
    _board(B, wb, "station", [("AIR MEASURING STATION", 1.0, (0.05, 0.12, 0.40), True), ("DISTRICT RETURN", 0.8, None, False)], 0.42, 0.24,
           (S.X_RETURN_E - 0.008, site["y_t_return"] + 3.0, 1.85), "-x", border=(0.08, 0.25, 0.55))


def add_sensor(B, meta, name, roof_pos, model, label_date="2026-11-21"):
    """A methane sensor hung vertically from the roof (<= 0.3 m below it, >= 0.2 m from the rib): its body, cable, the
    tag with its id and calibration date."""
    bank, wb = B.bank, B.s.worldbody
    x, y, zr = roof_pos
    body = wb.add_body(name="sensor_" + name, pos=[x, y, zr])
    B.static_frame(body, (x, y, zr), [1, 0, 0, 0])
    grey = bank.textured("paint_grey", tint=(1.4, 1.4, 1.4))
    B.vis(body, "sens_body", M.rounded_box((0.05, 0.08, 0.11), 0.015, 3), grey, pos=(0.0, 0.0, -0.25))
    B.vis(body, "sens_head", M.lathe([(0, 0.0), (0.03, 0.0), (0.03, -0.05), (0, -0.05)], 12, cap_bottom=True), bank.plain((0.1, 0.1, 0.1), 0.6),
          pos=(0.0, 0.0, -0.36))
    B.vis(body, "sens_hang", M.tube([(0.0, 0.0, 0.0), (0.0, 0.0, -0.14)], 0.004, 5), bank.plain((0.2, 0.2, 0.2), 0.5))
    img = T.board([(name + "  " + model, 1.0, None, True), ("CAL " + label_date, 0.9, None, False)], 260, 120, border=(0.08, 0.25, 0.55), grime=0.05)
    B.vis(body, "sens_tag_" + name, M.panel(0.12, 0.055, 0.002, "-x"), bank.image("stag_" + name + label_date, img, 0.5), pos=(-0.052, 0.0, -0.22))
    meta.setdefault("sensors", {})[name] = {"pos": [x, y, zr - 0.30], "model": model, "label_date": label_date}


# ------------------------------------------------------------------------------------------------ the heading
def add_distribution_point(B, site, meta):
    bank, wb = B.bank, B.s.worldbody
    pos = S.pd_switch_positions(site)
    models = {"KBZ1": ("KBZ", "KBZ-400/1140(660) flameproof vacuum feeder"), "KBZ2": ("KBZ", "KBZ-630/1140 flameproof vacuum feeder"),
              "QBZ_BELT": ("QBZ", "QBZ-200/1140(660) vacuum starter"), "QBZ_AUX": ("QBZ", "QBZ-120/1140(660) vacuum starter"),
              "ZBZ_LIGHT": ("ZBZ", "ZBZ-4.0/1140(660)M lighting & signal unit")}
    for name in S.SWITCHES_PD:
        kind, model = models[name]
        p = pos[name]
        add_switch(B, meta, name, kind, (p["x"], p["y"]), p["yaw"], S.SWITCH_TITLES[name], model, initial="lock_fan")
    # the mobile substation east of the switches
    tp = pos["transformer"]
    grey = bank.textured("paint_grey")
    mb = wb.add_body(name="mobile_substation", pos=[tp["x"], tp["y"], 0.0])
    B.static_frame(mb, (tp["x"], tp["y"], 0.0), [1, 0, 0, 0])
    for k, (xl, ln, ht) in enumerate(((-1.35, 0.55, 0.72), (0.0, 0.85, 0.85), (1.35, 0.55, 0.72))):
        B.vis(mb, "ms_part%d" % k, M.rounded_box((ln, 0.48, ht), 0.03, 4), grey, pos=(xl, 0.0, 0.25 + ht))
    for xx in np.linspace(-0.7, 0.7, 8):
        B.vis(mb, "ms_fin", M.box((0.012, 0.50, 0.6)), bank.textured("paint_grey", tint=(0.8, 0.8, 0.8)), pos=(float(xx), 0.0, 1.05))
    for xx in (-1.6, 1.6):
        B.vis(mb, "ms_wheel", M.transform(M.lathe([(0, -0.04), (0.18, -0.04), (0.18, 0.04), (0, 0.04)], 14, cap_bottom=True, cap_top=True),
                                          R=_rot((1, 0, 0), math.pi / 2)), bank.textured("rust_steel"), pos=(xx, -0.40, 0.18))
    npl = T.nameplate(["KBSGZY-630/10/1.2", "Flameproof mobile substation", "Ex d I Mb  MA"], 512, 200)
    B.vis(mb, "ms_npl", M.panel(0.32, 0.12, 0.004, "-y"), bank.image("ms_npl", npl, 0.4, 0.3), pos=(0.0, -0.485, 1.4))
    B.col(mb, (1.95, 0.5, 0.95), (0.0, 0.0, 0.95), kind="equip")
    # boards, extinguishers, the sand box; the tool rack (the ejector's place)
    x_pd = site["x_pd"]
    _board(B, wb, "pd_sign", [("DISTRIBUTION POINT", 1.2, (0.05, 0.12, 0.40), True), ("3105 HEADING", 0.8, None, False)], 0.70, 0.36,
           (x_pd + 0.6, S.HEADING_W / 2 + S.NICHE_DEPTH - 0.01, 2.25), "-y", border=(0.08, 0.25, 0.55))
    _board(B, wb, "pd_rec", [("POWER ISOLATION BOARD", 1.0, (0.05, 0.12, 0.40), True), ("OFF: AUX FAN STOPPED (FAN INTERLOCK)", 0.8, None, False),
                             ("RE-ENERGIZE: CH4 <= 1.0 %, OUTBYE FIRST", 0.8, (0.65, 0.05, 0.04), False)], 0.70, 0.40,
           (x_pd + 3.4, S.HEADING_W / 2 + S.NICHE_DEPTH - 0.01, 2.25), "-y", border=(0.08, 0.25, 0.55))
    red = bank.plain((0.65, 0.04, 0.03), 0.35)
    for k in range(2):
        ext = M.merge(M.lathe([(0, 0), (0.08, 0), (0.08, 0.45), (0.05, 0.52), (0.0, 0.52)], 16, cap_bottom=True, cap_top=True),
                      M.transform(M.box((0.02, 0.04, 0.03)), t=(0.0, 0.0, 0.55)))
        B.vis(wb, "ext", ext, red, pos=(x_pd + 0.25 + 0.2 * k, S.HEADING_W / 2 + 0.25, 0.0))
    sand = bank.image("sandbox", T.board([("FIRE SAND", 1.0, (1, 1, 1), True)], 300, 120, bg=(0.65, 0.04, 0.03), border=None, grime=0.2), 0.6)
    B.vis(wb, "sandbox", M.panel(0.6, 0.3, 0.4, "-y"), sand, pos=(x_pd + S.NICHE_LEN - 0.6, S.HEADING_W / 2 + 0.30, 0.15))
    B.col(wb, (0.3, 0.2, 0.15), (x_pd + S.NICHE_LEN - 0.6, S.HEADING_W / 2 + 0.30, 0.15), kind="equip")
    add_tool_rack(B, site, meta)


def add_tool_rack(B, site, meta):
    """The wall rack by the distribution point holding the compressed-air ejector on its hooks; the ejector
    is a loose body (free joint; mech.py gives it its rules)."""
    bank, wb = B.bank, B.s.worldbody
    # in the niche's east bay, beyond the mobile substation: the two ejectors standing on their tripods by the wall
    x = site["x_pd"] + S.NICHE_LEN - 1.4 + site["offsets"]["toolbox"][0]
    yb = S.HEADING_W / 2 + S.NICHE_DEPTH - 0.02
    _board(B, wb, "rack_lab", [("AIR EJECTORS x2", 1.0, None, True), ("RETURN AFTER USE", 0.7, None, False)], 0.40, 0.14,
           (x, yb - 0.008, 1.45), "-y", border=(0.08, 0.25, 0.55))
    meta["ejectors"] = {}
    alu = bank.textured("galv", tint=(1.2, 1.2, 1.2))
    for k, name in enumerate(("ejector", "ejector2")):
        rp = [x + (-0.35 if k == 0 else 0.35), yb - 0.50, 0.0]
        ej = wb.add_body(name=name, pos=rp)
        ej.add_freejoint(name=name + "_free")
        # the ejector tube along local +y (its nozzle end), on a tripod stand; the carrying handle on top
        tube = M.transform(M.lathe([(0.0, -0.22), (0.05, -0.22), (0.05, -0.05), (0.035, 0.0), (0.055, 0.22), (0.0, 0.22)], 16,
                                   cap_bottom=True, cap_top=True), R=_rot((1, 0, 0), -math.pi / 2), t=(0.0, 0.0, EJ_TUBE_Z))
        B.vis(ej, name + "_body", tube, alu)
        legs = M.merge(*[M.tube([(0.0, 0.0, EJ_TUBE_Z - 0.05), (EJ_FOOT_R * math.cos(a), EJ_FOOT_R * math.sin(a), 0.02)], 0.010, 6)
                         for a in (math.pi / 2 + 0.0, math.pi / 2 + 2.094, math.pi / 2 - 2.094)])
        B.vis(ej, name + "_stand", legs, bank.textured("rust_steel"))
        hdl = M.merge(M.tube([(0.0, -0.06, EJ_HANDLE_Z), (0.0, 0.06, EJ_HANDLE_Z)], 0.012, 8),
                      M.tube([(0.0, -0.06, EJ_HANDLE_Z), (0.0, -0.06, EJ_TUBE_Z + 0.04)], 0.008, 6),
                      M.tube([(0.0, 0.06, EJ_HANDLE_Z), (0.0, 0.06, EJ_TUBE_Z + 0.04)], 0.008, 6))
        B.vis(ej, name + "_handle", hdl, bank.plain((0.05, 0.05, 0.05), 0.4))
        coil = M.merge(*[M.tube([(0.09 * math.cos(a), 0.09 * math.sin(a), 0.25 + 0.014 * j) for a in np.linspace(0, 2 * math.pi, 13)],
                                0.008, 6, cap=False) for j in range(5)])
        B.vis(ej, name + "_hose", coil, bank.textured("rubber"))
        ej.add_geom(name=name + "_mass", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.22, 0.05], pos=[0.0, 0.0, EJ_TUBE_Z], mass=1.8,
                    contype=4, conaffinity=1 | 8, group=3)
        for kk, a in enumerate((math.pi / 2, math.pi / 2 + 2.094, math.pi / 2 - 2.094)):
            ej.add_geom(name="%s_foot%d" % (name, kk), type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.02],
                        pos=[EJ_FOOT_R * math.cos(a), EJ_FOOT_R * math.sin(a), 0.02], mass=0.2,
                        contype=4, conaffinity=1 | 8, group=3, friction=[0.9, 0.01, 0.001])
        meta["kind"][name] = "tool"
        meta["loose"].append(name)
        meta["ejectors"][name] = {"body": ej.name, "rack": rp}


EJ_TUBE_Z, EJ_HANDLE_Z, EJ_FOOT_R = 0.66, 0.80, 0.30     # the ejector on its tripod: tube, handle heights; feet radius
RING_HANDLE_XZ = (0.47 * math.cos(math.radians(150)), 0.47 * math.sin(math.radians(150)))   # the duct ring's rim handle


def add_belt_and_face(B, site, meta):
    """The telescopic belt (DSJ80-type) on the south side, its drive head near the mouth, the bridge conveyor and the
    roadheader at the face (cutter head down on the floor, as it is left when stopped), the spray pump and the face's
    sump pump."""
    bank, wb = B.bank, B.s.worldbody
    L = site["length"]
    xd = site["x_belt_drive"]
    hw = S.HEADING_W / 2
    yc = -hw + 0.75
    galv = bank.textured("galv")
    rub = bank.textured("rubber")
    dark = bank.textured("rust_steel")
    yel = bank.textured("paint_yellow")
    blue = bank.textured("paint_blue")
    x_tail = L - 28.0
    for sy in (-1, 1):                                      # the frame's two stringers
        B.vis(wb, "belt_str%d" % sy, M.box(((x_tail - xd) / 2, 0.025, 0.04)), galv, pos=((xd + x_tail) / 2, yc + sy * 0.50, 0.55))
    if "idler" not in B.meshes:
        roll = lambda L_: M.transform(M.lathe([(0, -L_ / 2), (0.054, -L_ / 2), (0.054, L_ / 2), (0, L_ / 2)], 12, cap_bottom=True, cap_top=True),
                                      R=_rot((1, 0, 0), math.pi / 2))
        trough = M.merge(M.transform(roll(0.30), t=(0, 0, 0.0)),
                         M.transform(roll(0.30), R=_rot((1, 0, 0), math.radians(30)), t=(0, 0.30, 0.08)),
                         M.transform(roll(0.30), R=_rot((1, 0, 0), -math.radians(30)), t=(0, -0.30, 0.08)))
        B.mesh("idler", trough)
        B.mesh("idler_ret", roll(0.95))
        B.mesh("idler_stand", M.merge(M.transform(M.box((0.02, 0.02, 0.32)), t=(0, 0.48, -0.30)),
                                      M.transform(M.box((0.02, 0.02, 0.32)), t=(0, -0.48, -0.30)),
                                      M.transform(M.box((0.02, 0.50, 0.02)), t=(0, 0, -0.06))))
    for x in np.arange(xd + 2.0, x_tail, 1.2):
        B.vis(wb, "idler", None, galv, pos=(float(x), yc, 0.70))
        if int(round(x * 10)) % 3 == 0:
            B.vis(wb, "idler_ret", None, galv, pos=(float(x), yc, 0.22))
        B.vis(wb, "idler_stand", None, galv, pos=(float(x), yc, 0.70))
    belt = M.merge(M.box(((x_tail - xd) / 2, 0.30, 0.006)),
                   M.transform(M.box(((x_tail - xd) / 2, 0.11, 0.006)), R=_rot((1, 0, 0), math.radians(30)), t=(0, 0.38, 0.06)),
                   M.transform(M.box(((x_tail - xd) / 2, 0.11, 0.006)), R=_rot((1, 0, 0), -math.radians(30)), t=(0, -0.38, 0.06)))
    B.vis(wb, "belt_top", belt, rub, pos=((xd + x_tail) / 2, yc, 0.77))
    B.vis(wb, "belt_ret", M.box(((x_tail - xd) / 2, 0.42, 0.005)), rub, pos=((xd + x_tail) / 2, yc, 0.285))
    B.col(wb, ((x_tail - xd) / 2, 0.55, 0.45), ((xd + x_tail) / 2, yc, 0.45), kind="equip")
    # coal on the belt (left as it was when the heading stopped) in patches
    coal = bank.textured("coal_face", tint=(1.1, 1.1, 1.1))
    rng = np.random.default_rng(int(L * 10))
    for x in np.arange(xd + 5.0, x_tail - 2.0, 4.0):
        if rng.random() < 0.5:
            B.vis(wb, "belt_coal_%g" % x, M.rounded_box((rng.uniform(0.4, 1.4), 0.22, 0.05), 0.04, 3), coal, pos=(float(x), yc, 0.81))
    # the drive head (motor + reducer + drum + guard) and the tail end
    hb = wb.add_body(name="belt_drive", pos=[xd, yc, 0.0])
    B.static_frame(hb, (xd, yc, 0.0), [1, 0, 0, 0])
    B.vis(hb, "bd_drum", M.transform(M.lathe([(0, -0.55), (0.25, -0.55), (0.25, 0.55), (0, 0.55)], 20, cap_bottom=True, cap_top=True),
                                     R=_rot((1, 0, 0), math.pi / 2)), dark, pos=(0.0, 0.0, 0.75))
    B.vis(hb, "bd_motor", M.transform(M.lathe([(0, -0.35), (0.2, -0.35), (0.2, 0.35), (0, 0.35)], 16, cap_bottom=True, cap_top=True),
                                      R=_rot((1, 0, 0), math.pi / 2)), blue, pos=(0.0, 0.95, 0.55))
    B.vis(hb, "bd_red", M.rounded_box((0.25, 0.22, 0.22), 0.03, 3), blue, pos=(0.0, 0.55, 0.55))
    B.vis(hb, "bd_frame", M.box((0.6, 0.65, 0.05)), yel, pos=(0.0, 0.0, 0.25))
    B.col(hb, (0.6, 0.75, 0.6), (0.0, 0.15, 0.6), kind="equip")
    # the bridge conveyor from the roadheader's tail over the belt's tail end
    xb0, xb1 = L - 30.0, L - 12.0
    B.vis(wb, "bridge", M.box(((xb1 - xb0) / 2, 0.42, 0.18)), yel, pos=((xb0 + xb1) / 2, yc + 0.1, 1.25))
    for x in (xb0 + 1.0, xb1 - 1.0):
        B.vis(wb, "bridge_leg", M.box((0.05, 0.4, 0.55)), yel, pos=(x, yc + 0.1, 0.55))
    B.col(wb, ((xb1 - xb0) / 2, 0.45, 0.6), ((xb0 + xb1) / 2, yc + 0.1, 0.8), kind="equip")
    # the roadheader (EBZ-type): crawler, body, operator's side, the boom down to the floor, the cutter head with picks
    rb = wb.add_body(name="roadheader", pos=[L - 6.5, 0.0, 0.0])
    B.static_frame(rb, (L - 6.5, 0.0, 0.0), [1, 0, 0, 0])
    for sy in (-1, 1):
        B.vis(rb, "rh_track%d" % sy, M.rounded_box((2.6, 0.30, 0.32), 0.12, 4), bank.textured("rubber", tint=(1.5, 1.5, 1.5)),
              pos=(0.0, sy * 1.0, 0.32))
    B.vis(rb, "rh_body", M.rounded_box((2.4, 0.75, 0.55), 0.08, 4), yel, pos=(-0.3, 0.0, 1.10))
    B.vis(rb, "rh_cab", M.rounded_box((0.6, 0.35, 0.35), 0.05, 3), yel, pos=(-1.2, 0.95, 1.30))
    B.vis(rb, "rh_turret", M.rounded_box((0.55, 0.55, 0.45), 0.08, 3), yel, pos=(1.7, 0.0, 1.25))
    boom = M.transform(M.rounded_box((1.6, 0.28, 0.25), 0.06, 3), R=_rot((0, 1, 0), math.radians(28)))
    B.vis(rb, "rh_boom", boom, yel, pos=(3.05, 0.0, 0.88))
    head = M.lathe([(0.0, -0.45), (0.30, -0.45), (0.42, -0.2), (0.40, 0.25), (0.22, 0.48), (0.0, 0.5)], 18, cap_bottom=True, cap_top=True)
    head = M.transform(head, R=_rot((0, 1, 0), math.pi / 2 - math.radians(28)))
    B.vis(rb, "rh_head", head, dark, pos=(4.45, 0.0, 0.42))
    pick = M.transform(M.lathe([(0, 0), (0.02, 0), (0.008, 0.07), (0, 0.075)], 6, cap_bottom=True), R=_rot((0, 1, 0), math.pi / 2))
    for k in range(36):
        a = k * 2.399
        zz = -0.35 + 0.8 * (k / 36)
        rr = 0.40 - 0.18 * max(0.0, (zz - 0.2) / 0.3)
        p = np.array([zz, rr * math.cos(a), rr * math.sin(a)])
        Rp = _rot((1, 0, 0), a) @ _rot((0, 0, 1), math.pi / 2)
        Rh = _rot((0, 1, 0), math.pi / 2 - math.radians(28))
        B.vis(rb, "rh_pick", M.transform(pick, R=Rh @ Rp), dark, pos=tuple(Rh @ np.array([p[1], p[2], p[0]]) + np.array([4.45, 0.0, 0.42])))
    B.vis(rb, "rh_apron", M.box((0.55, 1.25, 0.06)), yel, pos=(3.0, 0.0, 0.10))
    B.vis(rb, "rh_conv", M.box((2.6, 0.30, 0.08)), dark, pos=(-0.6, 0.0, 1.70))
    npl = T.nameplate(["EBZ200 boom-type roadheader", "Ex d I Mb  MA"], 512, 160)
    B.vis(rb, "rh_npl", M.panel(0.36, 0.11, 0.004, "-y"), bank.image("rh_npl", npl, 0.4, 0.3), pos=(-0.3, -0.755, 1.25))
    for sy in (-1, 1):
        B.vis(rb, "rh_lamp%d" % sy, M.lathe([(0, 0), (0.06, 0), (0.06, 0.08), (0, 0.08)], 12, cap_top=True), bank.plain((0.3, 0.3, 0.3), 0.2),
              pos=(2.1, sy * 0.6, 1.55))
    B.col(rb, (2.7, 1.3, 0.8), (0.2, 0.0, 0.8), kind="equip")
    B.col(rb, (0.6, 0.45, 0.45), (4.3, 0.0, 0.45), kind="equip")
    # the spray pump and the face's sump pump on the south side
    mp = S.motor_positions(site)
    for nm, (x, y), r_ in (("spray_pump", mp["spray_pump"], 0.16), ("face_pump", (L - 2.5, -hw + 0.5), 0.12)):
        pb = wb.add_body(name=nm, pos=[x, y, 0.0])
        B.static_frame(pb, (x, y, 0.0), [1, 0, 0, 0])
        B.vis(pb, nm + "_m", M.transform(M.lathe([(0, -0.35), (r_, -0.35), (r_, 0.35), (0, 0.35)], 16, cap_bottom=True, cap_top=True),
                                         R=_rot((0, 1, 0), math.pi / 2)), blue, pos=(0.0, 0.0, 0.35))
        B.vis(pb, nm + "_b", M.box((0.45, 0.25, 0.08)), yel, pos=(0.0, 0.0, 0.08))
        B.col(pb, (0.45, 0.25, 0.3), (0.0, 0.0, 0.3), kind="equip")


def add_heading_misc(B, site, meta):
    """Sensors T1 and T2, the CO and temperature sensors and the duct-end sensor, the water barriers and curtains, the
    compressed-air outlets (ball valve + quick-coupler nipple), the mileage boards, the escape-route arrows, the gas
    check record boards."""
    bank, wb = B.bank, B.s.worldbody
    L = site["length"]
    hw, Hh = S.HEADING_W / 2, S.HEADING_H
    # the sensors hang on the side away from the duct (the duct runs in the north roof corner)
    add_sensor(B, meta, "T2", (site["x_t2"], -(hw - 0.30), Hh), "GJC4")
    add_sensor(B, meta, "T1", (site["x_t1"], -(hw - 0.30), Hh), "GJG10J")
    add_sensor(B, meta, "CO", (site["x_t2"] + 1.2, -(hw - 0.30), Hh), "GTH1000")
    out = meta["duct"]["outlet"]
    B.vis(wb, "duct_sensor", M.rounded_box((0.05, 0.05, 0.08), 0.01, 3), bank.textured("paint_grey"), pos=(out[0] - 0.6, out[1] - 0.45, out[2] + 0.2))
    # water barriers: troughs in rows across the roof
    blue = bank.plain((0.10, 0.25, 0.55), 0.35, alpha=0.92)
    galv = bank.textured("galv")
    if "trough" not in B.meshes:
        B.mesh("trough", M.rounded_box((0.22, 0.45, 0.12), 0.03, 3))
    for r in range(5):
        x = site["x_barrier"] + r * 1.4
        B.vis(wb, "wb_frame%d" % r, M.box((0.02, hw - 0.1, 0.02)), galv, pos=(x, 0.0, Hh - 0.25))
        for k in range(4):
            B.vis(wb, "trough", None, blue, pos=(x, -hw + 0.6 + k * 1.1, Hh - 0.40))
    _board(B, wb, "wb_board", [("WATER BARRIER", 1.0, (0.05, 0.12, 0.40), True), ("GROUP 1", 0.8, None, False)], 0.42, 0.24,
           (site["x_barrier"] - 1.0, -hw + 0.008, 1.8), "+y", border=(0.08, 0.25, 0.55))
    # water curtains: a ring of nozzles on the roof and ribs
    for xw in (30.0, L - 50.0):
        ring = [(xw, -hw + 0.08, 0.4), (xw, -hw + 0.08, Hh - 0.1), (xw, hw - 0.08, Hh - 0.1), (xw, hw - 0.08, 0.4)]
        B.vis(wb, "curtain_%g" % xw, M.tube(ring, 0.016, 8), galv)
    # compressed-air outlets: a tee on the air main, a ball valve (its lever is a fixture) and a quick-coupler nipple
    yp = hw - S.PIPE_RIB_OFFSET
    meta["air_outlets"] = []
    for i, x in enumerate(site["air_outlets"]):
        x = float(x)
        if site["x_pd"] - 0.4 <= x <= site["x_pd"] + S.NICHE_LEN + 0.4:
            continue
        ox = site["offsets"]["outlet_%d" % i][0] * 0.3
        xo = x + ox
        B.vis(wb, "ao_tee_%d" % i, M.tube([(xo, yp, S.PIPE_AIR_Z), (xo, yp - 0.20, S.PIPE_AIR_Z)], 0.030, 10), bank.textured("paint_yellow"))
        B.vis(wb, "ao_valve_%d" % i, M.rounded_box((0.04, 0.05, 0.04), 0.01, 3), bank.textured("rust_steel"), pos=(xo, yp - 0.22, S.PIPE_AIR_Z))
        B.vis(wb, "ao_nipple_%d" % i, M.tube([(xo, yp - 0.27, S.PIPE_AIR_Z), (xo, yp - 0.33, S.PIPE_AIR_Z)], 0.012, 10), bank.textured("galv"))
        lb = wb.add_body(name="ao_lever_%d" % i, pos=[xo, yp - 0.22, S.PIPE_AIR_Z + 0.045])
        lj = "ao_lever_%d" % i
        # closed: the lever across the line (along +x); open: a quarter turn, in line with the outlet (towards the roadway)
        lb.add_joint(name=lj, type=J.mjJNT_HINGE, axis=[0, 0, -1], range=[0.0, math.pi / 2], limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                     damping=0.5, frictionloss=0.8)
        B.vis(lb, "ao_lever", M.transform(M.box((0.09, 0.008, 0.006)), t=(0.09, 0.0, 0.0)), bank.plain((0.65, 0.05, 0.04), 0.4))
        lb.add_geom(name=lj + "_m", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.008], mass=0.05, pos=[0.09, 0, 0], contype=0, conaffinity=0, group=3)
        _fixture(meta, lj, "ball_valve", lb.name, lj, grip_local=[0.16, 0.0, 0.0], open_angle=math.pi / 2)
        meta["air_outlets"].append({"id": "A%d" % (i + 1), "x": xo, "nipple": [xo, yp - 0.33, S.PIPE_AIR_Z], "lever": lj})
        _board(B, wb, "ao_lab_%d" % i, [("AIR OUTLET A%d" % (i + 1), 1.0, None, True)], 0.26, 0.07, (xo, hw - 0.008, 1.55), "-y",
               border=(0.08, 0.25, 0.55))
    # mileage boards every 50 m (south rib), escape-route arrows (north rib, pointing to the mouth)
    for x in np.arange(S.MILEAGE_SPACING, L - 5.0, S.MILEAGE_SPACING):
        _board(B, wb, "mile_%d" % int(x), [("%d m FROM MOUTH" % int(x), 1.0, None, True)], 0.42, 0.14, (float(x), -hw + 0.008, 1.95), "+y",
               border=(0.08, 0.25, 0.55))
    for x in np.arange(25.0, L - 5.0, 100.0):
        img = T.arrow_sign("ESCAPE ROUTE", 512, 160, direction=1)
        B.vis(wb, "esc_%d" % int(x), M.panel(0.5, 0.16, 0.006, "-y"), bank.image("escape_w", img, 0.6, emission=0.25),
              pos=(float(x), hw - 0.008, 1.95))
    header = ("DATE", "SHIFT", "TIME", "CH4 %", "CO2 %", "BY")
    rows = [("11-28", "DAY", "07:40", "0.32", "0.18", "JW"), ("11-28", "DAY", "10:05", "0.36", "0.20", "JW"),
            ("11-28", "SWING", "15:20", "0.34", "0.20", "KL")]
    for x, key in ((8.0, "gcb_mouth"), (L - 15.0, "gcb_face")):
        img = T.table_board("GAS CHECK RECORD", header, rows, 1024, 600, seed=int(x))
        B.vis(wb, key, M.panel(0.62, 0.36, 0.008, "-y"), bank.image(key, img, 0.7), pos=(x, hw - 0.008, 1.70))


def add_all(B, site, meta, states):
    add_fan_station(B, site, meta, states)
    add_substation(B, site, meta)
    add_doors(B, site, meta)
    add_return_fixtures(B, site, meta)
    add_distribution_point(B, site, meta)
    add_belt_and_face(B, site, meta)
    add_heading_misc(B, site, meta)


def add_constraints(s, meta, robot_prefix="g1/"):
    """The grips' equality constraints (every hand on every graspable body: a point connect on a fixture, a weld on a
    loose part or tool) and the coupling's seat weld. M2 fills meta["graspable"]."""
    for name in meta["graspable"]:
        fixture = meta["kind"].get(name, "fixture") == "fixture"
        for side in ("left", "right"):
            eq = s.add_equality(name="grip_%s_%s" % (side, name), objtype=mujoco.mjtObj.mjOBJ_BODY,
                                name1=robot_prefix + "%s_wrist_yaw_link" % side, name2=name, active=False)
            eq.type = mujoco.mjtEq.mjEQ_CONNECT if fixture else mujoco.mjtEq.mjEQ_WELD
            eq.solref = [0.02, 1.0]
    for name in ("duct_ring", "ejector", "ejector2"):
        s.add_equality(name="seat_" + name, type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name1="world",
                       name2=name, active=True, solref=[0.01, 1.0])


# ------------------------------------------------------------------------------------------------ grasp features, tools
POLE_BELT = (-0.02, -0.215, -0.32)        # the pole's holster mouth in the pelvis frame (right hip), upright
DETECTOR_BELT = (0.03, 0.195, -0.08)      # the alarm's pouch in the pelvis frame (left hip)


def _features_for(name, f):
    """The grasp features of a fixture's moving part in its body frame: points (a fixture's part is held at a point and
    turns about its joint in the hand, so the hand's orientation does not matter)."""
    ty = f["type"]
    if ty == "button":
        return [("ball", [0.012, 0.0, 0.0], 0.022)]
    if ty == "handle":
        g = f["grip_local"]
        sy = 1.0 if g[1] > 0 else -1.0
        return [("ball", [0.0, sy * 0.125, -0.255], 0.035)]
    if ty == "flap":
        g = f["grip_local"]
        return [("ball", [0.0, g[1], -0.125], 0.03)]
    if ty == "knob":
        return [("ball", [0.035, 0.0, 0.03], 0.022)]
    if ty == "wheel":
        r = f["rim_r"]
        return [("ball", [0.0, r * math.cos(2 * math.pi * k / 12), r * math.sin(2 * math.pi * k / 12)], 0.024) for k in range(12)]
    if ty == "pull_lever":
        return [("ball", [0.0, 0.0, -0.18], 0.03)]
    if ty == "ball_valve":
        return [("ball", [0.16, 0.0, 0.0], 0.025)]
    return []


def add_tools_and_features(B, s, meta, robot_prefix="g1/"):
    """The robot's belt tools (pole, alarm) as free bodies with their holster welds and the alarm's transfer welds; the
    grasp features and kinds of every graspable body; the lock constraints of the isolator handles."""
    bank = B.bank
    wb = s.worldbody
    # every fixture is graspable at a point
    for name, f in meta["fixtures"].items():
        if f["type"] == "door":
            continue
        meta["features"][f["body"]] = _features_for(name, f)
        meta["graspable"].append(f["body"])
        meta["kind"][f["body"]] = "fixture"
    # the duct ring's two handles, the ejector's handle
    meta["features"]["duct_ring"] = [("cyl", [RING_HANDLE_XZ[0], -0.04, RING_HANDLE_XZ[1]], [RING_HANDLE_XZ[0], 0.10, RING_HANDLE_XZ[1]], 0.014)]
    meta["graspable"].append("duct_ring")
    meta["kind"]["duct_ring"] = "ring"
    meta["loose"].append("duct_ring")
    for name in ("ejector", "ejector2"):
        meta["features"][name] = [("cyl", [0.0, -0.05, EJ_HANDLE_Z], [0.0, 0.05, EJ_HANDLE_Z], 0.012)]
        meta["graspable"].append(name)
    # the telescopic sampling pole: outer tube (the grip zone at its lower half), the motorised inner tube with the
    # sampling head and the hook at its top
    pole = wb.add_body(name="pole", pos=[0.0, 0.0, 0.0])
    pfj = pole.add_freejoint(name="pole_free")
    pfj.armature = 1e-3                 # a thin tube's spin inertia is ~1e-5 kg m2: numerically stiff against the grip weld
    carbon = bank.plain((0.04, 0.04, 0.045), 0.35)
    B.vis(pole, "pole_outer", M.lathe([(0.0, 0.0), (0.016, 0.0), (0.016, 1.0), (0.0, 1.0)], 12, cap_bottom=True, cap_top=True), carbon)
    B.vis(pole, "pole_grip", M.lathe([(0.0, 0.10), (0.019, 0.10), (0.019, 0.60), (0.0, 0.60)], 12, cap_bottom=True, cap_top=True),
          bank.plain((0.75, 0.30, 0.04), 0.7))
    pole.add_geom(name="pole_col", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0.02, 0, 0, 0.98], size=[0.016],
                  mass=0.20, contype=4, conaffinity=1 | 8, group=3)
    # three sections: the outer tube (in the hand), the middle and the inner tube, each sliding out of the one below it
    # (one motor drives both slides equally)
    mid = pole.add_body(name="pole_mid", pos=[0.0, 0.0, 0.0])
    mid.add_joint(name="pole_ext_mid", type=J.mjJNT_SLIDE, axis=[0, 0, 1], range=[0.0, POLE_MAX_EXT / 2 + 0.05],
                  limited=mujoco.mjtLimited.mjLIMITED_TRUE, damping=50.0, armature=2e-3)
    B.vis(mid, "pole_mid_tube", M.lathe([(0.0, 0.04), (0.014, 0.04), (0.014, 1.02), (0.0, 1.02)], 10, cap_bottom=True, cap_top=True), carbon)
    mid.add_geom(name="pole_mid_col", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0.12, 0, 0, 1.0], size=[0.014],
                 mass=0.15, contype=4, conaffinity=1 | 8, group=3)
    inner = mid.add_body(name="pole_inner", pos=[0.0, 0.0, 0.0])
    inner.add_joint(name="pole_ext", type=J.mjJNT_SLIDE, axis=[0, 0, 1], range=[0.0, POLE_MAX_EXT / 2 + 0.05],
                    limited=mujoco.mjtLimited.mjLIMITED_TRUE, damping=50.0, armature=2e-3)
    B.vis(inner, "pole_inner_tube", M.lathe([(0.0, 0.07), (0.011, 0.07), (0.011, 1.05), (0.0, 1.05)], 10, cap_bottom=True, cap_top=True), carbon)
    head = M.merge(M.lathe([(0.0, 1.05), (0.022, 1.05), (0.022, 1.10), (0.012, 1.12), (0.0, 1.12)], 12, cap_bottom=True, cap_top=True),
                   M.tube([(0.0, 0.0, 1.06), (0.0, 0.035, 1.08), (0.0, 0.045, 1.11), (0.0, 0.035, 1.13)], 0.004, 6))
    B.vis(inner, "pole_head", head, bank.plain((0.85, 0.55, 0.05), 0.5))
    inner.add_geom(name="pole_inner_col", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0.16, 0, 0, 1.10], size=[0.012],
                   mass=0.15, contype=4, conaffinity=1 | 8, group=3)
    inner.add_site(name="pole_tip", pos=[0.0, 0.0, 1.12], size=[0.006])
    inner.add_site(name="pole_hook", pos=[0.0, 0.040, 1.085], size=[0.006])
    meta["features"]["pole"] = [("cyl", [0.0, 0.0, 0.10], [0.0, 0.0, 0.60], 0.019)]
    meta["graspable"].append("pole")
    meta["kind"]["pole"] = "tool"
    meta["loose"].append("pole")
    # the portable methane alarm (a wireless catalytic one): orange casing, its hanging ring on top
    det = wb.add_body(name="detector", pos=[0.0, 0.0, 0.0])
    det.add_freejoint(name="detector_free")
    B.vis(det, "det_case", M.rounded_box((0.035, 0.02, 0.06), 0.008, 3), bank.plain((0.85, 0.35, 0.03), 0.5))
    B.vis(det, "det_screen", M.quad(0.04, 0.025, "+y"), bank.image("det_screen", T.lcd(["CH4 %"], 160, 100), 0.2, emission=0.4),
          pos=(0.0, 0.021, 0.02))
    B.vis(det, "det_ring", M.tube([(0.0, -0.012, 0.06), (0.0, -0.012, 0.085), (0.0, 0.012, 0.085), (0.0, 0.012, 0.06)], 0.003, 5),
          bank.plain((0.3, 0.3, 0.3), 0.4, 0.8))
    det.add_geom(name="det_col", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.035, 0.02, 0.06], mass=0.22, contype=4, conaffinity=1 | 8, group=3)
    det.add_site(name="detector_ring", pos=[0.0, 0.0, 0.08], size=[0.005])
    meta["features"]["detector"] = [("slab", [0.0, 0.0, 0.0], [0.035, 0.02, 0.06], 1)]
    meta["graspable"].append("detector")
    meta["kind"]["detector"] = "tool"                  # it rides on the pole's hook or hangs on a roof hook: never loose
    meta["tools"] = {"pole": {"holster_eq": "holster_pole", "belt_body": robot_prefix + "pelvis", "belt": list(POLE_BELT)},
                     "detector": {"holster_eq": "holster_detector", "belt_body": robot_prefix + "pelvis", "belt": list(DETECTOR_BELT)}}


POLE_MAX_EXT = 1.5                 # m: the pole 1.0 m collapsed, 2.5 m fully out


def add_tool_constraints(s, meta):
    """Holster welds (active at the start), the alarm's transfer welds, the handles' lock constraints."""
    for name, rec in meta["tools"].items():
        s.add_equality(name=rec["holster_eq"], type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
                       name1=rec["belt_body"], name2=name, active=True, solref=[0.01, 1.0])
    s.add_equality(name="detector_on_pole", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name1="pole_inner",
                   name2="detector", active=False, solref=[0.01, 1.0])
    s.add_equality(name="detector_on_hook", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name1="world",
                   name2="detector", active=False, solref=[0.01, 1.0])
    for name, f in meta["fixtures"].items():
        if f["type"] in ("handle", "flap", "knob", "wheel", "ball_valve"):
            s.add_equality(name="lock_" + f["joint"], type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT,
                           name1=f["joint"], active=False, solref=[0.01, 1.0])

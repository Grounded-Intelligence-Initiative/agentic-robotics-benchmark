"""satellite_servicing_refuel: the servicing model (verify and commissioning service only; never shown to the agent).

Frames: world inertial, zero gravity, 2 ms physics, 10 Hz control (SUB physics steps per control step). The servicer
is a free-floating box with thrusters (on/off valves, duty quantised to one physics step, fuel charged per pulse)
and a 7-DoF arm (joint position + velocity servos, wrist roll switchable to torque). The client is a free tumbling
box with a launch adapter ring (grapple), a blanket flap over the fill valve, two coaxial threaded caps (outer, inner)
and the fill port. Per client (draw_client): mass properties, tumble rate, ring load limits, flap peel / tear, and
per cap a hidden form (slip / soft / seized / galling) with breakaway, stem yield and stiffness, damage to shear,
micro-slip onset, rocking response, running torque, galling build-up and strip torque, heater response, seat
stiffness. Per episode (Sim seed): the client's initial attitude and drift direction, the micro-slip timing.
"""
import math

import mujoco
import numpy as np

DT = 0.002
SUB = 50
DTC = DT * SUB                      # 10 Hz control
S_HALF = 0.8
ARM_BASE = np.array([0.0, 0.0, 0.9])
L_SH, L_UP, L_FO, L_WR, L_TCP = 0.20, 0.90, 0.90, 0.10, 0.25
RING_X, RING_R, RING_T = -0.92, 0.50, 0.015
VALVE = np.array([-0.30, 0.0, 0.60])         # client frame, cap axis +z
HINGE_X = -0.45                             # flap hinge line (client x), flap length to tab:
FLAP_L = 0.30
BERTH = np.array([0.87, 0.0, 0.10])        # servicer frame, ring centre when berthed
CADDY = np.array([0.30, 0.90, 0.40])        # servicer frame, tool caddy point
TRQ = np.array([200, 200, 120, 120, 60, 60, 40.0])
THR_F, THR_T = 40.0, 30.0                   # thruster force / torque limits
FUEL0 = 4000.0                              # N s equivalent
N_TURNS = {"co": 2.0, "ci": 1.5}
T_SPEC = {"co": 5.0, "ci": 2.5}              # stated seating torque
PRELOAD = (20.0, 80.0)
SIDE_MAX = 40.0
TRANSFER_S = 30.0
STRIKE_N = 300.0
STEREO_B, NAV_FOVY = 0.4, 80.0
STICK_K, STICK_D, MS_STEP = 1.0e4, 50.0, 0.002     # stuck thread: lock spring (N m/rad, N m s/rad), micro-slip (rad)
WRIST_B, WRIST_FOVY = 0.08, 70.0
FLOOD = 3.0                                 # servicer floodlight beside the stereo pair (inverse-square)
import os as _os
MLI_PNG = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "mli.png")
FORMS = ("slip", "soft", "seized", "galling")
FORM_P = (0.35, 0.25, 0.2, 0.2)
HOLD_SOLREF = (0.10, 0.25)                  # compliant holder (no rigid latch): time constant, damping ratio
PULSE = 1.0 / SUB                           # thruster duty quantum = one 2 ms physics step (on/off valves)


def quat_from_mat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).reshape(9))
    return q


def mat_from_quat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def rotvec(R):
    """axis*angle of rotation matrix R."""
    q = quat_from_mat(R)
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


ARRAY_KEYS = ("inertia_scale", "products", "com", "omega_axis", "sun", "earth")


def params_from_json(p):
    """A client's values as draw_client gives them, from their JSON form (lists for vectors)."""
    out = dict(p)
    for k in ARRAY_KEYS:
        out[k] = np.asarray(p[k], float)
    for c in ("co", "ci"):
        out[c] = dict(p[c])
    return out


def params_to_json(p):
    out = {}
    for k, v in p.items():
        if isinstance(v, np.ndarray):
            out[k] = [float(x) for x in v]
        elif isinstance(v, dict):
            out[k] = {kk: (vv if isinstance(vv, str) else float(vv)) for kk, vv in v.items()}
        else:
            out[k] = float(v)
    return out


def draw_unit(seed):
    """One client's values, from a 64-bit seed (JSON form)."""
    return params_to_json(draw_client(np.random.default_rng([int(seed) % 2 ** 32, int(seed) >> 32, 5])))


def draw_client(rng):
    u = rng.uniform
    p = dict(
        mass=u(700, 1100), inertia_scale=u(0.8, 1.25, 3), products=u(-0.08, 0.08, 3), com=u(-0.06, 0.06, 3),
        omega_deg=u(4.0, 10.0), omega_axis=None, drift=u(0.0, 0.02),
        ring_F=u(110, 300), ring_M=u(80, 220),
        peel_M=u(3.0, 9.0), peel_w0=u(0.05, 0.2), tear_ratio=u(1.3, 2.6),
    )
    a = rng.normal(size=3)
    p["omega_axis"] = a / np.linalg.norm(a)
    for k in ("sun", "earth"):                  # direction TO the sun / to the earth (world frame), per episode
        a = rng.normal(size=3)
        p[k] = a / np.linalg.norm(a)
    for c, (y_lo, y_hi) in {"co": (8, 18), "ci": (4, 10)}.items():
        ty = max(u(y_lo, y_hi), 1.4 * T_SPEC[c])
        form = FORMS[int(rng.choice(len(FORMS), p=FORM_P))]
        q = dict(form=form, tau_y=ty, k_s=u(200, 600), f_ms=u(0.75, 0.9), rock=u(0.03, 0.12), rock_floor=0.5,
                 d_max=u(0.15, 0.4), tau_run=u(0.3, 1.0), k_seat=u(25, 60),
                 tau_h=u(60, 180), heat_drop=0.0, soft_heat=1.0, gall=0.0, tau_s=1e9)
        if form == "slip":          # lubricated metal thread: micro-slips before breakaway, rocking helps
            q["tau_b"] = ty * u(0.4, 1.4)
        elif form == "soft":        # polymer stem: softens before yield, no micro-slips; heat weakens it for good
            q["tau_b"] = ty * u(0.4, 0.95); q["rock_floor"] = 0.7; q["f_ms"] = 9.0; q["soft_heat"] = u(0.3, 0.5)
        elif form == "seized":      # cold-welded thread: rocking does nothing, breakaway above yield until heated
            q["tau_b"] = ty * u(1.1, 1.6); q["rock"] = 0.0; q["f_ms"] = 9.0
            q["heat_drop"] = 1.0 - ty * u(0.5, 0.75) / q["tau_b"]
        else:                       # galling: loose at first, running torque builds with travel; strips over tau_s
            q["tau_b"] = ty * u(0.15, 0.3); q["f_ms"] = 9.0
            q["tau_s"] = T_SPEC[c] * u(1.3, 1.8)
            q["gall"] = u(0.3, 0.5) * q["tau_s"] / math.pi
        p[c] = q
    return p


def build_xml(p):
    I0 = np.array([192.0, 267.0, 267.0]) * p["mass"] / 800.0 * p["inertia_scale"]
    off = p["products"] * I0.mean()
    ring = []
    n = 24
    for k in range(n):
        a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        ring.append(f'<geom type="capsule" size="{RING_T}" fromto="{RING_X} {RING_R*math.cos(a0):.4f} '
                    f'{RING_R*math.sin(a0):.4f} {RING_X} {RING_R*math.cos(a1):.4f} {RING_R*math.sin(a1):.4f}" '
                    f'class="cl" material="metal"/>')
    for k in range(8):
        a = math.radians(22.5 + 45 * k)
        ring.append(f'<geom type="capsule" size="0.008" fromto="-0.80 {0.45*math.cos(a):.4f} {0.45*math.sin(a):.4f} '
                    f'{RING_X+0.01} {RING_R*math.cos(a):.4f} {RING_R*math.sin(a):.4f}" class="cl"/>')
    caps = ""
    for c, h in (("co", 0.04), ("ci", 0.02)):
        r = 0.04 if c == "co" else 0.02
        caps += f"""
      <body name="{c}_t" pos="{VALVE[0]} {VALVE[1]} {VALVE[2]}">
        <joint name="{c}_t" type="hinge" axis="0 0 1" armature="0.2" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.001"/>
        <inertial pos="0 0 0.01" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
        <body name="{c}_h">
          <joint name="{c}_h" type="hinge" axis="0 0 1" armature="0.02"/>
          <inertial pos="0 0 0.01" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
          <geom type="cylinder" size="{r} {h/2}" pos="0 0 {h/2}" contype="0" conaffinity="0" rgba=".8 .6 .2 1"/>
          <site name="{c}_s" pos="0 0 {h}"/>
        </body>
      </body>"""
    return f"""
<mujoco model="sat_proto">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{DT}" gravity="0 0 0" integrator="implicitfast"/>
  <visual><headlight ambient="0 0 0" diffuse="0 0 0" specular="0 0 0"/><quality shadowsize="1024"/>
    <map znear="0.0002"/></visual>
  <asset>
    <texture name="mli" type="2d" file="{MLI_PNG}"/>
    <material name="mli" texture="mli" texrepeat="1 1" texuniform="true" specular="0.7" shininess="0.5"/>
    <material name="metal" rgba=".72 .72 .75 1" specular="1" shininess="0.9"/>
    <material name="dish" texture="mli" texrepeat="1 1" texuniform="true" rgba=".95 .95 1 1" specular="0.3" shininess="0.2"/>
  </asset>
  <default>
    <default class="sv"><geom contype="1" conaffinity="2" rgba=".5 .5 .55 1"/></default>
    <default class="cl"><geom contype="2" conaffinity="1" rgba=".75 .7 .5 1"/></default>
    <joint damping="1"/>
  </default>
  <worldbody>
    <light name="albedo" directional="true" dir="{-p['earth'][0]} {-p['earth'][1]} {-p['earth'][2]}" diffuse=".10 .11 .13"
           specular="0 0 0" castshadow="false"/>
    <light name="sun" directional="true" dir="{-p['sun'][0]} {-p['sun'][1]} {-p['sun'][2]}" diffuse="1.4 1.4 1.35" specular="0.6 0.6 0.6"
           castshadow="true"/>
    <body name="serv" pos="0 0 0">
      <freejoint name="serv"/>
      <inertial pos="0 0 0" mass="600" diaginertia="256 256 256"/>
      <geom type="box" size="{S_HALF} {S_HALF} {S_HALF}" class="sv"/>
      <camera name="nav" pos="{S_HALF+0.01} 0.3 0.5" xyaxes="0 -1 0 0 0 1" fovy="60"/>
      <light name="flood" pos="{S_HALF+0.02} 0 0.3" dir="1 0 0" directional="false" cutoff="35" exponent="2"
             diffuse="{FLOOD} {FLOOD} {FLOOD}" specular="0.3 0.3 0.3" attenuation="0 0 0.25" castshadow="false"/>
      <camera name="navL" pos="{S_HALF+0.01} {STEREO_B/2} 0.3" xyaxes="0 -1 0 0 0 1" fovy="{NAV_FOVY}"/>
      <camera name="navR" pos="{S_HALF+0.01} {-STEREO_B/2} 0.3" xyaxes="0 -1 0 0 0 1" fovy="{NAV_FOVY}"/>
      <geom type="cylinder" size="0.08 0.05" pos="{ARM_BASE[0]} 0 {S_HALF+0.05}" class="sv"/>
      <body name="a1" pos="{ARM_BASE[0]} {ARM_BASE[1]} {ARM_BASE[2]}">
        <joint name="j1" axis="0 0 1" armature="2" actuatorfrcrange="-{TRQ[0]} {TRQ[0]}"/>
        <inertial pos="0 0 0.1" mass="12" diaginertia=".1 .1 .05"/>
        <geom type="capsule" size="0.07" fromto="0 0 0 0 0 {L_SH}" class="sv"/>
        <body name="a2" pos="0 0 {L_SH}">
          <joint name="j2" axis="0 1 0" range="-2.4 2.4" armature="2" actuatorfrcrange="-{TRQ[1]} {TRQ[1]}"/>
          <inertial pos="0 0 0" mass="4" diaginertia=".02 .02 .02"/>
          <body name="a3">
            <joint name="j3" axis="0 0 1" armature="1" actuatorfrcrange="-{TRQ[2]} {TRQ[2]}"/>
            <inertial pos="0 0 {L_UP/2}" mass="12" diaginertia=".9 .9 .03"/>
            <geom type="capsule" size="0.06" fromto="0 0 0.08 0 0 {L_UP-0.08}" class="sv"/>
            <body name="a4" pos="0 0 {L_UP}">
              <joint name="j4" axis="0 1 0" range="-2.7 2.7" armature="1" actuatorfrcrange="-{TRQ[3]} {TRQ[3]}"/>
              <inertial pos="0 0 0" mass="3" diaginertia=".01 .01 .01"/>
              <body name="a5">
                <joint name="j5" axis="0 0 1" armature="0.5" actuatorfrcrange="-{TRQ[4]} {TRQ[4]}"/>
                <inertial pos="0 0 {L_FO/2}" mass="9" diaginertia=".6 .6 .02"/>
                <geom type="capsule" size="0.05" fromto="0 0 0.08 0 0 {L_FO-0.08}" class="sv"/>
                <body name="a6" pos="0 0 {L_FO}">
                  <joint name="j6" axis="0 1 0" range="-2.3 2.3" armature="0.5" actuatorfrcrange="-{TRQ[5]} {TRQ[5]}"/>
                  <inertial pos="0 0 0" mass="2" diaginertia=".005 .005 .005"/>
                  <body name="a7" pos="0 0 {L_WR}">
                    <joint name="j7" axis="0 0 1" armature="0.3" actuatorfrcrange="-{TRQ[6]} {TRQ[6]}"/>
                    <inertial pos="0 0 0.06" mass="4" diaginertia=".02 .02 .01"/>
                    <body name="hand" pos="0 0 0">
                      <geom name="palm" type="box" size="0.05 0.06 0.03" pos="0 0 0.06" class="sv"/>
                      <geom name="fa" type="box" size="0.02 0.008 0.05" pos="0 0.045 0.14" class="sv"/>
                      <geom name="fb" type="box" size="0.02 0.008 0.05" pos="0 -0.045 0.14" class="sv"/>
                      <site name="tcp" pos="0 0 {L_TCP}"/>
                      <camera name="wrist" pos="0.06 0 0.08" xyaxes="0 1 0 -0.97 0 0.26" fovy="70"/>
                      <camera name="wL" pos="0.06 {-WRIST_B/2} 0.08" xyaxes="0 1 0 1 0 0" fovy="{WRIST_FOVY}"/>
                      <camera name="wR" pos="0.06 {WRIST_B/2} 0.08" xyaxes="0 1 0 1 0 0" fovy="{WRIST_FOVY}"/>
                      <light name="wlight" pos="0.07 0 0.08" dir="0 0 1" directional="false" cutoff="45" exponent="1"
                             diffuse=".5 .5 .5" specular=".2 .2 .2" attenuation="0 0 1" castshadow="false"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    <body name="client" pos="6 0 0">
      <freejoint name="client"/>
      <inertial pos="{p['com'][0]} {p['com'][1]} {p['com'][2]}" mass="{p['mass']}"
                fullinertia="{I0[0]} {I0[1]} {I0[2]} {off[0]} {off[1]} {off[2]}"/>
      <geom name="bus" type="box" size="0.8 0.6 0.6" class="cl" material="mli"/>
      <geom name="mast" type="capsule" size="0.03" fromto="0 0.6 -0.2 0 0.85 -0.2" class="cl" material="metal"/>
      <geom name="instr" type="box" size="0.2 0.2 0.12" pos="0.35 0.15 0.72" class="cl" material="dish"/>
      <geom name="nozzles" type="cylinder" size="0.18 0.08" pos="0.88 -0.25 -0.25" zaxis="1 0 0" class="cl" material="mli"/>
      <geom name="dish" type="cylinder" size="0.35 0.02" pos="0 0.87 -0.2" zaxis="0 1 0" class="cl" material="dish"/>
      {''.join(ring)}
      <body name="flap" pos="{HINGE_X} 0 {VALVE[2]+0.002}">
        <joint name="flap" type="hinge" axis="0 -1 0" range="0 2.9" armature="0.05" damping="0.5" solreffriction="0.004 1" solimpfriction="0.99 0.999 0.001"/>
        <inertial pos="{FLAP_L/2} 0 0" mass="0.2" diaginertia="1e-3 1e-3 1e-3"/>
        <geom type="box" size="{FLAP_L/2} 0.1 0.003" pos="{FLAP_L/2} 0 0.003" contype="0" conaffinity="0" rgba=".85 .75 .3 1"/>
        <site name="tab" pos="{FLAP_L} 0 0.006"/>
      </body>
      {caps}
    </body>
  </worldbody>
  <equality>
    <weld name="grip" body1="hand" body2="client" active="false"/>
    <weld name="berth" body1="serv" body2="client" active="false" solref="{HOLD_SOLREF[0]} {HOLD_SOLREF[1]}" solimp="0.95 0.95 0.001"/>
    <weld name="tab" body1="hand" body2="flap" active="false"/>
    <weld name="co" body1="hand" body2="co_h" active="false" solref="0.005 1" solimp="0.99 0.99 0.001"/>
    <weld name="ci" body1="hand" body2="ci_h" active="false" solref="0.005 1" solimp="0.99 0.99 0.001"/>
    <weld name="port" body1="hand" body2="client" active="false"/>
  </equality>
  <actuator>
    {''.join(f'<position name="p{i}" joint="j{i}" kp="1"/>' for i in range(1, 8))}
    {''.join(f'<velocity name="v{i}" joint="j{i}" kv="1"/>' for i in range(1, 8))}
    <motor name="m7" joint="j7" ctrlrange="-40 40"/>
  </actuator>
</mujoco>"""


GAINS = {"stiff": (3000.0, 600.0), "track": (1500.0, 300.0), "soft": (30.0, 120.0), "limp": (0.0, 60.0)}


class Sim:
    def __init__(self, p, seed=0, init=None):
        p = params_from_json(p) if isinstance(p.get("com"), list) else p
        self.p = p
        self.seed = int(seed)
        self.rng = np.random.default_rng([int(seed) % 2 ** 32, int(seed) >> 32])
        self.m = mujoco.MjModel.from_xml_string(build_xml(p))
        self.d = mujoco.MjData(self.m)
        m, d = self.m, self.d
        self.bid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in
                    ("serv", "client", "hand", "flap", "co_h", "ci_h", "a1")}
        self.eid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, n) for n in
                    ("grip", "berth", "tab", "co", "ci", "port")}
        self.jq = {n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in
                   ("flap", "co_t", "co_h", "ci_t", "ci_h")}
        self.jv = {n: m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in
                   ("flap", "co_t", "co_h", "ci_t", "ci_h")}
        self.arm_q = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"j{i}")] for i in range(1, 8)])
        self.arm_v = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"j{i}")] for i in range(1, 8)])
        self.cq = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "client")]
        self.cv = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "client")]
        self.tcp = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.site = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n) for n in ("tab", "co_s", "ci_s")}
        self.fingers = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in ("fa", "fb")]
        self.cl_geoms = set(np.where(m.geom_bodyid == self.bid["client"])[0].tolist())
        self.bus_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "bus")
        # initial state
        q0 = np.array([0.0, 0.2, 0.0, 2.0, 0.0, 0.9, 0.0])
        d.qpos[self.arm_q] = q0
        init = init or {}
        cpos = init.get("client_pos", np.array([6.0, 0, 0]))
        d.qpos[self.cq:self.cq + 3] = cpos
        qc = self.rng.normal(size=4)
        d.qpos[self.cq + 3:self.cq + 7] = qc / np.linalg.norm(qc)
        mujoco.mj_forward(m, d)
        Rc = d.xmat[self.bid["client"]].reshape(3, 3)
        w = math.radians(p["omega_deg"]) * p["omega_axis"]
        d.qvel[self.cv + 3:self.cv + 6] = Rc.T @ w          # free joint angular velocity is in body frame
        dv = self.rng.normal(size=3)
        d.qvel[self.cv:self.cv + 3] = dv / np.linalg.norm(dv) * p["drift"]
        self.q_des = q0.copy()
        self.set_gains("stiff")
        d.ctrl[:7] = q0
        self.fuel = FUEL0
        self.t = 0.0
        self.grip_closed = False
        self.tool = "gripper"
        self.fail = None
        self.events = []
        self.max = {"ring_F": 0.0, "ring_M": 0.0, "strike": 0.0, "tab_F": 0.0}
        # flap / cap states
        self.flap = {"open": False, "peel": 0.0, "torn": False}
        self.cap = {}
        for c in ("co", "ci"):
            cp = p[c]
            self.cap[c] = dict(state="seated", stick=True, tau_b=cp["tau_b"], tau_b0=cp["tau_b"], h=0.0, hot=False,
                               ty_scale=1.0, th_ref=0.0, th_pk=0.0, stripped=False,
                               theta_p=0.0, dmg=0.0, sheared=False,
                               ms_timer=0, peak_loosen=0.0, removed=False, held=False, seat_torque=None,
                               last_peak_sign=0)
            self.m.dof_frictionloss[self.jv[c + "_t"]] = cp["tau_b"]
            # inner cap thread is covered by outer: it cannot turn until outer removed (lock via high friction)
        self.m.dof_frictionloss[self.jv["flap"]] = p["peel_M"]
        self.fill_done = 0.0
        self.tau_ff = np.zeros(7)
        self.grip_rel = None
        self.berthed = False
        self.heater = False
        self.duty = np.zeros(6); self.thr_on = np.zeros(6)

    # ------------------------------------------------------------------ helpers
    def set_gains(self, g, j7_torque_mode=False):
        kp, kv = GAINS[g] if isinstance(g, str) else g
        for i in range(7):
            k_p, k_v = kp, kv
            if i >= 4:
                k_p, k_v = kp * 0.3, kv * 0.3
            if i == 6 and j7_torque_mode:
                k_p, k_v = 0.0, 0.0
            self.m.actuator_gainprm[i, 0] = k_p
            self.m.actuator_biasprm[i, 1] = -k_p
            self.m.actuator_gainprm[7 + i, 0] = k_v
            self.m.actuator_biasprm[7 + i, 2] = -k_v

    def pose(self, b):
        return self.d.xpos[self.bid[b]].copy(), self.d.xmat[self.bid[b]].reshape(3, 3).copy()

    def tcp_pose(self):
        return self.d.site_xpos[self.tcp].copy(), self.d.site_xmat[self.tcp].reshape(3, 3).copy()

    def body_vel(self, b, local_pt=None):
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, self.bid[b], v, 0)
        w, lin = v[:3], v[3:]
        if local_pt is not None:
            R = self.d.xmat[self.bid[b]].reshape(3, 3)
            lin = lin + np.cross(w, R @ local_pt)
        return lin, w

    def site_vel(self, s):
        """(linear, angular) world velocity of a site from its Jacobian (mj_objectVelocity on the tcp site gave a
        wrong angular rate on this chain: 5.9 vs 8.8 deg/s by finite difference, see dbgw.py)."""
        jp = np.zeros((3, self.m.nv)); jr = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, jp, jr, s)
        return jp @ self.d.qvel, jr @ self.d.qvel

    def activate_weld(self, name, b1, b2, anchor_world):
        m, d = self.m, self.d
        e = self.eid[name]
        p1, R1, q1 = d.xpos[self.bid[b1]], d.xmat[self.bid[b1]].reshape(3, 3), d.xquat[self.bid[b1]]
        p2, R2, q2 = d.xpos[self.bid[b2]], d.xmat[self.bid[b2]].reshape(3, 3), d.xquat[self.bid[b2]]
        anchor = R2.T @ (anchor_world - p2)
        q1i = np.zeros(4)
        mujoco.mju_negQuat(q1i, q1)
        rq = np.zeros(4)
        mujoco.mju_mulQuat(rq, q1i, q2)
        m.eq_data[e, 0:3] = anchor
        m.eq_data[e, 3:6] = R1.T @ (anchor_world - p1)
        m.eq_data[e, 6:10] = rq
        m.eq_data[e, 10] = 1.0
        d.eq_active[e] = 1

    def weld_force(self, name):
        d = self.d
        e = self.eid[name]
        rows = np.where((d.efc_type[:d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id[:d.nefc] == e))[0]
        if len(rows) < 6:
            return np.zeros(3), np.zeros(3)
        f = d.efc_force[rows]
        return f[:3].copy(), f[3:6].copy()

    def wrist_tau(self):
        """j7 actuator torque (the tool torque the arm applies)."""
        return float(self.d.qfrc_actuator[self.arm_v[6]])

    # ------------------------------------------------------------------ control step
    def step(self, cmd):
        m, d = self.m, self.d
        if self.fail:
            return
        # thrusters (world frame), clipped, fuel
        f = np.clip(np.asarray(cmd.get("thrust_f", np.zeros(3)), float), -THR_F, THR_F)
        tq = np.clip(np.asarray(cmd.get("thrust_t", np.zeros(3)), float), -THR_T, THR_T)
        use = (np.abs(f).sum() + np.abs(tq).sum() / 0.8) * DTC
        if use > self.fuel:
            f, tq, use = f * 0, tq * 0, 0.0
        self.fuel -= use
        lim = np.concatenate([np.full(3, THR_F), np.full(3, THR_T)])
        u6 = np.concatenate([f, tq])
        self.duty = np.round(np.abs(u6) / lim / PULSE) * PULSE
        self.thr_on = np.sign(u6) * lim
        self.fuel += use                                    # charge the pulses actually fired instead
        use = float((self.duty * lim * np.array([1, 1, 1, 1 / 0.8, 1 / 0.8, 1 / 0.8])).sum() * DTC)
        if use > self.fuel:
            self.duty[:] = 0.0; use = 0.0
        self.fuel -= use
        # arm
        j7t = cmd.get("j7_torque")
        self.set_gains(cmd.get("gains", "track"), j7_torque_mode=j7t is not None)
        if "q_des" in cmd:
            d.ctrl[:7] = cmd["q_des"]
        d.ctrl[7:14] = cmd.get("qd_des", np.zeros(7))
        d.ctrl[14] = 0.0 if j7t is None else float(np.clip(j7t, -40, 40))
        self.tau_ff = np.clip(np.asarray(cmd.get("tau_ff", np.zeros(7)), float), -TRQ, TRQ)
        # gripper
        g = cmd.get("grip")
        if g == "close" and not self.grip_closed:
            self._close_gripper()
        elif g == "open" and self.grip_closed:
            self._open_gripper()
        if cmd.get("engage"):
            self._engage(cmd["engage"])
        if cmd.get("release"):
            self._release(cmd["release"])
        if cmd.get("berth"):
            self._try_berth()
        if cmd.get("tool_change"):
            self._tool_change(cmd["tool_change"])
        # joint servo: q_des is the target at the END of this control step; with a velocity feed-forward the
        # set-point moves along it inside the step (a staircase set-point made a stiff arm move in jumps)
        qd_ff = d.ctrl[7:14].copy()
        q_end = d.ctrl[:7].copy()
        self.heater = bool(cmd.get("heat", False))
        self._heat_update()
        for k in range(SUB):
            d.xfrc_applied[self.bid["serv"]] = np.where(k < self.duty * SUB, self.thr_on, 0.0)
            d.ctrl[:7] = q_end - qd_ff * (SUB - 1 - k) * DT
            self._substep()
            if self.fail:
                break
        self.t += DTC

    def _set_fingers(self, closed):
        y = 0.022 if closed else 0.045
        self.m.geom_pos[self.fingers[0], 1] = y
        self.m.geom_pos[self.fingers[1], 1] = -y

    def _close_gripper(self):
        self.grip_closed = True
        self._set_fingers(True)
        if self.tool != "gripper":
            return
        # grapple: ring lip between the fingers?
        tp, tR = self.tcp_pose()
        cp, cR = self.pose("client")
        if not self.d.eq_active[self.eid["grip"]] and not self.berthed:
            loc = cR.T @ (tp - cp)
            ang = math.atan2(loc[2], loc[1])
            lip = np.array([RING_X, RING_R * math.cos(ang), RING_R * math.sin(ang)])
            err = tR.T @ (cR @ lip + cp - tp)                  # lip in hand frame
            ax = cR @ np.array([1.0, 0, 0])
            u = cR @ np.array([0, math.cos(ang), math.sin(ang)])
            ok_geo = abs(err[0]) < 0.02 and abs(err[1]) < 0.02 and abs(err[2]) < 0.02 and \
                abs(tR[:, 1] @ ax) > math.cos(math.radians(10)) and (-tR[:, 2]) @ u > math.cos(math.radians(12))
            vl, wl = self.body_vel("client", lip)
            vh, wh = self.site_vel(self.tcp)
            dv, dw = np.linalg.norm(vl - vh), np.linalg.norm(wl - wh)
            self.events.append(("grapple_try", round(self.t, 1), np.round(err, 4).tolist(), round(dv, 4),
                                round(math.degrees(dw), 2), ok_geo))
            if ok_geo and dv < 0.03 and dw < math.radians(2.0):
                self.activate_weld("grip", "hand", "client", cR @ lip + cp)
                self.events.append(("grappled", round(self.t, 1)))
            return
        # flap tab
        if not self.flap["open"] or True:
            sp = self.d.site_xpos[self.site["tab"]]
            if np.linalg.norm(sp - tp) < 0.02 and not self.d.eq_active[self.eid["tab"]]:
                self.activate_weld("tab", "hand", "flap", sp.copy())
                self.m.eq_data[self.eid["tab"], 10] = 0.0        # a fabric tab: held at a point, free to pivot
                self.events.append(("tab_held", round(self.t, 1)))

    def _open_gripper(self):
        self.grip_closed = False
        self._set_fingers(False)
        for n in ("grip", "tab"):
            self.d.eq_active[self.eid[n]] = 0

    def _engage(self, which):
        """driver on a cap head (or seat for re-capping), nozzle on the port."""
        tp, tR = self.tcp_pose()
        cp, cR = self.pose("client")
        axis = cR @ np.array([0, 0, 1.0])
        if which in ("co", "ci"):
            if self.tool != "driver":
                return
            c = self.cap[which]
            sp = self.d.site_xpos[self.site[which + "_s"]]
            ok = np.linalg.norm(sp - tp) < 0.004 and (-tR[:, 2]) @ axis > math.cos(math.radians(3))
            if which == "ci" and not self.cap["co"]["removed"]:
                ok = False
            if ok and (c["state"] in ("seated",) or (c["state"] == "removed" and c["held"])):
                if c["state"] == "removed":
                    # re-cap: thread starts at the end of the thread run
                    c["state"] = "recap"
                    self.d.qpos[self.jq[which + "_t"]] = 2 * math.pi * N_TURNS[which]
                    self.d.qpos[self.jq[which + "_h"]] = c["theta_p"]
                    self.d.qvel[self.jv[which + "_t"]] = 0
                    self.d.qvel[self.jv[which + "_h"]] = 0
                    self.m.dof_frictionloss[self.jv[which + "_t"]] = self.p[which]["tau_run"]
                    c["stick"] = False
                    c["th_ref"] = c["th_pk"] = -2 * math.pi * N_TURNS[which]
                    mujoco.mj_forward(self.m, self.d)
                    sp = self.d.site_xpos[self.site[which + "_s"]]
                self.activate_weld(which, "hand", which + "_h", sp.copy())
                self.events.append(("engaged", which, round(self.t, 1)))
        elif which == "port":
            if self.tool != "nozzle" or not self.cap["ci"]["removed"]:
                return
            pp = cp + cR @ (VALVE + np.array([0, 0, 0.0]))
            if np.linalg.norm(pp - tp) < 0.004 and (-tR[:, 2]) @ axis > math.cos(math.radians(3)):
                self.activate_weld("port", "hand", "client", pp)
                self.events.append(("mated", round(self.t, 1)))

    def _release(self, which):
        e = self.eid[which]
        if not self.d.eq_active[e]:
            return
        self.d.eq_active[e] = 0
        if which in ("co", "ci"):
            c = self.cap[which]
            if c["state"] == "free":
                c["state"], c["removed"], c["held"] = "removed", True, True
                self.events.append(("removed", which, round(self.t, 1)))
            elif c["state"] == "recap":
                c["seat_torque"] = self._seat_torque(which)
                c["state"] = "reinstalled"
                c["held"] = False
                self.events.append(("reinstalled", which, round(self.t, 1), round(c["seat_torque"], 2)))
        if which == "port":
            self.events.append(("demated", round(self.t, 1), round(self.fill_done, 1)))

    def _seat_torque(self, c):
        th = self.d.qpos[self.jq[c + "_t"]]
        return self.p[c]["k_seat"] * max(0.0, -th)

    def _try_berth(self):
        if self.berthed:
            return
        sp, sR = self.pose("serv")
        cp, cR = self.pose("client")
        ring_c = cp + cR @ np.array([RING_X, 0, 0])
        tgt = sp + sR @ BERTH
        ang = math.degrees(math.acos(np.clip((cR[:, 0]) @ sR[:, 0], -1, 1)))
        vs, ws = self.body_vel("serv")
        vc, wc = self.body_vel("client")
        dv = np.linalg.norm(vc - vs)
        self.events.append(("berth_try", round(self.t, 1), round(float(np.linalg.norm(ring_c - tgt)), 4),
                            round(ang, 2), round(dv, 4)))
        if np.linalg.norm(ring_c - tgt) < 0.02 and ang < 3.0 and dv < 0.01:
            self.activate_weld("berth", "serv", "client", ring_c)
            self.berthed = True
            self.events.append(("berthed", round(self.t, 1)))

    def _tool_change(self, tool):
        sp, sR = self.pose("serv")
        tp, _ = self.tcp_pose()
        if self.grip_closed and self.tool == "gripper":
            return
        if any(self.d.eq_active[self.eid[n]] for n in ("tab", "co", "ci", "port", "grip")):
            return
        if np.linalg.norm(tp - (sp + sR @ CADDY)) < 0.03:
            self.tool = tool
            self.events.append(("tool", tool, round(self.t, 1)))

    # ------------------------------------------------------------------ physics per sub-step
    def _substep(self):
        m, d = self.m, self.d
        self._caps_pre()
        mujoco.mj_step(m, d)
        self._checks()

    def _heat_update(self):
        """driver heater: warms the cap it is engaged on (state h in 0..1, hidden time constant), else cools."""
        for c in ("co", "ci"):
            st, cp = self.cap[c], self.p[c]
            on = self.heater and self.tool == "driver" and self.d.eq_active[self.eid[c]]
            st["h"] += ((1.0 - st["h"]) / cp["tau_h"] if on else -st["h"] / 300.0) * DTC
            if cp["form"] == "soft" and st["h"] > 0.3 and not st["hot"]:
                st["hot"] = True                                    # polymer stem weakened for good
                st["ty_scale"] = cp["soft_heat"]
                self.events.append(("stem_softened", c, round(self.t, 1)))

    def tool_temp(self):
        """tool-tip temperature reading (deg C) of the engaged cap: observable."""
        for c in ("co", "ci"):
            if self.d.eq_active[self.eid[c]]:
                return 20.0 + 100.0 * self.cap[c]["h"]
        return 20.0

    def yield_now(self, c):
        st, cp = self.cap[c], self.p[c]
        return cp["tau_y"] * st["ty_scale"] * (1.0 - 0.5 * min(1.0, st["dmg"] / cp["d_max"]))

    def _stem(self, c, tw):
        """stem torque for twist tw; returns (tau, plastic_shift)."""
        st, cp = self.cap[c], self.p[c]
        ty, k = self.yield_now(c), cp["k_s"]
        if cp["form"] == "soft":                                    # progressive softening, flow at 0.97 ty
            x_max = math.atanh(0.97)
            x = k * tw / ty
            if abs(x) > x_max:
                return math.copysign(0.97 * ty, tw), tw - math.copysign(x_max * ty / k, tw)
            return ty * math.tanh(x), 0.0
        tau = k * tw
        if abs(tau) > ty:
            return math.copysign(ty, tw), tw - math.copysign(ty / k, tw)
        return tau, 0.0

    def _gall(self, c, th, direction):
        """galling build-up: running friction rises with travel since the last reversal (>= 0.3 rad back)."""
        st, cp = self.cap[c], self.p[c]
        x = direction * th
        if x > st["th_pk"]:
            st["th_pk"] = x
        if x < st["th_pk"] - 0.3:
            st["th_ref"] = x; st["th_pk"] = x
        return cp["gall"] * max(0.0, x - st["th_ref"])

    def _caps_pre(self):
        d, m = self.d, self.m
        d.qfrc_applied[:] = 0
        d.qfrc_applied[self.arm_v] = self.tau_ff
        for c in ("co", "ci"):
            st = self.cap[c]
            cp = self.p[c]
            jt, jh = self.jv[c + "_t"], self.jv[c + "_h"]
            qt, qh = self.jq[c + "_t"], self.jq[c + "_h"]
            if st["state"] in ("removed",):
                m.dof_frictionloss[jt] = 1e3
                continue
            if st["sheared"] or st["stripped"]:
                continue
            tw = d.qpos[qh] - st["theta_p"]
            tau, shift = self._stem(c, tw)
            if shift != 0.0:
                st["dmg"] += abs(shift)
                st["theta_p"] += shift
                if st["dmg"] > cp["d_max"]:
                    st["sheared"] = True
                    self.fail = f"{c}_sheared"
                    return
            d.qfrc_applied[jh] -= tau
            if c == "ci" and not self.cap["co"]["removed"]:
                m.dof_frictionloss[jt] = 1e3
                continue
            if cp["form"] == "galling" and st["state"] in ("seated", "recap") and not st["stick"] \
                    and abs(tau) > cp["tau_s"] and (st["state"] == "seated" or d.qpos[qt] > 0.05):
                st["stripped"] = True
                self.fail = f"{c}_stripped"
                return
            if st["state"] == "seated":
                vel = d.qvel[jt]
                if st["stick"]:
                    if cp["form"] == "seized":
                        st["tau_b"] = st["tau_b0"] * (1.0 - cp["heat_drop"] * st["h"])
                    # static friction as a true lock: a stiff spring at the stuck angle (MuJoCo's frictionloss is a
                    # soft constraint that creeps under load, which bent every cap's torque-twist line)
                    m.dof_frictionloss[jt] = 0.0
                    if "q_lock" not in st:
                        st["q_lock"] = float(d.qpos[qt])
                    hold = -STICK_K * (d.qpos[qt] - st["q_lock"]) - STICK_D * vel
                    d.qfrc_applied[jt] += float(np.clip(hold, -st["tau_b"] * 1.2, st["tau_b"] * 1.2))
                    if tau > 0:
                        st["peak_loosen"] = max(st["peak_loosen"], tau)
                    if tau < -0.3 * st["tau_b"] and st["peak_loosen"] > 0.45 * st["tau_b"]:
                        if cp["rock"] > 0:
                            st["tau_b"] = max(cp["rock_floor"] * cp["tau_b"], st["tau_b"] * (1 - cp["rock"]))
                        st["peak_loosen"] = 0.0
                    if tau > cp["f_ms"] * st["tau_b"] and st["ms_timer"] == 0:
                        rate = (tau / st["tau_b"] - cp["f_ms"]) / (1 - cp["f_ms"]) * 20.0
                        if self.rng.random() < rate * DT:
                            st["ms_timer"] = 3
                    if st["ms_timer"] > 0:
                        st["q_lock"] += MS_STEP / 3.0              # a micro-slip: the thread jumps ~2 mrad
                        st["ms_timer"] -= 1
                    if tau > st["tau_b"]:
                        st["stick"] = False
                        st.pop("q_lock", None)
                        st["th_ref"] = st["th_pk"] = d.qpos[qt]
                        m.dof_frictionloss[jt] = 0.55 * st["tau_b"] + cp["tau_run"]
                        self.events.append(("breakaway", c, round(self.t, 1), round(tau, 2)))
                else:
                    if d.qpos[qt] > 0.3:
                        m.dof_frictionloss[jt] = cp["tau_run"] + self._gall(c, d.qpos[qt], 1.0)
                    if d.qpos[qt] >= 2 * math.pi * N_TURNS[c]:
                        st["state"] = "free"
                        m.dof_frictionloss[jt] = 0.0
                        self.events.append(("thread_free", c, round(self.t, 1)))
            elif st["state"] == "free":
                pass
            elif st["state"] == "recap":
                th = d.qpos[qt]
                m.dof_frictionloss[jt] = cp["tau_run"] + (self._gall(c, th, -1.0) if th > 0.05 else 0.0)
                if th < 0:
                    d.qfrc_applied[jt] += -cp["k_seat"] * th
            elif st["state"] == "reinstalled":
                m.dof_frictionloss[jt] = 50.0
        # flap peel: rate-dependent latch (frictionloss) until peeled 0.45 rad
        if not self.flap["open"]:
            w = abs(d.qvel[self.jv["flap"]])
            m.dof_frictionloss[self.jv["flap"]] = self.p["peel_M"] * (1 + w / self.p["peel_w0"])
            if d.qpos[self.jq["flap"]] > 0.45:
                self.flap["open"] = True
                m.dof_frictionloss[self.jv["flap"]] = 0.05
                self.events.append(("flap_open", round(self.t, 1)))

    def _checks(self):
        d = self.d
        if d.eq_active[self.eid["grip"]]:
            F, M = self.weld_force("grip")
            self.max["ring_F"] = max(self.max["ring_F"], np.linalg.norm(F))
            self.max["ring_M"] = max(self.max["ring_M"], np.linalg.norm(M))
            if np.linalg.norm(F) > self.p["ring_F"] or np.linalg.norm(M) > self.p["ring_M"]:
                self.fail = "ring_overload"
        if d.eq_active[self.eid["tab"]] and not self.flap["open"]:
            F, _ = self.weld_force("tab")
            self.max["tab_F"] = max(self.max["tab_F"], np.linalg.norm(F))
            if np.linalg.norm(F) > self.p["tear_ratio"] * self.p["peel_M"] / FLAP_L:
                self.fail = "flap_torn"
        if d.eq_active[self.eid["port"]]:
            F, _ = self.weld_force("port")
            cR = d.xmat[self.bid["client"]].reshape(3, 3)
            ax = cR[:, 2]
            fa = abs(F @ ax)
            side = np.linalg.norm(F - (F @ ax) * ax)
            if side > SIDE_MAX:
                self.fail = "seal_side_load"
            elif PRELOAD[0] <= fa <= PRELOAD[1]:
                self.fill_done += DT
        # strikes: any contact between servicer side and client bus / ring with large force
        for i in range(d.ncon):
            con = d.contact[i]
            g1, g2 = con.geom1, con.geom2
            if g1 in self.cl_geoms or g2 in self.cl_geoms:
                other = g2 if g1 in self.cl_geoms else g1
                f6 = np.zeros(6)
                mujoco.mj_contactForce(self.m, d, i, f6)
                self.max["strike"] = max(self.max["strike"], f6[0])
                if f6[0] > STRIKE_N and other not in self.fingers:
                    self.fail = "strike"
        # client lost
        cp = d.xpos[self.bid["client"]]
        sp = d.xpos[self.bid["serv"]]
        if np.linalg.norm(cp - sp) > 12.0:
            self.fail = "client_lost"

    # ------------------------------------------------------------------ outcome
    def outcome(self):
        if self.fail:
            return False, self.fail
        for c in ("co", "ci"):
            st = self.cap[c]
            if st["state"] != "reinstalled":
                return False, f"{c}_not_reinstalled"
            if st["seat_torque"] < 0.9 * T_SPEC[c]:
                return False, f"{c}_underseated_leak"
        if self.fill_done < TRANSFER_S:
            return False, "transfer_incomplete"
        return True, "done"


# ---------------------------------------------------------------------------------------------- the reference's truth
CAP_KEYS = ("state", "stick", "tau_b", "tau_b0", "h", "hot", "ty_scale", "th_ref", "th_pk", "stripped", "theta_p",
            "dmg", "sheared", "ms_timer", "peak_loosen", "removed", "held", "seat_torque", "last_peak_sign", "q_lock")


def _js(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    return v


def truth_state(sim):
    """Everything the privileged reference reads, as JSON (a token run only)."""
    d, m = sim.d, sim.m
    return {"t": float(sim.t), "qpos": d.qpos.tolist(), "qvel": d.qvel.tolist(), "eq_active": d.eq_active.tolist(),
            "eq_data": m.eq_data.tolist(), "fric": m.dof_frictionloss.tolist(),
            "cap": {c: {k: _js(v) for k, v in sim.cap[c].items() if k in CAP_KEYS} for c in ("co", "ci")},
            "flap": {k: _js(v) for k, v in sim.flap.items()}, "berthed": bool(sim.berthed), "tool": sim.tool,
            "grip_closed": bool(sim.grip_closed), "fill_done": float(sim.fill_done), "fuel": float(sim.fuel),
            "fail": sim.fail, "p": params_to_json(sim.p), "seed": sim.seed}


def load_truth(sim, T):
    """Put a truth_state into a Sim built from the same client values (the reference's shadow copy)."""
    d, m = sim.d, sim.m
    d.qpos[:] = T["qpos"]
    d.qvel[:] = T["qvel"]
    d.eq_active[:] = T["eq_active"]
    m.eq_data[:] = np.asarray(T["eq_data"], float)
    m.dof_frictionloss[:] = T["fric"]
    for c in ("co", "ci"):
        sim.cap[c].update(T["cap"][c])
        if "q_lock" not in T["cap"][c]:
            sim.cap[c].pop("q_lock", None)
    sim.flap.update(T["flap"])
    sim.t, sim.berthed, sim.tool = T["t"], T["berthed"], T["tool"]
    sim.grip_closed, sim.fill_done, sim.fuel, sim.fail = T["grip_closed"], T["fill_done"], T["fuel"], T["fail"]
    sim._set_fingers(sim.grip_closed)
    mujoco.mj_forward(m, d)

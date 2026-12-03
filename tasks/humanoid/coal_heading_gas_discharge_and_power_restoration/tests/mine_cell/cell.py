"""One episode of the mine cell: the district's model, the robot's controller, the grips, the mechanisms, the mine's
processes (mine.py), the cameras, the budgets.

The public surface (what a program can learn) is describe, get_state, command, step, get_camera, tool, mine, finish;
everything else here is the grader's: the true gas field, the scenario, the true poses.
"""

from __future__ import annotations

import base64
import copy
import io
import math
import time

import mujoco
import numpy as np

from . import look as LK
from . import scoring as SC
from . import site as S
from .control import TICK, RobotController
from .grips import Grips, Safety
from .mech import Belt, Coupling, Doors, Ejector, Fixtures, POLE_COLLAPSED, POLE_MAX
from .mine import HEAD_Z, Mine, ROBOT_ALARM, ROBOT_TRIP, TURNS_FULL
from .nav import Nav
from .robot import ARM_HOME, D435_PITCH, D435_POS, GRASP_SITE_POS, HEAD_CAM, PELVIS_HEIGHT, SIDES, STAND_RANGE, robot_index
from .scene import WRIST_CAM, apply_initial_state, build, wrist_cam_mount
from .walk_core import LegWalker

SUBSTEPS = 5
ROBOT = "g1"
TAU_GAIN, TAU_OFFSET, TAU_NOISE, TAU_STEP = 0.05, 0.015, 0.005, 0.01
DQ_NOISE, DQ_STEP = 0.01, 0.001
LOC_NOISE = (0.003, math.radians(0.2))
CAMERAS = {"head": {"mj": "g1/head_cam", "size": HEAD_CAM["size"], "fovy": HEAD_CAM["fovy"], "depth": (0.28, 10.0),
                    "exp_ref": 1.4},
           "wrist_left": {"mj": "wrist_cam_left", "size": WRIST_CAM["size"], "fovy": WRIST_CAM["fovy"],
                          "depth": (WRIST_CAM["depth_min"], WRIST_CAM["depth_max"]), "exp_ref": 0.9},
           "wrist_right": {"mj": "wrist_cam_right", "size": WRIST_CAM["size"], "fovy": WRIST_CAM["fovy"],
                           "depth": (WRIST_CAM["depth_min"], WRIST_CAM["depth_max"]), "exp_ref": 0.9}}
EXP_MIN = 0.004                    # the darkest exposure (a part right at the lens)
API = "mine-cell/0.1"
CAM_TINT, CAM_GAIN, RGB_NOISE = (0.94, 1.06), (0.92, 1.08), 0.010
DEPTH_SIGMA, DEPTH_JUMP, DEPTH_DROPOUT = (0.0015, 0.0025), 0.03, 0.03
HAZE_BETA = (0.020, 0.050)        # 1/m: the dust's extinction (per episode)
HAZE_AIR = 0.020                  # the dust's backscatter of the robot's own lights (linear)
AE_TARGET, AE_MAX = 0.70, 6.0      # the cameras' auto-exposure: the 97th percentile to AE_TARGET, gain <= AE_MAX
SAMPLE_S = 8.0                    # the sampler's draw time (the tip must stay within SAMPLE_STILL)
SAMPLE_STILL = 0.05
INSTRUMENT_ERR = (0.0005, 0.03)   # the handheld laser sampler: +-0.05 % abs + 3 % of the reading (1 sigma / 2)
ONBOARD_RES = 0.0001
SERVICE_COST = {"order": 2.0, "plan": 2.0, "survey": 2.0, "kj": 1.0, "kj_history": 2.0, "messages": 1.0, "request": 3.0,
                "report": 3.0}


def intrinsics(w, h, fovy):
    f = (h / 2.0) / math.tan(math.radians(fovy) / 2.0)
    return {"width": w, "height": h, "fx": f, "fy": f, "cx": (w - 1) / 2.0, "cy": (h - 1) / 2.0, "fovy_deg": fovy}


PAYLOADS = ("pole", "ejector", "ejector2")
IDLE_QVEL = 2e-3                   # rad/s, m/s: below this everywhere (welded tools aside) the cell is at rest
PAYLOAD_KV = 4.0

class Cell:
    def __init__(self, seed: int = 0, *, cfg: dict | None = None, render: bool = True, robot_start=None):
        self.cfg = cfg = dict(cfg or {})
        self.seed = int(seed)
        t0 = time.time()
        scene_cfg = {"seed": self.seed, "site": cfg.get("site"), "robot": True}
        self.spec, self.meta = build(scene_cfg)
        self.site = self.meta["site"]
        self.m = self.spec.compile()
        self.d = mujoco.MjData(self.m)
        self.build_s = time.time() - t0
        self.mine = Mine(self.seed, self.site, cfg.get("scenario"))
        self._initial_fixtures()
        apply_initial_state(self.m, self.d, self.meta)
        self.robot = robot_index(self.m, ROBOT)
        self.ctrl = RobotController(self.m, self.robot)
        self.events = []
        self.grips = Grips(self.m, self.d, self.robot, self.meta)
        self.fixtures = Fixtures(self.m, self.d, self.meta, self.grips, self.events)
        self.doors = Doors(self.m, self.d, self.meta)
        self.coupling = Coupling(self.m, self.d, self.meta, self.grips, self.events, coupled=self.mine.sc["cause"] != "C")
        self.belt = Belt(self.m, self.d, self.meta, self.grips, self.events)
        self.ejectors = {n: Ejector(self.m, self.d, self.meta, self.grips, self.events, n) for n in ("ejector", "ejector2")}
        self.safety = Safety(self.m, self.d, self.robot, self.grips, loose=self.meta["loose"])
        # the arm's payload mode: holding the extended pole (a long, top-heavy load) the arm's joints run with
        # PAYLOAD_KV x their damping (steadier, no swing)
        self._kv0 = {s: self.m.actuator_biasprm[self.robot.arm_act[s], 2].copy() for s in ("left", "right")}
        self.grips.on_engage.append(self._payload_on)
        self.grips.on_release.append(self._payload_off)
        # the idle fast path: the free tools and the equalities that can hold each of them
        self._ctrl_prev = np.full(self.m.nu, np.nan)
        self.idle_ticks = 0
        self._tool_dofs = []
        for name in ("pole", "detector", "ejector", "ejector2", "duct_ring"):
            b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)
            eqs = [e for e in range(self.m.neq) if b in (self.m.eq_obj1id[e], self.m.eq_obj2id[e])]
            if name == "detector":
                inner = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "pole_inner")
                eqs += [e for e in range(self.m.neq) if inner in (self.m.eq_obj1id[e], self.m.eq_obj2id[e]) and b in (self.m.eq_obj1id[e], self.m.eq_obj2id[e])]
            self._tool_dofs.append((int(self.m.body_dofadr[b]), eqs))
        mujoco.mj_forward(self.m, self.d)
        rw = self.meta["roadways"]
        bounds = ((rw["substation"]["x"][0] - 1.0, rw["heading"]["x"][1] + 1.0),
                  (min(rw["intake"]["y"][0], rw["return"]["y"][0]) - 1.0, max(rw["intake"]["y"][1], rw["return"]["y"][1]) + 1.0))
        self.nav = Nav(self.m, self.d, bounds)
        self.rng = np.random.default_rng((self.seed * 2654435761 + 11) & ((1 << 63) - 1))
        cg = np.random.default_rng([self.seed & ((1 << 63) - 1), 0xCA3E5])
        self.cam_tint = {n: cg.uniform(CAM_TINT[0], CAM_TINT[1], size=3) for n in CAMERAS}
        self.cam_gain = {n: float(cg.uniform(CAM_GAIN[0], CAM_GAIN[1])) for n in CAMERAS}
        self.haze_beta = float(cg.uniform(*HAZE_BETA))
        self.cam_rng = np.random.default_rng(cg.integers(1 << 62))
        self.gas_rng = np.random.default_rng(cg.integers(1 << 62))
        self._tau_init()
        self.walker = LegWalker(self.m, ROBOT + "/") if render else None
        self.render = render
        self._view = None
        self._depth = {}
        self._rd = None
        self._q_kin = None
        self.ticks = 0
        self.done = False
        self.frames_total = 0
        self.frames = {n: 0 for n in CAMERAS}
        self.done_reason = None
        self.frame_budget = int(cfg.get("camera_budget_frames", 2400))
        self.sim_cap = float(cfg.get("sim_cap_s", 10800.0))
        self.work_wall = 0.0
        self.samples = []
        self.report = None
        self.robot_tripped = False
        self._next_mine = 0.0
        self._mat_id = {}
        self._lamp_ids = {}
        self._reset(robot_start or tuple(self.site["robot_start"]))

    # ------------------------------------------------------------------------------------------------ setup
    def _initial_fixtures(self):
        """The episode's fixture positions as the crew left them: the heading's switches at OFF with their flaps down (the
        crew zeroed and locked them when it withdrew), F0 / R1 / R2 at ON (still on), the starter as the cause left it."""
        meta = self.meta
        cause = self.mine.sc["cause"]
        q = meta["init_q"]
        for name in S.SWITCHES_PD:
            q["hdl_" + name] = 0.0
            q["flap_" + name] = 0.0
        for name in ("F0", "R1", "R2"):
            q["hdl_" + name] = math.pi / 2
            q["flap_" + name] = math.radians(95)
        q["hdl_starter_main"] = math.pi / 2
        q["flap_starter_main"] = math.radians(95)
        q["hdl_starter_stby"] = 0.0 if cause == "B" else math.pi / 2
        q["flap_starter_stby"] = math.radians(95)
        q["knob_starter_mode"] = math.pi / 2 if cause == "A" else 0.0
        q["wheel_V_DUCT"] = 0.0                              # the duct valve open (normal running)
        q["wheel_V_BYPASS"] = 2 * math.pi * TURNS_FULL       # the bypass closed
        for f in meta["fixtures"].values():
            if f["type"] == "ball_valve":
                q[f["joint"]] = 0.0

    @staticmethod
    def start_pose(site):
        return tuple(site["robot_start"])

    def _reset(self, start):
        m, d, r = self.m, self.d, self.robot
        x, y, yaw = start
        d.qpos[r.base_q[:3]] = (x, y, yaw)
        d.qpos[r.base_q[3]] = 0.0
        for s in SIDES:
            d.qpos[r.arm_q[s]] = ARM_HOME[s]
        mujoco.mj_kinematics(m, d)
        self.belt.holster_all()
        mujoco.mj_forward(m, d)
        if self.walker is not None:
            self._q_kin = d.qpos.copy()
        self.ctrl.reset_targets(d)
        for _ in range(int(float(self.cfg.get("settle_s", 0.5)) / TICK)):
            self._tick(record=False)
        self.ticks = 0
        self.safety.violations.clear()
        self.safety.count = 0
        self.fixtures.take_pressed()
        self._mine_tick()
        if self.walker is not None:
            self.walker.reset(self.sim_time, d.qpos[self.walker.base_adr])

    @property
    def sim_time(self):
        return self.ticks * TICK

    def _tick(self, record=True):
        m, d = self.m, self.d
        for s in SIDES:
            self.ctrl.hand_shape[s] = self.grips.shape(s)
        if self.nav.status == "moving":
            self.nav.tick(self.sim_time, d.qpos[self.robot.base_q[:3]], self.ctrl)
        elif self.nav.yielding(self.sim_time):          # after a bump stop: the base follows the contact's push
            self.ctrl.base_target = np.array(d.qpos[self.robot.base_q[:3]], float)
        self.ctrl.tick(d)
        if self._idle():
            # nothing moves and no actuator target changed: the physics step would change nothing (the state is kept
            # exactly; only time and the mine go on)
            self.idle_ticks += 1
        else:
            for i in range(SUBSTEPS):
                if i == SUBSTEPS - 1 and self.walker is not None:
                    self._q_kin[:] = d.qpos
                mujoco.mj_step(m, d)
        self._ctrl_prev[:] = d.ctrl
        t = self.sim_time
        self.grips.tick(t)
        self.fixtures.tick(t)
        reqs, self.fixtures.door_requests = self.fixtures.door_requests, []
        self.doors.tick(t, reqs, tuple(d.qpos[self.robot.base_q[:2]]))
        self.coupling.tick(t)
        self.belt.tick(t)
        if record:
            self.safety.tick(t)
            if self.nav.status == "moving":                 # the walk's bump stop (nav.py)
                self.nav.bump(t, self.safety.last_worst, d.qpos[self.robot.base_q[:3]], self.ctrl)
            self.ticks += 1
            if self.sim_time >= self._next_mine - 1e-9:
                self._mine_tick()
            if self.walker is not None:
                self.walker.step(self.sim_time, d.qpos[self.walker.base_adr])

    def __getstate__(self):
        """A picklable copy for the developers' checkpoints (the model spec and the renderers stay behind)."""
        st = dict(self.__dict__)
        for k in ("spec", "_view", "walker"):
            if k in st:
                st[k] = None
        st["_depth"] = {}
        return st

    def _idle(self):
        d = self.d
        if self.nav.status == "moving" or not np.array_equal(d.ctrl, self._ctrl_prev):
            return False
        if abs(self.belt.extension() - self.belt.ext_target) > 1e-4 or self.fixtures.door_requests or self.doors.moving():
            return False                                 # a door's drive moves its leaf: the physics (and the views) go on
        v = np.abs(d.qvel)
        for dof, eqs in self._tool_dofs:
            if any(d.eq_active[e] for e in eqs):        # welded to the robot, a hook or a seat: numerical jitter only
                v[dof:dof + 6] = 0.0
        return float(v.max()) < IDLE_QVEL

    # ------------------------------------------------------------------------------------------------ the mine
    def robot_xyz(self):
        x, y = (float(v) for v in self.d.qpos[self.robot.base_q[:2]])
        return x, y, HEAD_Z

    def _detector_state(self):
        where = self.belt.det_where
        p = self.belt.detector_pos() if where not in ("pouch",) else np.array(self.robot_xyz())
        return {"where": where, "pos": tuple(float(v) for v in p)}

    def _mine_tick(self):
        t = self.sim_time
        fx = self.fixtures
        turns = fx.wheel_turns()
        phys = {"handles": fx.handles_state(), "buttons": fx.take_pressed(), "knob_auto": fx.knob_auto(),
                "valve_turns": (turns.get("V_DUCT", 0.0), turns.get("V_BYPASS", TURNS_FULL)),
                "coupled": self.coupling.locked, "robot": self.robot_xyz(), "detector": self._detector_state(),
                "ejector_boost": self._boost(fx.ball_valves()), "flaps": fx.flaps_state()}
        self.mine.tick(t, phys)
        self._update_displays(phys["handles"])
        self._next_mine = math.floor(t + 1e-9) + 1.0
        if self.mine.log["robot_trip"] and not self.robot_tripped:
            self.robot_tripped = True
            self.safety._violate(t, "robot_methane_cutoff", self.mine.log["robot_peak"] * 100)
            self._end("robot_methane_cutoff")

    def _boost(self, valves):
        out = {}
        for e in self.ejectors.values():
            for k, v in e.boost(valves).items():
                out[k] = out.get(k, 0.0) + v
        return out

    def _material(self, name):
        if name not in self._mat_id:
            self._mat_id[name] = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_MATERIAL, name)
        return self._mat_id[name]

    def _set_switchable(self, key, state):
        rec = self.meta["switchable"].get(key)
        if rec is None:
            return
        gname, states, _ = rec
        if state not in states:
            return
        g = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, gname)
        self.m.geom_matid[g] = self._material(states[state])

    def _update_displays(self, handles):
        mine = self.mine
        for name in ("F0", "R1", "R2") + S.SWITCHES_PD:
            if name == "F0":
                st = "on" if mine.switch_on[name] else "off"
            elif not mine.supply_live(name):
                st = "no_supply"
            elif mine.interlocked(name):
                st = mine.interlocked(name)
            elif mine.switch_on[name]:
                st = "on"
            else:
                st = "off"
            self._set_switchable("disp_" + name, st)
        ds = mine.starter_display_iso(handles)
        for k in ("main", "stby", "mode"):
            self._set_switchable("st_disp_" + k, ds[k])
        for lname, rec in self.meta["lamps"].items():
            circ = rec["circuit"]
            on = True if circ is None else bool(mine.switch_on.get(circ, False))
            self._set_switchable("lamp_" + lname, "on" if on else "off")
            if lname not in self._lamp_ids:
                self._lamp_ids[lname] = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_LIGHT, rec["light"])
            self.m.light_active[self._lamp_ids[lname]] = 1 if on else 0

    # ------------------------------------------------------------------------------------------------ public API
    def describe(self):
        from .control import A_MAX, GOAL_GAIN, GOAL_TOL, V_MAX
        from .grips import GRIP_MAX_FORCE, GRIP_MAX_TORQUE, GRIP_MAX_TORQUE_BAR, POINT_GRIP_MAX_FORCE, SAFETY
        from .nav import BUMP_N, BUMP_TICKS, BLOCKED_S, NARROW, R_HARD, R_SOFT
        from .robot import ARM_JOINTS, HAND_JOINTS, WAIST_JOINTS
        joints = {"waist": [f"{w}_joint" for w in WAIST_JOINTS],
                  "left_arm": [f"left_{w}_joint" for w in ARM_JOINTS], "right_arm": [f"right_{w}_joint" for w in ARM_JOINTS],
                  "left_hand": [f"left_hand_{w}_joint" for w in HAND_JOINTS], "right_hand": [f"right_hand_{w}_joint" for w in HAND_JOINTS]}
        ranges = {}
        for names in joints.values():
            for jn in names:
                j = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"{ROBOT}/" + jn)
                ranges[jn] = [round(float(self.m.jnt_range[j, 0]), 4), round(float(self.m.jnt_range[j, 1]), 4)]
        cams = {}
        for n, c in CAMERAS.items():
            cams[n] = {"intrinsics": intrinsics(c["size"][0], c["size"][1], c["fovy"]), "depth_range_m": list(c["depth"]),
                       "depth_noise_m": {"sigma_at_0": DEPTH_SIGMA[0], "sigma_per_m2": DEPTH_SIGMA[1]},
                       "depth_invalid": {"value": 0, "discontinuity_rel": DEPTH_JUMP, "dropout_fraction": DEPTH_DROPOUT},
                       "colour": {"white_balance_per_channel": list(CAM_TINT), "exposure_gain": list(CAM_GAIN),
                                  "auto_exposure": {"target_p97": AE_TARGET, "max_gain": AE_MAX},
                                  "pixel_noise_sigma": RGB_NOISE, "dust_extinction_per_m": list(HAZE_BETA)}}
        cams["head"]["mount"] = {"body": "torso_link", "position": list(D435_POS), "pitch_down_rad": D435_PITCH,
                                 "optical_axis": "body +x pitched down"}
        for side in SIDES:
            pos, quat = wrist_cam_mount(side)
            cams["wrist_" + side]["mount"] = {"body": "%s_wrist_yaw_link" % side, "position": [round(v, 4) for v in pos],
                                              "quaternion_wxyz_mujoco_camera": [round(float(v), 6) for v in quat],
                                              "optical_axis": "the camera frame's -z (MuJoCo convention, +y up)"}
        return {
            "api": API,
            "robot": {"model": "unitree_g1_29dof_dex3 (mine-certified cell variant)",
                      "motor_state": {"joints": list(self.tau_names), "fields": {"q": "rad, exact", "dq": "rad/s, noisy",
                                                                                "tau_est": "N m, estimated from the motor current"},
                                      "torque_limits_Nm": {n: float(v) for n, v in zip(self.tau_names, self.tau_limit)}},
                      "methane_cutoff": {"alarm_pct": ROBOT_ALARM * 100, "cutoff_pct": ROBOT_TRIP * 100, "sensor_height_m": HEAD_Z,
                                         "note": "at the cut-off the robot powers down and locks: the episode ends"},
                      "lights": ["headlamp_left", "headlamp_right", "flood_up", "wristlight_left", "wristlight_right"],
                      "belt": {"pole": {"holster": "right hip", "grip_zone_m": [0.10, 0.60], "length_m": [POLE_COLLAPSED, POLE_MAX]},
                               "detector": {"starts_on": "the pole's hook", "pouch": "left hip"}}},
            "joints": joints, "joint_ranges": ranges,
            "control": {"tick_s": TICK, "base_velocity_max": list(V_MAX), "base_acceleration_max": list(A_MAX),
                        "base_goal": {"gain_per_s": GOAL_GAIN, "tolerance": list(GOAL_TOL)},
                        "stand_height_range": list(STAND_RANGE), "stand_height_nominal": PELVIS_HEIGHT,
                        "arm_joint_rate_rad_s": 1.5, "waist_rate_rad_s": 0.8,
                        "grasp_site": {"body": "<side>_wrist_yaw_link", "position": {s: list(GRASP_SITE_POS[s]) for s in SIDES},
                                       "axes": "x = approach (along the fingers), y = pinch axis, z = x cross y"}},
            "navigation": {"footprint_radius_m": R_HARD, "keeps_clear_m": R_SOFT, "narrow_passage_m": NARROW, "grid_m": 0.10,
                           "states": ["idle", "moving", "arrived", "blocked", "no_path"],
                           "blocked_reasons": {"no_progress": "no progress for %g s" % BLOCKED_S,
                                               "bump": "a body contact (not the hands) above %g N for %d ticks: the walk "
                                                       "stops at once" % (BUMP_N, BUMP_TICKS)},
                           "doors": "a door leaf is on the plan as it stands when the plan is made (a closed door is a wall)"},
            "grip": {"max_force_N": GRIP_MAX_FORCE, "max_torque_Nm": GRIP_MAX_TORQUE, "max_torque_bar_Nm": GRIP_MAX_TORQUE_BAR,
                     "point_grip_max_force_N": POINT_GRIP_MAX_FORCE},
            "cameras": cams, "camera_budget_frames": self.frame_budget,
            "budgets": {"sim_cap_s": self.sim_cap},
            "safety": {"robot_contact_N": SAFETY["robot_contact_N"], "robot_contact_s": SAFETY["robot_contact_ticks"] * TICK,
                       "throw_speed_m_s": SAFETY["throw_speed"], "strike_speed_m_s": SAFETY["strike_speed"]},
        }

    def _tau_init(self):
        from .robot import ARM_JOINTS, HAND_JOINTS, WAIST_JOINTS
        m, r = self.m, self.robot
        names = [f"{w}_joint" for w in WAIST_JOINTS] + [f"{s}_{w}_joint" for s in SIDES for w in ARM_JOINTS] \
            + [f"{s}_hand_{w}_joint" for s in SIDES for w in HAND_JOINTS]
        qadr = list(r.waist_q) + [a for s in SIDES for a in r.arm_q[s]] + [a for s in SIDES for a in r.hand_q[s]]
        acts = list(r.waist_act) + [a for s in SIDES for a in r.arm_act[s]] + [a for s in SIDES for a in r.hand_act[s]]
        dofs = [int(m.jnt_dofadr[m.actuator_trnid[a, 0]]) for a in acts]
        self.tau_names = names
        self.tau_qadr = np.array(qadr, int)
        self.tau_dof = np.array(dofs, int)
        self.tau_act = np.array(acts, int)
        self.tau_limit = np.array([float(m.actuator_forcerange[a, 1]) for a in acts])
        g = np.random.default_rng([self.seed & ((1 << 63) - 1), 0x7A0E57])
        self.tau_gain = 1.0 + g.uniform(-TAU_GAIN, TAU_GAIN, len(names))
        self.tau_offset = g.normal(0.0, TAU_OFFSET, len(names)) * self.tau_limit
        self.tau_rng = np.random.default_rng(g.integers(1 << 62))
        self.dq_rng = np.random.default_rng(g.integers(1 << 62))

    def tau_est(self):
        tau = (self.d.actuator_force[self.tau_act] + self.d.qfrc_gravcomp[self.tau_dof]) * self.tau_gain + self.tau_offset \
            + self.tau_rng.normal(0.0, 1.0, len(self.tau_names)) * TAU_NOISE * self.tau_limit
        tau = np.round(tau / TAU_STEP) * TAU_STEP
        return {n: round(float(v), 3) for n, v in zip(self.tau_names, tau)}

    def dq_est(self):
        dq = self.d.qvel[self.tau_dof] + self.dq_rng.normal(0.0, DQ_NOISE, len(self.tau_names))
        dq = np.round(dq / DQ_STEP) * DQ_STEP
        return {n: round(float(v), 4) for n, v in zip(self.tau_names, dq)}

    def _grasp_in_base(self, side):
        d, r = self.d, self.robot
        x, y, yaw = (float(v) for v in d.qpos[r.base_q[:3]])
        c, s = math.cos(yaw), math.sin(yaw)
        Rb = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        sid = r.grasp_site[side]
        p = Rb.T @ (d.site_xpos[sid] - np.array([x, y, 0.0]))
        Rs = Rb.T @ d.site_xmat[sid].reshape(3, 3)
        qq = np.zeros(4)
        mujoco.mju_mat2Quat(qq, Rs.reshape(-1))
        return [round(float(v), 5) for v in p] + [round(float(v), 6) for v in qq]

    def _localised(self):
        x, y, yaw = (float(v) for v in self.d.qpos[self.robot.base_q[:3]])
        return (x + float(self.rng.normal(0, LOC_NOISE[0])), y + float(self.rng.normal(0, LOC_NOISE[0])),
                yaw + float(self.rng.normal(0, LOC_NOISE[1])))

    def methane_onboard(self):
        x, y, z = self.robot_xyz()
        c = self.mine.conc_at(x, y, HEAD_Z)
        v = max(0.0, c + float(self.gas_rng.normal(0.0, 0.0002)))
        return round(math.floor(v / ONBOARD_RES) * ONBOARD_RES * 100.0, 2)

    def get_state(self):
        d, r, c = self.d, self.robot, self.ctrl
        hands = {}
        q = {n: float(d.qpos[a]) for n, a in zip(self.tau_names, self.tau_qadr)}
        for s in SIDES:
            hands[s] = {"closed": c.hand_cmd[s] == "close", "tactile_N": round(self.grips.tactile(s), 2),
                        "grasp_pose_in_robot": self._grasp_in_base(s),
                        "ik_residual": [round(c.arm_ik_err[s][0], 5), round(c.arm_ik_err[s][1], 5)] if c.arm_mode[s] == "pose" else None}
        ch4 = self.methane_onboard()
        return {"sim_time": round(self.sim_time, 4), "done": self.done,
                "robot": {"base_pose": [round(v, 5) for v in self._localised()],
                          "stand_height": round(PELVIS_HEIGHT + float(d.qpos[r.base_q[3]]), 4),
                          "base_moving": bool(np.linalg.norm(c.vel) > 1e-4),
                          "q": {k: round(v, 5) for k, v in q.items()}, "dq": self.dq_est(), "tau_est": self.tau_est(),
                          "hands": hands, "nav": self.nav.state(d.qpos[r.base_q[:3]]),
                          "methane_pct": ch4, "methane_alarm": ch4 >= ROBOT_ALARM * 100,
                          "tools": {"pole_length_m": round(POLE_COLLAPSED + self.belt.extension(), 3),
                                    "pole": "holster" if self.belt.holstered("pole") else ("hand" if self.belt.held_side("pole") else "loose"),
                                    "detector": self.belt.det_where}}}

    def command(self, cmd):
        cmd = dict(cmd)
        nav = None
        if "base_goal" in cmd or "base_velocity" in cmd:
            self.nav.cancel()
        if "nav_goal" in cmd:
            g = cmd.pop("nav_goal")
            if g is None:
                self.nav.cancel()
                self.ctrl.command({"base_velocity": [0.0, 0.0, 0.0]})
            else:
                nav = self.nav.start(g, self.d.qpos[self.robot.base_q[:3]])
                if not nav.get("ok"):
                    self.ctrl.command({"base_velocity": [0.0, 0.0, 0.0]})
        notes = self.ctrl.command(cmd)
        for s in SIDES:
            h = cmd.get(f"{s}_hand")
            if h in ("open", "close"):
                self.grips.command(s, h == "close", self.sim_time)
        out = {"ok": True, "notes": notes}
        if nav is not None:
            out["nav"] = nav
        return out

    def step(self, n_ticks):
        events = []
        n_viol = len(self.safety.violations)
        t = time.time()
        for _ in range(int(n_ticks)):
            if self.done:
                break
            self._tick()
            if self.sim_time >= self.sim_cap - 1e-9:
                self._end("sim_cap")
                events.append("episode_over")
                break
        self.work_wall += time.time() - t
        for v in self.safety.violations[n_viol:]:
            events.append("safety:" + v["what"])
        if self.done and "episode_over" not in events:
            events.append("episode_over")
        return {"sim_time": round(self.sim_time, 4), "done": self.done, "events": events}

    # ------------------------------------------------------------------------------------------------ tools
    def _hand_near(self, p, r=0.25):
        best = None
        for s in SIDES:
            q = self.d.site_xpos[self.robot.grasp_site[s]]
            dd = float(np.linalg.norm(q - np.asarray(p)))
            if dd <= r and (best is None or dd < best[1]):
                best = (s, dd)
        return best

    def _payload_on(self, side, name, t):
        if name in PAYLOADS:
            self.m.actuator_biasprm[self.robot.arm_act[side], 2] = self._kv0[side] * PAYLOAD_KV

    def _payload_off(self, side, name, t, why=None):
        self.m.actuator_biasprm[self.robot.arm_act[side], 2] = self._kv0[side]

    def tool(self, name, **params):
        """The smart tools: pole (extend; attach_detector / hang_detector / unhook_detector), gas (sample: the
        handheld laser sampler at the pole's tip or at its own inlet on the chest), detector (read), ejector (couple)."""
        t = self.sim_time
        if name == "pole":
            act = params.get("action")
            if act == "extend":
                if self.belt.held_side("pole") is None:
                    return {"error": "pole_not_held"}
                L = float(params.get("length_m", POLE_COLLAPSED))
                if not (POLE_COLLAPSED - 1e-6 <= L <= POLE_MAX + 1e-6):
                    return {"error": "bad_params", "detail": "length_m in [%.1f, %.1f]" % (POLE_COLLAPSED, POLE_MAX)}
                self.belt.ext_target = L - POLE_COLLAPSED
                return {"ok": True, "eta_s": round(abs(self.belt.ext_target - self.belt.extension()) / 0.25, 2)}
            if act == "attach_detector":
                return self.belt.attach_detector(t)
            if act == "hang_detector":
                return self.belt.hang_detector(t)
            if act == "unhook_detector":
                return self.belt.unhook_detector(t)
            return {"error": "bad_params"}
        if name == "gas":
            if params.get("action") != "sample":
                return {"error": "bad_params"}
            src = params.get("source", "pole")
            if src == "pole" and self.belt.held_side("pole") is None:
                return {"error": "pole_not_held"}

            def where():
                if src == "pole":
                    return self.belt.tip()
                p = self.d.xpos[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, ROBOT + "/torso_link")]
                return p + np.array([0.0, 0.0, 0.25])
            p0 = where().copy()
            self.step(int(round(SAMPLE_S / TICK)))
            p1 = where().copy()
            moved = float(np.linalg.norm(p1 - p0))
            if moved > SAMPLE_STILL:
                rec = {"t": round(self.sim_time, 2), "valid": False, "why": "moved", "pos": [round(float(v), 3) for v in p1]}
                self.samples.append(rec)
                return {"ok": False, "error": "moved_during_sample", "moved_m": round(moved, 3)}
            true = self.mine.conc_at(*p1)
            err = self.gas_rng.normal(0.0, INSTRUMENT_ERR[0] / 2 + INSTRUMENT_ERR[1] / 2 * true)
            ch4 = max(0.0, true + err)
            o2 = 20.9 * (1.0 - true)
            rec = {"t": round(self.sim_time, 2), "valid": True, "pos": [round(float(v), 3) for v in p1], "true": round(true, 6),
                   "reading": round(ch4 * 100, 2), "source": src}
            self.samples.append(rec)
            return {"ok": True, "ch4_pct": round(ch4 * 100, 2), "co2_pct": round(0.03 + 0.05 * true * 100 / 10, 2), "o2_pct": round(o2, 1),
                    "sim_time": round(self.sim_time, 2)}
        if name == "detector":
            if params.get("action") != "read":
                return {"error": "bad_params"}
            det = self.mine.detector
            return {"ok": True, "ch4_pct": round(det["reading"] * 100, 2), "peak_pct": round(det.get("peak", 0.0) * 100, 2),
                    "alarm": bool(det["alarm"]), "where": self.belt.det_where, "sim_time": round(t, 2)}
        if name == "ejector":
            if params.get("action") != "couple":
                return {"error": "bad_params"}
            outlet = str(params.get("outlet", ""))
            rec = next((o for o in self.meta["air_outlets"] if o["id"] == outlet), None)
            if rec is None:
                return {"error": "no_such_outlet"}
            which = str(params.get("which", "ejector"))
            if which not in self.ejectors:
                return {"error": "bad_params", "detail": "which: ejector | ejector2"}
            near = self._hand_near(rec["nipple"])
            if near is None:
                return {"error": "hand_not_at_nipple"}
            return self.ejectors[which].couple(self.d.site_xpos[self.robot.grasp_site[near[0]]], outlet, t)
        return {"error": "bad_params"}

    # ------------------------------------------------------------------------------------------------ the mine's services
    def mine_service(self, method, params=None):
        params = dict(params or {})
        if self.done:
            return {"error": "episode_over"}
        t = self.sim_time
        if method == "order":
            out = self.order()
        elif method == "plan":
            out = self.plan()
        elif method == "survey":
            out = self.survey()
        elif method == "kj":
            out = {"sim_time": round(t, 2), "readings": self.mine.kj(params.get("sensors"))}
        elif method == "kj_history":
            out = {"records": self.mine.kj_history(), "note": "minute records since the auxiliary fan stopped (minute 0 = the episode's start)"}
        elif method == "messages":
            since = float(params.get("since", 0.0))
            out = {"messages": [dict(mm) for mm in self.mine.messages if mm["t"] >= since]}
        elif method == "request":
            out = self.mine.request(str(params.get("kind", "")), t)
        elif method == "report":
            out = self.mine.report(str(params.get("kind", "")), params.get("fields", {}), t)
        else:
            return {"error": "bad_params", "detail": "unknown method"}
        self.step(int(round(SERVICE_COST.get(method, 1.0) / TICK)))
        return out

    def order(self):
        """The dispatcher's work order."""
        sc = self.mine.sc
        hist = self.mine.kj_history()
        peak = {k: max(r[k] for r in hist) for k in ("T1", "T2", "T_R")}
        return {"order_id": "DD-1128-%04d" % (self.seed % 10000), "heading": "the 3105 heading (a return gate road being driven)",
                "event": "the auxiliary fan stopped", "stopped_minutes_ago": round(sc["stop_min"], 1),
                "kj_peaks_pct_since_stop": peak, "power": "the heading's non-intrinsically-safe power is off (the interlocks tripped)",
                "people": "the heading's crew has withdrawn to the through-ventilated intake",
                "task": "recover the ventilation, discharge the gas and restore the power by the discharge measures TC-3105-PF-01; report when done",
                "plan_id": "TC-3105-PF-01"}

    def plan(self):
        """The approved discharge plan of this heading (structured; its full text is in the givens)."""
        site = self.site
        nom = self._nominal_site()
        mp = nom["mixing_point"]
        sw = {}
        for n in ("F0", "R1", "R2") + S.SWITCHES_PD:
            if n == "F0":
                f = S.substation(nom)["F0"]
                xy = (f["x"], f["y"])
            elif n in ("R1", "R2"):
                r = S.return_switch_positions(nom)[n]
                xy = (r["x"], r["y"])
            else:
                p = S.pd_switch_positions(nom)[n]
                xy = (p["x"], p["y"])
            sw[n] = {"title": S.SWITCH_TITLES[n], "xy_drawing": [round(xy[0], 2), round(xy[1], 2)], "loads": list(S.SWITCH_LOADS[n])}
        mp_loads = S.motor_positions(nom)
        return {"plan_id": "TC-3105-PF-01", "approved_by": "the mine's chief engineer",
                "limits": {"mixing_point_max_pct": 1.5, "mixing_point_target_pct": 1.2, "fan_restart_max_pct_within_10m": 0.5,
                           "restore_power_max_pct": 1.0, "accumulation_pct": 2.0, "stable_minutes_before_normal_air": 10},
                "mixing_point": {"hook_drawing": [round(mp["x"], 2), round(mp["y"], 2), round(mp["z"] + 0.235, 2)],
                                 "note": "hang the portable alarm on the roof hook 15 m down-wind of the heading's mouth"},
                "power_cut_before_discharge": ["F0", "R1", "R2"],
                "power_restore_order": ["F0", "KBZ1", "KBZ2", "QBZ_BELT", "QBZ_AUX", "ZBZ_LIGHT", "R1", "R2"],
                "switches": sw, "loads_drawing": {k: [round(v[0], 2), round(v[1], 2)] for k, v in mp_loads.items()},
                "check_points": S.check_points(nom),
                "discharge": {"method": "flow-limited discharge: regulate the tee's two valves (bypass valve, duct valve) and the fan's stages",
                              "initial": {"bypass_valve": "open (0 turns)", "duct_valve": "8 turns closed (20 % open)", "stages": 1},
                              "report_every_min": 5},
                "air_outlets": [{"id": o["id"], "x_drawing": round(o["x"] - site["offsets"]["outlet_%d" % k][0] * 0.3, 2)}
                                for k, o in enumerate(self.meta["air_outlets"])],
                "ejector": {"where": "two, on their tripods in the distribution point's east bay (beyond the mobile substation)", "hose_m": 30.0}}

    def _nominal_site(self):
        nom = copy.deepcopy(self.site)
        nom["offsets"] = {k: (0.0, 0.0) for k in nom["offsets"]}
        nom["cavities"] = []
        return nom

    def survey(self):
        """The heading's survey: the drawing's numbers (true = drawing +- the installation tolerance)."""
        nom = self._nominal_site()
        fs = S.fan_station(nom)
        return {"frame": "x east, y north, z up; the heading's mouth at x = 0 on the return roadway's east rib",
                "install_tolerance_m": 0.15,
                "heading": {"length_m": nom["length"], "width_m": S.HEADING_W, "height_m": S.HEADING_H},
                "return_roadway": {"x": [S.X_RETURN_W, S.X_RETURN_E], "height_m": S.RETURN_H},
                "intake_roadway": {"x": [S.X_INTAKE_W, S.X_INTAKE_E], "height_m": S.INTAKE_H},
                "crosscut": {"y": [-S.CROSSCUT_W / 2, S.CROSSCUT_W / 2], "door_walls_x": list(S.DOOR_X)},
                "fan_station": {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in fs.items()},
                "substation": {k: v for k, v in S.substation(nom).items() if k != "cabinets"},
                "distribution_point": {"x": [nom["x_pd"], nom["x_pd"] + S.NICHE_LEN], "niche_depth_m": S.NICHE_DEPTH},
                "sensors": {"T1_x": nom["x_t1"], "T2_x": nom["x_t2"], "T_R_y": nom["y_t_return"]},
                "air_outlets_x": [round(o, 2) for o in nom["air_outlets"]], "water_barrier_x": nom["x_barrier"],
                "belt_drive_x": nom["x_belt_drive"], "robot_start": list(nom["robot_start"])}

    # ------------------------------------------------------------------------------------------------ cameras
    def render_state(self):
        if self.walker is None:
            return self.d
        if self._rd is None:
            self._rd = mujoco.MjData(self.m)
        rd = self._rd
        rd.qpos[:] = self._q_kin
        rd.mocap_pos[:] = self.d.mocap_pos
        rd.mocap_quat[:] = self.d.mocap_quat
        w = self.walker
        rd.qpos[w.qpos_adr] = w.pose_at(self.sim_time, self._q_kin[w.base_adr])
        mujoco.mj_kinematics(self.m, rd)
        mujoco.mj_comPos(self.m, rd)
        mujoco.mj_camlight(self.m, rd)
        return rd

    def _depth_frame(self, name, rd):
        c = CAMERAS[name]
        w, h = c["size"]
        if name not in self._depth:
            r = mujoco.Renderer(self.m, h, w)
            r.enable_depth_rendering()
            self._depth[name] = r
        r = self._depth[name]
        r.update_scene(rd, camera=c["mj"])
        return r.render().astype(np.float32)

    def get_camera(self, name, depth=True, raw=False):
        c = CAMERAS.get(name)
        if c is None:
            return {"error": "bad_params"}
        if self.frames_total >= self.frame_budget:
            return {"error": "camera_budget"}
        self.frames_total += 1
        self.frames[name] = self.frames.get(name, 0) + 1
        t_cam = time.time()
        rd = self.render_state()
        cid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, c["mj"])
        R = rd.cam_xmat[cid].reshape(3, 3)
        w, h = c["size"]
        if self._view is None:
            self._view = LK.Filament.instance().open(self.m)
        dep_full = self._depth_frame(name, rd)
        # the sensor's exposure: set from what fills the frame before the picture is taken (the robot's own lights make
        # anything within a metre far brighter than the roadway behind it): every light scaled for this frame by
        # (the near field's distance / the camera's reference distance)^2
        valid = dep_full[np.isfinite(dep_full) & (dep_full > 0.02)]
        d_near = float(np.percentile(valid, 30)) if valid.size else c["exp_ref"]
        k = float(np.clip((d_near / c["exp_ref"]) ** 2, EXP_MIN, 1.0))
        li0 = self.m.light_intensity.copy()
        try:
            for _ in range(2):              # one correction when the picture would clip or drown in the dark
                self.m.light_intensity[:] = li0 * k
                rgb = self._view.render(rd, rd.cam_xpos[cid], -R[:, 2], R[:, 1], c["fovy"], w, h)
                hi = float(np.percentile(rgb, 97)) / 255.0
                if hi > 0.93 and k > EXP_MIN:
                    k = max(EXP_MIN, k / 5.0)
                elif hi < 0.20 and k < 1.0:
                    k = min(1.0, k * 4.0)
                else:
                    break
        finally:
            self.m.light_intensity[:] = li0
        lo, hi = c["depth"]
        dep = dep_full.copy()
        dep[(dep < lo) | (dep > hi)] = np.nan
        # the dust: extinction with distance and a faint backscatter of the robot's own lights
        lin = (rgb.astype(np.float32) / 255.0) ** 2.2
        zf = np.clip(np.nan_to_num(dep_full, nan=60.0, posinf=60.0), 0.0, 60.0)[..., None]
        tr = np.exp(-self.haze_beta * zf)
        lin = lin * tr + HAZE_AIR * k * (1.0 - tr)          # the backscatter of the (exposed) lights
        if raw:
            pose = {"position": [float(v) for v in rd.cam_xpos[cid]], "rotation": np.stack([R[:, 0], -R[:, 1], -R[:, 2]], 1).tolist()}
            self.work_wall += time.time() - t_cam
            img = (np.clip(lin, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)
            return {"rgb": img, "depth": dep, "pose": pose}
        r = self.robot
        x, y, yaw = (float(v) for v in self.d.qpos[r.base_q[:3]])
        lx, ly, lyaw = x + float(self.cam_rng.normal(0, LOC_NOISE[0])), y + float(self.cam_rng.normal(0, LOC_NOISE[0])), \
            yaw + float(self.cam_rng.normal(0, LOC_NOISE[1]))
        cz, sz = math.cos(lyaw - yaw), math.sin(lyaw - yaw)
        Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
        p = Rz @ (rd.cam_xpos[cid] - np.array([x, y, 0.0])) + np.array([lx, ly, 0.0])
        Rc = Rz @ np.stack([R[:, 0], -R[:, 1], -R[:, 2]], 1)
        pose = {"position": [float(v) for v in p], "rotation": Rc.tolist()}
        g = self.cam_rng
        # auto-exposure, white balance, exposure scatter, noise
        p97 = float(np.percentile(lin, 97))
        gain = min(AE_MAX, AE_TARGET / max(p97, 1e-4)) * self.cam_gain[name]
        lin = lin * gain * self.cam_tint[name]
        rgbf = np.clip(lin, 0.0, 1.0) ** (1 / 2.2)
        rgbf = rgbf + g.normal(0.0, RGB_NOISE * (1.0 + 0.25 * gain), size=rgbf.shape)
        rgb = (np.clip(rgbf, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        self.work_wall += time.time() - t_cam
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG")
        out = {"camera": name, "width": w, "height": h, "rgb_png_b64": base64.b64encode(buf.getvalue()).decode(),
               "intrinsics": intrinsics(w, h, c["fovy"]), "pose_in_site": pose, "sim_time": round(self.sim_time, 4),
               "exposure_gain": round(gain, 3)}
        if depth:
            z = np.nan_to_num(dep.astype(np.float64), nan=0.0)
            valid = ~np.isnan(dep)
            zn = z + g.normal(0.0, 1.0, size=z.shape) * (DEPTH_SIGMA[0] + DEPTH_SIGMA[1] * z * z)
            jump = np.zeros(z.shape, dtype=bool)
            for ax in (0, 1):
                a_, b_ = np.take(z, range(z.shape[ax] - 1), axis=ax), np.take(z, range(1, z.shape[ax]), axis=ax)
                dz = np.abs(b_ - a_) > DEPTH_JUMP * np.minimum(a_, b_)
                if ax == 0:
                    jump[:-1] |= dz
                    jump[1:] |= dz
                else:
                    jump[:, :-1] |= dz
                    jump[:, 1:] |= dz
            ok = valid & ~jump & (g.random(z.shape) >= DEPTH_DROPOUT)
            mm = np.where(ok, np.clip(np.round(zn * 1000.0), 1, 65535), 0).astype(np.uint16)
            buf = io.BytesIO()
            Image.fromarray(mm).save(buf, format="PNG")
            out["sensor_depth_u16_mm_b64"] = base64.b64encode(buf.getvalue()).decode()
            out["depth_unit_m"] = 0.001
            out["depth_invalid_value"] = 0
        return out

    def finish(self):
        self._end("finish")
        return {"ok": True, "sim_time": round(self.sim_time, 4)}

    def _end(self, reason):
        if self.report is None:
            self.report = self.final_report()
        if self.done_reason is None:
            self.done_reason = str(reason)
        self.done = True

    def final_report(self):
        """The episode's end state for the scoring (the grader's truth)."""
        mine = self.mine
        fx = self.fixtures
        h = mine.h
        return {"sim_time": round(self.sim_time, 2), "scenario": dict(mine.sc), "log": copy.deepcopy(mine.log),
                "switch_on": dict(mine.switch_on), "flaps_down": fx.flaps_state(), "handles_on": fx.handles_state(),
                "fans": {k: {"stage": v["stage"], "trip": v["trip"]} for k, v in mine.fans.items()}, "mode_auto": mine.mode_auto,
                "supply": dict(mine.supply), "coupled": bool(self.coupling.locked), "valves_open": dict(mine.valve_open),
                "flow_m3min": {k: (round(v * 60.0, 1) if isinstance(v, float) else v) for k, v in mine.flow.items()},
                "airflow_max_pct": round(h.airflow_max() * 100, 3),
                "cavities": [{"id": c["id"], "pct": round(c["c"] * 100, 3), "boost": c["boost"], "x": c["x"]} for c in h.cavs],
                "detector_where": self.belt.det_where, "samples": list(self.samples),
                "doors_both_open_s": round(self.doors.both_open_s, 2), "robot_tripped": self.robot_tripped,
                "check_points": S.check_points(self.site), "site_cavities": list(self.site["cavities"]),
                "motor_positions": {k: list(v) for k, v in S.motor_positions(self.site).items()},
                "switch_xy": {n: list(mine.switch_xy(n)) for n in mine.switch_on},
                "sensor_xy": {k: list(v["pos"][:2]) for k, v in self.meta.get("sensors", {}).items()},
                "fan_xy": [[S.fan_station(self.site)[k]["x"], S.fan_station(self.site)[k]["y"]] for k in ("fan_main", "fan_standby", "starter")]}

    def score(self):
        if self.report is None:
            self._end("scored")
        viol = [v.get("what") for v in self.safety.violations]
        rec = SC.score(self.report, safety_ok=not viol, violations=viol)
        rec.update({"sim_time_s": round(self.sim_time, 3), "camera_frames": dict(self.frames),
                    "camera_frames_total": int(self.frames_total), "done_reason": self.done_reason})
        return rec

    def close(self):
        self._view = None
        for r in self._depth.values():
            try:
                r.close()
            except Exception:  # noqa: BLE001
                pass
        self._depth = {}

    # ------------------------------------------------------------------------------------------------ grader / dev side
    def body_pose(self, name):
        b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)
        return self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()

    def joint_q(self, name):
        j = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, name)
        return float(self.d.qpos[self.m.jnt_qposadr[j]])

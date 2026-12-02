"""satellite_servicing_refuel: the closed-loop environment over sat_sim.Sim (verify and commissioning service only).

Control at 10 Hz. An action is a JSON object:
  {"q": [q1..q7],                 arm joint targets at the end of this step (rad)
   "qd": [7],                      joint velocity feed-forward (rad/s; optional, default 0)
   "gains": "stiff" | "track" | "soft" | "limp",       joint servo stiffness (optional, default "track")
   "roll_torque": null | number,   wrist roll (joint 7) in torque mode, N m (optional; null = position servo)
   "tau_ff": [7],                  joint torque feed-forward, N m (optional)
   "thrust": [Fx, Fy, Fz, Mx, My, Mz],  servicer force / moment command in the inertial frame (N, N m)
   "grip": null | "open" | "close",
   "engage": null | "outer" | "inner" | "port",        mate the tool on a cap head or the fill port
   "release": null | "outer" | "inner" | "port",
   "berth": bool, "tool_change": null | "gripper" | "driver" | "nozzle", "heat": bool,
   "cams": mask (1 navL, 2 navR, 4 wristL, 8 wristR), "done": bool}
The observation: t, the work order, the servicer's navigation (inertial position, velocity, attitude quaternion,
body rates), fuel, the arm's joints, joint rates and joint torques, the tool fitted, the gripper, the latch
indicators, the tool-tip temperature, the transfer totaliser, each camera's nominal intrinsics and the frames asked
for by the previous action (8-bit grey, 240 x 320).
"""

import base64
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import sat_sim as S  # noqa: E402

CAMS = ("navL", "navR", "wristL", "wristR")
CAM_MODEL = {"navL": "navL", "navR": "navR", "wristL": "wL", "wristR": "wR"}
CAMERA_BITS = {"navL": 1, "navR": 2, "wristL": 4, "wristR": 8}
ALL_CAMS = 15
IMG_H, IMG_W = 240, 320
READ_NOISE_DN = 3.0
GAINS = ("stiff", "track", "soft", "limp")
TOOLS = ("gripper", "driver", "nozzle")
MATES = {"outer": "co", "inner": "ci", "port": "port"}
ACTION_KEYS = {"q", "thrust"}
OPTIONAL_KEYS = {"qd", "gains", "roll_torque", "tau_ff", "grip", "engage", "release", "berth", "tool_change", "heat",
                 "cams", "done"}
NOISE = {"q": 2e-5, "qd": 2e-4, "tau": 0.02, "pos": 0.001, "vel": 0.0005, "att": 2e-4, "rate": 1e-4, "temp": 0.2}


class RenderError(RuntimeError):
    """The cameras' renderer failed: the grader's own error, not the controller's."""


def encode_image(img):
    return {"dtype": str(img.dtype), "shape": list(img.shape), "b64": base64.b64encode(np.ascontiguousarray(img)).decode()}


def decode_image(d):
    return np.frombuffer(base64.b64decode(d["b64"]), dtype=np.dtype(d["dtype"])).reshape(d["shape"])


def nominal_K(cam):
    fovy = S.NAV_FOVY if cam.startswith("nav") else S.WRIST_FOVY
    f = (IMG_H / 2) / math.tan(math.radians(fovy) / 2)
    return [[f, 0.0, (IMG_W - 1) / 2], [0.0, f, (IMG_H - 1) / 2], [0.0, 0.0, 1.0]]


def _num(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError("malformed action")
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("malformed action")
    return x


def _vec(v, n):
    if not isinstance(v, list) or len(v) != n:
        raise ValueError("malformed action")
    return [_num(x) for x in v]


def _choice(v, allowed):
    if v is None:
        return None
    if not isinstance(v, str) or v not in allowed:
        raise ValueError("malformed action")
    return v


def check_action(action):
    """The action, normalised; ValueError if malformed."""
    if not isinstance(action, dict):
        raise ValueError("malformed action")
    keys = set(action)
    if not ACTION_KEYS <= keys or keys - ACTION_KEYS - OPTIONAL_KEYS:
        raise ValueError("malformed action")
    out = {"q": _vec(action["q"], 7), "thrust": _vec(action["thrust"], 6),
           "qd": _vec(action.get("qd", [0.0] * 7), 7), "tau_ff": _vec(action.get("tau_ff", [0.0] * 7), 7)}
    g = action.get("gains", "track")
    if g not in GAINS:
        raise ValueError("malformed action")
    out["gains"] = g
    rt = action.get("roll_torque")
    out["roll_torque"] = None if rt is None else _num(rt)
    out["grip"] = _choice(action.get("grip"), ("open", "close"))
    out["engage"] = _choice(action.get("engage"), tuple(MATES))
    out["release"] = _choice(action.get("release"), tuple(MATES))
    out["tool_change"] = _choice(action.get("tool_change"), TOOLS)
    for k in ("berth", "heat", "done"):
        v = action.get(k, False)
        if not isinstance(v, bool):
            raise ValueError("malformed action")
        out[k] = v
    cams = action.get("cams", 0)
    if isinstance(cams, bool) or not isinstance(cams, int) or not 0 <= cams <= ALL_CAMS:
        raise ValueError("malformed action")
    out["cams"] = int(cams)
    return out


def to_sim_cmd(a):
    cmd = {"q_des": np.asarray(a["q"]), "qd_des": np.asarray(a["qd"]), "gains": a["gains"],
           "tau_ff": np.asarray(a["tau_ff"]), "thrust_f": np.asarray(a["thrust"][:3]),
           "thrust_t": np.asarray(a["thrust"][3:]), "heat": a["heat"], "berth": a["berth"]}
    if a["roll_torque"] is not None:
        cmd["j7_torque"] = a["roll_torque"]
    if a["grip"]:
        cmd["grip"] = a["grip"]
    if a["engage"]:
        cmd["engage"] = MATES[a["engage"]]
    if a["release"]:
        cmd["release"] = MATES[a["release"]]
    if a["tool_change"]:
        cmd["tool_change"] = a["tool_change"]
    return cmd


def to_wire(obs):
    out = {}
    for k, v in obs.items():
        if isinstance(v, np.ndarray) and k in CAMS:
            out[k] = encode_image(v)
        elif isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, dict):
            out[k] = {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()}
        else:
            out[k] = v
    return out


def _quat_noise(q, rng, sigma):
    dq = np.zeros(4)
    mujoco.mju_axisAngle2Quat(dq, rng.normal(0, 1, 3) + 1e-12, abs(rng.normal(0, sigma)))
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(q, float), dq)
    return out


class SatEnv:
    def __init__(self, unit, unit_id="dev", render=True):
        self.unit = unit
        self.unit_id = unit_id
        self.render_images = render
        self.renderer = None
        self.sim = None
        self.steps = 0

    def reset(self, seed):
        self.close()
        self.seed = int(seed)
        self.sim = S.Sim(self.unit, self.seed)
        self.rng = np.random.default_rng([self.seed % 2 ** 32, self.seed >> 32, 31])
        self.render_next = 0
        self.faulted = False
        self.done_flag = False
        self.steps = 0
        return self.observation()

    @property
    def t(self):
        return self.steps

    def step(self, action):
        a = check_action(action)
        self.render_next = a["cams"]
        self.done_flag = bool(a["done"])
        try:
            with np.errstate(all="raise"):
                self.sim.step(to_sim_cmd(a))
        except (FloatingPointError, mujoco.FatalError):
            self.faulted = True
        self.steps += 1
        return self.observation()

    def unstable(self):
        d = self.sim.d
        return bool(self.faulted or not np.all(np.isfinite(d.qpos)) or not np.all(np.isfinite(d.qvel))
                    or np.abs(d.qvel).max() > 1e3)

    @staticmethod
    def order():
        return {"text": "Capture the client by its adapter ring, berth it, open the blanket flap, remove both caps, "
                        "transfer for the stated time, re-cap both to the stated torque, then say done.",
                "seat_torque": {"outer": S.T_SPEC["co"], "inner": S.T_SPEC["ci"]},
                "transfer_s": S.TRANSFER_S}

    # ----- sensors
    def observation(self):
        s, d, rng = self.sim, self.sim.d, self.rng
        sv = s.bid["serv"]
        v6 = np.zeros(6)
        mujoco.mj_objectVelocity(s.m, d, mujoco.mjtObj.mjOBJ_BODY, sv, v6, 1)       # local frame: rates in body axes
        vw, _ = s.body_vel("serv")
        latch = {"grapple": bool(d.eq_active[s.eid["grip"]]), "berth": bool(s.berthed),
                 "tab": bool(d.eq_active[s.eid["tab"]]), "outer": bool(d.eq_active[s.eid["co"]]),
                 "inner": bool(d.eq_active[s.eid["ci"]]), "port": bool(d.eq_active[s.eid["port"]])}
        obs = {"t": int(self.steps), "order": self.order(),
               "nav": {"pos": d.xpos[sv] + rng.normal(0, NOISE["pos"], 3),
                       "vel": vw + rng.normal(0, NOISE["vel"], 3),
                       "quat": _quat_noise(d.xquat[sv], rng, NOISE["att"]),
                       "rate": v6[:3] + rng.normal(0, NOISE["rate"], 3)},
               "fuel": round(float(s.fuel), 3),
               "arm": {"q": d.qpos[s.arm_q] + rng.normal(0, NOISE["q"], 7),
                       "qd": d.qvel[s.arm_v] + rng.normal(0, NOISE["qd"], 7),
                       "tau": d.qfrc_actuator[s.arm_v] + rng.normal(0, NOISE["tau"], 7)},
               "tool": s.tool, "gripper_closed": bool(s.grip_closed), "latch": latch,
               "tool_temp": round(float(s.tool_temp() + rng.normal(0, NOISE["temp"])), 2),
               "transferred_s": round(float(s.fill_done), 2)}
        for cam in CAMS:
            obs["K_" + cam] = nominal_K(cam)
            if self.render_images and self.render_next & CAMERA_BITS[cam]:
                img = self.render(cam)
            else:
                img = np.zeros((0, 0), np.uint8)
            obs[cam] = img
        return obs

    def render(self, cam):
        try:
            if self.renderer is None:
                self.renderer = mujoco.Renderer(self.sim.m, IMG_H, IMG_W)
            self.renderer.update_scene(self.sim.d, camera=CAM_MODEL[cam])
            img = self.renderer.render().astype(np.float32).mean(axis=2)
        except Exception as exc:  # noqa: BLE001 - any renderer failure is the grader's error
            raise RenderError("{}: {}".format(cam, exc))
        rng = self.rng
        img = img + rng.normal(0, READ_NOISE_DN, img.shape) + rng.poisson(np.maximum(img, 0) * 2.0) / 2.0 - img
        return np.clip(img, 0, 255).astype(np.uint8)

    def perturbed_observation(self, obs, rng):
        """The probe pair's other copy: joints offset by up to 1 mrad, joint rates by up to 1 mrad/s, joint torques
        by up to 0.05 N m, the servicer's position by up to 2 mm, velocity by up to 1 mm/s, attitude by up to 0.5 mrad,
        rates by up to 0.5 mrad/s, the tool temperature by up to 0.3 deg; frames unchanged. Nothing in an observation
        is computed from another part of it (no tool pose is reported), so the copy is as consistent as the true one."""
        out = dict(obs)
        arm = dict(obs["arm"])
        arm["q"] = np.asarray(obs["arm"]["q"], float) + rng.uniform(-0.001, 0.001, 7)
        arm["qd"] = np.asarray(obs["arm"]["qd"], float) + rng.uniform(-0.001, 0.001, 7)
        arm["tau"] = np.asarray(obs["arm"]["tau"], float) + rng.uniform(-0.05, 0.05, 7)
        out["arm"] = arm
        nav = dict(obs["nav"])
        nav["pos"] = np.asarray(nav["pos"], float) + rng.uniform(-0.002, 0.002, 3)
        nav["vel"] = np.asarray(nav["vel"], float) + rng.uniform(-0.001, 0.001, 3)
        nav["quat"] = _quat_noise(nav["quat"], rng, 0.0005)
        nav["rate"] = np.asarray(nav["rate"], float) + rng.uniform(-0.0005, 0.0005, 3)
        out["nav"] = nav
        out["tool_temp"] = round(float(obs["tool_temp"] + rng.uniform(-0.3, 0.3)), 2)
        return out

    def truth(self):
        """For a token run only (the reference): the simulation's state as the reference reads it."""
        return S.truth_state(self.sim)

    def close(self):
        if self.renderer is not None:
            try:
                self.renderer.close()
            except Exception:  # noqa: BLE001
                pass
            self.renderer = None

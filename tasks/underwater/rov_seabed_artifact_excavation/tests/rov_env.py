"""ROV seabed artefact excavation: the closed-loop environment over rov_sim.World.

Control at 10 Hz. An action is a JSON object:
  {"thr": [Fx, Fy, Fz, Mx, My, Mz],          body-frame thrust command (N, N m), clipped per axis
   "d": {"cart": [dx, dy, dz, drx, dry, drz]} or {"joint": [q1..q6]},     dredge arm
   "g": {"cart": [...]} or {"joint": [...]},                               grab arm
   "pump": p (0..1), "grip": g (-1..1), "clamp": 0 or 1, "lamp": l (0..1),
   "cams": mask (1 main, 2 wrist), "done": bool (optional)}
A Cartesian step moves the arm's tool-point target by (dx, dy, dz) m and turns it by the rotation vector, both in the
vehicle frame. The observation: t, the work order, nav (depth, attitude, rates, DVL), the vehicle (battery, clamp),
per arm the joints, the tool pose in the vehicle frame and the wrist force/torque in the tool frame, the nozzle's
altimeter, the jaw opening, each camera's nominal intrinsics and the frames asked for by the previous action.
"""

import base64
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import rov_sim as S  # noqa: E402
from rov_sim import RenderError  # noqa: E402,F401 - for the grader

CAMS = S.CAMS
ACTION_KEYS = {"thr", "d", "g", "pump", "grip", "clamp", "lamp"}
FT_NOISE = (0.6, 0.03)
DVL_NOISE = 0.004
DVL_BEAMS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
DVL_TILT = math.radians(30.0)
DVL_MAX = 30.0


def encode_image(img):
    return {"dtype": str(img.dtype), "shape": list(img.shape), "b64": base64.b64encode(np.ascontiguousarray(img)).decode()}


def decode_image(d):
    return np.frombuffer(base64.b64decode(d["b64"]), dtype=np.dtype(d["dtype"])).reshape(d["shape"])


def _num(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError("malformed action")
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("malformed action")
    return x


def check_action(action):
    """The action, normalised; ValueError if malformed."""
    if not isinstance(action, dict):
        raise ValueError("malformed action")
    keys = set(action)
    if not ACTION_KEYS <= keys or keys - ACTION_KEYS - {"cams", "done"}:
        raise ValueError("malformed action")
    out = {}
    thr = action["thr"]
    if not isinstance(thr, list) or len(thr) != 6:
        raise ValueError("malformed action")
    out["thr"] = [_num(x) for x in thr]
    for s in ("d", "g"):
        a = action[s]
        if not isinstance(a, dict) or len(a) != 1:
            raise ValueError("malformed action")
        (k, v), = a.items()
        if k not in ("cart", "joint") or not isinstance(v, list) or len(v) != 6:
            raise ValueError("malformed action")
        out[s] = {k: [_num(x) for x in v]}
    for k in ("pump", "grip", "lamp"):
        out[k] = _num(action[k])
    c = action["clamp"]
    if isinstance(c, bool) or c not in (0, 1):
        raise ValueError("malformed action")
    out["clamp"] = int(c)
    cams = action.get("cams", 0)
    if isinstance(cams, bool) or not isinstance(cams, int) or not 0 <= cams <= S.ALL_CAMS:
        raise ValueError("malformed action")
    out["cams"] = int(cams)
    done = action.get("done", False)
    if not isinstance(done, bool):
        raise ValueError("malformed action")
    out["done"] = done
    return out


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


class RovEnv:
    def __init__(self, site, site_id="dev", render=True):
        self.site = site
        self.site_id = site_id
        self.render_images = render
        self.cache = {}
        self.w = None

    def reset(self, seed):
        self.close()
        self.seed = int(seed)
        self.episode = S.draw_episode(self.seed, self.site)
        self.w = S.World(self.site, self.episode)
        self.optics = S.Optics(self.w)
        self.rng = np.random.default_rng([self.seed % 2 ** 32, self.seed >> 32, 31])
        bias = np.random.default_rng([int(self.site["seed"]) % 2 ** 32, 77])
        self.ft_bias = {s: np.concatenate([bias.normal(0, 1.5, 3), bias.normal(0, 0.08, 3)]) for s in ("d", "g")}
        self.heading_walk = 0.0
        self.render_next = S.ALL_CAMS
        self.faulted = False
        self.done_flag = False
        return self.observation()

    @property
    def t(self):
        return self.w.t if self.w is not None else 0

    def step(self, action):
        a = check_action(action)
        self.render_next = a["cams"]
        self.done_flag = bool(a["done"])
        try:
            with np.errstate(all="raise"):
                pass
            self.w.step(a)
        except (FloatingPointError, mujoco.FatalError):
            self.faulted = True
        self.heading_walk += self.rng.normal(0.0, math.radians(0.02) * math.sqrt(S.CTRL_DT))
        return self.observation()

    def unstable(self):
        return bool(self.faulted or self.w.unstable())

    def order(self):
        items = []
        for f in self.site["finds"]:
            if f["kind"] in ("bowl", "sherd"):
                size = {"diameter": round(2 * f["r"] * f["size_err"], 3)}
            else:
                size = {"length": round((2 * (f["hl"] + f["r"]) + (0.05 if f["kind"] == "jar" else 0.035))
                                        * f["size_err"], 3), "diameter": round(2 * f["r"] * f["size_err"], 3)}
            items.append({"id": f["id"], "kind": f["kind"], "survey_xy": [round(f["xy"][0] + f["survey_err"][0], 3),
                                                                          round(f["xy"][1] + f["survey_err"][1], 3)],
                          "size": size})
        return {"text": "Recover every listed find intact into the skid basket, then say done.", "finds": items,
                "site_depth": round(self.site["water_depth"], 1)}

    # ----- sensors
    def nav(self):
        w, d = self.w, self.w.d
        Rv = w.veh_R()
        r, p, y = S.mat_rpy(Rv)
        v6 = np.zeros(6)
        mujoco.mj_objectVelocity(w.m, d, mujoco.mjtObj.mjOBJ_BODY, w.veh, v6, 1)
        rng = self.rng
        heading = S.wrap(y + w.heading_bias + self.heading_walk + rng.normal(0, 0.003))
        pv = w.veh_pos()
        ranges = []
        for sx, sy in DVL_BEAMS:
            dvec = Rv @ np.array([sx * math.sin(DVL_TILT) / math.sqrt(2), sy * math.sin(DVL_TILT) / math.sqrt(2),
                                  -math.cos(DVL_TILT)])
            org = pv + Rv @ np.array([0.0, 0.0, -0.46])
            rr = self._ray(org, dvec, DVL_MAX)
            ranges.append(round(rr + rng.normal(0, 0.01), 3) if rr < DVL_MAX else None)
        ok = sum(1 for x in ranges if x is not None and x > 0.2) >= 3
        vel = v6[3:] * self.site["nav"]["dvl_scale"] + rng.normal(0, DVL_NOISE, 3)
        return {"depth": round(self.site["water_depth"] - pv[2] + self.site["nav"]["depth_off"]
                               + rng.normal(0, 0.005), 4),
                "rpy": [r + rng.normal(0, 0.002), p + rng.normal(0, 0.002), heading],
                "gyro": (v6[:3] + rng.normal(0, 0.002, 3)).tolist(),
                "dvl": vel.tolist() if ok else None, "dvl_ranges": ranges}

    def _ray(self, org, vec, rmax):
        w = self.w
        gid = np.array([-1], dtype=np.int32)
        grp = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        r = mujoco.mj_ray(w.m, w.d, np.asarray(org, float), np.asarray(vec, float), grp, 1, w.veh, gid)
        if r < 0 or r > rmax:
            return rmax
        return float(r)

    def altimeter(self):
        w = self.w
        p, R = w.tool("d")
        org = p + R[:, 0] * 0.012
        grp = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        gid = np.array([-1], dtype=np.int32)
        r = mujoco.mj_ray(w.m, w.d, org, R[:, 0].copy(), grp, 1, w.arm["d"]["last"], gid)
        if r < 0 or r > 2.0:
            return None
        return round(float(r) + 0.012 + self.rng.normal(0, 0.003), 4)

    def arm_obs(self, s):
        w, d = self.w, self.w.d
        a = w.arm[s]
        p, R = w.tool_rel(s)
        q = S.mat_quat(R)
        f = d.sensordata[w.m.sensor_adr[a["fsens"]]:w.m.sensor_adr[a["fsens"]] + 3]
        tq = d.sensordata[w.m.sensor_adr[a["tsens"]]:w.m.sensor_adr[a["tsens"]] + 3]
        wr = np.concatenate([f, tq]) + self.ft_bias[s]
        wr = wr + np.concatenate([self.rng.normal(0, FT_NOISE[0], 3), self.rng.normal(0, FT_NOISE[1], 3)])
        out = {"q": d.qpos[a["jq"]].copy(), "pos": p, "quat": q, "wrench": wr}
        if s == "d":
            out["altimeter"] = self.altimeter()
        else:
            out["jaw"] = round(float(w.jaw) + self.rng.normal(0, 0.0005), 4)
        return out

    def observation(self):
        w = self.w
        obs = {"t": int(w.t), "order": self.order(), "nav": self.nav(),
               "vehicle": {"battery": round(max(0.0, w.battery), 4), "clamp_engaged": bool(w.clamped)},
               "d": self.arm_obs("d"), "g": self.arm_obs("g")}
        for cam in CAMS:
            obs["K_" + cam] = S.nominal_K(cam)
            if self.render_images and self.render_next & S.CAMERA_BITS[cam]:
                img = self.optics.render(cam, self.rng, self.cache)
            else:
                img = np.zeros((0, 0, 3), np.uint8)
            obs[cam] = img
        return obs

    def perturbed_observation(self, obs, rng):
        """The probe pair's other copy: each arm's joints offset by up to 1 mrad (tool poses recomputed), wrist
        forces by up to 0.2 N, depth by up to 2 mm, attitude by up to 1 mrad, rates by up to 1 mrad/s, DVL by up
        to 2 mm/s; frames unchanged. A real observation's tool poses are the simulation's, computed at the joints of
        the last integration step's start (World.q_lag), while its joints are the step's end: the copy keeps that
        relation (its poses at q_lag + offset, its joints at q + offset), so that a pose recomputed from the reported
        joints differs from the reported pose by the same lag in both."""
        w, m = self.w, self.w.m
        out = dict(obs)
        d = mujoco.MjData(m)
        lag = getattr(w, "q_lag", w.d.qpos)
        d.qpos[:] = lag
        offs = {}
        for s in ("d", "g"):
            a = w.arm[s]
            offs[s] = rng.uniform(-0.001, 0.001, 6)
            d.qpos[a["jq"]] = lag[a["jq"]] + offs[s]
        mujoco.mj_kinematics(m, d)
        Rv = d.xmat[w.veh].reshape(3, 3)
        pv = d.xpos[w.veh]
        for s in ("d", "g"):
            a = w.arm[s]
            arm = dict(obs[s])
            Rs = Rv.T @ d.site_xmat[a["site"]].reshape(3, 3)
            ps = Rv.T @ (d.site_xpos[a["site"]] - pv)
            wr = np.asarray(obs[s]["wrench"], float).copy()
            wr[:3] += rng.uniform(-0.2, 0.2, 3)
            arm.update(q=np.asarray(obs[s]["q"], float) + offs[s], pos=ps, quat=S.mat_quat(Rs), wrench=wr)
            out[s] = arm
        nav = dict(obs["nav"])
        nav["depth"] = nav["depth"] + float(rng.uniform(-0.002, 0.002))
        nav["rpy"] = [x + float(rng.uniform(-0.001, 0.001)) for x in nav["rpy"]]
        nav["gyro"] = [x + float(rng.uniform(-0.001, 0.001)) for x in nav["gyro"]]
        if nav["dvl"] is not None:
            nav["dvl"] = [x + float(rng.uniform(-0.002, 0.002)) for x in nav["dvl"]]
        out["nav"] = nav
        return out

    def truth(self):
        """For a token run only (the reference): the world's state as the reference reads it."""
        t = self.w.truth()
        t["seed"] = self.seed
        return t

    def close(self):
        S.close_renderers(self.cache)

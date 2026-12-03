"""Sensor front-end: proprioception, tactile pads and the wrist camera."""

import numpy as np
import mujoco as mj

TIPS = ("if_tip", "mf_tip", "rf_tip", "th_tip")


class Sensors:
    def __init__(self, model, data, nuisance, config, rng, drift_rng):
        self.model, self.data, self.config = model, data, config
        self.rng = rng
        self.drift_rng = drift_rng
        self.offset = np.asarray(nuisance.encoder_offset)
        self.dead = set(nuisance.dead_taxels)
        self.bias = np.asarray(nuisance.taxel_bias).reshape(4, 1, 1)
        self.tip_ids = np.array([model.geom(n).id for n in TIPS])
        self.pad_ids = np.array([model.site(f"pad_{n}").id for n in TIPS])
        self.object_body = model.body("object").id
        self.object_geoms = set(np.flatnonzero(model.geom_bodyid == self.object_body))
        self.joints = model.actuator_trnid[:, 0]
        self.qpos = model.jnt_qposadr[self.joints]
        self.qvel = model.jnt_dofadr[self.joints]
        self.force = np.zeros(6)
        pad = config["pad"]
        g = pad["grid"]
        half = pad["half_size_m"]
        self.taxel_centres = np.linspace(-half + pad["pitch_m"] / 2,
                                         half - pad["pitch_m"] / 2, g)
        # Tactile elastomer creep (loading/unloading lag), pad zero drift and
        # shear lag: per-episode states, advanced one control tick per tactile
        # read. Drift draws come from the dedicated `drift_rng` stream so the
        # sensor-noise stream is untouched.
        tc = config["tactile"]
        self._dt = 1.0 / config["control_hz"]
        self._lag = np.zeros((4, g, g))
        self._lag_lo = 1 - np.exp(-self._dt / tc["tau_load_s"])
        self._lag_hi = 1 - np.exp(-self._dt / tc["tau_unload_s"])
        self._shear_gain = 1 - np.exp(-self._dt / tc["shear_tau_s"])
        self._shear_lag = np.zeros((4, 2))
        self._pad_bias = self.drift_rng.uniform(
            -tc["drift_bias_n"], tc["drift_bias_n"], 4)
        self.renderer = None
        self.render_options = mj.MjvOption()
        self.render_options.geomgroup[1] = False
        self.prev_frame = None

    def applied_target(self, command):
        """The true servo target for an applied (already clipped) command."""
        return np.asarray(command, dtype=float) - self.offset

    def proprio(self, q_cmd):
        n = self.config["noise"]
        quantum = self.config["encoder_quantum_rad"]
        q = self.data.qpos[self.qpos] + self.offset
        q = np.round(q / quantum) * quantum + self.rng.normal(0, n["q_rad"], 16)
        dq = self.data.qvel[self.qvel] + self.rng.normal(0, n["dq_rad_s"], 16)
        effort = (self.data.qfrc_actuator[self.qvel]
                  + self.rng.normal(0, n["effort_nm"], 16))
        return q, dq, np.asarray(q_cmd, dtype=float), effort

    def contacts(self):
        for idx in range(self.data.ncon):
            c = self.data.contact[idx]
            if c.geom1 in self.object_geoms or c.geom2 in self.object_geoms:
                yield idx, c

    def pad_raw(self):
        """True per-pad (normal load, tangential force in pad frame) and whether
        each contact projects onto the pad rectangle."""
        normal = np.zeros(4)
        shear = np.zeros((4, 2))
        for idx, c in self.contacts():
            tip_geom = c.geom1 if c.geom1 in self.tip_ids else (
                c.geom2 if c.geom2 in self.tip_ids else -1)
            if tip_geom < 0:
                continue
            pad = int(np.flatnonzero(self.tip_ids == tip_geom)[0])
            mj.mj_contactForce(self.model, self.data, idx, self.force)
            f_normal = self.force[0]
            site = self.pad_ids[pad]
            frame = self.data.site(site).xmat.reshape(3, 3)
            u = frame.T @ (c.pos - self.data.site(site).xpos)
            if (abs(u[0]) <= self.config["pad"]["half_size_m"]
                    and abs(u[1]) <= self.config["pad"]["half_size_m"]
                    and -0.005 <= u[2] <= 0.003):
                normal[pad] += f_normal
                # Contact frame: x = normal (world). Tangential force -> pad frame.
                cframe = c.frame.reshape(3, 3)
                tangent_world = cframe[:, 1:] @ self.force[1:3]
                sign = 1.0 if tip_geom == c.geom2 else -1.0
                shear[pad] += sign * (frame.T @ tangent_world)[:2]
        return normal, shear

    def tactile(self, normal, shear):
        n = self.config["noise"]
        pad = self.config["pad"]
        g = pad["grid"]
        pressure = np.zeros((4, g, g))
        for idx, c in self.contacts():
            tip_geom = c.geom1 if c.geom1 in self.tip_ids else (
                c.geom2 if c.geom2 in self.tip_ids else -1)
            if tip_geom < 0:
                continue
            p = int(np.flatnonzero(self.tip_ids == tip_geom)[0])
            site = self.pad_ids[p]
            frame = self.data.site(site).xmat.reshape(3, 3)
            u = frame.T @ (c.pos - self.data.site(site).xpos)
            if not (abs(u[0]) <= pad["half_size_m"] and abs(u[1]) <= pad["half_size_m"]
                    and -0.005 <= u[2] <= 0.003):
                continue
            mj.mj_contactForce(self.model, self.data, idx, self.force)
            centres = self.taxel_centres
            wx = np.clip(1 - abs(centres - u[0]) / pad["pitch_m"], 0, 1)
            wy = np.clip(1 - abs(centres - u[1]) / pad["pitch_m"], 0, 1)
            pressure[p] += self.force[0] * np.outer(wx, wy)
        # Asymmetric creep: fast on loading, slow on unloading, per taxel.
        gain = np.where(pressure > self._lag, self._lag_lo, self._lag_hi)
        self._lag += (pressure - self._lag) * gain
        # Per-pad zero offset drifts as a clipped random walk, shared by the
        # pad's taxels.
        tc = self.config["tactile"]
        self._pad_bias = np.clip(
            self._pad_bias + self.drift_rng.normal(0, tc["drift_step_n"], 4),
            -tc["drift_clip_n"], tc["drift_clip_n"])
        pressure = np.clip(self._lag + self.bias
                           + self._pad_bias.reshape(4, 1, 1)
                           + self.rng.normal(0, n["taxel_n"], pressure.shape),
                           0, self.config["taxel_clip_n"])
        flat = pressure.reshape(4, g * g)
        for pad_i in range(4):
            for d in self.dead:
                if pad_i * g * g <= d < (pad_i + 1) * g * g:
                    flat[pad_i, d - pad_i * g * g] = 0.0
        self._shear_lag += (shear - self._shear_lag) * self._shear_gain
        shear_out = self._shear_lag + self.rng.normal(0, n["shear_n"],
                                                      shear.shape)
        return pressure, shear_out

    def frame(self, tick, prev_state):
        """96x64 RGB every `every_ticks` ticks; motion-blurred with the previous
        tick's render (prev_state = integration state saved before the step)."""
        if tick % self.config["camera"]["every_ticks"] != 0:
            return None
        if self.renderer is None:
            self.renderer = mj.Renderer(
                self.model, height=self.config["camera"]["height"],
                width=self.config["camera"]["width"])
        def render():
            self.renderer.update_scene(self.data, camera="wrist",
                                       scene_option=self.render_options)
            self.renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
            return self.renderer.render()
        cur = render()
        if prev_state is None:
            return cur
        state = np.empty(mj.mj_stateSize(self.model, mj.mjtState.mjSTATE_INTEGRATION))
        mj.mj_getState(self.model, self.data, state, mj.mjtState.mjSTATE_INTEGRATION)
        mj.mj_setState(self.model, self.data, prev_state, mj.mjtState.mjSTATE_INTEGRATION)
        mj.mj_forward(self.model, self.data)
        prev = render()
        mj.mj_setState(self.model, self.data, state, mj.mjtState.mjSTATE_INTEGRATION)
        mj.mj_forward(self.model, self.data)
        return np.clip((cur.astype(np.int16) + prev.astype(np.int16)) // 2,
                       0, 255).astype(np.uint8)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()

"""The hidden robot cell: one episode of in-hand reorientation."""

import dataclasses
import time

import numpy as np
import mujoco as mj

from . import catalog, model as model_mod, quat, sampling, \
    sensors as sensors_mod
from .sampling import noise_generator

STATE = mj.mjtState.mjSTATE_INTEGRATION


class ActionError(ValueError):
    """Malformed action (wrong size, non-finite, wrong type)."""


def band(err, full, zero):
    if err <= full:
        return 1.0
    if err >= zero:
        return 0.0
    return (zero - err) / (zero - full)


class Cell:
    def __init__(self, episode, hand_nuisance, config, leap_dir):
        self.episode = episode
        self.nuisance = hand_nuisance
        self.config = config
        self.model = model_mod.build_model(leap_dir, episode, hand_nuisance, config)
        self.data = mj.MjData(self.model)
        self.rng = noise_generator(episode.seed)
        self.drift_rng = np.random.default_rng(
            sampling.keyed(episode.seed, "tactile-drift"))
        self.sensors = sensors_mod.Sensors(
            self.model, self.data, hand_nuisance, config, self.rng,
            self.drift_rng)
        self.ctrlrange = self.model.actuator_ctrlrange
        self.object_body = self.model.body("object").id
        self.object_qpos = int(self.model.jnt_qposadr[
            self.model.joint("object_pose").id])
        self.object_dof = int(self.model.jnt_dofadr[
            self.model.joint("object_pose").id])
        self.floor_geom = self.model.geom("catch_floor").id
        self.object_geoms = set(np.flatnonzero(
            self.model.geom_bodyid == self.object_body))
        palm_body = self.model.body("palm").id
        self.palm_geoms = set(np.flatnonzero(
            self.model.geom_bodyid == palm_body))
        self.palm_site = self.model.site("palm").id
        self.sym = catalog.shape_entry(episode.shape)["symmetry"]
        self.crush_n = float(catalog.shape_entry(episode.shape)["crush_load_n"])
        self.hand_qadr = np.array(
            [int(self.model.jnt_qposadr[j]) for j in self.model.actuator_trnid[:, 0]])
        self.q_home = np.asarray(config["q_home"], dtype=float)
        self.scratch = mj.MjData(self.model)
        hz = config["control_hz"]
        self.limit_ticks = round(config["target_limit_seconds"] * hz)
        self.hold_ticks = round(config["hold_window_seconds"] * hz)
        self.full_err = config["hold_full_error_rad"]
        self.zero_err = config["hold_zero_error_rad"]
        self._reset_state()

    # ---- episode lifecycle -------------------------------------------------

    def _reset_state(self):
        self.tick = 0
        self.target_index = 0
        self.target_tick = 0
        self.hold = None  # {"left": int, "err_sum": float, "min_err": float, "ok": bool}
        self.results = []
        self.done = False
        self.ending = None
        self.stop_counters = np.zeros(5, dtype=int)  # 4 tips + crush
        self.peak_tip_n = 0.0
        self.peak_load_n = 0.0

    def _place(self, data, cand_quat, xy):
        """Put the object at `cand_quat` over (x, y), its lowest point lifted
        `lift_m` above first contact (bisected; never interpenetrating)."""
        s = self.episode.scale
        pts = s * catalog.surface_points(self.episode.shape)
        rot = quat.to_matrix(np.asarray(cand_quat, dtype=float))
        lowest = (pts @ rot.T)[:, 2].min()
        zlo, zhi = self.config["spawn"]["contact_z"]

        def pen(z):
            data.qpos[self.object_qpos:self.object_qpos + 3] = (
                xy[0], xy[1], z - lowest)
            data.qpos[self.object_qpos + 3:self.object_qpos + 7] = cand_quat
            data.qvel[:] = 0
            mj.mj_forward(self.model, data)
            md = 0.0
            for c in data.contact[:data.ncon]:
                if c.geom1 in self.object_geoms or c.geom2 in self.object_geoms:
                    md = min(md, c.dist)
            return md

        if pen(zhi) < 0:
            return False
        for _ in range(24):
            mid = 0.5 * (zlo + zhi)
            if pen(mid) < 0:
                zlo = mid
            else:
                zhi = mid
        data.qpos[self.object_qpos + 2] = (
            zhi - lowest + self.config["spawn"]["lift_m"])
        mj.mj_forward(self.model, data)
        return True

    def _pose_scratch(self, cand_quat, xy):
        """Reset the scratch data to the cup holding `cand_quat` at `xy`."""
        d = self.scratch
        mj.mj_resetData(self.model, d)
        d.qpos[self.hand_qadr] = self.q_home
        d.ctrl[:] = self.q_home
        return self._place(d, cand_quat, xy)

    def _holdable(self, cand_quat, xy=(0.0, 0.0), seconds=None,
                  keep_orientation=True):
        """Static-holdability test in the cupped hand: hold q_home for the
        configured time, then require the part still in the workspace. With
        keep_orientation the settled orientation must also match the
        candidate (targets); start poses only need to stay seated — the
        episode start is their settled orientation anyway."""
        d = self.scratch
        cup = np.asarray(self.config["cup_xy"]) + np.asarray(xy)
        if not self._pose_scratch(cand_quat, cup):
            return False
        steps = round((seconds or self.config["holdability"]["seconds"])
                      / self.config["physics_step"])
        p0 = d.qpos[self.object_qpos:self.object_qpos + 3].copy()
        for _ in range(steps):
            mj.mj_step(self.model, d)
        if keep_orientation:
            q = self._object_quat_palm(d)
            if quat.sym_error(q, np.asarray(cand_quat), self.sym) > \
                    self.config["holdability"]["max_err_rad"]:
                return False
        else:
            if np.linalg.norm(
                    d.qpos[self.object_qpos:self.object_qpos + 3] - p0) > 0.015:
                return False
            # Still moving at the end of the test = a slow roller.
            v = d.qvel[self.object_dof:self.object_dof + 6]
            if np.linalg.norm(v[:3]) > 0.005 or np.linalg.norm(v[3:]) > 0.3:
                return False
        pos = d.qpos[self.object_qpos:self.object_qpos + 3]
        box = self.config["drop_workspace_box"]
        return (box["x"][0] < pos[0] < box["x"][1]
                and box["y"][0] < pos[1] < box["y"][1]
                and box["z"][0] < pos[2] < box["z"][1])

    def _object_quat_palm(self, data):
        rot = (data.site(self.palm_site).xmat.reshape(3, 3).T
               @ data.body(self.object_body).xmat.reshape(3, 3))
        q = np.empty(4)
        mj.mju_mat2Quat(q, rot.ravel())
        return q

    def _spawn(self, cand):
        """Place start candidate `cand` in the cup, hand at q_home."""
        self.data.qpos[self.hand_qadr] = self.q_home
        self._chosen_start = cand
        cup = np.asarray(self.config["cup_xy"]) + np.asarray(cand[2])
        if not self._place(self.data, np.asarray(cand[1]), cup):
            return False
        self.data.qvel[:] = 0
        self.data.ctrl[:] = self.q_home
        mj.mj_forward(self.model, self.data)
        return True

    def _seated(self):
        """The real settle left the part in the workspace, at rest."""
        pos = self.data.qpos[self.object_qpos:self.object_qpos + 3]
        box = self.config["drop_workspace_box"]
        v = self.data.qvel[self.object_dof:self.object_dof + 6]
        return (box["x"][0] < pos[0] < box["x"][1]
                and box["y"][0] < pos[1] < box["y"][1]
                and box["z"][0] < pos[2] < box["z"][1]
                and np.linalg.norm(v[:3]) < 0.01
                and np.linalg.norm(v[3:]) < 0.5)

    def reset(self):
        t0 = time.perf_counter()
        self._reset_state()
        target = np.clip(self.q_home - np.asarray(
            self.nuisance.encoder_offset), *self.ctrlrange.T)
        settle = round(self.config["settle_seconds"]
                       * self.config["control_hz"])
        seated = False
        self.seat_retries = 0
        for cand in self.episode.start_candidates:
            # Start poses get a longer test than targets: a slow roll-out
            # must be caught before the episode clock starts. The settled
            # pose need not match the spawn pose — seating into the cup is
            # expected; leaving it is not. The scratch test misses cases
            # where the real tracked pose differs (encoder offsets), so a
            # candidate that fails the real settle is dropped for the next.
            if not self._holdable(np.asarray(cand[1]), cand[2], seconds=2.0,
                                  keep_orientation=False):
                continue
            mj.mj_resetData(self.model, self.data)
            if not self._spawn(cand):
                continue
            for _ in range(settle):
                self._physics(target)
            if self._seated():
                seated = True
                break
            self.seat_retries += 1
        if not seated:
            raise RuntimeError("no seated start candidate")
        # The episode starts with the object at rest in the cup: kill any
        # residual sway from the settle drop.
        self.data.qvel[self.object_dof:self.object_dof + 6] = 0.0
        # The episode's start orientation is the ACTUAL settled orientation;
        # targets are drawn against it and holdability-tested in the cup.
        settled = self._object_quat_palm(self.data)
        ep = self.episode
        entry = catalog.shape_entry(ep.shape)
        com = np.asarray(ep.com)

        def holdable(cand):
            cand2 = sampling.oriented(
                cand, 0.0, self.sym, ep.shape, ep.scale, com)
            return self._holdable(cand2)

        targets, tcls, stats = sampling.targets_from_seed(
            ep.seed, self.config, entry, settled, holdable)
        self.target_stats = stats
        self.episode = dataclasses.replace(
            ep, start_quat=tuple(settled.tolist()),
            start_xy=tuple(
                (np.asarray(self.config["cup_xy"])
                 + np.asarray(self._chosen_start[2])).tolist()),
            start_rest_class=self._chosen_start[0],
            targets=targets, target_rest_classes=tcls)
        self.reset_seconds = time.perf_counter() - t0
        self.prev_state = self._state()
        return self._observe(None, 0.0)

    def _state(self):
        s = np.empty(mj.mj_stateSize(self.model, STATE))
        mj.mj_getState(self.model, self.data, s, STATE)
        return s

    def _physics(self, target):
        self.data.ctrl[:] = np.clip(target, *self.ctrlrange.T)
        mj.mj_step(self.model, self.data, nstep=self.config["substeps"])

    # ---- orientation helpers -----------------------------------------------

    def _palm_frame(self):
        return self.data.site(self.palm_site).xmat.reshape(3, 3)

    def object_quat_palm(self):
        rot = self._palm_frame().T @ self.data.body(self.object_body).xmat.reshape(3, 3)
        q = np.empty(4)
        mj.mju_mat2Quat(q, rot.ravel())
        return q

    def object_pos_palm(self):
        return self._palm_frame().T @ (
            self.data.body(self.object_body).xpos - self.data.site(self.palm_site).xpos)

    def _target_err(self):
        q = self.object_quat_palm()
        return quat.sym_error(q, np.asarray(
            self.episode.targets[self.target_index]), self.sym)

    # ---- endings -----------------------------------------------------------

    def _object_com_world(self):
        return self.data.body(self.object_body).xipos

    def _dropped(self):
        x, y, z = self._object_com_world()
        box = self.config["drop_workspace_box"]
        if not (box["x"][0] < x < box["x"][1] and box["y"][0] < y < box["y"][1]
                and box["z"][0] < z < box["z"][1]):
            return True
        for _, c in self.sensors.contacts():
            if c.geom1 == self.floor_geom or c.geom2 == self.floor_geom:
                return True
        return False

    def _stop_reason(self, normal):
        """Advance protective-stop counters; return a reason or None."""
        limit = self.config["stop_consecutive_ticks"]
        tip_over = normal > self.config["tip_stop_n"]
        load = 0.0
        for idx, c in self.sensors.contacts():
            # The palm only supports the object's own weight; crushing is the
            # load the fingers apply (also catches a finger squeezing the
            # object into the palm, which appears at the finger contact).
            if self.floor_geom in (c.geom1, c.geom2) or (
                    c.geom1 in self.palm_geoms or c.geom2 in self.palm_geoms):
                continue
            mj.mj_contactForce(self.model, self.data, idx, self.sensors.force)
            load += abs(self.sensors.force[0])
        self.peak_tip_n = max(self.peak_tip_n, float(normal.max()))
        self.peak_load_n = max(self.peak_load_n, float(load))
        self.stop_counters[:4] = np.where(tip_over, self.stop_counters[:4] + 1, 0)
        self.stop_counters[4] = self.stop_counters[4] + 1 if load > self.crush_n else 0
        for i, tip in enumerate(sensors_mod.TIPS):
            if self.stop_counters[i] > limit:
                return f"tip overload:{tip}"
        if self.stop_counters[4] > limit:
            return "crush load"
        return None

    # ---- step --------------------------------------------------------------

    def step(self, action):
        if self.done:
            raise RuntimeError("step on a finished episode")
        try:
            q = np.asarray(action["q"], dtype=float)
            hold = bool(action.get("hold", False))
        except (TypeError, KeyError, ValueError) as e:
            raise ActionError(str(e)) from e
        if q.shape != (self.model.nu,) or not np.all(np.isfinite(q)):
            raise ActionError("q must be 16 finite numbers")
        q_cmd = np.clip(q, *self.ctrlrange.T)
        prev_state = self._state()
        self._physics(self.sensors.applied_target(q_cmd))
        self.tick += 1
        self.target_tick += 1

        normal, shear = self.sensors.pad_raw()
        obs = self._observe(prev_state, q_cmd, normal=normal, shear_shear=shear)
        info = {}

        reason = self._stop_reason(normal)
        dropped = self._dropped()
        if dropped:
            for k in range(self.target_index, self.config["targets"]):
                self.results.append({"target": k, "err": None, "held": False,
                                     "credit": 0.0})
            self.done, self.ending = True, "dropped"
        elif reason is not None:
            for k in range(self.target_index, self.config["targets"]):
                self.results.append({"target": k, "err": None, "held": False,
                                     "credit": 0.0})
            self.done, self.ending = True, f"protective_stop:{reason}"
        else:
            self._advance(hold)
        if self.target_index >= self.config["targets"]:
            self.done, self.ending = True, "completed"
        info.update(ending=self.ending, episode_score=self.episode_score())
        return obs, self.done, info

    def _advance(self, hold_requested):
        err = self._target_err()
        if self.hold is not None:
            self.hold["err_sum"] += err
            self.hold["min_ok"] &= err < self.zero_err
            self.hold["dropped"] = False
            self.hold["left"] -= 1
            if self.hold["left"] == 0:
                mean_err = self.hold["err_sum"] / self.hold_ticks
                held = self.hold["min_ok"]
                credit = held * band(mean_err, self.full_err, self.zero_err)
                self.results.append({"target": self.target_index,
                                     "err": mean_err, "held": bool(held),
                                     "credit": credit})
                self.hold = None
                self._next_target()
            return
        if hold_requested:
            self.hold = {"left": self.hold_ticks, "err_sum": 0.0, "min_ok": True}
            # The just-finished tick counts as the first tick of the window.
            self.hold["err_sum"] += err
            self.hold["min_ok"] &= err < self.zero_err
            self.hold["left"] -= 1
            if self.hold["left"] == 0:
                self._close_hold()
            return
        if self.target_tick >= self.limit_ticks:
            self.results.append({"target": self.target_index, "err": None,
                                 "held": False, "credit": 0.0})
            self._next_target()

    def _close_hold(self):
        mean_err = self.hold["err_sum"] / self.hold_ticks
        held = self.hold["min_ok"]
        credit = held * band(mean_err, self.full_err, self.zero_err)
        self.results.append({"target": self.target_index, "err": mean_err,
                             "held": bool(held), "credit": credit})
        self.hold = None
        self._next_target()

    def _next_target(self):
        self.target_index += 1
        self.target_tick = 0

    # ---- outputs ------------------------------------------------------------

    def _observe(self, prev_state, q_cmd, normal=None, shear_shear=None):
        if normal is None or shear_shear is None:
            normal, shear_shear = self.sensors.pad_raw()
        pressure, shear_out = self.sensors.tactile(normal, shear_shear)
        q, dq, _, effort = self.sensors.proprio(
            q_cmd if np.ndim(q_cmd) else np.zeros(self.model.nu))
        k = min(self.target_index, self.config["targets"] - 1)
        left_ticks = self.limit_ticks - self.target_tick if self.hold is None else self.limit_ticks
        return {
            "t": self.tick,
            "target": np.asarray(self.episode.targets[k]).tolist(),
            "target_index": k,
            "target_time_left_s": max(0.0, (self.limit_ticks - self.target_tick)
                                    / self.config["control_hz"]),
            "hold_active": self.hold is not None,
            "hold_ticks_left": 0 if self.hold is None else self.hold["left"],
            "q": q.tolist(), "dq": dq.tolist(),
            "q_cmd": (np.zeros(self.model.nu) if np.ndim(q_cmd) == 0
                      else np.asarray(q_cmd)).tolist(),
            "effort": effort.tolist(),
            "tactile": {"pressure": pressure.tolist(), "shear": shear_out.tolist()},
            "camera": self.sensors.frame(self.tick, prev_state),
        }

    def episode_score(self):
        if not self.results:
            return 0.0
        return float(np.mean([r["credit"] for r in self.results]))

    def summary(self):
        return {
            "seed": self.episode.seed, "shape": self.episode.shape,
            "episode_score": self.episode_score(), "ending": self.ending,
            "targets": self.results,
            "peak_tip_force_n": self.peak_tip_n,
            "peak_object_load_n": self.peak_load_n,
            "ticks": self.tick,
            "target_stats": getattr(self, "target_stats", None),
        }

    def ground_truth(self):
        return {
            "state": self._state().tolist(),
            "object_pos_palm": self.object_pos_palm().tolist(),
            "object_quat_palm": self.object_quat_palm().tolist(),
            "episode": self.episode.to_json(),
            "hand_nuisance": self.nuisance.to_json(),
        }

    @staticmethod
    def perturbed_observation(obs, rng):
        out = dict(obs)
        out["q"] = (np.asarray(obs["q"]) + rng.normal(0, 0.002, 16)).tolist()
        out["dq"] = (np.asarray(obs["dq"]) + rng.normal(0, 0.01, 16)).tolist()
        out["effort"] = (np.asarray(obs["effort"]) + rng.normal(0, 0.002, 16)).tolist()
        pressure = np.clip(np.asarray(obs["tactile"]["pressure"])
                           + rng.normal(0, 0.01, (4, 4, 4)), 0, None)
        shear = np.asarray(obs["tactile"]["shear"]) + rng.normal(0, 0.005, (4, 2))
        out["tactile"] = {"pressure": pressure.tolist(), "shear": shear.tolist()}
        return out

    def close(self):
        self.sensors.close()

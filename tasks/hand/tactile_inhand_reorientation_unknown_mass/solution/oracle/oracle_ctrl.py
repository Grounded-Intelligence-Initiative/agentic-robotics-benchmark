"""Privileged MPC for the in-hand reorientation cell.

Predictive sampling on the exact hidden model: the grader attaches
``obs["_gt"]`` = ``Cell.ground_truth()`` (full integration state + episode +
hand nuisance) when the submission carries the oracle token. The planner
rebuilds the model once per episode, restores the true state every tick,
samples N piecewise-linear 4-knot plans over a 0.5 s horizon, rolls them out
in parallel threads and applies the first tick of the cheapest plan.

Everything is deterministic: the planner RNG is seeded from (episode seed,
tick) and a reply is cached per identical ground-truth state, so a repeated
query of the same tick answers identically (the grader's probe lock).
"""

import hashlib
import os
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from mujoco import rollout

import inhandcell.catalog as catalog
import inhandcell.config as config_mod
import inhandcell.model as model_mod
import inhandcell.quat as quat
import inhandcell.sampling as sampling

N_SAMPLES = 32
N_SAMPLES_FLIP = 48       # used while tracking a rest-class change
KNOTS = 4
HORIZON = 25              # ticks = 0.5 s
HORIZON_FLIP = 40         # ticks = 0.8 s, flip subgoals only
SIGMA = 0.25              # rad knot noise
PAD_STOP = 9.0            # N per pad in the plan cost
LOAD_STOP = 15.0          # N total contact load on the object in the plan cost
HOLD_ERR = 0.08           # rad
HOLD_OMEGA = 0.5          # rad/s mean over HOLD_TICKS
HOLD_TICKS = 5
LATE_ERR = 0.4            # rad when time runs out
LATE_LEFT = 2.0           # s of target budget left
RELIEF_N = 16.0           # measured load that triggers the relief guard
RELIEF_PAD = 10.0         # per-pad normal force trigger (cell stops at 12)
RELIEF_TICKS = 6          # ticks easing the command toward open
EDGE_RAD = np.radians(75)   # subgoal graph edges
SUBGOAL_ERR = 0.25        # rad, subgoal reached
SUBGOAL_OMEGA = 1.0       # rad/s
SUBGOAL_LIMIT = 300       # ticks before the path is replanned
RESEAT_TICKS = 15         # 0.3 s at q_home between subgoals
PRIM_TICKS = 40           # 0.8 s scripted primitive
STALL_TICKS = 75          # 1.5 s without progress triggers a primitive try
STALL_EPS = 0.05          # rad of progress that counts as not stalled
STATE = mj.mjtState.mjSTATE_INTEGRATION
SPEC = mj.mjtState.mjSTATE_FULLPHYSICS


CHAINS = ("if_bs", "mf_bs", "rf_bs", "th_mp")
CONTACT_SLOTS = 8        # contacts reported per finger subtree


def _pad_sensors(root):
    sensor = ET.SubElement(root, "sensor")
    for tip in model_mod.PAD_SITES:
        ET.SubElement(sensor, "touch", site=f"pad_{tip}")
    # Exact crush signal: summed |normal force| over every object contact
    # that is not palm or floor, i.e. object vs each finger subtree — the
    # quantity the cell's protective stop counts.
    for chain in CHAINS:
        ET.SubElement(sensor, "contact", subtree1=chain, subtree2="object",
                      data="force", num=str(CONTACT_SLOTS))
    # Pad positions, for the contact-engagement shaping term.
    for tip in model_mod.PAD_SITES:
        ET.SubElement(sensor, "framepos", objtype="site",
                      objname=f"pad_{tip}")


def _qmul(a, b):
    """Quaternion product for batches: a, b -> (..., 4), w x y z."""
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def _qconj(q):
    out = np.array(q, dtype=float, copy=True)
    out[..., 1:] *= -1
    return out


def _rotate_batch(q, v):
    """Rotate vector v by each quaternion in q (batch, w x y z)."""
    w, x, y, z = np.moveaxis(q, -1, 0)
    vx, vy, vz = v
    t = 2 * np.stack([-x * vx - y * vy - z * vz,
                      w * vx + y * vz - z * vy,
                      w * vy - x * vz + z * vx,
                      w * vz + x * vy - y * vx], axis=0)
    return np.stack([
        -t[0] * x + t[1] * w - t[2] * z + t[3] * y,
        -t[0] * y + t[2] * w - t[3] * x + t[1] * z,
        -t[0] * z + t[3] * w - t[1] * y + t[2] * x], axis=-1)


class Oracle:
    """One instance per episode (the wire layer rebuilds it on reset)."""

    def __init__(self, threads=None):
        self.threads = min(threads or os.cpu_count() or 4, 4)
        self.model = self.data = None
        q_home = np.asarray(config_mod.DEFAULT_CONFIG["q_home"])
        self.nominal = np.tile(q_home, (KNOTS, 1))
        self.q_home = q_home
        self.last_cmd = q_home.copy()
        self.omega_hist = []
        self.holding = False
        self.last_key = None
        self.last_action = None
        self.target_idx = -1
        self.best_tick = 1
        self.best_ctrl = None
        self.prev_v = None
        self.load_hist = []
        self.pad_hist = []
        self.relief = 0
        self.hz = 50.0
        self.scratch = None
        self.goal = None          # quat the MPC currently tracks
        self.path = []            # list of (quat, rest_class) tuples
        self.goal_is_flip = False
        self.path_since = -1
        self.reseat = 0
        self._holdable_cache = None
        self.err_mark = (0, np.inf)   # (tick, err) progress reference
        self.primitive = None         # ctrl trajectory being played
        self.prim_tick = 0

    # ---- model -----------------------------------------------------------

    def _build(self, gt):
        ep_json = dict(gt["episode"])
        episode = sampling.Episode(
            **{k: (tuple(v) if isinstance(v, list) else v)
               for k, v in ep_json.items()})
        nuisance = sampling.HandNuisance(
            **{k: (tuple(v) if isinstance(v, list) else v)
               for k, v in gt["hand_nuisance"].items()})
        self.episode = episode
        self.seed = int(ep_json["seed"])
        self.sym = catalog.shape_entry(episode.shape)["symmetry"]
        self.model = model_mod.build_model(
            model_mod.leap_dir(), episode, nuisance,
            config_mod.DEFAULT_CONFIG, extra_xml=_pad_sensors)
        self.data = mj.MjData(self.model)
        self.scratch = mj.MjData(self.model)
        self.datas = [mj.MjData(self.model) for _ in range(self.threads)]
        m = self.model
        self.object_qpos = int(m.jnt_qposadr[m.joint("object_pose").id])
        self.object_dof = int(m.jnt_dofadr[m.joint("object_pose").id])
        mj.mj_forward(m, self.data)
        ps = self.data.site("palm")
        self.palm_pos = ps.xpos.copy()
        self.palm_quat = np.empty(4)
        mj.mju_mat2Quat(self.palm_quat, ps.xmat.reshape(3, 3).ravel())
        self.ctrlrange = m.actuator_ctrlrange.copy()
        self.offset = np.asarray(nuisance.encoder_offset)
        obj_body = m.body("object").id
        self.object_geoms = set(np.flatnonzero(m.geom_bodyid == obj_body))
        palm_body = m.body("palm").id
        self.palm_geoms = set(np.flatnonzero(m.geom_bodyid == palm_body))
        self.floor_geom = m.geom("catch_floor").id
        self.tip_geoms = np.array([m.geom(n).id for n in (
            "if_tip", "mf_tip", "rf_tip", "th_tip")])
        self.pad_sites = np.array([m.site(f"pad_{n}").id for n in (
            "if_tip", "mf_tip", "rf_tip", "th_tip")])
        self.pad_half = config_mod.DEFAULT_CONFIG["pad"]["half_size_m"]

    def _scratch_place(self, d, cand_quat, xy):
        """Bisect the drop height like cell._place (no interpenetration)."""
        pts = self.episode.scale * catalog.surface_points(
            self.episode.shape)
        rot = quat.to_matrix(np.asarray(cand_quat, dtype=float))
        lowest = (pts @ rot.T)[:, 2].min()
        zlo, zhi = config_mod.DEFAULT_CONFIG["spawn"]["contact_z"]

        def pen(z):
            d.qpos[self.object_qpos:self.object_qpos + 3] = (
                xy[0], xy[1], z - lowest)
            d.qpos[self.object_qpos + 3:self.object_qpos + 7] = cand_quat
            d.qvel[:] = 0
            mj.mj_forward(self.model, d)
            md = 0.0
            for c in d.contact[:d.ncon]:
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
        d.qpos[self.object_qpos + 2] = (
            zhi - lowest + config_mod.DEFAULT_CONFIG["spawn"]["lift_m"])
        mj.mj_forward(self.model, d)
        return True

    def _holdable(self, cand_quat):
        """Same test as cell._holdable for targets: hold q_home for
        holdability.seconds, then err < max_err_rad and in the workspace."""
        cfg = config_mod.DEFAULT_CONFIG
        d = self.scratch
        mj.mj_resetData(self.model, d)
        d.qpos[:self.object_qpos] = self.q_home
        d.ctrl[:] = self.q_home
        cup = np.asarray(cfg["cup_xy"])
        if not self._scratch_place(d, cand_quat, cup):
            return False
        for _ in range(round(cfg["holdability"]["seconds"]
                             / cfg["physics_step"])):
            mj.mj_step(self.model, d)
        rot = (d.site("palm").xmat.reshape(3, 3).T
               @ d.body("object").xmat.reshape(3, 3))
        q = np.empty(4)
        mj.mju_mat2Quat(q, rot.ravel())
        if quat.sym_error(q, np.asarray(cand_quat),
                          self.sym) > cfg["holdability"]["max_err_rad"]:
            return False
        pos = d.qpos[self.object_qpos:self.object_qpos + 3]
        box = cfg["drop_workspace_box"]
        return (box["x"][0] < pos[0] < box["x"][1]
                and box["y"][0] < pos[1] < box["y"][1]
                and box["z"][0] < pos[2] < box["z"][1])

    def _holdable_nodes(self):
        """rest class x 12 yaw bins orientations that sit stably in the
        cup; computed once per episode."""
        if self._holdable_cache is not None:
            return self._holdable_cache
        entry = catalog.shape_entry(self.episode.shape)
        com = np.asarray(self.episode.com)
        nodes = []
        for cls in entry["rest_classes"]:
            for b in range(12):
                cand = sampling.oriented(
                    cls["quat"], (b + 0.5) * np.pi / 6, self.sym,
                    self.episode.shape, self.episode.scale, com)
                if self._holdable(cand):
                    nodes.append((tuple(np.round(cand, 12)),
                                  entry["rest_classes"].index(cls)))
        self._holdable_cache = nodes
        return nodes

    def _plan_subgoals(self, cur, target):
        """Shortest path (summed sym_error) from `cur` to `target` through
        holdable nodes; returns the node list excluding `cur`."""
        nodes = self._holdable_nodes()
        allq = [cur, target] + [np.asarray(nq) for nq, _ in nodes]
        # The current orientation's nearest node defines its class; the
        # target's class comes from the episode draw.
        ncls = [c for _, c in nodes]
        cur_cls = ncls[int(np.argmin(
            [quat.sym_error(cur, np.asarray(nq), self.sym)
             for nq, _ in nodes]))] if nodes else -1
        tgt_cls = int(self.episode.target_rest_classes[self.target_idx])
        classes = [cur_cls, tgt_cls] + ncls
        n = len(allq)
        dist = np.full(n, np.inf)
        dist[0] = 0.0
        prev = [-1] * n
        done = [False] * n
        edge = np.full((n, n), np.inf)
        for i in range(n):
            for j in range(i + 1, n):
                e = quat.sym_error(allq[i], allq[j], self.sym)
                if e <= EDGE_RAD:
                    edge[i, j] = edge[j, i] = e
        for _ in range(n):
            u = -1
            for i in range(n):
                if not done[i] and (u < 0 or dist[i] < dist[u]):
                    u = i
            if u < 0 or u == 1:
                break
            done[u] = True
            for v in range(n):
                if edge[u, v] + dist[u] < dist[v]:
                    dist[v] = edge[u, v] + dist[u]
                    prev[v] = u
        if not np.isfinite(dist[1]):
            return [(np.asarray(target), tgt_cls)]
        path = [1]
        while path[-1] != 0:
            path.append(prev[path[-1]])
        path.reverse()
        return [(allq[i], classes[i]) for i in path[1:]]

    def _new_target(self, t):
        self.holding = False
        self.omega_hist = []
        self.reseat = 0
        cur = _qmul(_qconj(self.palm_quat),
                    self.data.qpos[self.object_qpos + 3:
                                   self.object_qpos + 7])
        target = np.asarray(self.episode.targets[self.target_idx])
        self.path = self._plan_subgoals(cur, target)
        self.goal = self.path[0][0]
        self.goal_is_flip = False
        self.path_since = t
        self.err_mark = (t, np.inf)
        self.primitive = None

    def _advance_subgoal(self, t, omega):
        """Re-seat between subgoals, or replan the path on timeout."""
        err = quat.sym_error(
            _qmul(_qconj(self.palm_quat),
                  self.data.qpos[self.object_qpos + 3:
                                   self.object_qpos + 7]),
            self.goal, self.sym)
        final = len(self.path) == 1
        if not final and err < SUBGOAL_ERR and omega < SUBGOAL_OMEGA:
            prev_cls = self.path[0][1]
            self.path = self.path[1:]
            self.goal = self.path[0][0]
            self.goal_is_flip = self.path[0][1] != prev_cls
            self.path_since = t
            self.reseat = RESEAT_TICKS
            self.err_mark = (t, np.inf)
            self.primitive = None
        elif t - self.path_since > SUBGOAL_LIMIT:
            cur = _qmul(_qconj(self.palm_quat),
                        self.data.qpos[self.object_qpos + 3:
                                       self.object_qpos + 7])
            target = np.asarray(self.episode.targets[self.target_idx])
            self.path = self._plan_subgoals(cur, target)
            self.goal = self.path[0][0]
            self.goal_is_flip = False
            self.path_since = t
            self.err_mark = (t, np.inf)
            self.primitive = None

    # ---- scripted primitives (G2, flip subgoals only) ---------------------
    #
    # Parametric ctrl trajectories over q_home, evaluated open-loop on the
    # exact model from the true state. Deterministic: no RNG anywhere.
    # Unlike E2, safety is verified per control tick on the scratch data
    # with the cell-exact measures (_pad_normal, _measured_load, shrunk
    # workspace box), not the touch sensors.

    def _primitive_trajectories(self):
        """(P, PRIM_TICKS, 16) ctrl trajectories, deterministic order."""
        ramp = np.concatenate([
            np.linspace(0, 1, 9)[1:],            # 8 ticks close in
            np.ones(22),                          # 22 ticks hold/sweep
            np.linspace(1, 0, 11)[1:],            # 10 ticks release
        ])                                        # 40 ticks = 0.8 s
        deltas = []
        for f in range(3):                        # if, mf, rf bases
            for d in (0.4, -0.4, 0.8, -0.8):      # tangential push, CW/CCW
                v = np.zeros(16)
                v[4 * f] = d
                deltas.append(v)
        for d in (0.4, -0.4, 0.8, -0.8):          # swirl: all bases together
            v = np.zeros(16)
            for f in range(4):
                v[4 * f] = d
            deltas.append(v)
        for f in range(4):                        # tip-over: curl one finger
            for a in (0.4, 0.7):
                v = np.zeros(16)
                v[4 * f + 1:4 * f + 4] = a
                v[12] = -0.3                      # thumb blocks the base
                deltas.append(v)
        deltas = np.asarray(deltas)               # (P, 16)
        traj = (self.q_home[None, None]
                + ramp[None, :, None] * deltas[:, None, :])
        return np.clip(traj, *self.ctrlrange.T)

    def _choose_primitive(self, err_now):
        """Simulate every primitive per-tick on the scratch data; start the
        one with the best subgoal progress that stays cell-exact safe."""
        full0 = np.empty(mj.mj_stateSize(self.model, SPEC))
        mj.mj_getState(self.model, self.data, full0, SPEC)
        box = config_mod.DEFAULT_CONFIG["drop_workspace_box"]
        m = 0.008
        lo = np.array([box["x"][0] + m, box["y"][0] + m, box["z"][0] + m])
        hi = np.array([box["x"][1] - m, box["y"][1] - m, box["z"][1]])
        trajs = self._primitive_trajectories()
        goal = np.asarray(self.goal)
        best, best_p = -1, 0.02            # need > 0.02 rad of progress
        for i in range(trajs.shape[0]):
            mj.mj_setState(self.model, self.scratch, full0, SPEC)
            safe = True
            for k in range(PRIM_TICKS):
                self.scratch.ctrl[:] = np.clip(
                    trajs[i, k] - self.offset, *self.ctrlrange.T)
                mj.mj_step(self.model, self.scratch, 10)
                pos = self.scratch.qpos[self.object_qpos:
                                        self.object_qpos + 3]
                if (np.any(pos < lo) or np.any(pos > hi)
                        or self._pad_normal(self.scratch).max() > PAD_STOP
                        or self._measured_load(self.scratch) > LOAD_STOP):
                    safe = False
                    break
            if not safe:
                continue
            q_palm = _qmul(_qconj(self.palm_quat),
                           self.scratch.qpos[self.object_qpos + 3:
                                            self.object_qpos + 7])
            progress = err_now - quat.sym_error(q_palm, goal, self.sym)
            if progress > best_p:
                best, best_p = i, progress
        if best < 0:
            return None
        self.primitive = trajs[best]
        self.prim_tick = 1
        return trajs[best][0]

    # ---- planner ---------------------------------------------------------

    def _knots_to_ctrl(self, knots, horizon=HORIZON):
        """(n, KNOTS, 16) -> (n, horizon*10, 16) piecewise linear in time."""
        tk = np.linspace(0, horizon, KNOTS)
        tt = (np.arange(horizon * 10) + 1) / 10.0
        seg = np.clip(np.searchsorted(tk, tt) - 1, 0, KNOTS - 2)
        frac = ((tt - tk[seg]) / (tk[seg + 1] - tk[seg]))[:, None]
        return (knots[:, seg] * (1 - frac[None])
                + knots[:, seg + 1] * frac[None])

    def _cost(self, states, sensors, ctrl):
        # FULLPHYSICS layout: [time, qpos, qvel, act]
        q = states[:, :, 1 + self.object_qpos:1 + self.object_qpos + 7]
        pos, quat_obj = q[..., :3], q[..., 3:]
        q_palm = _qmul(_qconj(self.palm_quat), quat_obj)
        goal = np.asarray(self.goal)
        if self.sym["type"] == "axis":
            axis = np.asarray(self.sym["axis"], dtype=float)
            axis = axis / np.linalg.norm(axis)
            a = _rotate_batch(q_palm, axis)
            b = _rotate_batch(np.broadcast_to(goal, q_palm.shape), axis)
            ang = np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1))
        else:
            errs = []
            for g in self.sym["quats"]:
                gq = quat.normalize(np.asarray(g, dtype=float))
                dots = np.abs(np.einsum(
                    "...k,k->...", q_palm, _qmul(goal, gq)))
                errs.append(2 * np.arccos(np.clip(dots, 0, 1)))
            ang = np.min(np.stack(errs, 0), 0)
        dpos = np.linalg.norm(pos[..., :2] - self.palm_pos[:2], axis=-1)
        low = np.maximum(self.palm_pos[2] - 0.012 - pos[..., 2], 0)
        away = np.maximum(
            np.linalg.norm(pos - self.palm_pos, axis=-1) - 0.04, 0)
        # The cell drops the object when its COM leaves the workspace box.
        box = config_mod.DEFAULT_CONFIG["drop_workspace_box"]
        box_lo = np.array([box["x"][0], box["y"][0], box["z"][0]])
        box_hi = np.array([box["x"][1], box["y"][1], box["z"][1]])
        outside = (np.maximum(box_lo - pos, 0)
                   + np.maximum(pos - box_hi, 0)).sum(-1)
        # Sensor layout: 16 jointpos (base model), 4 pad touch, then the
        # per-finger contact sensors.
        pads = sensors[:, :, 16:20]
        # Exact contact load on the object from the finger subtrees,
        # summed |normal force| like the cell's crush-load counter.
        force = sensors[:, :, 20:116].reshape(
            sensors.shape[0], sensors.shape[1],
            len(CHAINS), CONTACT_SLOTS, 3)
        load = np.abs(force[..., 0]).sum((2, 3))
        v0 = 1 + self.model.nq + self.object_dof
        pad_over = np.maximum(pads - PAD_STOP, 0).max(-1)
        load_over = np.maximum(load - LOAD_STOP, 0)
        # Prefer trajectories that land quietly: penalise the object's
        # angular speed over the last quarter of the horizon.
        om = np.linalg.norm(states[:, :, v0 + 3:v0 + 6], axis=-1)
        om_end = om[:, -states.shape[1] // 4:].mean(1)
        # Contact shaping: fingers that hover far from the part can never
        # move it; pull the pads in to engage (MJPC-style shaping).
        padpos = sensors[:, :, 116:].reshape(
            sensors.shape[0], sensors.shape[1], 4, 3)
        engage = np.maximum(
            np.linalg.norm(padpos - pos[..., None, :], axis=-1) - 0.02, 0)
        engage = engage.mean((1, 2))
        # Squeeze proxy: commanded position beyond the achieved joint
        # position is applied torque on a blocked finger, i.e. crush load
        # that the acceleration estimate misses in a slow squeeze.
        sq = np.maximum(np.abs(ctrl[:, 9::10] - states[:, :, 1:17]) - 0.15, 0)
        w = np.linspace(0.3, 1.0, ang.shape[1])
        return ((ang * w).mean(1) + 10 * (dpos * w).mean(1)
                + 3.0 * sq.mean((1, 2))
                + 300 * low.max(1) + 200 * away.max(1)
                + 300 * outside.max(1)
                + 0.15 * om_end + 4.0 * engage
                + 1e3 * pad_over.max(1) + 1e3 * load_over.max(1)
                + 50 * load_over.mean(1))

    def _plan(self, t):
        """Replan and return the command for this tick; keeps the best
        plan's control array so the following tick can reuse it."""
        full0 = np.empty(mj.mj_stateSize(self.model, SPEC))
        mj.mj_getState(self.model, self.data, full0, SPEC)
        rng = np.random.default_rng(
            (self.seed * 6364136223846793005 + t * 1442695040888963407)
            % (2 ** 63))
        lo, hi = self.ctrlrange.T
        n_s = N_SAMPLES_FLIP if self.goal_is_flip else N_SAMPLES
        hz = HORIZON_FLIP if self.goal_is_flip else HORIZON
        base = self.nominal.copy()
        base[0] = self.last_cmd
        noise = rng.normal(0, SIGMA, (n_s, KNOTS, 16))
        noise[:, 0] = 0
        noise[0] = 0
        knots = np.clip(base[None] + noise, lo, hi)
        ctrl = self._knots_to_ctrl(knots, hz)
        true_ctrl = np.clip(np.clip(ctrl, lo, hi) - self.offset, lo, hi)
        st, sens = rollout.rollout(
            self.model, self.datas, np.tile(full0, (n_s, 1)), true_ctrl)
        cost = self._cost(st[:, 9::10], sens[:, 9::10], true_ctrl)
        best_i = int(np.argmin(cost))
        shifted = self._knots_to_ctrl(knots[best_i][None], hz)[0]
        idx = np.clip(np.round(np.linspace(0, hz, KNOTS) * 10).astype(int)
                      + 9, 0, hz * 10 - 1)
        self.nominal = shifted[idx]
        self.best_ctrl = ctrl[best_i]
        self.best_tick = 0
        return ctrl[best_i, 9]

    # ---- act -------------------------------------------------------------

    def act(self, t, obs):
        gt = obs.get("_gt")
        if gt is None:
            return {"q": [float(v) for v in
                          config_mod.DEFAULT_CONFIG["q_home"]],
                    "hold": False}
        # Reply cache for the probe lock: identical state at the SAME tick
        # (real vs perturbed obs). A perfectly still object repeats its state
        # across ticks too, so t must be part of the key or a latched action
        # would replay forever.
        key = hashlib.sha256(
            np.asarray(gt["state"], dtype=np.float64).tobytes()
            + int(t).to_bytes(8, "little")).digest()
        if self.model is None:
            self._build(gt)
        if key == self.last_key:
            return self.last_action
        mj.mj_setState(self.model, self.data, np.asarray(gt["state"]), STATE)
        idx = int(obs["target_index"])
        if idx != self.target_idx:
            self.target_idx = idx
            self._new_target(t)
        # Reactive crush guard: the actual contact load on the object,
        # computed the same way the cell counts it (all non-palm contacts).
        load = self._measured_load()
        self.load_hist.append(load)
        self.load_hist = self.load_hist[-3:]
        self.pad_hist.append(float(self._pad_normal().max()))
        self.pad_hist = self.pad_hist[-3:]
        if (len(self.load_hist) == 3 and min(self.load_hist) > RELIEF_N) or (
                len(self.pad_hist) == 3 and min(self.pad_hist) > RELIEF_PAD):
            self.relief = RELIEF_TICKS
        err, omega = self._object_err_omega()
        self.omega_hist.append(omega)
        self.omega_hist = self.omega_hist[-HOLD_TICKS:]
        self._advance_subgoal(t, omega)
        if err < self.err_mark[1] - STALL_EPS:
            self.err_mark = (t, err)      # progress: reset the stall clock
        if self.reseat > 0:
            self.reseat -= 1
            cmd = self.q_home
            self.best_tick = 1
        elif self.primitive is not None:
            cmd = self.primitive[self.prim_tick]
            self.prim_tick += 1
            if self.prim_tick >= len(self.primitive):
                self.primitive = None
                self.best_tick = 1   # MPC resumes next tick
        elif self.goal_is_flip and (
                t - self.err_mark[0] > STALL_TICKS
                and err > self.err_mark[1] - STALL_EPS):
            # Stalled on a flip: try a scripted primitive; fall back to MPC.
            self.err_mark = (t, err)
            cmd = self._choose_primitive(err)
            if cmd is None:
                cmd = self._plan(t)
            self.best_tick = 0
        elif self.relief > 0:
            self.relief -= 1
            # Ease off toward the open pose just enough to unload; keep some
            # grip so the object is not released mid-manoeuvre.
            cmd = self.last_cmd * 0.8
            self.best_tick = 1  # force a replan next tick
        elif self.best_tick >= 1:
            cmd = self._plan(t)
            self.best_tick = 0
        else:
            # Off tick: apply the next segment of the plan made last tick.
            self.best_tick += 1
            cmd = self.best_ctrl[min(9 + 10 * self.best_tick,
                                     self.best_ctrl.shape[0] - 1)]
        self.last_cmd = np.clip(np.asarray(cmd), *self.ctrlrange.T)
        hold = self._hold(obs, err)
        action = {"q": [float(v) for v in self.last_cmd], "hold": bool(hold)}
        self.last_key, self.last_action = key, action
        return action

    def _pad_normal(self, d=None):
        """Per-pad total normal force, counted exactly like the cell."""
        if d is None:
            d = self.data
        normal = np.zeros(4)
        force = np.zeros(6)
        for k in range(d.ncon):
            con = d.contact[k]
            tip = con.geom1 if con.geom1 in self.tip_geoms else (
                con.geom2 if con.geom2 in self.tip_geoms else -1)
            if tip < 0:
                continue
            pad = int(np.flatnonzero(self.tip_geoms == tip)[0])
            mj.mj_contactForce(self.model, d, k, force)
            site = self.pad_sites[pad]
            frame = d.site(site).xmat.reshape(3, 3)
            u = frame.T @ (con.pos - d.site(site).xpos)
            if (abs(u[0]) <= self.pad_half and abs(u[1]) <= self.pad_half
                    and -0.005 <= u[2] <= 0.003):
                normal[pad] += abs(force[0])
        return normal

    def _measured_load(self, d=None):
        if d is None:
            d = self.data
        mj.mj_forward(self.model, d)
        load, force = 0.0, np.zeros(6)
        for k in range(d.ncon):
            con = d.contact[k]
            g1, g2 = con.geom1, con.geom2
            if g1 not in self.object_geoms and g2 not in self.object_geoms:
                continue
            if self.floor_geom in (g1, g2) or (
                    g1 in self.palm_geoms or g2 in self.palm_geoms):
                continue
            mj.mj_contactForce(self.model, d, k, force)
            load += abs(force[0])
        return load

    def _object_err_omega(self):
        q_palm = _qmul(_qconj(self.palm_quat),
                       self.data.qpos[self.object_qpos + 3:
                                      self.object_qpos + 7])
        target = np.asarray(self.episode.targets[self.target_idx])
        err = quat.sym_error(q_palm, target, self.sym)
        omega = float(np.linalg.norm(
            self.data.qvel[self.object_dof + 3:self.object_dof + 6]))
        return err, omega

    def _hold(self, obs, err):
        """Pulse hold:true exactly once, on the tick the condition is met.

        A hold:true arriving while no window is open starts the next
        window, so it must never be echoed or repeated: a stale True at the
        boundary would burn the next target.
        """
        if not self.holding:
            still = (len(self.omega_hist) == HOLD_TICKS
                     and np.mean(self.omega_hist) < HOLD_OMEGA)
            late = (float(obs.get("target_time_left_s", 99.0)) < LATE_LEFT
                    and err < LATE_ERR)
            if (err < HOLD_ERR and still) or late:
                self.holding = True
                return True
        return False

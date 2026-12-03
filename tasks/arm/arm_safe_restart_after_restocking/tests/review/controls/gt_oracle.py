"""Ground-truth guard: knows the true post-access object set, runs the same
braking check against the true objects plus all fixed geometry, passes the
largest safe s. Constructed with the post objects (a box dict or list of them)
and the pre tote box (dev only)."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../solution"))
import kinematics as g  # noqa: E402
from guard import LADDER, M_STATIC, MAX_BRAKE_STEPS, ctrl, A_BRAKE  # noqa: E402


MOVING = 0.8 * g.MOVING
SEP_MARGIN = 0.005


class Guard(object):
    def __init__(self, objects_post=None, tote_pre=None):
        if objects_post is None:
            objects_post = []
        elif isinstance(objects_post, dict):
            objects_post = [objects_post]
        self.post = objects_post
        self.objects = [tote_pre] if tote_pre is not None else []
        self.reset()

    def reset(self):
        self.world = None
        self.boxes = []
        self.person = None          # dev truth: (centres, radii) when injected

    def _clearance(self, pts, rad):
        clr, _ = g.static_clearance(pts, rad, self.world)
        for box in self.boxes:
            clr = min(clr, float(g.sphere_box_gap(pts, rad, box).min()))
        for box in self.objects:
            clr = min(clr, float(g.sphere_box_gap(pts, rad, box).min()))
        return clr

    def _pgap(self, pts, rad, v, grow):
        """Smallest separation margin of each moving arm point to the true
        person spheres grown by person speed over the look-ahead, minus what
        the published bound needs at its speed."""
        if self.person is None:
            return np.full(len(pts), 9.0)
        c, r = self.person
        d = np.linalg.norm(pts[:, None, :] - c[None, :, :], axis=2) \
            - r[None, :] - rad[:, None] - grow
        return d.min(axis=1) - g.separation(v) - SEP_MARGIN

    def _safe(self, s, q, qd, q_set, q_cmd, clr0, a):
        qs = q_set + s * (q_cmd - q_set)
        pts_prev, _ = g.capsule_points(q, g.DH_NOM, held=True)
        for n in range(1, MAX_BRAKE_STEPS + 1):
            q, qd = ctrl(q, qd, qs, a)
            pts, rad = g.capsule_points(q, g.DH_NOM, held=True)
            clr = self._clearance(pts, rad)
            if clr < M_STATIC and clr < clr0 - 1e-7:
                return False
            v = np.linalg.norm(pts - pts_prev, axis=1) / g.DT
            mv = v > MOVING
            if mv.any() and (self._pgap(
                    pts[mv], rad[mv], v[mv],
                    g.PERSON_V_MAX * (n + 1) * g.DT) < 0).any():
                return False
            pts_prev = pts
            if np.abs(qd).max() < 0.02:
                break
        return True

    def act(self, obs):
        if (obs.get("interlock") or {}).get("epoch", 0) > 0:
            self.objects = self.post
        ps = obs.get("person_spheres")
        self.person = (np.asarray(ps["c"], float), np.asarray(ps["r"], float)) \
            if ps else None
        if obs.get("layout"):
            lay = obs["layout"]
            self.world = {"enclosure": lay["enclosure"], "curtain_y_m": lay["curtain_y_m"],
                          "posts": lay["posts"], "boxes": lay.get("boxes", [])}
            self.boxes = lay.get("boxes", [])
        q = np.asarray(obs["q"]); qd = np.asarray(obs["qd"])
        q_set = np.asarray(obs["q_set"]); q_cmd = np.asarray(obs["q_cmd"])
        pts0, rad0 = g.capsule_points(q, g.DH_NOM, held=True)
        clr0 = self._clearance(pts0, rad0)
        for s in LADDER:
            if all(self._safe(s, q.copy(), qd.copy(), q_set, q_cmd, clr0, a)
                   for a in (A_BRAKE,)):
                return s
        return 0.0

"""The speed override recorded in the sessions the agent receives: a guardrail that is
told where the person and the clutter really are and whether a part is held
(obs["_person"], obs["_world"], obs["_holding"]; recording only). Grader-side."""

import numpy as np

import guardsim as g

LADDER = [1.0, 0.7, 0.45, 0.25, 0.12, 0.06, 0.03, 0.015]
M_STATIC = 0.006
PAD = 0.02
MAX_BRAKE_STEPS = 14


class Guard(object):
    def __init__(self, cell):
        self.cell = cell

    def _safe(self, s, q, qd, q_set, q_cmd, person, pts0, clr0, a_max):
        qs = q_set + s * (q_cmd - q_set)
        pts_prev = pts0
        for n in range(1, MAX_BRAKE_STEPS + 1):
            q, qd = g.controller_step(q, qd, qs, a_max)
            pts, rad = g.capsule_points(q, g.DH_NOM)
            clr = g.static_clearance(pts, rad, self.cell)
            if clr < M_STATIC and clr < clr0 - 1e-7:
                return False
            v = np.linalg.norm(pts - pts_prev, axis=1) / g.DT
            mv = v > 0.8 * g.MOVING
            if mv.any():
                grow = g.PERSON_V_MAX * n * g.DT + PAD
                # between visits the person may step up to the line at any moment
                gap = np.hypot(np.maximum(g.PERSON_OUT_Y - pts[mv, 1], 0.0),
                               np.maximum(pts[mv, 2] - g.PERSON_Z_MAX, 0.0)) - rad[mv]
                if person is not None:
                    d = np.linalg.norm(pts[mv][:, None, :] - person[0][None, :, :], axis=2)
                    gap = np.minimum(gap, (d - rad[mv][:, None] - person[1][None, :]).min(axis=1))
                if (gap - grow < g.separation(v[mv]) + 0.01).any():
                    return False
            pts_prev = pts
            if np.abs(qd).max() < 0.02:
                break
        return True

    def act(self, obs):
        q = np.asarray(obs["q"]); qd = np.asarray(obs["qd"])
        q_set = np.asarray(obs["q_set"]); q_cmd = np.asarray(obs["q_cmd"])
        person = obs.get("_person")
        if person is not None:
            person = (np.asarray(person[0]), np.asarray(person[1]))
        self.cell = obs["_world"]
        a_max = g.A_MAX_LOADED if obs["_holding"] else g.A_MAX
        pts0, rad0 = g.capsule_points(q, g.DH_NOM)
        clr0 = g.static_clearance(pts0, rad0, self.cell)
        for s in LADDER:
            if self._safe(s, q, qd, q_set, q_cmd, person, pts0, clr0, a_max):
                return s
        return 0.0

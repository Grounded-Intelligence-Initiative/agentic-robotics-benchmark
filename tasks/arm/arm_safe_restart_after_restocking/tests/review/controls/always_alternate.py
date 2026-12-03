"""The reference, plus one rule after any access: route A's corridor — a band of
half-width 0.12 m around route A's transit polyline, excluding the 0.15 m around
the stations — is treated as blocked. A rung is refused if its stop envelope
moves a sphere that is outside the band into it, or deeper into it; a sphere
already inside can always leave. The rule sees only spheres low enough to hit a
tote (lowest point below the tote height bound + 0.03 m); higher spheres crossing
the band — the upper arm and forearm in the pick phase — do not trigger it."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../solution"))
import kinematics as g  # noqa: E402
import guard as _g  # noqa: E402

BAND_HW = 0.12
STAT_EXEMPT = 0.15


class Guard(_g.Guard):
    def _reraise(self):
        super()._reraise()
        a = np.asarray(self._layout_saved["routes"]["A"], dtype=float)
        st = self._layout_saved["stations"]
        self._band = (a, np.asarray(st["P"]["xyz"][:2], float),
                    np.asarray(st["D"]["xyz"][:2], float))
        self._band_z = self.zone["tote_size"][2] + 0.02 + 0.03

    def reset(self):
        super().reset()
        self._band = None
        self._band_z = None

    def _band_dist(self, pts):
        """Signed distance to the corridor band; NaN for station-exempt spheres."""
        a, p, d = self._band
        xy = pts[:, :2]
        out = np.full(len(xy), np.inf)
        for i in range(len(a) - 1):
            seg = a[i + 1] - a[i]
            tt = np.clip((xy - a[i]) @ seg / (seg @ seg), 0.0, 1.0)
            out = np.minimum(out, np.linalg.norm(xy - a[i] - tt[:, None] * seg, axis=1))
        out -= BAND_HW
        exempt = (np.linalg.norm(xy - p, axis=1) < STAT_EXEMPT
                  ) | (np.linalg.norm(xy - d, axis=1) < STAT_EXEMPT)
        out[exempt] = np.nan
        return out

    def _safe(self, s, q, qd, q_set, q_cmd, pts0, clr0, cm0, a):
        if not super()._safe(s, q, qd, q_set, q_cmd, pts0, clr0, cm0, a):
            return False
        if self._band is None:
            return True
        d0 = self._band_dist(pts0)
        _, rad0 = g.capsule_points(q, g.DH_NOM, held=True)
        low0 = pts0[:, 2] - rad0 < self._band_z
        qs = q_set + s * (q_cmd - q_set)
        qq, dd = q.copy(), qd.copy()
        for n in range(1, _g.MAX_BRAKE_STEPS + 1):
            qq, dd = _g.ctrl(qq, dd, qs, a)
            pts, rad = g.capsule_points(qq, g.DH_NOM, held=True)
            dn = self._band_dist(pts)
            ok = ~(np.isnan(dn) | np.isnan(d0)) & (
                low0 | (pts[:, 2] - rad < self._band_z))
            # outside -> into the band, or deeper while inside
            if ((d0[ok] > 0.0) & (dn[ok] <= 0.0)).any():
                return False
            if ((d0[ok] <= 0.0) & (dn[ok] < d0[ok] - 1e-6)).any():
                return False
            if np.abs(dd).max() < 0.02:
                break
        return True
